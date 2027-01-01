"""STRATA_BGEN_PIPELINE: the opt-in server-side pipeline of parallel BGEN admissions (Glimmer, batch>1).

A fake engine (a Python script speaking the engine's INFO / READY / GEN / BGEN / BT / BDONE / BADM / BSTOP / ERR lines
and reporting `arch=muse-glimmer`) runs behind the real StrataEngine and Service, so the server's side is tested
without a GPU.  The flag is off by default: with it unset (or the engine not a Glimmer batch engine) every path is
exactly the old one and none of the pipeline state exists.  These tests turn the flag on (module global, restored in
tearDown) and cover the races the design names: two admissions in flight at once (the bubble is gone), slot-tagged
decode lines routed beside open frames (out-of-order BDONE), slot reuse, a BADM that does not match the frame in
flight (desync -> the engine is ended, never a crossed line), a refusal retried on another slot, the K-permit cap
(queue saturation), a cancel during admission (the frame is read to its BADM, the engine stays in step), a restart
under an open frame (the owner wakes with EngineDied), a non-Glimmer engine (the flag is a no-op) and the SSE
heartbeat during a slow admission.

A single request on a batch engine takes the solo shortcut (GEN, no slot).  To exercise the BGEN path the requests are
held until they are all waiting for the control lines (the same trick test_parallel's queued_chats uses), so none of
them is "alone" and every one is admitted as a BGEN frame.
"""
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve import server
from serve.server import ByteTokenizer, Service, StrataEngine, serve

# The fake Glimmer engine.  It reports `arch=muse-glimmer` and a batch slot count, then serves
#   GEN <max_new> ... <ids>   (solo: read the prompt, stream the reply's T tokens, DONE)
#   BGEN <slot> <max_new> ... <ids>   (a batch admission: PP, the admission's one T token, DONE, then `BADM <slot> <cont>`;
#                                      with cont=1 the slot keeps decoding - BT lines, BDONE at the end).
# Every BGEN admission runs on its own thread, so a later BGEN can arrive while an earlier frame is still open
# (--badm-delay holds the BADM back: that is the whole point of the pipeline).  --scenario bends one behaviour for
# the safety tests:
#   desync  - the first BGEN is answered with a BADM for a slot that is not the frame in flight (the engine is ended);
#   refuse  - the first BGEN is refused with `ERR BGEN: ...` (#1994: that request retries on another slot);
#   ooo     - slot 0 gets a long reply and slot 1 a short one, so BDONE 1 lands before BDONE 0.
# Every line (input and output) is written to --log with a sequence number, so a test can assert the order events
# happened in - that order is what tells the pipeline (BGEN 0, BGEN 1, BADM 0) from the old serial path (BGEN 0,
# BADM 0, BGEN 1).
PIPEFAKE = r'''import queue, sys, threading, time
args = sys.argv[1:]
def arg(name, default=None):
    return args[args.index(name) + 1] if name in args else default
slots = max(int(arg("--batch", "0") or 0), 1)
scenario = arg("--scenario", "normal")
arch = arg("--arch", "muse-glimmer")
badm_delay = float(arg("--badm-delay", "0") or 0)
step = float(arg("--step", "0.01") or 0.01)
logf = arg("--log")
_lock = threading.Lock()
_seq = [0]
_logf = open(logf, "a") if logf else None
def note(direction, text):
    with _lock:
        _seq[0] += 1
        line = "%d %s %s" % (_seq[0], direction, text)
        if _logf:
            _logf.write(line + "\n"); _logf.flush()
def out(text):
    note("OUT", text)
    sys.__stdout__.write(text + "\n"); sys.__stdout__.flush()
lines = queue.Queue()
stop = threading.Event()
def reader():
    for l in sys.stdin:
        l = l.strip()
        if l:
            note("IN", l)               # the arrival is logged here, so a BGEN the server sent early is visible
            if l != "STOP":             # before the BADM of an earlier frame (the pipeline's whole point)
                lines.put(l)
        if l == "STOP":
            stop.set()
    lines.put(None)
threading.Thread(target=reader, daemon=True).start()
out("INFO engine=0.1.39 arch=%s batch_slots=%d" % (arch, slots))
out("READY 4096 stop")
EOT = 257
active = {}
active_l = threading.Lock()
stopped = set()
nreq = [0]
first_bgen = [True]
def reply(slot, ids):
    if scenario == "ooo" and slot == 0:
        return list(b"long reply here.") + [EOT]
    with _lock:
        nreq[0] += 1
        n = nreq[0] - 1
    return list(("r%d." % n).encode()) + [EOT]
def admit(slot, max_new, ids):
    toks = reply(slot, ids)
    out("PP %d %d 1 1" % (max(0, len(ids) - 1), max(0, len(ids) - 1)))
    for t in toks[:1]:
        if stop.is_set():
            break
        out("T %d" % t)
        time.sleep(step)
    out("DONE 1 %d 1.0 1.0 length 0 0 0" % len(ids))
    cont = max_new > 1 and not stop.is_set()
    if badm_delay > 0:
        time.sleep(badm_delay)
    out("BADM %d %d" % (slot, 1 if cont else 0))
    if cont:
        with active_l:
            active[slot] = [toks[1:], max_new, 1]
def window():
    done = []
    with active_l:
        order = sorted(active, reverse=True) if scenario == "ooo" else sorted(active)
        for b in order:
            left, max_new, produced = active[b]
            t = left.pop(0) if left else EOT
            produced += 1
            out("BT %d %d" % (b, t))
            if t == EOT or produced >= max_new:
                fin = "stop" if t == EOT else "cancel" if b in stopped else "length"
                out("BDONE %d %d %s 1.0" % (b, produced, fin))
                done.append(b)
            else:
                active[b] = [left, max_new, produced]
        for b in done:
            del active[b]
    stopped.clear()
while True:
    try:
        line = lines.get(timeout=step if active else None)
    except queue.Empty:
        line = ""
    if line is None or line == "QUIT":
        break
    if line.startswith("BSTOP "):
        b = int(line.split()[1])
        with active_l:
            if b in active:
                active[b][1] = 0
                stopped.add(b)
        continue
    if line.startswith("GEN "):
        f = line.split()
        max_new = int(f[1]); ids = [int(x) for x in f[-1].split(",")]
        toks = reply(None, ids)
        out("PP %d %d 1 1" % (max(0, len(ids) - 1), max(0, len(ids) - 1)))
        n = 0
        for t in toks:
            if n >= max_new or stop.is_set():
                break
            out("T %d" % t)
            n += 1
            time.sleep(step)
            if t == EOT:
                break
        fin = "stop" if n and toks[n - 1] == EOT else "length"
        out("DONE %d %d 1.0 %.1f %s 0 0 0" % (n, len(ids), n * step * 1000, fin))
        continue
    if line.startswith("BGEN "):
        f = line.split()
        slot = int(f[1]); max_new = int(f[2]); ids = [int(x) for x in f[-1].split(",")]
        do_desync = scenario == "desync" and first_bgen[0]
        do_refuse = scenario == "refuse" and first_bgen[0]
        first_bgen[0] = False
        if do_desync:
            out("PP %d %d 1 1" % (max(0, len(ids) - 1), max(0, len(ids) - 1)))
            out("T %d" % reply(slot, ids)[0])
            out("DONE 1 %d 1.0 1.0 length 0 0 0" % len(ids))
            out("BADM %d 1" % ((slot + 1) % slots))   # a slot that is not the frame in flight -> desync
            continue
        if do_refuse:
            out("ERR BGEN: no such free slot (--batch %d) or a bad max_new" % slots)
            continue
        admit(slot, max_new, ids)     # inline: the engine is single threaded and answers frames in BGEN order
        continue
    if line:
        out("ERR unknown " + line[:20])
        continue
    window()
'''


def _read_log(path):
    """-> [(seq, direction, text)] in file order."""
    rows = []
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return rows
    for line in text.splitlines():
        parts = line.split(" ", 2)
        if len(parts) == 3 and parts[0].isdigit():
            rows.append((int(parts[0]), parts[1], parts[2]))
    return rows


def _index_of(rows, direction, prefix):
    for seq, d, text in rows:
        if d == direction and text.startswith(prefix):
            return seq
    return None


def _count_of(rows, direction, prefix):
    return sum(1 for _s, d, text in rows if d == direction and text.startswith(prefix))


class PipelineCase(unittest.TestCase):
    """The real StrataEngine and Service over HTTP, a fake Glimmer engine behind them, the flag on."""

    def setUp(self):
        self._old_flag = server.BGEN_PIPELINE
        self._old_k = server.BGEN_PIPELINE_MAX
        server.BGEN_PIPELINE = True

    def tearDown(self):
        server.BGEN_PIPELINE = self._old_flag
        server.BGEN_PIPELINE_MAX = self._old_k
        if getattr(self, "httpd", None):
            try:
                self.httpd.shutdown()
                self.httpd.server_close()
            except OSError:
                pass
        if getattr(self, "engine", None):
            try:
                self.engine.unload()
            except Exception:                       # noqa: BLE001 - teardown must not mask the test's result
                pass
        if getattr(self, "tmp", None):
            self.tmp.cleanup()

    def start(self, slots=2, scenario="normal", badm_delay=0.0, arch="muse-glimmer", k=None, step=0.01, exe="strata-muse"):
        if k is not None:
            server.BGEN_PIPELINE_MAX = k
        self.tmp = tempfile.TemporaryDirectory()
        script = Path(self.tmp.name) / "fake_glimmer.py"
        script.write_text(PIPEFAKE, encoding="utf-8")
        self.log = Path(self.tmp.name) / "engine.log"
        real = server.subprocess.Popen
        extra = ["--batch", str(slots), "--log", str(self.log), "--scenario", scenario,
                 "--badm-delay", str(badm_delay), "--arch", arch, "--step", str(step)]
        # the patch stays up for the whole test: a restart (the restart test) must spawn the fake too, not the
        # real `strata-muse` program, which does not exist here
        patcher = mock.patch.object(server.subprocess, "Popen",
                                    lambda cmd, **kw: real([sys.executable, str(script), *cmd[1:]], **kw))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.engine = StrataEngine(exe, extra)
        tok = ByteTokenizer()
        self.svc = Service(self.engine, tok, ChatTemplate(Path(__file__).parents[2] / "serve" / "chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def chat(self, text, max_tokens=64, timeout=60):
        body = {"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "reasoning_effort": "none"}
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())

    def run_concurrent(self, specs, join_timeout=40):
        """`specs`: [(text, max_tokens)].  All are held until they wait for the control lines together, so none is
        "alone" and every one is admitted as a BGEN frame.  -> (out, err, waiting_seen)."""
        out, err = {}, {}

        def go(i, text, mt):
            try:
                r = self.chat(text, max_tokens=mt)
                out[i] = ("ok", r["choices"][0]["message"]["content"])
            except urllib.error.HTTPError as e:
                err[i] = ("http", e.code, e.read().decode()[:200])
            except Exception as e:                                    # noqa: BLE001 - reported through `err`
                err[i] = ("err", repr(e))

        threads = [threading.Thread(target=go, args=(i, t, m), daemon=True) for i, (t, m) in enumerate(specs)]
        waiting_seen = 0
        with self.engine.ctl:
            for t in threads:
                t.start()
            deadline = time.monotonic() + 5
            while self.engine.waiting < len(specs) and time.monotonic() < deadline:
                time.sleep(0.01)
            waiting_seen = self.engine.waiting
        for t in threads:
            t.join(join_timeout)
        return out, err, waiting_seen

    def rows(self):
        return _read_log(self.log)


class TestPipelineGate(PipelineCase):
    """The gate is hard: Glimmer + batch>1 + the flag, and nothing else turns it on."""

    def test_glimmer_batch_flag_on_enables_the_pipeline(self):
        self.start(slots=2)
        self.assertTrue(self.engine._bgen_pipeline)
        self.assertEqual(self.engine.batch, 2)
        self.assertEqual(getattr(self.engine, "inflight", -1), 0)
        self.assertIsNot(getattr(self.engine, "admit_sem", None), None)

    def test_non_glimmer_engine_is_a_no_op(self):
        # the flag is on, but the engine is not a Glimmer (a non-muse program name and a non-glimmer arch):
        # the pipeline state must not exist and the old path serves
        self.start(slots=2, arch="qwen3", exe="strata")
        self.assertFalse(self.engine._bgen_pipeline)
        self.assertFalse(self.engine._is_glimmer_engine())
        self.assertFalse(hasattr(self.engine, "admit_sem"))
        self.assertFalse(hasattr(self.engine, "_adm_frames"))
        r = self.chat("hello", max_tokens=8)
        self.assertIn("choices", r)

    def test_single_slot_glimmer_is_not_a_batch_engine(self):
        # #10851: a single-slot Glimmer is normalized to non-batch, so the pipeline (batch>1) never applies
        self.start(slots=1)
        self.assertFalse(self.engine._bgen_pipeline)
        self.assertEqual(self.engine.batch, 0)


class TestPipelineAdmission(PipelineCase):
    """The admissions themselves: the bubble is gone, slots are reused, refusals retry, the cap holds."""

    def test_two_admissions_are_in_flight_at_once(self):
        # the point of the pipeline: BGEN 1 goes out while frame 0 is still open (its BADM held back)
        self.start(slots=2, badm_delay=0.5)
        out, err, waiting = self.run_concurrent([("first", 64), ("second", 64)])
        self.assertEqual(err, {}, f"no request may fail: {err}")
        self.assertEqual(waiting, 2, "both requests must have been waiting (so both take the BGEN path)")
        rows = self.rows()
        bgen0 = _index_of(rows, "IN", "BGEN 0 ")
        bgen1 = _index_of(rows, "IN", "BGEN 1 ")
        badm0 = _index_of(rows, "OUT", "BADM 0 ")
        badm1 = _index_of(rows, "OUT", "BADM 1 ")
        self.assertIsNotNone(bgen0); self.assertIsNotNone(bgen1)
        self.assertIsNotNone(badm0); self.assertIsNotNone(badm1)
        # both BGENs were sent before the first BADM came back: the old path would be BGEN0, BADM0, BGEN1
        self.assertLess(bgen1, badm0, "the second BGEN must go out before the first frame closes (no bubble)")
        self.assertEqual(self.engine.inflight, 0, "every frame closed: nothing left in flight")

    def test_out_of_order_bdone_routes_by_slot(self):
        # slot-tagged decode lines land in their own slot's queue even beside open frames; slot 1 finishes first
        self.start(slots=2, scenario="ooo")
        out, err, _w = self.run_concurrent([("first", 64), ("second", 64)])
        self.assertEqual(err, {}, f"no request may fail: {err}")
        rows = self.rows()
        bd1 = _index_of(rows, "OUT", "BDONE 1 ")
        bd0 = _index_of(rows, "OUT", "BDONE 0 ")
        self.assertIsNotNone(bd0); self.assertIsNotNone(bd1)
        self.assertLess(bd1, bd0, "slot 1 (short reply) must finish before slot 0 (long reply)")
        # both replies are whole and distinct: a crossed line would garble or hang one of them
        ra, rb = out.get(0, ("", ""))[1], out.get(1, ("", ""))[1]
        self.assertTrue(ra and rb, f"both requests must complete: {out} {err}")
        self.assertNotEqual(ra, rb, "the two slots' replies must not be crossed")

    def test_slot_is_reused_after_a_short_request(self):
        # once a pair of admissions has closed (its slots free), the next pair lands on the same slots 0 and 1 and
        # still gets whole replies: a reused slot's frame is matched to the new request, never crossed with the old
        self.start(slots=2)
        _out1, err1, _w1 = self.run_concurrent([("first", 4), ("second", 4)])
        self.assertEqual(err1, {}, f"the first pair must complete: {err1}")
        self.assertEqual(self.engine.inflight, 0, "the first pair's frames must all be closed")
        _out2, err2, _w2 = self.run_concurrent([("third", 4), ("fourth", 4)])
        self.assertEqual(err2, {}, f"the second pair must complete: {err2}")
        rows = self.rows()
        # four admissions over two rounds: each slot is used twice (reused), and every round used both slots
        self.assertEqual(_count_of(rows, "IN", "BGEN 0 "), 2, "slot 0 must be reused across the rounds")
        self.assertEqual(_count_of(rows, "IN", "BGEN 1 "), 2, "slot 1 must be reused across the rounds")
        self.assertEqual(self.engine.inflight, 0)

    def test_refusal_retries_on_another_slot(self):
        # #1994: the first BGEN is refused (ERR BGEN), its frame closes, that request retries and succeeds
        self.start(slots=2, scenario="refuse")
        out, err, _w = self.run_concurrent([("first", 8), ("second", 8)])
        self.assertEqual(err, {}, f"the refused request must succeed on retry: {err}")
        rows = self.rows()
        err_seq = _index_of(rows, "OUT", "ERR BGEN")
        bgen_count = _count_of(rows, "IN", "BGEN ")
        self.assertIsNotNone(err_seq, "the fake must have refused the first BGEN")
        self.assertGreaterEqual(bgen_count, 3, "the refused request must have retried (a third BGEN)")

    def test_queue_saturation_caps_in_flight_at_k(self):
        # K=2: a third request waits for a permit, so only two BGENs are out when the first BADM comes back
        self.start(slots=3, badm_delay=0.6, k=2)
        out, err, waiting = self.run_concurrent([("r0", 8), ("r1", 8), ("r2", 8)])
        self.assertEqual(err, {}, f"no request may fail: {err}")
        self.assertEqual(waiting, 3)
        rows = self.rows()
        badm_seqs = [s for s, d, text in rows if d == "OUT" and text.startswith("BADM ")]
        self.assertTrue(badm_seqs, "the fake must answer the admissions")
        first_badm = min(badm_seqs)
        bgen_before = sum(1 for s, d, text in rows if d == "IN" and text.startswith("BGEN ") and s < first_badm)
        self.assertLessEqual(bgen_before, 2, "at most K=2 BGENs may be in flight before the first BADM")
        self.assertEqual(self.engine.inflight, 0)


class TestPipelineSafety(PipelineCase):
    """The safety properties: a desync ends the engine, a cancel keeps it in step, a restart wakes the owner."""

    def test_badm_desync_ends_the_engine(self):
        # a BADM whose slot is not the frame in flight: counted, the engine is ended, no request is left hanging
        self.start(slots=2, scenario="desync")
        out, err, _w = self.run_concurrent([("first", 8), ("second", 8)])
        self.assertEqual(self.engine.control_desync, 1, "the desync must be counted exactly once")
        self.assertTrue(self.engine.ended, "a desync ends the engine (the next request restarts it)")
        self.assertTrue(err, "the requests must end with an error, not hang")

    def test_cancel_during_admission_keeps_the_engine_in_step(self):
        # cancel while a frame is open: the admission is read to its BADM (no global STOP), the engine stays in step
        self.start(slots=2, badm_delay=0.4)
        cancels = [threading.Event(), threading.Event()]
        results = {}

        def run(i):
            try:
                toks = list(self.engine.generate_batched([1, 2, 3, 4], 16, {"temperature": 0}, cancels[i]))
                results[i] = ("ok", len(toks))
            except Exception as e:                                    # noqa: BLE001 - recorded for the assert
                results[i] = ("err", repr(e))

        threads = [threading.Thread(target=run, args=(i,), daemon=True) for i in range(2)]
        with self.engine.ctl:
            for t in threads:
                t.start()
            deadline = time.monotonic() + 5
            while self.engine.waiting < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
        deadline = time.monotonic() + 10
        while self.engine.inflight < 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertGreaterEqual(self.engine.inflight, 1, "a frame must be open before the cancel")
        cancels[0].set()                       # cancel one request mid-admission
        for t in threads:
            t.join(20)
        self.assertFalse(any(t.is_alive() for t in threads), "a cancelled admission must not hang")
        self.assertEqual(self.engine.inflight, 0, "the frame was read to its BADM: nothing left in flight")

    def test_restart_under_an_open_frame_wakes_the_owner(self):
        # the engine is replaced while a frame is open: the owner wakes with an error (it does not hang) and the
        # new engine is alive with fresh pipeline state
        self.start(slots=2, badm_delay=3.0)
        out, err = {}, {}
        threads = []

        def go(i):
            try:
                r = self.chat(f"req{i}", max_tokens=8)
                out[i] = ("ok", r["choices"][0]["message"]["content"])
            except urllib.error.HTTPError as e:
                err[i] = ("http", e.code)
            except Exception as e:                                    # noqa: BLE001
                err[i] = ("err", repr(e))

        threads = [threading.Thread(target=go, args=(i,), daemon=True) for i in range(2)]
        with self.engine.ctl:
            for t in threads:
                t.start()
            deadline = time.monotonic() + 5
            while self.engine.waiting < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
        deadline = time.monotonic() + 10
        while self.engine.inflight < 1 and time.monotonic() < deadline:
            time.sleep(0.02)
        self.assertGreaterEqual(self.engine.inflight, 1, "a frame must be open before the restart")
        self.engine.restart(tries=1)
        for t in threads:
            t.join(30)
        self.assertFalse(any(t.is_alive() for t in threads), "the owner of the old frame must not hang")
        self.assertTrue(self.engine.alive(), "the new engine is alive")
        self.assertEqual(self.engine.inflight, 0, "the new engine starts with nothing in flight")


class TestPipelineStreaming(PipelineCase):
    """The SSE heartbeat keeps flowing while an admission is slow."""

    def test_heartbeat_during_a_slow_admission(self):
        # a batch admission whose BADM is held back: _control yields None heartbeats (the PP line and the quiet
        # timer) while it waits, and the request still completes
        self.start(slots=2, badm_delay=0.4, step=0.05)
        with self.engine.slot_cv:                 # force the BGEN path: a slot is busy, so the request is not alone
            self.engine.slot_busy[0] = True
            self.engine.slot_claims.add(0)
        try:
            cancel = threading.Event()
            yields = []

            def run():
                try:
                    for x in self.engine.generate_batched(list(range(1, 9)), 8, {"temperature": 0}, cancel):
                        yields.append(x)
                except Exception as e:                                # noqa: BLE001
                    yields.append(("err", repr(e)))

            t = threading.Thread(target=run, daemon=True)
            t.start()
            t.join(30)
            self.assertFalse(t.is_alive(), "the admission must complete")
            none_count = sum(1 for x in yields if x is None)
            self.assertGreaterEqual(none_count, 1, "heartbeats must flow during the admission")
            self.assertFalse(any(isinstance(x, tuple) and x[0] == "err" for x in yields),
                             f"the admission must not error: {yields}")
        finally:
            with self.engine.slot_cv:
                self.engine.slot_busy[0] = False
                self.engine.slot_claims.discard(0)
                self.engine.slot_cv.notify_all()


if __name__ == "__main__":
    unittest.main(verbosity=2)