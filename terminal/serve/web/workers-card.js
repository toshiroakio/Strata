/* Strata "Workers" card - local UI patch for issue #2857 (upstream PR #2858 was closed as not planned).
 * Shows one row per engine batch slot (live.slots from /metrics) in the Monitor view, only when the
 * run config sets "parallel": N. Loaded from index.html after app.js.
 * The server reads serve/web/* from disk on every request, so NO strata.service restart is needed:
 * a browser refresh is enough. Re-apply after a Strata update with apply-workers-card.sh.
 */
(function () {
  "use strict";

  // per-slot tok/s is a window rate, mirroring the server's own rule (server.py RATE_WINDOW_S / RATE_MIN_SPAN_S):
  // the published live.slots[].tok_s is a mean since the first token and decays, which reads wrong next to the pill.
  // The engine publishes live.slots[].generated in coarse steps: while a session keeps decoding, the counter can
  // stand still for several seconds (elapsed_s keeps growing), so the window has to be wider than that step or
  // every reading would fall inside a step and report a rate of zero.
  var WINDOW_S = 10.0;
  var MIN_SPAN_S = 0.25;
  var samples = new Map(); // slot index -> [{t, gen}]

  function $(id) { return document.getElementById(id); }

  // build the card once, right after the metrics grid inside the Monitor view
  function ensureCard() {
    var card = $("workers-card");
    if (card) return card;
    var monitor = document.querySelector("#view-monitor .monitor") || document.querySelector("#view-monitor");
    if (!monitor) return null;
    card = document.createElement("div");
    card.className = "st-card workers-card";
    card.id = "workers-card";
    card.hidden = true;
    card.innerHTML =
      '<div class="workers-head"><span class="card-title">Workers</span>' +
      '<span class="workers-queue" id="workers-queue"></span></div>' +
      '<div class="workers-rows" id="workers-rows"></div>';
    var metrics = $("metrics");
    if (metrics && metrics.parentNode === monitor) metrics.insertAdjacentElement("afterend", card);
    else monitor.appendChild(card);
    return card;
  }

  // sliding-window rate over consecutive polls (~1 s apart), same idea as the server's window counters
  function windowRate(idx, gen, now) {
    var arr = samples.get(idx) || [];
    // a slot that takes a new session restarts its counter; a decrease is not a rate
    if (arr.length && gen < arr[arr.length - 1].gen) arr = [];
    arr.push({ t: now, gen: gen });
    arr = arr.filter(function (s) { return now - s.t <= WINDOW_S; });
    samples.set(idx, arr);
    // rate of the last completed step: the newest pair of consecutive samples whose counter advanced. While the
    // engine's step is still open this holds the last measured rate instead of decaying it toward zero.
    for (var k = arr.length - 1; k > 0; k--) {
      if (arr[k].gen > arr[k - 1].gen) {
        var span = arr[k].t - arr[k - 1].t;
        if (span < MIN_SPAN_S) return null;
        return (arr[k].gen - arr[k - 1].gen) / span;
      }
    }
    return null;
  }

  var STATE = { idle: ["Free", "idle"], reading: ["Reading", "reading"], decoding: ["Decoding", "decoding"] };

  // sessions admitted outside the batch slots are reported only as an aggregate of live scalars (state/phase/
  // generated/tok_s), never via live.slots: render them as an extra "Outside" row so they are visible too.
  var OSTATE = { thinking: ["Decoding", "decoding"], prefill: ["Reading", "reading"], prefilling: ["Reading", "reading"], reading: ["Reading", "reading"] };

  function num(n) { return n == null ? "\u2013" : Number(n).toLocaleString("en-US"); }

  function render(live, engine) {
    var rows = $("workers-rows"), queue = $("workers-queue");
    if (!rows) return;
    var now = Date.now() / 1000;
    var slots = live.slots || [];
    var maxCtx = (engine && engine.max_context) || 0;
    var busy = slots.filter(function (s) { return s.state !== "idle"; }).length;

    // the engine publishes one aggregate set of scalars (state/phase/prompt_*/generated/tok_s). They describe an
    // outside-batch session only when no batch slot carries the same prompt; when a slot's prompt_tokens matches,
    // the aggregate belongs to that slot and must not be rendered a second time.
    var owner = null;
    if (live.prompt_tokens != null) {
      for (var j = 0; j < slots.length; j++) {
        if (slots[j].state !== "idle" && slots[j].prompt_tokens === live.prompt_tokens) {
          owner = slots[j].slot == null ? j : slots[j].slot;
          break;
        }
      }
    }

    var q = [];
    if ((live.outside_slots || 0) > 0) q.push(live.outside_slots + " outside slots");
    if ((live.waiting || 0) > 0) q.push(live.waiting + " waiting");
    if ((live.admitting || 0) > 0) q.push(live.admitting + " admitting");
    queue.textContent = q.length ? q.join(" \u00b7 ") : busy + " of " + slots.length + " slots busy";

    var html = "";
    for (var i = 0; i < slots.length; i++) {
      var s = slots[i];
      var st = STATE[s.state] || [String(s.state), "idle"];
      var idx = s.slot == null ? i : s.slot;
      var rate = "\u2013", gen = "\u2013", el = "\u2013", fill = "", ctx = "";
      if (s.state === "decoding") {
        var r = windowRate(idx, s.generated || 0, now);
        // fall back to the server's mean when the local window has no usable progress
        rate = (r != null ? r : (typeof s.tok_s === "number" && s.tok_s > 0 ? s.tok_s : null));
        gen = num(s.generated);
        el = s.elapsed_s != null ? s.elapsed_s.toFixed(1) + "s" : "\u2013";
      } else if (s.state === "reading") {
        samples.delete(idx);
        // one prefill rate is published for the whole engine, so only the row the aggregate belongs to may show it
        rate = (idx === owner && live.prefill_tok_s_mean != null)
          ? num(Math.round(live.prefill_tok_s_mean)) + " prefill" : "\u2013";
        el = s.elapsed_s != null ? s.elapsed_s.toFixed(1) + "s" : "\u2013";
        // the aggregate carries the prompt total that the slot itself leaves null when it is the same session
        var pr = s.prompt_read, pt = s.prompt_total;
        if (idx === owner) {
          if (pr == null) pr = live.prompt_read;
          if (pt == null) pt = live.prompt_total;
        }
        gen = num(pr) + " / " + num(pt);
      } else {
        samples.delete(idx);
        ctx = "holds " + num(s.held_tokens) + " tok";
      }
      if (s.state !== "idle" && maxCtx && s.prompt_tokens != null) {
        var used = (s.prompt_tokens || 0) + (s.generated || 0);
        var pct = Math.min(100, (100 * used) / maxCtx);
        fill = '<span class="worker-fill"><i style="width:' + pct.toFixed(1) + '%"></i></span>' +
               '<span class="worker-ctx">' + num(used) + " / " + num(maxCtx) + "</span>";
      } else if (ctx) {
        fill = '<span class="worker-fill"></span><span class="worker-ctx">' + ctx + "</span>";
      } else {
        fill = '<span class="worker-fill"></span><span class="worker-ctx"></span>';
      }
      html += '<div class="worker worker--' + st[1] + '">' +
        '<span class="worker-name">Worker ' + (idx + 1) + "</span>" +
        '<span class="worker-state">' + st[0] + "</span>" +
        '<span class="worker-rate">' + (typeof rate === "number" ? rate.toFixed(1) + " t/s" : (rate || "\u2013")) + "</span>" +
        '<span class="worker-gen">' + gen + "</span>" +
        '<span class="worker-elapsed">' + el + "</span>" +
        fill + "</div>";
    }
    var nOut = live.outside_slots || 0;
    // skip the row when the aggregate is already shown as one of the workers
    if (nOut > 0 && owner === null && live.state && live.state !== "idle") {
      var ph = String(live.phase || "");
      var st = /read|prefill/i.test(ph) ? STATE.reading
             : (/thinking|decod/i.test(ph) ? STATE.decoding : ["Generating", "decoding"]);
      var orate = "\u2013", ogen = "\u2013", oel = "\u2013", ofill = "";
      if (st[1] === "decoding") {
        orate = typeof live.tok_s === "number" ? live.tok_s : null;
        ogen = num(live.generated);
        oel = live.elapsed_s != null ? live.elapsed_s.toFixed(1) + "s" : "\u2013";
      } else {
        orate = live.prefill_tok_s_mean != null ? num(Math.round(live.prefill_tok_s_mean)) + " prefill" : "reading";
        ogen = num(live.prompt_read) + " / " + num(live.prompt_total);
        oel = live.elapsed_s != null ? live.elapsed_s.toFixed(1) + "s" : "\u2013";
      }
      if (maxCtx && live.prompt_tokens != null) {
        var ou = (live.prompt_tokens || 0) + (live.generated || 0);
        var op = Math.min(100, (100 * ou) / maxCtx);
        ofill = '<span class="worker-fill"><i style="width:' + op.toFixed(1) + '%"></i></span>' +
                '<span class="worker-ctx">' + num(ou) + " / " + num(maxCtx) + "</span>";
      }
      html += '<div class="worker worker--' + st[1] + '" title="the engine reports outside-slot sessions only as an aggregate (live scalars); no per-session fields in /metrics">' +
        '<span class="worker-name">Outside' + (nOut > 1 ? " \u00d7" + nOut : "") + "</span>" +
        '<span class="worker-state">' + st[0] + "</span>" +
        '<span class="worker-rate">' + (typeof orate === "number" ? orate.toFixed(1) + " t/s" : (orate || "\u2013")) + "</span>" +
        '<span class="worker-gen">' + ogen + "</span>" +
        '<span class="worker-elapsed">' + oel + "</span>" +
        ofill + "</div>";
    }
    rows.innerHTML = html;
  }

  function onMetrics(d) {
    var live = d && d.live;
    var card = ensureCard();
    if (!card) return;
    if (live && live.parallel) { card.hidden = false; render(live, d.engine); }
    else card.hidden = true; // no "parallel" in the run config: the Monitor stays exactly as upstream
  }

  // hook the page's own metrics loop: app.js runs poll() (a top-level function in a classic script, so
  // window.poll is reassignable) and keeps every /metrics payload in the global lastMetrics. Wrapping
  // poll instead of fetch keeps this file out of the page's network stack: unrelated requests
  // (api/expert-heat etc.) no longer show workers-card.js in their console error stacks.
  var origPoll = window.poll;
  if (typeof origPoll === "function") {
    window.poll = function () {
      var p = origPoll.apply(this, arguments);
      return Promise.resolve(p).then(function () {
        try { if (typeof lastMetrics !== "undefined" && lastMetrics) onMetrics(lastMetrics); } catch (e) {}
      });
    };
  }
})();
