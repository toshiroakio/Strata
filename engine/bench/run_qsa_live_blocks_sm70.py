#!/usr/bin/env python3
"""Run the V100 QSA scorer characterization in separate A/B/B/A processes."""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path


FINGERPRINT = re.compile(
    r"device=(?P<device>\d+).*?score_hash=(?P<score>[0-9a-f]{32}).*?"
    r"ids_hash=(?P<ids>[0-9a-f]{32}).*?attention_hash=(?P<attention>[0-9a-f]{32})"
)
DISPATCH = re.compile(r"device=(?P<device>\d+).*?dispatch=(?P<dispatch>thread-per-head|warp)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="build-sm70/qsa_live_blocks_sm70_bench")
    parser.add_argument("--context", type=int, default=524288)
    parser.add_argument("--queries", type=int, default=256)
    parser.add_argument("--repetitions", type=int, default=30)
    args = parser.parse_args()

    binary = Path(args.binary).resolve()
    if not binary.is_file():
        parser.error(f"benchmark binary does not exist: {binary}")
    if args.context <= args.queries or args.queries < 64 or args.repetitions < 1:
        parser.error("require context > queries, queries >= 64, repetitions >= 1")

    base_env = os.environ.copy()
    base_env["STRATA_QSA_LIVE_BLOCKS"] = "1"  # benchmark opt-in only
    for name in (
        "STRATA_SCORES_MULTI",
        "STRATA_SCORES_HALVE",
        "STRATA_SCORES_DX",
        "STRATA_SELECT_SIMT",
        "STRATA_SELECT_TWO_PASS",
    ):
        base_env.pop(name, None)
    base_env.pop("STRATA_SCORES_THREAD", None)

    print(
        "experiment=QSA-sm70-dispatch arms=A:STRATA_SCORES_THREAD=0,"
        "B:unset(default) order=A/B/B/A "
        f"STRATA_SM70_PERF={base_env.get('STRATA_SM70_PERF', 'unset')} "
        f"STRATA_DEFAULTS={base_env.get('STRATA_DEFAULTS', 'unset')} "
        f"CUDA_VISIBLE_DEVICES={base_env.get('CUDA_VISIBLE_DEVICES', 'unset')}",
        flush=True,
    )

    results: dict[str, dict[int, tuple[str, str, str]]] = {}
    dispatches: dict[str, dict[int, str]] = {}
    runs = (("A1", "A"), ("B1", "B"), ("B2", "B"), ("A2", "A"))
    for label, arm in runs:
        env = base_env.copy()
        if arm == "A":
            env["STRATA_SCORES_THREAD"] = "0"
        else:
            env.pop("STRATA_SCORES_THREAD", None)
        print(f"\n===== {label}: {'forced warp' if arm == 'A' else 'build default (override unset)'} =====", flush=True)
        completed = subprocess.run(
            [str(binary), str(args.context), str(args.queries), str(args.repetitions)],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        print(completed.stdout, end="", flush=True)
        if completed.returncode != 0:
            print(f"{label} failed with exit status {completed.returncode}", file=sys.stderr)
            return completed.returncode

        found: dict[int, tuple[str, str, str]] = {}
        for match in FINGERPRINT.finditer(completed.stdout):
            device = int(match.group("device"))
            found[device] = (match.group("score"), match.group("ids"), match.group("attention"))
        if not found:
            print(f"{label}: no sm_70 fingerprint lines were produced", file=sys.stderr)
            return 1
        results[label] = found

        paths: dict[int, str] = {}
        for match in DISPATCH.finditer(completed.stdout):
            paths[int(match.group("device"))] = match.group("dispatch")
        dispatches[label] = paths

    devices = set(results["A1"])
    if any(set(found) != devices for found in results.values()):
        print("visible sm_70 device set changed between runs; cannot compare arms", file=sys.stderr)
        return 1

    failed = False
    for device in sorted(devices):
        a1, a2 = results["A1"][device], results["A2"][device]
        b1, b2 = results["B1"][device], results["B2"][device]
        a_repro = a1 == a2
        b_repro = b1 == b2
        ab_match = a1 == b1
        print(f"device={device} A_repro={'PASS' if a_repro else 'FAIL'} A1={a1} A2={a2}")
        print(f"device={device} B_repro={'PASS' if b_repro else 'FAIL'} B1={b1} B2={b2}")
        print(f"device={device} A_vs_B={'MATCH' if ab_match else 'DIFFER'} A={a1} B={b1}")
        if not a_repro or not b_repro:
            failed = True
        default_paths = {dispatches[label].get(device, "unknown") for label in ("B1", "B2")}
        print(f"device={device} build_default_dispatch={','.join(sorted(default_paths))}")

    if failed:
        print("RESULT=FAIL: at least one arm is not reproducible across its two runs", file=sys.stderr)
        return 1
    print("RESULT=PASS: fingerprints are reproducible within each arm; A-vs-B differences are characterization only")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
