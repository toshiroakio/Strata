#!/usr/bin/env bash
# Three separate-process ABBA cycles for the 4xV100 PLE comparison.
# Usage:
#   STRATA_PLE_MULTIROOT_MANIFEST=/data/ple/manifest.json \
#     docs/research/v100-ple-multiroot-run.sh -- ./build/bin/strata-cli <production args>
set -euo pipefail

: "\${STRATA_PLE_MULTIROOT_MANIFEST:?set STRATA_PLE_MULTIROOT_MANIFEST to the validated manifest}"
OUT_DIR="\${OUT_DIR:-ple-multiroot-abba-$(date -u +%Y%m%dT%H%M%SZ)}"
CYCLES="\${CYCLES:-3}"

if [[ \${1:-} != "--" || $# -lt 2 ]]; then
  echo "usage: STRATA_PLE_MULTIROOT_MANIFEST=/path/manifest.json $0 -- <workload-command> [args...]" >&2
  exit 2
fi
shift
COMMAND=("$@")

for tool in nvidia-smi awk sed date ps; do
  command -v "$tool" >/dev/null 2>&1 || { echo "missing required tool: $tool" >&2; exit 2; }
done
mkdir -p "$OUT_DIR"
printf 'cycle\tarm\trun_dir\texit_code\n' > "$OUT_DIR/index.tsv"

sample_process() {
  local pid="$1" out="$2"
  printf 'epoch\telapsed_s\tVmRSS_kB\tVmHWM_kB\tminflt\tmajflt\tvoluntary_ctxt\tnonvoluntary_ctxt\tcpu_pct\n' > "$out"
  local start now elapsed status stat_tail minflt majflt vol nonvol cpu rss hwm
  start=$(date +%s)
  while kill -0 "$pid" 2>/dev/null; do
    now=$(date +%s)
    elapsed=$((now-start))
    status="/proc/$pid/status"
    if [[ -r "$status" ]]; then
      rss=$(awk '/^VmRSS:/ {print $2}' "$status")
      hwm=$(awk '/^VmHWM:/ {print $2}' "$status")
      vol=$(awk '/^voluntary_ctxt_switches:/ {print $2}' "$status")
      nonvol=$(awk '/^nonvoluntary_ctxt_switches:/ {print $2}' "$status")
      stat_tail=$(sed 's/^[0-9][0-9]* (.*) //' "/proc/$pid/stat" 2>/dev/null || true)
      read -r minflt majflt < <(awk '{print $8, $10}' <<< "$stat_tail")
      cpu=$(ps -p "$pid" -o %cpu= 2>/dev/null | tr -d ' ' || true)
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$now" "$elapsed" "\${rss:-0}" "\${hwm:-0}" "\${minflt:-0}" "\${majflt:-0}" \
        "\${vol:-0}" "\${nonvol:-0}" "\${cpu:-0}" >> "$out"
    fi
    sleep 1
  done
}

run_one() {
  local cycle="$1" arm="$2" run_dir="$3" rc pid gpu_pid sampler_pid
  mkdir -p "$run_dir"
  printf 'cycle=%s arm=%s command=' "$cycle" "$arm" > "$run_dir/meta.txt"
  printf '%q ' "\${COMMAND[@]}" >> "$run_dir/meta.txt"
  printf '\nmanifest=%s\n' "$STRATA_PLE_MULTIROOT_MANIFEST" >> "$run_dir/meta.txt"

  if [[ "$arm" == "A" ]]; then
    env -u STRATA_PLE_MULTIROOT -u STRATA_PLE_MULTIROOT_MANIFEST \
      "\${COMMAND[@]}" > "$run_dir/stdout.log" 2> "$run_dir/stderr.log" &
  else
    env STRATA_PLE_MULTIROOT=1 STRATA_PLE_MULTIROOT_MANIFEST="$STRATA_PLE_MULTIROOT_MANIFEST" \
      "\${COMMAND[@]}" > "$run_dir/stdout.log" 2> "$run_dir/stderr.log" &
  fi
  pid=$!

  nvidia-smi dmon -s pucvmet -d 1 > "$run_dir/gpu-dmon.tsv" 2>&1 &
  gpu_pid=$!
  sample_process "$pid" "$run_dir/process.tsv" &
  sampler_pid=$!

  set +e
  wait "$pid"
  rc=$?
  set -e
  kill "$sampler_pid" "$gpu_pid" 2>/dev/null || true
  wait "$sampler_pid" 2>/dev/null || true
  wait "$gpu_pid" 2>/dev/null || true
  printf '%s\n' "$rc" > "$run_dir/exit-code.txt"
  printf '%s\t%s\t%s\t%s\n' "$cycle" "$arm" "$run_dir" "$rc" >> "$OUT_DIR/index.tsv"
  if [[ "$rc" -ne 0 ]]; then
    echo "workload failed: cycle=$cycle arm=$arm exit=$rc (see $run_dir)" >&2
    return "$rc"
  fi
}

for ((cycle=1; cycle<=CYCLES; ++cycle)); do
  for arm in A B B A; do
    run_one "$cycle" "$arm" "$OUT_DIR/cycle-$cycle-$arm-$(date +%s%N)"
  done
done

echo "ABBA runs complete; archive $OUT_DIR and compare all A/B runs."
