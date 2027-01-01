#!/usr/bin/env bash
# Isolated compile+host-test check for perf/glimmer-adaptive-splitk (commit d676592d4
# on top of c235483bc) on new-srv. Mirrors glimmer-fast-all-check.sh.
# Runs entirely in Docker (nvidia/cuda:12.9.1-devel-ubuntu24.04), outside any production tree.
set -u

WANT_SHA="db1bb5502"
WORKDIR="/root/glimmer-check-adaptive-splitk"
JOBS="${JOBS:-3}"
IMAGE="nvidia/cuda:12.9.1-devel-ubuntu24.04"
SRC="$WORKDIR/Strata"
LOGDIR="$WORKDIR/logs"
BUNDLE="$WORKDIR/adaptive-splitk.bundle"
mkdir -p "$LOGDIR"

echo "== adaptive-splitk check: want=$WANT_SHA jobs=$JOBS =="

if [ ! -d "$SRC/.git" ]; then
  git clone /root/glimmer-check-fast-all/Strata "$SRC" || { echo "ERROR: local clone failed"; exit 2; }
fi
git -C "$SRC" fetch "$BUNDLE" 'refs/heads/perf/glimmer-adaptive-splitk:refs/bundle/adaptive-splitk' \
  || { echo "ERROR: bundle fetch failed"; exit 2; }
git -C "$SRC" checkout --force --detach refs/bundle/adaptive-splitk || exit 2
SHA="$(git -C "$SRC" rev-parse HEAD)"
echo "== checked out: $SHA =="
case "$SHA" in "$WANT_SHA"*) ;; *) echo "ERROR: SHA mismatch (want $WANT_SHA)"; exit 3;; esac
grep -q 'GLIMMER_EXPERIMENTAL_ADAPTIVE_SMEM_SPLITK' "$SRC/engine/src/glimmer/glimmer_runtime_flags.hpp" || { echo "ERROR: adaptive flag missing"; exit 4; }
echo "== adaptive flag present =="
rm -rf "$SRC/build"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
  echo "== pulling $IMAGE =="; docker pull "$IMAGE" || exit 2
fi

STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOG="$LOGDIR/build-${SHA:0:10}-$STAMP.log"
CN="glimmer-adaptive-splitk-check-$STAMP"
trap 'docker rm -f "$CN" >/dev/null 2>&1 || true' EXIT
T0=$SECONDS
echo "== log: $LOG =="

docker run --rm -i --name "$CN" \
  -v "$SRC:/work" -v /root/glimmer-check/.ccache:/ccache \
  -w /work -e CCACHE_DIR=/ccache -e DEBIAN_FRONTEND=noninteractive \
  "$IMAGE" bash -uo pipefail -s <<EOF 2>&1 | tee "$LOG"
apt-get update -qq
apt-get install -y -qq --no-install-recommends git ca-certificates cmake ninja-build ccache python3 >/dev/null
cmake --version | head -1
nvcc --version | tail -2
echo "== configure =="
CONFIG_RC=0
cmake -S engine/src/glimmer -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DCMAKE_CUDA_STANDARD=20 -DCMAKE_CUDA_STANDARD_REQUIRED=ON -DCMAKE_C_COMPILER_LAUNCHER=ccache -DCMAKE_CXX_COMPILER_LAUNCHER=ccache -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache || CONFIG_RC=\$?
echo "== configure exit: \$CONFIG_RC =="
[ "\$CONFIG_RC" = "0" ] || exit \$CONFIG_RC
echo "== build =="
BUILD_RC=0
cmake --build build --target strata-glimmer glimmer_multigpu_tests glimmer_runtime_flags_tests glimmer_unit_tests --parallel ${JOBS} -- -k 0 || BUILD_RC=\$?
echo "== build exit: \$BUILD_RC =="
[ "\$BUILD_RC" = "0" ] || exit \$BUILD_RC
echo "== sha256 binaries =="
sha256sum build/strata-glimmer build/glimmer_multigpu_tests build/glimmer_runtime_flags_tests build/glimmer_unit_tests
echo "== run glimmer_multigpu_tests =="
set +e
./build/glimmer_multigpu_tests
MULTIGPU_RC=\$?
echo "== glimmer_multigpu_tests exit: \$MULTIGPU_RC =="
echo "== run glimmer_runtime_flags_tests (MALLOC_CHECK_=3) =="
MALLOC_CHECK_=3 ./build/glimmer_runtime_flags_tests
FLAGS_RC=\$?
echo "== glimmer_runtime_flags_tests exit: \$FLAGS_RC =="
echo "== run ctest glimmer_unit_tests (skips without GPU) =="
ctest --test-dir build -R glimmer_unit_tests --output-on-failure
UNIT_RC=\$?
echo "== glimmer_unit_tests ctest exit: \$UNIT_RC =="
echo "== check_no_mmq.py build/glimmer_unit_tests =="
python3 tools/check_no_mmq.py build/glimmer_unit_tests
MMQ_RC=\$?
echo "== check_no_mmq exit: \$MMQ_RC =="
echo "== check_no_ggml.py --sources =="
python3 tools/check_no_ggml.py --sources
GGML_RC=\$?
echo "== check_no_ggml exit: \$GGML_RC =="
echo "== ccache stats =="
ccache -s | head -8
echo "== SUMMARY multigpu=\$MULTIGPU_RC flags=\$FLAGS_RC unit=\$UNIT_RC mmq=\$MMQ_RC ggml=\$GGML_RC =="
exit \$(( MULTIGPU_RC + FLAGS_RC + UNIT_RC + MMQ_RC + GGML_RC ))
EOF
RC=${PIPESTATUS[0]}

MINS=$(( (SECONDS - T0) / 60 )); SECS=$(( (SECONDS - T0) % 60 ))
echo "== overall exit: $RC | wall clock: ${MINS}m${SECS}s =="
echo "== full log: $LOG =="
exit "$RC"