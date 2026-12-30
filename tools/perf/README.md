# tools/perf — opt-in launch profiles for isolated measurement windows

These files are **not used by any default path**. Nothing here changes engine
defaults, the single-card path, existing launch profiles or aliases, or the
PR #22 invariants. They exist so an operator can run a clearly-labelled,
reversible measurement window on dedicated hardware.

## muse-fast-4gpu.launch.json

A copy of the `muse-glimmer-4gpu` launch profile (Meta Muse-Glimmer 1.5 30B
Q8_0 on 4x Tesla V100-SXM2-32GB, sm_70) for an isolated A/B measurement of the
opt-in Glimmer speed flags. Differences from the source profile:

| Field | muse-glimmer-4gpu | muse-fast-4gpu |
|---|---|---|
| name / aliases | `muse-glimmer-4gpu` / `qwen,muse,...` | `muse-fast-4gpu` / `muse-fast,muse-fast-4gpu,muse-glimmer-fast` (new names only; no existing alias is touched) |
| `--capacity` | 262144 | **524288** |
| env `GLIMMER_EXPERIMENTAL_MULTI_GPU_BATCH` | 1 | 1 (unchanged; required for 3-4 GPUs) |
| env `GLIMMER_EXPERIMENTAL_BATCH_RADIX_READ` | 1 | 1 (unchanged) |
| env `GLIMMER_EXPERIMENTAL_VOLTA_PAGED_SPLITK` | – | **1** (opt-in; engine default false, `glimmer_runtime_flags.hpp:294,436`) |
| env `GLIMMER_EXPERIMENTAL_STAGE_PIPELINE` | – | **1** (opt-in; default false, `glimmer_runtime_flags.hpp:295,437`) |
| env `GLIMMER_EXPERIMENTAL_STAGE_GRAPHS` | – | **1** (opt-in; default false, `glimmer_runtime_flags.hpp:296,438`) |
| `api_key` | set (private file) | **null** — the template never carries a secret; the server-side installer inherits the key from the existing private profile in-process and never prints it |

Engine binary, model files, tokenizer, sampling and `--parallel 8` /
`--kv auto` / draft / mmproj arguments are unchanged copies of the source
profile. The engine referenced is the hardware-accepted PR #22 base binary
(`muse-engine-57b3c7a9`, sha256 `d6b997f0cfe9ffa000e4911f3731545e874cd1791d654fcd1a92e9be4aeef978`);
all five flags above exist with identical names and defaults in that base
(`glimmer_runtime_flags.hpp:292-296,434-438` there and at merge barrier
`b0355d0c`).

### VRAM budget for `--capacity 524288` [static calculation, not measured]

Constants from `glimmer_planner.hpp` (K+V q8_0 = 544 B/token/layer, 13 global
layers, 64-token pages) and the prod start log of 29.12 (262144: global KV
~14.2 GiB VRAM, ~50.6 GiB of 128 GiB used, 16-25 GiB free per GPU):

- global KV q8_0 at 524288 x 8 slots: 27.62 GiB (vs 13.81 GiB at 262144,
  delta +13.81 GiB total, **+3.45 GiB per GPU**);
- projected total: ~64.4 GiB of 128 GiB, inside the 110 GiB measurement gate;
- per-GPU free after the delta stays >= ~16.7 GiB, so `res_global=13/13`
  (all global KV pages in VRAM, `host_mib=0`) should hold.

The start log must confirm this (`paged KV plan`, `res_global`,
`avail_for_pages`); if residency drops, the window is invalid for a 524288
claim and the measurement must be repeated at 262144 or stopped.

### Honest scope note: what the isolated probes can and cannot show

- `GLIMMER_EXPERIMENTAL_VOLTA_PAGED_SPLITK` changes the paged-attention
  dispatch grid for every batch size, so a single sequential request measures
  it.
- `GLIMMER_EXPERIMENTAL_STAGE_PIPELINE` requires `padded_rows >= 8` and
  `% 4 == 0` (`glimmer_stage_pipeline.hpp:19-21`) and
  `GLIMMER_EXPERIMENTAL_STAGE_GRAPHS` requires `B == 4`
  (`glimmer_engine.cu:9471-9475`). With one sequential probe request
  (`B_exec = 1`) **both stay dormant** — they are set in the profile for
  batched operation, but an isolated single-request window cannot show an
  effect from them. Any claim about them needs a concurrency >= 4/8 run,
  which is out of scope for this profile's measurement script.
- No number in this directory is a measurement. Run
  `perf-ab-v0246.sh` (prepared separately for the alt-srv window) to produce
  them; it always rolls prod back to `qwen4-q4-head-p8` afterwards.

### Installing on a measurement host

The profile is consumed as a launch run config at
`~/.local/state/strata/launch/muse-fast-4gpu.json`. The prepared window script
installs it there from the live `muse-glimmer-4gpu.json` (inheriting the
private `api_key` without printing it), applies the overrides above, arms the
existing deadman, isolates `:5002` with iptables, measures, and runs
`/usr/local/sbin/strata-rollback-muse.sh` unconditionally at the end.
