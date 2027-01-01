#undef NDEBUG

#include "glimmer_adaptive_splitk.hpp"
#include "glimmer_admission.hpp"
#include "glimmer_kv_pool.hpp"
#include "glimmer_runtime_flags.hpp"
#include "glimmer_stage_pipeline.hpp"
#include "glimmer_dflash_batch_state.hpp"

#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

// Per-test failure accounting: CHECK records a failed expectation and keeps
// running, so one bad expectation cannot silence the remaining tests behind a
// SIGABRT (the previous assert() aborted the whole binary on the first
// failure, hiding every test after it). main() reports [PASS]/[FAIL] per test
// and exits nonzero when any check failed.
static int g_check_failures = 0; // failures inside the test currently running
static int g_total_failures = 0; // failures across all tests

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            ++g_check_failures;                                              \
            ++g_total_failures;                                              \
            std::fprintf(stderr, "[FAIL] %s:%d: CHECK(%s) failed\n",         \
                         __FILE__, __LINE__, #cond);                         \
        }                                                                    \
    } while (0)

namespace {

using strata::glimmer::AdmissionPolicy;
using strata::glimmer::DraftDevicePref;
using strata::glimmer::GlimmerRuntimeFlags;
using strata::glimmer::KvPrepareResult;
using strata::glimmer::SharedKvPageCore;
using strata::glimmer::SpecMode;
using strata::glimmer::VisionFastMode;
using strata::glimmer::normalize_flags;
using strata::glimmer::parse_draft_device_pref;
using strata::glimmer::parse_env_bool;
using strata::glimmer::parse_env_double;
using strata::glimmer::parse_env_int;
using strata::glimmer::parse_env_int_clamped;
using strata::glimmer::parse_env_int_clamped_opt;
using strata::glimmer::parse_env_int_strict;
using strata::glimmer::parse_env_tristate;
using strata::glimmer::parse_spec_mode;
using strata::glimmer::parse_tc16_bm;
using strata::glimmer::parse_tiles70_warps;
using strata::glimmer::make_stage_pipeline_plan;
using strata::glimmer::resolve_admit_policy_value;
using strata::glimmer::solo_slot0_reclaim_allowed;

// Compile-time checks prove pure-host constexpr friendliness.
static_assert(parse_env_bool("true", false));
static_assert(!parse_env_bool("false", true));
static_assert(parse_env_bool("1", false));
static_assert(!parse_env_bool("0", true));
static_assert(parse_env_bool("ON", false));
static_assert(!parse_env_bool("OFF", true));
static_assert(parse_env_bool("Yes", false));
static_assert(!parse_env_bool("No", true));
static_assert(parse_env_bool(nullptr, true));
static_assert(!parse_env_bool("", false));
static_assert(parse_env_bool("garbage", true));

static_assert(parse_env_tristate(nullptr) == -1);
static_assert(parse_env_tristate("") == -1);
static_assert(parse_env_tristate("auto") == -1);
static_assert(parse_env_tristate("0") == 0);
static_assert(parse_env_tristate("false") == 0);
static_assert(parse_env_tristate("1") == 1);
static_assert(parse_env_tristate("true") == 1);

static_assert(parse_env_int("42", 1, 64, 7) == 42);
static_assert(parse_env_int("true", 1, 64, 7) == 7);
static_assert(parse_env_int("false", 0, 64, 7) == 7);
static_assert(parse_env_int_clamped("true", 1, 64, 32) == 32);
static_assert(parse_env_int_clamped("0", 1, 64, 32) == 1);
static_assert(parse_env_int_clamped("999", 1, 64, 32) == 64);

static_assert(parse_tc16_bm("16") == 16);
static_assert(parse_tc16_bm("32") == 32);
static_assert(parse_tc16_bm("64") == 64);
static_assert(parse_tc16_bm("48") == 0);
static_assert(parse_tc16_bm("true") == 0);

static_assert(parse_tiles70_warps("4") == 4);
static_assert(parse_tiles70_warps("8") == 8);
static_assert(parse_tiles70_warps("16") == 16);
static_assert(parse_tiles70_warps("12") == 8);
static_assert(parse_tiles70_warps("true") == 8);

static_assert(parse_spec_mode("ze") == SpecMode::Ze);
static_assert(parse_spec_mode("ZE") == SpecMode::Ze);
static_assert(parse_spec_mode("default") == SpecMode::Default);
static_assert(parse_draft_device_pref("tail") == DraftDevicePref::Tail);
static_assert(parse_draft_device_pref("TAIL") == DraftDevicePref::Tail);
static_assert(parse_draft_device_pref("0") == DraftDevicePref::Dev0);
static_assert(parse_draft_device_pref("1") == DraftDevicePref::Auto);

struct EnvEntry {
    const char* key;
    const char* val;
};

template <std::size_t N>
auto make_lookup(const EnvEntry (&entries)[N]) {
    return [&entries](const char* key) -> const char* {
        for (std::size_t i = 0; i < N; ++i) {
            if (std::strcmp(entries[i].key, key) == 0) return entries[i].val;
        }
        return nullptr;
    };
}

void test_scalar_parsers() {
    CHECK(parse_env_bool("true", false));
    CHECK(parse_env_bool("TRUE", false));
    CHECK(parse_env_bool("1", false));
    CHECK(!parse_env_bool("false", true));
    CHECK(!parse_env_bool("FALSE", true));
    CHECK(!parse_env_bool("0", true));
    CHECK(parse_env_bool("maybe", true));
    CHECK(!parse_env_bool("maybe", false));

    int out = -99;
    CHECK(!parse_env_int_strict(nullptr, -10, 10, out));
    CHECK(!parse_env_int_strict("", -10, 10, out));
    CHECK(!parse_env_int_strict("true", 0, 10, out));
    CHECK(!parse_env_int_strict("false", 0, 10, out));
    CHECK(!parse_env_int_strict(" 5", 0, 10, out));
    CHECK(!parse_env_int_strict("5 ", 0, 10, out));
    CHECK(!parse_env_int_strict("5x", 0, 10, out));
    CHECK(!parse_env_int_strict("99999999999999999999", std::numeric_limits<int>::min(),
                                 std::numeric_limits<int>::max(), out));
    CHECK(!parse_env_int_strict("-99999999999999999999", std::numeric_limits<int>::min(),
                                 std::numeric_limits<int>::max(), out));
    CHECK(!parse_env_int_strict("11", 0, 10, out));
    CHECK(!parse_env_int_strict("-1", 0, 10, out));
    CHECK(parse_env_int_strict("0", 0, 10, out) && out == 0);
    CHECK(parse_env_int_strict("+7", 0, 10, out) && out == 7);
    CHECK(parse_env_int_strict("-2147483648", std::numeric_limits<int>::min(),
                                std::numeric_limits<int>::max(), out) &&
           out == std::numeric_limits<int>::min());
    CHECK(parse_env_int_strict("2147483647", std::numeric_limits<int>::min(),
                                std::numeric_limits<int>::max(), out) &&
           out == std::numeric_limits<int>::max());
    CHECK(!parse_env_int_strict("2147483648", std::numeric_limits<int>::min(),
                                 std::numeric_limits<int>::max(), out));
    CHECK(!parse_env_int_strict("-2147483649", std::numeric_limits<int>::min(),
                                 std::numeric_limits<int>::max(), out));

    int clamped = 123;
    CHECK(!parse_env_int_clamped_opt("true", 1, 64, clamped) && clamped == 123);
    CHECK(!parse_env_int_clamped_opt("", 1, 64, clamped) && clamped == 123);
    CHECK(parse_env_int_clamped_opt("-5", 1, 64, clamped) && clamped == 1);
    CHECK(parse_env_int_clamped_opt("128", 1, 64, clamped) && clamped == 64);
    CHECK(parse_env_int_clamped_opt("24", 1, 64, clamped) && clamped == 24);
    CHECK(!parse_env_int_clamped_opt("10", 64, 1, clamped));

    CHECK(std::fabs(parse_env_double("16.5", 4.0, 0.0) - 16.5) < 1e-9);
    CHECK(parse_env_double("3.99", 4.0, 0.0) == 0.0);
    CHECK(parse_env_double("true", 4.0, 0.0) == 0.0);
    CHECK(parse_env_double("nan", 4.0, 0.0) == 0.0);
    CHECK(parse_env_double("inf", 4.0, 0.0) == 0.0);
    CHECK(parse_env_double("0x10", 4.0, 0.0) == 0.0);
    CHECK(parse_env_double(" 12.0", 4.0, 0.0) == 0.0);
    CHECK(parse_env_double("12.0gb", 4.0, 0.0) == 0.0);
    CHECK(parse_env_double(nullptr, 4.0, 0.0) == 0.0);
}

void test_defaults() {
    auto empty = [](const char*) -> const char* { return nullptr; };
    const GlimmerRuntimeFlags f = GlimmerRuntimeFlags::from_env(empty);

    // v0.2.38 defaults
    CHECK(f.kv_split);
    CHECK(!f.fast_exp2);
    CHECK(!f.no_tc16);
    CHECK(!f.profile_ops);
    CHECK(!f.profile);
    CHECK(f.kv_splits_t1 == 64 && !f.has_kv_splits_t1);
    CHECK(f.kv_splits_t16 == 32 && !f.has_kv_splits_t16);
    CHECK(f.spec_mode == SpecMode::Default && !f.ze_spec());
    CHECK(f.tc16_bm_mode == 0);
    CHECK(f.kv_resident_override == -1);
    CHECK(f.vram_gib_cap == 0.0);
    CHECK(f.kv_flash_fp32_override == -1);
    CHECK(f.sm61_dp4a_override == -1);
    CHECK(f.prefill_chunk == 0);
    CHECK(f.suffix);
    CHECK(!f.bf16_prefill);
    CHECK(!f.prefill_mxfp8 && f.prefill_mxfp8_override == -1);
    CHECK(f.tap_pinned_override == -1);
    CHECK(!f.disable_iq_repack);
    CHECK(!f.disable_sm86_tiled);
    CHECK(f.fuse_q8_epi);
    CHECK(f.pf_q8tile);
    CHECK(f.nc_deq_mib == -1);
    CHECK(f.draft_device == DraftDevicePref::Auto);
    CHECK(!f.muse_vision_cpu);
    CHECK(f.ncxv_threads == 0 && !f.ncxv_threads_invalid);

    // Opt-in perf flags default OFF
    CHECK(!f.q4k_group_repack && f.q4k_group_repack_override == -1);
    CHECK(!f.kvq_tc_split && f.kvq_tc_split_override == -1);
    CHECK(!f.sm86_int8_prefill);
    CHECK(!f.batch_sync_consolidate);
    CHECK(!f.batch_radix_read);
    CHECK(!f.volta_paged_splitk);
    CHECK(!f.adaptive_smem_splitk);
    CHECK(!f.paged_prefill70);
    CHECK(!f.stage_pipeline);
    CHECK(!f.stage_graphs);
    // Experimental continuous-batch prefill knobs default OFF.
    CHECK(f.batch_prefill_chunk == 0);
    CHECK(!f.batch_gpu_embed);
    CHECK(!f.batch_dflash);
    CHECK(!f.vision_gpu_fast);
    CHECK(!f.vision_gpu_resident);
    CHECK(f.vision_fast_mode() == VisionFastMode::Off);

    // Volta sm_70 defaults
    CHECK(f.pack_q4k);
    CHECK(f.tiles70);
    CHECK(f.v70_blocks == GlimmerRuntimeFlags::kDefaultV70Blocks);
    CHECK(f.tiles70_warps == 8);
}

void test_all_env_vars_parsed() {
    const EnvEntry entries[] = {
        {"GLIMMER_KV_SPLIT", "false"},
        {"GLIMMER_FAST_EXP2", "true"},
        {"GLIMMER_NO_TC16", "1"},
        {"GLIMMER_PROFILE_OPS", "on"},
        {"GLIMMER_PROFILE", "yes"},
        {"GLIMMER_KV_SPLITS_T1", "16"},
        {"GLIMMER_KV_SPLITS_T16", "99"},
        {"GLIMMER_SPEC_MODE", "ze"},
        {"GLIMMER_TC16_BM", "32"},
        {"GLIMMER_KV_RESIDENT", "20"},
        {"GLIMMER_VRAM_GIB", "15.5"},
        {"GLIMMER_KV_FLASH_FP32", "true"},
        {"GLIMMER_SM61_DP4A", "false"},
        {"GLIMMER_PREFILL_CHUNK", "2048"},
        {"GLIMMER_SUFFIX", "0"},
        {"GLIMMER_BF16_PREFILL", "1"},
        {"GLIMMER_PREFILL_MXFP8", "true"},
        {"GLIMMER_TAP_PINNED", "1"},
        {"GLIMMER_DISABLE_IQ_REPACK", "true"},
        {"GLIMMER_DISABLE_SM86_TILED", "1"},
        {"GLIMMER_FUSE_Q8_EPI", "false"},
        {"GLIMMER_PF_Q8TILE", "off"},
        {"GLIMMER_NC_DEQ_MIB", "48"},
        {"GLIMMER_DRAFT_DEVICE", "tail"},
        {"MUSE_VISION_CPU", "true"},
        {"NCXV_THREADS", "6"},
        {"GLIMMER_Q4K_GROUP_REPACK", "1"},
        {"GLIMMER_KVQ_TC_SPLIT", "true"},
        {"GLIMMER_SM86_INT8_PREFILL", "1"},
        {"GLIMMER_BATCH_SYNC_CONSOLIDATE", "ON"},
        {"GLIMMER_EXPERIMENTAL_BATCH_RADIX_READ", "ON"},
        {"GLIMMER_EXPERIMENTAL_VOLTA_PAGED_SPLITK", "ON"},
        {"GLIMMER_EXPERIMENTAL_ADAPTIVE_SMEM_SPLITK", "ON"},
        {"GLIMMER_EXPERIMENTAL_PAGED_PREFILL70", "ON"},
        {"GLIMMER_EXPERIMENTAL_STAGE_PIPELINE", "ON"},
        {"GLIMMER_EXPERIMENTAL_STAGE_GRAPHS", "ON"},
        {"GLIMMER_EXPERIMENTAL_BATCH_PREFILL_CHUNK", "1024"},
        {"GLIMMER_EXPERIMENTAL_BATCH_GPU_EMBED", "ON"},
        {"GLIMMER_EXPERIMENTAL_BATCH_DFLASH", "ON"},
        {"GLIMMER_VISION_GPU_FAST", "true"},
        {"GLIMMER_VISION_GPU_RESIDENT", "1"},
        {"GLIMMER_PACK_Q4K", "false"},
        {"GLIMMER_TILES70", "0"},
        {"GLIMMER_V70_BLOCKS", "160"},
        {"GLIMMER_TILES70_WARPS", "16"},
    };
    const GlimmerRuntimeFlags f = GlimmerRuntimeFlags::from_env(make_lookup(entries));

    CHECK(!f.kv_split);
    CHECK(f.fast_exp2);
    CHECK(f.no_tc16);
    CHECK(f.profile_ops);
    CHECK(f.profile);
    CHECK(f.kv_splits_t1 == 16 && f.has_kv_splits_t1);
    CHECK(f.kv_splits_t16 == 64 && f.has_kv_splits_t16);
    CHECK(f.spec_mode == SpecMode::Ze && f.ze_spec());
    CHECK(f.tc16_bm_mode == 32);
    CHECK(f.kv_resident_override == 13);
    CHECK(std::fabs(f.vram_gib_cap - 15.5) < 1e-9);
    CHECK(f.kv_flash_fp32_override == 1);
    CHECK(f.sm61_dp4a_override == 0);
    CHECK(f.prefill_chunk == 2048);
    CHECK(!f.suffix);
    CHECK(f.bf16_prefill);
    CHECK(f.prefill_mxfp8 && f.prefill_mxfp8_override == 1);
    CHECK(f.tap_pinned_override == 1);
    CHECK(f.disable_iq_repack);
    CHECK(f.disable_sm86_tiled);
    CHECK(!f.fuse_q8_epi);
    CHECK(!f.pf_q8tile);
    CHECK(f.nc_deq_mib == 48);
    CHECK(f.draft_device == DraftDevicePref::Tail);
    CHECK(f.muse_vision_cpu);
    CHECK(f.ncxv_threads == 6 && !f.ncxv_threads_invalid);

    CHECK(f.q4k_group_repack && f.q4k_group_repack_override == 1);
    CHECK(f.kvq_tc_split && f.kvq_tc_split_override == 1);
    CHECK(f.sm86_int8_prefill);
    CHECK(f.batch_sync_consolidate);
    CHECK(f.batch_radix_read);
    CHECK(f.volta_paged_splitk);
    CHECK(f.adaptive_smem_splitk);
    CHECK(f.paged_prefill70);
    CHECK(f.stage_pipeline);
    CHECK(f.stage_graphs);
    CHECK(f.batch_prefill_chunk == 1024);
    CHECK(f.batch_gpu_embed);
    CHECK(f.batch_dflash);
    CHECK(f.vision_gpu_fast);
    CHECK(f.vision_gpu_resident);
    CHECK(f.vision_fast_mode() == VisionFastMode::Resident);

    CHECK(!f.pack_q4k);
    CHECK(!f.tiles70);
    CHECK(f.v70_blocks == 160);
    CHECK(f.tiles70_warps == 16);
}

void test_bad_bool_words_and_vision_modes() {
    // Regression guard: "true" passed to integer env vars must never turn into 0 via atoi.
    const EnvEntry entries[] = {
        {"GLIMMER_KV_SPLITS_T1", "true"},
        {"GLIMMER_KV_SPLITS_T16", "false"},
        {"GLIMMER_KV_RESIDENT", "true"},
        {"GLIMMER_PREFILL_CHUNK", "true"},
        {"GLIMMER_NC_DEQ_MIB", "true"},
        {"GLIMMER_V70_BLOCKS", "true"},
        {"GLIMMER_TILES70_WARPS", "true"},
        {"NCXV_THREADS", "0"},
        {"GLIMMER_VISION_GPU_FAST", "false"},
        {"GLIMMER_EXPERIMENTAL_VOLTA_PAGED_SPLITK", "false"},
        {"GLIMMER_EXPERIMENTAL_ADAPTIVE_SMEM_SPLITK", "false"},
        {"GLIMMER_EXPERIMENTAL_BATCH_RADIX_READ", "false"},
        {"GLIMMER_EXPERIMENTAL_STAGE_PIPELINE", "false"},
        // Int-typed override: a bool word must fall back to 0 (off), never atoi garbage.
        {"GLIMMER_EXPERIMENTAL_BATCH_PREFILL_CHUNK", "true"},
        {"GLIMMER_VISION_GPU_RESIDENT", "true"},
        {"GLIMMER_DRAFT_DEVICE", "0"},
    };
    const GlimmerRuntimeFlags f = GlimmerRuntimeFlags::from_env(make_lookup(entries));
    CHECK(f.kv_splits_t1 == 64 && !f.has_kv_splits_t1);
    CHECK(f.kv_splits_t16 == 32 && !f.has_kv_splits_t16);
    CHECK(f.kv_resident_override == -1);
    CHECK(f.prefill_chunk == 0);
    CHECK(f.nc_deq_mib == -1);
    CHECK(f.v70_blocks == GlimmerRuntimeFlags::kDefaultV70Blocks);
    CHECK(f.tiles70_warps == 8);
    CHECK(f.ncxv_threads == 0 && f.ncxv_threads_invalid);
    CHECK(f.vision_fast_mode() == VisionFastMode::Off);
    CHECK(!f.stage_pipeline);
    CHECK(!f.batch_radix_read);
    CHECK(f.batch_prefill_chunk == 0);
    CHECK(f.draft_device == DraftDevicePref::Dev0);

    // Stream2Slot mode when fast=1 and resident=0.
    const EnvEntry stream_entries[] = {
        {"GLIMMER_VISION_GPU_FAST", "1"},
        {"GLIMMER_VISION_GPU_RESIDENT", "0"},
    };
    const GlimmerRuntimeFlags fs = GlimmerRuntimeFlags::from_env(make_lookup(stream_entries));
    CHECK(fs.vision_fast_mode() == VisionFastMode::Stream2Slot);
}

void test_normalize_clamping() {
    GlimmerRuntimeFlags f;
    f.kv_splits_t1 = 0;
    f.kv_splits_t16 = 999;
    f.tc16_bm_mode = 24;
    f.kv_resident_override = 42;
    f.vram_gib_cap = 2.0;
    f.kv_flash_fp32_override = 9;
    f.sm61_dp4a_override = -5;
    f.prefill_chunk = 16;
    f.batch_prefill_chunk = 8;
    f.tap_pinned_override = 2;
    f.nc_deq_mib = 999999;
    f.ncxv_threads = -3;
    f.v70_blocks = 0;
    f.tiles70_warps = 3;

    normalize_flags(f);
    CHECK(f.kv_splits_t1 == 1);
    CHECK(f.kv_splits_t16 == 64);
    CHECK(f.tc16_bm_mode == 0);
    CHECK(f.kv_resident_override == 13);
    CHECK(f.vram_gib_cap == 0.0);
    CHECK(f.kv_flash_fp32_override == -1);
    CHECK(f.sm61_dp4a_override == -1);
    CHECK(f.prefill_chunk == 64);
    // Batch chunk floor: below-minimum positive values clamp up to kMinPrefillChunk.
    CHECK(f.batch_prefill_chunk == 64);
    CHECK(f.tap_pinned_override == -1);
    CHECK(f.nc_deq_mib == 16384);
    CHECK(f.ncxv_threads == 0);
    CHECK(f.v70_blocks == 1);
    CHECK(f.tiles70_warps == 8);

    f.kv_splits_t1 = 100;
    f.kv_splits_t16 = -7;
    f.prefill_chunk = 65536;
    f.batch_prefill_chunk = 65536;
    f.kv_resident_override = -9;
    f.nc_deq_mib = -9;
    f.v70_blocks = 99999;
    f.vram_gib_cap = std::numeric_limits<double>::quiet_NaN();
    f.normalize();
    CHECK(f.kv_splits_t1 == 64);
    CHECK(f.kv_splits_t16 == 1);
    CHECK(f.prefill_chunk == 8192);
    // Above-max batch floor clamps down to kMaxBatchPrefillChunk.
    CHECK(f.batch_prefill_chunk == 4096);
    CHECK(f.kv_resident_override == -1);
    CHECK(f.nc_deq_mib == -1);
    CHECK(f.v70_blocks == 4096);
    CHECK(f.vram_gib_cap == 0.0);
}

void test_legacy_presence_flags() {
    const EnvEntry env_zero[] = {
        {"GLIMMER_PROFILE", "0"},
        {"GLIMMER_BF16_PREFILL", "0"},
    };
    const GlimmerRuntimeFlags f0 = GlimmerRuntimeFlags::from_env(make_lookup(env_zero));
    CHECK(f0.profile);
    CHECK(f0.bf16_prefill);

    const EnvEntry env_empty[] = {
        {"GLIMMER_PROFILE", ""},
        {"GLIMMER_BF16_PREFILL", ""},
    };
    const GlimmerRuntimeFlags fe = GlimmerRuntimeFlags::from_env(make_lookup(env_empty));
    CHECK(fe.profile);
    CHECK(fe.bf16_prefill);
}

void test_prefill_mxfp8_tristate() {
    const EnvEntry env_zero[] = {{"GLIMMER_PREFILL_MXFP8", "0"}};
    const GlimmerRuntimeFlags f0 = GlimmerRuntimeFlags::from_env(make_lookup(env_zero));
    CHECK(f0.prefill_mxfp8_override == 0 && !f0.prefill_mxfp8);

    const EnvEntry env_false[] = {{"GLIMMER_PREFILL_MXFP8", "false"}};
    const GlimmerRuntimeFlags ff = GlimmerRuntimeFlags::from_env(make_lookup(env_false));
    CHECK(ff.prefill_mxfp8_override == 0 && !ff.prefill_mxfp8);

    const EnvEntry env_empty[] = {{"GLIMMER_PREFILL_MXFP8", ""}};
    const GlimmerRuntimeFlags fe = GlimmerRuntimeFlags::from_env(make_lookup(env_empty));
    CHECK(fe.prefill_mxfp8_override == -1 && !fe.prefill_mxfp8);

    const EnvEntry env_bad[] = {{"GLIMMER_PREFILL_MXFP8", "maybe"}};
    const GlimmerRuntimeFlags fb = GlimmerRuntimeFlags::from_env(make_lookup(env_bad));
    CHECK(fb.prefill_mxfp8_override == -1 && !fb.prefill_mxfp8);
}

void test_sm86_tristate_and_int8_prefill() {
    const EnvEntry env_zero[] = {
        {"GLIMMER_Q4K_GROUP_REPACK", "0"},
        {"GLIMMER_KVQ_TC_SPLIT", "false"},
        {"GLIMMER_SM86_INT8_PREFILL", "0"},
    };
    const GlimmerRuntimeFlags f0 = GlimmerRuntimeFlags::from_env(make_lookup(env_zero));
    CHECK(f0.q4k_group_repack_override == 0 && !f0.q4k_group_repack);
    CHECK(f0.kvq_tc_split_override == 0 && !f0.kvq_tc_split);
    CHECK(!f0.sm86_int8_prefill);

    const EnvEntry env_one[] = {
        {"GLIMMER_Q4K_GROUP_REPACK", "true"},
        {"GLIMMER_KVQ_TC_SPLIT", "1"},
        {"GLIMMER_SM86_INT8_PREFILL", "true"},
    };
    const GlimmerRuntimeFlags f1 = GlimmerRuntimeFlags::from_env(make_lookup(env_one));
    CHECK(f1.q4k_group_repack_override == 1 && f1.q4k_group_repack);
    CHECK(f1.kvq_tc_split_override == 1 && f1.kvq_tc_split);
    CHECK(f1.sm86_int8_prefill);

    const EnvEntry env_bad[] = {
        {"GLIMMER_Q4K_GROUP_REPACK", "maybe"},
        {"GLIMMER_KVQ_TC_SPLIT", ""},
        {"GLIMMER_SM86_INT8_PREFILL", "maybe"},
    };
    const GlimmerRuntimeFlags fb = GlimmerRuntimeFlags::from_env(make_lookup(env_bad));
    CHECK(fb.q4k_group_repack_override == -1 && !fb.q4k_group_repack);
    CHECK(fb.kvq_tc_split_override == -1 && !fb.kvq_tc_split);
    CHECK(!fb.sm86_int8_prefill);
}

void test_dflash_batch_ring_layout() {
    using namespace strata::glimmer;
    DFlashBatchRingLayout layout;
    std::string err;
    CHECK(layout.init(8, 5, 2080, 8, 128, err));
    CHECK(layout.total_bytes == 8ull * 5ull * 2ull * 2080ull * 8ull * 128ull * sizeof(uint16_t));
    uint64_t k0 = 0, v0 = 0, k1 = 0, last = 0;
    CHECK(layout.element_offset(0, 0, 0, false, k0));
    CHECK(layout.element_offset(0, 0, 0, true, v0));
    CHECK(layout.element_offset(1, 0, 0, false, k1));
    CHECK(layout.element_offset(7, 4, 2079, true, last));
    CHECK(k0 != v0 && k0 != k1 && last < layout.total_elements);
    uint64_t off = 0, bytes = 0;
    CHECK(layout.byte_range(7, 4, 2048, 32, true, off, bytes));
    CHECK(bytes == 32ull * 8ull * 128ull * sizeof(uint16_t));
    CHECK(!layout.byte_range(7, 4, 2048, 64, true, off, bytes));
    CHECK(!layout.element_offset(8, 0, 0, false, off));
    DFlashBatchRingLayout invalid;
    CHECK(!invalid.init(8, 5, std::numeric_limits<uint64_t>::max(), 8, 128, err));
}

void test_dflash_batch_slot_state_isolation() {
    using namespace strata::glimmer;
    std::string err;
    DFlashBatchSlotTable slots;
    CHECK(slots.init(8, 64, 32, err));
    CHECK(slots.begin_slot(0, err));
    CHECK(slots.begin_slot(1, err));

    CHECK(slots.mark_taps_ingested(0, 0, 128, err));
    CHECK(slots.mark_taps_ingested(1, 0, 32, err));
    CHECK(slots.can_propose(0, 128, err));
    CHECK(!slots.can_propose(0, 127, err));
    CHECK(slots.can_propose(1, 32, err));
    CHECK(!slots.can_propose(1, 33, err));
    CHECK(!slots.can_propose(0, 128 - 48, err)); // 80-token context exceeds the 64-token ring

    const int32_t ids[] = {41, 42, 43};
    CHECK(slots.begin_proposal(0, 128, 99, err));
    CHECK(slots.set_offered_tokens(0, ids, 3, err));
    const uint8_t accepted[] = {1, 1};
    CHECK(slots.record_acceptance(0, accepted, 2, err));
    CHECK(slots.get(0)->accepted_count == 2);
    CHECK(slots.get(1)->draft_kv_len == 32 && !slots.get(1)->proposal_pending);
    const uint8_t non_prefix_accept[] = {1, 0, 1};
    CHECK(slots.begin_proposal(0, 128, 99, err));
    CHECK(slots.set_offered_tokens(0, ids, 3, err));
    CHECK(!slots.record_acceptance(0, non_prefix_accept, 3, err));

    const uint64_t generation_before = slots.get(0)->generation;
    CHECK(slots.cancel_slot(0, err));
    CHECK(!slots.get(0)->active);
    CHECK(slots.get(1)->active && slots.can_propose(1, 32, err));
    CHECK(slots.begin_slot(0, err));
    CHECK(slots.get(0)->generation > generation_before);
    CHECK(!slots.get(0)->draft_kv_valid && slots.get(0)->draft_kv_len == 0);
    CHECK(slots.mark_taps_ingested(0, 0, 16, err));
    CHECK(slots.can_propose(0, 16, err));
}

void test_dflash_batch_prefix_copy_requires_payload_completion() {
    using namespace strata::glimmer;
    std::string err;
    DFlashBatchSlotTable slots;
    CHECK(slots.init(4, 64, 32, err));
    CHECK(slots.begin_slot(0, err));
    CHECK(slots.begin_slot(1, err));
    CHECK(slots.mark_taps_ingested(0, 0, 150, err));

    DFlashPrefixCopyPlan plan;
    CHECK(slots.begin_prefix_copy(0, 1, 150, plan, err));
    CHECK(plan.source_slot == 0 && plan.destination_slot == 1);
    CHECK(plan.absolute_start == 86 && plan.token_count == 64);
    CHECK(plan.ring_offset == 22 && plan.first_segment_tokens == 42 &&
           plan.second_segment_tokens == 22);
    CHECK(!slots.can_propose(1, 150, err));
    CHECK(slots.complete_prefix_copy(plan, err));
    CHECK(slots.get(1)->draft_kv_valid && slots.can_propose(1, 150, err));

    CHECK(slots.begin_slot(2, err) == true);
    CHECK(slots.begin_prefix_copy(0, 2, 150, plan, err));
    const auto stale = plan;
    CHECK(slots.cancel_slot(2, err));
    CHECK(slots.begin_slot(2, err));
    CHECK(!slots.complete_prefix_copy(stale, err));
    CHECK(!slots.get(2)->draft_kv_valid);
}

void test_stage_pipeline_plan() {
    const auto on = make_stage_pipeline_plan(true, true, 4, true, 8);
    CHECK(on.enabled && on.microbatch_rows == 4 && on.microbatch_count == 2);
    const auto wider = make_stage_pipeline_plan(true, true, 4, true, 32);
    CHECK(wider.enabled && wider.microbatch_rows == 4 && wider.microbatch_count == 8);
    CHECK(!make_stage_pipeline_plan(false, true, 4, true, 8).enabled);
    CHECK(!make_stage_pipeline_plan(true, false, 4, true, 8).enabled);
    CHECK(!make_stage_pipeline_plan(true, true, 3, true, 8).enabled);
    CHECK(!make_stage_pipeline_plan(true, true, 4, false, 8).enabled);
    CHECK(!make_stage_pipeline_plan(true, true, 4, true, 4).enabled);
    CHECK(!make_stage_pipeline_plan(true, true, 4, true, 10).enabled);
    CHECK(!make_stage_pipeline_plan(true, true, 4, true, 68).enabled);
}

void test_stage_pipeline_host_bank_state() {
    using strata::glimmer::StagePipelineHostBankState;
    StagePipelineHostBankState banks;

    const auto first = banks.acquire();
    CHECK(first.bank == 0 && first.wait_bank == -1 && first.overlap_bank == -1);
    CHECK(banks.mark_submitted(first.bank));
    CHECK(!banks.mark_submitted(first.bank));

    const auto second = banks.acquire();
    CHECK(second.bank == 1 && second.wait_bank == -1 && second.overlap_bank == 0);
    CHECK(banks.mark_submitted(second.bank));

    // The third prepare reuses bank 0 only after its own H2D fence; bank 1
    // remains in flight, so preparing bank 0 can overlap the previous batch.
    const auto third = banks.acquire();
    CHECK(third.bank == 0 && third.wait_bank == 0 && third.overlap_bank == 1);
    // Contract (glimmer_stage_pipeline.hpp, mark_completed): completing a bank
    // that IS in flight clears its flag and returns true — that release is the
    // only way a bank becomes reusable. Refusing to complete an in-flight bank
    // (as this test previously asserted) would make the flag settable but
    // never clearable: a permanent leak with no recovery path. The "do not
    // reuse while in flight" policy lives in acquire()'s wait_bank, which is
    // the correct place for it. The negative path is therefore exercised with
    // an out-of-range index, which returns false without touching state, so
    // bank 1 stays in flight until its decode completes below.
    CHECK(!banks.mark_completed(2));
    CHECK(banks.mark_completed(third.wait_bank));
    CHECK(banks.mark_submitted(third.bank));

    const auto fourth = banks.acquire();
    CHECK(fourth.bank == 1 && fourth.wait_bank == 1 && fourth.overlap_bank == 0);
    CHECK(banks.mark_completed(fourth.wait_bank));
    CHECK(banks.mark_completed(fourth.overlap_bank));
    CHECK(!banks.in_flight(0) && !banks.in_flight(1));
    // Completing a bank that is no longer in flight returns false.
    CHECK(!banks.mark_completed(0) && !banks.mark_completed(1));

    banks.reset();
    CHECK(banks.next_bank() == 0 && !banks.in_flight(0) && !banks.in_flight(1));
    CHECK(!banks.mark_completed(-1) && !banks.mark_submitted(2));
}

void test_from_process_env_smoke() {
    const GlimmerRuntimeFlags f = GlimmerRuntimeFlags::from_process_env();
    CHECK(f.kv_splits_t1 >= 1 && f.kv_splits_t1 <= GlimmerRuntimeFlags::kMaxKvSplits);
    CHECK(f.kv_splits_t16 >= 1 && f.kv_splits_t16 <= GlimmerRuntimeFlags::kMaxKvSplits);
    CHECK(f.v70_blocks >= 1 && f.v70_blocks <= GlimmerRuntimeFlags::kMaxV70Blocks);
    CHECK(f.tiles70_warps == 4 || f.tiles70_warps == 8 || f.tiles70_warps == 16);
}

void test_admission_policy() {
    // Defaults: unlimited length, no interleaving (the historical synchronous path).
    AdmissionPolicy d;
    CHECK(d.max_prompt_tokens == 0);
    CHECK(d.interleave_chunks == 0);
    CHECK(!d.length_cap_enabled());
    CHECK(!d.interleaving_enabled());
    CHECK(!d.rejects(0));
    CHECK(!d.rejects(1));
    CHECK(!d.rejects(1000000));
    CHECK(!d.should_yield(0));
    CHECK(!d.should_yield(1));
    CHECK(!d.should_yield(8));

    // Length cap: reject only strictly above the cap; exactly at the cap is accepted.
    AdmissionPolicy capped;
    capped.max_prompt_tokens = 262144;
    CHECK(capped.length_cap_enabled());
    CHECK(!capped.rejects(0));
    CHECK(!capped.rejects(262144));
    CHECK(capped.rejects(262145));
    CHECK(capped.rejects(168854 * 2)); // the 27-28.12 worker prompts dwarf typical caps

    // Interleave: yield exactly on multiples of interleave_chunks.
    AdmissionPolicy il;
    il.interleave_chunks = 8;
    CHECK(il.interleaving_enabled());
    CHECK(!il.should_yield(0));
    CHECK(!il.should_yield(7));
    CHECK(il.should_yield(8));
    CHECK(!il.should_yield(9));
    CHECK(il.should_yield(16));
    CHECK(il.should_yield(648));

    // Combined policy: both guards are independent.
    AdmissionPolicy both;
    both.max_prompt_tokens = 1000;
    both.interleave_chunks = 4;
    CHECK(both.length_cap_enabled());
    CHECK(both.interleaving_enabled());
    CHECK(both.rejects(1001));
    CHECK(!both.rejects(1000));
    CHECK(both.should_yield(4));
    CHECK(both.should_yield(8));
    CHECK(!both.should_yield(5));

    // Scheduling simulation: the engine's prefill loop yields after every
    // interleave_chunks-th chunk. A 168854-token prompt at chunk=256 runs 660
    // chunks (prefix_end = n_prompt - 1; the last token goes through the T=1
    // path) and yields 82 times (chunks 8, 16, ..., 656), bounding the decode
    // latency imposed on the other active slots to ~2048 prefilled tokens.
    {
        const size_t n_prompt = 168854;
        const size_t chunk = 256;
        AdmissionPolicy pol;
        pol.interleave_chunks = 8;
        size_t off = 0;
        size_t chunks_run = 0;
        size_t yields = 0;
        const size_t prefix_end = n_prompt - 1;
        while (off < prefix_end) {
            const size_t c = prefix_end - off < chunk ? prefix_end - off : chunk;
            off += c;
            ++chunks_run;
            if (pol.should_yield(chunks_run)) ++yields;
        }
        CHECK(chunks_run == (prefix_end + chunk - 1) / chunk); // 660
        CHECK(yields == chunks_run / pol.interleave_chunks);   // 82
        CHECK(yields >= 80);                                   // a huge prompt yields many times
    }
}

void test_solo_slot0_reclaim_guard() {
    // Part 1: the pure predicate behind the engine's slot-0 reclaim branch
    // (glimmer_engine.cu prepare_slot_pages, #11186).
    // Slot 0 is itself mid-admission (pages written by earlier chunks, st.active
    // still false): reclaiming its pages would corrupt the in-flight KV.
    CHECK(!solo_slot0_reclaim_allowed(2, false, 3, 0));
    // No admission in progress (-1 sentinel): the historical #11186 reclaim stands.
    CHECK(solo_slot0_reclaim_allowed(2, false, 3, -1));
    // A different slot is being admitted: slot 0 is idle-cached, reclaim is fine.
    CHECK(solo_slot0_reclaim_allowed(2, false, 3, 5));
    // Slot 0 is a serving slot: live KV, never a reclaim target.
    CHECK(!solo_slot0_reclaim_allowed(2, true, 3, -1));
    // Slot 0 is the failing slot: the solo-reclaim branch does not apply.
    CHECK(!solo_slot0_reclaim_allowed(0, false, 3, -1));
    // Slot 0 holds no pages: nothing to reclaim.
    CHECK(!solo_slot0_reclaim_allowed(2, false, 0, -1));

    // Part 2: pool simulation with SharedKvPageCore (the engine's kv_pool core).
    // Small pool: 2 physical pages, slots 0..2. Slot 0's admission prepares 128
    // tokens (2 pages), exhausting the pool while batch_slots_state[0].active is
    // still false; slot 2's prepare then fails -- exactly the state in which the
    // engine used to reclaim slot 0's in-flight pages.
    auto setup_exhausted = [](SharedKvPageCore& pool) {
        const KvPrepareResult a = pool.prepare_write(0, 0, 128);
        CHECK(a.ok);
        CHECK(pool.active_pages[0] == 2); // slot 0's admission pages are mapped
        CHECK(pool.free_pages() == 0);
        const KvPrepareResult b = pool.prepare_write(2, 0, 64);
        CHECK(!b.ok); // slot 2 admission fails: pool exhausted
    };

    // (a) Old path (admit_in_progress_slot != 0): the predicate allows the
    //     reclaim and release_from sweeps slot 0's pages into the free list ...
    {
        SharedKvPageCore pool;
        pool.init(2, 3, 4);
        setup_exhausted(pool);
        CHECK(solo_slot0_reclaim_allowed(2, false, pool.active_pages[0], -1));
        const int32_t p0 = pool.slot_pt(0)[0];
        const int32_t p1 = pool.slot_pt(0)[1];
        CHECK(p0 >= 0 && p1 >= 0);
        pool.release_from(0, 0); // what release_solo_paged_slot0() does to the pool
        CHECK(pool.active_pages[0] == 0);
        CHECK(pool.slot_pt(0)[0] == -1 && pool.slot_pt(0)[1] == -1);
        CHECK(pool.free_pages() == 2); // slot 0's in-flight pages are gone ...
        const KvPrepareResult c = pool.prepare_write(1, 0, 64);
        CHECK(c.ok);
        // ... and can be handed to another slot: silent KV corruption.
        CHECK(pool.slot_pt(1)[0] == p0 || pool.slot_pt(1)[0] == p1);
    }

    // (b) Guarded path (admit_in_progress_slot == 0, slot 0 mid-admission): the
    //     predicate vetoes the reclaim, so the engine fails the admission
    //     instead and slot 0's page table and counters stay intact.
    {
        SharedKvPageCore pool;
        pool.init(2, 3, 4);
        setup_exhausted(pool);
        CHECK(!solo_slot0_reclaim_allowed(2, false, pool.active_pages[0], 0));
        const int64_t active0 = pool.active_pages[0];
        const int64_t free0 = pool.free_pages();
        const int32_t p0 = pool.slot_pt(0)[0];
        const int32_t p1 = pool.slot_pt(0)[1];
        // Slot 2's admission still fails cleanly (no reclaim was called) ...
        const KvPrepareResult d = pool.prepare_write(2, 0, 64);
        CHECK(!d.ok);
        // ... and slot 0's pages survived: table intact, counters unchanged.
        CHECK(pool.slot_pt(0)[0] == p0 && pool.slot_pt(0)[1] == p1);
        CHECK(pool.slot_pt(0)[0] >= 0 && pool.slot_pt(0)[1] >= 0);
        CHECK(pool.active_pages[0] == active0);
        CHECK(pool.free_pages() == free0);
    }
}

void test_admission_env_strict() {
    // resolve_admit_policy_value: CLI priority, strict env parsing, 0 default.
    std::size_t out = 12345;

    // Unset / empty env: policy default 0 (bit-identical to the historical path).
    CHECK(resolve_admit_policy_value(0, nullptr, out));
    CHECK(out == 0);
    CHECK(resolve_admit_policy_value(0, "", out));
    CHECK(out == 0);

    // Valid values.
    CHECK(resolve_admit_policy_value(0, "0", out) && out == 0);
    CHECK(resolve_admit_policy_value(0, "8", out) && out == 8);
    CHECK(resolve_admit_policy_value(0, "2048", out) && out == 2048);
    CHECK(resolve_admit_policy_value(0, "+8", out) && out == 8);

    // Garbage the old raw strtoull path silently swallowed (or wrapped) fails.
    CHECK(!resolve_admit_policy_value(0, "-1", out));   // would wrap to ULLONG_MAX
    CHECK(!resolve_admit_policy_value(0, "8x", out));   // would silently yield 8
    CHECK(!resolve_admit_policy_value(0, "abc", out));  // would silently yield 0
    CHECK(!resolve_admit_policy_value(0, " 8", out));
    CHECK(!resolve_admit_policy_value(0, "8 ", out));
    CHECK(!resolve_admit_policy_value(0, "true", out));
    CHECK(!resolve_admit_policy_value(0, "2147483648", out));           // > INT_MAX
    CHECK(!resolve_admit_policy_value(0, "99999999999999999999", out)); // overflow

    // CLI wins over env; env is consulted only when the CLI value is 0.
    CHECK(resolve_admit_policy_value(8, "2048", out) && out == 8);
    CHECK(resolve_admit_policy_value(2048, "-1", out) && out == 2048);
    CHECK(resolve_admit_policy_value(1, nullptr, out) && out == 1);
}

void test_batch_radix_exact_tokens_and_swa_boundary() {
    // Checkpoints are page-aligned and leave the final prompt token for logits.
    CHECK(strata::glimmer::radix_swa_checkpoint_tokens(8192) == 8128);
    CHECK(strata::glimmer::radix_swa_checkpoint_tokens(8193) == 8192);
    CHECK(strata::glimmer::radix_swa_checkpoint_tokens(2368) == 2304);
    CHECK(strata::glimmer::radix_swa_checkpoint_tokens(2367) == 2304);
    CHECK(strata::glimmer::radix_swa_checkpoint_tokens(65) == 64);
    CHECK(strata::glimmer::radix_swa_checkpoint_tokens(64) == 0);
    CHECK(strata::glimmer::radix_swa_checkpoint_tokens(1) == 0);
    CHECK(strata::glimmer::radix_swa_checkpoint_tokens(8192, 0) == 0);
    // A cached checkpoint must leave the current prompt's final-token path intact.
    CHECK(strata::glimmer::radix_swa_checkpoint_compatible(64, 65));
    CHECK(!strata::glimmer::radix_swa_checkpoint_compatible(64, 64));
    CHECK(!strata::glimmer::radix_swa_checkpoint_compatible(128, 128));
    CHECK(strata::glimmer::radix_swa_checkpoint_compatible(64, 128));
    CHECK(strata::glimmer::radix_swa_checkpoint_compatible(128, 129));

    // Pool-level regression: image digests isolate keys and exact token snapshots
    // prevent a hash-only collision from binding an unrelated physical KV page.
    SharedKvPageCore pool;
    pool.init(4, 2, 4, 64);
    const KvPrepareResult alloc = pool.prepare_write(0, 0, 128);
    CHECK(alloc.ok);

    std::vector<int32_t> tokens(128);
    for (int i = 0; i < 128; ++i) tokens[static_cast<std::size_t>(i)] = i * 17 + 3;
    const uint64_t image_a[2] = {0x1111222233334444ull, 0ull};
    const uint64_t image_b[2] = {0x9999aaaabbbbccccull, 0ull};
    CHECK(pool.publish_radix_prefix(0, tokens.data(), 128, image_a, true) == 2);
    pool.release_from(0, 0); // Keep only the Radix cache pin.

    CHECK(pool.match_and_bind_radix_prefix(1, tokens.data(), 128, image_b) == 0);
    CHECK(pool.match_and_bind_radix_prefix(1, tokens.data(), 128, image_a) == 2);
    pool.release_from(1, 0);

    const strata::glimmer::KvPageHashKey first_key{
        0, strata::glimmer::fnv1a_hash_tokens(tokens.data(), 64), image_a[0]};
    auto token_it = pool.radix_tokens.find(first_key);
    CHECK(token_it != pool.radix_tokens.end());
    if (token_it != pool.radix_tokens.end()) {
        const int32_t saved = token_it->second[0];
        token_it->second[0] ^= 0x7fff; // Preserve the key/hash, corrupt only the snapshot.
        CHECK(pool.match_and_bind_radix_prefix(1, tokens.data(), 128, image_a) == 0);
        CHECK(pool.radix_exact_mismatches == 1);
        token_it->second[0] = saved;
    }
    CHECK(pool.match_and_bind_radix_prefix(1, tokens.data(), 128, image_a) == 2);
    pool.release_from(1, 0);

    CHECK(pool.evict_idle_cached(4) == 2);
    CHECK(pool.radix_map.empty());
    CHECK(pool.radix_tokens.empty());
    CHECK(pool.radix_lookup_requests == 0); // request accounting belongs to the engine admission layer
    // Page matching alone is not a request hit: the engine records a hit only
    // after the matching SWA checkpoint has also been restored successfully.
    CHECK(pool.radix_lookup_hit_requests == 0);
    CHECK(pool.radix_bound_pages == 0);
    CHECK(pool.radix_matched_pages == 4);
    CHECK(pool.radix_chain_miss_requests == 2);
    CHECK(pool.radix_published_pages == 2);
    CHECK(pool.radix_read_ready_published_pages == 2);

    // The disabled/default publish-only mode must not retain exact token pages;
    // a later read fails closed rather than binding a hash-only cache entry.
    SharedKvPageCore publish_only;
    publish_only.init(2, 2, 2, 64);
    CHECK(publish_only.prepare_write(0, 0, 64).ok);
    std::vector<int32_t> one_page(tokens.begin(), tokens.begin() + 64);
    CHECK(publish_only.publish_radix_prefix(0, one_page.data(), 64) == 1); // default is publish-only
    CHECK(publish_only.radix_tokens.empty());
    CHECK(publish_only.match_and_bind_radix_prefix(1, one_page.data(), 64) == 0);
    CHECK(publish_only.radix_exact_mismatches == 1);
}


void test_radix_cow_and_active_eviction_lifetime() {
    SharedKvPageCore pool;
    pool.init(3, 2, 2, 64);
    CHECK(pool.prepare_write(0, 0, 64).ok);

    std::vector<int32_t> tokens(64);
    for (int i = 0; i < 64; ++i) tokens[static_cast<std::size_t>(i)] = i + 101;
    CHECK(pool.publish_radix_prefix(0, tokens.data(), 64, nullptr, true) == 1);
    const int32_t cached_page = pool.slot_pt(0)[0];
    CHECK(cached_page >= 0);
    CHECK(pool.refcount[static_cast<std::size_t>(cached_page)] == 2);
    pool.release_from(0, 0);
    CHECK(pool.refcount[static_cast<std::size_t>(cached_page)] == 1);

    CHECK(pool.match_and_bind_radix_prefix(1, tokens.data(), 64) == 1);
    CHECK(pool.refcount[static_cast<std::size_t>(cached_page)] == 2);
    // Two pages are currently free. Demand one additional page to force an
    // eviction scan; the active slot ref must protect the cached page.
    CHECK(pool.free_pages() == 2);
    CHECK(pool.evict_idle_cached(3) == 0);
    CHECK(pool.radix_map.size() == 1);

    // Partial write into a cache-owned page must CoW before mutation.
    const KvPrepareResult cow = pool.prepare_write(1, 0, 1);
    CHECK(cow.ok);
    CHECK(cow.cow_copies.size() == 1);
    CHECK(cow.cow_copies[0].src == cached_page);
    const int32_t private_page = pool.slot_pt(1)[0];
    CHECK(private_page >= 0 && private_page != cached_page);
    CHECK(pool.refcount[static_cast<std::size_t>(cached_page)] == 1);
    CHECK(pool.refcount[static_cast<std::size_t>(private_page)] == 1);

    // Once CoW leaves only the cache pin, request one page beyond the
    // current free-list size; eviction may retire the old page while preserving
    // the slot's private copy.
    CHECK(pool.free_pages() == 1);
    CHECK(pool.evict_idle_cached(2) == 1);
    CHECK(pool.radix_map.empty());
    CHECK(pool.radix_tokens.empty());
    CHECK(pool.refcount[static_cast<std::size_t>(private_page)] == 1);
    pool.release_from(1, 0); // cancel/finish release path
    CHECK(pool.active_pages[1] == 0);
    CHECK(pool.refcount[static_cast<std::size_t>(private_page)] == 0);
    CHECK(pool.used_pages == 0);
    CHECK(pool.free_pages() == 3);
}

void test_batch_admission_exception_cleanup_guard() {
    SharedKvPageCore pool;
    pool.init(4, 1, 1, 64);
    CHECK(pool.prepare_write(0, 0, 64).ok);
    std::vector<int32_t> tokens(64);
    for (int i = 0; i < 64; ++i) tokens[static_cast<std::size_t>(i)] = i + 700;
    CHECK(pool.publish_radix_prefix(0, tokens.data(), 64, nullptr, true) == 1);

    struct TestSlotState {
        bool active = true;
        int pos = 64;
        int generated = 1;
        int64_t swa_oldest = 0;
        std::vector<int32_t> all_tokens = std::vector<int32_t>(64, 7);
        std::vector<int32_t> pen_hist = std::vector<int32_t>(4, 7);
    } st;

    bool original_exception_caught = false;
    try {
        auto cleanup = strata::glimmer::make_glimmer_scope_exit([&]() noexcept {
            strata::glimmer::cleanup_failed_batch_slot_refs(pool, 0, st, 0);
        });
        throw std::runtime_error("injected snapshot transfer failure");
    } catch (const std::runtime_error&) {
        original_exception_caught = true;
    }

    CHECK(original_exception_caught);
    CHECK(!st.active);
    CHECK(st.pos == 0);
    CHECK(st.all_tokens.empty());
    CHECK(st.pen_hist.empty());
    CHECK(pool.used_pages == 0);
    CHECK(pool.free_pages() == pool.total_pages);
    CHECK(pool.radix_map.empty());
    CHECK(pool.radix_tokens.empty());
}

void test_batch_radix_snapshot_release_lifecycle() {
    strata::glimmer::BatchRadixSwaSnapshot snapshot;
    size_t max_retained_capacity = 0;
    for (int cycle = 0; cycle < 20; ++cycle) {
        const size_t ring_cap = (cycle & 1) ? 2368u : 2304u;
        const int owner_slot = cycle % 4;
        const int swa_mode_id = cycle % 3;
        const size_t prefix_tokens = static_cast<size_t>(64 + cycle * 64);

        snapshot.prefix_tokens.resize(prefix_tokens);
        for (size_t i = 0; i < prefix_tokens; ++i) {
            snapshot.prefix_tokens[i] = static_cast<int32_t>(cycle * 100000 + static_cast<int>(i));
        }
        snapshot.ring_cap = static_cast<int>(ring_cap);
        snapshot.owner_slot = owner_slot;
        snapshot.swa_mode_id = swa_mode_id;
        snapshot.k.resize(2);
        snapshot.v.resize(2);
        for (auto& layer : snapshot.k) layer.assign(ring_cap * 4u, 0x5a);
        for (auto& layer : snapshot.v) layer.assign(ring_cap * 4u, 0xa5);
        snapshot.bytes = ring_cap * 4u * 4u;

        CHECK(snapshot.valid());
        CHECK(snapshot.owner_slot == owner_slot);
        CHECK(snapshot.swa_mode_id == swa_mode_id);
        CHECK(snapshot.bytes <= 256ull * 1024ull * 1024ull);
        const size_t retained = snapshot.retained_capacity_bytes();
        CHECK(retained >= snapshot.bytes);
        CHECK(retained <= 256ull * 1024ull * 1024ull);
        if (retained > max_retained_capacity) max_retained_capacity = retained;

        // A different slot's cancel must not retire this shared cache image.
        CHECK(!snapshot.clear_if_owned_by((owner_slot + 1) % 4));
        CHECK(snapshot.valid());
        // Owner cancel/finish releases both data and vector capacities.
        CHECK(snapshot.clear_if_owned_by(owner_slot));
        CHECK(!snapshot.valid());
        CHECK(snapshot.prefix_tokens.empty());
        CHECK(snapshot.k.empty());
        CHECK(snapshot.v.empty());
        CHECK(snapshot.retained_capacity_bytes() == 0);
        CHECK(snapshot.bytes == 0);
        CHECK(snapshot.ring_cap == 0);
        CHECK(snapshot.owner_slot == -1);
        CHECK(snapshot.swa_mode_id == -1);
    }
    CHECK(max_retained_capacity <= 256ull * 1024ull * 1024ull);
}

void test_batch_radix_swa_snapshot_zero_tail_boundaries() {
    const size_t row_bytes = 3;
    const size_t capacities[] = {2304u, 2368u};
    for (size_t ring_cap : capacities) {
        std::vector<uint8_t> source(ring_cap * row_bytes);
        for (size_t i = 0; i < source.size(); ++i) {
            source[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xffu);
        }

        const size_t cases[] = {
            0u, 1u, ring_cap - 1u, ring_cap, ring_cap + 1u,
            2367u, 2368u, 2369u
        };
        for (size_t valid_rows : cases) {
            std::vector<uint8_t> snapshot(ring_cap * row_bytes, 0xffu);
            CHECK(strata::glimmer::copy_swa_ring_rows_zero_tail(
                snapshot.data(), source.data(), ring_cap, valid_rows, row_bytes));

            const size_t copied_rows = std::min(ring_cap, valid_rows);
            for (size_t row = 0; row < ring_cap; ++row) {
                for (size_t byte = 0; byte < row_bytes; ++byte) {
                    const size_t index = row * row_bytes + byte;
                    if (row < copied_rows) {
                        CHECK(snapshot[index] == source[index]);
                    } else {
                        CHECK(snapshot[index] == 0u);
                    }
                }
            }
        }
    }

    uint8_t byte = 0xffu;
    CHECK(!strata::glimmer::copy_swa_ring_rows_zero_tail(&byte, &byte, 0, 0, 1));
    CHECK(!strata::glimmer::copy_swa_ring_rows_zero_tail(&byte, &byte, 1, 1, 0));
}

// Batched DFlash-2 (opt-in) host tests: accept/reject commit math, per-slot
// state cleanup balance, and the round eligibility gate. These mirror the
// engine's batch_dflash_spec_round bookkeeping without any CUDA dependency.
void test_dflash_batch_acceptance_reject() {
    using namespace strata::glimmer;
    constexpr int kEos = 2, kW = 16;

    // Full acceptance: verified[i] == offered[i+1] for every row.
    {
        int32_t verified[kW], offered[kW];
        offered[0] = 7; // anchor
        for (int i = 1; i < kW; ++i) offered[i] = 100 + i;
        for (int i = 0; i < kW; ++i) verified[i] = offered[i + 1 < kW ? i + 1 : i];
        // Last row's prediction is unconstrained; make it differ so acceptance
        // stops at kW-1 by the prefix rule.
        verified[kW - 1] = 999;
        const auto c = dflash_batch_compute_commit(verified, offered, kW, 64, kEos, kEos + 1);
        CHECK(c.accepted == kW - 1);
        CHECK(c.commit_n == kW);
        CHECK(c.emitted == kW);
        CHECK(!c.hit_eos);
        CHECK(c.tokens[0] == 101 && c.tokens[kW - 2] == 100 + kW - 1);
        CHECK(c.tokens[kW - 1] == 999);
    }
    // Immediate reject: the target disagrees with the first draft token.
    {
        int32_t verified[kW] = {55, 56, 57, 58, 59, 60, 61, 62,
                                63, 64, 65, 66, 67, 68, 69, 70};
        int32_t offered[kW] = {7, 8, 9, 10, 11, 12, 13, 14,
                               15, 16, 17, 18, 19, 20, 21, 22};
        const auto c = dflash_batch_compute_commit(verified, offered, kW, 64, kEos, kEos + 1);
        CHECK(c.accepted == 0);
        CHECK(c.commit_n == 1);
        CHECK(c.emitted == 1);
        CHECK(c.tokens[0] == 55);
    }
    // Mid reject: prefix of 3 draft tokens confirmed, 4th wrong.
    {
        int32_t offered[kW] = {7, 101, 102, 103, 200, 201, 202, 203,
                               204, 205, 206, 207, 208, 209, 210, 211};
        int32_t verified[kW] = {101, 102, 103, 777, 888, 999, 111, 222,
                                333, 444, 555, 666, 777, 888, 999, 123};
        const auto c = dflash_batch_compute_commit(verified, offered, kW, 64, kEos, kEos + 1);
        CHECK(c.accepted == 3);
        CHECK(c.commit_n == 4);
        CHECK(c.emitted == 4);
        CHECK(c.tokens[0] == 101 && c.tokens[1] == 102 && c.tokens[2] == 103);
        CHECK(c.tokens[3] == 777); // the corrected token from the verify row
    }
    // EOS truncation: commit_n stays full, emission stops at the EOS token.
    {
        int32_t offered[kW] = {7, 101, 102, 103, 104, 105, 106, 107,
                               108, 109, 110, 111, 112, 113, 114, 115};
        int32_t verified[kW] = {101, 102, 103, kEos, 105, 106, 107, 108,
                                109, 110, 111, 112, 113, 114, 115, 116};
        const auto c = dflash_batch_compute_commit(verified, offered, kW, 64, kEos, kEos + 1);
        CHECK(c.accepted == 3);
        CHECK(c.commit_n == 4);
        CHECK(c.emitted == 4);
        CHECK(c.hit_eos);
        CHECK(c.tokens[3] == kEos);
    }
    // Generation cap: only `remaining_generation` tokens are emitted, but the
    // full commit_n still advances the target position (KV rows are real).
    {
        int32_t offered[kW] = {7, 101, 102, 103, 104, 105, 106, 107,
                               108, 109, 110, 111, 112, 113, 114, 115};
        int32_t verified[kW] = {101, 102, 103, 104, 105, 106, 107, 108,
                                109, 110, 111, 112, 113, 114, 115, 999};
        const auto c = dflash_batch_compute_commit(verified, offered, kW, 2, kEos, kEos + 1);
        CHECK(c.accepted == kW - 1);
        CHECK(c.commit_n == kW);
        CHECK(c.emitted == 2);
        CHECK(!c.hit_eos);
        const auto c0 = dflash_batch_compute_commit(verified, offered, kW, 0, kEos, kEos + 1);
        CHECK(c0.commit_n == kW && c0.emitted == 0);
    }
    // Degenerate inputs fail closed (empty result).
    {
        const auto cn = dflash_batch_compute_commit(nullptr, nullptr, kW, 64, kEos, kEos + 1);
        CHECK(cn.commit_n == 0 && cn.emitted == 0);
        int32_t verified[kW] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        int32_t offered[kW] = {7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22};
        const auto cb = dflash_batch_compute_commit(verified, offered, 0, 64, kEos, kEos + 1);
        CHECK(cb.commit_n == 0);
    }
}

void test_dflash_batch_slot_cleanup_balance() {
    using namespace strata::glimmer;
    std::string err;
    DFlashBatchSlotTable slots;
    CHECK(slots.init(4, 64, 32, err));

    // Full lifecycle: begin -> ingest -> open proposal -> cancel WITHOUT
    // recording acceptance. Cancel must reset everything and bump the
    // generation so a stale completion can never land.
    CHECK(slots.begin_slot(1, err));
    CHECK(slots.mark_taps_ingested(1, 0, 40, err));
    CHECK(slots.begin_proposal(1, 40, 9, err));
    const int32_t ids[4] = {9, 11, 12, 13};
    CHECK(slots.set_offered_tokens(1, ids, 4, err));
    const uint64_t gen_before = slots.get(1)->generation;
    CHECK(slots.cancel_slot(1, err));
    CHECK(!slots.get(1)->active && !slots.get(1)->draft_kv_valid);
    CHECK(slots.get(1)->draft_kv_len == 0 && !slots.get(1)->proposal_pending);
    CHECK(slots.get(1)->offered_count == 0 && !slots.get(1)->draft_coverage_set);
    CHECK(slots.get(1)->generation > gen_before);
    CHECK(!slots.can_propose(1, 40, err));

    // Re-admit after cancel starts clean (no residual offered/acceptance data).
    CHECK(slots.begin_slot(1, err));
    CHECK(slots.get(1)->offered_count == 0 && slots.get(1)->accepted_count == 0);
    CHECK(slots.mark_taps_ingested(1, 0, 16, err));
    CHECK(slots.can_propose(1, 16, err));

    // Windowed (gapped) first ingest: a long prompt ingests only its last
    // draft-SWA window; positions below coverage_start stay unreadable.
    CHECK(slots.begin_slot(2, err));
    CHECK(slots.mark_taps_ingested(2, 100, 32, err)); // gap [0,100), covers the 32-window
    CHECK(slots.get(2)->draft_coverage_start == 100);
    CHECK(slots.get(2)->draft_min_valid_pos == 100);
    CHECK(slots.can_propose(2, 132, err));
    CHECK(!slots.can_propose(2, 133, err));
    // A second gap or an overlapping re-ingest must fail closed.
    CHECK(!slots.mark_taps_ingested(2, 200, 4, err));
    CHECK(!slots.mark_taps_ingested(2, 50, 4, err));
    // Contiguous append after the window: min_valid never regresses below the
    // coverage start even when len - ring_capacity would.
    CHECK(slots.mark_taps_ingested(2, 132, 10, err));
    CHECK(slots.get(2)->draft_kv_len == 142);
    CHECK(slots.get(2)->draft_min_valid_pos == 100);
    CHECK(slots.can_propose(2, 142, err));

    // Repeated cancel/re-admit cycles do not accumulate state (fixed table).
    for (int cycle = 0; cycle < 8; ++cycle) {
        CHECK(slots.begin_slot(3, err));
        CHECK(slots.mark_taps_ingested(3, 0, 8, err));
        CHECK(slots.begin_proposal(3, 8, 1, err));
        CHECK(slots.set_offered_tokens(3, ids, 4, err));
        CHECK(slots.cancel_slot(3, err));
        CHECK(!slots.get(3)->active && slots.get(3)->draft_kv_len == 0);
    }
    CHECK(slots.size() == 4);
}

void test_dflash_batch_eligibility_gate() {
    using namespace strata::glimmer;
    DFlashBatchGate base;
    base.flag_enabled = true;
    base.draft_loaded = true;
    base.paged_batch = true;
    base.greedy_all = true;
    base.p2p_ok = true;
    base.gpu_embed = true;
    base.ring_cap_ok = true;
    base.num_gpus = 4;
    base.width = 16;
    base.block_size = 16;
    base.max_ctx = 262144;
    base.rows_cap = 256;
    base.rows_needed = 128; // 8 slots x 16
    CHECK(dflash_batch_gate_open(base));

    // Every disabling condition closes the gate on its own.
    {
        auto g = base; g.flag_enabled = false; CHECK(!dflash_batch_gate_open(g));
        g = base; g.draft_loaded = false; CHECK(!dflash_batch_gate_open(g));
        g = base; g.paged_batch = false; CHECK(!dflash_batch_gate_open(g));
        g = base; g.greedy_all = false; CHECK(!dflash_batch_gate_open(g));
        g = base; g.cpu_ffn = true; CHECK(!dflash_batch_gate_open(g));
        g = base; g.prof_ops = true; CHECK(!dflash_batch_gate_open(g));
        g = base; g.stage_pipeline = true; CHECK(!dflash_batch_gate_open(g));
        g = base; g.host_selector = true; CHECK(!dflash_batch_gate_open(g));
        g = base; g.headmajor_fp16 = true; CHECK(!dflash_batch_gate_open(g));
        g = base; g.p2p_ok = false; CHECK(!dflash_batch_gate_open(g));
        g = base; g.gpu_embed = false; CHECK(!dflash_batch_gate_open(g));
        g = base; g.ring_cap_ok = false; CHECK(!dflash_batch_gate_open(g));
        g = base; g.num_gpus = 1; CHECK(!dflash_batch_gate_open(g));
        g = base; g.width = 8; CHECK(!dflash_batch_gate_open(g));   // != block_size
        g = base; g.width = 0; CHECK(!dflash_batch_gate_open(g));
        g = base; g.max_ctx = 17; CHECK(!dflash_batch_gate_open(g)); // < block+2
        g = base; g.rows_needed = 0; CHECK(!dflash_batch_gate_open(g));
        g = base; g.rows_needed = 257; CHECK(!dflash_batch_gate_open(g)); // > rows_cap
        g = base; g.rows_needed = 256; CHECK(dflash_batch_gate_open(g));  // boundary: fits
    }
}

// Boundary tests for the opt-in adaptive SMEM split-K policy
// (glimmer_adaptive_splitk.hpp): context length, batch size, SWA window cap,
// CTA budget and the scratch ceiling must all behave at their edges.
static void test_adaptive_smem_splitk_policy() {
    using strata::glimmer::AdaptiveSmemSplitkPolicy;
    using strata::glimmer::adaptive_smem_splitk_splits;
    // Invalid launches reject (return 1; the launcher treats <=1 as "stay on the
    // non-split kernel").
    CHECK(adaptive_smem_splitk_splits(0, 2, false, 0, 1000) == 1);
    CHECK(adaptive_smem_splitk_splits(-1, 2, false, 0, 1000) == 1);
    CHECK(adaptive_smem_splitk_splits(1, 0, false, 0, 1000) == 1);
    CHECK(adaptive_smem_splitk_splits(1, -3, false, 0, 1000) == 1);

    // Short global contexts stay unsplit (launcher falls back).
    CHECK(adaptive_smem_splitk_splits(1, 2, false, 0, 50) == 1);
    CHECK(adaptive_smem_splitk_splits(8, 2, false, 0, 50) == 1);
    // Exactly one target-token block: still 1 split (no pointless partials).
    CHECK(adaptive_smem_splitk_splits(1, 2, false, 0,
          AdaptiveSmemSplitkPolicy::kTargetTokensPerSplit - 1) == 1);
    // Two blocks: 2 splits.
    CHECK(adaptive_smem_splitk_splits(1, 2, false, 0,
          AdaptiveSmemSplitkPolicy::kTargetTokensPerSplit) == 2);
    // 65k context (pos 65535 -> ctx 65536), B=1: ceil(65536/2048)=32 splits,
    // CTA budget 128/(2*1)=64 does not bind. Exact value so a policy retune
    // is caught.
    {
        const int s = adaptive_smem_splitk_splits(1, 2, false, 0, 65535);
        CHECK(s == 32);
    }
    // CTA budget caps large batches: 8 rows * 2 kv heads = 16 CTAs per split,
    // budget 128 -> at most 8 splits even for a 1M context.
    CHECK(adaptive_smem_splitk_splits(8, 2, false, 0, 1048575) == 8);
    // 16 rows: budget 128/(2*16)=4.
    CHECK(adaptive_smem_splitk_splits(16, 2, false, 0, 1048575) == 4);
    // Unknown context (hint -1) on a small batch: CTA budget only, capped by
    // kMaxSplits.
    CHECK(adaptive_smem_splitk_splits(1, 2, false, 0, -1) == 64);
    CHECK(adaptive_smem_splitk_splits(8, 2, false, 0, -1) == 8);

    // SWA layers use the window, never the position hint: a huge hint with a
    // small window must not create splits.
    CHECK(adaptive_smem_splitk_splits(1, 2, true, 64, 1048575) == 1);
    // Window of exactly one target block: 1 split.
    CHECK(adaptive_smem_splitk_splits(1, 2, true,
          AdaptiveSmemSplitkPolicy::kTargetTokensPerSplit, 1048575) == 1);
    // Window of two blocks: 2 splits, CTA-budgeted for the batch.
    CHECK(adaptive_smem_splitk_splits(1, 2, true,
          AdaptiveSmemSplitkPolicy::kTargetTokensPerSplit + 1, 1048575) == 2);
    CHECK(adaptive_smem_splitk_splits(8, 2, true, 1048575, 1048575) == 8);
    // Unknown window (sw_win <= 0) on an SWA layer: no length term, CTA budget.
    CHECK(adaptive_smem_splitk_splits(1, 2, true, 0, 1048575) == 64);

    // Monotonicity in context length for a fixed batch: more context never
    // reduces the split count (up to the caps).
    int prev = 1;
    for (int pos = 0; pos <= 262144; pos += 1024) {
        const int s = adaptive_smem_splitk_splits(4, 2, false, 0, pos);
        CHECK(s >= 1 && s <= AdaptiveSmemSplitkPolicy::kMaxSplits);
        CHECK(s >= prev);
        prev = s;
    }
    // Scratch ceiling: splits never exceed kMaxKvSplits for any input.
    for (int B : {1, 2, 4, 8}) {
        for (int pos : {-1, 0, 4095, 65535, 1048575}) {
            const int s = adaptive_smem_splitk_splits(B, 2, false, 0, pos);
            CHECK(s >= 1 && s <= AdaptiveSmemSplitkPolicy::kMaxSplits);
        }
    }
}

} // namespace

int main() {
    auto run = [](const char* name, void (*fn)()) {
        g_check_failures = 0;
        fn();
        if (g_check_failures == 0) {
            std::printf("[PASS] %s\n", name);
            return 0;
        }
        std::printf("[FAIL] %s (%d check failure(s))\n", name, g_check_failures);
        return 1;
    };
    int bad = 0;
    bad += run("scalar_parsers", test_scalar_parsers);
    bad += run("defaults", test_defaults);
    bad += run("all_env_vars_parsed", test_all_env_vars_parsed);
    bad += run("bad_bool_words_and_vision_modes", test_bad_bool_words_and_vision_modes);
    bad += run("normalize_clamping", test_normalize_clamping);
    bad += run("stage_pipeline_plan", test_stage_pipeline_plan);
    bad += run("stage_pipeline_host_bank_state", test_stage_pipeline_host_bank_state);
    bad += run("legacy_presence_flags", test_legacy_presence_flags);
    bad += run("prefill_mxfp8_tristate", test_prefill_mxfp8_tristate);
    bad += run("sm86_tristate_and_int8_prefill", test_sm86_tristate_and_int8_prefill);
    bad += run("admission_policy", test_admission_policy);
    bad += run("solo_slot0_reclaim_guard", test_solo_slot0_reclaim_guard);
    bad += run("admission_env_strict", test_admission_env_strict);
    bad += run("batch_radix_exact_tokens_and_swa_boundary", test_batch_radix_exact_tokens_and_swa_boundary);
    bad += run("radix_cow_and_active_eviction_lifetime", test_radix_cow_and_active_eviction_lifetime);
    bad += run("batch_admission_exception_cleanup_guard", test_batch_admission_exception_cleanup_guard);
    bad += run("batch_radix_snapshot_release_lifecycle", test_batch_radix_snapshot_release_lifecycle);
    bad += run("batch_radix_swa_snapshot_zero_tail_boundaries", test_batch_radix_swa_snapshot_zero_tail_boundaries);
    bad += run("from_process_env_smoke", test_from_process_env_smoke);
    bad += run("dflash_batch_ring_layout", test_dflash_batch_ring_layout);
    bad += run("dflash_batch_slot_state_isolation", test_dflash_batch_slot_state_isolation);
    bad += run("dflash_batch_prefix_copy_requires_payload_completion", test_dflash_batch_prefix_copy_requires_payload_completion);
    bad += run("dflash_batch_acceptance_reject", test_dflash_batch_acceptance_reject);
    bad += run("dflash_batch_slot_cleanup_balance", test_dflash_batch_slot_cleanup_balance);
    bad += run("dflash_batch_eligibility_gate", test_dflash_batch_eligibility_gate);
    bad += run("adaptive_smem_splitk_policy", test_adaptive_smem_splitk_policy);
    if (bad != 0 || g_total_failures != 0) {
        std::fprintf(stderr,
                     "glimmer_runtime_flags_test FAILED: %d check failure(s) in %d test(s)\n",
                     g_total_failures, bad);
        return 1;
    }
    std::puts("glimmer_runtime_flags_test passed");
    return 0;
}
