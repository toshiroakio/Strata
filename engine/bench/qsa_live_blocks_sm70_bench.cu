// Volta QSA scorer dispatch characterization; both arms use the production dispatcher.
// No candidate scorer or production-dispatch change is part of this benchmark.
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"
#include "strata/kernels/qsa_select.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;

namespace {

void check(cudaError_t status, const char* where) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", where, cudaGetErrorString(status));
        std::exit(2);
    }
}

template<class T>
T* upload(const std::vector<T>& host) {
    T* device = nullptr;
    check(cudaMalloc(reinterpret_cast<void**>(&device), host.size() * sizeof(T)), "cudaMalloc");
    check(cudaMemcpy(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
    return device;
}


using TimingSamples = std::vector<double>;

TimingSamples elapsed_samples(const std::function<void()>& operation, int repetitions) {
    TimingSamples samples;
    samples.reserve(static_cast<size_t>(repetitions));
    for (int i = 0; i < 2; ++i) operation();
    check(cudaDeviceSynchronize(), "warm-up synchronize");

    cudaEvent_t start{}, stop{};
    check(cudaEventCreate(&start), "cudaEventCreate(start)");
    check(cudaEventCreate(&stop), "cudaEventCreate(stop)");
    for (int i = 0; i < repetitions; ++i) {
        check(cudaEventRecord(start), "cudaEventRecord(start)");
        operation();
        check(cudaEventRecord(stop), "cudaEventRecord(stop)");
        check(cudaEventSynchronize(stop), "cudaEventSynchronize(stop)");
        float milliseconds = 0.0f;
        check(cudaEventElapsedTime(&milliseconds, start, stop), "cudaEventElapsedTime");
        samples.push_back(static_cast<double>(milliseconds));
    }
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return samples;
}

double median_ms(const TimingSamples& samples) {
    TimingSamples sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    const size_t middle = sorted.size() / 2;
    return (sorted.size() & 1u) != 0u ? sorted[middle]
                                      : (sorted[middle - 1] + sorted[middle]) * 0.5;
}

double percentile_ms(const TimingSamples& samples, double percentile) {
    TimingSamples sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    const size_t index = static_cast<size_t>(std::ceil(percentile * sorted.size())) - 1;
    return sorted[std::min(index, sorted.size() - 1)];
}

void print_samples(int device, const char* arm, const char* stage, const TimingSamples& samples) {
    std::printf("device=%d arm=%s stage=%s p50_ms=%.6f median_ms=%.6f p95_ms=%.6f samples_ms=[",
                device, arm, stage, percentile_ms(samples, 0.50), median_ms(samples),
                percentile_ms(samples, 0.95));
    for (size_t i = 0; i < samples.size(); ++i)
        std::printf("%s%.6f", i == 0 ? "" : ",", samples[i]);
    std::puts("]");
}

struct Fingerprint {
    uint64_t first = 1469598103934665603ull;
    uint64_t second = 0x9e3779b97f4a7c15ull;
    uint64_t count = 0;

    void add(uint64_t word) {
        first ^= word;
        first *= 1099511628211ull;
        second ^= word + 0x9e3779b97f4a7c15ull + (second << 6) + (second >> 2);
        second ^= second >> 30;
        second *= 0xbf58476d1ce4e5b9ull;
        second ^= second >> 27;
        second *= 0x94d049bb133111ebull;
        second ^= second >> 31;
        ++count;
    }
};

void print_fingerprint(const char* label, const Fingerprint& value) {
    std::printf("%s=%016llx%016llx %s_words=%llu",
                label, static_cast<unsigned long long>(value.first),
                static_cast<unsigned long long>(value.second), label,
                static_cast<unsigned long long>(value.count));
}

uint16_t half_bits(float value) {
    const __half half = __float2half_rn(value);
    return *reinterpret_cast<const uint16_t*>(&half);
}

struct DeviceFixture {
    int64_t context = 0;
    int64_t query_count = 0;
    int64_t max_blocks = 0;
    int64_t live_extent = 0;
    int64_t cap = 0;
    k::QsaShapes shape{};
    std::vector<float> h_pooled, h_dead, h_qindex, h_query;
    std::vector<int32_t> h_steps;
    std::vector<int8_t> h_key, h_value;
    std::vector<uint16_t> h_key_scale, h_value_scale;
    std::vector<int32_t> h_page_table;
};

DeviceFixture make_fixture(int64_t context, int64_t queries) {
    DeviceFixture f;
    f.context = context;
    f.query_count = queries;
    f.shape = k::qsa_real_shapes();
    if (context <= queries || f.shape.idx_dim != 128 || f.shape.idx_n_head != 4 ||
        f.shape.idx_block != 4 || f.shape.head_dim != 256) {
        std::fprintf(stderr, "fixture expects q4-lite QSA (4x128 indexer, 256-dim attention) and context > queries\n");
        std::exit(2);
    }
    f.max_blocks = (context + f.shape.idx_block - 1) / f.shape.idx_block + 1;
    f.cap = k::qsa_selection_width(context, f.shape);
    f.h_steps.assign(static_cast<size_t>(queries * k::kStepCount), 0);
    for (int64_t row = 0; row < queries; ++row) {
        const int64_t position = context - queries + row;
        int32_t* step = f.h_steps.data() + row * k::kStepCount;
        step[k::kStepPos] = static_cast<int32_t>(position);
        step[k::kStepNKv] = static_cast<int32_t>(position + 1);
        step[k::kStepNBid] = static_cast<int32_t>((position + 1) / f.shape.idx_block);
        step[k::kStepWidth] = static_cast<int32_t>(k::qsa_selection_width(position + 1, f.shape));
        f.live_extent = std::max(f.live_extent, static_cast<int64_t>(step[k::kStepNBid]) + 1);
    }

    std::mt19937 rng(0x51A7u);
    std::uniform_real_distribution<float> unit(-1.0f, 1.0f);
    std::uniform_int_distribution<int> code(-63, 63);
    const int64_t index_values = f.max_blocks * f.shape.idx_dim;
    f.h_pooled.resize(static_cast<size_t>(index_values));
    f.h_dead.resize(static_cast<size_t>(f.shape.idx_dim));
    f.h_qindex.resize(static_cast<size_t>(queries * f.shape.idx_n_head * f.shape.idx_dim));
    f.h_query.resize(static_cast<size_t>(queries * f.shape.n_head * f.shape.head_dim));
    for (float& x : f.h_pooled) x = unit(rng);
    for (float& x : f.h_dead) x = unit(rng);
    for (float& x : f.h_qindex) x = unit(rng);
    for (float& x : f.h_query) x = unit(rng);

    const int64_t pages = (context + f.shape.page_size - 1) / f.shape.page_size;
    const int64_t rows = pages * f.shape.n_head_kv * f.shape.page_size;
    const int64_t scales_per_row = f.shape.head_dim / 64;
    f.h_key.resize(static_cast<size_t>(rows * f.shape.head_dim));
    f.h_value.resize(static_cast<size_t>(rows * f.shape.head_dim));
    f.h_key_scale.resize(static_cast<size_t>(rows * scales_per_row));
    f.h_value_scale.resize(static_cast<size_t>(rows * scales_per_row));
    f.h_page_table.resize(static_cast<size_t>(pages));
    for (auto& x : f.h_key) x = static_cast<int8_t>(code(rng));
    for (auto& x : f.h_value) x = static_cast<int8_t>(code(rng));
    for (auto& x : f.h_key_scale) x = half_bits(1.0f / 64.0f);
    for (auto& x : f.h_value_scale) x = half_bits(1.0f / 64.0f);
    for (int64_t p = 0; p < pages; ++p) f.h_page_table[p] = static_cast<int32_t>(p);
    return f;
}

struct DeviceBuffers {
    float *pooled = nullptr, *dead = nullptr, *qindex = nullptr, *query = nullptr;
    int32_t *steps = nullptr, *ids = nullptr;
    float *scores = nullptr, *attn = nullptr;
    int8_t *key = nullptr, *value = nullptr;
    uint16_t *key_scale = nullptr, *value_scale = nullptr;
    int32_t* page_table = nullptr;
    k::QsaAttnPools pools{};

    explicit DeviceBuffers(const DeviceFixture& f) {
        pooled = upload(f.h_pooled);
        dead = upload(f.h_dead);
        qindex = upload(f.h_qindex);
        query = upload(f.h_query);
        steps = upload(f.h_steps);
        key = upload(f.h_key);
        value = upload(f.h_value);
        key_scale = upload(f.h_key_scale);
        value_scale = upload(f.h_value_scale);
        page_table = upload(f.h_page_table);
        pools.k_q = key;
        pools.v_q = value;
        pools.k_scale = key_scale;
        pools.v_scale = value_scale;
        pools.page_table = page_table;

        const size_t score_count = static_cast<size_t>(f.query_count * f.max_blocks);
        const size_t id_count = static_cast<size_t>(f.query_count * f.cap);
        const size_t attn_count = static_cast<size_t>(f.query_count * f.shape.n_head * f.shape.head_dim);
        check(cudaMalloc(&scores, score_count * sizeof(float)), "score allocation");
        check(cudaMalloc(&ids, id_count * sizeof(int32_t)), "ids allocation");
        check(cudaMalloc(&attn, attn_count * sizeof(float)), "attention allocation");
    }

    ~DeviceBuffers() {
        cudaFree(pooled); cudaFree(dead); cudaFree(qindex); cudaFree(query); cudaFree(steps);
        cudaFree(scores); cudaFree(ids); cudaFree(attn);
        cudaFree(key); cudaFree(value); cudaFree(key_scale); cudaFree(value_scale); cudaFree(page_table);
    }
};

void run_device(int device, int64_t context, int64_t queries, int repetitions,
                bool thread_path, const char* arm, const char* override_value,
                const char* sm70_perf, const char* defaults_value) {
    check(cudaSetDevice(device), "cudaSetDevice");
    cudaDeviceProp property{};
    check(cudaGetDeviceProperties(&property, device), "cudaGetDeviceProperties");
    if (property.major != 7 || property.minor != 0) {
        std::printf("device=%d name=%s sm=%d.%d status=SKIP (characterization is sm_70 only)\n",
                    device, property.name, property.major, property.minor);
        return;
    }
    if (queries < 64 || context <= queries || repetitions < 1) {
        std::fprintf(stderr, "requires query_rows >= 64, context_cells > query_rows, repetitions >= 1\n");
        std::exit(2);
    }

    DeviceFixture fixture = make_fixture(context, queries);
    DeviceBuffers d(fixture);
    auto scoring = [&] {
        // Positive active_blocks selects the prompt scorer through the production dispatcher.
        k::qsa_block_scores(d.pooled, d.dead, d.qindex, d.steps, queries, fixture.max_blocks,
                            fixture.shape, d.scores, nullptr, fixture.live_extent);
        check(cudaGetLastError(), "production qsa_block_scores");
    };
    auto topk = [&] {
        k::qsa_block_topk(d.scores, d.steps, queries, fixture.max_blocks, fixture.cap,
                          fixture.shape, d.ids, nullptr, fixture.live_extent);
        check(cudaGetLastError(), "production qsa_block_topk");
    };
    auto prompt_attention = [&] {
        if (!k::qsa_prompt_attn_batch(d.query, d.pools, d.ids, d.steps, fixture.cap,
                                      fixture.shape, d.attn, queries, nullptr)) {
            std::fprintf(stderr, "production prompt-attention kernel refused the synthetic int8 pools\n");
            std::exit(2);
        }
        check(cudaGetLastError(), "production prompt attention");
    };

    scoring();
    topk();
    prompt_attention();
    check(cudaDeviceSynchronize(), "initial correctness synchronize");

    const TimingSamples score_samples = elapsed_samples(scoring, repetitions);
    const TimingSamples topk_samples = elapsed_samples(topk, repetitions);
    const TimingSamples attention_samples = elapsed_samples(prompt_attention, repetitions);
    const TimingSamples total_samples = elapsed_samples([&] {
        scoring();
        topk();
        prompt_attention();
    }, repetitions);

    // Recompute the three outputs once after timing so every fingerprint describes
    // the same deterministic fixture and the selected arm's final outputs.
    scoring();
    topk();
    prompt_attention();
    check(cudaDeviceSynchronize(), "fingerprint synchronize");

    const size_t score_count = static_cast<size_t>(fixture.query_count * fixture.max_blocks);
    const size_t id_count = static_cast<size_t>(fixture.query_count * fixture.cap);
    const size_t attn_count = static_cast<size_t>(fixture.query_count * fixture.shape.n_head * fixture.shape.head_dim);
    std::vector<float> host_scores(score_count), host_attn(attn_count);
    std::vector<int32_t> host_ids(id_count);
    check(cudaMemcpy(host_scores.data(), d.scores, score_count * sizeof(float), cudaMemcpyDeviceToHost), "read score output");
    check(cudaMemcpy(host_ids.data(), d.ids, id_count * sizeof(int32_t), cudaMemcpyDeviceToHost), "read top-k output");
    check(cudaMemcpy(host_attn.data(), d.attn, attn_count * sizeof(float), cudaMemcpyDeviceToHost), "read attention output");

    Fingerprint score_hash, ids_hash, attention_hash;
    uint64_t score_values = 0;
    for (int64_t row = 0; row < fixture.query_count; ++row) {
        score_hash.add(static_cast<uint64_t>(row));
        const int64_t last = fixture.h_steps[static_cast<size_t>(row * k::kStepCount + k::kStepNBid)];
        for (int64_t block = 0; block <= last; ++block) {
            uint32_t bits = 0;
            const float value = host_scores[static_cast<size_t>(row * fixture.max_blocks + block)];
            std::memcpy(&bits, &value, sizeof(bits));
            score_hash.add(bits);
            ++score_values;
        }
        ids_hash.add(static_cast<uint64_t>(row));
        const int64_t width = fixture.h_steps[static_cast<size_t>(row * k::kStepCount + k::kStepWidth)];
        for (int64_t rank = 0; rank < width; ++rank)
            ids_hash.add(static_cast<uint32_t>(host_ids[static_cast<size_t>(row * fixture.cap + rank)]));
    }
    for (float value : host_attn) {
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        attention_hash.add(bits);
    }

    std::printf("device=%d name=\"%s\" pci=%04x:%02x:%04x sm=70 arm=%s dispatch=%s "
                "scores_thread_override=%s sm70_perf=%s defaults=%s context=%lld queries=%lld "
                "live_extent=%lld cap=%lld seed=0x51A7 repetitions=%d score_values=%llu ",
                device, property.name, property.pciDomainID, property.pciBusID, property.pciDeviceID,
                arm, thread_path ? "thread-per-head" : "warp",
                override_value ? override_value : "unset",
                sm70_perf ? sm70_perf : "unset",
                defaults_value ? defaults_value : "unset",
                static_cast<long long>(context), static_cast<long long>(queries),
                static_cast<long long>(fixture.live_extent), static_cast<long long>(fixture.cap),
                repetitions, static_cast<unsigned long long>(score_values));
    print_fingerprint("score_hash", score_hash);
    std::putchar(' ');
    print_fingerprint("ids_hash", ids_hash);
    std::putchar(' ');
    print_fingerprint("attention_hash", attention_hash);
    std::putchar('\n');

    print_samples(device, arm, "scoring", score_samples);
    print_samples(device, arm, "topk", topk_samples);
    print_samples(device, arm, "prompt_attention", attention_samples);
    print_samples(device, arm, "scoring_topk_prompt_attention", total_samples);
}
}  // namespace

int main(int argc, char** argv) {
    const int64_t context = argc > 1 ? std::atoll(argv[1]) : 131072;
    const int64_t queries = argc > 2 ? std::atoll(argv[2]) : 256;
    const int repetitions = argc > 3 ? std::atoi(argv[3]) : 30;
    const char* opt_in = std::getenv("STRATA_QSA_LIVE_BLOCKS");
    if (opt_in == nullptr || std::strcmp(opt_in, "1") != 0) {
        std::fprintf(stderr, "benchmark is opt-in; set STRATA_QSA_LIVE_BLOCKS=1 (benchmark only)\n");
        return 2;
    }

    const char* override_value = std::getenv("STRATA_SCORES_THREAD");
    const char* sm70_perf = std::getenv("STRATA_SM70_PERF");
    const char* defaults_value = std::getenv("STRATA_DEFAULTS");
    const bool sm70_default = (sm70_perf == nullptr || sm70_perf[0] != '0') &&
                              !(defaults_value != nullptr && std::strcmp(defaults_value, "026") == 0);
    const bool thread_path = override_value != nullptr
        ? std::atoi(override_value) != 0
        : sm70_default;
    const char* arm = override_value == nullptr ? "default"
        : (thread_path ? "forced-thread" : "forced-warp");

    int count = 0;
    check(cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    if (count == 0) {
        std::puts("SKIP: no CUDA device visible");
        return 77;
    }
    std::printf("qsa_sm70_dispatch_characterization version=2 context=%lld queries=%lld repetitions=%d "
                "arm=%s expected_dispatch=%s score_override=%s sm70_default_enabled=%s "
                "sm70_perf=%s defaults=%s\n",
                static_cast<long long>(context), static_cast<long long>(queries), repetitions,
                arm, thread_path ? "thread-per-head" : "warp",
                override_value ? override_value : "unset",
                sm70_default ? "true" : "false",
                sm70_perf ? sm70_perf : "unset",
                defaults_value ? defaults_value : "unset");

    int tested = 0;
    for (int device = 0; device < count; ++device) {
        cudaDeviceProp property{};
        check(cudaGetDeviceProperties(&property, device), "cudaGetDeviceProperties");
        if (property.major == 7 && property.minor == 0) ++tested;
        run_device(device, context, queries, repetitions, thread_path, arm,
                   override_value, sm70_perf, defaults_value);
    }
    check(cudaDeviceReset(), "cudaDeviceReset");
    if (tested == 0) {
        std::puts("SKIP: no sm_70 V100 visible");
        return 77;
    }
    return 0;
}
