// Opt-in microbenchmark for PleReader's direct and io_uring backends (host I/O only).
#include "strata/ngram/ple_reader.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <cstring>
#include <random>
#include <string>
#include <vector>
namespace {
double percentile(std::vector<float> values, double q) {
    if (values.empty()) return 0.0;
    const size_t k = std::min(values.size() - 1, static_cast<size_t>(q * (values.size() - 1) + 0.5));
    std::nth_element(values.begin(), values.begin() + static_cast<ptrdiff_t>(k), values.end());
    return values[k];
}
bool number_arg(int argc, char** argv, const char* key, uint64_t& value) {
    for (int i = 1; i + 1 < argc; ++i) if (std::strcmp(argv[i], key) == 0) {
        char* end = nullptr; const unsigned long long parsed = std::strtoull(argv[i + 1], &end, 10);
        if (end == argv[i + 1] || *end != '\0') return false;
        value = parsed; return true;
    }
    return false;
}
std::string string_arg(int argc, char** argv, const char* key, const char* fallback) {
    for (int i = 1; i + 1 < argc; ++i) if (std::strcmp(argv[i], key) == 0) return argv[i + 1];
    return fallback;
}
}
int main(int argc, char** argv) {
    const std::string path = string_arg(argc, argv, "--path", "");
    const std::string mode = string_arg(argc, argv, "--mode", "both");
    uint64_t offset = 0, rows = 0, requests = 20000, batch = 16, inflight = 256, row_bytes = 90, seed = 20261222;
    if (path.empty() || !number_arg(argc, argv, "--table-offset", offset) || !number_arg(argc, argv, "--n-rows", rows)) {
        std::fprintf(stderr, "usage: ple_io_uring_bench --path FILE --table-offset BYTES --n-rows N "
                             "[--row-bytes 90|160] [--requests N] [--batch N] [--inflight N] "
                             "[--mode direct|uring|both] [--seed N]\n");
        return 2;
    }
    number_arg(argc, argv, "--requests", requests); number_arg(argc, argv, "--batch", batch);
    number_arg(argc, argv, "--inflight", inflight); number_arg(argc, argv, "--row-bytes", row_bytes);
    number_arg(argc, argv, "--seed", seed);
    if (rows == 0 || rows > UINT32_MAX || requests == 0 || batch == 0 || batch > 4096 ||
        inflight < batch || inflight > 1024 || (row_bytes != 90 && row_bytes != 160) ||
        (mode != "direct" && mode != "uring" && mode != "both")) return 2;
    std::mt19937_64 rng(seed);
    std::vector<uint32_t> indices(static_cast<size_t>(requests * batch));
    for (uint32_t& row : indices) row = static_cast<uint32_t>(rng() % rows);
    std::vector<uint8_t> output(static_cast<size_t>(batch * row_bytes));
    std::vector<const char*> modes;
    if (mode == "both") { modes = {"direct", "uring"}; std::shuffle(modes.begin(), modes.end(), rng); }
    else modes = {mode.c_str()};
    for (const char* selected : modes) {
        strata::ngram::PleReader reader;
        std::string err;
        if (!reader.open(path, offset, rows, static_cast<uint32_t>(inflight), 0, err, true,
                         static_cast<uint32_t>(row_bytes), std::strcmp(selected, "uring") == 0)) {
            std::fprintf(stderr, "%s open failed: %s\n", selected, err.c_str());
            return std::strcmp(selected, "uring") == 0 ? 77 : 1;
        }
        const std::clock_t cpu_start = std::clock();
        const auto wall_start = std::chrono::steady_clock::now();
        for (uint64_t i = 0; i < requests; ++i) {
            const auto ticket = reader.issue(indices.data() + static_cast<size_t>(i * batch),
                                             static_cast<size_t>(batch), output.data());
            if (!reader.collect(ticket, err)) {
                std::fprintf(stderr, "%s collect failed: %s\n", selected, err.c_str());
                reader.close(); return 1;
            }
        }
        const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall_start).count();
        const double cpu_s = static_cast<double>(std::clock() - cpu_start) / CLOCKS_PER_SEC;
        const auto stats = reader.snapshot();
        const double mib = static_cast<double>(stats.bytes) / (1024.0 * 1024.0);
        std::printf("{\"backend\":\"%s\",\"seed\":%llu,\"requests\":%llu,\"rows\":%llu,\"bytes\":%llu,"
                    "\"wall_s\":%.6f,\"cpu_s\":%.6f,\"cpu_cores_percent\":%.2f,"
                    "\"throughput_mib_s\":%.3f,\"rows_per_s\":%.1f,"
                    "\"read_p50_us\":%.2f,\"read_p95_us\":%.2f,\"read_p99_us\":%.2f,"
                    "\"read_samples\":%zu,\"read_requests\":%llu}\n",
                    selected, static_cast<unsigned long long>(seed), static_cast<unsigned long long>(requests),
                    static_cast<unsigned long long>(requests * batch), static_cast<unsigned long long>(stats.bytes),
                    wall_s, cpu_s, wall_s > 0 ? cpu_s / wall_s * 100.0 : 0.0,
                    wall_s > 0 ? mib / wall_s : 0.0, wall_s > 0 ? requests * batch / wall_s : 0.0,
                    percentile(stats.read_us, 0.50), percentile(stats.read_us, 0.95),
                    percentile(stats.read_us, 0.99), stats.read_us.size(),
                    static_cast<unsigned long long>(stats.reads));
        reader.close();
    }
    return 0;
}
