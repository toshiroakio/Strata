// Host-only multi-root manifest, placement and direct-reader ticket tests.
#include "strata/core/fixed_root_placement.hpp"
#include "strata/core/sha256.hpp"
#include "strata/ngram/ple_multiroot_manifest.hpp"
#include "strata/ngram/ple_multiroot_reader.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace mr = strata::ngram::multiroot;
namespace rp = strata::core::fixed_root;

namespace {

int failures = 0;

bool set_hash_verification(bool enabled) {
#if defined(_WIN32)
    return _putenv_s("STRATA_PLE_MULTIROOT_VERIFY_HASHES", enabled ? "1" : "") == 0;
#else
    return enabled ? setenv("STRATA_PLE_MULTIROOT_VERIFY_HASHES", "1", 1) == 0
                   : unsetenv("STRATA_PLE_MULTIROOT_VERIFY_HASHES") == 0;
#endif
}

#define CHECK(condition, ...) do { \
    if (!(condition)) { \
        std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
        std::fprintf(stderr, __VA_ARGS__); \
        std::fprintf(stderr, "\n"); \
        ++failures; \
    } \
} while (false)

void fill_row(uint32_t row, uint32_t bytes, uint8_t* out) {
    uint64_t x = 0x9E3779B97F4A7C15ull * (static_cast<uint64_t>(row) + 1) + 0x1234567ull;
    for (uint32_t i = 0; i < bytes; ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        out[i] = static_cast<uint8_t>(x >> 24);
    }
}

bool write_shard(const fs::path& path, uint32_t first_row, uint32_t row_count, uint32_t row_bytes) {
    const uint64_t raw = static_cast<uint64_t>(row_count) * row_bytes;
    const uint64_t padded = (raw + 4095) / 4096 * 4096;
    std::vector<uint8_t> bytes(static_cast<size_t>(padded), 0);
    for (uint32_t i = 0; i < row_count; ++i)
        fill_row(first_row + i, row_bytes, bytes.data() + static_cast<size_t>(i) * row_bytes);
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) return false;
    file.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    return static_cast<bool>(file);
}

bool check_rows(const std::vector<uint32_t>& rows, const std::vector<uint8_t>& raw, uint32_t row_bytes) {
    for (size_t i = 0; i < rows.size(); ++i) {
        std::vector<uint8_t> expected(row_bytes, 0);
        if (rows[i] < 32) fill_row(rows[i], row_bytes, expected.data());
        if (std::memcmp(expected.data(), raw.data() + i * row_bytes, row_bytes) != 0) return false;
    }
    return true;
}

mr::Manifest make_manifest(const fs::path& a, const fs::path& b) {
    mr::Manifest manifest;
    manifest.model_sha256 = std::string(64, 'c');
    manifest.row_bytes = 128;
    manifest.total_rows = 32;
    const std::string a_identity = "fs-uuid:test-root-a";
    const std::string b_identity = "fs-uuid:test-root-b";
    const uint64_t a_id = rp::root_id_from_identity(a_identity);
    const uint64_t b_id = rp::root_id_from_identity(b_identity);
    manifest.roots = {
        {a_id, a_identity, fs::canonical(a).string(), 1u << 20},
        {b_id, b_identity, fs::canonical(b).string(), 1u << 20}
    };
    manifest.shards = {
        {a_id, "ple-a.rows", 0, 16, 0, 16 * 128, std::string(64, 'a')},
        {b_id, "ple-b.rows", 16, 16, 0, 16 * 128, std::string(64, 'b')}
    };
    return manifest;
}

bool write_manifest(const fs::path& path, mr::Manifest& manifest) {
    std::string text, err;
    if (!mr::serialize(manifest, text, err)) {
        std::fprintf(stderr, "manifest serialize: %s\n", err.c_str());
        return false;
    }
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) return false;
    file.write(text.data(), static_cast<std::streamsize>(text.size()));
    return static_cast<bool>(file);
}

int test_placement() {
    constexpr std::array<uint64_t, 2> old_roots{{
        rp::root_id_from_identity("nvme:uuid-a"),
        rp::root_id_from_identity("nvme:uuid-b")
    }};
    constexpr std::array<uint64_t, 3> new_roots{{
        rp::root_id_from_identity("nvme:uuid-a"),
        rp::root_id_from_identity("nvme:uuid-b"),
        rp::root_id_from_identity("nvme:uuid-c")
    }};
    static_assert(rp::valid_roots(old_roots));
    static_assert(rp::valid_roots(new_roots));
    static_assert(rp::root_id_from_identity("nvme:uuid-a") ==
                  rp::root_id_from_identity("nvme:uuid-a"));

    std::vector<rp::ExpertMove> moves;
    std::string err;
    CHECK(rp::plan_expert_migrations(128, 512, old_roots, new_roots, moves, err),
          "add-root migration plan: %s", err.c_str());
    for (const auto& move : moves)
        CHECK(move.to_root == new_roots[2], "adding a root moved an expert between existing roots");
    CHECK(!moves.empty() && moves.size() < 128u * 512u, "adding one root should remap a strict subset");

    constexpr std::array<uint64_t, 2> after_remove{{new_roots[0], new_roots[2]}};
    CHECK(rp::plan_expert_migrations(128, 512, new_roots, after_remove, moves, err),
          "remove-root migration plan: %s", err.c_str());
    for (const auto& move : moves)
        CHECK(move.from_root == new_roots[1], "removing a root moved an expert not owned by that root");
    return failures ? 1 : 0;
}

}  // namespace

int main() {
    const fs::path temp = fs::temp_directory_path() / "strata_ple_multiroot_test";
    const fs::path a = temp / "root-a";
    const fs::path b = temp / "root-b";
    std::error_code ec;
    fs::remove_all(temp, ec);
    fs::create_directories(a, ec);
    fs::create_directories(b, ec);
    if (ec || !write_shard(a / "ple-a.rows", 0, 16, 128) ||
        !write_shard(b / "ple-b.rows", 16, 16, 128)) {
        std::fprintf(stderr, "cannot create the synthetic PLE shards\n");
        return 1;
    }

    mr::Manifest manifest = make_manifest(a, b);
    std::string serialized, err;
    CHECK(strata::core::sha256::file_range((a / "ple-a.rows").string(), 0, 16 * 128,
                                            manifest.shards[0].sha256, err),
          "hash first fixture shard: %s", err.c_str());
    CHECK(strata::core::sha256::file_range((b / "ple-b.rows").string(), 0, 16 * 128,
                                            manifest.shards[1].sha256, err),
          "hash second fixture shard: %s", err.c_str());
    CHECK(mr::serialize(manifest, serialized, err), "manifest serialize: %s", err.c_str());
    mr::Manifest parsed;
    CHECK(mr::parse(serialized, parsed, err), "manifest round-trip: %s", err.c_str());
    std::string serialized_again;
    CHECK(mr::serialize(parsed, serialized_again, err), "manifest re-serialize: %s", err.c_str());
    CHECK(serialized == serialized_again, "manifest serialization is not deterministic");

#if defined(_WIN32)
    const std::string python_packer_fixture =
        R"PLE({"manifest_version":1,"model_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","tensor_name":"per_layer_token_embd.weight","row_bytes":170,"total_rows":1,"roots":[{"root_id":"6d405bc14f199923","identity":"fs-uuid:test-root","path":"C:/ple-root","capacity_bytes":4096}],"shards":[{"root_id":"6d405bc14f199923","relative_path":"ple-shard.bin","first_row":0,"row_count":1,"byte_offset":0,"byte_length":170,"sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}],"expert_placements":[],"control_hash":"e54700b7ed8b62a5"})PLE";
#else
    const std::string python_packer_fixture =
        R"PLE({"manifest_version":1,"model_sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","tensor_name":"per_layer_token_embd.weight","row_bytes":170,"total_rows":1,"roots":[{"root_id":"6d405bc14f199923","identity":"fs-uuid:test-root","path":"/tmp/ple-root","capacity_bytes":4096}],"shards":[{"root_id":"6d405bc14f199923","relative_path":"ple-shard.bin","first_row":0,"row_count":1,"byte_offset":0,"byte_length":170,"sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}],"expert_placements":[],"control_hash":"b35e845ab0099826"})PLE";
#endif
    mr::Manifest python_parsed;
    CHECK(mr::parse(python_packer_fixture, python_parsed, err),
          "Python packer canonical JSON fixture must pass mr::parse/validate: %s", err.c_str());

    mr::Manifest broken = parsed;
    broken.shards[1].first_row = 15;
    std::string ignored;
    CHECK(!mr::serialize(broken, ignored, err), "overlapping row ranges must be rejected");
    broken = parsed;
    broken.shards[1].byte_offset = 1;
    CHECK(!mr::serialize(broken, ignored, err), "unaligned direct-I/O shard offsets must be rejected");

    std::string tampered = serialized;
    const std::string needle = "\"model_sha256\":\"";
    const size_t at = tampered.find(needle);
    CHECK(at != std::string::npos, "serialized manifest has no model hash");
    if (at != std::string::npos) tampered[at + needle.size()] = 'd';
    CHECK(!mr::parse(tampered, broken, err), "control hash must reject a modified manifest");

    const fs::path manifest_path = temp / "ple-manifest.json";
    CHECK(write_manifest(manifest_path, manifest), "cannot write manifest fixture");
    test_placement();

    strata::ngram::PleMultiRootReader reader;

    // The opt-in verifier must reject changed shard bytes before any reader
    // publishes a root. This check is independent of O_DIRECT availability.
    {
        std::fstream file(a / "ple-a.rows", std::ios::binary | std::ios::in | std::ios::out);
        char first = 0;
        bool changed = static_cast<bool>(file.read(&first, 1));
        if (changed) {
            first ^= 0x5a;
            file.seekp(0, std::ios::beg);
            file.write(&first, 1);
            changed = static_cast<bool>(file);
        }
        CHECK(changed, "could not tamper with the first PLE shard fixture");
    }
    CHECK(set_hash_verification(true), "cannot enable PLE hash verification for the test");
    const bool tampered_open = reader.open(manifest_path.string(), 32, 128, 8, 64, err, true);
    CHECK(!tampered_open, "opt-in SHA-256 verifier accepted a modified PLE shard");
    CHECK(err.find("SHA-256 mismatch") != std::string::npos,
          "tampered shard was not rejected by the content hash: %s", err.c_str());
    CHECK(write_shard(a / "ple-a.rows", 0, 16, 128), "cannot restore PLE shard fixture");
    CHECK(set_hash_verification(false), "cannot disable PLE hash verification after the test");

    CHECK(reader.open(manifest_path.string(), 32, 128, 8, 64, err, true),
          "multi-root open: %s", err.c_str());
    if (!reader.is_open()) {
        std::fprintf(stderr, "direct I/O unavailable or reader open failed: %s\n", err.c_str());
        fs::remove_all(temp, ec);
        if (err.find("O_DIRECT") != std::string::npos ||
            err.find("unbuffered") != std::string::npos ||
            err.find("direct I/O") != std::string::npos) return 77;
        return 1;
    }

    // Each root receives one sub-ticket. Each child's existing PleReader
    // coalesces all rows sharing a 4 KiB page inside this parent ticket.
    const std::vector<uint32_t> rows{0, 1, 2, 0, 16, 17, 18, 16, UINT32_MAX};
    std::vector<uint8_t> raw(rows.size() * 128, 0xCC);
    const auto t = reader.issue(rows.data(), rows.size(), raw.data());
    CHECK(reader.collect(t, err), "multi-root collect: %s", err.c_str());
    CHECK(check_rows(rows, raw, 128), "multi-root row scatter or out-of-range zeroing differs");
    const auto stats = reader.snapshot();
    CHECK(stats.reads == 2, "expected one page read per root, got %llu",
          static_cast<unsigned long long>(stats.reads));
    CHECK(stats.dedup_rows == 6, "expected six page-coalesced rows, got %llu",
          static_cast<unsigned long long>(stats.dedup_rows));

    // Rows 15 and 16 are adjacent globally but live on different roots:
    // they must remain two direct reads, never one cross-file coalesced read.
    reader.close();
    CHECK(reader.open(manifest_path.string(), 32, 128, 8, 64, err, true),
          "reopen for shard-boundary test: %s", err.c_str());
    const std::vector<uint32_t> boundary{15, 16};
    raw.assign(boundary.size() * 128, 0xCC);
    const auto boundary_ticket = reader.issue(boundary.data(), boundary.size(), raw.data());
    CHECK(reader.collect(boundary_ticket, err), "boundary collect: %s", err.c_str());
    CHECK(check_rows(boundary, raw, 128), "shard-boundary bytes differ");
    const auto boundary_stats = reader.snapshot();
    CHECK(boundary_stats.reads == 2, "global boundary unexpectedly coalesced across roots");

    // An open/root-set change cannot retire a child reader while its parent
    // ticket is outstanding. The old ticket remains collectible.
    const std::vector<uint32_t> pending_rows{3, 19};
    raw.assign(pending_rows.size() * 128, 0xCC);
    const auto pending = reader.issue(pending_rows.data(), pending_rows.size(), raw.data());
    CHECK(!reader.open(manifest_path.string(), 32, 128, 8, 64, err, true),
          "root-set change should reject an outstanding ticket");
    CHECK(err.find("tickets are outstanding") != std::string::npos,
          "root-set refusal did not explain outstanding tickets");
    CHECK(reader.collect(pending, err), "old root-set ticket was lost: %s", err.c_str());
    CHECK(check_rows(pending_rows, raw, 128), "old root-set ticket bytes differ");

    // Inject an error on one root. collect must still drain the other root's
    // ticket, clear the parent ticket and suppress partial data publication.
    const uint64_t failed_root = parsed.roots[1].id;
    reader.set_injected_error_root(failed_root, true);
    const std::vector<uint32_t> error_rows{4, 20};
    raw.assign(error_rows.size() * 128, 0xCC);
    const auto failed = reader.issue(error_rows.data(), error_rows.size(), raw.data());
    CHECK(!reader.collect(failed, err), "injected root error was not surfaced");
    CHECK(reader.outstanding_tickets() == 0, "failed ticket remained outstanding");
    CHECK(std::all_of(raw.begin(), raw.end(), [](uint8_t x) { return x == 0; }),
          "failed ticket published a partial result");
    reader.set_injected_error_root(failed_root, false);

    raw.assign(error_rows.size() * 128, 0xCC);
    const auto after_error = reader.issue(error_rows.data(), error_rows.size(), raw.data());
    CHECK(reader.collect(after_error, err), "ticket after injected error was lost: %s", err.c_str());
    CHECK(check_rows(error_rows, raw, 128), "ticket after injected error differs");
    CHECK(reader.outstanding_tickets() == 0, "ticket accounting is not empty at completion");

    reader.close();
    fs::remove_all(temp, ec);
    if (failures) {
        std::fprintf(stderr, "%d multi-root check(s) failed\n", failures);
        return 1;
    }
    std::puts("ple_multiroot_test: ok");
    return 0;
}
