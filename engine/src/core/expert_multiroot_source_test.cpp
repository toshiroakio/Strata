// Host-only tests for the expert multi-root store (Stage B): manifest load, the PLE reader's
// resolution order (canonical root, regular file, no escape, padded extent, opt-in SHA-256), the
// geometry cross-check against ExpertLayout, and the blob pointers it hands out.
//
// The canonical JSON fixture below is emitted by terminal/tools/expert_multiroot_pack.py and pinned
// there too: parse() must accept it and serialize() must return it byte for byte, which is the
// cross-language pin between the packer and the engine's manifest format (expert_multiroot_manifest.hpp).
#include "strata/core/expert_multiroot_source.hpp"
#include "strata/core/sha256.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;
namespace em = strata::core::expert_multiroot;
namespace cpu = strata::kernels::cpu;

namespace {

int failures = 0;
#define CHECK(condition, ...) do { \
    if (!(condition)) { \
        std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
        std::fprintf(stderr, __VA_ARGS__); \
        std::fprintf(stderr, "\n"); \
        ++failures; \
    } \
} while (false)

bool set_environment(const char* name, const char* value) {
#if defined(_WIN32)
    return _putenv_s(name, value) == 0;
#else
    return setenv(name, value, 1) == 0;
#endif
}

bool unset_environment(const char* name) {
#if defined(_WIN32)
    return _putenv_s(name, "") == 0;
#else
    return unsetenv(name) == 0;
#endif
}

// The canonical blob geometry (kernels/cpu/expert.hpp): BLOB = 3 * (H * FF * BB / QK) = 1,382,400.
constexpr uint64_t kBlob = cpu::BLOB;
constexpr uint64_t kPage = 4096;
constexpr uint64_t kPadded = ((kBlob + kPage - 1) / kPage) * kPage;  // 1,384,448

#ifdef _WIN32
const char* const kFixture =
    R"JSON({"manifest_version":1,"model_sha256":"8534ea072180575b9067578684e0982d6020dbd4f8fb22ddf3d72d7f29e4c895","n_layers":1,"experts_per_layer":2,"roots":[{"root_id":"92d5a36faf5414df","identity":"fs-uuid:expert-fixture-root","path":"C:/expert-fixture-root","capacity_bytes":2768896}],"expert_blobs":[{"layer":0,"expert":0,"root_id":"92d5a36faf5414df","relative_path":"expert-multiroot-8534ea072180575b-92d5a36faf5414df.bin","byte_offset":0,"byte_length":1382400,"sha256":"5590e5e8cd7df8171716b35d8e13003eb185e41c58a080a730a9ad199831b064"},{"layer":0,"expert":1,"root_id":"92d5a36faf5414df","relative_path":"expert-multiroot-8534ea072180575b-92d5a36faf5414df.bin","byte_offset":1384448,"byte_length":1382400,"sha256":"973de482138584910f544d1ef49b0cda940a09d9fe3e7121106077e0f24aae2e"}],"control_hash":"801617765765b302"})JSON";
#else
const char* const kFixture =
    R"JSON({"manifest_version":1,"model_sha256":"8534ea072180575b9067578684e0982d6020dbd4f8fb22ddf3d72d7f29e4c895","n_layers":1,"experts_per_layer":2,"roots":[{"root_id":"92d5a36faf5414df","identity":"fs-uuid:expert-fixture-root","path":"/tmp/expert-fixture-root","capacity_bytes":2768896}],"expert_blobs":[{"layer":0,"expert":0,"root_id":"92d5a36faf5414df","relative_path":"expert-multiroot-8534ea072180575b-92d5a36faf5414df.bin","byte_offset":0,"byte_length":1382400,"sha256":"5590e5e8cd7df8171716b35d8e13003eb185e41c58a080a730a9ad199831b064"},{"layer":0,"expert":1,"root_id":"92d5a36faf5414df","relative_path":"expert-multiroot-8534ea072180575b-92d5a36faf5414df.bin","byte_offset":1384448,"byte_length":1382400,"sha256":"973de482138584910f544d1ef49b0cda940a09d9fe3e7121106077e0f24aae2e"}],"control_hash":"a14a3bfeecbafa69"})JSON";
#endif

// The blob content shared with the Python test: byte i of blob key k is (i * 37 + 11 + k * 101) & 0xFF.
std::vector<uint8_t> pattern(size_t key) {
    std::vector<uint8_t> out((size_t) kBlob);
    for (size_t i = 0; i < out.size(); ++i)
        out[i] = static_cast<uint8_t>((i * 37 + 11 + key * 101) & 0xFF);
    return out;
}

std::string sha256_of(const std::vector<uint8_t>& data) {
    return strata::core::sha256::digest_hex(data.data(), data.size());
}

bool write_bytes(const fs::path& path, const std::vector<uint8_t>& data) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) return false;
    file.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    file.flush();
    return static_cast<bool>(file);
}

bool write_text(const fs::path& path, const std::string& text) {
    return write_bytes(path, std::vector<uint8_t>(text.begin(), text.end()));
}

// One padded file per root: two blobs back to back (contiguous 4096-aligned extents from 0, the v1 rule).
bool write_store_files(const fs::path& root_a, const fs::path& root_b) {
    const std::pair<fs::path, size_t> files[] = {
        {root_a / "experts-a.bin", 0}, {root_b / "experts-b.bin", 2}};
    for (const auto& f : files) {
        std::vector<uint8_t> file((size_t) (2 * kPadded), 0);
        const std::vector<uint8_t> first = pattern(f.second);
        const std::vector<uint8_t> second = pattern(f.second + 1);
        std::memcpy(file.data(), first.data(), first.size());
        std::memcpy(file.data() + kPadded, second.data(), second.size());
        if (!write_bytes(f.first, file)) return false;
    }
    return true;
}

// A 2x2 store fixture: root-a owns (0,0) and (0,1); root-b owns (1,0) and (1,1).
em::Manifest make_store_manifest(const fs::path& root_a, const fs::path& root_b) {
    em::Manifest manifest;
    manifest.model_sha256 = std::string(64, 'e');
    manifest.n_layers = 2;
    manifest.experts_per_layer = 2;
    const std::string identity_a = "fs-uuid:expert-store-a";
    const std::string identity_b = "fs-uuid:expert-store-b";
    const uint64_t id_a = strata::core::stable_identity_hash(identity_a);
    const uint64_t id_b = strata::core::stable_identity_hash(identity_b);
    manifest.roots = {
        {id_a, identity_a, fs::absolute(root_a).string(), 2 * kPadded},
        {id_b, identity_b, fs::absolute(root_b).string(), 2 * kPadded},
    };
    manifest.blobs = {
        {0, 0, id_a, "experts-a.bin", 0, kBlob, sha256_of(pattern(0))},
        {0, 1, id_a, "experts-a.bin", kPadded, kBlob, sha256_of(pattern(1))},
        {1, 0, id_b, "experts-b.bin", 0, kBlob, sha256_of(pattern(2))},
        {1, 1, id_b, "experts-b.bin", kPadded, kBlob, sha256_of(pattern(3))},
    };
    return manifest;
}

cpu::ExpertLayout make_layout(int64_t n_layers = 2, int64_t n_expert = 2) {
    cpu::ExpertLayout layout;
    layout.n_layers = n_layers;
    layout.n_expert = n_expert;
    layout.native = false;
    layout.total = (uint64_t) n_layers * (uint64_t) n_expert * kBlob;
    return layout;
}

// Writes the fixture manifest next to the store files and returns its path (empty on failure).
fs::path write_manifest(const fs::path& dir, const em::Manifest& manifest) {
    std::string encoded, err;
    if (!em::serialize(const_cast<em::Manifest&>(manifest), encoded, err)) {
        std::fprintf(stderr, "fixture manifest serialize failed: %s\n", err.c_str());
        return {};
    }
    const fs::path path = dir / "store.json";
    if (!write_text(path, encoded)) {
        std::fprintf(stderr, "cannot write fixture manifest %s\n", path.string().c_str());
        return {};
    }
    return path;
}

void test_fixture_round_trip() {
    em::Manifest parsed;
    std::string err;
    CHECK(em::parse(kFixture, parsed, err), "the packer's fixture manifest must parse: %s", err.c_str());
    std::string out;
    CHECK(em::serialize(parsed, out, err), "fixture re-serialize failed: %s", err.c_str());
    CHECK(out == kFixture, "the fixture must serialize byte for byte back to itself");
    CHECK(parsed.n_layers == 1 && parsed.experts_per_layer == 2, "fixture geometry differs");
    CHECK(parsed.roots.size() == 1 && parsed.blobs.size() == 2, "fixture entry counts differ");
}

void test_store_opens_and_serves(const fs::path& temp) {
    const fs::path root_a = temp / "store-a";
    const fs::path root_b = temp / "store-b";
    std::error_code ec;
    fs::create_directories(root_a, ec);
    fs::create_directories(root_b, ec);
    CHECK(!ec, "cannot create store root directories: %s", ec.message().c_str());
    CHECK(write_store_files(root_a, root_b), "cannot write store blob files");
    const fs::path manifest_path = write_manifest(temp, make_store_manifest(root_a, root_b));
    CHECK(!manifest_path.empty(), "no fixture manifest");
    if (manifest_path.empty()) return;

    const cpu::ExpertLayout layout = make_layout();
    strata::core::MultiRootExpertStore store;
    std::string err;
    CHECK(store.open(manifest_path.string(), 2, 2, layout, err), "store open failed: %s", err.c_str());
    CHECK(store.is_open(), "store must be open");
    CHECK(store.root_count() == 2, "root count differs: %zu", store.root_count());
    CHECK(store.blob_count() == 4, "blob count differs: %zu", store.blob_count());
    CHECK(store.opened_files().size() == 2, "opened file count differs: %zu", store.opened_files().size());
    CHECK(store.manifest_path() == manifest_path.string(), "manifest path differs");
    if (!store.is_open()) return;

    const std::vector<uint8_t> contents[4] = {pattern(0), pattern(1), pattern(2), pattern(3)};
    const int64_t keys[4][2] = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
    for (int i = 0; i < 4; ++i) {
        const uint8_t* blob = store.blob(keys[i][0], keys[i][1]);
        CHECK(blob != nullptr, "blob (%lld, %lld) is null", (long long) keys[i][0], (long long) keys[i][1]);
        if (blob)
            CHECK(std::memcmp(blob, contents[i].data(), contents[i].size()) == 0,
                  "blob (%lld, %lld) content differs", (long long) keys[i][0], (long long) keys[i][1]);
    }
    // The pointers stay valid while the store is open (they point into the read-only mappings).
    const uint8_t* first = store.blob(0, 0);
    CHECK(first == store.blob(0, 0), "blob pointers are not stable across calls");
    CHECK(store.reads() == 6, "read count differs: %lld", (long long) store.reads());
    // Outside the geometry: null, and not counted as reads.
    CHECK(store.blob(-1, 0) == nullptr, "negative layer must be null");
    CHECK(store.blob(2, 0) == nullptr, "layer past the geometry must be null");
    CHECK(store.blob(0, 2) == nullptr, "expert past the geometry must be null");
    CHECK(store.reads() == 6, "null reads must not be counted: %lld", (long long) store.reads());

    store.close();
    CHECK(!store.is_open(), "store must be closed");
    CHECK(store.blob(0, 0) == nullptr, "a closed store serves nothing");
    CHECK(store.opened_files().empty(), "a closed store lists no files");
    // close() on a closed store is safe, and open() again re-resolves everything.
    store.close();
    CHECK(store.open(manifest_path.string(), 2, 2, layout, err), "re-open failed: %s", err.c_str());
    CHECK(store.blob(1, 1) != nullptr, "re-opened store serves blobs");
    store.close();
}

void test_refuses_wrong_geometry(const fs::path& temp) {
    const fs::path root_a = temp / "geom-a";
    const fs::path root_b = temp / "geom-b";
    std::error_code ec;
    fs::create_directories(root_a, ec);
    fs::create_directories(root_b, ec);
    CHECK(write_store_files(root_a, root_b), "cannot write store blob files");
    const fs::path manifest_path = write_manifest(temp, make_store_manifest(root_a, root_b));
    if (manifest_path.empty()) return;

    const cpu::ExpertLayout layout = make_layout();
    strata::core::MultiRootExpertStore store;
    std::string err;
    CHECK(!store.open(manifest_path.string(), 3, 2, layout, err), "a wrong layer count must be refused");
    CHECK(err.find("geometry") != std::string::npos, "the error must name the geometry: %s", err.c_str());
    CHECK(!store.is_open(), "a refused open must stay closed");
    CHECK(!store.open(manifest_path.string(), 2, 4, layout, err), "a wrong expert count must be refused");
    CHECK(err.find("geometry") != std::string::npos, "the error must name the geometry: %s", err.c_str());
    CHECK(!store.open(manifest_path.string(), 0, 0, layout, err), "an empty geometry must be refused");
}

void test_refuses_wrong_blob_length(const fs::path& temp) {
    const fs::path root_a = temp / "len-a";
    const fs::path root_b = temp / "len-b";
    std::error_code ec;
    fs::create_directories(root_a, ec);
    fs::create_directories(root_b, ec);
    CHECK(write_store_files(root_a, root_b), "cannot write store blob files");
    em::Manifest manifest = make_store_manifest(root_a, root_b);
    manifest.blobs[1].byte_length = kBlob - 1;  // no longer what ExpertLayout says (0, 1) holds
    const fs::path manifest_path = write_manifest(temp, manifest);
    if (manifest_path.empty()) return;

    const cpu::ExpertLayout layout = make_layout();
    strata::core::MultiRootExpertStore store;
    std::string err;
    CHECK(!store.open(manifest_path.string(), 2, 2, layout, err), "a blob length disagreement must be refused");
    CHECK(err.find("does not describe the pack") != std::string::npos,
          "the error must name the pack mismatch: %s", err.c_str());
    CHECK(!store.is_open(), "a refused open must stay closed");
}

void test_refuses_missing_blob_file(const fs::path& temp) {
    const fs::path root_a = temp / "miss-a";
    const fs::path root_b = temp / "miss-b";
    std::error_code ec;
    fs::create_directories(root_a, ec);
    fs::create_directories(root_b, ec);
    // Only root-b's file exists; root-a's is missing.
    {
        std::vector<uint8_t> file((size_t) (2 * kPadded), 0);
        const std::vector<uint8_t> first = pattern(2);
        const std::vector<uint8_t> second = pattern(3);
        std::memcpy(file.data(), first.data(), first.size());
        std::memcpy(file.data() + kPadded, second.data(), second.size());
        CHECK(write_bytes(root_b / "experts-b.bin", file), "cannot write the present blob file");
    }
    const fs::path manifest_path = write_manifest(temp, make_store_manifest(root_a, root_b));
    if (manifest_path.empty()) return;

    const cpu::ExpertLayout layout = make_layout();
    strata::core::MultiRootExpertStore store;
    std::string err;
    CHECK(!store.open(manifest_path.string(), 2, 2, layout, err), "a missing blob file must be refused");
    CHECK(err.find("cannot resolve blob file") != std::string::npos,
          "the error must name the unresolved file: %s", err.c_str());
    CHECK(!store.is_open(), "a refused open must stay closed");
    CHECK(store.opened_files().empty(), "a refused open must publish nothing");
}

void test_refuses_unpadded_file(const fs::path& temp) {
    const fs::path root_a = temp / "pad-a";
    const fs::path root_b = temp / "pad-b";
    std::error_code ec;
    fs::create_directories(root_a, ec);
    fs::create_directories(root_b, ec);
    CHECK(write_store_files(root_a, root_b), "cannot write store blob files");
    // Truncate root-a's file below the final padded extent (the manifest promises the padding).
    std::vector<uint8_t> truncated((size_t) (kPadded + kBlob), 0);
    const std::vector<uint8_t> first = pattern(0);
    std::memcpy(truncated.data(), first.data(), first.size());
    CHECK(write_bytes(root_a / "experts-a.bin", truncated), "cannot write the truncated blob file");
    const fs::path manifest_path = write_manifest(temp, make_store_manifest(root_a, root_b));
    if (manifest_path.empty()) return;

    const cpu::ExpertLayout layout = make_layout();
    strata::core::MultiRootExpertStore store;
    std::string err;
    CHECK(!store.open(manifest_path.string(), 2, 2, layout, err), "an unpadded blob file must be refused");
    CHECK(err.find("not padded") != std::string::npos, "the error must name the padding: %s", err.c_str());
    CHECK(!store.is_open(), "a refused open must stay closed");
}

void test_refuses_native_layout(const fs::path& temp) {
    const fs::path root_a = temp / "nat-a";
    const fs::path root_b = temp / "nat-b";
    std::error_code ec;
    fs::create_directories(root_a, ec);
    fs::create_directories(root_b, ec);
    CHECK(write_store_files(root_a, root_b), "cannot write store blob files");
    const fs::path manifest_path = write_manifest(temp, make_store_manifest(root_a, root_b));
    if (manifest_path.empty()) return;

    cpu::ExpertLayout layout = make_layout();
    layout.native = true;  // a native (IQ) pack: per-layer blob sizes, not the canonical BLOB
    layout.bytes = {kBlob, kBlob};
    layout.offset = {0, 2 * kBlob};
    strata::core::MultiRootExpertStore store;
    std::string err;
    CHECK(!store.open(manifest_path.string(), 2, 2, layout, err), "a native layout must be refused");
    CHECK(err.find("native") != std::string::npos, "the error must name the native layout: %s", err.c_str());
    CHECK(!store.is_open(), "a refused open must stay closed");
}

void test_verify_hashes_opt_in(const fs::path& temp) {
    const fs::path root_a = temp / "hash-a";
    const fs::path root_b = temp / "hash-b";
    std::error_code ec;
    fs::create_directories(root_a, ec);
    fs::create_directories(root_b, ec);
    CHECK(write_store_files(root_a, root_b), "cannot write store blob files");
    const fs::path manifest_path = write_manifest(temp, make_store_manifest(root_a, root_b));
    if (manifest_path.empty()) return;
    const cpu::ExpertLayout layout = make_layout();

    // Off by default: the structural checks only, no hashing.
    CHECK(unset_environment("STRATA_EXPERT_MULTIROOT_VERIFY_HASHES"), "cannot clear the verify flag");
    {
        strata::core::MultiRootExpertStore store;
        std::string err;
        CHECK(store.open(manifest_path.string(), 2, 2, layout, err),
              "open without verification must succeed: %s", err.c_str());
    }

    // Corrupt the first blob of root-a (same size, different bytes): the structural checks still pass.
    std::vector<uint8_t> corrupted((size_t) (2 * kPadded), 0);
    const std::vector<uint8_t> wrong = pattern(9);
    const std::vector<uint8_t> second = pattern(1);
    std::memcpy(corrupted.data(), wrong.data(), wrong.size());
    std::memcpy(corrupted.data() + kPadded, second.data(), second.size());
    CHECK(write_bytes(root_a / "experts-a.bin", corrupted), "cannot write the corrupted blob file");

    CHECK(set_environment("STRATA_EXPERT_MULTIROOT_VERIFY_HASHES", "1"), "cannot set the verify flag");
    {
        strata::core::MultiRootExpertStore store;
        std::string err;
        CHECK(!store.open(manifest_path.string(), 2, 2, layout, err),
              "verification must reject the corrupted blob");
        CHECK(err.find("SHA-256 mismatch") != std::string::npos,
              "the error must name the mismatch: %s", err.c_str());
        CHECK(!store.is_open(), "a refused open must stay closed");
        CHECK(store.opened_files().empty(), "a refused open must publish nothing");
    }
    // The flag is opt-in: without it the same corrupted file still opens (structure only).
    CHECK(unset_environment("STRATA_EXPERT_MULTIROOT_VERIFY_HASHES"), "cannot clear the verify flag");
    {
        strata::core::MultiRootExpertStore store;
        std::string err;
        CHECK(store.open(manifest_path.string(), 2, 2, layout, err),
              "the flag must stay opt-in: %s", err.c_str());
        store.close();
    }
}

void test_open_does_not_check_model_identity(const fs::path& temp) {
    const fs::path root_a = temp / "ident-a";
    const fs::path root_b = temp / "ident-b";
    std::error_code ec;
    fs::create_directories(root_a, ec);
    fs::create_directories(root_b, ec);
    CHECK(write_store_files(root_a, root_b), "cannot write store blob files");
    // The fixed Stage B decision: model_sha256 and the roots' filesystem identity are checked at pack
    // time (terminal/tools/expert_multiroot_pack.py); open() resolves paths and (opt-in) hashes blobs.
    // A manifest whose model hash matches no pack on this machine still opens.
    em::Manifest manifest = make_store_manifest(root_a, root_b);
    manifest.model_sha256 = std::string(64, 'd');
    const fs::path manifest_path = write_manifest(temp, manifest);
    if (manifest_path.empty()) return;

    const cpu::ExpertLayout layout = make_layout();
    strata::core::MultiRootExpertStore store;
    std::string err;
    CHECK(store.open(manifest_path.string(), 2, 2, layout, err),
          "open must not check the model identity: %s", err.c_str());
    CHECK(store.blob(0, 0) != nullptr, "the store must serve blobs");
    store.close();
}

void test_refuses_missing_manifest(const fs::path& temp) {
    const cpu::ExpertLayout layout = make_layout();
    strata::core::MultiRootExpertStore store;
    std::string err;
    const fs::path missing = temp / "no-such-manifest.json";
    CHECK(!store.open(missing.string(), 2, 2, layout, err), "a missing manifest must be refused");
    CHECK(!store.is_open(), "a refused open must stay closed");
    CHECK(err.find("expert multi-root manifest") != std::string::npos,
          "the error must come from the manifest loader: %s", err.c_str());
}

}  // namespace

int main() {
    const fs::path temp = fs::temp_directory_path() / "strata_expert_multiroot_source_test";
    std::error_code ec;
    fs::remove_all(temp, ec);
    fs::create_directories(temp, ec);
    if (ec) {
        std::fprintf(stderr, "cannot create test directory: %s\n", ec.message().c_str());
        return 1;
    }

    test_fixture_round_trip();
    test_store_opens_and_serves(temp);
    test_refuses_wrong_geometry(temp);
    test_refuses_wrong_blob_length(temp);
    test_refuses_missing_blob_file(temp);
    test_refuses_unpadded_file(temp);
    test_refuses_native_layout(temp);
    test_verify_hashes_opt_in(temp);
    test_open_does_not_check_model_identity(temp);
    test_refuses_missing_manifest(temp);

    fs::remove_all(temp, ec);
    if (failures != 0) {
        std::fprintf(stderr, "%d expert multi-root store check(s) failed\n", failures);
        return 1;
    }
    std::puts("expert_multiroot_source_test: ok");
    return 0;
}
