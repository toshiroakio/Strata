// Host-only tests for the independent fixed expert-placement manifest.
#include "strata/core/expert_multiroot_manifest.hpp"
#include "strata/core/sha256.hpp"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

namespace fs = std::filesystem;
namespace em = strata::core::expert_multiroot;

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

em::Manifest make_manifest(const fs::path& root_a, const fs::path& root_b) {
    em::Manifest manifest;
    manifest.model_sha256 = std::string(64, 'c');
    manifest.n_layers = 2;
    manifest.experts_per_layer = 2;

    const std::string identity_a = "fs-uuid:expert-root-a";
    const std::string identity_b = "fs-uuid:expert-root-b";
    const uint64_t root_a_id = strata::core::stable_identity_hash(identity_a);
    const uint64_t root_b_id = strata::core::stable_identity_hash(identity_b);
    manifest.roots = {
        {root_a_id, identity_a, fs::absolute(root_a).string(), 16384},
        {root_b_id, identity_b, fs::absolute(root_b).string(), 16384}
    };

    manifest.blobs = {
        {0, 0, root_a_id, "experts-a.bin", 0, 3000, std::string(64, 'a')},
        {0, 1, root_a_id, "experts-a.bin", 4096, 3000, std::string(64, 'b')},
        {1, 0, root_b_id, "experts-b.bin", 0, 3000, std::string(64, 'd')},
        {1, 1, root_b_id, "experts-b.bin", 4096, 3000, std::string(64, 'e')}
    };
    return manifest;
}

bool write_text(const fs::path& path, const std::string& text) {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) return false;
    file.write(text.data(), static_cast<std::streamsize>(text.size()));
    return static_cast<bool>(file);
}

void test_sha256() {
    const std::string abc = "abc";
    const std::string hash = strata::core::sha256::digest_hex(
        reinterpret_cast<const uint8_t*>(abc.data()), abc.size());
    CHECK(hash == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "SHA-256 known vector differs: %s", hash.c_str());
}

void test_environment_accessor() {
    CHECK(unset_environment("STRATA_EXPERT_MULTIROOT"), "cannot clear expert multi-root flag");
    CHECK(unset_environment("STRATA_EXPERT_MULTIROOT_MANIFEST"), "cannot clear expert multi-root manifest");
    auto options = em::read_environment_options();
    CHECK(!options.enabled && options.manifest_path.empty(), "unset opt-in must stay disabled");

    CHECK(set_environment("STRATA_EXPERT_MULTIROOT", "0"), "cannot set expert multi-root flag");
    CHECK(set_environment("STRATA_EXPERT_MULTIROOT_MANIFEST", "/tmp/expert-manifest.json"),
          "cannot set expert multi-root manifest");
    options = em::read_environment_options();
    CHECK(!options.enabled && options.manifest_path.empty(), "zero flag must stay disabled");

    CHECK(set_environment("STRATA_EXPERT_MULTIROOT", "1"), "cannot set expert multi-root flag");
    options = em::read_environment_options();
    CHECK(options.enabled && options.manifest_path == "/tmp/expert-manifest.json",
          "enabled flag must expose its manifest path");

    CHECK(unset_environment("STRATA_EXPERT_MULTIROOT"), "cannot clear expert multi-root flag");
    CHECK(unset_environment("STRATA_EXPERT_MULTIROOT_MANIFEST"), "cannot clear expert multi-root manifest");
}

void test_round_trip_and_validation(const fs::path& temp) {
    const fs::path a = temp / "root-a";
    const fs::path b = temp / "root-b";
    std::error_code ec;
    fs::create_directories(a, ec);
    fs::create_directories(b, ec);
    CHECK(!ec, "cannot create temporary root directories: %s", ec.message().c_str());

    em::Manifest manifest = make_manifest(a, b);
    std::string err;
    CHECK(em::validate(manifest, err), "valid manifest rejected: %s", err.c_str());

    std::string encoded;
    CHECK(em::serialize(manifest, encoded, err), "manifest serialize failed: %s", err.c_str());
    em::Manifest parsed;
    CHECK(em::parse(encoded, parsed, err), "manifest parse failed: %s", err.c_str());
    std::string encoded_again;
    CHECK(em::serialize(parsed, encoded_again, err), "manifest re-serialize failed: %s", err.c_str());
    CHECK(encoded == encoded_again, "serialization is not canonical/deterministic");

    const fs::path manifest_path = temp / "expert-multiroot.json";
    CHECK(write_text(manifest_path, encoded), "cannot write manifest fixture");
    em::Manifest loaded;
    CHECK(em::load_file(manifest_path.string(), loaded, err), "load_file failed: %s", err.c_str());

    std::string tampered = encoded;
    const std::string needle = "\"model_sha256\":\"";
    const size_t at = tampered.find(needle);
    CHECK(at != std::string::npos, "serialized manifest has no model_sha256 field");
    if (at != std::string::npos) tampered[at + needle.size()] = 'd';
    CHECK(!em::parse(tampered, parsed, err), "control hash did not reject manifest tampering");

    em::Manifest bad = manifest;
    bad.blobs[1].relative_path = "../outside.bin";
    CHECK(!em::validate(bad, err), "parent traversal path must be rejected");

    bad = manifest;
    bad.blobs[1].byte_offset = 1;
    CHECK(!em::validate(bad, err), "unaligned blob offset must be rejected");

    bad = manifest;
    bad.blobs[1].byte_offset = 8192;
    CHECK(!em::validate(bad, err), "gap in a backing file must be rejected");

    bad = manifest;
    bad.blobs[0].byte_length = 5000;
    CHECK(!em::validate(bad, err), "overlap after padded extent must be rejected");

    bad = manifest;
    bad.blobs.pop_back();
    CHECK(!em::validate(bad, err), "missing (layer, expert) coverage must be rejected");

    bad = manifest;
    bad.blobs[1].layer = bad.blobs[0].layer;
    bad.blobs[1].expert = bad.blobs[0].expert;
    CHECK(!em::validate(bad, err), "duplicate (layer, expert) binding must be rejected");

    bad = manifest;
    bad.blobs[0].root_id = 0x1234;
    CHECK(!em::validate(bad, err), "unknown root ID must be rejected");

    bad = manifest;
    bad.roots[0].id ^= 1u;
    CHECK(!em::validate(bad, err), "root ID not matching stable identity must be rejected");

    bad = manifest;
    bad.blobs[0].sha256 = "not-a-sha256";
    CHECK(!em::validate(bad, err), "malformed blob SHA-256 must be rejected");

    bad = manifest;
    bad.roots[1].id = bad.roots[0].id;
    CHECK(!em::validate(bad, err), "duplicate root ID must be rejected");

    bad = manifest;
    bad.blobs[0].relative_path = "/absolute/path";
    CHECK(!em::validate(bad, err), "absolute blob path must be rejected");

    bad = manifest;
    bad.blobs[0].byte_length = 0;
    CHECK(!em::validate(bad, err), "empty blob extent must be rejected");

    bad = manifest;
    bad.roots[0].capacity_bytes = 4096;
    CHECK(!em::validate(bad, err), "root capacity budget must cover padded blob extents");
}

}  // namespace

int main() {
    const fs::path temp = fs::temp_directory_path() / "strata_expert_multiroot_manifest_test";
    std::error_code ec;
    fs::remove_all(temp, ec);
    fs::create_directories(temp, ec);
    if (ec) {
        std::fprintf(stderr, "cannot create test directory: %s\n", ec.message().c_str());
        return 1;
    }

    test_sha256();
    test_environment_accessor();
    test_round_trip_and_validation(temp);

    fs::remove_all(temp, ec);
    if (failures != 0) {
        std::fprintf(stderr, "%d expert multi-root manifest check(s) failed\n", failures);
        return 1;
    }
    std::puts("expert_multiroot_manifest_test: ok");
    return 0;
}
