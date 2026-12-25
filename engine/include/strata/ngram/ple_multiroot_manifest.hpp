// Versioned manifest for disjoint PLE row shards. Metadata and validation
// are host-only; no file descriptor, GPU runtime, or production dispatch.
#pragma once

#include "strata/core/stable_identity.hpp"
#include "strata/ling32/ling32_json.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace strata::ngram::multiroot {

inline constexpr uint64_t kDirectIoPageBytes = 4096;

struct Root {
    uint64_t id = 0;
    std::string identity;      // canonical, stable identity; hashed into id
    std::string path;          // absolute mount/root directory on this host
    uint64_t capacity_bytes = 0;
};

struct Shard {
    uint64_t root_id = 0;
    std::string relative_path; // relative to Root::path; may not escape it
    uint64_t first_row = 0;
    uint64_t row_count = 0;
    uint64_t byte_offset = 0;
    uint64_t byte_length = 0;  // exactly row_count * row_bytes
    std::string sha256;        // SHA-256 of this byte extent, produced by the packer
};

struct ExpertPlacement {
    uint32_t layer = 0;
    uint32_t expert = 0;
    uint64_t root_id = 0;
};

struct Manifest {
    uint32_t version = 1;
    std::string model_sha256;
    std::string tensor_name = "per_layer_token_embd.weight";
    uint32_t row_bytes = 0;
    uint64_t total_rows = 0;
    std::vector<Root> roots;
    std::vector<Shard> shards;
    std::vector<ExpertPlacement> experts;
    std::string control_hash;  // FNV-1a-64 over canonical JSON payload (not a security MAC)
};

namespace detail {

inline bool fail(std::string& err, const char* message) {
    err = message;
    return false;
}

inline bool hex_string(const std::string& value, size_t exact) {
    if (value.size() != exact) return false;
    for (unsigned char c : value)
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') ||
              (c >= 'A' && c <= 'F'))) return false;
    return true;
}

inline std::string hex64(uint64_t value) {
    char text[17];
    std::snprintf(text, sizeof(text), "%016llx",
                  static_cast<unsigned long long>(value));
    return text;
}

inline bool parse_hex64(const std::string& value, uint64_t& out) {
    if (!hex_string(value, 16)) return false;
    uint64_t parsed = 0;
    for (unsigned char c : value) {
        const unsigned digit = c >= '0' && c <= '9' ? c - '0'
                             : c >= 'a' && c <= 'f' ? c - 'a' + 10
                             : c - 'A' + 10;
        parsed = (parsed << 4) | digit;
    }
    out = parsed;
    return true;
}

inline bool absolute_root_path(const std::string& value) {
    if (value.empty()) return false;
#if defined(_WIN32)
    if (value.size() >= 3 &&
        ((value[0] >= 'A' && value[0] <= 'Z') || (value[0] >= 'a' && value[0] <= 'z')) &&
        value[1] == ':' && (value[2] == '\\' || value[2] == '/')) return true;
    return value.rfind("\\\\", 0) == 0 || value.rfind("//", 0) == 0;
#else
    return value[0] == '/';
#endif
}

inline bool safe_relative_path(const std::string& value) {
    if (value.empty() || value[0] == '/' || value[0] == '\\' ||
        (value.size() > 1 && value[1] == ':')) return false;
    std::string part;
    for (size_t i = 0; i <= value.size(); ++i) {
        const char c = i == value.size() ? '/' : value[i];
        if (c == '/' || c == '\\') {
            if (part == "." || part == "..") return false;
            part.clear();
        } else {
            if (c == '\0') return false;
            part += c;
        }
    }
    return true;
}

inline std::string quote(const std::string& value) {
    static const char* digits = "0123456789abcdef";
    std::string out;
    out.reserve(value.size() + 2);
    out += '"';
    for (unsigned char c : value) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    out += "\\u00";
                    out += digits[c >> 4];
                    out += digits[c & 15];
                } else {
                    out += static_cast<char>(c);
                }
        }
    }
    out += '"';
    return out;
}

inline std::string payload(const Manifest& manifest) {
    std::vector<Root> roots = manifest.roots;
    std::vector<Shard> shards = manifest.shards;
    std::vector<ExpertPlacement> experts = manifest.experts;
    std::sort(roots.begin(), roots.end(), [](const Root& a, const Root& b) { return a.id < b.id; });
    std::sort(shards.begin(), shards.end(), [](const Shard& a, const Shard& b) {
        return a.first_row < b.first_row;
    });
    std::sort(experts.begin(), experts.end(), [](const ExpertPlacement& a, const ExpertPlacement& b) {
        return a.layer != b.layer ? a.layer < b.layer : a.expert < b.expert;
    });

    std::string out = "{\"manifest_version\":" + std::to_string(manifest.version) +
        ",\"model_sha256\":" + quote(manifest.model_sha256) +
        ",\"tensor_name\":" + quote(manifest.tensor_name) +
        ",\"row_bytes\":" + std::to_string(manifest.row_bytes) +
        ",\"total_rows\":" + std::to_string(manifest.total_rows) + ",\"roots\":[";
    for (size_t i = 0; i < roots.size(); ++i) {
        if (i) out += ',';
        const Root& root = roots[i];
        out += "{\"root_id\":" + quote(hex64(root.id)) +
            ",\"identity\":" + quote(root.identity) +
            ",\"path\":" + quote(root.path) +
            ",\"capacity_bytes\":" + std::to_string(root.capacity_bytes) + "}";
    }
    out += "],\"shards\":[";
    for (size_t i = 0; i < shards.size(); ++i) {
        if (i) out += ',';
        const Shard& shard = shards[i];
        out += "{\"root_id\":" + quote(hex64(shard.root_id)) +
            ",\"relative_path\":" + quote(shard.relative_path) +
            ",\"first_row\":" + std::to_string(shard.first_row) +
            ",\"row_count\":" + std::to_string(shard.row_count) +
            ",\"byte_offset\":" + std::to_string(shard.byte_offset) +
            ",\"byte_length\":" + std::to_string(shard.byte_length) +
            ",\"sha256\":" + quote(shard.sha256) + "}";
    }
    out += "],\"expert_placements\":[";
    for (size_t i = 0; i < experts.size(); ++i) {
        if (i) out += ',';
        const ExpertPlacement& expert = experts[i];
        out += "{\"layer\":" + std::to_string(expert.layer) +
            ",\"expert\":" + std::to_string(expert.expert) +
            ",\"root_id\":" + quote(hex64(expert.root_id)) + "}";
    }
    out += "]}";
    return out;
}

inline bool validate_fields(const Manifest& manifest, std::string& err) {
    if (manifest.version != 1) return fail(err, "PLE multi-root manifest: unsupported version");
    if (!hex_string(manifest.model_sha256, 64))
        return fail(err, "PLE multi-root manifest: model_sha256 must be 64 hexadecimal characters");
    if (manifest.tensor_name != "per_layer_token_embd.weight")
        return fail(err, "PLE multi-root manifest: unexpected tensor_name");
    if (manifest.row_bytes == 0 || manifest.row_bytes > 4096)
        return fail(err, "PLE multi-root manifest: row_bytes must be 1..4096");
    if (manifest.total_rows == 0 ||
        manifest.total_rows > static_cast<uint64_t>((std::numeric_limits<uint32_t>::max)()) + 1ull)
        return fail(err, "PLE multi-root manifest: total_rows is outside the PleReader row-index range");
    if (manifest.roots.empty() || manifest.roots.size() > 64 ||
        manifest.shards.size() != manifest.roots.size())
        return fail(err, "PLE multi-root manifest: version 1 requires 1..64 roots and exactly one shard per root");

    std::vector<uint64_t> root_ids;
    root_ids.reserve(manifest.roots.size());
    for (const Root& root : manifest.roots) {
        if (root.identity.empty() || root.identity.size() > 4096 ||
            root.id == 0 || root.id != strata::core::stable_identity_hash(root.identity))
            return fail(err, "PLE multi-root manifest: root_id does not match the canonical identity hash");
        if (!absolute_root_path(root.path))
            return fail(err, "PLE multi-root manifest: root path must be absolute");
        if (root.capacity_bytes == 0)
            return fail(err, "PLE multi-root manifest: root capacity_bytes must be nonzero");
        if (std::find(root_ids.begin(), root_ids.end(), root.id) != root_ids.end())
            return fail(err, "PLE multi-root manifest: duplicate root ID");
        root_ids.push_back(root.id);
    }

    std::vector<uint64_t> used_roots;
    uint64_t next_row = 0;
    std::vector<Shard> shards = manifest.shards;
    std::sort(shards.begin(), shards.end(), [](const Shard& a, const Shard& b) {
        return a.first_row < b.first_row;
    });
    for (const Shard& shard : shards) {
        if (std::find(root_ids.begin(), root_ids.end(), shard.root_id) == root_ids.end())
            return fail(err, "PLE multi-root manifest: shard references an unknown root");
        if (std::find(used_roots.begin(), used_roots.end(), shard.root_id) != used_roots.end())
            return fail(err, "PLE multi-root manifest: version 1 permits one shard per root");
        used_roots.push_back(shard.root_id);
        if (!safe_relative_path(shard.relative_path))
            return fail(err, "PLE multi-root manifest: shard path must be a safe relative path");
        if (shard.row_count == 0 || shard.first_row != next_row)
            return fail(err, "PLE multi-root manifest: row ranges must be nonempty, contiguous, and non-overlapping");
        if (shard.row_count > (std::numeric_limits<uint64_t>::max)() / manifest.row_bytes)
            return fail(err, "PLE multi-root manifest: shard byte length overflows");
        const uint64_t want_bytes = shard.row_count * manifest.row_bytes;
        if (shard.byte_length != want_bytes ||
            shard.byte_offset > (std::numeric_limits<uint64_t>::max)() - shard.byte_length)
            return fail(err, "PLE multi-root manifest: byte extent does not match row_count * row_bytes");
        if (shard.byte_offset % kDirectIoPageBytes != 0)
            return fail(err, "PLE multi-root manifest: shard byte_offset must be 4096-byte aligned for direct I/O");
        if (!hex_string(shard.sha256, 64))
            return fail(err, "PLE multi-root manifest: each shard needs a 64-character SHA-256");
        const auto root = std::find_if(manifest.roots.begin(), manifest.roots.end(),
                                       [&](const Root& item) { return item.id == shard.root_id; });
        if (root == manifest.roots.end() || shard.byte_offset + shard.byte_length > root->capacity_bytes)
            return fail(err, "PLE multi-root manifest: shard extent exceeds its root capacity budget");
        next_row += shard.row_count;
    }
    if (next_row != manifest.total_rows || used_roots.size() != manifest.roots.size())
        return fail(err, "PLE multi-root manifest: shards do not cover the full table exactly once");

    std::vector<uint64_t> expert_keys;
    expert_keys.reserve(manifest.experts.size());
    for (const ExpertPlacement& expert : manifest.experts) {
        if (std::find(root_ids.begin(), root_ids.end(), expert.root_id) == root_ids.end())
            return fail(err, "PLE multi-root manifest: expert placement references an unknown root");
        const uint64_t key = (static_cast<uint64_t>(expert.layer) << 32) | expert.expert;
        if (std::find(expert_keys.begin(), expert_keys.end(), key) != expert_keys.end())
            return fail(err, "PLE multi-root manifest: duplicate (layer, expert) placement");
        expert_keys.push_back(key);
    }
    err.clear();
    return true;
}

inline bool one_complete_json_object(const std::string& text) {
    size_t i = 0;
    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
    if (i == text.size() || text[i] != '{') return false;
    int depth = 0;
    bool quoted = false, escaped = false, complete = false;
    size_t end = i;
    for (; i < text.size(); ++i) {
        const char c = text[i];
        if (quoted) {
            if (escaped) escaped = false;
            else if (c == '\\') escaped = true;
            else if (c == '"') quoted = false;
            continue;
        }
        if (c == '"') { quoted = true; continue; }
        if (c == '{' || c == '[') ++depth;
        else if (c == '}' || c == ']') {
            if (--depth < 0) return false;
            if (depth == 0) { end = i + 1; complete = true; break; }
        }
    }
    if (!complete || quoted) return false;
    while (end < text.size() && std::isspace(static_cast<unsigned char>(text[end]))) ++end;
    return end == text.size();
}

inline bool unique_object_keys(const strata::ling32::json::JVal& value) {
    using JVal = strata::ling32::json::JVal;
    if (value.t == JVal::Obj) {
        std::unordered_set<std::string> seen;
        for (const auto& member : value.o) {
            if (!seen.insert(member.first).second || !unique_object_keys(member.second)) return false;
        }
    } else if (value.t == JVal::Arr) {
        for (const auto& child : value.a)
            if (!unique_object_keys(child)) return false;
    }
    return true;
}

inline bool string_field(const strata::ling32::json::JVal& object, const char* key,
                         std::string& out) {
    const auto* value = object.get(key);
    if (!value || value->t != strata::ling32::json::JVal::Str) return false;
    out = value->s;
    return true;
}

inline bool count_field(const strata::ling32::json::JVal& object, const char* key,
                        uint64_t& out) {
    const auto* value = object.get(key);
    if (!value || value->t != strata::ling32::json::JVal::Num ||
        !value->is_int || value->i64 < 0) return false;
    out = static_cast<uint64_t>(value->i64);
    return true;
}

inline bool id_field(const strata::ling32::json::JVal& object, const char* key,
                     uint64_t& out) {
    std::string value;
    return string_field(object, key, value) && parse_hex64(value, out);
}

}  // namespace detail

inline bool validate(const Manifest& manifest, std::string& err) {
    return detail::validate_fields(manifest, err);
}

inline bool serialize(Manifest& manifest, std::string& out, std::string& err) {
    if (!detail::validate_fields(manifest, err)) return false;
    const std::string body = detail::payload(manifest);
    manifest.control_hash = detail::hex64(strata::core::stable_identity_hash(body));
    out = body.substr(0, body.size() - 1) +
          ",\"control_hash\":" + detail::quote(manifest.control_hash) + "}";
    err.clear();
    return true;
}

inline bool parse(const std::string& text, Manifest& out, std::string& err) {
    if (text.size() > (16u << 20) || !detail::one_complete_json_object(text))
        return detail::fail(err, "PLE multi-root manifest: invalid or oversized JSON document");
    try {
        using strata::ling32::json::JVal;
        const JVal root = strata::ling32::json::json_parse(text);
        if (root.t != JVal::Obj || !detail::unique_object_keys(root))
            return detail::fail(err, "PLE multi-root manifest: root must be an object with unique keys");

        Manifest parsed;
        uint64_t value = 0;
        if (!detail::count_field(root, "manifest_version", value) || value > UINT32_MAX)
            return detail::fail(err, "PLE multi-root manifest: invalid manifest_version");
        parsed.version = static_cast<uint32_t>(value);
        if (!detail::string_field(root, "model_sha256", parsed.model_sha256) ||
            !detail::string_field(root, "tensor_name", parsed.tensor_name))
            return detail::fail(err, "PLE multi-root manifest: missing model or tensor identity");
        if (!detail::count_field(root, "row_bytes", value) || value > UINT32_MAX)
            return detail::fail(err, "PLE multi-root manifest: invalid row_bytes");
        parsed.row_bytes = static_cast<uint32_t>(value);
        if (!detail::count_field(root, "total_rows", parsed.total_rows))
            return detail::fail(err, "PLE multi-root manifest: invalid total_rows");
        if (!detail::string_field(root, "control_hash", parsed.control_hash))
            return detail::fail(err, "PLE multi-root manifest: missing control_hash");

        const JVal* roots = root.get("roots");
        const JVal* shards = root.get("shards");
        const JVal* experts = root.get("expert_placements");
        if (!roots || roots->t != JVal::Arr || !shards || shards->t != JVal::Arr ||
            !experts || experts->t != JVal::Arr)
            return detail::fail(err, "PLE multi-root manifest: roots, shards, and expert_placements must be arrays");

        for (const JVal& item : roots->a) {
            if (item.t != JVal::Obj) return detail::fail(err, "PLE multi-root manifest: root entry is not an object");
            Root root_item;
            if (!detail::id_field(item, "root_id", root_item.id) ||
                !detail::string_field(item, "identity", root_item.identity) ||
                !detail::string_field(item, "path", root_item.path) ||
                !detail::count_field(item, "capacity_bytes", root_item.capacity_bytes))
                return detail::fail(err, "PLE multi-root manifest: malformed root entry");
            parsed.roots.push_back(std::move(root_item));
        }

        for (const JVal& item : shards->a) {
            if (item.t != JVal::Obj) return detail::fail(err, "PLE multi-root manifest: shard entry is not an object");
            Shard shard;
            if (!detail::id_field(item, "root_id", shard.root_id) ||
                !detail::string_field(item, "relative_path", shard.relative_path) ||
                !detail::count_field(item, "first_row", shard.first_row) ||
                !detail::count_field(item, "row_count", shard.row_count) ||
                !detail::count_field(item, "byte_offset", shard.byte_offset) ||
                !detail::count_field(item, "byte_length", shard.byte_length) ||
                !detail::string_field(item, "sha256", shard.sha256))
                return detail::fail(err, "PLE multi-root manifest: malformed shard entry");
            parsed.shards.push_back(std::move(shard));
        }

        for (const JVal& item : experts->a) {
            if (item.t != JVal::Obj) return detail::fail(err, "PLE multi-root manifest: expert placement is not an object");
            ExpertPlacement expert;
            uint64_t layer = 0, id = 0;
            if (!detail::count_field(item, "layer", layer) || layer > UINT32_MAX ||
                !detail::count_field(item, "expert", id) || id > UINT32_MAX ||
                !detail::id_field(item, "root_id", expert.root_id))
                return detail::fail(err, "PLE multi-root manifest: malformed expert placement");
            expert.layer = static_cast<uint32_t>(layer);
            expert.expert = static_cast<uint32_t>(id);
            parsed.experts.push_back(expert);
        }

        if (!detail::validate_fields(parsed, err)) return false;
        if (!detail::hex_string(parsed.control_hash, 16) ||
            detail::hex64(strata::core::stable_identity_hash(detail::payload(parsed))) !=
                [&] { std::string h = parsed.control_hash; std::transform(h.begin(), h.end(), h.begin(),
                    [](unsigned char c) { return static_cast<char>(std::tolower(c)); }); return h; }())
            return detail::fail(err, "PLE multi-root manifest: control_hash mismatch");
        out = std::move(parsed);
        err.clear();
        return true;
    } catch (const std::exception& e) {
        err = std::string("PLE multi-root manifest: JSON parse failed: ") + e.what();
        return false;
    } catch (...) {
        return detail::fail(err, "PLE multi-root manifest: JSON parse failed");
    }
}

inline bool load_file(const std::string& path, Manifest& out, std::string& err) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        err = "PLE multi-root manifest: cannot open " + path;
        return false;
    }
    file.seekg(0, std::ios::end);
    const std::streamoff size = file.tellg();
    if (size <= 0 || size > static_cast<std::streamoff>(16u << 20)) {
        err = "PLE multi-root manifest: empty or oversized file " + path;
        return false;
    }
    file.seekg(0, std::ios::beg);
    std::string text(static_cast<size_t>(size), '\0');
    if (!file.read(text.data(), size)) {
        err = "PLE multi-root manifest: cannot read " + path;
        return false;
    }
    return parse(text, out, err);
}

}  // namespace strata::ngram::multiroot
