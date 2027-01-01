// Independent, host-only manifest for fixed placement of expert blobs.
// This format is deliberately separate from the PLE row-shard manifest.
#pragma once

#include "strata/core/stable_identity.hpp"
#include "strata/ling32/ling32_json.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

namespace strata::core::expert_multiroot {

inline constexpr uint64_t kDirectIoAlignment = 4096;

struct Root {
    uint64_t id = 0;
    std::string identity;
    std::string path;
    uint64_t capacity_bytes = 0;
};

struct Blob {
    uint32_t layer = 0;
    uint32_t expert = 0;
    uint64_t root_id = 0;
    std::string relative_path;
    uint64_t byte_offset = 0;
    uint64_t byte_length = 0;
    std::string sha256;
};

struct Manifest {
    uint32_t version = 1;
    std::string model_sha256;
    uint32_t n_layers = 0;
    uint32_t experts_per_layer = 0;
    std::vector<Root> roots;
    std::vector<Blob> blobs;
    std::string control_hash;
};

struct EnvironmentOptions {
    bool enabled = false;
    std::string manifest_path;
};

// Preparatory host-side accessor for Stage B. No production source calls this in Stage A.
inline EnvironmentOptions read_environment_options() {
    const char* enabled = std::getenv("STRATA_EXPERT_MULTIROOT");
    const char* manifest = std::getenv("STRATA_EXPERT_MULTIROOT_MANIFEST");
    EnvironmentOptions options;
    options.enabled = enabled != nullptr && enabled[0] == '1' && enabled[1] == '\0';
    if (options.enabled && manifest != nullptr) options.manifest_path = manifest;
    return options;
}

namespace detail {

using JsonValue = strata::ling32::json::JVal;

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
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(value));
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
        if (static_cast<unsigned char>(c) < 0x20) return false;
        if (c == '/' || c == '\\') {
            if (part.empty() || part == "." || part == "..") return false;
            part.clear();
        } else {
            if (c == ':') return false;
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

inline bool checked_padded_length(uint64_t logical, uint64_t& padded) {
    if (logical == 0 || logical > (std::numeric_limits<uint64_t>::max)() - (kDirectIoAlignment - 1))
        return false;
    padded = ((logical + kDirectIoAlignment - 1) / kDirectIoAlignment) * kDirectIoAlignment;
    return true;
}

inline std::string payload(const Manifest& manifest) {
    std::vector<Root> roots = manifest.roots;
    std::vector<Blob> blobs = manifest.blobs;
    std::sort(roots.begin(), roots.end(), [](const Root& a, const Root& b) { return a.id < b.id; });
    std::sort(blobs.begin(), blobs.end(), [](const Blob& a, const Blob& b) {
        if (a.layer != b.layer) return a.layer < b.layer;
        return a.expert < b.expert;
    });

    std::string out = "{\"manifest_version\":" + std::to_string(manifest.version) +
        ",\"model_sha256\":" + quote(manifest.model_sha256) +
        ",\"n_layers\":" + std::to_string(manifest.n_layers) +
        ",\"experts_per_layer\":" + std::to_string(manifest.experts_per_layer) +
        ",\"roots\":[";
    for (size_t i = 0; i < roots.size(); ++i) {
        if (i) out += ',';
        const Root& root = roots[i];
        out += "{\"root_id\":" + quote(hex64(root.id)) +
            ",\"identity\":" + quote(root.identity) +
            ",\"path\":" + quote(root.path) +
            ",\"capacity_bytes\":" + std::to_string(root.capacity_bytes) + "}";
    }
    out += "],\"expert_blobs\":[";
    for (size_t i = 0; i < blobs.size(); ++i) {
        if (i) out += ',';
        const Blob& blob = blobs[i];
        out += "{\"layer\":" + std::to_string(blob.layer) +
            ",\"expert\":" + std::to_string(blob.expert) +
            ",\"root_id\":" + quote(hex64(blob.root_id)) +
            ",\"relative_path\":" + quote(blob.relative_path) +
            ",\"byte_offset\":" + std::to_string(blob.byte_offset) +
            ",\"byte_length\":" + std::to_string(blob.byte_length) +
            ",\"sha256\":" + quote(blob.sha256) + "}";
    }
    out += "]}";
    return out;
}

inline bool validate_fields(const Manifest& manifest, std::string& err) {
    if (manifest.version != 1) return fail(err, "expert multi-root manifest: unsupported version");
    if (!hex_string(manifest.model_sha256, 64))
        return fail(err, "expert multi-root manifest: model_sha256 must be 64 hexadecimal characters");
    if (manifest.n_layers == 0 || manifest.experts_per_layer == 0)
        return fail(err, "expert multi-root manifest: layer/expert geometry must be nonzero");
    const uint64_t layers = manifest.n_layers;
    const uint64_t experts = manifest.experts_per_layer;
    if (layers > (std::numeric_limits<uint64_t>::max)() / experts)
        return fail(err, "expert multi-root manifest: expert geometry overflows");
    const uint64_t expected_blobs = layers * experts;
    if (expected_blobs > 1000000u || manifest.blobs.size() != expected_blobs)
        return fail(err, "expert multi-root manifest: exactly one blob per (layer, expert) is required");
    if (manifest.roots.empty() || manifest.roots.size() > 64)
        return fail(err, "expert multi-root manifest: roots must contain 1..64 entries");

    std::vector<uint64_t> root_ids;
    root_ids.reserve(manifest.roots.size());
    for (const Root& root : manifest.roots) {
        if (root.identity.empty() || root.identity.size() > 4096 || root.id == 0 ||
            root.id != strata::core::stable_identity_hash(root.identity))
            return fail(err, "expert multi-root manifest: root_id does not match the stable identity hash");
        if (!absolute_root_path(root.path))
            return fail(err, "expert multi-root manifest: root path must be absolute");
        if (root.capacity_bytes == 0)
            return fail(err, "expert multi-root manifest: root capacity_bytes must be nonzero");
        if (std::find(root_ids.begin(), root_ids.end(), root.id) != root_ids.end())
            return fail(err, "expert multi-root manifest: duplicate root ID");
        root_ids.push_back(root.id);
    }

    std::vector<uint8_t> covered(static_cast<size_t>(expected_blobs), 0);
    std::vector<Blob> extents = manifest.blobs;
    std::sort(extents.begin(), extents.end(), [](const Blob& a, const Blob& b) {
        if (a.root_id != b.root_id) return a.root_id < b.root_id;
        if (a.relative_path != b.relative_path) return a.relative_path < b.relative_path;
        return a.byte_offset < b.byte_offset;
    });

    std::map<std::string, uint64_t> next_file_offset;
    std::vector<uint64_t> root_bytes(manifest.roots.size(), 0);
    std::vector<uint8_t> used_roots(manifest.roots.size(), 0);
    for (const Blob& blob : manifest.blobs) {
        if (blob.layer >= manifest.n_layers || blob.expert >= manifest.experts_per_layer)
            return fail(err, "expert multi-root manifest: (layer, expert) is outside the declared geometry");
        const size_t key = static_cast<size_t>(static_cast<uint64_t>(blob.layer) * experts + blob.expert);
        if (covered[key] != 0)
            return fail(err, "expert multi-root manifest: duplicate (layer, expert) blob");
        covered[key] = 1;
        if (blob.root_id == 0 ||
            std::find(root_ids.begin(), root_ids.end(), blob.root_id) == root_ids.end())
            return fail(err, "expert multi-root manifest: blob references an unknown root");
        if (!safe_relative_path(blob.relative_path))
            return fail(err, "expert multi-root manifest: blob path must be a safe relative path");
        if (blob.byte_offset % kDirectIoAlignment != 0)
            return fail(err, "expert multi-root manifest: blob byte_offset must be 4096-byte aligned");
        if (!hex_string(blob.sha256, 64))
            return fail(err, "expert multi-root manifest: every blob needs a 64-character SHA-256");
        uint64_t padded = 0;
        if (!checked_padded_length(blob.byte_length, padded) ||
            blob.byte_offset > (std::numeric_limits<uint64_t>::max)() - padded)
            return fail(err, "expert multi-root manifest: invalid or overflowing blob extent");

        const auto root_it = std::find_if(manifest.roots.begin(), manifest.roots.end(),
            [&](const Root& root) { return root.id == blob.root_id; });
        const size_t root_index = static_cast<size_t>(root_it - manifest.roots.begin());
        used_roots[root_index] = 1;
        if (root_bytes[root_index] > (std::numeric_limits<uint64_t>::max)() - padded)
            return fail(err, "expert multi-root manifest: root capacity accounting overflows");
        root_bytes[root_index] += padded;
    }

    for (uint8_t present : covered)
        if (!present) return fail(err, "expert multi-root manifest: missing (layer, expert) blob coverage");

    for (const Blob& blob : extents) {
        const std::string file_key = hex64(blob.root_id) + "\n" + blob.relative_path;
        const auto cursor = next_file_offset.find(file_key);
        const uint64_t expected_offset = cursor == next_file_offset.end() ? 0 : cursor->second;
        if (blob.byte_offset != expected_offset)
            return fail(err, "expert multi-root manifest: file extents overlap or contain gaps");
        uint64_t padded = 0;
        if (!checked_padded_length(blob.byte_length, padded) ||
            blob.byte_offset > (std::numeric_limits<uint64_t>::max)() - padded)
            return fail(err, "expert multi-root manifest: invalid or overflowing padded extent");
        next_file_offset[file_key] = blob.byte_offset + padded;
    }

    for (size_t i = 0; i < manifest.roots.size(); ++i) {
        if (!used_roots[i])
            return fail(err, "expert multi-root manifest: every declared root must own at least one blob");
        if (root_bytes[i] > manifest.roots[i].capacity_bytes)
            return fail(err, "expert multi-root manifest: aggregate blob extents exceed root capacity_bytes");
    }
    err.clear();
    return true;
}

inline bool complete_json_object(const std::string& text) {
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

inline bool unique_object_keys(const JsonValue& value) {
    if (value.t == JsonValue::Obj) {
        std::unordered_set<std::string> seen;
        for (const auto& member : value.o) {
            if (!seen.insert(member.first).second || !unique_object_keys(member.second)) return false;
        }
    } else if (value.t == JsonValue::Arr) {
        for (const auto& child : value.a)
            if (!unique_object_keys(child)) return false;
    }
    return true;
}

inline bool string_field(const JsonValue& object, const char* key, std::string& out) {
    const auto* value = object.get(key);
    if (!value || value->t != JsonValue::Str) return false;
    out = value->s;
    return true;
}

inline bool count_field(const JsonValue& object, const char* key, uint64_t& out) {
    const auto* value = object.get(key);
    if (!value || value->t != JsonValue::Num || !value->is_int || value->i64 < 0) return false;
    out = static_cast<uint64_t>(value->i64);
    return true;
}

inline bool id_field(const JsonValue& object, const char* key, uint64_t& out) {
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
    if (text.size() > (32u << 20) || !detail::complete_json_object(text))
        return detail::fail(err, "expert multi-root manifest: invalid or oversized JSON document");
    try {
        using detail::JsonValue;
        const JsonValue root = strata::ling32::json::json_parse(text);
        if (root.t != JsonValue::Obj || !detail::unique_object_keys(root))
            return detail::fail(err, "expert multi-root manifest: root must be an object with unique keys");

        Manifest parsed;
        uint64_t value = 0;
        if (!detail::count_field(root, "manifest_version", value) || value > UINT32_MAX)
            return detail::fail(err, "expert multi-root manifest: invalid manifest_version");
        parsed.version = static_cast<uint32_t>(value);
        if (!detail::string_field(root, "model_sha256", parsed.model_sha256) ||
            !detail::count_field(root, "n_layers", value) || value == 0 || value > UINT32_MAX)
            return detail::fail(err, "expert multi-root manifest: missing model hash or invalid n_layers");
        parsed.n_layers = static_cast<uint32_t>(value);
        if (!detail::count_field(root, "experts_per_layer", value) || value == 0 || value > UINT32_MAX)
            return detail::fail(err, "expert multi-root manifest: invalid experts_per_layer");
        parsed.experts_per_layer = static_cast<uint32_t>(value);
        if (!detail::string_field(root, "control_hash", parsed.control_hash))
            return detail::fail(err, "expert multi-root manifest: missing control_hash");

        const JsonValue* roots = root.get("roots");
        const JsonValue* blobs = root.get("expert_blobs");
        if (!roots || roots->t != JsonValue::Arr || !blobs || blobs->t != JsonValue::Arr)
            return detail::fail(err, "expert multi-root manifest: roots and expert_blobs must be arrays");

        for (const JsonValue& item : roots->a) {
            if (item.t != JsonValue::Obj)
                return detail::fail(err, "expert multi-root manifest: root entry is not an object");
            Root root_item;
            if (!detail::id_field(item, "root_id", root_item.id) ||
                !detail::string_field(item, "identity", root_item.identity) ||
                !detail::string_field(item, "path", root_item.path) ||
                !detail::count_field(item, "capacity_bytes", root_item.capacity_bytes))
                return detail::fail(err, "expert multi-root manifest: malformed root entry");
            parsed.roots.push_back(std::move(root_item));
        }

        for (const JsonValue& item : blobs->a) {
            if (item.t != JsonValue::Obj)
                return detail::fail(err, "expert multi-root manifest: expert_blobs entry is not an object");
            Blob blob;
            uint64_t layer = 0, expert = 0;
            if (!detail::count_field(item, "layer", layer) || layer > UINT32_MAX ||
                !detail::count_field(item, "expert", expert) || expert > UINT32_MAX ||
                !detail::id_field(item, "root_id", blob.root_id) ||
                !detail::string_field(item, "relative_path", blob.relative_path) ||
                !detail::count_field(item, "byte_offset", blob.byte_offset) ||
                !detail::count_field(item, "byte_length", blob.byte_length) ||
                !detail::string_field(item, "sha256", blob.sha256))
                return detail::fail(err, "expert multi-root manifest: malformed expert blob entry");
            blob.layer = static_cast<uint32_t>(layer);
            blob.expert = static_cast<uint32_t>(expert);
            parsed.blobs.push_back(std::move(blob));
        }

        if (!detail::validate_fields(parsed, err)) return false;
        if (!detail::hex_string(parsed.control_hash, 16) ||
            detail::hex64(strata::core::stable_identity_hash(detail::payload(parsed))) !=
                [&] {
                    std::string h = parsed.control_hash;
                    std::transform(h.begin(), h.end(), h.begin(),
                        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                    return h;
                }())
            return detail::fail(err, "expert multi-root manifest: control_hash mismatch");
        out = std::move(parsed);
        err.clear();
        return true;
    } catch (const std::exception& e) {
        err = std::string("expert multi-root manifest: JSON parse failed: ") + e.what();
        return false;
    } catch (...) {
        return detail::fail(err, "expert multi-root manifest: JSON parse failed");
    }
}

inline bool load_file(const std::string& path, Manifest& out, std::string& err) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        err = "expert multi-root manifest: cannot open " + path;
        return false;
    }
    file.seekg(0, std::ios::end);
    const std::streamoff size = file.tellg();
    if (size <= 0 || size > static_cast<std::streamoff>(32u << 20)) {
        err = "expert multi-root manifest: empty or oversized file " + path;
        return false;
    }
    file.seekg(0, std::ios::beg);
    std::string text(static_cast<size_t>(size), '\0');
    if (!file.read(text.data(), size)) {
        err = "expert multi-root manifest: cannot read " + path;
        return false;
    }
    return parse(text, out, err);
}

}  // namespace strata::core::expert_multiroot
