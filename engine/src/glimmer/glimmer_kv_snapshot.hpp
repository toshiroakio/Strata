#pragma once

// Versioned host-side snapshot codec for SharedKvPageCore metadata.
// This does NOT persist GPU/RAM KV payload bytes; it only preserves allocator
// topology, page ownership, pending GPU fences, Radix metadata, and counters.
// A caller must persist/verify page payload slabs separately before restoring
// the metadata into a live engine.

#include "glimmer_kv_pool.hpp"

#include <cstdio>
#include <fstream>
#include <limits>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace strata::glimmer::kv_snapshot {

inline constexpr uint64_t kMagic = 0x31504E534B564C47ull; // "GLVK SNP1" in LE
inline constexpr uint32_t kVersion = 1;
inline constexpr uint64_t kMaxSnapshotBytes = 512ull * 1024ull * 1024ull;
inline constexpr uint64_t kMaxPages = 1ull << 24;
inline constexpr uint64_t kMaxSlots = 1ull << 20;
inline constexpr uint64_t kMaxPageTableEntries = 1ull << 26;
inline constexpr uint64_t kMaxPendingGroups = 1ull << 20;

namespace detail {

inline bool fail(std::string& err, const char* message) {
    err = message;
    return false;
}

inline uint64_t fnv1a64(const uint8_t* data, size_t size) noexcept {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < size; ++i) {
        h ^= data[i];
        h *= 1099511628211ull;
    }
    return h;
}

struct Writer {
    std::vector<uint8_t> bytes;

    bool append_u8(uint8_t v) {
        if (bytes.size() >= kMaxSnapshotBytes) return false;
        bytes.push_back(v);
        return true;
    }

    bool append_u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) {
            if (!append_u8(static_cast<uint8_t>((v >> (8 * i)) & 0xffu))) return false;
        }
        return true;
    }

    bool append_u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            if (!append_u8(static_cast<uint8_t>((v >> (8 * i)) & 0xffull))) return false;
        }
        return true;
    }
};

struct Reader {
    const uint8_t* data = nullptr;
    size_t size = 0;
    size_t pos = 0;

    bool read_u8(uint8_t& v) {
        if (pos >= size) return false;
        v = data[pos++];
        return true;
    }

    bool read_u32(uint32_t& v) {
        v = 0;
        for (int i = 0; i < 4; ++i) {
            uint8_t b = 0;
            if (!read_u8(b)) return false;
            v |= static_cast<uint32_t>(b) << (8 * i);
        }
        return true;
    }

    bool read_u64(uint64_t& v) {
        v = 0;
        for (int i = 0; i < 8; ++i) {
            uint8_t b = 0;
            if (!read_u8(b)) return false;
            v |= static_cast<uint64_t>(b) << (8 * i);
        }
        return true;
    }
};

inline bool checked_count(uint64_t n, uint64_t limit, size_t& out) noexcept {
    if (n > limit || n > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) return false;
    out = static_cast<size_t>(n);
    return true;
}

inline bool read_nonnegative_i64(Reader& r, int64_t& out) {
    uint64_t v = 0;
    if (!r.read_u64(v) || v > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
    out = static_cast<int64_t>(v);
    return true;
}

inline bool write_nonnegative_i64(Writer& w, int64_t v) {
    return v >= 0 && w.append_u64(static_cast<uint64_t>(v));
}

inline bool validate_core(const SharedKvPageCore& c, std::string& err) {
    if (c.total_pages < 0 || static_cast<uint64_t>(c.total_pages) > kMaxPages ||
        c.page_size <= 0 || c.max_slots < 0 || static_cast<uint64_t>(c.max_slots) > kMaxSlots ||
        c.max_pages_per_slot < 0) {
        return fail(err, "kv snapshot: invalid allocator dimensions");
    }
    const uint64_t slots = static_cast<uint64_t>(c.max_slots);
    const uint64_t pages_per_slot = static_cast<uint64_t>(c.max_pages_per_slot);
    if (pages_per_slot != 0 && slots > kMaxPageTableEntries / pages_per_slot) {
        return fail(err, "kv snapshot: page-table dimensions overflow limit");
    }
    const uint64_t table_count = slots * pages_per_slot;
    if (table_count > kMaxPageTableEntries ||
        c.refcount.size() != static_cast<size_t>(c.total_pages) ||
        c.phys_key.size() != static_cast<size_t>(c.total_pages) ||
        c.phys_cached.size() != static_cast<size_t>(c.total_pages) ||
        c.page_tables.size() != static_cast<size_t>(table_count) ||
        c.active_pages.size() != static_cast<size_t>(c.max_slots)) {
        return fail(err, "kv snapshot: allocator vector sizes do not match dimensions");
    }
    if (c.used_pages < 0 || c.used_pages > c.total_pages ||
        c.peak_used_pages < c.used_pages || c.pending_release_pages < 0) {
        return fail(err, "kv snapshot: invalid page counters");
    }
    if (c.pending_releases.size() > kMaxPendingGroups) {
        return fail(err, "kv snapshot: too many pending-release groups");
    }

    std::vector<uint8_t> free_seen(static_cast<size_t>(c.total_pages), 0u);
    std::vector<uint8_t> pending_seen(static_cast<size_t>(c.total_pages), 0u);
    std::vector<uint64_t> table_refs(static_cast<size_t>(c.total_pages), 0ull);

    for (int32_t phys : c.free_list) {
        if (phys < 0 || phys >= c.total_pages) return fail(err, "kv snapshot: free-list page is out of range");
        const size_t p = static_cast<size_t>(phys);
        if (free_seen[p] || c.refcount[p] != 0u) return fail(err, "kv snapshot: duplicate or referenced free-list page");
        free_seen[p] = 1u;
    }

    uint64_t pending_count = 0;
    for (const auto& group : c.pending_releases) {
        if (group.fence == 0) return fail(err, "kv snapshot: pending release has zero fence");
        if (group.pages.empty()) return fail(err, "kv snapshot: empty pending-release group");
        for (int32_t phys : group.pages) {
            if (phys < 0 || phys >= c.total_pages) return fail(err, "kv snapshot: pending page is out of range");
            const size_t p = static_cast<size_t>(phys);
            if (pending_seen[p] || free_seen[p] || c.refcount[p] != 0u) {
                return fail(err, "kv snapshot: pending page is duplicated, free, or still referenced");
            }
            pending_seen[p] = 1u;
            ++pending_count;
        }
    }
    if (pending_count != static_cast<uint64_t>(c.pending_release_pages)) {
        return fail(err, "kv snapshot: pending-release counter mismatch");
    }

    uint64_t nonfree_count = 0;
    for (size_t p = 0; p < c.refcount.size(); ++p) {
        const bool pending = pending_seen[p] != 0u;
        const bool free = free_seen[p] != 0u;
        if (c.refcount[p] == 0u) {
            if (free == pending) return fail(err, "kv snapshot: zero-ref page must be exactly free or pending");
        } else {
            if (free || pending) return fail(err, "kv snapshot: referenced page is marked free or pending");
            ++nonfree_count;
        }
        if (c.phys_cached[p] > 1u) return fail(err, "kv snapshot: invalid Radix cache flag");
    }

    uint64_t cached_count = 0;
    for (size_t p = 0; p < c.phys_cached.size(); ++p) {
        if (c.phys_cached[p] == 0u) continue;
        ++cached_count;
        if (c.refcount[p] == 0u || free_seen[p] || pending_seen[p]) {
            return fail(err, "kv snapshot: cached page is not live");
        }
        const auto it = c.radix_map.find(c.phys_key[p]);
        if (it == c.radix_map.end() || it->second != static_cast<int32_t>(p)) {
            return fail(err, "kv snapshot: Radix cache index disagrees with physical-page metadata");
        }
    }
    if (cached_count != c.radix_map.size()) {
        return fail(err, "kv snapshot: Radix cache map/bitmap size mismatch");
    }
    for (const auto& kv : c.radix_map) {
        const int32_t phys = kv.second;
        if (phys < 0 || phys >= c.total_pages ||
            c.phys_cached[static_cast<size_t>(phys)] == 0u ||
            !(c.phys_key[static_cast<size_t>(phys)] == kv.first)) {
            return fail(err, "kv snapshot: invalid Radix map entry");
        }
    }

    for (int64_t slot = 0; slot < c.max_slots; ++slot) {
        const int64_t active = c.active_pages[static_cast<size_t>(slot)];
        if (active < 0 || active > c.max_pages_per_slot) {
            return fail(err, "kv snapshot: slot active-page count is out of range");
        }
        const size_t base = static_cast<size_t>(slot) * static_cast<size_t>(c.max_pages_per_slot);
        for (int64_t page = 0; page < c.max_pages_per_slot; ++page) {
            const int32_t phys = c.page_tables[base + static_cast<size_t>(page)];
            if (phys < -1 || phys >= c.total_pages) {
                return fail(err, "kv snapshot: slot page-table entry is out of range");
            }
            if (page >= active && phys != -1) {
                return fail(err, "kv snapshot: page table has entries beyond active_pages");
            }
            if (phys >= 0) {
                const size_t p = static_cast<size_t>(phys);
                if (c.refcount[p] == 0u || free_seen[p] || pending_seen[p]) {
                    return fail(err, "kv snapshot: slot references a non-live physical page");
                }
                ++table_refs[p];
            }
        }
    }

    for (size_t p = 0; p < c.refcount.size(); ++p) {
        const uint64_t expected = table_refs[p] + (c.phys_cached[p] ? 1ull : 0ull);
        if (expected != c.refcount[p]) {
            return fail(err, "kv snapshot: physical-page refcount does not match slots plus Radix pin");
        }
    }

    const uint64_t occupied = nonfree_count + pending_count;
    if (occupied != static_cast<uint64_t>(c.used_pages) ||
        c.free_list.size() + static_cast<size_t>(c.used_pages) != static_cast<size_t>(c.total_pages)) {
        return fail(err, "kv snapshot: used/free page accounting mismatch");
    }
    return true;
}

inline bool write_page_key(Writer& w, const KvPageHashKey& key) {
    return w.append_u64(key.parent_hash) &&
           w.append_u64(key.tokens_hash) &&
           w.append_u64(key.image_digest);
}

inline bool read_page_key(Reader& r, KvPageHashKey& key) {
    return r.read_u64(key.parent_hash) &&
           r.read_u64(key.tokens_hash) &&
           r.read_u64(key.image_digest);
}

} // namespace detail

inline bool encode_shared_kv_page_core(const SharedKvPageCore& core,
                                       std::vector<uint8_t>& out,
                                       std::string& err) {
    if (!detail::validate_core(core, err)) return false;
    detail::Writer w;
    const auto push_i64 = [&](int64_t v) { return detail::write_nonnegative_i64(w, v); };
    if (!w.append_u64(kMagic) || !w.append_u32(kVersion) ||
        !push_i64(core.total_pages) || !push_i64(core.page_size) ||
        !push_i64(core.max_slots) || !push_i64(core.max_pages_per_slot) ||
        !push_i64(core.used_pages) || !push_i64(core.peak_used_pages) ||
        !push_i64(core.pending_release_pages) ||
        !w.append_u64(core.alloc_ops) || !w.append_u64(core.free_ops) ||
        !w.append_u64(core.cow_page_copies) || !w.append_u64(core.prefix_share_calls) ||
        !w.append_u64(core.prefix_shared_pages) || !w.append_u64(core.radix_hits) ||
        !w.append_u64(core.radix_misses) || !w.append_u64(core.evict_ops) ||
        !w.append_u64(core.evicted_pages)) {
        return detail::fail(err, "kv snapshot: header exceeds size limit");
    }

    for (uint32_t rc : core.refcount) {
        if (!w.append_u32(rc)) return detail::fail(err, "kv snapshot: refcounts exceed size limit");
    }
    if (!w.append_u64(static_cast<uint64_t>(core.free_list.size()))) {
        return detail::fail(err, "kv snapshot: free-list count exceeds size limit");
    }
    for (int32_t phys : core.free_list) {
        if (!w.append_u32(static_cast<uint32_t>(phys))) return detail::fail(err, "kv snapshot: free-list exceeds size limit");
    }
    if (!w.append_u64(static_cast<uint64_t>(core.pending_releases.size()))) {
        return detail::fail(err, "kv snapshot: pending-release count exceeds size limit");
    }
    for (const auto& group : core.pending_releases) {
        if (!w.append_u64(group.fence) || !w.append_u64(static_cast<uint64_t>(group.pages.size()))) {
            return detail::fail(err, "kv snapshot: pending-release header exceeds size limit");
        }
        for (int32_t phys : group.pages) {
            if (!w.append_u32(static_cast<uint32_t>(phys))) return detail::fail(err, "kv snapshot: pending-release pages exceed size limit");
        }
    }
    for (int32_t phys : core.page_tables) {
        if (!w.append_u32(static_cast<uint32_t>(phys))) return detail::fail(err, "kv snapshot: page tables exceed size limit");
    }
    for (int64_t active : core.active_pages) {
        if (!push_i64(active)) return detail::fail(err, "kv snapshot: active-page counts exceed size limit");
    }
    for (const auto& key : core.phys_key) {
        if (!detail::write_page_key(w, key)) return detail::fail(err, "kv snapshot: Radix keys exceed size limit");
    }
    for (uint8_t cached : core.phys_cached) {
        if (!w.append_u8(cached)) return detail::fail(err, "kv snapshot: Radix flags exceed size limit");
    }

    const uint64_t checksum = detail::fnv1a64(w.bytes.data(), w.bytes.size());
    if (!w.append_u64(checksum)) return detail::fail(err, "kv snapshot: checksum exceeds size limit");
    out = std::move(w.bytes);
    err.clear();
    return true;
}

inline bool decode_shared_kv_page_core(const uint8_t* bytes, size_t size,
                                       SharedKvPageCore& out, std::string& err) {
    if (!bytes || size < 20 || size > kMaxSnapshotBytes) {
        return detail::fail(err, "kv snapshot: invalid buffer size");
    }
    detail::Reader checksum_reader{bytes + size - 8, 8, 0};
    uint64_t stored_checksum = 0;
    if (!checksum_reader.read_u64(stored_checksum) ||
        stored_checksum != detail::fnv1a64(bytes, size - 8)) {
        return detail::fail(err, "kv snapshot: checksum mismatch");
    }

    detail::Reader r{bytes, size - 8, 0};
    uint64_t magic = 0;
    uint32_t version = 0;
    if (!r.read_u64(magic) || !r.read_u32(version) || magic != kMagic || version != kVersion) {
        return detail::fail(err, "kv snapshot: unsupported magic or version");
    }

    SharedKvPageCore tmp;
    if (!detail::read_nonnegative_i64(r, tmp.total_pages) ||
        !detail::read_nonnegative_i64(r, tmp.page_size) ||
        !detail::read_nonnegative_i64(r, tmp.max_slots) ||
        !detail::read_nonnegative_i64(r, tmp.max_pages_per_slot) ||
        !detail::read_nonnegative_i64(r, tmp.used_pages) ||
        !detail::read_nonnegative_i64(r, tmp.peak_used_pages) ||
        !detail::read_nonnegative_i64(r, tmp.pending_release_pages) ||
        !r.read_u64(tmp.alloc_ops) || !r.read_u64(tmp.free_ops) ||
        !r.read_u64(tmp.cow_page_copies) || !r.read_u64(tmp.prefix_share_calls) ||
        !r.read_u64(tmp.prefix_shared_pages) || !r.read_u64(tmp.radix_hits) ||
        !r.read_u64(tmp.radix_misses) || !r.read_u64(tmp.evict_ops) ||
        !r.read_u64(tmp.evicted_pages)) {
        return detail::fail(err, "kv snapshot: truncated header");
    }

    size_t page_count = 0, slot_count = 0, table_count = 0;
    if (!detail::checked_count(static_cast<uint64_t>(tmp.total_pages), kMaxPages, page_count) ||
        !detail::checked_count(static_cast<uint64_t>(tmp.max_slots), kMaxSlots, slot_count) ||
        (tmp.max_pages_per_slot > 0 &&
         static_cast<uint64_t>(tmp.max_slots) > kMaxPageTableEntries /
                                                    static_cast<uint64_t>(tmp.max_pages_per_slot))) {
        return detail::fail(err, "kv snapshot: dimensions exceed limits");
    }
    const uint64_t table_count_u64 =
        static_cast<uint64_t>(tmp.max_slots) * static_cast<uint64_t>(tmp.max_pages_per_slot);
    if (!detail::checked_count(table_count_u64, kMaxPageTableEntries, table_count)) {
        return detail::fail(err, "kv snapshot: page-table size exceeds limit");
    }

    tmp.refcount.resize(page_count);
    for (uint32_t& rc : tmp.refcount) {
        if (!r.read_u32(rc)) return detail::fail(err, "kv snapshot: truncated refcounts");
    }

    uint64_t count = 0;
    if (!r.read_u64(count)) return detail::fail(err, "kv snapshot: truncated free-list count");
    size_t free_count = 0;
    if (!detail::checked_count(count, kMaxPages, free_count)) {
        return detail::fail(err, "kv snapshot: free-list count exceeds limit");
    }
    tmp.free_list.resize(free_count);
    for (int32_t& phys : tmp.free_list) {
        uint32_t encoded = 0;
        if (!r.read_u32(encoded) ||
            (encoded > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) &&
             encoded != 0xffffffffu)) {
            return detail::fail(err, "kv snapshot: invalid free-list page encoding");
        }
        phys = (encoded == 0xffffffffu) ? -1 : static_cast<int32_t>(encoded);
    }

    if (!r.read_u64(count)) return detail::fail(err, "kv snapshot: truncated pending-release count");
    size_t pending_count = 0;
    if (!detail::checked_count(count, kMaxPendingGroups, pending_count)) {
        return detail::fail(err, "kv snapshot: pending-release count exceeds limit");
    }
    tmp.pending_releases.resize(pending_count);
    for (auto& group : tmp.pending_releases) {
        uint64_t n_pages = 0;
        if (!r.read_u64(group.fence) || !r.read_u64(n_pages)) {
            return detail::fail(err, "kv snapshot: truncated pending-release group");
        }
        size_t n = 0;
        if (!detail::checked_count(n_pages, kMaxPages, n)) {
            return detail::fail(err, "kv snapshot: pending-release page count exceeds limit");
        }
        group.pages.resize(n);
        for (int32_t& phys : group.pages) {
            uint32_t encoded = 0;
            if (!r.read_u32(encoded) ||
                encoded > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
                return detail::fail(err, "kv snapshot: invalid pending-release page encoding");
            }
            phys = static_cast<int32_t>(encoded);
        }
    }

    tmp.page_tables.resize(table_count);
    for (int32_t& phys : tmp.page_tables) {
        uint32_t encoded = 0;
        if (!r.read_u32(encoded) ||
            (encoded > static_cast<uint32_t>(std::numeric_limits<int32_t>::max()) &&
             encoded != 0xffffffffu)) {
            return detail::fail(err, "kv snapshot: invalid page-table entry encoding");
        }
        phys = (encoded == 0xffffffffu) ? -1 : static_cast<int32_t>(encoded);
    }

    tmp.active_pages.resize(slot_count);
    for (int64_t& active : tmp.active_pages) {
        if (!detail::read_nonnegative_i64(r, active)) {
            return detail::fail(err, "kv snapshot: invalid active-page count");
        }
    }

    tmp.phys_key.resize(page_count);
    for (auto& key : tmp.phys_key) {
        if (!detail::read_page_key(r, key)) return detail::fail(err, "kv snapshot: truncated Radix keys");
    }
    tmp.phys_cached.resize(page_count);
    for (uint8_t& cached : tmp.phys_cached) {
        if (!r.read_u8(cached)) return detail::fail(err, "kv snapshot: truncated Radix flags");
    }
    if (r.pos != r.size) return detail::fail(err, "kv snapshot: trailing or unparsed payload bytes");

    tmp.radix_map.clear();
    for (size_t phys = 0; phys < tmp.phys_cached.size(); ++phys) {
        if (tmp.phys_cached[phys] == 0u) continue;
        const auto inserted = tmp.radix_map.emplace(tmp.phys_key[phys], static_cast<int32_t>(phys));
        if (!inserted.second) return detail::fail(err, "kv snapshot: duplicate Radix page key");
    }
    if (!detail::validate_core(tmp, err)) return false;
    out = std::move(tmp);
    err.clear();
    return true;
}

inline bool save_shared_kv_page_core_atomic(const SharedKvPageCore& core,
                                           const std::string& path,
                                           std::string& err) {
    if (path.empty()) return detail::fail(err, "kv snapshot: empty output path");
    std::vector<uint8_t> bytes;
    if (!encode_shared_kv_page_core(core, bytes, err)) return false;
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return detail::fail(err, "kv snapshot: cannot open temporary file");
        f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        f.flush();
        if (!f) {
            f.close();
            std::remove(tmp.c_str());
            return detail::fail(err, "kv snapshot: temporary write failed");
        }
    }
    // POSIX rename atomically replaces an existing destination. The metadata
    // snapshot still needs a separately durable payload file before live restore.
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        return detail::fail(err, "kv snapshot: atomic rename failed");
    }
    err.clear();
    return true;
}

inline bool load_shared_kv_page_core(const std::string& path,
                                     SharedKvPageCore& out,
                                     std::string& err) {
    if (path.empty()) return detail::fail(err, "kv snapshot: empty input path");
    std::ifstream f(path, std::ios::binary);
    if (!f) return detail::fail(err, "kv snapshot: cannot open input file");
    f.seekg(0, std::ios::end);
    const std::streamoff end = f.tellg();
    if (end < 0 || static_cast<uint64_t>(end) > kMaxSnapshotBytes) {
        return detail::fail(err, "kv snapshot: input file size exceeds limit");
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<size_t>(end));
    if (!bytes.empty()) f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!f || static_cast<size_t>(f.gcount()) != bytes.size()) {
        return detail::fail(err, "kv snapshot: input read failed");
    }
    return decode_shared_kv_page_core(bytes.data(), bytes.size(), out, err);
}


// Payload archive is deliberately separate from allocator metadata. Each record
// contains the bytes for one global physical page or one slot's SWA ring segment.
// The runtime must still quiesce GPU writers and copy these bytes to host memory
// before constructing an archive.
inline constexpr uint64_t kPayloadMagic = 0x315941504B564C47ull; // "GLVKPAY1"
inline constexpr uint32_t kPayloadVersion = 1;
inline constexpr uint32_t kNoSlot = 0xffffffffu;
inline constexpr uint64_t kMaxPayloadArchiveBytes = 1ull << 40; // 1 TiB hard decode limit
inline constexpr uint64_t kMaxPayloadRecordBytes = 1ull << 34;  // 16 GiB per record
inline constexpr uint64_t kMaxPayloadRecords = 1ull << 20;

enum class PayloadPoolKind : uint32_t {
    GlobalPhysicalPage = 1,
    SwaSlotRingSegment = 2,
};

enum class PayloadKvFormat : uint32_t {
    Fp16 = 1,
    Q8_0 = 2,
    Q5_0 = 3,
    Q4_0 = 4,
    Q4_1 = 5,
    NvFp4 = 6,
};

struct KvPayloadRecord {
    uint32_t device = 0;
    uint32_t layer = 0;
    PayloadPoolKind pool = PayloadPoolKind::GlobalPhysicalPage;
    uint32_t slot = kNoSlot;       // kNoSlot for a globally shared physical page
    uint32_t item_index = 0;       // physical page id or SWA ring-segment index
    PayloadKvFormat format = PayloadKvFormat::Fp16;
    std::vector<uint8_t> bytes;
};

struct KvPayloadArchive {
    uint64_t model_fingerprint = 0;
    uint64_t layout_fingerprint = 0;
    std::vector<KvPayloadRecord> records;
};

namespace payload_detail {

struct Writer {
    std::vector<uint8_t> bytes;

    bool append_u8(uint8_t v) {
        if (bytes.size() >= kMaxPayloadArchiveBytes) return false;
        bytes.push_back(v);
        return true;
    }
    bool append_u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) {
            if (!append_u8(static_cast<uint8_t>((v >> (8 * i)) & 0xffu))) return false;
        }
        return true;
    }
    bool append_u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            if (!append_u8(static_cast<uint8_t>((v >> (8 * i)) & 0xffull))) return false;
        }
        return true;
    }
    bool append_bytes(const uint8_t* p, size_t n) {
        if ((n && p == nullptr) ||
            static_cast<uint64_t>(n) > kMaxPayloadArchiveBytes -
                                      static_cast<uint64_t>(bytes.size())) return false;
        bytes.insert(bytes.end(), p, p + n);
        return true;
    }
};

inline bool validate(const KvPayloadArchive& archive, std::string& err) {
    if (archive.model_fingerprint == 0 || archive.layout_fingerprint == 0) {
        return detail::fail(err, "kv payload archive: missing model/layout fingerprint");
    }
    if (archive.records.size() > kMaxPayloadRecords) {
        return detail::fail(err, "kv payload archive: too many payload records");
    }
    std::set<std::tuple<uint32_t, uint32_t, uint32_t, uint32_t, uint32_t>> seen;
    uint64_t total = 0;
    for (const auto& rec : archive.records) {
        const auto pool = static_cast<uint32_t>(rec.pool);
        const auto format = static_cast<uint32_t>(rec.format);
        if (rec.device >= 4 || rec.layer >= 64 ||
            (pool != static_cast<uint32_t>(PayloadPoolKind::GlobalPhysicalPage) &&
             pool != static_cast<uint32_t>(PayloadPoolKind::SwaSlotRingSegment)) ||
            format < static_cast<uint32_t>(PayloadKvFormat::Fp16) ||
            format > static_cast<uint32_t>(PayloadKvFormat::NvFp4)) {
            return detail::fail(err, "kv payload archive: invalid device/layer/pool/format key");
        }
        if ((rec.pool == PayloadPoolKind::GlobalPhysicalPage && rec.slot != kNoSlot) ||
            (rec.pool == PayloadPoolKind::SwaSlotRingSegment && rec.slot == kNoSlot)) {
            return detail::fail(err, "kv payload archive: invalid slot sentinel for pool kind");
        }
        if (rec.bytes.empty() ||
            static_cast<uint64_t>(rec.bytes.size()) > kMaxPayloadRecordBytes) {
            return detail::fail(err, "kv payload archive: empty or oversized payload record");
        }
        const auto key = std::make_tuple(rec.device, rec.layer, pool, rec.slot, rec.item_index);
        if (!seen.insert(key).second) {
            return detail::fail(err, "kv payload archive: duplicate device/layer/pool/slot/item record");
        }
        if (static_cast<uint64_t>(rec.bytes.size()) > kMaxPayloadArchiveBytes - total) {
            return detail::fail(err, "kv payload archive: total payload size exceeds limit");
        }
        total += static_cast<uint64_t>(rec.bytes.size());
    }
    return true;
}

inline bool read_bytes(detail::Reader& r, size_t n, std::vector<uint8_t>& out) {
    if (n > r.size - r.pos) return false;
    out.assign(r.data + r.pos, r.data + r.pos + n);
    r.pos += n;
    return true;
}

} // namespace payload_detail

inline bool encode_kv_payload_archive(const KvPayloadArchive& archive,
                                      std::vector<uint8_t>& out,
                                      std::string& err) {
    if (!payload_detail::validate(archive, err)) return false;
    payload_detail::Writer w;
    if (!w.append_u64(kPayloadMagic) || !w.append_u32(kPayloadVersion) ||
        !w.append_u64(archive.model_fingerprint) ||
        !w.append_u64(archive.layout_fingerprint) ||
        !w.append_u64(static_cast<uint64_t>(archive.records.size()))) {
        return detail::fail(err, "kv payload archive: header exceeds size limit");
    }
    for (const auto& rec : archive.records) {
        const uint64_t size = static_cast<uint64_t>(rec.bytes.size());
        const uint64_t checksum = detail::fnv1a64(rec.bytes.data(), rec.bytes.size());
        if (!w.append_u32(rec.device) || !w.append_u32(rec.layer) ||
            !w.append_u32(static_cast<uint32_t>(rec.pool)) ||
            !w.append_u32(rec.slot) || !w.append_u32(rec.item_index) ||
            !w.append_u32(static_cast<uint32_t>(rec.format)) ||
            !w.append_u64(size) || !w.append_u64(checksum) ||
            !w.append_bytes(rec.bytes.data(), rec.bytes.size())) {
            return detail::fail(err, "kv payload archive: record exceeds size limit");
        }
    }
    const uint64_t archive_checksum = detail::fnv1a64(w.bytes.data(), w.bytes.size());
    if (!w.append_u64(archive_checksum)) {
        return detail::fail(err, "kv payload archive: checksum exceeds size limit");
    }
    out = std::move(w.bytes);
    err.clear();
    return true;
}

inline bool decode_kv_payload_archive(const uint8_t* bytes, size_t size,
                                      KvPayloadArchive& out, std::string& err) {
    constexpr size_t kMinimumBytes = 8 + 4 + 8 + 8 + 8 + 8;
    if (!bytes || size < kMinimumBytes ||
        static_cast<uint64_t>(size) > kMaxPayloadArchiveBytes) {
        return detail::fail(err, "kv payload archive: invalid buffer size");
    }
    detail::Reader checksum_reader{bytes + size - 8, 8, 0};
    uint64_t stored_checksum = 0;
    if (!checksum_reader.read_u64(stored_checksum) ||
        stored_checksum != detail::fnv1a64(bytes, size - 8)) {
        return detail::fail(err, "kv payload archive: archive checksum mismatch");
    }

    detail::Reader r{bytes, size - 8, 0};
    uint64_t magic = 0, count = 0;
    uint32_t version = 0;
    KvPayloadArchive tmp;
    if (!r.read_u64(magic) || !r.read_u32(version) ||
        !r.read_u64(tmp.model_fingerprint) ||
        !r.read_u64(tmp.layout_fingerprint) ||
        !r.read_u64(count) || magic != kPayloadMagic || version != kPayloadVersion ||
        count > kMaxPayloadRecords) {
        return detail::fail(err, "kv payload archive: unsupported header or record count");
    }
    tmp.records.reserve(static_cast<size_t>(count));
    for (uint64_t i = 0; i < count; ++i) {
        KvPayloadRecord rec;
        uint32_t pool = 0, format = 0;
        uint64_t payload_size = 0, checksum = 0;
        if (!r.read_u32(rec.device) || !r.read_u32(rec.layer) ||
            !r.read_u32(pool) || !r.read_u32(rec.slot) ||
            !r.read_u32(rec.item_index) || !r.read_u32(format) ||
            !r.read_u64(payload_size) || !r.read_u64(checksum) ||
            payload_size == 0 || payload_size > kMaxPayloadRecordBytes ||
            payload_size > static_cast<uint64_t>(r.size - r.pos) ||
            payload_size > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            return detail::fail(err, "kv payload archive: truncated or oversized payload record");
        }
        rec.pool = static_cast<PayloadPoolKind>(pool);
        rec.format = static_cast<PayloadKvFormat>(format);
        if (!payload_detail::read_bytes(r, static_cast<size_t>(payload_size), rec.bytes) ||
            detail::fnv1a64(rec.bytes.data(), rec.bytes.size()) != checksum) {
            return detail::fail(err, "kv payload archive: payload record checksum mismatch");
        }
        tmp.records.push_back(std::move(rec));
    }
    if (r.pos != r.size) return detail::fail(err, "kv payload archive: trailing or unparsed bytes");
    if (!payload_detail::validate(tmp, err)) return false;
    out = std::move(tmp);
    err.clear();
    return true;
}

inline bool save_kv_payload_archive_atomic(const KvPayloadArchive& archive,
                                           const std::string& path,
                                           std::string& err) {
    if (path.empty()) return detail::fail(err, "kv payload archive: empty output path");
    std::vector<uint8_t> bytes;
    if (!encode_kv_payload_archive(archive, bytes, err)) return false;
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return detail::fail(err, "kv payload archive: cannot open temporary file");
        f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        f.flush();
        if (!f) {
            f.close();
            std::remove(tmp.c_str());
            return detail::fail(err, "kv payload archive: temporary write failed");
        }
    }
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        std::remove(tmp.c_str());
        return detail::fail(err, "kv payload archive: atomic rename failed");
    }
    err.clear();
    return true;
}

inline bool load_kv_payload_archive(const std::string& path,
                                    KvPayloadArchive& out,
                                    std::string& err) {
    if (path.empty()) return detail::fail(err, "kv payload archive: empty input path");
    std::ifstream f(path, std::ios::binary);
    if (!f) return detail::fail(err, "kv payload archive: cannot open input file");
    f.seekg(0, std::ios::end);
    const std::streamoff end = f.tellg();
    if (end < 0 || static_cast<uint64_t>(end) > kMaxPayloadArchiveBytes) {
        return detail::fail(err, "kv payload archive: input file size exceeds limit");
    }
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> bytes(static_cast<size_t>(end));
    if (!bytes.empty()) f.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!f || static_cast<size_t>(f.gcount()) != bytes.size()) {
        return detail::fail(err, "kv payload archive: input read failed");
    }
    return decode_kv_payload_archive(bytes.data(), bytes.size(), out, err);
}

} // namespace strata::glimmer::kv_snapshot
