// src/core/expert_multiroot_source.cpp - Stage B: the host-only expert multi-root store implementation.
//
// Loads the independent expert manifest (expert_multiroot_manifest.hpp v1), resolves every root and blob
// file with the PLE multi-root reader's checks (canonical root, regular file, no escape, padded extent,
// opt-in SHA-256), and maps each distinct backing file read-only so blob() can hand out pointers that
// stay valid until close().  Host-only by design: no CUDA, HIP, SYCL or Metal headers, so the CPU-only CI
// preset compiles and tests it (the ExpertSource adapter that wraps this store lives in expert_source.hpp
// and is compiled only in the engine builds).
//
// The open() order and the failure messages follow ple_multiroot_reader.cpp: everything is resolved,
// checked and (opt-in) hashed BEFORE anything is mapped or published, and any failure leaves the store
// closed with every fresh mapping released.
#include "strata/core/expert_multiroot_source.hpp"

#include "strata/core/sha256.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::core {
namespace {

// STRATA_EXPERT_MULTIROOT_VERIFY_HASHES=*** (the exact string, the STRATA_PLE_MULTIROOT_VERIFY_HASHES
// precedent): hash each blob's logical extent at open.  Off by default - hashing tens of GB per open is
// a deliberate choice, not a startup cost.
bool expert_verify_hashes_enabled() {
    const char* value = std::getenv("STRATA_EXPERT_MULTIROOT_VERIFY_HASHES");
    return value != nullptr && value[0] == '1' && value[1] == '\0';
}

// The PLE reader's comparison: both sides 64 hex digits, compared case-insensitively.
bool same_sha256(std::string a, std::string b) {
    if (a.size() != 64 || b.size() != 64) return false;
    const auto lower = [](unsigned char c) { return static_cast<char>(std::tolower(c)); };
    std::transform(a.begin(), a.end(), a.begin(), lower);
    std::transform(b.begin(), b.end(), b.begin(), lower);
    return a == b;
}

struct MappedFile {
    std::string path;  ///< the canonical path this mapping was made from
    uint64_t size = 0;
#if defined(_WIN32)
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE mapping = nullptr;
    void* base = nullptr;
#else
    int fd = -1;
    void* base = MAP_FAILED;
#endif
};

void unmap_file(MappedFile& f) {
#if defined(_WIN32)
    if (f.base != nullptr) UnmapViewOfFile(f.base);
    if (f.mapping != nullptr) CloseHandle(f.mapping);
    if (f.file != INVALID_HANDLE_VALUE) CloseHandle(f.file);
#else
    if (f.base != MAP_FAILED) munmap(f.base, (size_t) f.size);
    if (f.fd >= 0) ::close(f.fd);
#endif
    f = MappedFile{};
}

// Maps one backing file read-only for as long as the store is open.  `min_bytes` is the smallest size the
// manifest's extents need; a shorter file is refused (the manifest promises the padded extent).  The
// Windows flags carry the FileExpertSource lesson verbatim: NO FILE_FLAG_RANDOM_ACCESS - it cost 14x there
// (the page cache must retain the mappings; the access pattern is random but every byte is read again).
bool map_file(const std::string& path, uint64_t min_bytes, MappedFile& out, std::string& err) {
#if defined(_WIN32)
    const int wide = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::vector<wchar_t> wpath((size_t) (wide > 0 ? wide : 1));
    if (wide > 0) MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, wpath.data(), wide);
    HANDLE f = CreateFileW(wpath.data(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) {
        err = "MultiRootExpertStore: cannot open " + path;
        return false;
    }
    LARGE_INTEGER sz{};
    if (!GetFileSizeEx(f, &sz)) {
        CloseHandle(f);
        err = "MultiRootExpertStore: cannot size " + path;
        return false;
    }
    if ((uint64_t) sz.QuadPart < min_bytes) {
        char buf[400];
        std::snprintf(buf, sizeof buf,
                      "MultiRootExpertStore: %s is %llu B but the manifest needs at least %llu B",
                      path.c_str(), (unsigned long long) sz.QuadPart, (unsigned long long) min_bytes);
        CloseHandle(f);
        err = buf;
        return false;
    }
    HANDLE m = CreateFileMappingW(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (m == nullptr) {
        CloseHandle(f);
        err = "MultiRootExpertStore: CreateFileMapping failed on " + path;
        return false;
    }
    void* view = MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
    if (view == nullptr) {
        CloseHandle(m);
        CloseHandle(f);
        err = "MultiRootExpertStore: MapViewOfFile failed on " + path;
        return false;
    }
    out.path = path;
    out.size = (uint64_t) sz.QuadPart;
    out.file = f;
    out.mapping = m;
    out.base = view;
    return true;
#else
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "MultiRootExpertStore: cannot open " + path;
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        ::close(fd);
        err = "MultiRootExpertStore: cannot stat " + path;
        return false;
    }
    if (st.st_size < 0 || (uint64_t) st.st_size < min_bytes) {
        char buf[400];
        std::snprintf(buf, sizeof buf,
                      "MultiRootExpertStore: %s is %llu B but the manifest needs at least %llu B",
                      path.c_str(), (unsigned long long) (st.st_size < 0 ? 0 : st.st_size),
                      (unsigned long long) min_bytes);
        ::close(fd);
        err = buf;
        return false;
    }
    void* view = mmap(nullptr, (size_t) st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (view == MAP_FAILED) {
        ::close(fd);
        err = "MultiRootExpertStore: mmap failed on " + path;
        return false;
    }
    out.path = path;
    out.size = (uint64_t) st.st_size;
    out.fd = fd;
    out.base = view;
    return true;
#endif
}

}  // namespace

struct MultiRootExpertStore::Impl {
    expert_multiroot::Manifest manifest;
    std::vector<MappedFile> files;                    ///< distinct backing files, first-reference order
    std::vector<std::pair<size_t, uint64_t>> slots;  ///< layer * n_expert + expert -> (file index, byte offset)
    int64_t n_layers = 0, n_expert = 0;
    bool opened = false;
};

// Out-of-line default constructor: its cleanup path (destroying impl_ if a later member throws)
// instantiates ~unique_ptr<Impl>, which needs the complete Impl type defined above.
MultiRootExpertStore::MultiRootExpertStore() = default;

MultiRootExpertStore::~MultiRootExpertStore() { close(); }

bool MultiRootExpertStore::open(const std::string& manifest_path, int64_t n_layers, int64_t n_expert,
                                const strata::kernels::cpu::ExpertLayout& layout, std::string& err) {
    close();
    err.clear();
    if (n_layers <= 0 || n_expert <= 0 || n_layers > (int64_t) UINT32_MAX || n_expert > (int64_t) UINT32_MAX) {
        err = "MultiRootExpertStore: the geometry is empty";
        return false;
    }
    if (!impl_) impl_ = std::make_unique<Impl>();
    Impl& im = *impl_;
    im.n_layers = n_layers;
    im.n_expert = n_expert;

    // 1. The manifest itself: load_file parses and runs the v1 structural validation (control hash
    //    included), so a corrupt or foreign manifest never reaches the filesystem checks below.
    if (!expert_multiroot::load_file(manifest_path, im.manifest, err)) return false;

    // 2. Geometry: the manifest must describe the pack the engine loaded - the same layer/expert counts,
    //    and every blob's logical length must be what ExpertLayout says that (layer, expert) holds.  A
    //    canonical manifest on a native pack (or the reverse), or any length disagreement, is refused
    //    here; the message names the pack geometry so the mismatch is obvious.
    if (im.manifest.n_layers != (uint32_t) n_layers || im.manifest.experts_per_layer != (uint32_t) n_expert ||
        layout.n_layers != n_layers || layout.n_expert != n_expert) {
        err = "MultiRootExpertStore: the manifest geometry does not match the loaded expert layout";
        return false;
    }
#if defined(STRATA_HAVE_Q4S)
    if (layout.sk) {
        err = "MultiRootExpertStore: Q4S (sk) expert layouts are served by Q4sExpertSource, not by the "
              "multi-root store";
        return false;
    }
#endif
    if (layout.native) {
        err = "MultiRootExpertStore: native (IQ) expert layouts are not served by the multi-root store; "
              "pack a canonical experts.bin for multi-root use";
        return false;
    }

    // 3. Per blob: the length cross-check, then the PLE reader's resolution order - canonical root,
    //    regular file inside it, no escape, aligned extent the physical file covers, and (opt-in) the
    //    SHA-256 of the logical extent.  Nothing is mapped and nothing is published until every blob
    //    passed all of it, so a failure leaves no half-open state behind.
    std::vector<std::pair<size_t, uint64_t>> slots(
        (size_t) n_layers * (size_t) n_expert, std::make_pair((size_t) -1, (uint64_t) 0));
    std::unordered_map<uint64_t, std::filesystem::path> canonical_roots;  // root id -> canonical root path
    std::unordered_map<std::string, size_t> file_index;                   // canonical file -> file plan index
    std::vector<std::pair<std::string, uint64_t>> file_plan;  // canonical file -> smallest padded end it must cover
    const uint64_t page = expert_multiroot::kDirectIoAlignment;

    for (size_t bi = 0; bi < im.manifest.blobs.size(); ++bi) {
        const expert_multiroot::Blob& blob = im.manifest.blobs[bi];
        const uint64_t want = layout.blob_bytes((int64_t) blob.layer);
        if (blob.byte_length != want) {
            char buf[400];
            std::snprintf(buf, sizeof buf,
                          "MultiRootExpertStore: blob (%llu, %llu) is %llu B but the loaded expert layout "
                          "requires %llu B - this manifest does not describe the pack that is loaded",
                          (unsigned long long) blob.layer, (unsigned long long) blob.expert,
                          (unsigned long long) blob.byte_length, (unsigned long long) want);
            err = buf;
            return false;
        }

        auto root_it = canonical_roots.find(blob.root_id);
        if (root_it == canonical_roots.end()) {
            const expert_multiroot::Root* root = nullptr;
            for (const auto& r : im.manifest.roots)
                if (r.id == blob.root_id) {
                    root = &r;
                    break;
                }
            if (root == nullptr) {
                err = "MultiRootExpertStore: blob refers to an unknown root";
                return false;
            }
            std::error_code ec;
            const std::filesystem::path canonical_root =
                std::filesystem::canonical(std::filesystem::path(root->path), ec);
            if (ec) {
                err = "MultiRootExpertStore: cannot resolve root path " + root->path;
                return false;
            }
            root_it = canonical_roots.emplace(blob.root_id, canonical_root).first;
        }
        const std::filesystem::path& canonical_root = root_it->second;
        const std::filesystem::path candidate = canonical_root / std::filesystem::path(blob.relative_path);
        std::error_code ec;
        const std::filesystem::path canonical_file = std::filesystem::canonical(candidate, ec);
        if (ec || !std::filesystem::is_regular_file(canonical_file, ec) || ec) {
            err = "MultiRootExpertStore: cannot resolve blob file " + candidate.string();
            return false;
        }
        const std::filesystem::path relative = canonical_file.lexically_relative(canonical_root);
        bool escapes = relative.empty();
        for (const auto& component : relative)
            if (component == "..") escapes = true;
        if (escapes) {
            err = "MultiRootExpertStore: blob path escapes its declared root";
            return false;
        }

        const uint64_t extent_end = blob.byte_offset + blob.byte_length;
        if (extent_end > (std::numeric_limits<uint64_t>::max)() - (page - 1)) {
            err = "MultiRootExpertStore: blob aligned extent overflows";
            return false;
        }
        const uint64_t padded_end = ((extent_end + page - 1) / page) * page;
        uint64_t physical_size = 0;
        {
            std::error_code size_ec;
            physical_size = (uint64_t) std::filesystem::file_size(canonical_file, size_ec);
            if (size_ec) {
                err = "MultiRootExpertStore: cannot size blob file " + canonical_file.string();
                return false;
            }
        }
        if (physical_size < padded_end) {
            err = "MultiRootExpertStore: blob file is not padded to the final direct-I/O page: " +
                  canonical_file.string();
            return false;
        }

        // Expensive by design: opt-in only (STRATA_EXPERT_MULTIROOT_VERIFY_HASHES=1).  Hash the logical
        // extent, not the page padding, before any mapping becomes visible to callers.
        if (expert_verify_hashes_enabled()) {
            std::string actual_sha256;
            if (!strata::core::sha256::file_range(canonical_file.string(), blob.byte_offset, blob.byte_length,
                                                  actual_sha256, err)) {
                return false;
            }
            if (!same_sha256(actual_sha256, blob.sha256)) {
                err = "MultiRootExpertStore: SHA-256 mismatch for blob (" + std::to_string(blob.layer) + ", " +
                      std::to_string(blob.expert) + ") in " + canonical_file.string();
                return false;
            }
        }

        const size_t key = (size_t) blob.layer * (size_t) n_expert + (size_t) blob.expert;
        auto planned = file_index.find(canonical_file.string());
        if (planned == file_index.end()) {
            planned = file_index.emplace(canonical_file.string(), file_plan.size()).first;
            file_plan.emplace_back(canonical_file.string(), padded_end);
        } else if (padded_end > file_plan[planned->second].second) {
            file_plan[planned->second].second = padded_end;
        }
        slots[key] = std::make_pair(planned->second, blob.byte_offset);
    }

    // 4. Map each distinct backing file once.  A failure here releases every mapping taken so far and
    //    leaves the store closed (the all-or-nothing open the PLE reader performs).
    for (const auto& plan : file_plan) {
        MappedFile mapped;
        if (!map_file(plan.first, plan.second, mapped, err)) {
            for (auto& f : im.files) unmap_file(f);
            im.files.clear();
            return false;
        }
        im.files.push_back(std::move(mapped));
    }
    im.slots = std::move(slots);

    // 5. Publish: only now is the store open and its pointers handed out.
    opened_files_.clear();
    for (const auto& plan : file_plan) opened_files_.push_back(plan.first);
    manifest_path_ = manifest_path;
    im.opened = true;
    opened_ = true;
    reads_.store(0, std::memory_order_relaxed);
    err.clear();
    return true;
}

void MultiRootExpertStore::close() {
    if (impl_) {
        for (auto& f : impl_->files) unmap_file(f);
        impl_->files.clear();
        impl_->slots.clear();
        impl_->manifest = expert_multiroot::Manifest{};
        impl_->opened = false;
        impl_->n_layers = 0;
        impl_->n_expert = 0;
    }
    opened_files_.clear();
    manifest_path_.clear();
    opened_ = false;
    reads_.store(0, std::memory_order_relaxed);
}

// Called from the engine's worker threads once open() published the store; the mappings and the slot
// table are immutable from that point on (the same publication assumption FileExpertSource makes), so
// only the read counter needs to be atomic.
const uint8_t* MultiRootExpertStore::blob(int64_t layer, int64_t expert) {
    if (!impl_ || !impl_->opened) return nullptr;
    Impl& im = *impl_;
    if (layer < 0 || layer >= im.n_layers || expert < 0 || expert >= im.n_expert) return nullptr;
    const std::pair<size_t, uint64_t>& slot = im.slots[(size_t) layer * (size_t) im.n_expert + (size_t) expert];
    if (slot.first == (size_t) -1) return nullptr;  // the validator rejects holes; defensive only
    reads_.fetch_add(1, std::memory_order_relaxed);
    return static_cast<const uint8_t*>(im.files[slot.first].base) + slot.second;
}

size_t MultiRootExpertStore::root_count() const {
    return impl_ && impl_->opened ? impl_->manifest.roots.size() : 0;
}

size_t MultiRootExpertStore::blob_count() const {
    return impl_ && impl_->opened ? impl_->manifest.blobs.size() : 0;
}

}  // namespace strata::core
