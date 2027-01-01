// include/strata/core/expert_multiroot_source.hpp - Stage B: host-only expert multi-root store.
//
// The independent expert multi-root manifest (expert_multiroot_manifest.hpp v1) describes where every
// (layer, expert) blob lives across 1..64 storage roots.  This store loads and validates that manifest,
// resolves each root path (canonical + is_regular_file + escape-check, the PLE multi-root precedent),
// optionally verifies blob SHA-256 (STRATA_EXPERT_MULTIROOT_VERIFY_HASHES=*** and maps each distinct
// backing file read-only.  blob(layer, expert) then returns a pointer into the mapping that stays valid
// for as long as the store is open, satisfying the ExpertSource blob_stable / note_async_read contract
// without a recycled staging buffer.
//
// MANIFEST BLOB <-> ExpertLayout COMPATIBILITY
// --------------------------------------------
// A canonical (Q2_0) experts.bin lays its blobs out row-major over (layer, expert):
//   blob (l, e) sits at  layer_offset(l) + e * blob_bytes(l)
// where blob_bytes(l) is BLOB = 3 * (H * FF * BB / QK) = 1,382,400 for the compiled geometry
// (H = n_embd = 2560, FF = n_ff = 640, BB = 18, QK = 64; see kernels/cpu/expert.hpp).  A native pack
// (tools/iq_pack.py) keeps per-layer blob sizes in native_experts.txt; ExpertLayout::blob_bytes(layer)
// then returns bytes[layer] instead of BLOB.
//
// The manifest records each blob's logical byte_length.  open() cross-checks every blob against the
// loaded ExpertLayout::blob_bytes(layer, expert) so a manifest can only describe the pack geometry the
// engine actually loaded: a canonical manifest on a native pack (or vice versa) is refused, as is any
// blob whose length disagrees with the layout.  Q4S (sk) layouts are served by Q4sExpertSource and are
// refused here with a clear message.
//
// This header is host-only: it includes no CUDA, HIP, SYCL or Metal headers, so the CPU-only CI preset
// can compile and test the store without a GPU toolkit.
#pragma once

#include "strata/core/expert_multiroot_manifest.hpp"
#include "strata/kernels/cpu/expert_layout.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {

/// Host-only loader for the independent expert multi-root manifest (Stage B).
///
/// Lifecycle: open() -> blob()... -> close().  open() is idempotent in the sense that it closes any
/// previous store before loading a new manifest (the FileExpertSource precedent).  blob() returns
/// nullptr when the store is closed or (layer, expert) is outside the manifest geometry.  The pointers
/// blob() returns are stable for as long as the store is open (they point into read-only mappings),
/// so the ExpertSource blob_stable default and the note_async_read no-op are both correct here.
class MultiRootExpertStore {
public:
    // pImpl discipline: every special member that can touch impl_ is declared here and defined in
    // the .cpp after the complete Impl type.  A defaulted constructor defined inline here would
    // instantiate ~unique_ptr<Impl> in every TU (exception cleanup path: impl_ is destroyed when a
    // later member's construction throws), and that needs sizeof(Impl) - which is an incomplete
    // type outside the .cpp (the CUDA/HIP gcc-13 build of generate.cpp failed on exactly this).
    MultiRootExpertStore();
    ~MultiRootExpertStore();
    MultiRootExpertStore(const MultiRootExpertStore&) = delete;
    MultiRootExpertStore& operator=(const MultiRootExpertStore&) = delete;
    // Non-movable by design: the store owns live mappings and generate.cpp holds it as a local and
    // passes it by pointer; an explicit delete keeps that intent visible (rule of five).
    MultiRootExpertStore(MultiRootExpertStore&&) = delete;
    MultiRootExpertStore& operator=(MultiRootExpertStore&&) = delete;

    /// Load and validate the manifest at `manifest_path`, check its geometry against `n_layers` /
    /// `n_expert` and the loaded `layout`, resolve every root path and blob file, optionally verify
    /// blob SHA-256 (STRATA_EXPERT_MULTIROOT_VERIFY_HASHES=*** and map each distinct backing file.
    /// Returns false and sets `err` on any failure; the store stays closed on failure.
    bool open(const std::string& manifest_path, int64_t n_layers, int64_t n_expert,
              const strata::kernels::cpu::ExpertLayout& layout, std::string& err);

    /// Release every mapping and reset the store.  Safe to call on a closed store.
    void close();

    bool is_open() const { return opened_; }

    /// The blob for (layer, expert), or nullptr if closed or outside the geometry.  The pointer stays
    /// valid until close().  Counts one read per call that returns a non-null pointer.
    const uint8_t* blob(int64_t layer, int64_t expert);

    /// Blobs served so far (calls to blob() that returned a non-null pointer).
    int64_t reads() const { return reads_.load(std::memory_order_relaxed); }

    size_t root_count() const;
    size_t blob_count() const;
    const std::string& manifest_path() const { return manifest_path_; }

    /// The distinct backing files this store mapped, in first-reference order.  Used by the ExpertSource
    /// adapter to fill model_inputs() so page-cache dropping and diagnostics see every root file.
    const std::vector<std::string>& opened_files() const { return opened_files_; }

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::string manifest_path_;
    std::vector<std::string> opened_files_;
    bool opened_ = false;
    std::atomic<int64_t> reads_{0};
};

}  // namespace strata::core
