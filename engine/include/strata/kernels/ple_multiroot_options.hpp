// Resolution of the PLE multi-root opt-in surface. Kept host-only so the precedence
// and Direct-only contract can be tested without compiling a GPU backend.
#pragma once

#include "strata/kernels/ngram.hpp"

namespace strata::kernels {

struct PleMultiRootSelection {
    bool enabled = false;
    std::string manifest;
};

// Explicit PleIoOptions win over the environment. The environment path is kept
// for the research ABBA harness; as before, environment opt-in is ignored for
// non-Direct modes. An explicit request in a non-Direct mode is an error.
inline bool resolve_ple_multiroot_options(const PleIoOptions& io, bool env_enabled,
                                          const char* env_manifest,
                                          PleMultiRootSelection& out,
                                          std::string& err) {
    out = PleMultiRootSelection{};
    const bool explicit_options = io.multiroot || !io.multiroot_manifest.empty();
    if (explicit_options) {
        if (io.mode != PleIo::Direct) {
            err = "PLE multi-root requires --ple-io direct";
            return false;
        }
        out.enabled = true;
        out.manifest = io.multiroot_manifest;
    } else if (io.mode == PleIo::Direct && env_enabled) {
        out.enabled = true;
        if (env_manifest != nullptr) out.manifest = env_manifest;
    }

    if (out.enabled && out.manifest.empty()) {
        err = explicit_options
            ? "--ple-multiroot-manifest requires a manifest path"
            : "STRATA_PLE_MULTIROOT=1 requires STRATA_PLE_MULTIROOT_MANIFEST";
        return false;
    }
    err.clear();
    return true;
}

}  // namespace strata::kernels
