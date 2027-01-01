#include "strata/kernels/ple_multiroot_options.hpp"

#include <cstdio>
#include <string>

namespace k = strata::kernels;

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++failures; }
    };
    k::PleIoOptions io;
    k::PleMultiRootSelection selected;
    std::string err;

    io.mode = k::PleIo::Direct;
    io.multiroot = true;
    io.multiroot_manifest = "/explicit/manifest.json";
    check(k::resolve_ple_multiroot_options(io, true, "/environment/manifest.json", selected, err) &&
          selected.enabled && selected.manifest == "/explicit/manifest.json",
          "explicit PleIoOptions take precedence over environment");

    io.multiroot = false;
    io.multiroot_manifest.clear();
    check(k::resolve_ple_multiroot_options(io, true, "/environment/manifest.json", selected, err) &&
          selected.enabled && selected.manifest == "/environment/manifest.json",
          "environment opt-in remains available without explicit options");

    check(k::resolve_ple_multiroot_options(io, false, "/ignored/manifest.json", selected, err) &&
          !selected.enabled && selected.manifest.empty(),
          "unset environment keeps the single-root default");

    check(k::resolve_ple_multiroot_options(io, false, nullptr, selected, err) &&
          !selected.enabled, "missing environment manifest does not enable multi-root");

    io.multiroot = true;
    io.multiroot_manifest = "/explicit/manifest.json";
    io.mode = k::PleIo::Mmap;
    check(!k::resolve_ple_multiroot_options(io, true, "/environment/manifest.json", selected, err) &&
          err == "PLE multi-root requires --ple-io direct",
          "explicit multi-root request is rejected outside Direct mode");

    io = k::PleIoOptions{};
    io.mode = k::PleIo::Direct;
    check(k::resolve_ple_multiroot_options(io, false, nullptr, selected, err) &&
          !selected.enabled, "default PleIoOptions remain opt-out");

    if (failures == 0) std::puts("PLE multi-root option resolution: OK");
    return failures == 0 ? 0 : 1;
}
