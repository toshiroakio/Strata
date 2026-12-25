"""Pass through the opt-in multi-root settings (PLE and expert) to the engine child."""

import os


def carry_ple_multiroot_env(env: dict[str, str]) -> dict[str, str]:
    if "STRATA_PLE_MULTIROOT" in os.environ:
        env["STRATA_PLE_MULTIROOT"] = os.environ["STRATA_PLE_MULTIROOT"]
    if "STRATA_PLE_MULTIROOT_MANIFEST" in os.environ:
        env["STRATA_PLE_MULTIROOT_MANIFEST"] = os.environ["STRATA_PLE_MULTIROOT_MANIFEST"]
    if "STRATA_PLE_MULTIROOT_VERIFY_HASHES" in os.environ:
        env["STRATA_PLE_MULTIROOT_VERIFY_HASHES"] = os.environ["STRATA_PLE_MULTIROOT_VERIFY_HASHES"]
    # Stage B: the expert multi-root gate (expert_multiroot_manifest.hpp reads these in the engine).
    if "STRATA_EXPERT_MULTIROOT" in os.environ:
        env["STRATA_EXPERT_MULTIROOT"] = os.environ["STRATA_EXPERT_MULTIROOT"]
    if "STRATA_EXPERT_MULTIROOT_MANIFEST" in os.environ:
        env["STRATA_EXPERT_MULTIROOT_MANIFEST"] = os.environ["STRATA_EXPERT_MULTIROOT_MANIFEST"]
    if "STRATA_EXPERT_MULTIROOT_VERIFY_HASHES" in os.environ:
        env["STRATA_EXPERT_MULTIROOT_VERIFY_HASHES"] = os.environ["STRATA_EXPERT_MULTIROOT_VERIFY_HASHES"]
    return env
