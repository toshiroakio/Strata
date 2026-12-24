"""Pass through the opt-in PLE multi-root settings to the engine child."""

import os


def carry_ple_multiroot_env(env: dict[str, str]) -> dict[str, str]:
    if "STRATA_PLE_MULTIROOT" in os.environ:
        env["STRATA_PLE_MULTIROOT"] = os.environ["STRATA_PLE_MULTIROOT"]
    if "STRATA_PLE_MULTIROOT_MANIFEST" in os.environ:
        env["STRATA_PLE_MULTIROOT_MANIFEST"] = os.environ["STRATA_PLE_MULTIROOT_MANIFEST"]
    if "STRATA_PLE_MULTIROOT_VERIFY_HASHES" in os.environ:
        env["STRATA_PLE_MULTIROOT_VERIFY_HASHES"] = os.environ["STRATA_PLE_MULTIROOT_VERIFY_HASHES"]
    return env
