from __future__ import annotations

import hashlib
import json
import os
import pathlib
import sys
import tempfile
import unittest

TOOLS = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import expert_multiroot_pack as packer  # noqa: E402

BLOB = packer.BLOB_BYTES                    # 1_382_400 - the canonical expert blob
PADDED = ((BLOB + 4095) // 4096) * 4096     # 1_384_448 - its 4096-aligned extent

IDENTITY = "fs-uuid:expert-fixture-root"
ROOT_ID = packer.fnv1a64(IDENTITY.encode())  # 92d5a36faf5414df; the C++ stable_identity_hash agrees
MODEL_SHA256 = hashlib.sha256(b"strata-expert-multiroot-fixture").hexdigest()
# byte i of blob e is (i * 37 + 11 + e * 101) & 0xFF - period 256, BLOB is a multiple of it
BLOB_SHA256 = (
    "5590e5e8cd7df8171716b35d8e13003eb185e41c58a080a730a9ad199831b064",
    "973de482138584910f544d1ef49b0cda940a09d9fe3e7121106077e0f24aae2e",
)
RELATIVE_PATH = f"expert-multiroot-{MODEL_SHA256[:16]}-{ROOT_ID:016x}.bin"


def blob_content(key: int) -> bytes:
    base = bytes((i * 37 + 11 + key * 101) & 0xFF for i in range(256))
    return base * (BLOB // 256)


_FIXTURE_PATH = "C:/expert-fixture-root" if os.name == "nt" else "/tmp/expert-fixture-root"
_FIXTURE_HASH = "801617765765b302" if os.name == "nt" else "a14a3bfeecbafa69"
# The exact canonical JSON both languages must agree on: expert_multiroot_pack.canonical_manifest_json
# and expert_multiroot_manifest.hpp serialize() produce this byte for byte (the C++ store test pins the
# same literal and checks parse -> serialize round-trips to it).
EXPERT_MANIFEST_FIXTURE = (
    '{"manifest_version":1,"model_sha256":"' + MODEL_SHA256
    + '","n_layers":1,"experts_per_layer":2,"roots":[{"root_id":"' + f"{ROOT_ID:016x}"
    + '","identity":"' + IDENTITY
    + '","path":"' + _FIXTURE_PATH
    + '","capacity_bytes":' + str(2 * PADDED) + '}],"expert_blobs":['
    + '{"layer":0,"expert":0,"root_id":"' + f"{ROOT_ID:016x}" + '","relative_path":"' + RELATIVE_PATH
    + '","byte_offset":0,"byte_length":' + str(BLOB) + ',"sha256":"' + BLOB_SHA256[0] + '"},'
    + '{"layer":0,"expert":1,"root_id":"' + f"{ROOT_ID:016x}" + '","relative_path":"' + RELATIVE_PATH
    + '","byte_offset":' + str(PADDED) + ',"byte_length":' + str(BLOB) + ',"sha256":"' + BLOB_SHA256[1] + '"}'
    + '],"control_hash":"' + _FIXTURE_HASH + '"}'
)


def fixture_manifest() -> dict:
    return {
        "manifest_version": 1,
        "model_sha256": MODEL_SHA256,
        "n_layers": 1,
        "experts_per_layer": 2,
        "roots": [{
            "root_id": f"{ROOT_ID:016x}",
            "identity": IDENTITY,
            "path": _FIXTURE_PATH,
            "capacity_bytes": 2 * PADDED,
        }],
        "expert_blobs": [
            {"layer": 0, "expert": 0, "root_id": f"{ROOT_ID:016x}", "relative_path": RELATIVE_PATH,
             "byte_offset": 0, "byte_length": BLOB, "sha256": BLOB_SHA256[0]},
            {"layer": 0, "expert": 1, "root_id": f"{ROOT_ID:016x}", "relative_path": RELATIVE_PATH,
             "byte_offset": PADDED, "byte_length": BLOB, "sha256": BLOB_SHA256[1]},
        ],
    }


class FnvAndManifest(unittest.TestCase):
    def test_fnv1a64_matches_known_vector(self):
        self.assertEqual(packer.fnv1a64(b"hello"), 0xA430D84680AABD0B)

    def test_root_id_matches_the_cpp_stable_identity_hash(self):
        # fixed_root_placement.hpp / stable_identity.hpp hash identities with the same FNV-1a-64;
        # the C++ manifest test and the engine's placement agree with this value.
        self.assertEqual(ROOT_ID, 0x92D5A36FAF5414DF)

    def test_blob_content_hashes_are_pinned(self):
        self.assertEqual(hashlib.sha256(blob_content(0)).hexdigest(), BLOB_SHA256[0])
        self.assertEqual(hashlib.sha256(blob_content(1)).hexdigest(), BLOB_SHA256[1])
        self.assertEqual(len(blob_content(0)), BLOB)

    def test_canonical_json_matches_the_cpp_fixture(self):
        manifest = fixture_manifest()
        packer.validate_manifest(manifest)
        raw = packer.canonical_manifest_json(manifest)
        decoded = json.loads(raw)
        self.assertEqual(
            decoded["control_hash"],
            f"{packer.fnv1a64(packer._canonical_payload(decoded).encode()):016x}",
        )
        self.assertTrue(raw.startswith('{"manifest_version":1,"model_sha256":"'))
        self.assertIn('],"expert_blobs":[', raw)
        self.assertIn('],"control_hash":"', raw)
        self.assertEqual(raw, EXPERT_MANIFEST_FIXTURE)


class RendezvousPlacement(unittest.TestCase):
    def test_expert_domain_matches_the_cpp_header(self):
        self.assertEqual(packer.K_EXPERT_DOMAIN, 0x504C455F45585054)  # fixed_root_placement.hpp

    def test_choose_root_pins(self):
        ids = sorted([0xB0B5, 0xA11CE, 0xC0FFEE])
        self.assertEqual(ids, [0xB0B5, 0xA11CE, 0xC0FFEE])
        pins = {(0, 0): 1, (0, 1): 0, (1, 0): 1, (7, 255): 0, (60, 511): 1, (3, 100): 2}
        for (layer, expert), want in pins.items():
            self.assertEqual(packer.root_index_for_expert(layer, expert, ids), want,
                             f"placement changed for ({layer}, {expert})")

    def test_key_is_layer_shifted_32_or_expert(self):
        ids = sorted([0xB0B5, 0xA11CE, 0xC0FFEE])
        for layer, expert in ((0, 0), (1, 0), (60, 511)):
            key = ((layer << 32) | expert) & packer.MAX_U64
            self.assertEqual(packer.root_index_for_expert(layer, expert, ids),
                             packer.choose_root(key, ids, packer.K_EXPERT_DOMAIN))


class PackerIntegration(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = pathlib.Path(self.temp.name)
        self.pack_dir = self.base / "pack"
        self.pack_dir.mkdir()
        self.experts_bin = self.pack_dir / "experts.bin"
        self.root_a = self.base / "root-a"
        self.root_b = self.base / "root-b"
        self.root_a.mkdir()
        self.root_b.mkdir()
        self.roots_json = self.base / "roots.json"
        self.manifest_path = self.base / "manifest.json"

    def tearDown(self):
        self.temp.cleanup()

    def write_experts(self, n_layers=2, experts_per_layer=2):
        self.experts_bin.write_bytes(
            b"".join(blob_content(layer * experts_per_layer + expert)
                     for layer in range(n_layers) for expert in range(experts_per_layer)))

    def write_roots(self, capacity=4 * PADDED, identities=("fs-uuid:expert-a", "fs-uuid:expert-b"),
                    paths=None):
        paths = paths or (self.root_a, self.root_b)
        specs = [{"identity": identity, "path": str(path), "capacity_bytes": capacity}
                 for identity, path in zip(identities, paths)]
        self.roots_json.write_text(json.dumps({"roots": specs}), encoding="utf-8")

    def test_packs_assignment_files_and_hashes(self):
        self.write_experts()
        self.write_roots()
        result = packer.pack(self.pack_dir, 2, 2, self.roots_json, self.manifest_path)

        self.assertEqual(len(result["expert_blobs"]), 4)
        self.assertEqual({(b["layer"], b["expert"]) for b in result["expert_blobs"]},
                         {(0, 0), (0, 1), (1, 0), (1, 1)})
        self.assertEqual(result["model_sha256"], hashlib.sha256(self.experts_bin.read_bytes()).hexdigest())
        self.assertEqual(
            result["control_hash"],
            f"{packer.fnv1a64(packer._canonical_payload(result).encode()):016x}",
        )

        # The rendezvous assignment, pinned: fnv1a64("fs-uuid:expert-a") = 726ebfc136f551be sorts
        # ABOVE expert-b's 726ebec136f5500b, so expert-b owns (0,0), (0,1), (1,1) and expert-a (1,0).
        id_a = f"{packer.fnv1a64(b'fs-uuid:expert-a'):016x}"
        id_b = f"{packer.fnv1a64(b'fs-uuid:expert-b'):016x}"
        assignment = {(b["layer"], b["expert"]): b["root_id"] for b in result["expert_blobs"]}
        self.assertEqual(assignment[(0, 0)], id_b)
        self.assertEqual(assignment[(0, 1)], id_b)
        self.assertEqual(assignment[(1, 0)], id_a)
        self.assertEqual(assignment[(1, 1)], id_b)

        source = self.experts_bin.read_bytes()
        for root, owned_ids in ((self.root_a, id_a), (self.root_b, id_b)):
            files = list(root.iterdir())
            self.assertEqual(len(files), 1, f"root {root} must hold exactly one blob file")
            name = f"expert-multiroot-{result['model_sha256'][:16]}-{owned_ids}.bin"
            self.assertEqual(files[0].name, name)
            physical = files[0].read_bytes()
            owned = sorted((b for b in result["expert_blobs"] if b["root_id"] == owned_ids),
                           key=lambda b: b["byte_offset"])
            self.assertEqual(len(physical) % 4096, 0)
            self.assertEqual(len(physical), len(owned) * PADDED)
            for blob in owned:
                key = blob["layer"] * 2 + blob["expert"]
                expected = source[key * BLOB:(key + 1) * BLOB]
                start, end = blob["byte_offset"], blob["byte_offset"] + BLOB
                self.assertEqual(blob["byte_offset"] % 4096, 0)
                self.assertEqual(physical[start:end], expected)
                self.assertEqual(blob["sha256"], hashlib.sha256(expected).hexdigest())
                self.assertEqual(blob["byte_length"], BLOB)
            # the page padding after the final logical extent is zero
            self.assertEqual(physical[len(physical) - PADDED + BLOB:], bytes(PADDED - BLOB))

        written = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(written, result)
        packer.validate_manifest(written)

    def test_accepts_the_experts_bin_file_directly(self):
        self.write_experts()
        self.write_roots()
        via_dir = packer.pack(self.pack_dir, 2, 2, self.roots_json, self.manifest_path)
        other = self.base / "manifest2.json"
        via_file = packer.pack(self.experts_bin, 2, 2, self.roots_json, other)
        self.assertEqual(via_dir, via_file)

    def test_rejects_a_native_pack_directory(self):
        self.write_experts()
        self.write_roots()
        (self.pack_dir / "native_experts.txt").write_text("native", encoding="utf-8")
        with self.assertRaisesRegex(packer.PackError, "native \\(IQ\\) packs are not supported"):
            packer.pack(self.pack_dir, 2, 2, self.roots_json, self.manifest_path)
        self.assertFalse(self.manifest_path.exists())

    def test_rejects_a_wrong_sized_experts_bin(self):
        self.write_experts(2, 2)  # 4 blobs
        self.write_roots()
        with self.assertRaisesRegex(packer.PackError, "geometry needs"):
            packer.pack(self.pack_dir, 2, 3, self.roots_json, self.manifest_path)
        self.assertFalse(self.manifest_path.exists())
        for root in (self.root_a, self.root_b):
            self.assertEqual(list(root.iterdir()), [])

    def test_rejects_more_roots_than_blobs_before_writing_anything(self):
        self.write_experts(1, 1)  # one blob
        self.write_roots()
        with self.assertRaisesRegex(packer.PackError, "exceeds N"):
            packer.pack(self.pack_dir, 1, 1, self.roots_json, self.manifest_path)
        self.assertFalse(self.manifest_path.exists())
        for root in (self.root_a, self.root_b):
            self.assertEqual(list(root.iterdir()), [])

    def test_rejects_a_root_that_won_no_blob(self):
        # With these identities and a 1x2 geometry only the second root wins anything; the first
        # would own no blob, which the v1 validator refuses - so the packer refuses before writing.
        self.write_experts(1, 2)
        self.write_roots(identities=("fs-uuid:search-0", "fs-uuid:search-1"))
        with self.assertRaisesRegex(packer.PackError, "won no blob"):
            packer.pack(self.pack_dir, 1, 2, self.roots_json, self.manifest_path)
        self.assertFalse(self.manifest_path.exists())
        for root in (self.root_a, self.root_b):
            self.assertEqual(list(root.iterdir()), [])

    def test_rejects_insufficient_root_capacity_before_writing_anything(self):
        self.write_experts()
        self.write_roots(capacity=3 * PADDED - 1)  # root-a owns 3 padded blobs
        with self.assertRaisesRegex(packer.PackError, "is smaller than"):
            packer.pack(self.pack_dir, 2, 2, self.roots_json, self.manifest_path)
        self.assertFalse(self.manifest_path.exists())
        for root in (self.root_a, self.root_b):
            self.assertEqual(list(root.iterdir()), [])

    def test_rejects_duplicate_canonical_root_paths(self):
        self.write_experts()
        self.write_roots(paths=(self.root_a, self.root_a))
        with self.assertRaisesRegex(packer.PackError, "duplicate canonical root path"):
            packer.pack(self.pack_dir, 2, 2, self.roots_json, self.manifest_path)

    def test_rejects_a_relative_root_path(self):
        self.write_experts()
        self.write_roots()
        specs = json.loads(self.roots_json.read_text(encoding="utf-8"))
        specs["roots"][0]["path"] = "relative/dir"
        self.roots_json.write_text(json.dumps(specs), encoding="utf-8")
        with self.assertRaisesRegex(packer.PackError, "must be absolute"):
            packer.pack(self.pack_dir, 2, 2, self.roots_json, self.manifest_path)

    def test_main_cli_reports_success_and_failure(self):
        self.write_experts()
        self.write_roots()
        rc = packer.main(["--expert-pack", str(self.pack_dir), "--n-layers", "2",
                          "--experts-per-layer", "2", "--roots", str(self.roots_json),
                          "--manifest", str(self.manifest_path)])
        self.assertEqual(rc, 0)
        self.assertTrue(self.manifest_path.exists())
        rc = packer.main(["--expert-pack", str(self.pack_dir), "--n-layers", "9",
                          "--experts-per-layer", "9", "--roots", str(self.roots_json),
                          "--manifest", str(self.base / "nope.json")])
        self.assertEqual(rc, 2)
        self.assertFalse((self.base / "nope.json").exists())


class ValidateManifestCases(unittest.TestCase):
    """The v1 structural checks the packer mirrors from expert_multiroot_manifest.hpp."""

    def setUp(self):
        tmp = str(pathlib.Path(tempfile.gettempdir()) / "expert-validate")
        self.id_a = packer.fnv1a64(b"fs-uuid:v-a")
        self.id_b = packer.fnv1a64(b"fs-uuid:v-b")
        self.manifest = {
            "manifest_version": 1,
            "model_sha256": "a" * 64,
            "n_layers": 2,
            "experts_per_layer": 2,
            "roots": [
                {"root_id": f"{self.id_a:016x}", "identity": "fs-uuid:v-a", "path": tmp + "/a",
                 "capacity_bytes": 4 * PADDED},
                {"root_id": f"{self.id_b:016x}", "identity": "fs-uuid:v-b", "path": tmp + "/b",
                 "capacity_bytes": 4 * PADDED},
            ],
            "expert_blobs": [
                {"layer": 0, "expert": 0, "root_id": f"{self.id_a:016x}", "relative_path": "f-a.bin",
                 "byte_offset": 0, "byte_length": BLOB, "sha256": "a" * 64},
                {"layer": 0, "expert": 1, "root_id": f"{self.id_a:016x}", "relative_path": "f-a.bin",
                 "byte_offset": PADDED, "byte_length": BLOB, "sha256": "b" * 64},
                {"layer": 1, "expert": 0, "root_id": f"{self.id_b:016x}", "relative_path": "f-b.bin",
                 "byte_offset": 0, "byte_length": BLOB, "sha256": "c" * 64},
                {"layer": 1, "expert": 1, "root_id": f"{self.id_b:016x}", "relative_path": "f-b.bin",
                 "byte_offset": PADDED, "byte_length": BLOB, "sha256": "d" * 64},
            ],
        }

    def test_valid_manifest_passes(self):
        packer.validate_manifest(self.manifest)

    def reject(self, mutate, pattern):
        manifest = json.loads(json.dumps(self.manifest))
        mutate(manifest)
        with self.assertRaisesRegex(packer.PackError, pattern):
            packer.validate_manifest(manifest)

    def test_duplicate_expert_key(self):
        self.reject(lambda m: m["expert_blobs"][1].update(expert=0), "duplicate \\(layer, expert\\)")

    def test_wrong_blob_count(self):
        # With the right count and no duplicates the coverage is complete by construction (the same
        # structure the C++ validator has), so a popped blob is caught by the count check.
        self.reject(lambda m: m["expert_blobs"].pop(), "exactly one blob per \\(layer, expert\\) is required")

    def test_unaligned_offset(self):
        self.reject(lambda m: m["expert_blobs"][1].update(byte_offset=1), "aligned")

    def test_gap_in_a_file(self):
        self.reject(lambda m: m["expert_blobs"][1].update(byte_offset=2 * PADDED),
                    "overlap or contain gaps")

    def test_unknown_root(self):
        self.reject(lambda m: m["expert_blobs"][0].update(root_id="0" * 16), "unknown root")

    def test_capacity_too_small(self):
        self.reject(lambda m: m["roots"][0].update(capacity_bytes=PADDED - 1), "exceed root capacity")

    def test_wrong_blob_length(self):
        self.reject(lambda m: m["expert_blobs"][0].update(byte_length=BLOB - 1), "exactly BLOB")

    def test_no_roots(self):
        self.reject(lambda m: m.update(roots=[]), "1..64 roots")

    def test_bad_model_hash(self):
        self.reject(lambda m: m.update(model_sha256="z" * 64), "hexadecimal")

    def test_root_id_not_matching_identity(self):
        self.reject(lambda m: m["roots"][0].update(root_id="0" * 16), "FNV-1a-64")

    def test_unsafe_relative_path(self):
        self.reject(lambda m: m["expert_blobs"][0].update(relative_path="../x.bin"),
                    "safe relative path")

    def test_too_many_blobs(self):
        # The v1 limit is > 1000000 blobs (expert_multiroot_manifest.hpp); exactly 1M is allowed.
        self.reject(lambda m: m.update(n_layers=1001, experts_per_layer=1000), "1000000")


if __name__ == "__main__":
    unittest.main()
