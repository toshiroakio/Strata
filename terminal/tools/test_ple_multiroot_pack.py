from __future__ import annotations

import hashlib
import json
import os
import pathlib
import struct
import sys
import tempfile
import unittest

TOOLS = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import ple_multiroot_pack as packer  # noqa: E402


def gguf_string(value: str) -> bytes:
    raw = value.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def make_gguf(path: pathlib.Path, *, tensor_type: str, rows: int) -> tuple[int, bytes]:
    type_ids = {"Q8_0": 8, "BF16": 30}
    row_bytes = {"Q8_0": 170, "BF16": 320}[tensor_type]
    header = bytearray(b"GGUF" + struct.pack("<IQQ", 3, 1, 0))
    header += gguf_string(packer.TENSOR_NAME)
    header += struct.pack("<IQQIQ", 2, 160, rows, type_ids[tensor_type], 0)
    data_start = (len(header) + 31) // 32 * 32
    header += bytes(data_start - len(header))
    table = bytes((i * 37 + 11) & 0xFF for i in range(rows * row_bytes))
    path.write_bytes(bytes(header) + table)
    return data_start, table


_FIXTURE_PATH = "C:/ple-root" if os.name == "nt" else "/tmp/ple-root"
_FIXTURE_HASH = "e54700b7ed8b62a5" if os.name == "nt" else "b35e845ab0099826"
PYTHON_MANIFEST_FIXTURE = (
    '{"manifest_version":1,"model_sha256":"' + "a" * 64
    + '","tensor_name":"per_layer_token_embd.weight","row_bytes":170,"total_rows":1,'
    + '"roots":[{"root_id":"6d405bc14f199923","identity":"fs-uuid:test-root",'
    + '"path":"' + _FIXTURE_PATH + '","capacity_bytes":4096}],'
    + '"shards":[{"root_id":"6d405bc14f199923","relative_path":"ple-shard.bin",'
    + '"first_row":0,"row_count":1,"byte_offset":0,"byte_length":170,"sha256":"'
    + "b" * 64 + '"}],"expert_placements":[],"control_hash":"' + _FIXTURE_HASH + '"}'
)


class FnvAndManifest(unittest.TestCase):
    def test_fnv1a64_matches_known_vector(self):
        self.assertEqual(packer.fnv1a64(b"hello"), 0xA430D84680AABD0B)

    def test_canonical_json_has_cpp_field_order_and_hash(self):
        identity = "fs-uuid:test-root"
        root_id = packer.fnv1a64(identity.encode())
        manifest = {
            "manifest_version": 1,
            "model_sha256": "a" * 64,
            "tensor_name": packer.TENSOR_NAME,
            "row_bytes": 170,
            "total_rows": 1,
            "roots": [{
                "root_id": f"{root_id:016x}",
                "identity": identity,
                "path": _FIXTURE_PATH,
                "capacity_bytes": 4096,
            }],
            "shards": [{
                "root_id": f"{root_id:016x}",
                "relative_path": "ple-shard.bin",
                "first_row": 0,
                "row_count": 1,
                "byte_offset": 0,
                "byte_length": 170,
                "sha256": "b" * 64,
            }],
            "expert_placements": [],
        }
        packer.validate_manifest(manifest)
        raw = packer.canonical_manifest_json(manifest)
        decoded = json.loads(raw)
        self.assertEqual(
            decoded["control_hash"],
            f"{packer.fnv1a64(packer._canonical_payload(decoded).encode()):016x}",
        )
        self.assertTrue(raw.startswith('{"manifest_version":1,"model_sha256":'))
        self.assertIn('"expert_placements":[],"control_hash":', raw)
        self.assertEqual(raw, PYTHON_MANIFEST_FIXTURE)


class PackerIntegration(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = pathlib.Path(self.temp.name)
        self.gguf = self.base / "ple.gguf"
        self.roots = [self.base / f"root-{i}" for i in range(3)]
        for root in self.roots:
            root.mkdir()
        self.roots_json = self.base / "roots.json"
        self.manifest_path = self.base / "manifest.json"

    def tearDown(self):
        self.temp.cleanup()

    def write_roots(self, capacity=8192):
        specs = [
            {"identity": f"fs-uuid:test-{i}", "path": str(root), "capacity_bytes": capacity}
            for i, root in enumerate(self.roots)
        ]
        self.roots_json.write_text(json.dumps({"roots": specs}), encoding="utf-8")

    def test_q8_0_balanced_contiguous_ranges_and_logical_hashes(self):
        _, table = make_gguf(self.gguf, tensor_type="Q8_0", rows=7)
        self.write_roots()
        result = packer.pack(self.gguf, self.roots_json, self.manifest_path)
        self.assertEqual(result["row_bytes"], 170)
        self.assertEqual(result["total_rows"], 7)
        shards = sorted(result["shards"], key=lambda s: s["first_row"])
        self.assertEqual(
            [(s["first_row"], s["row_count"]) for s in shards],
            [(0, 2), (2, 2), (4, 3)],
        )
        self.assertEqual(sum(s["row_count"] for s in shards), 7)
        self.assertEqual(result["model_sha256"], hashlib.sha256(self.gguf.read_bytes()).hexdigest())
        self.assertEqual(
            result["control_hash"],
            f"{packer.fnv1a64(packer._canonical_payload(result).encode()):016x}",
        )

        for shard in shards:
            root = next(r for r in result["roots"] if r["root_id"] == shard["root_id"])
            path = pathlib.Path(root["path"]) / shard["relative_path"]
            physical = path.read_bytes()
            logical_length = shard["row_count"] * 170
            expected = table[
                shard["first_row"] * 170:(shard["first_row"] + shard["row_count"]) * 170
            ]
            self.assertEqual(physical[:logical_length], expected)
            self.assertEqual(shard["sha256"], hashlib.sha256(expected).hexdigest())
            self.assertEqual(len(physical) % 4096, 0)
            self.assertEqual(physical[logical_length:], bytes(len(physical) - logical_length))
            self.assertEqual(shard["byte_offset"] % 4096, 0)
            self.assertEqual(shard["byte_length"], logical_length)

        written = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(written, result)
        packer.validate_manifest(written)

    def test_bf16_row_width_is_320_not_inferred_from_gguf_shape_only(self):
        make_gguf(self.gguf, tensor_type="BF16", rows=5)
        self.write_roots()
        result = packer.pack(self.gguf, self.roots_json, self.manifest_path)
        self.assertEqual(result["row_bytes"], 320)
        self.assertEqual([s["row_count"] for s in result["shards"]], [1, 2, 2])

    def test_rejects_more_roots_than_rows_before_writing_shards(self):
        make_gguf(self.gguf, tensor_type="Q8_0", rows=2)
        self.write_roots()
        with self.assertRaisesRegex(packer.PackError, "exceeds N"):
            packer.pack(self.gguf, self.roots_json, self.manifest_path)
        self.assertFalse(self.manifest_path.exists())
        for root in self.roots:
            self.assertEqual(list(root.iterdir()), [])

    def test_rejects_duplicate_physical_root_paths(self):
        make_gguf(self.gguf, tensor_type="Q8_0", rows=7)
        specs = [
            {"identity": f"fs-uuid:duplicate-{i}", "path": str(self.roots[0]), "capacity_bytes": 8192}
            for i in range(2)
        ]
        self.roots_json.write_text(json.dumps({"roots": specs}), encoding="utf-8")
        with self.assertRaisesRegex(packer.PackError, "duplicate canonical root path"):
            packer.pack(self.gguf, self.roots_json, self.manifest_path)

    def test_rejects_insufficient_root_capacity_before_writing_any_shard(self):
        make_gguf(self.gguf, tensor_type="Q8_0", rows=7)
        self.write_roots(capacity=4095)
        with self.assertRaisesRegex(packer.PackError, "padded shard size"):
            packer.pack(self.gguf, self.roots_json, self.manifest_path)
        for root in self.roots:
            self.assertEqual(list(root.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
