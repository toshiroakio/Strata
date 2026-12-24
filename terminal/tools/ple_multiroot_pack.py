#!/usr/bin/env python3
"""Pack a GGUF PLE table into one contiguous, padded shard per storage root.

Usage:
  python terminal/tools/ple_multiroot_pack.py \
      --gguf /models/ple.gguf --roots roots.json --manifest /shared/ple-multiroot.json

roots.json:
  {"roots": [
    {"identity": "fs-uuid:...", "path": "/mnt/ple-a", "capacity_bytes": 50000000000},
    {"identity": "fs-uuid:...", "path": "/mnt/ple-b", "capacity_bytes": 50000000000}
  ]}

Roots are assigned in ascending FNV-1a-64 root_id order. The manifest is emitted in the
exact canonical field/order/escaping form consumed by ple_multiroot_manifest.hpp v1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import sys
import tempfile
from dataclasses import dataclass
from typing import BinaryIO

from gguf_reader import GGUFFile, TensorInfo  # same directory when run as a script

TENSOR_NAME = "per_layer_token_embd.weight"
PAGE_BYTES = 4096
MAX_ROOTS = 64
MAX_ROWS = (1 << 32)
MAX_U64 = (1 << 64) - 1
MAX_I64 = (1 << 63) - 1  # ling32::json::JVal stores integer values as signed int64
CHUNK_BYTES = 8 << 20

# Mirrors the format geometry in engine/src/kernels/ngram.cpp + ngram.hpp.
# For NVFP4/NGQ2 the GGUF's ne[0] is already the packed row byte count.
BLOCK_FORMATS: dict[str, int] = {
    "IQ4_NL": 18,
    "Q4_0": 18,
    "Q5_0": 22,
    "Q5_1": 24,
    "Q8_0": 34,
}


class PackError(ValueError):
    pass


@dataclass(frozen=True)
class RootSpec:
    identity: str
    path: pathlib.Path
    capacity_bytes: int
    root_id: int


def fnv1a64(data: bytes) -> int:
    value = 14695981039346656037
    for byte in data:
        value ^= byte
        value = (value * 1099511628211) & MAX_U64
    return value


def _json_string(value: str) -> str:
    # C++ detail::quote() emits UTF-8 directly and escapes only JSON-required bytes.
    # json.dumps(..., ensure_ascii=False) has the same spelling for valid Unicode.
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise PackError(f"string contains invalid Unicode surrogate: {exc}") from None
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _canonical_payload(manifest: dict) -> str:
    """Replicate detail::payload() byte-for-byte; don't use generic key sorting."""
    roots = sorted(manifest["roots"], key=lambda item: int(item["root_id"], 16))
    shards = sorted(manifest["shards"], key=lambda item: item["first_row"])
    experts = sorted(manifest["expert_placements"], key=lambda item: (item["layer"], item["expert"]))

    out = (
        '{"manifest_version":' + str(manifest["manifest_version"])
        + ',"model_sha256":' + _json_string(manifest["model_sha256"])
        + ',"tensor_name":' + _json_string(manifest["tensor_name"])
        + ',"row_bytes":' + str(manifest["row_bytes"])
        + ',"total_rows":' + str(manifest["total_rows"])
        + ',"roots":['
    )
    for i, root in enumerate(roots):
        if i:
            out += ","
        out += (
            '{"root_id":' + _json_string(root["root_id"])
            + ',"identity":' + _json_string(root["identity"])
            + ',"path":' + _json_string(root["path"])
            + ',"capacity_bytes":' + str(root["capacity_bytes"]) + "}"
        )
    out += '],"shards":['
    for i, shard in enumerate(shards):
        if i:
            out += ","
        out += (
            '{"root_id":' + _json_string(shard["root_id"])
            + ',"relative_path":' + _json_string(shard["relative_path"])
            + ',"first_row":' + str(shard["first_row"])
            + ',"row_count":' + str(shard["row_count"])
            + ',"byte_offset":' + str(shard["byte_offset"])
            + ',"byte_length":' + str(shard["byte_length"])
            + ',"sha256":' + _json_string(shard["sha256"]) + "}"
        )
    out += '],"expert_placements":['
    for i, expert in enumerate(experts):
        if i:
            out += ","
        out += (
            '{"layer":' + str(expert["layer"])
            + ',"expert":' + str(expert["expert"])
            + ',"root_id":' + _json_string(expert["root_id"]) + "}"
        )
    out += "]}"
    return out


def canonical_manifest_json(manifest: dict) -> str:
    payload = _canonical_payload(manifest)
    control_hash = f"{fnv1a64(payload.encode('utf-8')):016x}"
    return payload[:-1] + ',"control_hash":' + _json_string(control_hash) + "}"


def validate_manifest(manifest: dict) -> None:
    """Mirror the v1 structural checks before writing; C++ remains the runtime authority."""
    if manifest.get("manifest_version") != 1:
        raise PackError("manifest_version must be 1")
    if not re.fullmatch(r"[0-9a-f]{64}", manifest.get("model_sha256", "")):
        raise PackError("model_sha256 must be 64 lowercase hexadecimal characters")
    if manifest.get("tensor_name") != TENSOR_NAME:
        raise PackError("unexpected tensor_name")
    row_bytes = manifest.get("row_bytes")
    total_rows = manifest.get("total_rows")
    if type(row_bytes) is not int or not 1 <= row_bytes <= PAGE_BYTES:
        raise PackError("row_bytes must be 1..4096")
    if type(total_rows) is not int or not 1 <= total_rows <= MAX_ROWS:
        raise PackError("total_rows is outside the PleReader row-index range")
    roots = manifest.get("roots")
    shards = manifest.get("shards")
    experts = manifest.get("expert_placements")
    if not isinstance(roots, list) or not 1 <= len(roots) <= MAX_ROOTS:
        raise PackError("version 1 requires 1..64 roots")
    if not isinstance(shards, list) or len(shards) != len(roots):
        raise PackError("version 1 requires exactly one shard per root")
    if not isinstance(experts, list):
        raise PackError("expert_placements must be present as an array")

    root_ids: set[int] = set()
    root_by_id: dict[int, dict] = {}
    for root in roots:
        try:
            root_id = int(root["root_id"], 16)
        except (KeyError, TypeError, ValueError):
            raise PackError("invalid root_id") from None
        if not re.fullmatch(r"[0-9a-f]{16}", root["root_id"]):
            raise PackError("root_id must be 16 lowercase hex characters")
        if not root.get("identity") or len(root["identity"].encode("utf-8")) > 4096:
            raise PackError("root identity must contain 1..4096 UTF-8 bytes")
        if root_id == 0 or root_id != fnv1a64(root["identity"].encode("utf-8")):
            raise PackError("root_id does not match FNV-1a-64(identity)")
        if root_id in root_ids:
            raise PackError("duplicate root ID")
        root_ids.add(root_id)
        root_by_id[root_id] = root
        if not pathlib.PurePath(root["path"]).is_absolute():
            raise PackError("root path must be absolute")
        if type(root.get("capacity_bytes")) is not int or not 1 <= root["capacity_bytes"] <= MAX_I64:
            raise PackError("root capacity_bytes must be in 1..INT64_MAX for the v1 JSON parser")

    used_roots: set[int] = set()
    next_row = 0
    for shard in sorted(shards, key=lambda item: item["first_row"]):
        root_id = int(shard["root_id"], 16)
        if root_id not in root_ids:
            raise PackError("shard references an unknown root")
        if root_id in used_roots:
            raise PackError("version 1 permits one shard per root")
        used_roots.add(root_id)
        relative = pathlib.PurePosixPath(shard["relative_path"])
        if (not shard["relative_path"] or relative.is_absolute()
                or ".." in relative.parts or "." in relative.parts
                or "\\" in shard["relative_path"] or re.match(r"^[A-Za-z]:", shard["relative_path"])):
            raise PackError("shard path must be a safe relative path")
        if type(shard["row_count"]) is not int or shard["row_count"] <= 0 or shard["first_row"] != next_row:
            raise PackError("row ranges must be nonempty, contiguous, and non-overlapping")
        if shard["row_count"] > MAX_U64 // row_bytes:
            raise PackError("shard byte length overflows")
        byte_length = shard["row_count"] * row_bytes
        if shard["byte_length"] != byte_length:
            raise PackError("byte_length must equal row_count * row_bytes")
        if shard["byte_offset"] < 0 or shard["byte_offset"] % PAGE_BYTES:
            raise PackError("byte_offset must be 4096-byte aligned")
        if shard["byte_offset"] > MAX_U64 - byte_length:
            raise PackError("byte extent overflows")
        if not re.fullmatch(r"[0-9a-f]{64}", shard["sha256"]):
            raise PackError("shard sha256 must be 64 lowercase hexadecimal characters")
        if shard["byte_offset"] + byte_length > root_by_id[root_id]["capacity_bytes"]:
            raise PackError("shard extent exceeds root capacity")
        next_row += shard["row_count"]
    if next_row != total_rows or used_roots != root_ids:
        raise PackError("shards do not cover the full table exactly once")

    for expert in experts:
        if int(expert["root_id"], 16) not in root_ids:
            raise PackError("expert placement references an unknown root")

    # The control hash is validated again after canonicalization, matching parse().
    serialized = canonical_manifest_json(manifest)
    parsed = json.loads(serialized)
    if parsed["control_hash"] != f"{fnv1a64(_canonical_payload(parsed).encode('utf-8')):016x}":
        raise PackError("control_hash mismatch")


def _read_roots(path: pathlib.Path) -> list[RootSpec]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise PackError(f"cannot read roots file {path}: {exc}") from None
    items = raw.get("roots") if isinstance(raw, dict) else raw
    if not isinstance(items, list):
        raise PackError("roots file must be a JSON array or an object with a 'roots' array")
    if not 1 <= len(items) <= MAX_ROOTS:
        raise PackError("choose between 1 and 64 roots")

    seen: set[int] = set()
    seen_paths: set[pathlib.Path] = set()
    roots: list[RootSpec] = []
    for i, item in enumerate(items):
        if not isinstance(item, dict):
            raise PackError(f"roots[{i}] must be an object")
        identity = item.get("identity")
        raw_path = item.get("path")
        capacity = item.get("capacity_bytes")
        if not isinstance(identity, str) or not identity:
            raise PackError(f"roots[{i}].identity must be a nonempty string")
        try:
            identity_bytes = identity.encode("utf-8")
        except UnicodeEncodeError:
            raise PackError(f"roots[{i}].identity is not valid UTF-8") from None
        if len(identity_bytes) > 4096:
            raise PackError(f"roots[{i}].identity exceeds 4096 UTF-8 bytes")
        if not isinstance(raw_path, str) or not raw_path:
            raise PackError(f"roots[{i}].path must be a nonempty absolute path")
        path_obj = pathlib.Path(raw_path)
        if not path_obj.is_absolute():
            raise PackError(f"roots[{i}].path must be absolute: {raw_path}")
        try:
            resolved = path_obj.resolve(strict=True)
        except OSError as exc:
            raise PackError(f"cannot resolve roots[{i}].path: {exc}") from None
        if not resolved.is_dir():
            raise PackError(f"roots[{i}].path is not a directory: {resolved}")
        if type(capacity) is not int or not 1 <= capacity <= MAX_I64:
            raise PackError(f"roots[{i}].capacity_bytes must be an integer in 1..INT64_MAX")
        if resolved in seen_paths:
            raise PackError(f"duplicate canonical root path: {resolved}")
        seen_paths.add(resolved)
        root_id = fnv1a64(identity_bytes)
        if root_id == 0:
            raise PackError(f"roots[{i}] identity hashes to reserved root_id 0")
        if root_id in seen:
            raise PackError(f"duplicate root identity/hash: {identity}")
        seen.add(root_id)
        roots.append(RootSpec(identity, resolved, capacity, root_id))
    return sorted(roots, key=lambda root: root.root_id)


def _derive_row_bytes(gguf: GGUFFile, tensor: TensorInfo) -> int:
    if len(tensor.shape) != 2 or tensor.shape[0] <= 0 or tensor.shape[1] <= 0:
        raise PackError(f"{TENSOR_NAME} must be a nonempty 2-D tensor")
    ne0, rows = tensor.shape
    marker = gguf.metadata.get("strata.ple.format")

    if tensor.type_name == "I8":
        if marker == "f8_e4m3":
            if ne0 not in (128, 160):
                raise PackError(f"F8_E4M3 PLE ne[0] must be 128 or 160, got {ne0}")
            scale = gguf.metadata.get("strata.ple.scale")
            if not isinstance(scale, (int, float)) or isinstance(scale, bool) or scale <= 0:
                raise PackError("F8_E4M3 PLE requires a positive strata.ple.scale")
            return ne0
        if marker == "nvfp4x16":
            allowed = {128 // 2 + 128 // 16: 128, 160 // 2 + 160 // 16: 160}
            if ne0 not in allowed:
                raise PackError(f"NVFP4 PLE row_bytes must be one of {sorted(allowed)}, got {ne0}")
            scale = gguf.metadata.get("strata.ple.scale")
            if not isinstance(scale, (int, float)) or isinstance(scale, bool) or scale <= 0:
                raise PackError("NVFP4 PLE requires a positive strata.ple.scale")
            return ne0
        if marker == "ngq2":
            allowed = {128 // 4 + 2: 128, 160 // 4 + 2: 160}
            if ne0 not in allowed:
                raise PackError(f"NGQ2 PLE row_bytes must be one of {sorted(allowed)}, got {ne0}")
            return ne0
        raise PackError("I8 PLE table requires strata.ple.format = f8_e4m3, nvfp4x16, or ngq2")

    if tensor.type_name == "BF16":
        if ne0 not in (128, 160):
            raise PackError(f"BF16 PLE ne[0] must be 128 or 160, got {ne0}")
        return ne0 * 2
    block_bytes = BLOCK_FORMATS.get(tensor.type_name)
    if block_bytes is not None:
        if ne0 not in (128, 160) or ne0 % 32:
            raise PackError(f"{tensor.type_name} PLE ne[0] must be 128 or 160, got {ne0}")
        return (ne0 // 32) * block_bytes
    raise PackError(f"unsupported PLE GGUF type {tensor.type_name!r}")


def _hash_file(fh: BinaryIO) -> str:
    digest = hashlib.sha256()
    fh.seek(0)
    while True:
        block = fh.read(CHUNK_BYTES)
        if not block:
            break
        digest.update(block)
    return digest.hexdigest()


def _write_shard(source: BinaryIO, source_offset: int, byte_length: int,
                 final_path: pathlib.Path) -> str:
    final_path.parent.mkdir(parents=True, exist_ok=True)
    # The packer writes beside the final shard and atomically renames after the checksum is complete.
    fd, temp_name = tempfile.mkstemp(prefix=final_path.name + ".", suffix=".part", dir=final_path.parent)
    temp_path = pathlib.Path(temp_name)
    digest = hashlib.sha256()
    try:
        with os.fdopen(fd, "wb") as out:
            source.seek(source_offset)
            remaining = byte_length
            while remaining:
                chunk = source.read(min(CHUNK_BYTES, remaining))
                if not chunk:
                    raise PackError(f"short read from GGUF at source offset {source_offset + byte_length - remaining}")
                out.write(chunk)
                digest.update(chunk)
                remaining -= len(chunk)
            padded_length = ((byte_length + PAGE_BYTES - 1) // PAGE_BYTES) * PAGE_BYTES
            padding = padded_length - byte_length
            if padding:
                zeros = bytes(min(CHUNK_BYTES, padding))
                while padding:
                    take = min(len(zeros), padding)
                    out.write(zeros[:take])
                    padding -= take
            out.flush()
            os.fsync(out.fileno())
        expected_size = ((byte_length + PAGE_BYTES - 1) // PAGE_BYTES) * PAGE_BYTES
        if temp_path.stat().st_size != expected_size:
            raise PackError(f"internal shard size mismatch for {final_path}")
        os.replace(temp_path, final_path)
        return digest.hexdigest()
    finally:
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass


def _atomic_write(path: pathlib.Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".part", dir=path.parent)
    temp = pathlib.Path(name)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp, path)
    finally:
        try:
            temp.unlink()
        except FileNotFoundError:
            pass


def pack(gguf_path: pathlib.Path, roots_path: pathlib.Path, manifest_path: pathlib.Path) -> dict:
    gguf_path = gguf_path.resolve(strict=True)
    if not gguf_path.is_file():
        raise PackError(f"GGUF input is not a regular file: {gguf_path}")
    stat_before = gguf_path.stat()
    try:
        gguf = GGUFFile(gguf_path)
    except (OSError, ValueError) as exc:
        raise PackError(f"cannot parse GGUF header: {exc}") from None
    matches = [tensor for tensor in gguf.tensors if tensor.name == TENSOR_NAME]
    if len(matches) != 1:
        raise PackError(f"expected exactly one {TENSOR_NAME}, found {len(matches)}")
    tensor = matches[0]
    row_bytes = _derive_row_bytes(gguf, tensor)
    total_rows = tensor.shape[1]
    if total_rows > MAX_ROWS:
        raise PackError(f"total_rows {total_rows} exceeds the PleReader row-index range")
    byte_length = total_rows * row_bytes
    if byte_length > MAX_U64:
        raise PackError("PLE table byte length overflows uint64")
    source_offset = gguf.data_start + tensor.offset
    if source_offset < gguf.data_start or source_offset + byte_length > stat_before.st_size:
        raise PackError("PLE tensor extent falls outside the GGUF file")
    if tensor.expected_bytes() != byte_length:
        raise PackError(
            f"GGUF tensor byte geometry mismatch: expected_bytes={tensor.expected_bytes()}, "
            f"PLE geometry={byte_length} ({total_rows} rows x {row_bytes} bytes)"
        )

    roots = _read_roots(roots_path.resolve(strict=True))
    if len(roots) > total_rows:
        raise PackError(f"K={len(roots)} roots exceeds N={total_rows}; every shard must contain at least one row")

    # The table source and its whole-file identity are fixed before any output is published.
    assignments = []
    for i, root in enumerate(roots):
        first_row = (i * total_rows) // len(roots)
        end_row = ((i + 1) * total_rows) // len(roots)
        row_count = end_row - first_row
        logical_length = row_count * row_bytes
        padded_length = ((logical_length + PAGE_BYTES - 1) // PAGE_BYTES) * PAGE_BYTES
        if padded_length > root.capacity_bytes:
            raise PackError(
                f"root {root.identity!r} capacity_bytes={root.capacity_bytes} is smaller than "
                f"the padded shard size {padded_length}"
            )
        assignments.append((root, first_row, row_count, logical_length))

    with gguf_path.open("rb") as source:
        initial = os.fstat(source.fileno())
        if (initial.st_size, initial.st_mtime_ns) != (stat_before.st_size, stat_before.st_mtime_ns):
            raise PackError("GGUF changed while its header was being parsed")
        model_sha256 = _hash_file(source)
        current = os.fstat(source.fileno())
        if (current.st_size, current.st_mtime_ns) != (initial.st_size, initial.st_mtime_ns):
            raise PackError("GGUF changed while its model_sha256 was computed")

        shards: list[dict] = []
        for root, first_row, row_count, logical_length in assignments:
            relative_path = f"ple-multiroot-{model_sha256[:16]}-{root.root_id:016x}.bin"
            final_path = root.path / relative_path
            # Refuse a pre-existing directory or symlinked destination outside the declared root.
            if final_path.exists() and not final_path.is_file():
                raise PackError(f"shard destination is not a regular file: {final_path}")
            if final_path.parent.resolve(strict=True) != root.path:
                raise PackError(f"shard destination escapes root directory: {final_path}")
            digest = _write_shard(source, source_offset + first_row * row_bytes, logical_length, final_path)
            shards.append({
                "root_id": f"{root.root_id:016x}",
                "relative_path": relative_path,
                "first_row": first_row,
                "row_count": row_count,
                "byte_offset": 0,
                "byte_length": logical_length,
                "sha256": digest,
            })
        after_copy = os.fstat(source.fileno())
        if (after_copy.st_size, after_copy.st_mtime_ns) != (initial.st_size, initial.st_mtime_ns):
            raise PackError("GGUF changed while shard data was being copied")

    manifest = {
        "manifest_version": 1,
        "model_sha256": model_sha256,
        "tensor_name": TENSOR_NAME,
        "row_bytes": row_bytes,
        "total_rows": total_rows,
        "roots": [{
            "root_id": f"{root.root_id:016x}",
            "identity": root.identity,
            "path": str(root.path),
            "capacity_bytes": root.capacity_bytes,
        } for root in roots],
        "shards": shards,
        "expert_placements": [],
    }
    validate_manifest(manifest)
    serialized = canonical_manifest_json(manifest)
    # Round-trip JSON and re-check the checksum after encoding, before publication.
    decoded = json.loads(serialized)
    if decoded != {**manifest, "control_hash": f"{fnv1a64(_canonical_payload(manifest).encode('utf-8')):016x}"}:
        raise PackError("manifest JSON round-trip differs from the canonical object")
    _atomic_write(manifest_path, (serialized + "\n").encode("utf-8"))
    return decoded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--gguf", required=True, type=pathlib.Path, help="source GGUF v3 containing the PLE tensor")
    parser.add_argument("--roots", required=True, type=pathlib.Path, help="JSON file describing 1..64 storage roots")
    parser.add_argument("--manifest", required=True, type=pathlib.Path, help="output v1 manifest JSON path")
    args = parser.parse_args(argv)
    try:
        manifest = pack(args.gguf, args.roots, args.manifest)
    except (PackError, OSError) as exc:
        print(f"ple_multiroot_pack: error: {exc}", file=sys.stderr)
        return 2
    print(
        f"wrote {args.manifest}: rows={manifest['total_rows']} row_bytes={manifest['row_bytes']} "
        f"roots={len(manifest['roots'])} control_hash={manifest['control_hash']}"
    )
    for shard in manifest["shards"]:
        print(
            f"  root={shard['root_id']} rows=[{shard['first_row']}, "
            f"{shard['first_row'] + shard['row_count']}) bytes={shard['byte_length']} "
            f"sha256={shard['sha256']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
