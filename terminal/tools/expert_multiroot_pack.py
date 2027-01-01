#!/usr/bin/env python3
"""Pack a canonical experts.bin into the independent expert multi-root manifest (Stage B).

Usage:
  python terminal/tools/expert_multiroot_pack.py \
      --expert-pack /models/q2_0 --n-layers 61 --experts-per-layer 512 \
      --roots roots.json --manifest /shared/expert-multiroot.json

--expert-pack names either the pack directory (its experts.bin is used) or the experts.bin file
itself.  roots.json:
  {"roots": [
    {"identity": "fs-uuid:...", "path": "/mnt/experts-a", "capacity_bytes": 50000000000},
    {"identity": "fs-uuid:...", "path": "/mnt/experts-b", "capacity_bytes": 50000000000}
  ]}

INPUT ASSUMPTION (fixed before packing, mirrored by the runtime store in
engine/src/core/expert_multiroot_source.cpp): the input is the CANONICAL (Q2_0) expert pack
FileExpertSource maps - experts.bin, row-major over (layer, expert), one blob of
BLOB = 3 * (H * FF * BB / QK) = 1,382,400 bytes each (engine/include/strata/kernels/cpu/expert.hpp:
H = n_embd = 2560, FF = n_ff = 640, BB = 18, QK = 64).  Blob (l, e) therefore sits at
(l * experts_per_layer + e) * BLOB.  The file must be exactly n_layers * experts_per_layer * BLOB
bytes; native (IQ) packs - a directory carrying native_experts.txt, or any other size - are refused
here, and the runtime store refuses them again at open (it serves canonical layouts only).

Experts are assigned to roots with the same rendezvous hash the engine's placement planner uses
(engine/include/strata/core/fixed_root_placement.hpp: root_for_expert over kExpertDomain), roots
taken in ascending root_id order.  Each root's blobs are written into ONE padded file (4096-byte
aligned extents, contiguous from 0, the manifest v1 rule), SHA-256 taken over the logical bytes
only.  model_sha256 is the SHA-256 of the whole input experts.bin - identity checking happens here,
at pack time; the runtime open re-checks only root paths and (opt-in) blob hashes.

The manifest is emitted in the exact canonical field/order/escaping form consumed by
engine/include/strata/core/expert_multiroot_manifest.hpp v1 (byte-for-byte identical to its
serialize()).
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

PAGE_BYTES = 4096
MAX_ROOTS = 64
MAX_U64 = (1 << 64) - 1
MAX_I64 = (1 << 63) - 1  # ling32::json::JVal stores integer values as signed int64
CHUNK_BYTES = 8 << 20
MAX_BLOBS = 1_000_000  # the v1 validator refuses more (layer, expert) blobs than this

# engine/include/strata/kernels/cpu/expert.hpp: BLOB = 3 * (H * FF * BB / QK) for the compiled
# geometry (H = n_embd = 2560, FF = n_ff = 640, BB = 18, QK = 64).  The packer refuses anything
# else, so this constant is the whole layout contract.
BLOB_BYTES = 3 * (2560 * 640 * 18 // 64)  # 1,382,400

# fixed_root_placement.hpp: the expert placement domain and its rendezvous mix.
K_EXPERT_DOMAIN = 0x504C455F45585054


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


def mix64(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & MAX_U64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MAX_U64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MAX_U64
    return value ^ (value >> 31)


def choose_root(key: int, root_ids: list[int], domain: int) -> int:
    """Mirror fixed_root_placement.hpp choose_root(): highest score wins, ties go to the first
    root in the (ascending root_id) array order."""
    best_index = 0
    best_score = 0
    for i, root_id in enumerate(root_ids):
        score = mix64(key ^ mix64(root_id) ^ domain)
        if i == 0 or score > best_score:
            best_index = i
            best_score = score
    return best_index


def root_index_for_expert(layer: int, expert: int, root_ids: list[int]) -> int:
    """Mirror fixed_root_placement.hpp root_for_expert(): key = (layer << 32) | expert."""
    key = ((layer << 32) | expert) & MAX_U64
    return choose_root(key, root_ids, K_EXPERT_DOMAIN)


def _json_string(value: str) -> str:
    # C++ detail::quote() emits UTF-8 directly and escapes only JSON-required bytes.
    # json.dumps(..., ensure_ascii=False) has the same spelling for valid Unicode.
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise PackError(f"string contains invalid Unicode surrogate: {exc}") from None
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _canonical_payload(manifest: dict) -> str:
    """Replicate expert_multiroot_manifest.hpp detail::payload() byte-for-byte; don't use generic
    key sorting."""
    roots = sorted(manifest["roots"], key=lambda item: int(item["root_id"], 16))
    blobs = sorted(manifest["expert_blobs"], key=lambda item: (item["layer"], item["expert"]))

    out = (
        '{"manifest_version":' + str(manifest["manifest_version"])
        + ',"model_sha256":' + _json_string(manifest["model_sha256"])
        + ',"n_layers":' + str(manifest["n_layers"])
        + ',"experts_per_layer":' + str(manifest["experts_per_layer"])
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
    out += '],"expert_blobs":['
    for i, blob in enumerate(blobs):
        if i:
            out += ","
        out += (
            '{"layer":' + str(blob["layer"])
            + ',"expert":' + str(blob["expert"])
            + ',"root_id":' + _json_string(blob["root_id"])
            + ',"relative_path":' + _json_string(blob["relative_path"])
            + ',"byte_offset":' + str(blob["byte_offset"])
            + ',"byte_length":' + str(blob["byte_length"])
            + ',"sha256":' + _json_string(blob["sha256"]) + "}"
        )
    out += "]}"
    return out


def canonical_manifest_json(manifest: dict) -> str:
    payload = _canonical_payload(manifest)
    control_hash = f"{fnv1a64(payload.encode('utf-8')):016x}"
    return payload[:-1] + ',"control_hash":' + _json_string(control_hash) + "}"


def _safe_relative(relative_path: str) -> None:
    relative = pathlib.PurePosixPath(relative_path)
    if (not relative_path or relative.is_absolute()
            or ".." in relative.parts or "." in relative.parts
            or "\\" in relative_path or re.match(r"^[A-Za-z]:", relative_path)):
        raise PackError("blob path must be a safe relative path")


def validate_manifest(manifest: dict) -> None:
    """Mirror the v1 structural checks (expert_multiroot_manifest.hpp validate_fields) plus the
    packer's own invariant that every blob is exactly BLOB_BYTES; C++ remains the runtime authority."""
    if manifest.get("manifest_version") != 1:
        raise PackError("manifest_version must be 1")
    if not re.fullmatch(r"[0-9a-f]{64}", manifest.get("model_sha256", "")):
        raise PackError("model_sha256 must be 64 lowercase hexadecimal characters")
    n_layers = manifest.get("n_layers")
    experts_per_layer = manifest.get("experts_per_layer")
    if type(n_layers) is not int or n_layers < 1 or type(experts_per_layer) is not int or experts_per_layer < 1:
        raise PackError("n_layers and experts_per_layer must be positive integers")
    if n_layers * experts_per_layer > MAX_BLOBS:
        raise PackError("exactly one blob per (layer, expert) is required: more than 1000000 blobs")

    roots = manifest.get("roots")
    blobs = manifest.get("expert_blobs")
    if not isinstance(roots, list) or not 1 <= len(roots) <= MAX_ROOTS:
        raise PackError("version 1 requires 1..64 roots")
    if not isinstance(blobs, list) or len(blobs) != n_layers * experts_per_layer:
        raise PackError("exactly one blob per (layer, expert) is required")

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

    covered: set[tuple[int, int]] = set()
    used_roots: set[int] = set()
    per_root_bytes: dict[int, int] = {root_id: 0 for root_id in root_ids}
    for blob in blobs:
        layer, expert = blob["layer"], blob["expert"]
        if type(layer) is not int or type(expert) is not int or layer < 0 or expert < 0:
            raise PackError("layer and expert must be non-negative integers")
        if layer >= n_layers or expert >= experts_per_layer:
            raise PackError("(layer, expert) is outside the declared geometry")
        if (layer, expert) in covered:
            raise PackError("duplicate (layer, expert) blob")
        covered.add((layer, expert))
        root_id = int(blob["root_id"], 16)
        if root_id not in root_ids:
            raise PackError("blob references an unknown root")
        used_roots.add(root_id)
        _safe_relative(blob["relative_path"])
        if type(blob["byte_offset"]) is not int or blob["byte_offset"] < 0 or blob["byte_offset"] % PAGE_BYTES:
            raise PackError("byte_offset must be 4096-byte aligned")
        if blob["byte_length"] != BLOB_BYTES:
            raise PackError("every blob must be exactly BLOB (1382400) bytes for a canonical pack")
        if blob["byte_offset"] > MAX_U64 - blob["byte_length"]:
            raise PackError("blob extent overflows")
        if not re.fullmatch(r"[0-9a-f]{64}", blob["sha256"]):
            raise PackError("blob sha256 must be 64 lowercase hexadecimal characters")
        padded = ((blob["byte_length"] + PAGE_BYTES - 1) // PAGE_BYTES) * PAGE_BYTES
        if per_root_bytes[root_id] > MAX_U64 - padded:
            raise PackError("root capacity accounting overflows")
        per_root_bytes[root_id] += padded

    if covered != {(layer, expert) for layer in range(n_layers) for expert in range(experts_per_layer)}:
        raise PackError("missing (layer, expert) blob coverage")
    if used_roots != root_ids:
        raise PackError("every declared root must own at least one blob")

    # File extents contiguous from 0 within each (root, file), the v1 rule.
    next_file_offset: dict[tuple[int, str], int] = {}
    for blob in sorted(blobs, key=lambda item: (int(item["root_id"], 16), item["relative_path"],
                                                item["byte_offset"])):
        file_key = (int(blob["root_id"], 16), blob["relative_path"])
        expected = next_file_offset.get(file_key, 0)
        if blob["byte_offset"] != expected:
            raise PackError("file extents overlap or contain gaps")
        padded = ((blob["byte_length"] + PAGE_BYTES - 1) // PAGE_BYTES) * PAGE_BYTES
        next_file_offset[file_key] = blob["byte_offset"] + padded

    for root_id, used in per_root_bytes.items():
        if used > root_by_id[root_id]["capacity_bytes"]:
            raise PackError("aggregate blob extents exceed root capacity_bytes")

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


def _resolve_experts_bin(expert_pack: pathlib.Path) -> pathlib.Path:
    """--expert-pack names the pack directory (its experts.bin) or the experts.bin file itself.
    Native packs are refused here: the runtime store serves canonical layouts only."""
    if expert_pack.is_dir():
        native = expert_pack / "native_experts.txt"
        if native.exists():
            raise PackError(
                f"native (IQ) packs are not supported by the expert multi-root packer: {native} "
                f"(pack a canonical experts.bin first)"
            )
        experts_bin = expert_pack / "experts.bin"
    else:
        experts_bin = expert_pack
    if not experts_bin.is_file():
        raise PackError(f"expert pack input is not a regular file: {experts_bin}")
    return experts_bin


def _hash_file(fh: BinaryIO) -> str:
    digest = hashlib.sha256()
    fh.seek(0)
    while True:
        block = fh.read(CHUNK_BYTES)
        if not block:
            break
        digest.update(block)
    return digest.hexdigest()


def _write_root_file(source: BinaryIO, owned: list[int], experts_per_layer: int,
                     root_id: int, final_path: pathlib.Path) -> list[dict]:
    """Write one root's blobs into a single padded file (contiguous 4096-aligned extents from 0,
    the manifest v1 rule) and return its expert_blobs entries.  `owned` holds the source blob keys
    (layer * experts_per_layer + expert) in ascending (layer, expert) order."""
    final_path.parent.mkdir(parents=True, exist_ok=True)
    # The packer writes beside the final file and atomically renames after the checksum is complete.
    fd, temp_name = tempfile.mkstemp(prefix=final_path.name + ".", suffix=".part", dir=final_path.parent)
    temp_path = pathlib.Path(temp_name)
    entries: list[dict] = []
    try:
        with os.fdopen(fd, "wb") as out:
            byte_offset = 0
            padded_length = ((BLOB_BYTES + PAGE_BYTES - 1) // PAGE_BYTES) * PAGE_BYTES
            padding = bytes(min(CHUNK_BYTES, padded_length - BLOB_BYTES))
            for key in owned:
                layer, expert = divmod(key, experts_per_layer)
                source_offset = key * BLOB_BYTES
                source.seek(source_offset)
                digest = hashlib.sha256()
                remaining = BLOB_BYTES
                while remaining:
                    chunk = source.read(min(CHUNK_BYTES, remaining))
                    if not chunk:
                        raise PackError(
                            f"short read from experts.bin at source offset "
                            f"{source_offset + BLOB_BYTES - remaining}"
                        )
                    out.write(chunk)
                    digest.update(chunk)
                    remaining -= len(chunk)
                if padding:
                    out.write(padding)
                entries.append({
                    "layer": layer,
                    "expert": expert,
                    "root_id": f"{root_id:016x}",
                    "relative_path": final_path.name,
                    "byte_offset": byte_offset,
                    "byte_length": BLOB_BYTES,
                    "sha256": digest.hexdigest(),
                })
                byte_offset += padded_length
            out.flush()
            os.fsync(out.fileno())
        if temp_path.stat().st_size != byte_offset:
            raise PackError(f"internal blob file size mismatch for {final_path}")
        os.replace(temp_path, final_path)
        return entries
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


def pack(expert_pack: pathlib.Path, n_layers: int, experts_per_layer: int,
         roots_path: pathlib.Path, manifest_path: pathlib.Path) -> dict:
    if n_layers < 1 or experts_per_layer < 1:
        raise PackError("n_layers and experts_per_layer must be positive")
    experts_bin = _resolve_experts_bin(expert_pack)
    stat_before = experts_bin.stat()
    blob_count = n_layers * experts_per_layer
    if blob_count > MAX_BLOBS:
        raise PackError(f"{blob_count} blobs exceeds the v1 manifest limit of {MAX_BLOBS}")
    expected_size = blob_count * BLOB_BYTES
    if expected_size > MAX_U64:
        raise PackError("experts.bin size overflows uint64")
    if stat_before.st_size != expected_size:
        raise PackError(
            f"{experts_bin} is {stat_before.st_size} B but the geometry needs {expected_size} B "
            f"({n_layers} layers x {experts_per_layer} experts x {BLOB_BYTES} B): only canonical "
            f"(Q2_0) experts.bin packs are supported, not native or Q4S packs"
        )

    roots = _read_roots(roots_path.resolve(strict=True))
    if len(roots) > blob_count:
        raise PackError(
            f"K={len(roots)} roots exceeds N={blob_count} blobs; every root must own at least one blob"
        )

    # Rendezvous placement, exactly fixed_root_placement.hpp root_for_expert() over the ascending
    # root_id order; the owners are computed before anything is written so a root that would end
    # up empty is refused instead of producing a manifest the v1 validator rejects.
    root_ids = [root.root_id for root in roots]
    owned: list[list[int]] = [[] for _ in roots]
    for layer in range(n_layers):
        for expert in range(experts_per_layer):
            owned[root_index_for_expert(layer, expert, root_ids)].append(layer * experts_per_layer + expert)
    padded_blob = ((BLOB_BYTES + PAGE_BYTES - 1) // PAGE_BYTES) * PAGE_BYTES
    for root, keys in zip(roots, owned):
        if not keys:
            raise PackError(
                f"root {root.identity!r} won no blob with this geometry; choose fewer roots or more "
                f"(layer, expert) pairs"
            )
        needed = len(keys) * padded_blob
        if needed > root.capacity_bytes:
            raise PackError(
                f"root {root.identity!r} capacity_bytes={root.capacity_bytes} is smaller than "
                f"the {needed} B of padded blobs it owns"
            )

    # The input's whole-file identity is fixed before any output is published.
    with experts_bin.open("rb") as source:
        initial = os.fstat(source.fileno())
        if (initial.st_size, initial.st_mtime_ns) != (stat_before.st_size, stat_before.st_mtime_ns):
            raise PackError("experts.bin changed while it was being prepared")
        model_sha256 = _hash_file(source)
        current = os.fstat(source.fileno())
        if (current.st_size, current.st_mtime_ns) != (initial.st_size, initial.st_mtime_ns):
            raise PackError("experts.bin changed while its model_sha256 was computed")

        blobs: list[dict] = []
        for root, keys in zip(roots, owned):
            relative_path = f"expert-multiroot-{model_sha256[:16]}-{root.root_id:016x}.bin"
            final_path = root.path / relative_path
            # Refuse a pre-existing directory or symlinked destination outside the declared root.
            if final_path.exists() and not final_path.is_file():
                raise PackError(f"blob destination is not a regular file: {final_path}")
            if final_path.parent.resolve(strict=True) != root.path:
                raise PackError(f"blob destination escapes root directory: {final_path}")
            blobs.extend(_write_root_file(source, keys, experts_per_layer, root.root_id, final_path))
        after_copy = os.fstat(source.fileno())
        if (after_copy.st_size, after_copy.st_mtime_ns) != (initial.st_size, initial.st_mtime_ns):
            raise PackError("experts.bin changed while blob data was being copied")

    manifest = {
        "manifest_version": 1,
        "model_sha256": model_sha256,
        "n_layers": n_layers,
        "experts_per_layer": experts_per_layer,
        "roots": [{
            "root_id": f"{root.root_id:016x}",
            "identity": root.identity,
            "path": str(root.path),
            "capacity_bytes": root.capacity_bytes,
        } for root in roots],
        "expert_blobs": blobs,
    }
    validate_manifest(manifest)
    serialized = canonical_manifest_json(manifest)
    # Round-trip JSON and re-check the checksum after encoding, before publication.  The comparison
    # is in canonical order: the blob list above is grouped per root, the canonical payload sorts it
    # by (layer, expert) (and the roots by root_id), so the two lists must hold the same entries.
    decoded = json.loads(serialized)
    expected = {**manifest, "control_hash": f"{fnv1a64(_canonical_payload(manifest).encode('utf-8')):016x}"}
    expected["roots"] = sorted(expected["roots"], key=lambda r: r["root_id"])
    expected["expert_blobs"] = sorted(expected["expert_blobs"], key=lambda b: (b["layer"], b["expert"]))
    if decoded != expected:
        raise PackError("manifest JSON round-trip differs from the canonical object")
    _atomic_write(manifest_path, (serialized + "\n").encode("utf-8"))
    return decoded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--expert-pack", required=True, type=pathlib.Path,
                        help="canonical expert pack: a directory containing experts.bin, or experts.bin itself")
    parser.add_argument("--n-layers", required=True, type=int, help="layers of expert blobs (the loaded geometry)")
    parser.add_argument("--experts-per-layer", required=True, type=int,
                        help="experts per layer (the loaded geometry)")
    parser.add_argument("--roots", required=True, type=pathlib.Path, help="JSON file describing 1..64 storage roots")
    parser.add_argument("--manifest", required=True, type=pathlib.Path, help="output v1 manifest JSON path")
    args = parser.parse_args(argv)
    try:
        manifest = pack(args.expert_pack, args.n_layers, args.experts_per_layer, args.roots, args.manifest)
    except (PackError, OSError) as exc:
        print(f"expert_multiroot_pack: error: {exc}", file=sys.stderr)
        return 2
    print(
        f"wrote {args.manifest}: blobs={len(manifest['expert_blobs'])} roots={len(manifest['roots'])} "
        f"model_sha256={manifest['model_sha256']} control_hash={manifest['control_hash']}"
    )
    for root in manifest["roots"]:
        owned = [blob for blob in manifest["expert_blobs"] if blob["root_id"] == root["root_id"]]
        print(
            f"  root={root['root_id']} blobs={len(owned)} "
            f"bytes={sum(blob['byte_length'] for blob in owned)}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
