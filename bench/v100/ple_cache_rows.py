#!/usr/bin/env python3
"""Translate a bounded PLE row-cache RAM budget into --ple-row-cache rows.

The estimate includes the cache payload, one uint32 row key per slot, and one
replacement byte per 8-way set. It excludes vector allocator/capacity overhead.
"""
from __future__ import annotations

import argparse
import sys


SUPPORTED_ROW_BYTES = (90, 160)
DEFAULT_BUDGETS_MIB = (64, 128, 256, 512)


def rows_for_budget(budget_mib: int, row_bytes: int) -> tuple[int, int]:
    if row_bytes not in SUPPORTED_ROW_BYTES:
        raise ValueError(f"row_bytes must be one of {SUPPORTED_ROW_BYTES}")
    if budget_mib <= 0:
        raise ValueError("budget_mib must be positive")
    # RowCache: rows * row_bytes data + rows * 4-byte keys + rows/8
    # one-byte replacement cursors (8-way set associativity).
    # Each complete 8-way set allocates 8 payloads, 8 uint32 keys and one
    # replacement byte. Integer arithmetic avoids float rounding at budget edges.
    bytes_per_set = (row_bytes + 4) * 8 + 1
    sets = (budget_mib * 1024 * 1024) // bytes_per_set
    rows = sets * 8
    estimate = sets * bytes_per_set
    return rows, estimate


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--row-bytes", type=int, choices=SUPPORTED_ROW_BYTES, default=90,
                        help="90 for IQ4_NL PLE rows, 160 for FP8 E4M3")
    parser.add_argument("--budget-mib", type=int, nargs="+", default=list(DEFAULT_BUDGETS_MIB),
                        metavar="MiB", help="one or more row-cache budgets")
    args = parser.parse_args(argv)

    print("budget_mib,rows_for_ple_row_cache,estimated_cache_mib")
    for budget in args.budget_mib:
        try:
            rows, estimate = rows_for_budget(budget, args.row_bytes)
        except ValueError as exc:
            parser.error(str(exc))
        print(f"{budget},{rows},{estimate / (1024 * 1024):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
