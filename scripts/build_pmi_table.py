#!/usr/bin/env python3
"""
Rebuild `assets/train_pmi_table.json` from SFT training splits (0% val/test leakage).

Usage:
  python scripts/build_pmi_table.py \
      --train-files path/to/train_vsl_7013_with_rag25.jsonl path/to/train_foreign_final_with_rag25.jsonl \
      --output assets/train_pmi_table.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from vsl_t2g.config import DEFAULT_ASSETS_DIR
from vsl_t2g.oov_fallback import compute_train_pmi_table

SAMPLE_PHRASES = ("làm sạch", "công nhân", "bất ngờ")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build pre-computed train-only PMI alignment table for VSL OOV Fallback (Tier T1c)."
    )
    parser.add_argument(
        "--train-files",
        nargs="+",
        required=True,
        help="One or more SFT training JSONL files (strictly train splits only; never pass val/test).",
    )
    parser.add_argument(
        "--canonical-csv",
        default=str(DEFAULT_ASSETS_DIR / "canonical_labels.csv"),
        help="Path to canonical_labels.csv (default: assets/canonical_labels.csv).",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_ASSETS_DIR / "train_pmi_table.json"),
        help="Output JSON path (default: assets/train_pmi_table.json).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_paths: List[Path] = [Path(p) for p in args.train_files]
    missing = [str(p) for p in train_paths if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Training split file(s) not found: {missing}")

    canonical_csv = Path(args.canonical_csv)
    if not canonical_csv.exists():
        raise FileNotFoundError(f"canonical_labels.csv not found: {canonical_csv}")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    pmi_map, n_rows = compute_train_pmi_table(train_paths, canonical_csv)
    elapsed_s = round(time.perf_counter() - t0, 3)

    payload = {
        "metadata": {
            "version": "1.0",
            "description": (
                "Pre-computed train-only statistical PMI alignment table for VSL OOV Fallback "
                "(Tier T1c_train_pmi, 0% val/test leakage)."
            ),
            "source_splits": [p.name for p in train_paths],
            "train_sentences": n_rows,
            "phrase_count": len(pmi_map),
            "thresholds": {
                "unigram": {"min_pair": 3, "min_prob": 0.55, "min_pmi": 3.2},
                "multiword": {"min_pair": 2, "min_prob": 0.45, "min_pmi": 2.8},
            },
            "entry_format": ["canonical_label", "weighted_pmi_score", "pair_count", "source_count"],
        },
        "pmi_map": pmi_map,
    }

    out_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    size_kb = out_path.stat().st_size / 1024.0

    print(
        f"[build_pmi_table.py] Built {len(pmi_map):,} phrases from {n_rows:,} train sentences "
        f"in {elapsed_s}s -> {out_path} ({size_kb:.1f} KiB)"
    )
    print("\nSample verification:")
    for phrase in SAMPLE_PHRASES:
        entries = pmi_map.get(phrase)
        if entries:
            top = entries[0]
            print(f"  {phrase!r:14s} -> {top[0]!r:14s} (score={top[1]:.4f}, count={top[2]}/{top[3]})")
        else:
            print(f"  {phrase!r:14s} -> <NOT FOUND>")


if __name__ == "__main__":
    main()
