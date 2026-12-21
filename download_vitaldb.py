from __future__ import annotations

import argparse
from typing import List

import numpy as np
import pandas as pd
from tqdm import tqdm

from eeg_bis.common import DEFAULT_TRACKS, RAW_COLUMNS, ensure_dir, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--out-dir", type=str, default="data/raw")
    parser.add_argument("--fs", type=int, default=128)
    parser.add_argument("--max-cases", type=int, default=20)
    parser.add_argument("--case-ids", type=int, nargs="*", default=None)
    parser.add_argument("--overwrite", action="store_true")

    return parser.parse_args()


def find_bis_eeg_cases(max_cases: int) -> List[int]:
    import vitaldb

    try:
        case_ids = vitaldb.find_cases(DEFAULT_TRACKS)
        case_ids = sorted(set(int(c) for c in case_ids))
    except Exception:
        # fallback cho một số version khác của vitaldb
        case_ids = vitaldb.find_cases(["EEG1_WAV", "EEG2_WAV", "BIS", "SQI"])
        case_ids = sorted(set(int(c) for c in case_ids))

    return case_ids[:max_cases]


def load_one_case(case_id: int, fs: int) -> pd.DataFrame:
    import vitaldb

    arr = vitaldb.load_case(
        case_id,
        DEFAULT_TRACKS,
        interval=1/fs,
    )

    if arr is None or len(arr) == 0:
        raise RuntimeError("empty data from vitaldb.load_case")

    df = pd.DataFrame(arr, columns=RAW_COLUMNS)

    df["time_sec"] = np.arange(len(df), dtype=np.float64) / fs

    # BIS và SQI là numeric track, thường sparse hơn EEG waveform.
    # Ta fill để align với từng sample EEG.
    df["BIS"] = df["BIS"].ffill().bfill()
    df["SQI"] = df["SQI"].ffill().bfill()

    df["case_id"] = int(case_id)

    return df


def main() -> None:
    args = parse_args()

    out_dir = ensure_dir(args.out_dir)

    if args.case_ids is not None and len(args.case_ids) > 0:
        case_ids = args.case_ids[: args.max_cases]
    else:
        case_ids = find_bis_eeg_cases(args.max_cases)

    print(f"Selected cases: {case_ids}")

    ok_cases = []
    failed_cases = []

    for case_id in tqdm(case_ids, desc="Downloading"):
        out_path = out_dir / f"case_{case_id}_eeg_bis.csv"

        if out_path.exists() and not args.overwrite:
            print(f"Skip existing: {out_path}")
            ok_cases.append(case_id)
            continue

        try:
            df = load_one_case(case_id, fs=args.fs)

            min_samples = args.fs * 60

            if df[["EEG1", "EEG2"]].notna().sum().sum() < min_samples:
                raise RuntimeError("too few EEG samples")

            if df["BIS"].notna().sum() < min_samples:
                raise RuntimeError("too few BIS samples")

            df.to_csv(out_path, index=False)
            ok_cases.append(case_id)

        except Exception as e:
            print(f"[WARN] case {case_id} failed: {e}")
            failed_cases.append(
                {
                    "case_id": int(case_id),
                    "error": str(e),
                }
            )

    save_json(
        {
            "fs": args.fs,
            "tracks": DEFAULT_TRACKS,
            "ok_cases": ok_cases,
            "failed_cases": failed_cases,
        },
        out_dir / "download_summary.json",
    )

    print(f"\nDone.")
    print(f"OK cases: {len(ok_cases)}")
    print(f"Failed cases: {len(failed_cases)}")
    print(f"Saved to: {out_dir}")


if __name__ == "__main__":
    main()
