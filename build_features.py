"""Build data/processed/features.csv (83 features + 6 metadata columns) from raw VitalDB CSVs."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import re
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from eeg_bis.another_preprocessing import extract_window_features
from eeg_bis.common import ensure_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract 83 EEG-BIS features from raw VitalDB CSVs.")
    parser.add_argument("--raw-dir", type=str, default="data/raw")
    parser.add_argument("--out-csv", type=str, default="data/processed/features.csv")
    parser.add_argument("--fs", type=int, default=128)
    parser.add_argument("--window-sec", type=float, default=60.0)
    parser.add_argument("--step-sec", type=float, default=15.0)
    parser.add_argument("--min-sqi", type=float, default=50.0)
    parser.add_argument("--max-nan-ratio", type=float, default=0.05)
    parser.add_argument("--workers", type=int, default=4)
    return parser.parse_args()


def _process_one_case(
    file_path_str: str,
    fs: int,
    window_sec: float,
    step_sec: float,
    min_sqi: float,
    max_nan_ratio: float,
) -> Tuple[int, List[Dict[str, float]]]:
    file_path = Path(file_path_str)
    match = re.search(r"case_(\d+)_eeg_bis", file_path.name)
    case_id = int(match.group(1)) if match else -1

    df = pd.read_csv(file_path)
    rename_map = {
        "BIS/EEG1_WAV": "EEG1",
        "BIS/EEG2_WAV": "EEG2",
        "BIS/BIS": "BIS",
        "BIS/SQI": "SQI",
        "EEG1_WAV": "EEG1",
        "EEG2_WAV": "EEG2",
    }
    df = df.rename(columns=rename_map)

    for col in ("EEG1", "EEG2", "BIS", "SQI"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    if "time_sec" not in df.columns:
        df["time_sec"] = np.arange(len(df), dtype=np.float64) / fs
    else:
        df["time_sec"] = pd.to_numeric(df["time_sec"], errors="coerce")

    df["BIS"] = df["BIS"].ffill().bfill()
    df["SQI"] = df["SQI"].ffill().bfill()

    eeg1 = df["EEG1"].to_numpy(dtype=np.float64)
    eeg2 = df["EEG2"].to_numpy(dtype=np.float64)
    bis = df["BIS"].to_numpy(dtype=np.float64)
    sqi = df["SQI"].to_numpy(dtype=np.float64)
    t_sec = df["time_sec"].to_numpy(dtype=np.float64)

    win_n = int(round(window_sec * fs))
    step_n = max(1, int(round(step_sec * fs)))
    rows: List[Dict[str, float]] = []

    if len(df) < win_n:
        return case_id, rows

    for start in range(0, len(df) - win_n + 1, step_n):
        end = start + win_n
        bis_val = float(bis[end - 1])
        if not (np.isfinite(bis_val) and 0.0 <= bis_val <= 100.0):
            continue

        sqi_seg = sqi[start:end]
        sqi_mean = float(np.nanmean(sqi_seg)) if np.any(np.isfinite(sqi_seg)) else np.nan
        if not (np.isfinite(sqi_mean) and sqi_mean >= min_sqi):
            continue

        e1 = eeg1[start:end]
        e2 = eeg2[start:end]
        if (
            np.mean(~np.isfinite(e1)) > max_nan_ratio
            or np.mean(~np.isfinite(e2)) > max_nan_ratio
        ):
            continue

        # Bỏ qua đoạn tín hiệu phẳng hoàn toàn (mất điện cực)
        if np.nanstd(e1) < 1e-6 or np.nanstd(e2) < 1e-6:
            continue

        feats = extract_window_features(
            eeg_window=np.vstack([e1, e2]),
            fs=fs,
            wavelet_name="db4",
            dwt_level=5,
            threshold_mode="soft",
            threshold_scale=0.30,
        )

        # Kiểm tra không có NaN/inf trước khi ghi vào features.csv
        if not all(np.isfinite(v) for v in feats.values()):
            continue

        start_s = float(t_sec[start])
        end_s = float(t_sec[end - 1])
        feats.update(
            {
                "case_id": int(case_id),
                "start_sec": round(start_s, 3),
                "end_sec": round(end_s, 3),
                "label_sec": round(start_s + window_sec, 3),
                "BIS": bis_val,
                "SQI_mean": sqi_mean,
            }
        )
        rows.append(feats)

    return case_id, rows


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    out_csv = Path(args.out_csv)
    ensure_dir(out_csv.parent)

    case_files = sorted(raw_dir.glob("case_*_eeg_bis.csv"))
    if not case_files:
        raise FileNotFoundError(f"Không tìm thấy file case_*_eeg_bis.csv trong {raw_dir.resolve()}")

    print(
        f"Trích xuất đặc trưng từ {len(case_files)} ca phẫu thuật "
        f"(window={args.window_sec}s, step={args.step_sec}s, min_sqi={args.min_sqi})..."
    )

    all_rows: List[Dict[str, float]] = []
    if args.workers <= 1 or len(case_files) == 1:
        for fpath in tqdm(case_files, desc="Extracting cases"):
            cid, rows = _process_one_case(
                str(fpath),
                args.fs,
                args.window_sec,
                args.step_sec,
                args.min_sqi,
                args.max_nan_ratio,
            )
            all_rows.extend(rows)
            tqdm.write(f"  Case {cid}: {len(rows)} windows")
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futures = {
                ex.submit(
                    _process_one_case,
                    str(fpath),
                    args.fs,
                    args.window_sec,
                    args.step_sec,
                    args.min_sqi,
                    args.max_nan_ratio,
                ): fpath
                for fpath in case_files
            }
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Extracting cases"):
                cid, rows = fut.result()
                all_rows.extend(rows)
                tqdm.write(f"  Case {cid}: {len(rows)} windows")

    if not all_rows:
        raise RuntimeError("Không trích xuất được cửa sổ hợp lệ nào!")

    df_out = pd.DataFrame(all_rows)
    df_out = df_out.sort_values(["case_id", "label_sec"]).reset_index(drop=True)
    df_out.to_csv(out_csv, index=False)

    print("\n========== HOÀN TẤT TRÍCH XUẤT ==========")
    print(f"File       : {out_csv.resolve()}")
    print(f"Shape      : {df_out.shape} (83 features + 6 metadata = 89 cols)")
    print(f"Số bệnh nhân: {df_out['case_id'].nunique()}")
    print(f"Missing    : {int(df_out.isna().sum().sum())}")


if __name__ == "__main__":
    main()
