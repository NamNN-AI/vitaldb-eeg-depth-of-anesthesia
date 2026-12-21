"""Wavelet denoising, Welch PSD, PLZC / PE complexity, and 83-feature window extraction."""

from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
import pandas as pd
import pywt
from scipy.signal import welch

_EPS = 1e-12
_MAD_SCALE = 0.6744897501960817  # scipy.stats.norm.ppf(0.75)


def dwt_denoise_and_components(
    signal: np.ndarray,
    fs: int = 128,
    wavelet_name: str = "db4",
    dwt_level: int = 5,
    threshold_mode: str = "soft",
    threshold_scale: float = 0.30,
) -> Dict[str, object]:
    """Decompose 1D EEG via DWT, soft-threshold detail levels, and reconstruct cleaned components."""
    sig = np.asarray(signal, dtype=np.float64)
    n_samples = len(sig)
    if n_samples == 0:
        raise ValueError("Input signal is empty.")

    # Fill any sporadic NaN/inf safely before DWT
    if not np.all(np.isfinite(sig)):
        valid = np.isfinite(sig)
        if not np.any(valid):
            sig = np.zeros_like(sig)
        else:
            idx = np.arange(n_samples)
            sig = np.interp(idx, idx[valid], sig[valid])

    max_level = pywt.dwt_max_level(n_samples, pywt.Wavelet(wavelet_name).dec_len)
    level = min(int(dwt_level), max(1, max_level))

    coeffs = pywt.wavedec(sig, wavelet=wavelet_name, level=level)
    coef_names: List[str] = [f"A{level}"] + [f"D{j}" for j in range(level, 0, -1)]

    cleaned_coeffs: List[np.ndarray] = []
    report_rows: List[Dict[str, object]] = []

    for idx_c, (name, coef) in enumerate(zip(coef_names, coeffs)):
        orig_nz = int(np.count_nonzero(coef))
        if idx_c == 0:
            # Approximation component (A5) is preserved without thresholding
            cleaned = coef.copy()
            clean_nz = int(np.count_nonzero(cleaned))
            survival = float(clean_nz / orig_nz) if orig_nz > 0 else 0.0
            report_rows.append(
                {
                    "component": name,
                    "sigma": np.nan,
                    "base_universal_threshold": np.nan,
                    "threshold_scale": np.nan,
                    "threshold_used": 0.0,
                    "original_nonzero": orig_nz,
                    "cleaned_nonzero": clean_nz,
                    "survival_ratio": survival,
                }
            )
        else:
            n_coef = len(coef)
            sigma = float(np.median(np.abs(coef - np.median(coef))) / _MAD_SCALE)
            base_thr = float(sigma * math.sqrt(2.0 * math.log(max(n_coef, 2))))
            thr_used = float(threshold_scale * base_thr)
            cleaned = pywt.threshold(coef, value=thr_used, mode=threshold_mode)
            clean_nz = int(np.count_nonzero(cleaned))
            survival = float(clean_nz / orig_nz) if orig_nz > 0 else 0.0
            report_rows.append(
                {
                    "component": name,
                    "sigma": sigma,
                    "base_universal_threshold": base_thr,
                    "threshold_scale": float(threshold_scale),
                    "threshold_used": thr_used,
                    "original_nonzero": orig_nz,
                    "cleaned_nonzero": clean_nz,
                    "survival_ratio": survival,
                }
            )
        cleaned_coeffs.append(cleaned)

    cleaned_signal = pywt.waverec(cleaned_coeffs, wavelet=wavelet_name)[:n_samples]

    cleaned_components: Dict[str, np.ndarray] = {}
    for idx_c, name in enumerate(coef_names):
        isolated = [
            cleaned_coeffs[j] if j == idx_c else np.zeros_like(cleaned_coeffs[j])
            for j in range(len(cleaned_coeffs))
        ]
        cleaned_components[name] = pywt.waverec(isolated, wavelet=wavelet_name)[:n_samples]

    threshold_report_df = pd.DataFrame(report_rows)
    return {
        "cleaned_signal": cleaned_signal,
        "cleaned_components": cleaned_components,
        "coef_names": coef_names,
        "threshold_report_df": threshold_report_df,
    }


def _ordinal_symbols(segment: np.ndarray, m: int = 4, tau: int = 1) -> np.ndarray:
    """Map embedded windows of length m into integer ordinal pattern IDs."""
    n_sym = len(segment) - (m - 1) * tau
    if n_sym <= 0:
        return np.empty(0, dtype=np.int32)

    cols = [segment[k * tau : k * tau + n_sym] for k in range(m)]
    embedded = np.stack(cols, axis=1)
    order = np.argsort(embedded, axis=1, kind="mergesort")

    # Convert permutation rows into compact Lehmer rank in [0, m!-1]
    ranks = np.zeros(n_sym, dtype=np.int32)
    fact = 1
    for j in range(m - 2, -1, -1):
        fact *= m - 1 - j
        smaller = np.sum(order[:, j + 1 :] < order[:, j : j + 1], axis=1)
        ranks += smaller * fact
    return ranks


def _lempel_ziv_complexity_str(seq: str) -> int:
    """Exact Kaspar-Schuster (1987) Lempel-Ziv complexity using CPython C-level str.find."""
    n = len(seq)
    if n <= 1:
        return n
    c = 1
    i = 1
    k = 1
    while i + k <= n:
        if seq.find(seq[i : i + k], 0, i + k - 1) != -1:
            k += 1
        else:
            c += 1
            i += k
            k = 1
    if k > 1:
        c += 1
    return c


def _plzc_and_pe_single(segment: np.ndarray, m: int = 4, tau: int = 1) -> Dict[str, float]:
    symbols = _ordinal_symbols(segment, m=m, tau=tau)
    n_symbols = int(len(symbols))
    n_patterns = math.factorial(m)

    if n_symbols <= 1:
        return {"PLZC": 0.0, "c_n": 0, "n_symbols": n_symbols, "PE_norm": 0.0}

    # Normalized Permutation Entropy
    counts = np.bincount(symbols, minlength=n_patterns)
    probs = counts[counts > 0].astype(np.float64) / float(n_symbols)
    pe = -float(np.sum(probs * np.log2(probs)))
    pe_norm = pe / math.log2(n_patterns) if n_patterns > 1 else 0.0

    # Permutation Lempel-Ziv Complexity (Bai et al., 2015 normalization)
    # Encode symbols into single Unicode chars (supports up to m=6 -> 720 symbols cleanly)
    seq = "".join(chr(33 + int(s)) for s in symbols)
    c_n = _lempel_ziv_complexity_str(seq)
    plzc = float(c_n * (math.log(max(c_n, 1), n_patterns) + 1.0) / n_symbols)

    return {
        "PLZC": plzc,
        "c_n": int(c_n),
        "n_symbols": n_symbols,
        "PE_norm": float(pe_norm),
    }


def plzc_over_windows(
    signal: np.ndarray,
    fs: int = 128,
    window_sec: float = 10.0,
    step_sec: float = 5.0,
    m: int = 4,
    tau: int = 1,
) -> pd.DataFrame:
    """Compute PLZC and normalized PE over sliding sub-windows of a 1D signal."""
    sig = np.asarray(signal, dtype=np.float64)
    win_samples = int(round(window_sec * fs))
    step_samples = max(1, int(round(step_sec * fs)))

    rows = []
    if len(sig) < win_samples:
        metrics = _plzc_and_pe_single(sig, m=m, tau=tau)
        metrics["start_sec"] = 0.0
        metrics["end_sec"] = float(len(sig) / fs)
        rows.append(metrics)
    else:
        for start in range(0, len(sig) - win_samples + 1, step_samples):
            end = start + win_samples
            metrics = _plzc_and_pe_single(sig[start:end], m=m, tau=tau)
            metrics["start_sec"] = float(start / fs)
            metrics["end_sec"] = float(end / fs)
            rows.append(metrics)

    return pd.DataFrame(rows, columns=["PLZC", "c_n", "n_symbols", "PE_norm", "start_sec", "end_sec"])


def welch_psd_features(
    signal: np.ndarray,
    fs: int = 128,
    nperseg: int = 256,
) -> Dict[str, float]:
    """Compute Welch PSD summary features (mean, std, log-mean, log-std, integrated band power)."""
    sig = np.asarray(signal, dtype=np.float64)
    seg_len = min(int(nperseg), len(sig))
    if seg_len < 2:
        return {
            "mean_psd": 0.0,
            "std_psd": 0.0,
            "log_mean_psd": float(math.log(_EPS)),
            "log_std_psd": float(math.log(_EPS)),
            "band_power": 0.0,
        }

    freqs, psd = welch(sig, fs=fs, nperseg=seg_len)
    mean_psd = float(np.mean(psd))
    std_psd = float(np.std(psd))
    band_power = float(np.trapezoid(psd, freqs))

    return {
        "mean_psd": mean_psd,
        "std_psd": std_psd,
        "log_mean_psd": float(math.log(max(mean_psd, _EPS))),
        "log_std_psd": float(math.log(max(std_psd, _EPS))),
        "band_power": band_power,
    }


def extract_window_features(
    eeg_window: np.ndarray,
    fs: int = 128,
    wavelet_name: str = "db4",
    dwt_level: int = 5,
    threshold_mode: str = "soft",
    threshold_scale: float = 0.30,
    plzc_window_sec: float = 10.0,
    plzc_step_sec: float = 5.0,
    m: int = 4,
    tau: int = 1,
) -> Dict[str, float]:
    """Extract the 83 wavelet-complexity-spectral-interchannel features from a (2, N) EEG window."""
    arr = np.asarray(eeg_window, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D eeg_window of shape (2, N), got {arr.shape}")
    if arr.shape[0] != 2 and arr.shape[1] == 2:
        arr = arr.T
    if arr.shape[0] != 2:
        raise ValueError(f"Expected 2 EEG channels, got shape {arr.shape}")

    features: Dict[str, float] = {}
    cleaned_channels: List[np.ndarray] = []

    for ch_idx in range(2):
        ch_prefix = f"ch{ch_idx + 1}"
        dwt_res = dwt_denoise_and_components(
            signal=arr[ch_idx],
            fs=fs,
            wavelet_name=wavelet_name,
            dwt_level=dwt_level,
            threshold_mode=threshold_mode,
            threshold_scale=threshold_scale,
        )
        cleaned_sig = dwt_res["cleaned_signal"]
        cleaned_channels.append(cleaned_sig)

        plzc_df = plzc_over_windows(
            signal=cleaned_sig,
            fs=fs,
            window_sec=plzc_window_sec,
            step_sec=plzc_step_sec,
            m=m,
            tau=tau,
        )
        features[f"{ch_prefix}_plzc_cleaned_mean"] = float(plzc_df["PLZC"].mean())
        features[f"{ch_prefix}_plzc_cleaned_std"] = float(plzc_df["PLZC"].std(ddof=0))
        features[f"{ch_prefix}_pe_cleaned_mean"] = float(plzc_df["PE_norm"].mean())
        features[f"{ch_prefix}_pe_cleaned_std"] = float(plzc_df["PE_norm"].std(ddof=0))

        survival_map = dict(
            zip(
                dwt_res["threshold_report_df"]["component"],
                dwt_res["threshold_report_df"]["survival_ratio"],
            )
        )
        for comp_name in dwt_res["coef_names"]:
            comp_sig = dwt_res["cleaned_components"][comp_name]
            psd_feats = welch_psd_features(comp_sig, fs=fs)
            features[f"{ch_prefix}_{comp_name}_survival_ratio"] = float(survival_map[comp_name])
            features[f"{ch_prefix}_{comp_name}_mean_psd"] = psd_feats["mean_psd"]
            features[f"{ch_prefix}_{comp_name}_std_psd"] = psd_feats["std_psd"]
            features[f"{ch_prefix}_{comp_name}_log_mean_psd"] = psd_feats["log_mean_psd"]
            features[f"{ch_prefix}_{comp_name}_log_std_psd"] = psd_feats["log_std_psd"]
            features[f"{ch_prefix}_{comp_name}_band_power"] = psd_feats["band_power"]

    # Inter-channel relationship features (3)
    c1, c2 = cleaned_channels[0], cleaned_channels[1]
    if np.std(c1) > _EPS and np.std(c2) > _EPS:
        corr = float(np.corrcoef(c1, c2)[0, 1])
        if not np.isfinite(corr):
            corr = 0.0
    else:
        corr = 0.0
    diff = c1 - c2
    features["ch12_cleaned_corr"] = corr
    features["ch12_cleaned_diff_std"] = float(np.std(diff))
    features["ch12_cleaned_mean_abs_diff"] = float(np.mean(np.abs(diff)))

    return features
