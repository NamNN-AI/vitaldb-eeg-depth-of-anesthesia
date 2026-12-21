import unittest

import numpy as np

from eeg_bis.another_preprocessing import (
    _lempel_ziv_complexity_str,
    dwt_denoise_and_components,
    extract_window_features,
    plzc_over_windows,
    welch_psd_features,
)
from eeg_bis.common import DEFAULT_TRACKS, RAW_COLUMNS


def _kaspar_schuster_reference(seq: str) -> int:
    n = len(seq)
    c, i, k, k_max, l = 1, 0, 1, 1, 1
    while True:
        if seq[i + k - 1] == seq[l + k - 1]:
            k += 1
            if l + k > n:
                c += 1
                break
        else:
            if k > k_max:
                k_max = k
            i += 1
            if i == l:
                c += 1
                l += k_max
                if l + 1 > n:
                    break
                i, k, k_max = 0, 1, 1
            else:
                k = 1
    return c


class TestEegBisPackage(unittest.TestCase):
    def test_common_constants(self):
        self.assertEqual(len(DEFAULT_TRACKS), 4)
        self.assertEqual(RAW_COLUMNS, ["EEG1", "EEG2", "BIS", "SQI"])

    def test_lzc_matches_kaspar_schuster(self):
        rng = np.random.default_rng(123)
        for _ in range(5):
            seq = "".join(chr(65 + int(x)) for x in rng.integers(0, 24, size=300))
            self.assertEqual(_lempel_ziv_complexity_str(seq), _kaspar_schuster_reference(seq))

    def test_dwt_plzc_welch_and_83_features(self):
        rng = np.random.default_rng(42)
        t = np.arange(12800) / 128.0
        e1 = 20.0 * np.sin(2 * np.pi * 3.0 * t) + 5.0 * rng.standard_normal(12800)
        e2 = 18.0 * np.sin(2 * np.pi * 3.0 * t + 0.2) + 5.0 * rng.standard_normal(12800)

        dwt = dwt_denoise_and_components(e1, fs=128)
        self.assertEqual(dwt["coef_names"], ["A5", "D5", "D4", "D3", "D2", "D1"])
        self.assertEqual(len(dwt["cleaned_signal"]), 12800)

        plzc_df = plzc_over_windows(dwt["cleaned_signal"], fs=128)
        self.assertEqual(
            list(plzc_df.columns),
            ["PLZC", "c_n", "n_symbols", "PE_norm", "start_sec", "end_sec"],
        )
        self.assertEqual(int(plzc_df["n_symbols"].iloc[0]), 1277)

        psd = welch_psd_features(dwt["cleaned_components"]["A5"], fs=128)
        self.assertEqual(
            set(psd.keys()),
            {"mean_psd", "std_psd", "log_mean_psd", "log_std_psd", "band_power"},
        )

        feats = extract_window_features(np.vstack([e1, e2]), fs=128)
        self.assertEqual(len(feats), 83)
        self.assertTrue(all(np.isfinite(v) for v in feats.values()))


if __name__ == "__main__":
    unittest.main()
