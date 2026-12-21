# Depth-of-Anesthesia (BIS) Estimation from Two-Channel VitalDB EEG

![CI](https://github.com/duy12345-6789/vitaldb-eeg-depth-of-anesthesia/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%2012.4-EE4C2C?logo=pytorch&logoColor=white)
![VitalDB](https://img.shields.io/badge/Dataset-VitalDB%20EEG-06b6d4)
![Models](https://img.shields.io/badge/Benchmarked-11%20ML%20%26%20DL%20Models-22c55e)
![License](https://img.shields.io/badge/License-MIT-green)

A reproducible biomedical signal-processing and machine-learning pipeline for estimating the **Bispectral Index (BIS)** directly from raw **two-channel frontal EEG (`EEG1`, `EEG2`, 128 Hz)** recorded in the open **VitalDB** surgical database. Accompanying technical report: [`Depth_of_Anesthesia_Estimation_from_Two_Channel_VitalDB_EEG.pdf`](Depth_of_Anesthesia_Estimation_from_Two_Channel_VitalDB_EEG.pdf).

<p align="center">
  <img src="assets/model_benchmark.png" alt="VitalDB EEG-BIS 11-Model Unseen Patient Benchmark" width="780" />
</p>

## Methodology & Feature Engineering (83 Features)

Each two-channel EEG window (`128 Hz`, gated by Signal Quality Index `SQI >= 50`) passes through a transparent four-stage pipeline implemented in `eeg_bis/`:

1. **Wavelet Denoising & Multi-Scale Decomposition (`dwt_denoise_and_components`)**:
   - Level-5 Discrete Wavelet Transform using **Daubechies-4 (`db4`)** yielding 6 frequency-localized scales (`A5`, `D5`, `D4`, `D3`, `D2`, `D1`).
   - Detail coefficients are denoised via MAD-estimated universal soft thresholding (`threshold_scale = 0.30`), preserving slow-wave anesthesia morphology while suppressing high-frequency noise.
2. **Nonlinear Complexity (`plzc_over_windows`)**:
   - Computes **Permutation Lempel–Ziv Complexity (PLZC)** (Bai et al., 2015 normalization) and **Normalized Permutation Entropy (PE)** (`m = 4`, `tau = 1`) over sliding 10-second sub-windows (`5s` step), aggregated by mean and std per channel.
3. **Spectral Power (`welch_psd_features`)**:
   - Computes Welch PSD `mean`, `std`, `log_mean`, `log_std`, integrated `band_power`, and DWT `survival_ratio` across all 6 scales for both channels (`6 × 6 × 2 = 72` features).
4. **Inter-Channel Descriptors**:
   - Computes frontal cross-channel correlation (`ch12_cleaned_corr`), difference standard deviation (`ch12_cleaned_diff_std`), and mean absolute difference (`ch12_cleaned_mean_abs_diff`), totaling **83 input features** (+ 6 metadata columns = 89 columns).

## Benchmark Results (Strict Patient-Wise Split)

To eliminate intra-patient leakage, all experiments use **patient-wise grouped splits** (`GroupShuffleSplit`: 30 train / 8 validation / 10 completely unseen test patients across 49,879 windows from 48 VitalDB surgical cases):

| Model Family | Model | Unseen Test MAE (BIS) | Unseen Test RMSE | Unseen Test $R^2$ |
|---|---|---:|---:|---:|
| Classical / Kernel / Tree | Ridge Regression | 5.23 | 7.51 | 0.587 |
| Classical / Kernel / Tree | Random Forest | 5.06 | 6.96 | 0.645 |
| Classical / Kernel / Tree | Support Vector Regression (RBF) | 4.99 | 7.14 | 0.627 |
| Classical / Kernel / Tree | Extra Trees | 4.95 | 6.86 | 0.655 |
| Classical / Kernel / Tree | **Histogram Gradient Boosting** | **4.83** | **6.71** | **0.670** |
| Gradient Boosting | LightGBM + XGBoost + CatBoost Mean Ensemble | 4.88 | 6.71 | 0.670 |
| Temporal Deep Learning | **Validation-Weighted Ensemble (TCN + GRU + LSTM + PLS)** | **4.50** | **5.98** | **0.690** |

## Project Structure

```text
vitaldb-eeg-depth-of-anesthesia/
├── eeg_bis/
│   ├── common.py                                    # VitalDB tracks, columns & I/O helpers
│   └── another_preprocessing.py                     # DWT denoising, PLZC/PE, Welch PSD & 83-feature extractor
├── download_vitaldb.py                              # Download synchronized 128 Hz EEG1/EEG2/BIS/SQI cases
├── build_features.py                                # Multi-process feature table builder -> data/processed/features.csv
├── train_classical_models.py                        # Train & serialize 5 sklearn pipelines -> results/models/*.joblib
├── train.ipynb                                      # Single-case EEG, DWT, PLZC/PE, Welch PSD walkthrough
├── train_load_best_models_with_markdown.ipynb       # Evaluate 5 tuned classical/tree pipelines on unseen patients
├── train_boosting_models_with_markdown.ipynb        # LightGBM, XGBoost (CUDA), CatBoost (CUDA) & Mean Ensemble
├── train_stronger_temporal_models_with_markdown.ipynb # PLS, TCN, GRU, LSTM (PyTorch CUDA) & Weighted Ensemble
├── Depth_of_Anesthesia_Estimation_from_Two_Channel_VitalDB_EEG.pdf  # Full IEEE-format research paper
├── assets/model_benchmark.png                       # Unseen-patient model comparison chart
├── tests/test_eeg_bis.py                            # Unit tests (Kaspar-Schuster LZC, DWT, PSD, 83 features)
├── requirements.txt
└── .github/workflows/ci.yml
```

## Quickstart (End-to-End Reproducibility)

### 1. Environment setup

```bash
python -m venv .venv
.\.venv\Scripts\activate  # Windows PowerShell

# Install PyTorch CUDA for GPU training (TCN / GRU / LSTM / XGBoost / CatBoost)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

### 2. Download VitalDB data, extract features, and train classical baselines

```bash
# 1. Download surgical cases from VitalDB (use --max-cases 48 to reproduce full paper scale)
python download_vitaldb.py --max-cases 10

# 2. Extract 83 wavelet-complexity-spectral features in parallel
python build_features.py --workers 4

# 3. Train and save the 5 scikit-learn pipelines to results/models/
python train_classical_models.py
```

### 3. Run the Jupyter Notebooks

```bash
python -m ipykernel install --user --name vitaldb-eeg --display-name "VitalDB EEG (.venv)"
jupyter lab
```

Open any of the 4 notebooks with the `VitalDB EEG (.venv)` kernel and run all cells end-to-end.

## Running Unit Tests

```bash
python -m unittest discover -s tests -v
```

## License

Released under the [MIT License](LICENSE).
