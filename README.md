# Raman Spectra: PLSR-VIP–SVR and SHAP

Reproducible Python implementation of the Raman spectral modeling workflow: SNV and first-derivative Savitzky–Golay preprocessing, fixed SPXY sample partitioning, PLSR-VIP feature selection, SVR-RBF regression, model validation, Williams applicability-domain analysis, and SHAP interpretation.

## Repository contents

| File | Purpose |
|---|---|
| `Code_S1.py` | Preprocessing, PLSR-VIP feature selection, SVR modeling, validation, independent testing, and applicability-domain analysis |
| `Code_S2.py` | Reproduction of the training split and final model, SHAP analysis, cache management, and figure generation |
| `requirements.txt` | Package versions used for the verified run |
| `LICENSE` | MIT license for the code |

## Input data

The input file `51样建模数据.xlsx` is **not included in this repository**. Place an authorized local copy beside `Code_S1.py` and `Code_S2.py` before running the workflow.

After loading with `pandas.read_excel`, the DataFrame must contain **275 rows and 52 columns**, arranged as follows:

1. The first column contains 274 Raman shift values in ascending order from 52.6355 to 1196.89 cm⁻¹ (approximately 50–1200 cm⁻¹; `float`), followed by the response label `无定形含量` in the last row.
2. The remaining 51 columns correspond to the 51 samples, with sample IDs as column headers. Their first 274 entries contain raw Raman intensities (`float`), and their last entries contain amorphous content values (wt.%, `float`).

The `.gitignore` file excludes this dataset to prevent accidental publication.

## Environment

The verified environment is Python 3.9.6 with the following package versions:

| Package | Version |
|---|---|
| numpy | 1.26.4 |
| pandas | 2.2.2 |
| openpyxl | 3.1.5 |
| scipy | 1.13.1 |
| scikit-learn | 1.4.2 |
| shap | 0.45.1 |
| matplotlib | 3.8.4 |

Install the dependencies with:

```bash
python -m pip install -r requirements.txt
```

## Run

Run the scripts from the repository directory in this order:

```bash
python Code_S1.py
python Code_S2.py
```

The SPXY implementation is deterministic and does not require a random seed. With unchanged input data, preprocessing, original sample order, and `test_size = 0.20`, both scripts reproduce the same 41 training samples and 10 test samples in the same output order. Reordering only the displayed test rows does not affect the metrics, provided each sample remains correctly paired with its observed and predicted values.

- `Code_S1.py` prints the preprocessing, validation, independent-test, Y-randomization, Tropsha, and Williams applicability-domain results.
- `Code_S2.py` loads a valid SHAP cache when available; otherwise, it recomputes the SHAP values and creates `shap_cache_bg41.npz`. The cache is not included in the repository.
- After changing the input data, feature-selection settings, or SVR hyperparameters, delete `shap_cache_bg41.npz` before rerunning `Code_S2.py`.
- Code S2 uses Matplotlib's non-interactive `Agg` backend and saves the figures in the current directory.

Generated figures:

- `shap_stable_beeswarm_bg41.png` and `shap_stable_beeswarm_bg41.tif`
- `shap_stable_dependence_bg41.png`
- `shap_stable_waterfall_bg41.png`

## Expected main results

Using the stated environment and the same input workbook, the verified run gives:

| Result | Value |
|---|---:|
| Selected wavenumbers (`NB`) | 97 |
| LOO `Q2_loo` | 0.6402 |
| Pooled 5-fold `Q2_5f` | 0.5550 |
| Test `R2_test` | 0.9165 |
| Test `RMSEP` | 5.293 |
| Test `RPD` | 3.648 |
| Test `RPIQ` | 6.744 |
| SHAP additivity error | 2.13e-14 |

The fixed test-sample order is:

```text
FA-F3, FA-F6, FA-F8, FA-F14, FA-F15, GGBS1, GGBS2, GP2, MK2, CCGP1
```

The six most important mean absolute SHAP contributors are the wavenumbers at 52.6, 57.1, 61.6, 66.0, 472.0, and 467.8 cm⁻¹.

The random-seed protocols are fixed in the scripts. Different dependency versions, BLAS backends, or operating systems may cause small differences in the last displayed digits.

## Data and license

The source code is released under the MIT License. The input dataset is not distributed with this repository and is not covered by the repository license.
