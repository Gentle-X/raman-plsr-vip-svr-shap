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

The workbook must contain 51 rows and 275 numeric columns in this order:

1. Sample ID (`str`).
2. Raman spectra at 273 wavenumbers from 1800 to 30.18 cm⁻¹ in descending order (`float`).
3. Amorphous content response in wt.% (`float`).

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
