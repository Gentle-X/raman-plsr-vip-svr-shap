# Raman Spectra: PLSR-VIP-SVR and SHAP

Code for the manuscript: **Rapid quantification of amorphous content in supplementary cementitious materials using Raman spectroscopy and chemometrics**.

Reproducible Python implementation of the Raman spectral modeling workflow: SNV and first-derivative Savitzky-Golay preprocessing, fixed SPXY sample partitioning, PLSR-VIP feature selection, SVR-RBF regression, model validation, Williams applicability-domain analysis, and SHAP interpretation.

## Repository contents

| File | Purpose |
|---|---|
| `Code_S1.py` | Preprocessing, PLSR-VIP feature selection, SVR modeling, validation, independent testing, and applicability-domain analysis |
| `Code_S2.py` | Reproduction of the training split and final model, SHAP analysis, cache management, and beeswarm / dependence / waterfall figure generation |
| `requirements.txt` | Package versions used for the verified run |
| `LICENSE` | MIT license for the code |

## Input data

The raw Raman spectral data are not included in this repository because they form part of an ongoing research project and will be used in further studies. The code is provided for transparency and methodological review; the exact numerical results cannot be regenerated from this repository alone.

Data availability: the raw Raman spectral data may be made available from the corresponding author upon reasonable request.

Users with authorized access to the original dataset can run the workflow by placing the input workbook in the repository directory, using the filename and workbook structure specified in the scripts.

## Environment

The verified environment is Python 3.9.6 with the following package versions:

| Package | Version |
|---|---|
| numpy | 2.0.2 |
| pandas | 2.3.3 |
| openpyxl | 3.1.5 |
| scipy | 1.13.1 |
| scikit-learn | 1.6.1 |
| shap | 0.46.0 |
| matplotlib | 3.9.4 |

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

- Both scripts lock the optimal model hyperparameters determined via LOOCV and the two-stage grid search reported in Section 3.3 of the manuscript (`LVs = 3` for PLSR-VIP; `C = 200`, `gamma = 'scale'`, `epsilon = 0.1` for SVR-RBF).
- `Code_S1.py` prints the preprocessing, validation, independent-test, Y-randomization, and Williams applicability-domain results.
- `Code_S2.py` loads a valid SHAP cache when available; otherwise, it recomputes the SHAP values and creates `shap_cache_bg41.npz`. The cache is not included in the repository.
- After changing the input data, feature-selection settings, or SVR hyperparameters, delete `shap_cache_bg41.npz` before rerunning `Code_S2.py`.
- `Code_S2.py` uses Matplotlib's non-interactive `Agg` backend and saves `shap_stable_beeswarm_bg41.png/.tif`, `shap_stable_dependence_bg41.png`, `shap_stable_waterfall_bg41.png` (`FA-C3`, `FA-F12`, `SF2`), and `shap_stable_waterfall_extra3_bg41.png` (`NP-Y`, `GP1`, `GGBS4`) in the current directory.

## Expected main results

Using the stated environment and the same input workbook, the verified run gives:

| Result | Value |
|---|---|
| Selected wavenumbers (`NB`) | 97 |
| LOO `Q2_loo` | 0.6383 |
| Prediction `R2_p` | 0.9165 |
| `RMSEP` | 5.293 wt% |
| `RPD` | 3.648 |
| SHAP additivity error | 2.84e-14 |

Using the same input data and preprocessing, the deterministic SPXY partition yields 41 training samples and 10 test samples. The test samples are reported in the following order: FA-F3, FA-F6, FA-F8, FA-F14, FA-F15, GGBS1, GGBS2, GP2, MK2, CCGP1.

The six most important mean absolute SHAP contributors are the wavenumbers at 52.6, 57.1, 61.6, 66.0, 472.0, and 467.8 cm⁻¹.

The random-seed protocols are fixed in the scripts. Different dependency versions, BLAS backends, or operating systems may cause small differences in the last displayed digits.

## Data and license

The source code is released under the MIT License. The input dataset is not distributed with this repository and is not covered by the repository license.
