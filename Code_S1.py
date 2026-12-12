# -*- coding: utf-8 -*-
"""
=============================================================================
Raman spectra of SCM raw materials -> amorphous-content SVR-RBF prediction model
=============================================================================
Data:           raman_scm_dataset.xlsx (51 samples, 274 Raman shifts + amorphous content)
Preprocessing:  SNV -> first-derivative Savitzky-Golay (window=15, polyorder=2, deriv=1)
Split:          standard SPXY (Galvao et al., 2005), train/test = 41/10
Features:       PLSR (n_components=3, selected by LOOCV min RMSECV, Sec. 3.3) -> VIP > 1.0 -> 97 bands
Model:          SVR-RBF, C=200, gamma='scale', epsilon=0.1 (selected via two-stage grid search, Sec. 3.3)
Validation:     LOO and 20-repeat 5-fold CV, independent test set, Y-randomization
                (100 runs, real + permuted co-regression, SIMCA-P style),
                Golbraikh-Tropsha criteria, Williams applicability domain
=============================================================================
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import savgol_filter
from scipy.spatial.distance import cdist
from sklearn.cross_decomposition import PLSRegression
from sklearn.model_selection import KFold, LeaveOneOut
from sklearn.svm import SVR

# ====== 1. Data loading ======
df = pd.read_excel('raman_scm_dataset.xlsx')
names = df.columns[1:].tolist()
raw_X = df.iloc[:274, 1:].values.astype(float).T
raw_Y = df.iloc[274, 1:].values.astype(float)


# ====== 2. Preprocessing: SNV -> SG1 ======
def snv(X: np.ndarray) -> np.ndarray:
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-12)


X_prep = savgol_filter(snv(raw_X), 15, 2, 1, axis=1)


# ====== 3. Standard SPXY split (no sorting, deterministic order) ======
def standard_spxy(X: np.ndarray, y: np.ndarray, test_size: float = 0.20):
    n = X.shape[0]
    n_test = int(np.round(n * test_size))
    dX = cdist(X, X, metric='euclidean')
    if dX.max() > 0:
        dX /= dX.max()
    dy = cdist(y.reshape(-1, 1), y.reshape(-1, 1), metric='euclidean')
    if dy.max() > 0:
        dy /= dy.max()
    D = dX + dy
    idx_all = list(range(n))
    i1, i2 = map(int, np.unravel_index(np.argmax(D), D.shape))
    train_idx = [i1, i2]
    train_set = {i1, i2}
    for _ in range(n - n_test - 2):
        rem = [i for i in idx_all if i not in train_set]
        sub_D = D[np.ix_(rem, train_idx)]
        next_idx = rem[int(np.argmax(np.min(sub_D, axis=1)))]
        train_idx.append(next_idx)
        train_set.add(next_idx)
    test_idx = [i for i in idx_all if i not in train_set]
    return train_idx, test_idx


tr_idx, ts_idx = standard_spxy(X_prep, raw_Y, 0.20)
X_tr, y_tr = X_prep[tr_idx], raw_Y[tr_idx]
X_ts, y_ts = X_prep[ts_idx], raw_Y[ts_idx]

# ====== 4. PLSR-VIP feature selection (LVs=3 locked by LOOCV min RMSECV, VIP>1.0) ======
pls = PLSRegression(n_components=3, max_iter=10000)
pls.fit(X_tr, y_tr)
t, w, q = pls.x_scores_, pls.x_weights_, pls.y_loadings_
p, h = w.shape
s = np.diag(t.T @ t @ q.T @ q).reshape(h, -1)
s_sum = float(np.sum(s))
vip = np.zeros(p)
for i in range(p):
    wt = np.array([(w[i, j] / np.linalg.norm(w[:, j])) ** 2 for j in range(h)])
    vip[i] = float(np.sqrt(p * (s.T @ wt).item() / s_sum))
mask = vip > 1.0
X_tr_s, X_ts_s = X_tr[:, mask], X_ts[:, mask]
NB = int(mask.sum())

# ====== 5. Final SVR-RBF model (optimal hyperparameters from two-stage grid search) ======
C, GAMMA, EPS = 200, 'scale', 0.1


def make_svr() -> SVR:
    return SVR(C=C, kernel='rbf', gamma=GAMMA, epsilon=EPS, cache_size=500)


svr = make_svr()
svr.fit(X_tr_s, y_tr)
sv_pct = len(svr.support_) / len(y_tr) * 100

# Training-set fit
yh_tr = svr.predict(X_tr_s)
SST_tr = np.sum((y_tr - y_tr.mean()) ** 2)
R2_fit = 1 - np.sum((y_tr - yh_tr) ** 2) / SST_tr
RMSEF = np.sqrt(np.mean((y_tr - yh_tr) ** 2))

# LOO cross-validation (shared by Q2_loo and the Williams y-axis)
loo = LeaveOneOut()
pred_loo = np.zeros(len(y_tr))
for tri, vai in loo.split(X_tr_s):
    m = make_svr()
    m.fit(X_tr_s[tri], y_tr[tri])
    pred_loo[vai] = m.predict(X_tr_s[vai])
Q2_loo = 1 - np.sum((y_tr - pred_loo) ** 2) / SST_tr
RMSECV = np.sqrt(np.mean((y_tr - pred_loo) ** 2))

# 5-fold cross-validation (20 rep x 5 fold, pooled OOF)
N_REP_5F = 20
KFOLD_SEED = 1000
at, ap = [], []
for rep in range(N_REP_5F):
    kf = KFold(5, shuffle=True, random_state=KFOLD_SEED + rep)
    for tri, vai in kf.split(X_tr_s):
        m = make_svr()
        m.fit(X_tr_s[tri], y_tr[tri])
        at.extend(y_tr[vai].tolist())
        ap.extend(m.predict(X_tr_s[vai]).tolist())
yt5, yp5 = np.array(at), np.array(ap)
Q2_5f = 1 - np.sum((yt5 - yp5) ** 2) / np.sum((yt5 - y_tr.mean()) ** 2)

# Independent test set
yh_ts = svr.predict(X_ts_s)
SST_ts = np.sum((y_ts - y_ts.mean()) ** 2)
R2_test = 1 - np.sum((y_ts - yh_ts) ** 2) / SST_ts
RMSEP = np.sqrt(np.mean((y_ts - yh_ts) ** 2))
RPD = np.std(y_ts, ddof=1) / RMSEP      # ddof=1 (unbiased sample std)
RPIQ = (np.percentile(y_ts, 75) - np.percentile(y_ts, 25)) / RMSEP

# ====== 6. Y-randomization test (100 runs, real + permuted co-regression) ======
N_PERM = 100
r2_p = np.zeros(N_PERM)
q2_p = np.zeros(N_PERM)
ab = np.zeros(N_PERM)
for i in range(N_PERM):
    rng = np.random.RandomState(42 + i)
    yp = rng.permutation(y_tr.copy())
    ab[i] = abs(np.corrcoef(y_tr, yp)[0, 1])
    m = make_svr()
    m.fit(X_tr_s, yp)
    yhp = m.predict(X_tr_s)
    SSTp = np.sum((yp - yp.mean()) ** 2)
    r2_p[i] = 1 - np.sum((yp - yhp) ** 2) / SSTp
    pp = np.zeros(len(y_tr))
    for tri, vai in loo.split(X_tr_s):
        m2 = make_svr()
        m2.fit(X_tr_s[tri], yp[tri])
        pp[vai] = m2.predict(X_tr_s[vai])
    q2_p[i] = 1 - np.sum((yp - pp) ** 2) / SSTp
_, R2_int, _, _, _ = stats.linregress(np.r_[[1.], ab], np.r_[[R2_fit], r2_p])
_, Q2_int, _, _, _ = stats.linregress(np.r_[[1.], ab], np.r_[[Q2_loo], q2_p])

# ====== 7. Golbraikh-Tropsha criteria (per G&T 2002) ======
yo, yp2 = y_ts, yh_ts
yo_m, yp_m = yo.mean(), yp2.mean()
# squared correlation coefficient (G&T definition, denoted r2_test)
r2_test = (np.sum((yo - yo_m) * (yp2 - yp_m))) ** 2 / (
    np.sum((yo - yo_m) ** 2) * np.sum((yp2 - yp_m) ** 2)
)
k = np.sum(yo * yp2) / np.sum(yp2 ** 2)     # k  : y    = k * yhat
kp = np.sum(yo * yp2) / np.sum(yo ** 2)     # k' : yhat = k' * y
R02 = 1 - np.sum((yo - k * yp2) ** 2) / np.sum((yo - yo_m) ** 2)
R0p2 = 1 - np.sum((yp2 - kp * yo) ** 2) / np.sum((yp2 - yp_m) ** 2)
cc1 = (r2_test - R02) / r2_test
cc2 = (r2_test - R0p2) / r2_test
tropsha_pass = all([
    Q2_loo > 0.5,          # precondition
    r2_test > 0.6,
    0.85 <= k <= 1.15,
    0.85 <= kp <= 1.15,
    abs(cc1) < 0.1,
    abs(cc2) < 0.1,
    abs(R02 - R0p2) < 0.3,
])

# ====== 8. Williams applicability domain (PLS latent space, with intercept) ======
T_tr = pls.x_scores_
T_ts = pls.transform(X_ts)
ntr, nte = len(y_tr), len(y_ts)
A_tr = np.column_stack([T_tr, np.ones(ntr)])           # A = [T, 1]
A_ts = np.column_stack([T_ts, np.ones(nte)])
Xi = np.linalg.pinv(A_tr.T @ A_tr + 1e-10 * np.eye(A_tr.shape[1]))
h_tr = np.diag(A_tr @ Xi @ A_tr.T)
h_ts = np.array([r @ Xi @ r.T for r in A_ts])
h_star = 3 * (h + 1) / ntr                             # 3*(3+1)/41 = 0.2927

# y-axis: training = LOO residuals, test = final-model residuals, divided by sigma_LOO
sig_loo = np.std(y_tr - pred_loo, ddof=1)
res_std_tr = (y_tr - pred_loo) / sig_loo
res_std_ts = (y_ts - yh_ts) / sig_loo
h_all = np.r_[h_tr, h_ts]
res_all = np.r_[res_std_tr, res_std_ts]
# logical OR: a sample exceeding both thresholds is not double-counted
n_outliers = int(np.sum((np.abs(res_all) > 3) | (h_all > h_star)))

# ====== 9. Results output ======
print('=' * 64)
print(f'Final model: SVR-RBF  C={C}  gamma={GAMMA}  epsilon={EPS}')
print(f'Features: VIP>1.0, NB={NB}  |  support vector ratio: {sv_pct:.1f}%')
print('-' * 64)
print(f'  R2_fit  = {R2_fit:.4f}    RMSEF  = {RMSEF:.3f}')
print(f'  Q2_loo  = {Q2_loo:.4f}    RMSECV = {RMSECV:.3f}')
print(f'  Q2_5f   = {Q2_5f:.4f}')
print(f'  R2_test = {R2_test:.4f}    RMSEP  = {RMSEP:.3f}')
print(f'  RPD     = {RPD:.3f}        RPIQ   = {RPIQ:.3f}')
print('-' * 64)
print(f'  R2_int  = {R2_int:.4f}  (threshold<0.4)  {"PASS" if R2_int < 0.4 else "FAIL"}')
print(f'  Q2_int  = {Q2_int:.4f}  (threshold<0.05) {"PASS" if Q2_int < 0.05 else "FAIL"}')
print('-' * 64)
print('  Tropsha criteria:')
print(f'    1. Q2_loo > 0.5      : {Q2_loo:.4f}       {"PASS" if Q2_loo > 0.5 else "FAIL"}')
print(f'    2. r2_test > 0.6     : {r2_test:.4f}       {"PASS" if r2_test > 0.6 else "FAIL"}')
print(f"    3. k  = y/yhat       : {k:.4f}       {'PASS' if 0.85 <= k <= 1.15 else 'FAIL'}")
print(f"    4. k' = yhat/y       : {kp:.4f}       {'PASS' if 0.85 <= kp <= 1.15 else 'FAIL'}")
print(f'    5. cc1 < 0.1         : {cc1:.4f}       {"PASS" if abs(cc1) < 0.1 else "FAIL"}')
print(f'    6. cc2 < 0.1         : {cc2:.4f}       {"PASS" if abs(cc2) < 0.1 else "FAIL"}')
print(f"    7. |R02-R0'2| < 0.3  : {abs(R02 - R0p2):.4f}       "
      f"{'PASS' if abs(R02 - R0p2) < 0.3 else 'FAIL'}")
print(f'    -> {"ALL PASS" if tropsha_pass else "FAIL"}')
print('-' * 64)
print(f'  Williams: h*={h_star:.4f}  sum(h_tr)={h_tr.sum():.4f}  '
      f'h_tr_max={h_tr.max():.4f}  h_ts_max={h_ts.max():.4f}')
print(f'            sigma_LOO={sig_loo:.4f}  max|rstd|_tr={np.abs(res_std_tr).max():.4f}  '
      f'max|rstd|_te={np.abs(res_std_ts).max():.4f}')
print(f'            outliers={n_outliers}/51  {"0%" if n_outliers == 0 else ""}')
print(f'  max standardized residual over all 51 samples = {np.abs(res_all).max():.4f}')
print('=' * 64)
print('\nPer-sample test-set predictions:')
print(f'{"Sample":<10} {"Measured":>8} {"Predicted":>9} {"Residual":>8} {"Std resid":>11}')
for j, idx in enumerate(ts_idx):
    print(f'{names[idx]:<10}{y_ts[j]:>9.2f}{yh_ts[j]:>9.2f}'
          f'{y_ts[j] - yh_ts[j]:>9.2f}{res_std_ts[j]:>12.3f}')
