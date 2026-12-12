# -*- coding: utf-8 -*-
"""
SHAP interpretability analysis (KernelExplainer, background = all 41 training samples)
=============================================================================
Using the same data loading, preprocessing, SPXY split, PLSR-VIP feature selection
(LVs=3 locked by LOOCV min RMSECV), and final SVR-RBF model (C=200, gamma='scale',
epsilon=0.1, Section 3.3) as Code S1, compute Kernel SHAP values for the 41 training
samples and plot:
  1. Beeswarm plot (top 20 bands by mean |SHAP|)
  2. Dependence plots (top 6 bands, second-order polynomial trend lines)
  3. Primary waterfall plots (Lowest FA-C3 / Medium FA-F12 / Highest SF2, top 10 bands)
  4. Supplemental waterfall plots (Calcite-rich NP-Y / Waste glass GP1 / Ca-rich slag GGBS4)
Parameters: nsamples = 2 x NB + 2048 = 2242, l1_reg = 0, random seed = 42
Outputs:    shap_stable_beeswarm_bg41.png/.tif, shap_stable_dependence_bg41.png,
            shap_stable_waterfall_bg41.png, shap_stable_waterfall_extra3_bg41.png,
            shap_cache_bg41.npz (SHAP value cache)
=============================================================================
"""
import os
import platform
import random
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.cm import ScalarMappable
from matplotlib.colors import ListedColormap, Normalize
import numpy as np
import pandas as pd
import scipy
import shap
import sklearn
from scipy.signal import savgol_filter
from scipy.spatial.distance import cdist
from sklearn.cross_decomposition import PLSRegression
from sklearn.svm import SVR

rcParams['font.family'] = 'Arial'
rcParams['axes.unicode_minus'] = False
rcParams['font.size'] = 10

CACHE = 'shap_cache_bg41.npz'
NS_RULE = lambda p: 2 * p + 2048
L1_REG = 0
SEED = 42

print(f'[env] python={platform.python_version()} numpy={np.__version__} '
      f'pandas={pd.__version__} scipy={scipy.__version__} '
      f'sklearn={sklearn.__version__} shap={shap.__version__} '
      f'matplotlib={matplotlib.__version__}')

# ===== 1. Data loading, preprocessing, SPXY split, and final model =====
df = pd.read_excel('raman_scm_dataset.xlsx')
raw_X = df.iloc[:274, 1:].values.astype(float).T
raw_Y = df.iloc[274, 1:].values.astype(float)
wl = df.iloc[:274, 0].values.astype(float)


def snv(X: np.ndarray) -> np.ndarray:
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-12)


X_prep = savgol_filter(snv(raw_X), 15, 2, 1, axis=1)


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
names_tr = [df.columns[1:][i] for i in tr_idx]

# Lock optimal hyperparameters from Section 3.3 (LVs=3; SVR C=200, gamma='scale', epsilon=0.1)
pls = PLSRegression(n_components=3, max_iter=10000)
pls.fit(X_tr, y_tr)
t, w, q = pls.x_scores_, pls.x_weights_, pls.y_loadings_
p, h = w.shape
vip = np.zeros(p)
s = np.diag(t.T @ t @ q.T @ q).reshape(h, -1)
s_sum = float(np.sum(s))
for i in range(p):
    wt = np.array([(w[i, j] / np.linalg.norm(w[:, j])) ** 2 for j in range(h)])
    vip[i] = float(np.sqrt(p * (s.T @ wt).item() / s_sum))

mask = vip > 1.0
X_tr_s = X_tr[:, mask]
sel_wn = wl[mask]
NB = X_tr_s.shape[1]
NS = NS_RULE(NB)
print(f'n_train={len(y_tr)} bg=all({len(y_tr)}) NB={NB} nsamples={NS} l1_reg={L1_REG} shap={shap.__version__}')

random.seed(SEED)
np.random.seed(SEED)
C, GAMMA, EPS = 200, 'scale', 0.1
svr = SVR(C=C, kernel='rbf', gamma=GAMMA, epsilon=EPS, cache_size=500)
svr.fit(X_tr_s, y_tr)
yh_tr = svr.predict(X_tr_s)

# ===== 2. Kernel SHAP computation and cache validation =====
need_compute = True
required_keys = {'shap_vals', 'expected_value', 'nsamples', 'l1_reg', 'shap_ver', 'bg'}
if os.path.exists(CACHE):
    try:
        with np.load(CACHE, allow_pickle=True) as _d:
            keys = set(_d.keys())
            if required_keys.issubset(keys):
                ev = float(np.asarray(_d['expected_value']).item())
                ns_cached = int(np.asarray(_d['nsamples']).item())
                l1_cached = str(np.asarray(_d['l1_reg']).item())
                ver_cached = str(np.asarray(_d['shap_ver']).item())
                bg_cached = str(np.asarray(_d['bg']).item())
                if (np.isfinite(ev)
                        and ns_cached == NS
                        and l1_cached in ('0', '0.0')
                        and ver_cached == shap.__version__
                        and bg_cached == 'all41'
                        and _d['shap_vals'].shape == (len(y_tr), NB)):
                    shap_vals = np.array(_d['shap_vals'], copy=True)
                    base_val = ev
                    need_compute = False
                    print(f'Loaded valid cache {CACHE}')
                    print(f'Cache metadata: bg={bg_cached}  shap_ver={ver_cached}  shap_vals.shape={shap_vals.shape}')
                else:
                    print('Cache metadata mismatch, recomputing SHAP')
            else:
                print('Cache missing required metadata fields, recomputing SHAP')
    except (KeyError, ValueError, TypeError, OSError) as exc:
        print(f'Cache read failed ({exc}), recomputing SHAP')

if need_compute:
    X_bg = X_tr_s                              # all 41 training samples as background
    explainer = shap.KernelExplainer(svr.predict, X_bg)
    print(f'Computing Kernel SHAP: bg=all41, {len(y_tr)}x{NB}, nsamples={NS} ...')
    shap_vals = explainer.shap_values(X_tr_s, silent=True, nsamples=NS, l1_reg=L1_REG)
    if isinstance(shap_vals, list):
        shap_vals = shap_vals[0]
    base_val = float(np.atleast_1d(explainer.expected_value)[0])
    np.savez(CACHE, shap_vals=shap_vals, expected_value=base_val,
             nsamples=NS, l1_reg=L1_REG, shap_ver=shap.__version__, bg='all41')
    print(f'Saved cache {CACHE}, E[f]={base_val:.4f} (mean(pred)={yh_tr.mean():.4f})')

mean_abs = np.mean(np.abs(shap_vals), axis=0)
gap = np.max(np.abs(shap_vals.sum(axis=1) - (yh_tr - base_val)))
print(f'Additivity check max|SHAP.sum - (pred - base)| = {gap:.2e}')
order_all = np.argsort(-mean_abs)
print('Top 6 bands (mean|SHAP|):', [(f'{sel_wn[i]:.1f}', f'{mean_abs[i]:.4f}') for i in order_all[:6]])

# ===== 3. Beeswarm plot (top 20) =====
n_top = 20
order = order_all[:n_top]
top_wn = sel_wn[order]
top_shap = shap_vals[:, order]
top_feat = X_tr_s[:, order]

plt.close('all')
fig, ax = plt.subplots(figsize=(9, 7.5), dpi=200, facecolor='white')
cmap = ListedColormap(['#0080FF', '#3B8BFF', '#7695FF', '#B0A0FF',
                       '#D990D9', '#FF8080', '#FF5050', '#E00000'])
norm_c = Normalize(vmin=0, vmax=1)
rng_jitter = np.random.RandomState(SEED)
for fi in range(n_top):
    ypos = n_top - 1 - fi
    feat_vals, shap_i = top_feat[:, fi], top_shap[:, fi]
    fmin, fmax = feat_vals.min(), feat_vals.max()
    fnorm = (feat_vals - fmin) / (fmax - fmin + 1e-12)
    jitter = rng_jitter.normal(0, 0.16, len(feat_vals))
    ax.scatter(shap_i, ypos + jitter, c=cmap(norm_c(fnorm)),
               s=35, alpha=0.85, edgecolors='white', linewidths=0.3, zorder=3)
ax.set_yticks(range(n_top))
ax.set_yticklabels([f'{w:.1f}' for w in top_wn[::-1]], fontsize=9.5)
ax.axvline(0, color='#444444', linewidth=1.0, linestyle='--', zorder=2)
ax.set_xlabel('SHAP value (impact on model output, wt.%)', fontsize=10.5, labelpad=8)
ax.set_ylabel('Wavenumber (cm$^{-1}$)', fontsize=10.5, labelpad=8)
ax.set_title('SHAP Beeswarm Plot (Top 20, all-41 background)', fontsize=11.5, pad=12)
ax.set_ylim(-0.8, n_top - 0.2)
sm = ScalarMappable(cmap=cmap, norm=Normalize(vmin=0, vmax=1))
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, shrink=0.55, aspect=22, pad=0.03)
cbar.set_label('Feature value\n(normalized)', fontsize=9)
cbar.set_ticks([0, 0.5, 1])
cbar.set_ticklabels(['Low', 'Mid', 'High'])
ax.grid(axis='x', alpha=0.25, linewidth=0.5)
ax.tick_params(direction='out', top=False, right=False)
plt.subplots_adjust(left=0.12, right=0.88, top=0.92, bottom=0.10)
plt.savefig('shap_stable_beeswarm_bg41.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.savefig('shap_stable_beeswarm_bg41.tif', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print('Saved: shap_stable_beeswarm_bg41.png / .tif')

# ===== 4. Dependence plots (top 6) =====
top6 = order_all[:6]
top6_wn = sel_wn[top6]
fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), dpi=200)
for idx, k in enumerate(top6):
    ax = axes[idx // 3, idx % 3]
    fv, sv = X_tr_s[:, k], shap_vals[:, k]
    ax.scatter(fv, sv, c=y_tr, cmap='RdYlBu_r', s=45, edgecolors='white',
               linewidths=0.3, alpha=0.85, zorder=3)
    z = np.polyfit(fv, sv, 2)
    xs = np.linspace(fv.min(), fv.max(), 50)
    ax.plot(xs, np.polyval(z, xs), '--', color='#333', lw=1.2, alpha=0.6, zorder=2)
    ax.axhline(0, color='gray', lw=0.8, ls=':', zorder=1)
    ax.set_xlabel(f'Feature value ({top6_wn[idx]:.1f} cm$^{{-1}}$)', fontsize=9.5)
    ax.set_ylabel('SHAP value (wt.%)', fontsize=9.5)
    ax.set_title(f'#{idx + 1}  {top6_wn[idx]:.1f} cm$^{{-1}}$  (mean|SHAP|={mean_abs[k]:.3f})',
                 fontsize=10, fontweight='bold')
    ax.grid(True, alpha=0.2, lw=0.5)
cbar_ax = fig.add_axes([0.92, 0.15, 0.018, 0.7])
sm2 = plt.cm.ScalarMappable(cmap='RdYlBu_r', norm=plt.Normalize(vmin=y_tr.min(), vmax=y_tr.max()))
sm2.set_array([])
cbar = fig.colorbar(sm2, cax=cbar_ax)
cbar.set_label('Amorphous content (wt.%)', fontsize=9)
plt.subplots_adjust(left=0.06, right=0.90, top=0.99, bottom=0.07, wspace=0.28, hspace=0.38)
plt.savefig('shap_stable_dependence_bg41.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print('Saved: shap_stable_dependence_bg41.png')


# ===== 5. Waterfall plots (3 primary + 3 supplemental samples) =====
def plot_waterfall_group(sample_dict: dict, suptitle: str, out_path: str, n_bar: int = 10) -> None:
    """Plot a 3-panel horizontal SHAP waterfall comparison and save to disk."""
    fig, axes = plt.subplots(1, len(sample_dict), figsize=(15, 5.8), dpi=200)
    for si, (label, si_idx) in enumerate(sample_dict.items()):
        ax = axes[si]
        sv = shap_vals[si_idx]
        order_top = np.argsort(-np.abs(sv))[:n_bar]
        wn_labels = [f'{sel_wn[k]:.1f}' for k in order_top] + ['Other\nfeatures']
        vals_top = sv[order_top]
        remainder = sv.sum() - vals_top.sum()
        vals = np.concatenate([vals_top, [remainder]])
        n_all = len(vals)
        cumsum = base_val + np.concatenate([[0.0], np.cumsum(vals)])
        for i in range(n_all):
            c = '#d6604d' if vals[i] > 0 else '#4393c3'
            ax.barh(n_all - 1 - i, vals[i], left=cumsum[i], height=0.6,
                    color=c, edgecolor='white', lw=0.5)
        ax.axvline(base_val, color='#333', lw=1.2, ls='--', label=f'Base (E[f]) = {base_val:.1f} wt.%')
        ax.axvline(yh_tr[si_idx], color='#2166ac', lw=1.5, ls='-',
                   label=f'Predicted = {yh_tr[si_idx]:.1f} wt.%')
        ax.axvline(y_tr[si_idx], color='#b2182b', lw=1.5, ls=':',
                   label=f'Actual = {y_tr[si_idx]:.1f} wt.%')
        ax.set_yticks(range(n_all))
        ax.set_yticklabels(wn_labels[::-1], fontsize=8.5)
        ax.set_xlabel('Amorphous content (wt.%)', fontsize=9.5)
        ax.set_ylabel('Wavenumber (cm$^{-1}$)', fontsize=9.5)
        ax.set_title(f'{label} ({names_tr[si_idx]})\ny = {y_tr[si_idx]:.1f} wt.%',
                     fontsize=10, fontweight='bold')
        ax.legend(fontsize=7.5, loc='upper center', bbox_to_anchor=(0.5, -0.26), framealpha=0.9)
        ax.grid(axis='x', alpha=0.2, lw=0.5)
    fig.suptitle(suptitle, fontsize=12, fontweight='bold', y=1.03)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f'Saved: {out_path}')


sample_order = np.argsort(y_tr)
primary_samples = {
    'Lowest': sample_order[0],
    'Medium': names_tr.index('FA-F12'),
    'Highest': sample_order[-1],
}
extra_samples = {
    'Calcite-rich': names_tr.index('NP-Y'),
    'Waste glass': names_tr.index('GP1'),
    'Ca-rich slag': names_tr.index('GGBS4'),
}

plot_waterfall_group(
    primary_samples,
    'SHAP Waterfall Plots (Top 10 Features per Sample, all-41 background)',
    'shap_stable_waterfall_bg41.png',
)
plot_waterfall_group(
    extra_samples,
    'Supplemental SHAP Waterfall Plots (Mineral-Shift & Glass-Network Contrast, all-41 background)',
    'shap_stable_waterfall_extra3_bg41.png',
)

print('\nRepresentative samples:')
for label, idx in {**primary_samples, **extra_samples}.items():
    print(f'  {label}: {names_tr[idx]}, y={y_tr[idx]:.2f} wt.%, pred={yh_tr[idx]:.2f} wt.%')
print(f'Base value E[f] = {base_val:.4f} wt.%')
print('Done.')
