"""Confusion-matrix figures of LightGBM (no FS) -> results/figs/fig_cm_2_8.png, fig_cm_34.png (Appendix).

    python code/paper/cmfigs.py      # from the repository root, after the CV grid
"""
import os
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
os.makedirs('results/figs', exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'savefig.dpi': 600, 'font.size': 16})
def cm(t):
    c = np.load(f'results/cv/task{t}/none__lgbm/confusion.npy'); c = c.sum(0) if c.ndim == 3 else c
    return c / c.sum(1, keepdims=True) * 100
def draw(ax, r, labels, lo, fmt, fs, title=None, xl='Predicted class', yl='True class', rot=45):
    ax.imshow(r, cmap='Blues', vmin=0, vmax=100)
    for i in range(len(r)):
        for j in range(len(r)):
            if r[i, j] >= lo: ax.text(j, i, fmt % r[i, j], ha='center', va='center', fontsize=fs, color='white' if r[i, j] > 50 else '#222')
    ax.set_xticks(range(len(r)), labels, rotation=rot, ha='right' if rot == 45 else 'center', rotation_mode='anchor' if rot == 45 else 'default')
    ax.set_yticks(range(len(r)), labels); ax.set_xlabel(xl); ax.set_ylabel(yl)
    for s in ax.spines.values(): s.set_visible(False)
    ax.tick_params(length=0)
    if title: ax.set_title(title)
fam8 = ['Benign', 'Brute-force', 'DDoS', 'DoS', 'Mirai', 'Recon', 'Spoofing', 'Web-based']
fig, axs = plt.subplots(1, 2, figsize=(17, 8), gridspec_kw={'width_ratios': [1, 1.6]}, layout='constrained')
draw(axs[0], cm(2), ['Benign', 'Attack'], 0.5, '%.1f', 20, '(a) 2 classes')
draw(axs[1], cm(8), fam8, 0.5, '%.1f', 13, '(b) 8 classes')
fig.savefig('results/figs/fig_cm_2_8.png')
from omegaconf import OmegaConf; import sys; sys.path.insert(0, 'code'); from libs.data import LABEL_TO_8 as fam, load_task
cfg = OmegaConf.load('results/cv/task2/none__lgbm/.hydra/config.yaml')
names = load_task(cfg.data.path, 34, cfg.get('drop_window', True))[2]
order_f = ['Benign', 'BruteForce', 'DDoS', 'DoS', 'Mirai', 'Recon', 'Spoofing', 'Web']
order = sorted(range(len(names)), key=lambda i: (order_f.index(fam[names[i]]), names[i]))
r = cm(34)[np.ix_(order, order)]; lab = [names[i] for i in order]
fig, ax = plt.subplots(figsize=(19, 19), layout='constrained')
draw(ax, r, lab, 1, '%.0f', 11, None, 'Predicted class', 'True class', rot=90)
fl = [fam[l] for l in lab]
for k in range(1, len(fl)):
    if fl[k] != fl[k-1]: ax.axhline(k - .5, color='grey', lw=1); ax.axvline(k - .5, color='grey', lw=1)
fig.savefig('results/figs/fig_cm_34.png')
print('ok', len(lab))
