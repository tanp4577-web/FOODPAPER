"""Figure 6: published methods vs FreshCheck. (a) published protocol, red meat; (b) new capture sessions, same five fold assignments."""
import json, sys, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#666', 'xtick.color': '#333', 'ytick.color': '#333'})
THEIRS_PUB, THEIRS, OURS = '#c9ccd1', '#8b929c', '#1f3a5f'
S = json.load(open(sys.argv[1])); out = sys.argv[2]
fig, (a, b) = plt.subplots(1, 2, figsize=(8.2, 3.9), gridspec_kw={'width_ratios': [1.35, 1]}, sharey=True)
# (a) published protocol
lab = ['Elangovan\net al.\n(2024)', 'Abd Elfattah\net al.\n(2025)', 'Büyük-\narıkan\n(2024)', 'Külcü &\nB. Külcü\n(2026)', 'Külcü\nensemble,\nour reimpl.', 'FreshCheck\n(ours)']
val = [96.60, 98.51, 98.90, 99.78, 98.89, 99.78]; col = [THEIRS_PUB] * 4 + [THEIRS, OURS]
x = np.arange(6); a.bar(x, val, 0.68, color=col, edgecolor='white', linewidth=1.5, zorder=3)
for i, v in enumerate(val): a.text(i, v + 0.25, f'{v:.2f}', ha='center', fontsize=7.8, color='#222')
a.set_xticks(x); a.set_xticklabels(lab, fontsize=7.2); a.set_ylim(85, 101.8); a.set_ylabel('Accuracy (%)')
a.set_title('(a) Published protocol: fixed split / image-level folds\nred meat; images from the same session in train and test', fontsize=8.5, loc='left')
a.axvline(3.5, color='#bbb', lw=0.8, ls=':'); a.text(1.5, 101.0, 'as published', ha='center', fontsize=7.5, color='#555', style='italic'); a.text(4.5, 101.0, 'run in this study', ha='center', fontsize=7.5, color='#555', style='italic')
# (b) new capture sessions, per-seed paired
pos = {'meat': 0, 'poultry': 1.25}; names = {'meat': 'Red meat\n(3 classes)', 'poultry': 'Chicken breast\n(2 classes)'}
for ds, p in pos.items():
    ps = S[ds]['per_seed']; k = np.array([r['Kulcu'] for r in ps]) * 100; f = np.array([r['FreshCheck'] for r in ps]) * 100
    for xx, v, c in ((p - 0.2, k, THEIRS), (p + 0.2, f, OURS)):
        b.bar(xx, v.mean(), 0.36, color=c, edgecolor='white', linewidth=1.5, zorder=3, yerr=v.std(), capsize=3, error_kw=dict(lw=1, ecolor='#222', zorder=4))
    for kk, ff in zip(k, f): b.plot([p - 0.2, p + 0.2], [kk, ff], color='#e0a030', lw=0.9, marker='o', ms=3.2, zorder=5, alpha=0.9)
    dm = S[ds]['diff']; lo, hi = S[ds]['diff_ci95']
    b.text(p, max(f.max(), k.max()) + 1.0, f'+{dm*100:.1f} points\n(95% CI {lo*100:.1f} to {hi*100:.1f})', ha='center', fontsize=7.6, color='#222')
    b.text(p - 0.2, 85.6, f'{k.mean():.1f}', ha='center', fontsize=7.6, color='white', zorder=6, fontweight='bold')
    b.text(p + 0.2, 85.6, f'{f.mean():.1f}', ha='center', fontsize=7.6, color='white', zorder=6, fontweight='bold')
b.set_xticks(list(pos.values())); b.set_xticklabels([names[d] for d in pos], fontsize=7.8); b.set_xlim(-0.6, 1.85)
b.set_title('(b) New capture sessions held out\nsame five fold assignments for both methods', fontsize=8.5, loc='left')
from matplotlib.patches import Patch; from matplotlib.lines import Line2D
fig.legend(handles=[Patch(color=THEIRS_PUB, label='Published result'), Patch(color=THEIRS, label='Külcü ensemble, our reimplementation'),
                    Patch(color=OURS, label='FreshCheck (this study)'), Line2D([], [], color='#e0a030', marker='o', ms=3.2, lw=0.9, label='One fold assignment (paired)')],
           loc='lower center', ncol=4, fontsize=7.4, frameon=False, bbox_to_anchor=(0.5, -0.01))
for ax in (a, b): ax.grid(axis='y', color='#e8e8e8', lw=0.6, zorder=0)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(out + '.png', dpi=300); fig.savefig(out + '.pdf'); fig.savefig(out + '.tif', dpi=600, pil_kwargs={'compression': 'tiff_lzw'}); print('ok')
