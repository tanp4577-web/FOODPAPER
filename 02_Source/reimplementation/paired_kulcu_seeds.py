"""FreshCheck vs the Kulcu reimplementation over all available fold assignments (seeds), same folds per seed.
Per-seed accuracies, mean +- SD, and a group bootstrap (capture blocks of 100; 5,000 resamples) on the per-image share of
correct predictions across seeds, as in rigor_checks.py. Usage: python paired_kulcu_seeds.py --rob .. --meat .. --poultry .. --kdir .. --out <json>"""
import argparse, os, re, json, warnings, numpy as np
warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
ap = argparse.ArgumentParser(); [ap.add_argument(a) for a in ('--rob', '--meat', '--poultry', '--kdir', '--out')]; A = ap.parse_args()
V2 = ['colour', 'colour_fine', 'mobilenetv3', 'g_l2', 'g_l3', 'g_l4', 'p_l2', 'p_l3', 'p_l4']
def inv(root, splits, pat):
    return [(m.group(1), int(m.group(2))) for sp in splits for f in sorted(os.listdir(os.path.join(root, sp))) for m in [re.match(pat, f)] if m]
def lr(): return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
R = {}
for name, root, splits, pat, ymap, spc in (('meat', A.meat, ('train', 'test'), r'^(FRESH|HALF-FRESH|SPOILED)-(\d+)-', {'FRESH': 0, 'HALF-FRESH': 1, 'SPOILED': 2}, 2),
                                           ('poultry', A.poultry, ('training', 'validation'), r'^(segar|busuk)_(\d+)\.jpe?g$', {'segar': 0, 'busuk': 1}, 1)):
    seeds = [s for s in range(5) if os.path.exists(os.path.join(A.kdir, f'reimpl_oof_{name}_seed{s}.npz')) and not np.isnan(np.load(os.path.join(A.kdir, f'reimpl_oof_{name}_seed{s}.npz'))['P']).any()]
    if not seeds: continue
    rows = inv(root, splits, pat); y = np.array([ymap[c] for c, _ in rows]); g = np.array([f'{c}-{n // 100}' for c, n in rows])
    F = dict(np.load(f'{A.rob}/features_{name}.npz')); F.update(np.load(f'{A.rob}/features_{name}_v2.npz'))
    per = []; cF = []; cK = []; sp = y == spc
    for s in seeds:
        K = np.load(os.path.join(A.kdir, f'reimpl_oof_{name}_seed{s}.npz'))['P'].argmax(1); P = np.zeros((len(y), len(ymap)))
        for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(y, y, g):
            P[te] = np.mean([lr().fit(F[k][tr], y[tr]).predict_proba(F[k][te]) for k in V2], 0)
        Fp = P.argmax(1); cF.append(Fp == y); cK.append(K == y)
        per.append(dict(seed=s, FreshCheck=float((Fp == y).mean()), Kulcu=float((K == y).mean()), FreshCheck_f1=float(f1_score(y, Fp, average='macro')), Kulcu_f1=float(f1_score(y, K, average='macro')),
                        FreshCheck_errors=int((Fp != y).sum()), Kulcu_errors=int((K != y).sum()), FreshCheck_saf=int(((Fp == 0) & sp).sum()), Kulcu_saf=int(((K == 0) & sp).sum())))
        print(name, per[-1], flush=True)
    cF = np.mean(cF, 0); cK = np.mean(cK, 0); ug = np.unique(g); gi = {u: np.where(g == u)[0] for u in ug}; rng = np.random.default_rng(0); bF, bK = [], []
    for _ in range(5000):
        idx = np.concatenate([gi[u] for u in rng.choice(ug, len(ug), replace=True)]); bF.append(cF[idx].mean()); bK.append(cK[idx].mean())
    bF, bK = np.array(bF), np.array(bK); ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    mk = lambda k: [float(np.mean([p[k] for p in per])), float(np.std([p[k] for p in per]))]
    R[name] = dict(seeds=seeds, per_seed=per, FreshCheck_acc=mk('FreshCheck'), Kulcu_acc=mk('Kulcu'), FreshCheck_f1=mk('FreshCheck_f1'), Kulcu_f1=mk('Kulcu_f1'),
                   FreshCheck_saf=mk('FreshCheck_saf'), Kulcu_saf=mk('Kulcu_saf'), FreshCheck_errors=mk('FreshCheck_errors'), Kulcu_errors=mk('Kulcu_errors'),
                   FreshCheck_ci95=ci(bF), Kulcu_ci95=ci(bK), diff=float(cF.mean() - cK.mean()), diff_ci95=ci(bF - bK), seeds_FreshCheck_better=int(sum(p['FreshCheck'] > p['Kulcu'] for p in per)))
    print(name, {k: v for k, v in R[name].items() if k not in ('per_seed',)}, flush=True)
json.dump(R, open(A.out, 'w'), indent=1)
