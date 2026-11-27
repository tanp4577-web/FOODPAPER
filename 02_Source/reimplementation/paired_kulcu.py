"""Paired comparison of FreshCheck vs the Kulcu reimplementation on the SAME session-grouped folds (seed 0), with a
group bootstrap (capture blocks of 100, 5,000 resamples). Usage: python paired_kulcu.py --rob .. --meat .. --poultry .. --kdir <reimpl out dir> --out <json>"""
import argparse, os, re, json, warnings, numpy as np
warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
ap = argparse.ArgumentParser(); [ap.add_argument(a) for a in ('--rob', '--meat', '--poultry', '--kdir', '--out')]; A = ap.parse_args()
ML = ['g_l2', 'g_l3', 'g_l4', 'p_l2', 'p_l3', 'p_l4']; V2 = ['colour', 'colour_fine', 'mobilenetv3'] + ML
def inv(root, splits, pat):
    return [(m.group(1), int(m.group(2))) for sp in splits for f in sorted(os.listdir(os.path.join(root, sp))) for m in [re.match(pat, f)] if m]
def lr(): return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0))
R = {}
for name, root, splits, pat, ymap, sp_cls in (('meat', A.meat, ('train', 'test'), r'^(FRESH|HALF-FRESH|SPOILED)-(\d+)-', {'FRESH': 0, 'HALF-FRESH': 1, 'SPOILED': 2}, 2),
                                              ('poultry', A.poultry, ('training', 'validation'), r'^(segar|busuk)_(\d+)\.jpe?g$', {'segar': 0, 'busuk': 1}, 1)):
    fp = os.path.join(A.kdir, f'reimpl_oof_{name}_seed0.npz')
    if not os.path.exists(fp): continue
    K = dict(np.load(fp))
    if np.isnan(K['P']).any(): continue
    rows = inv(root, splits, pat); y = np.array([ymap[c] for c, _ in rows]); g = np.array([f'{c}-{n // 100}' for c, n in rows])
    F = dict(np.load(f'{A.rob}/features_{name}.npz')); F.update(np.load(f'{A.rob}/features_{name}_v2.npz'))
    P = np.zeros((len(y), len(ymap))); Pr = np.zeros_like(P)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(y, y, g):
        P[te] = np.mean([lr().fit(F[k][tr], y[tr]).predict_proba(F[k][te]) for k in V2], 0)
        Pr[te] = lr().fit(F['resnet50'][tr], y[tr]).predict_proba(F['resnet50'][te])
    preds = {'FreshCheck': P.argmax(1), 'Kulcu_reimpl': K['P'].argmax(1), 'Kulcu_cnn_tta_only': K['Pcnn'].argmax(1), 'Kulcu_svm_only': K['Psvm'].argmax(1), 'Kulcu_xgb_only': K['Pxgb'].argmax(1), 'resnet50_final_layer': Pr.argmax(1)}
    c = {m: (p == y).astype(float) for m, p in preds.items()}; ug = np.unique(g); gi = {u: np.where(g == u)[0] for u in ug}; rng = np.random.default_rng(0)
    B = {m: [] for m in c}
    for _ in range(5000):
        idx = np.concatenate([gi[u] for u in rng.choice(ug, len(ug), replace=True)])
        for m in c: B[m].append(c[m][idx].mean())
    B = {m: np.array(v) for m, v in B.items()}; ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    sp = y == sp_cls
    R[name] = dict(seed=0, n=int(len(y)),
                   accuracy={m: dict(acc=float(c[m].mean()), ci95=ci(B[m]), macro_f1=float(f1_score(y, preds[m], average='macro')), errors=int((preds[m] != y).sum()),
                                     spoiled_as_fresh=int(((preds[m] == 0) & sp).sum()), per_class_recall=[float((preds[m][y == k] == k).mean()) for k in range(len(ymap))]) for m in c},
                   FreshCheck_minus_Kulcu=dict(diff=float(c['FreshCheck'].mean() - c['Kulcu_reimpl'].mean()), ci95=ci(B['FreshCheck'] - B['Kulcu_reimpl'])),
                   Kulcu_minus_resnet50_final=dict(diff=float(c['Kulcu_reimpl'].mean() - c['resnet50_final_layer'].mean()), ci95=ci(B['Kulcu_reimpl'] - B['resnet50_final_layer'])))
    if len(ymap) == 3:
        cm = np.zeros((3, 3), int); np.add.at(cm, (y, preds['Kulcu_reimpl']), 1); R[name]['Kulcu_confusion'] = cm.tolist()
        R[name]['Kulcu_share_fresh_vs_halffresh'] = float((cm[0, 1] + cm[1, 0]) / (cm.sum() - np.trace(cm)))
    print(name, json.dumps({m: (round(v['acc'] * 100, 1), [round(x * 100, 1) for x in v['ci95']]) for m, v in R[name]['accuracy'].items()}), R[name]['FreshCheck_minus_Kulcu'], flush=True)
json.dump(R, open(A.out, 'w'), indent=1)
