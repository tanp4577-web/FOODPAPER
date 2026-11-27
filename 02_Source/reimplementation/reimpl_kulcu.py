"""Reimplementation of the Kulcu & Balpetek Kulcu (2026) ensemble, evaluated (i) on the official red-meat split
(sanity check against their 99.78%) and (ii) under capture-session-grouped 5-fold CV on red meat and chicken.
Ensemble (as described in their paper): MobileNetV2 + MiniCAM fine-tuned (AdamW, lr 3e-4, batch 16, flips, +-15 deg
rotation, colour jitter, early stopping on a 10% validation split, 8-view TTA = flip x 4 rotations); embeddings of that
network concatenated with frozen Xception features -> StandardScaler -> linear SVM and XGBoost (depth 7, 300 trees);
final = 0.5 P_MobileNetV2-TTA + 0.3 P_SVM + 0.2 P_XGBoost.
Choices the paper leaves open (ours): MiniCAM = channel (reduction 16) + spatial (7x7) attention applied
multiplicatively to the last feature map; max 15 epochs, patience 4 (paper: patience 10; CPU budget); validation split is
grouped by capture block inside session-grouped folds; SVM C = 1 with Platt probabilities; TTA = mean of probabilities.
Usage: python reimpl_kulcu.py --meat .. --poultry .. --mnv2 <weights> --xception <weights> --out <dir> [--parts official,meat_grouped,poultry_grouped] [--seed 0]"""
import argparse, os, re, json, time, numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as Fn, timm
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier
ap = argparse.ArgumentParser(); [ap.add_argument(a) for a in ('--meat', '--poultry', '--mnv2', '--xception', '--out')]
ap.add_argument('--parts', default='official,meat_grouped,poultry_grouped'); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--max_epochs', type=int, default=15); ap.add_argument('--patience', type=int, default=4)
A = ap.parse_args(); os.makedirs(A.out, exist_ok=True); torch.set_num_threads(2); torch.manual_seed(0)
def inv(root, splits, pat):
    return [(sp, m.group(1), int(m.group(2)), os.path.join(root, sp, f)) for sp in splits for f in sorted(os.listdir(os.path.join(root, sp))) for m in [re.match(pat, f)] if m]
def load_rgb(paths, s):
    return np.stack([cv2.resize(cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB), (s, s), interpolation=cv2.INTER_AREA) for p in paths])
D = {}
for name, root, splits, pat, ymap in (('meat', A.meat, ('train', 'test'), r'^(FRESH|HALF-FRESH|SPOILED)-(\d+)-', {'FRESH': 0, 'HALF-FRESH': 1, 'SPOILED': 2}),
                                      ('poultry', A.poultry, ('training', 'validation'), r'^(segar|busuk)_(\d+)\.jpe?g$', {'segar': 0, 'busuk': 1})):
    rows = inv(root, splits, pat)
    D[name] = dict(y=np.array([ymap[c] for _, c, _, _ in rows]), official_train=np.array([s == splits[0] for s, _, _, _ in rows]),
                   g=np.array([f'{c}-{n // 100}' for _, c, n, _ in rows]), img=load_rgb([p for *_, p in rows], 224), paths=[p for *_, p in rows], nc=len(ymap))
    print(name, len(rows), flush=True)
# ---- frozen Xception features (once)
def xception_feats(paths):
    m = timm.create_model('legacy_xception', pretrained=False, num_classes=0); m.load_state_dict(torch.load(A.xception, map_location='cpu', weights_only=True), strict=False); m.eval()
    cfg = m.default_cfg; mean = np.array(cfg['mean'], np.float32); std = np.array(cfg['std'], np.float32); out = []
    with torch.no_grad():
        for i in range(0, len(paths), 16):
            x = load_rgb(paths[i:i + 16], 299).astype(np.float32) / 255; x = torch.from_numpy(((x - mean) / std).transpose(0, 3, 1, 2)); out.append(m(x).numpy())
    return np.concatenate(out)
for name in D:
    f = os.path.join(A.out, f'xception_{name}.npy')
    if not os.path.exists(f): t = time.time(); np.save(f, xception_feats(D[name]['paths'])); print('xception', name, round(time.time() - t), 's', flush=True)
    D[name]['xcp'] = np.load(f)
# ---- MobileNetV2 + MiniCAM
class MiniCAM(nn.Module):
    def __init__(s, c, r=16):
        super().__init__(); s.mlp = nn.Sequential(nn.Linear(c, c // r), nn.ReLU(), nn.Linear(c // r, c)); s.conv = nn.Conv2d(2, 1, 7, padding=3)
    def forward(s, f):
        f = f * torch.sigmoid(s.mlp(f.mean((2, 3))))[:, :, None, None]
        return f * torch.sigmoid(s.conv(torch.cat([f.mean(1, keepdim=True), f.amax(1, keepdim=True)], 1)))
class Net(nn.Module):
    def __init__(s, nc):
        super().__init__(); s.b = timm.create_model('mobilenetv2_100', pretrained=False, num_classes=0, global_pool='')
        s.b.load_state_dict({k: v for k, v in torch.load(A.mnv2, map_location='cpu', weights_only=True).items() if not k.startswith('classifier')}, strict=False)
        s.cam = MiniCAM(s.b.num_features); s.fc = nn.Linear(s.b.num_features, nc)
    def embed(s, x): return s.cam(s.b(x)).mean((2, 3))
    def forward(s, x): return s.fc(s.embed(x))
MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]; STD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
def to_t(a): return (torch.from_numpy(a).permute(0, 3, 1, 2).float() / 255 - MEAN) / STD
def augment(a, rng):
    out = []
    for im in a:
        if rng.random() < 0.5: im = im[:, ::-1]
        M = cv2.getRotationMatrix2D((112, 112), rng.uniform(-15, 15), 1.0); im = cv2.warpAffine(np.ascontiguousarray(im), M, (224, 224), borderMode=cv2.BORDER_REFLECT)
        im = im.astype(np.float32) * rng.uniform(0.8, 1.2); im = (im - im.mean()) * rng.uniform(0.8, 1.2) + im.mean()   # brightness, contrast
        hsv = cv2.cvtColor(np.clip(im, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32); hsv[..., 1] *= rng.uniform(0.8, 1.2)
        out.append(cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB))
    return np.stack(out)
def predict(net, a, tta):
    net.eval(); P, E = [], []
    with torch.no_grad():
        for i in range(0, len(a), 32):
            x = to_t(a[i:i + 32]); views = [x] if not tta else [torch.rot90(v, k, (2, 3)) for v in (x, torch.flip(x, (3,))) for k in range(4)]
            P.append(np.mean([Fn.softmax(net(v), 1).numpy() for v in views], 0)); E.append(net.embed(x).numpy())
    return np.concatenate(P), np.concatenate(E)
def train_net(img, y, val_mask, nc, seed):
    rng = np.random.default_rng(seed); torch.manual_seed(seed); net = Net(nc); opt = torch.optim.AdamW(net.parameters(), 3e-4)
    tr = np.where(~val_mask)[0]; best, best_state, bad, ep_log = -1, None, 0, []
    for ep in range(A.max_epochs):
        net.train(); perm = rng.permutation(tr)
        for i in range(0, len(perm), 16):
            b = perm[i:i + 16]; opt.zero_grad(); Fn.cross_entropy(net(to_t(augment(img[b], rng))), torch.from_numpy(y[b])).backward(); opt.step()
        acc = float((predict(net, img[val_mask], False)[0].argmax(1) == y[val_mask]).mean()); ep_log.append(acc)
        if acc > best: best, best_state, bad = acc, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else: bad += 1
        if bad >= A.patience: break
    net.load_state_dict(best_state); return net, ep_log
def run_fold(d, tr, te, grouped, seed):
    y = d['y']; trm = np.zeros(len(y), bool); trm[tr] = True
    if grouped: vi = tr[next(GroupShuffleSplit(1, test_size=0.1, random_state=seed).split(tr, y[tr], d['g'][tr]))[1]]
    else: vi = tr[next(StratifiedShuffleSplit(1, test_size=0.1, random_state=seed).split(tr, y[tr]))[1]]
    val = np.zeros(len(tr), bool); val[np.searchsorted(tr, vi)] = True
    t = time.time(); net, log = train_net(d['img'][tr], y[tr], val, d['nc'], seed)
    Pc, _ = predict(net, d['img'][te], True); _, Etr = predict(net, d['img'][tr], False); _, Ete = predict(net, d['img'][te], False)
    Ztr = np.hstack([Etr, d['xcp'][tr]]); Zte = np.hstack([Ete, d['xcp'][te]]); sc = StandardScaler().fit(Ztr); Ztr, Zte = sc.transform(Ztr), sc.transform(Zte)
    Ps = SVC(kernel='linear', C=1.0, probability=True, random_state=seed).fit(Ztr, y[tr]).predict_proba(Zte)
    Px = XGBClassifier(max_depth=7, n_estimators=300, n_jobs=2, random_state=seed, verbosity=0).fit(Ztr, y[tr]).predict_proba(Zte)
    P = 0.5 * Pc + 0.3 * Ps + 0.2 * Px
    return dict(P=P, Pcnn=Pc, Psvm=Ps, Pxgb=Px, epochs=len(log), val_log=log, minutes=(time.time() - t) / 60)
RES = json.load(open(os.path.join(A.out, 'reimpl_kulcu_results.json'))) if os.path.exists(os.path.join(A.out, 'reimpl_kulcu_results.json')) else {}
def save(): json.dump(RES, open(os.path.join(A.out, 'reimpl_kulcu_results.json'), 'w'), indent=1)
def summ(y, P): pr = P.argmax(1); return dict(acc=float((pr == y).mean()), errors=int((pr != y).sum()), n=int(len(y)))
parts = A.parts.split(',')
if 'official' in parts and 'meat_official' not in RES:
    d = D['meat']; tr = np.where(d['official_train'])[0]; te = np.where(~d['official_train'])[0]; o = run_fold(d, tr, te, False, 0); yt = d['y'][te]
    from sklearn.metrics import f1_score; np.save(os.path.join(A.out, 'reimpl_official_P.npy'), o['P'])
    RES['meat_official'] = dict(ensemble_macro_f1=float(f1_score(yt, o['P'].argmax(1), average='macro')), ensemble=summ(yt, o['P']), cnn_tta=summ(yt, o['Pcnn']), svm=summ(yt, o['Psvm']), xgb=summ(yt, o['Pxgb']), epochs=o['epochs'], val_log=o['val_log'], minutes=o['minutes'])
    save(); print('official', RES['meat_official'], flush=True)
for name in ('meat', 'poultry'):
    if f'{name}_grouped' not in parts: continue
    key = f'{name}_grouped' if A.seed == 0 else f'{name}_grouped_seed{A.seed}'
    d = D[name]; y = d['y']; fp = os.path.join(A.out, f'reimpl_oof_{name}_seed{A.seed}.npz')
    st = dict(np.load(fp)) if os.path.exists(fp) else dict(P=np.full((len(y), d['nc']), np.nan), Pcnn=np.full((len(y), d['nc']), np.nan), Psvm=np.full((len(y), d['nc']), np.nan), Pxgb=np.full((len(y), d['nc']), np.nan))
    folds = RES.get(key, {}).get('folds', [])
    for fi, (tr, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=A.seed).split(y, y, d['g'])):
        if fi < len(folds): continue
        o = run_fold(d, tr, te, True, 10 * A.seed + fi)
        for k in ('P', 'Pcnn', 'Psvm', 'Pxgb'): st[k][te] = o[k]
        np.savez(fp, **st); folds.append(dict(fold=fi, acc=float((o['P'].argmax(1) == y[te]).mean()), epochs=o['epochs'], minutes=o['minutes']))
        RES[key] = dict(folds=folds); save(); print(key, folds[-1], flush=True)
    RES[key].update(ensemble=summ(y, st['P']), cnn_tta=summ(y, st['Pcnn']), svm=summ(y, st['Psvm']), xgb=summ(y, st['Pxgb'])); save(); print(key, RES[key]['ensemble'], flush=True)
print('done')
