"""DATA RE-UPLOADING VQC on PLS + LENGTH features (Text sprint Part 2a).

Same circuit, same training, same seeds, same lr=0.03, same SCALE pi, same
angle encoding base, same grouped splits, same early stopping, same readout
as run_qubitsG_reupload_ckpt.py (L=2, full data). The ONLY change is the
feature set:

  PLS9  = 8 PLS components + length   (9 features  -> 9 qubits)
  PLS11 = 10 PLS components + length  (11 features -> 11 qubits)

Length is the EXACT Stage 1 definition (code/run_improved.py build_features,
"PLS9"): log1p(word_count) from meta.parquet, standardised with a
StandardScaler fit on the TRAIN fold only. PLS is fit on the train fold
only (StandardScaler on the 384-dim embeddings, then PLSRegression on the
standardised train rows, exactly as Stage 1). The combined feature matrix
(PLS + length) then goes through the same mm_fit percentile scaling to
[0, pi] as the re-uploading driver. No leakage: every fitter sees train
rows only.

Classical arms (user-authorised for this sprint): LR and MLP are trained
on the SAME features and the SAME grouped split (full test, 16,584 rows),
with the run_improved grids (LR C 0.01..1000; MLP hidden (16,)/(64,)),
best on validation macro-F1, test scored once. They are written to the
same CSV so the VQC-vs-classical comparison on PLS9/PLS11 is same-split.
(Note: the kernel driver's LR/MLP rows live on its own split, test 5,000;
both estimate the same test population; n_test in each row says which.)

Usage (Kaggle GPU, from . with code/ on PYTHONPATH):
  # PLS9 (n_pls=8 -> 9 features, 9q), seeds 0-3, L=2:
  PYTHONPATH=.:code python -u \
    run_qubitsG_reupload_pls_len_ckpt.py 0,1,2,3 8 2
  # PLS11 (n_pls=10 -> 11 features, 11q):
  PYTHONPATH=.:code python -u \
    run_qubitsG_reupload_pls_len_ckpt.py 0,1,2,3 10 2
Output: qubitsG_reupload_pls9.csv / qubitsG_reupload_pls11.csv (or
REUP_OUT). Scores: scores_reupload_pls<n>_s<seed>_q<nq>_L<L>_lr<lr>.npz.
Checkpoints: ckpt_reupload_pls<n>_s<seed>_q<nq>_L<L>_lr<lr>.pt, resumed
on relaunch, deleted after the fit. SMOKE=1 runs a tiny subsample."""
import os, sys, time, json, numpy as np, pandas as pd, torch
import fastsimRU
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from hqtc import grouped_split, metrics
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
SMOKE = os.environ.get('SMOKE') == '1'
RES = os.environ.get('RES', 'data/')
SEEDS = [int(s) for s in sys.argv[1].split(',')] if len(sys.argv) > 1 else [0, 1, 2, 3]
N_PLS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
LAYERS = [int(s) for s in sys.argv[3].split(',')] if len(sys.argv) > 3 else [2]
NQ = N_PLS + 1  # PLS components + length
FEAT = f'PLS{NQ}'
OUT = RES + os.environ.get('REUP_OUT', f'qubitsG_reupload_pls{NQ}.csv')
if SMOKE: OUT = RES + f'qubitsG_reupload_pls{NQ}_smoke.csv'
LR = float(os.environ.get('LR', 0.03))
SCALE, MAXEP, PATIENCE, BS, TIME_CAP = np.pi, 40, 10, 64, 41000
if SMOKE: MAXEP, PATIENCE, BS, TIME_CAP = 3, 2, 128, 120
E = np.load(RES + 'emb.npy', allow_pickle=True); meta = pd.read_parquet(RES + 'meta.parquet')
y = (meta.label == 'ai').astype(int).values; g = meta.base_doc_id.values
wc = meta.word_count.values.astype(float)
torch.set_num_threads(os.cpu_count() or 2)
rows = pd.read_csv(OUT).to_dict('records') if os.path.exists(OUT) else []
done_vqc = {(r['seed'], r['nq'], r['L'], round(float(r.get('lr', 0.03)), 4)) for r in rows if 'VQC' in str(r.get('model', ''))}
done_classical = {(r['seed'], str(r.get('model', ''))) for r in rows
                  if str(r.get('model', '')) in ('LR', 'MLP')}


def mm_fit(F, scale):
    lo, hi = np.percentile(F, 1, 0), np.percentile(F, 99, 0)
    return lambda Z: np.clip((Z - lo) / (hi - lo + 1e-9), 0, 1) * scale


def build_features(itr, iva, ite, ytr):
    """PLS(n_pls) + standardised log1p(word_count). Every fitter sees the
    train fold only. Mirrors code/run_improved.py build_features 'PLS9'."""
    sc = StandardScaler().fit(E[itr])
    Xs = sc.transform(E)
    pls = PLSRegression(n_components=N_PLS)
    pls.fit(Xs[itr], ytr)
    logwc = np.log1p(wc).reshape(-1, 1)
    sc_w = StandardScaler().fit(logwc[itr])
    return (np.hstack([pls.transform(Xs[itr]), sc_w.transform(logwc[itr])]),
            np.hstack([pls.transform(Xs[iva]), sc_w.transform(logwc[iva])]),
            np.hstack([pls.transform(Xs[ite]), sc_w.transform(logwc[ite])]))


def run_classical(Ftr, Fva, Fte, ytr, yva, yte, model):
    """run_improved grids: LR C 0.01..1000; MLP hidden (16,)/(64,).
    Best on validation macro-F1, test scored once."""
    grids = {
        "LR": [LogisticRegression(C=c, max_iter=2000)
               for c in (0.01, 0.1, 1, 10, 100, 1000)],
        "MLP": [MLPClassifier(hidden_layer_sizes=h, alpha=1e-4,
                              learning_rate_init=0.01, max_iter=500,
                              random_state=0)
                for h in ((16,), (64,))],
    }
    best = None
    for clf in grids[model]:
        t0 = time.time()
        clf.fit(Ftr, ytr)
        fit_s = time.time() - t0
        vf1 = f1_score(yva, clf.predict(Fva), average="macro")
        if best is None or vf1 > best["val_f1"]:
            best = {"clf": clf, "val_f1": vf1, "fit_s": fit_s}
    t0 = time.time()
    tpred = best["clf"].predict(Fte)
    infer_s = time.time() - t0
    clf = best["clf"]
    tscore = (clf.decision_function(Fte) if hasattr(clf, "decision_function")
              else clf.predict_proba(Fte)[:, 1])
    m = metrics(yte, tpred, tscore)
    p = clf.get_params()
    params = {"C": p["C"]} if model == "LR" else {"h": p["hidden_layer_sizes"]}
    return m, best["val_f1"], best["fit_s"], infer_s, params


def scores(w, a, b, head, A):
    A = torch.tensor(A, dtype=torch.float32)
    with torch.no_grad():
        return torch.cat([head(fastsimRU.expz_reupload(A[i:i + 128].to(DEV), w, a, b)).squeeze(-1).cpu() for i in range(0, len(A), 128)]).numpy()


for seed in SEEDS:
    tr, va, te = grouped_split(g, seed); itr, iva, ite = np.where(tr)[0], np.where(va)[0], np.where(te)[0]
    if SMOKE: itr, iva, ite = itr[:1500], iva[:300], ite[:400]
    ytr, yva, yte = y[itr], y[iva], y[ite]
    if len(itr) > 100000:
        _idx = train_test_split(np.arange(len(itr)), train_size=8000, random_state=0, stratify=ytr)[0]
        itr = itr[_idx]; ytr = ytr[_idx]
        print(seed, "subsampled train to", len(itr), "rows, stratified, random_state=0", flush=True)
    Ftr, Fva, Fte = build_features(itr, iva, ite, ytr)
    assert Ftr.shape[1] == NQ, f"feature count {Ftr.shape[1]} != {NQ}"
    base = dict(seed=seed, nq=NQ, n_features=NQ, n_train=len(itr), n_test=len(ite))
    print(seed, FEAT, "features", Ftr.shape, "train", len(itr), "val", len(iva), "test", len(ite), flush=True)
    for model in ("LR", "MLP"):
        if (seed, model) in done_classical:
            continue
        m, vf1, fit_s, infer_s, params = run_classical(Ftr, Fva, Fte, ytr, yva, yte, model)
        rows.append({**base, "model": model, "feat": FEAT, **m,
                     "val_f1": vf1, "fit_s": fit_s, "infer_s": infer_s,
                     "params": json.dumps(params), "n_trainable": ""})
        print(f"  {model} {FEAT}: macro_f1 {m['macro_f1']:.4f} val {vf1:.4f}", flush=True)
        pd.DataFrame(rows).to_csv(OUT, index=False)
    sc = mm_fit(Ftr, SCALE); At, Vt, Tt = sc(Ftr), sc(Fva), sc(Fte)
    Xt, yt = torch.tensor(At, dtype=torch.float32, device=DEV), torch.tensor(ytr, dtype=torch.float32, device=DEV)
    for L in LAYERS:
        if (seed, NQ, L, round(LR, 4)) in done_vqc: continue
        ckpt_path = RES + f'ckpt_reupload_pls{NQ}_s{seed}_q{NQ}_L{L}_lr{LR:g}.pt'
        torch.manual_seed(seed); rng = np.random.RandomState(seed); t0 = time.time()
        w = torch.nn.Parameter(0.1 * torch.randn(L, NQ, 3, device=DEV))
        a = torch.nn.Parameter(torch.ones(L, NQ, device=DEV))
        b = torch.nn.Parameter(torch.zeros(L, NQ, device=DEV))
        head = torch.nn.Sequential(torch.nn.Linear(NQ, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1)).to(DEV)
        opt = torch.optim.Adam([w, a, b] + list(head.parameters()), lr=LR)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=8, min_lr=1e-4)
        best = (-1, None, 0); stop = 'patience'; start_ep = 0
        if os.path.exists(ckpt_path):  # resume mid-fit from last saved epoch
            ck = torch.load(ckpt_path, map_location=DEV, weights_only=False)
            w.data.copy_(ck['w']); a.data.copy_(ck['a']); b.data.copy_(ck['b']); head.load_state_dict(ck['head'])
            opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
            best = (ck['best_f1'], (ck['best_w'], ck['best_a'], ck['best_b'], ck['best_head']), ck['best_ep'])
            rng.set_state(ck['rng']); torch.set_rng_state(ck['torch_rng'])
            start_ep = ck['epoch']; t0 = time.time() - ck['elapsed']
            print(seed, NQ, 'reupload L', L, 'RESUMED from checkpoint at epoch', start_ep, 'best', round(best[0], 4), '@', best[2] + 1, flush=True)
        for ep in range(start_ep, MAXEP):
            perm = torch.tensor(rng.permutation(len(Xt)), device=DEV)
            for i in range(0, len(perm), BS):
                bidx = perm[i:i + BS]; opt.zero_grad()
                torch.nn.functional.binary_cross_entropy_with_logits(head(fastsimRU.expz_reupload(Xt[bidx], w, a, b)).squeeze(-1), yt[bidx]).backward(); opt.step()
            f1 = f1_score(yva, (scores(w, a, b, head, Vt) > 0).astype(int), average='macro'); sched.step(f1)
            if f1 > best[0]: best = (f1, (w.detach().clone(), a.detach().clone(), b.detach().clone(), {k: v.clone() for k, v in head.state_dict().items()}), ep)
            print(seed, NQ, 'reupload L', L, DEV, 'ep', ep + 1, 'val', round(f1, 4), 'best', round(best[0], 4), '@', best[2] + 1, round(time.time() - t0), 's', flush=True)
            tmp_ckpt = ckpt_path + '.tmp'
            torch.save({'epoch': ep + 1, 'elapsed': time.time() - t0, 'w': w.detach().clone(),
                        'a': a.detach().clone(), 'b': b.detach().clone(),
                        'head': {k: v.clone() for k, v in head.state_dict().items()},
                        'opt': opt.state_dict(), 'sched': sched.state_dict(),
                        'best_f1': best[0], 'best_w': best[1][0], 'best_a': best[1][1],
                        'best_b': best[1][2], 'best_head': best[1][3],
                        'best_ep': best[2], 'rng': rng.get_state(),
                        'torch_rng': torch.get_rng_state()}, tmp_ckpt)
            os.replace(tmp_ckpt, ckpt_path)  # atomic: a restart never sees a half-written checkpoint
            if ep - best[2] >= PATIENCE: break
            if time.time() - t0 > TIME_CAP: stop = 'time_cap'; break
        else: stop = 'max_epochs'
        w_, a_, b_, h_ = best[1]; head.load_state_dict(h_); s = scores(w_, a_, b_, head, Tt)
        sv = scores(w_, a_, b_, head, Vt)
        score_path = RES + f'scores_reupload_pls{NQ}_s{seed}_q{NQ}_L{L}_lr{LR:g}.npz'
        np.savez_compressed(score_path, val_logits=sv, test_logits=s,
                            y_val=yva, y_test=yte)
        print(seed, NQ, 'reupload L', L, 'saved scores to', score_path, flush=True)
        r = metrics(yte, (s > 0).astype(int), s); r.update(base, model=f'VQC_reupload_L{L}_lr{LR:g}_{NQ}q', feat=FEAT, encoding='angle-reupload', readout='Z-MLPhead', lr=LR, L=L, val_f1=best[0], best_epoch=best[2] + 1, epochs_run=ep + 1, stop_reason=stop, fit_s=time.time() - t0)
        r['device'] = str(DEV); rows.append(r); print(seed, NQ, 'reupload L', L, 'VQC TEST f1', round(r['macro_f1'], 4), 'auc', round(r['auc'], 4), flush=True)
        pd.DataFrame(rows).to_csv(OUT, index=False)
        if os.path.exists(ckpt_path): os.remove(ckpt_path)  # fit saved; checkpoint no longer needed
print("DONE", flush=True)
