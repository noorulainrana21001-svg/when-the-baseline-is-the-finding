"""QUBIT-SCALING study (validation-only decisions). For each resample and each qubit count n in QUBITS: PLS-n supervised features (fit on train), then
(a) classical LR and MLP grids on the SAME n features (best on validation -> test scored once) and
(b) hybrid VQC: n-qubit data re-uploading circuit, L layers, 8->16->1 style classical readout, trained until its OWN validation macro-F1 stops improving (patience).
Everything is logged for every n (no cherry-picking); the test set is never used for a decision."""
import os, sys, time, numpy as np, pandas as pd, torch
import fastsimG
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from hqtc import grouped_split, metrics, make_classical, classical_grid
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
SMOKE = os.environ.get('SMOKE') == '1'
RES = os.environ.get('RES', 'data/'); OUT = RES + ('qubitsG_smoke.csv' if SMOKE else 'qubitsG.csv')
E = np.load(RES + 'emb.npy', allow_pickle=True); meta = pd.read_parquet(RES + 'meta.parquet')
y = (meta.label == 'ai').astype(int).values; g = meta.base_doc_id.values
SEEDS = [int(s) for s in sys.argv[1].split(',')] if len(sys.argv) > 1 else [0, 1, 2, 3]
QUBITS = [int(s) for s in sys.argv[2].split(',')] if len(sys.argv) > 2 else [14, 16]
L, LR, SCALE, MAXEP, PATIENCE, BS, TIME_CAP = 3, 0.03, np.pi, 100, 10, 4, 41000
if SMOKE: MAXEP, PATIENCE, BS, TIME_CAP = 3, 2, 128, 120
torch.set_num_threads(os.cpu_count() or 2)
rows = pd.read_csv(OUT).to_dict('records') if os.path.exists(OUT) else []
done = {(r['seed'], r['nq']) for r in rows}


def mm_fit(F, scale):
    lo, hi = np.percentile(F, 1, 0), np.percentile(F, 99, 0)
    return lambda Z: np.clip((Z - lo) / (hi - lo + 1e-9), 0, 1) * scale


def scores(w, head, A):
    A = torch.tensor(A, dtype=torch.float32)
    with torch.no_grad():
        return torch.cat([head(fastsimG.expz(A[i:i + 16].to(DEV), w)).squeeze(-1).cpu() for i in range(0, len(A), 16)]).numpy()


for seed in SEEDS:
    tr, va, te = grouped_split(g, seed); itr, iva, ite = np.where(tr)[0], np.where(va)[0], np.where(te)[0]
    if SMOKE: itr, iva, ite = itr[:1500], iva[:300], ite[:400]
    ytr, yva, yte = y[itr], y[iva], y[ite]
    if len(itr) > 2000:
        _idx = train_test_split(np.arange(len(itr)), train_size=2000, random_state=0, stratify=ytr)[0]
        itr = itr[_idx]; ytr = ytr[_idx]
        print(seed, "subsampled train to", len(itr), "rows, stratified, random_state=0", flush=True)
    for nq in QUBITS:
        if (seed, nq) in done: continue
        pls = PLSRegression(n_components=nq, scale=True).fit(E[itr], ytr)
        Ftr, Fva, Fte = pls.transform(E[itr]), pls.transform(E[iva]), pls.transform(E[ite])
        base = dict(seed=seed, nq=nq, n_train=len(itr), n_test=len(ite))
        for name in ('LR', 'MLP'):  # classical on the same nq features
            t0 = time.time(); best = (-1, None)
            for p in classical_grid()[name]:
                m = make_classical(name, p, seed).fit(Ftr, ytr); f = f1_score(yva, m.predict(Fva), average='macro')
                if f > best[0]: best = (f, m)
            m = best[1]; pr = m.predict(Fte); sc_ = m.predict_proba(Fte)[:, 1] if hasattr(m, 'predict_proba') else m.decision_function(Fte)
            r = metrics(yte, pr, sc_); r.update(base, model=f'{name}_PLS{nq}', val_f1=best[0], fit_s=time.time() - t0); rows.append(r)
            print(seed, nq, name, 'val', round(best[0], 4), 'TEST f1', round(r['macro_f1'], 4), flush=True)
        sc = mm_fit(Ftr, SCALE); At, Vt, Tt = sc(Ftr), sc(Fva), sc(Fte)
        Xt, yt = torch.tensor(At, dtype=torch.float32, device=DEV), torch.tensor(ytr, dtype=torch.float32, device=DEV)
        torch.manual_seed(seed); rng = np.random.RandomState(seed); t0 = time.time()
        w = torch.nn.Parameter(0.1 * torch.randn(L, nq, 3, device=DEV))
        head = torch.nn.Sequential(torch.nn.Linear(nq, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1)).to(DEV)
        opt = torch.optim.Adam([w] + list(head.parameters()), lr=LR)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=8, min_lr=1e-4)
        best = (-1, None, 0); stop = 'patience'
        for ep in range(MAXEP):
            perm = torch.tensor(rng.permutation(len(Xt)), device=DEV)
            for i in range(0, len(perm), BS):
                b = perm[i:i + BS]; opt.zero_grad()
                torch.nn.functional.binary_cross_entropy_with_logits(head(fastsimG.expz(Xt[b], w)).squeeze(-1), yt[b]).backward(); opt.step()
            f1 = f1_score(yva, (scores(w, head, Vt) > 0).astype(int), average='macro'); sched.step(f1)
            if f1 > best[0]: best = (f1, (w.detach().clone(), {k: v.clone() for k, v in head.state_dict().items()}), ep)
            print(seed, nq, DEV, 'ep', ep + 1, 'val', round(f1, 4), 'best', round(best[0], 4), '@', best[2] + 1, round(time.time() - t0), 's', flush=True)
            if ep - best[2] >= PATIENCE: break
            if time.time() - t0 > TIME_CAP: stop = 'time_cap'; break
        else: stop = 'max_epochs'
        w_, h_ = best[1]; head.load_state_dict(h_); s = scores(w_, head, Tt)
        r = metrics(yte, (s > 0).astype(int), s); r.update(base, model=f'VQC_hybrid_L{L}_{nq}q', val_f1=best[0], best_epoch=best[2] + 1, epochs_run=ep + 1, stop_reason=stop, fit_s=time.time() - t0)
        r['device'] = str(DEV); rows.append(r); print(seed, nq, 'VQC TEST f1', round(r['macro_f1'], 4), 'auc', round(r['auc'], 4), flush=True)
        pd.DataFrame(rows).to_csv(OUT, index=False)
