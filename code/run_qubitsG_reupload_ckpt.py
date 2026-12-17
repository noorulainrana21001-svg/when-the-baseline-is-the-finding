"""DATA RE-UPLOADING VARIANT of run_qubitsG_layers_thresh_ckpt.py
(Step 3, Lever 3).

Same circuit, same data, same seeds, same lr=0.03, same SCALE pi, same
angle encoding base, same grouped splits, same early stopping, same
readout as the L=2 layers control (8q, full data, mean 0.7473 at tau=0.5,
seed 0 0.7485). The ONLY change is the encoding: instead of the same
fixed angles x at every layer, layer l uses trainable per-feature scaled
angles x_l = a[l] * x + b[l] (a, b learned alongside w, via
fastsimRU.expz_reupload -- verified against PennyLane, see
verify_reupload.py). The readout is UNCHANGED from the control:
single-qubit <Z_i> into the SAME MLP head Linear(nq,16)->Tanh->
Linear(16,1). Nothing else changes, so any difference from the control
is the encoding alone (unlike Step 2, where the head changed too).
Initialization: a=1, b=0 for every layer, so the re-uploading circuit
starts EXACTLY as the control circuit; a and b are created with
torch.ones / torch.zeros (no RNG consumed), so w and head init with a
given seed are identical to the control.
No classical training here: the threshold-tuned LR (0.7503) and MLP
(0.7542) baselines already exist in threshold_tuning_classical.csv
(seeds 0-3 means; seed 0 alone LR 0.7573, MLP 0.7587) and are the bar
this VQC must beat. After each fit, the per-sample validation and test
LOGITS of the best checkpoint are saved to
scores_reupload_s<seed>_q<nq>_L<L>_lr<lr>.npz (val_logits, test_logits,
y_val, y_test), so tau can be tuned on validation and test scored once
without retraining (threshold_tune_vqc_scores.py handles the
scores_reupload_ prefix). Results go to qubitsG_reupload.csv, separate
from qubitsG_layers.csv, qubitsG_layers_thresh.csv and
qubitsG_multiobs.csv.
Checkpointing is identical to the layers driver: w, a, b, head,
optimizer, scheduler, best weights, epoch, torch RNG and numpy RNG state
saved after every epoch to ckpt_reupload_s<seed>_q<nq>_L<L>_lr<lr>.pt,
resumed on relaunch, deleted after the fit. Resume must reproduce the
uninterrupted trajectory exactly; verify with the smoke test before any
real fit.
Use: seed 0 at 8q L=2 lr 0.03 on GPU first, verify the gain, then
seeds 1-3 and 10q."""
import os, sys, time, numpy as np, pandas as pd, torch
import fastsimRU
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from hqtc import grouped_split, metrics
from sklearn.cross_decomposition import PLSRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
SMOKE = os.environ.get('SMOKE') == '1'
RES = os.environ.get('RES', 'data/'); OUT = RES + ('qubitsG_reupload_smoke.csv' if SMOKE else 'qubitsG_reupload.csv')
E = np.load(RES + 'emb.npy', allow_pickle=True); meta = pd.read_parquet(RES + 'meta.parquet')
y = (meta.label == 'ai').astype(int).values; g = meta.base_doc_id.values
SEEDS = [int(s) for s in sys.argv[1].split(',')] if len(sys.argv) > 1 else [0, 1, 2, 3]
QUBITS = [int(s) for s in sys.argv[2].split(',')] if len(sys.argv) > 2 else [8]
LAYERS = [int(s) for s in sys.argv[3].split(',')] if len(sys.argv) > 3 else [2]
LR = float(os.environ.get('LR', 0.03))
SCALE, MAXEP, PATIENCE, BS, TIME_CAP = np.pi, 40, 10, 64, 41000
if SMOKE: MAXEP, PATIENCE, BS, TIME_CAP = 3, 2, 128, 120
torch.set_num_threads(os.cpu_count() or 2)
rows = pd.read_csv(OUT).to_dict('records') if os.path.exists(OUT) else []
done_vqc = {(r['seed'], r['nq'], r['L'], round(float(r.get('lr', 0.03)), 4)) for r in rows if 'VQC' in str(r.get('model', ''))}


def mm_fit(F, scale):
    lo, hi = np.percentile(F, 1, 0), np.percentile(F, 99, 0)
    return lambda Z: np.clip((Z - lo) / (hi - lo + 1e-9), 0, 1) * scale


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
    for nq in QUBITS:
        pls = PLSRegression(n_components=nq, scale=True).fit(E[itr], ytr)
        Ftr, Fva, Fte = pls.transform(E[itr]), pls.transform(E[iva]), pls.transform(E[ite])
        base = dict(seed=seed, nq=nq, n_train=len(itr), n_test=len(ite))
        sc = mm_fit(Ftr, SCALE); At, Vt, Tt = sc(Ftr), sc(Fva), sc(Fte)
        Xt, yt = torch.tensor(At, dtype=torch.float32, device=DEV), torch.tensor(ytr, dtype=torch.float32, device=DEV)
        for L in LAYERS:
            if (seed, nq, L, round(LR, 4)) in done_vqc: continue
            ckpt_path = RES + f'ckpt_reupload_s{seed}_q{nq}_L{L}_lr{LR:g}.pt'
            torch.manual_seed(seed); rng = np.random.RandomState(seed); t0 = time.time()
            w = torch.nn.Parameter(0.1 * torch.randn(L, nq, 3, device=DEV))
            # Trainable per-layer per-feature input scaling. a=1, b=0 so the
            # circuit starts EXACTLY as the control; ones/zeros consume no
            # RNG, so w and head init are identical to the control.
            a = torch.nn.Parameter(torch.ones(L, nq, device=DEV))
            b = torch.nn.Parameter(torch.zeros(L, nq, device=DEV))
            head = torch.nn.Sequential(torch.nn.Linear(nq, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1)).to(DEV)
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
                print(seed, nq, 'reupload L', L, 'RESUMED from checkpoint at epoch', start_ep, 'best', round(best[0], 4), '@', best[2] + 1, flush=True)
            for ep in range(start_ep, MAXEP):
                perm = torch.tensor(rng.permutation(len(Xt)), device=DEV)
                for i in range(0, len(perm), BS):
                    bidx = perm[i:i + BS]; opt.zero_grad()
                    torch.nn.functional.binary_cross_entropy_with_logits(head(fastsimRU.expz_reupload(Xt[bidx], w, a, b)).squeeze(-1), yt[bidx]).backward(); opt.step()
                f1 = f1_score(yva, (scores(w, a, b, head, Vt) > 0).astype(int), average='macro'); sched.step(f1)
                if f1 > best[0]: best = (f1, (w.detach().clone(), a.detach().clone(), b.detach().clone(), {k: v.clone() for k, v in head.state_dict().items()}), ep)
                print(seed, nq, 'reupload L', L, DEV, 'ep', ep + 1, 'val', round(f1, 4), 'best', round(best[0], 4), '@', best[2] + 1, round(time.time() - t0), 's', flush=True)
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
            # Save per-sample val and test logits of the best checkpoint so
            # tau can be tuned on validation and test scored once.
            sv = scores(w_, a_, b_, head, Vt)
            score_path = RES + f'scores_reupload_s{seed}_q{nq}_L{L}_lr{LR:g}.npz'
            np.savez_compressed(score_path, val_logits=sv, test_logits=s,
                                y_val=yva, y_test=yte)
            print(seed, nq, 'reupload L', L, 'saved scores to', score_path,
                  flush=True)
            r = metrics(yte, (s > 0).astype(int), s); r.update(base, model=f'VQC_reupload_L{L}_lr{LR:g}_{nq}q', encoding='angle-reupload', readout='Z-MLPhead', lr=LR, L=L, val_f1=best[0], best_epoch=best[2] + 1, epochs_run=ep + 1, stop_reason=stop, fit_s=time.time() - t0)
            r['device'] = str(DEV); rows.append(r); print(seed, nq, 'reupload L', L, 'VQC TEST f1', round(r['macro_f1'], 4), 'auc', round(r['auc'], 4), flush=True)
            pd.DataFrame(rows).to_csv(OUT, index=False)
            if os.path.exists(ckpt_path): os.remove(ckpt_path)  # fit saved; checkpoint no longer needed
