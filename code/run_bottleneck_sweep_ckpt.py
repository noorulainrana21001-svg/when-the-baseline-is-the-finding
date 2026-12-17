"""MATCHED END-TO-END BOTTLENECK SWEEP (Text, embeddings only).

Extends run_bottleneck10_e2e_ckpt.py (k=10, VQC 0.7356 vs matched MLP
0.6831, +5.25 points, won all 4 seeds; post-hoc threshold-tuned
0.7366 vs 0.6885) to widths k = 6, 8, 10, 12. k=10 is re-run under
the SAME fair treatment as the other widths (classical arm its own
lr grid, both arms validation threshold tuning), so the existing k=10
win is re-verified rather than taken on trust from the old run, whose
classical arm inherited the VQC's lr 0.03 and had no threshold tuning.
Embeddings only: 384-dim SBERT, NO length feature (PLS9/PLS11 are
closed as targets since word count alone scores 0.819, a dataset
shortcut). Neither arm uses offline PLS: the k-dim compression is
learned JOINTLY with the rest of each model.

  Quantum arm:   384-dim SBERT -> Linear(k) -> Data Re-uploading VQC
                 (k qubits, L=2, same fastsimRU circuit as the
                 re-uploading driver) -> head Linear(k,16)->Tanh->
                 Linear(16,1). Bottleneck outputs mapped to angles by
                 pi*sigmoid.
  Classical arm: 384-dim SBERT -> Linear(k) -> Linear(k,k)->Tanh
                 -> head Linear(k,Hc)->Tanh->Linear(Hc,1).

Capacity match (trainable parameters): the mid-block counts cross at
k=9 (quantum 10k vs classical k^2+k), so with identical heads the
mismatch is 0.72% at k=6 and k=12. The QUANTUM arm is kept exactly
as in the k=10 run (head hidden 16); only the CLASSICAL head width
Hc is adjusted per k so total parameters match within 0.2%:

  k=6:  Hc=18, Q=2499, C=2497 (diff 2, 0.08%)
  k=8:  Hc=17, Q=3321, C=3323 (diff 2, 0.06%)
  k=10: Hc=15, Q=4143, C=4141 (diff 2, 0.05%)
  k=12: Hc=14, Q=4965, C=4973 (diff 8, 0.16%)

The classical arm is never the smaller model except by 2 params at
k=6 and k=10 (0.08% and 0.05%). The adjustment is asserted in code (fails loudly if any k
misses 0.2%). The ONLY structural difference is VQC vs a
linear+Tanh block, plus the documented head-width parity adjustment.

Fixes vs the k=10 run:
  1. The classical arm gets its OWN lr grid (0.001, 0.003, 0.01, 0.03, 0.1),
     picked on validation macro-F1 per (seed, k), instead of
     inheriting the VQC's 0.03. Each lr fit starts from the SAME
     seed-determined init, so only lr differs. The full grid's val
     scores are recorded in lr_grid_val_f1.
  2. BOTH arms get validation threshold tuning (same rule as
     threshold_tune_vqc_scores.py: tau grid 0.05..0.95 step 0.01,
     first-max on validation macro-F1, test scored once with tau*).
     The tau=0.5 score is always reported alongside.

Protocol: grouped 60/15/25 splits by base_doc_id (hqtc.grouped_split,
full test 16,584 rows). The 384-dim inputs are standardised with a
StandardScaler fit on the TRAIN fold only. Adam, batch 64,
BCEWithLogitsLoss, ReduceLROnPlateau, early stopping patience 10 on
validation macro-F1, max 40 epochs (same as the k=10 run and the
re-uploading driver; the pre-declared epoch cap is 1000, 40 is the
per-run max used throughout). Validation-only decisions, test scored
once. Per-sample val/test logits of the best checkpoint are saved to
scores_bottleneck_sweep_<arm>_k<k>_s<seed>.npz for audit.

Checkpointing: per (arm, seed, k) and, for the classical arm, per lr:
state dict + optimiser + scheduler + best weights + RNG saved after
every epoch, resumed on relaunch, deleted after the fit. Smoke test
(SMOKE=1): tiny subsample (train 1500, val 300, test 400), 3 epochs,
full classical lr grid on the tiny data.

Usage (Kaggle GPU, from . with code/ on PYTHONPATH):
  PYTHONPATH=.:code python -u \
    run_bottleneck_sweep_ckpt.py 0,1,2,3 6,8,10,12
Output: qubitsG_bottleneck_sweep.csv (or E2E_OUT). Estimated time:
~3-4 min/seed/k for the quantum arm at 10q on GPU, seconds for the
classical arm (x4 for its lr grid).
"""
import os, sys, time, numpy as np, pandas as pd, torch
import fastsimRU
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from hqtc import grouped_split, metrics
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split
SMOKE = os.environ.get('SMOKE') == '1'
RES = os.environ.get('RES', 'data/')
OUT = RES + os.environ.get('E2E_OUT', 'qubitsG_bottleneck_sweep.csv')
if SMOKE: OUT = RES + 'qubitsG_bottleneck_sweep_smoke.csv'
SEEDS = [int(s) for s in sys.argv[1].split(',')] if len(sys.argv) > 1 else [0, 1, 2, 3]
KS = [int(s) for s in sys.argv[2].split(',')] if len(sys.argv) > 2 else [6, 8, 10, 12]
L, LR_Q = 2, 0.03
LR_GRID = [0.001, 0.003, 0.01, 0.03, 0.1]
# Classical head hidden width per k (quantum head stays 16, as in the
# k=10 run). Chosen so total trainable params match within 0.2%.
HEAD_HID_C = {6: 18, 8: 17, 10: 15, 12: 14}
HEAD_HID_Q = 16
SCALE, MAXEP, PATIENCE, BS, TIME_CAP = np.pi, 40, 10, 64, 41000
if SMOKE: MAXEP, PATIENCE, BS, TIME_CAP = 3, 2, 128, 120
TAUS = np.round(np.arange(0.05, 0.951, 0.01), 2)  # same as threshold_tune_vqc_scores.py
E = np.load(RES + 'emb.npy', allow_pickle=True); meta = pd.read_parquet(RES + 'meta.parquet')
y = (meta.label == 'ai').astype(int).values; g = meta.base_doc_id.values
torch.set_num_threads(os.cpu_count() or 2)
rows = pd.read_csv(OUT).to_dict('records') if os.path.exists(OUT) else []
done = {(r['seed'], int(r['bottleneck']), str(r.get('model', ''))) for r in rows}


def n_params_q(k):
    """Quantum arm total: bottleneck + VQC mid (w 6k + a 2k + b 2k) + head(16)."""
    return (384 * k + k) + 10 * k + (16 * k + 16 + 16 + 1)


def n_params_c(k):
    """Classical arm total: bottleneck + mid (k^2+k) + head(Hc)."""
    hc = HEAD_HID_C[k]
    return (384 * k + k) + (k * k + k) + (k * hc + hc + hc + 1)


for _k in KS:
    _dq = abs(n_params_q(_k) - n_params_c(_k)) / max(n_params_q(_k), n_params_c(_k))
    print(f"capacity k={_k}: Q={n_params_q(_k)} C={n_params_c(_k)} "
          f"diff={n_params_q(_k) - n_params_c(_k)} ({100 * _dq:.2f}%)", flush=True)
    assert _dq <= 0.002, f"capacity match missed 0.2% at k={_k}"


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def tune_tau(val_logits, y_val, test_logits, y_test):
    """Validation threshold tuning, same rule as threshold_tune_vqc_scores.py:
    tau grid 0.05..0.95 step 0.01, first-max on validation macro-F1
    (strict > keeps the lowest tau on ties). Test scored once with tau*."""
    pv, pt = sigmoid(val_logits), sigmoid(test_logits)
    f1_05 = f1_score(y_val, (pv >= 0.5).astype(int), average='macro')
    best_tau, best_f1 = 0.5, f1_05
    for tau in TAUS:
        f1 = f1_score(y_val, (pv >= tau).astype(int), average='macro')
        if f1 > best_f1:
            best_f1, best_tau = f1, float(tau)
    pred_t = (pt >= best_tau).astype(int)
    return dict(tau_star=best_tau, val_f1_tau05=f1_05, val_f1_tuned=best_f1,
                macro_f1_tuned=f1_score(y_test, pred_t, average='macro'),
                test_acc_tuned=accuracy_score(y_test, pred_t),
                test_bal_acc_tuned=balanced_accuracy_score(y_test, pred_t))


class QuantumArm(torch.nn.Module):
    """Linear(384,k) -> pi*sigmoid -> re-uploading VQC(k, L=2) -> head."""
    def __init__(self, k):
        super().__init__()
        self.k = k
        self.bottleneck = torch.nn.Linear(384, k)
        self.w = torch.nn.Parameter(0.1 * torch.randn(L, k, 3))
        self.a = torch.nn.Parameter(torch.ones(L, k))
        self.b = torch.nn.Parameter(torch.zeros(L, k))
        self.head = torch.nn.Sequential(torch.nn.Linear(k, HEAD_HID_Q), torch.nn.Tanh(),
                                        torch.nn.Linear(HEAD_HID_Q, 1))

    def forward(self, x):
        ang = torch.sigmoid(self.bottleneck(x)) * SCALE
        return self.head(fastsimRU.expz_reupload(ang, self.w, self.a, self.b)).squeeze(-1)


class ClassicalArm(torch.nn.Module):
    """Linear(384,k) -> Linear(k,k)->Tanh -> head (hidden Hc per k)."""
    def __init__(self, k):
        super().__init__()
        self.k = k
        self.bottleneck = torch.nn.Linear(384, k)
        self.mid = torch.nn.Linear(k, k)
        self.head = torch.nn.Sequential(torch.nn.Linear(k, HEAD_HID_C[k]), torch.nn.Tanh(),
                                        torch.nn.Linear(HEAD_HID_C[k], 1))

    def forward(self, x):
        h = torch.tanh(self.mid(self.bottleneck(x)))
        return self.head(h).squeeze(-1)


def arm_scores(net, A):
    A = torch.tensor(A, dtype=torch.float32)
    with torch.no_grad():
        return torch.cat([net(A[i:i + 128].to(DEV)).cpu()
                          for i in range(0, len(A), 128)]).numpy()


def train_arm(make_net, model_name, Xt, yt, Vt, yva, Tt, yte, seed, base, lr, ckpt_path, score_tag=''):
    """Shared training loop for one arm. The net is built AFTER the seed
    is set, so every fit for a given (seed, k) starts from the same
    init. Returns the row dict. Checkpoints per epoch; resumes on
    relaunch; checkpoint deleted after the fit. score_tag is appended
    to the saved logits filename (used to keep the classical lr-grid
    fits' logits separate)."""
    ckpt_path = RES + ckpt_path
    torch.manual_seed(seed); rng = np.random.RandomState(seed); t0 = time.time()
    net = make_net().to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=8, min_lr=1e-4)
    best = (-1, None, 0); stop = 'patience'; start_ep = 0
    if os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=DEV, weights_only=False)
        net.load_state_dict(ck['net']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched'])
        best = (ck['best_f1'], ck['best_net'], ck['best_ep'])
        rng.set_state(ck['rng']); torch.set_rng_state(ck['torch_rng'])
        start_ep = ck['epoch']; t0 = time.time() - ck['elapsed']
        print(seed, model_name, 'RESUMED from checkpoint at epoch', start_ep, 'best', round(best[0], 4), '@', best[2] + 1, flush=True)
    ep = start_ep - 1  # defined even if resume lands on the final epoch (no loop iterations run)
    for ep in range(start_ep, MAXEP):
        perm = torch.tensor(rng.permutation(len(Xt)), device=DEV)
        for i in range(0, len(perm), BS):
            bidx = perm[i:i + BS]; opt.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(net(Xt[bidx]), yt[bidx]).backward(); opt.step()
        f1 = f1_score(yva, (arm_scores(net, Vt) > 0).astype(int), average='macro'); sched.step(f1)
        if f1 > best[0]: best = (f1, {k: v.clone() for k, v in net.state_dict().items()}, ep)
        print(seed, model_name, DEV, 'ep', ep + 1, 'val', round(f1, 4), 'best', round(best[0], 4), '@', best[2] + 1, round(time.time() - t0), 's', flush=True)
        tmp_ckpt = ckpt_path + '.tmp'
        torch.save({'epoch': ep + 1, 'elapsed': time.time() - t0,
                    'net': {k: v.clone() for k, v in net.state_dict().items()},
                    'opt': opt.state_dict(), 'sched': sched.state_dict(),
                    'best_f1': best[0], 'best_net': best[1], 'best_ep': best[2],
                    'rng': rng.get_state(), 'torch_rng': torch.get_rng_state()}, tmp_ckpt)
        os.replace(tmp_ckpt, ckpt_path)
        if ep - best[2] >= PATIENCE: break
        if time.time() - t0 > TIME_CAP: stop = 'time_cap'; break
    else: stop = 'max_epochs'
    net.load_state_dict(best[1]); s = arm_scores(net, Tt); sv = arm_scores(net, Vt)
    score_path = RES + f"scores_bottleneck_sweep_{model_name}_k{base['bottleneck']}_s{seed}{score_tag}.npz"
    np.savez_compressed(score_path, val_logits=sv, test_logits=s, y_val=yva, y_test=yte)
    print(seed, model_name, 'saved scores to', score_path, flush=True)
    n_trainable = sum(p.numel() for p in net.parameters())
    r = metrics(yte, (s > 0).astype(int), s)
    r.update(base, model=model_name, feat='SBERT384-bottleneck', encoding='angle-reupload' if 'VQC' in model_name else 'linear',
             readout='Z-MLPhead' if 'VQC' in model_name else 'MLPhead',
             lr=lr, L=L if 'VQC' in model_name else '', val_f1=best[0],
             best_epoch=best[2] + 1, epochs_run=ep + 1, stop_reason=stop,
             fit_s=time.time() - t0, n_trainable=n_trainable,
             head_hidden=HEAD_HID_Q if 'VQC' in model_name else HEAD_HID_C[base['bottleneck']],
             score_file=os.path.basename(score_path))
    r.update(tune_tau(sv, yva, s, yte))
    r['device'] = str(DEV)
    print(seed, model_name, 'TEST f1', round(r['macro_f1'], 4),
          'tuned', round(r['macro_f1_tuned'], 4), '@tau', r['tau_star'],
          'auc', round(r['auc'], 4), flush=True)
    if os.path.exists(ckpt_path): os.remove(ckpt_path)
    return r


for seed in SEEDS:
    tr, va, te = grouped_split(g, seed); itr, iva, ite = np.where(tr)[0], np.where(va)[0], np.where(te)[0]
    if SMOKE: itr, iva, ite = itr[:1500], iva[:300], ite[:400]
    ytr, yva, yte = y[itr], y[iva], y[ite]
    if len(itr) > 100000:
        _idx = train_test_split(np.arange(len(itr)), train_size=8000, random_state=0, stratify=ytr)[0]
        itr = itr[_idx]; ytr = ytr[_idx]
        print(seed, "subsampled train to", len(itr), "rows, stratified, random_state=0", flush=True)
    sc = StandardScaler().fit(E[itr])  # train fold only
    Str, Sva, Ste = sc.transform(E[itr]), sc.transform(E[iva]), sc.transform(E[ite])
    Xt = torch.tensor(Str, dtype=torch.float32, device=DEV)
    yt = torch.tensor(ytr, dtype=torch.float32, device=DEV)
    for k in KS:
        base = dict(seed=seed, nq=k, n_features=384, bottleneck=k, n_train=len(itr), n_test=len(ite))
        print(seed, "bottleneck sweep k", k, "train", len(itr), "val", len(iva), "test", len(ite), flush=True)
        # --- quantum arm: single fit at lr 0.03 (the k=10 control value) ---
        qname = f"VQC_e2e_bottleneck{k}"
        if (seed, k, qname) not in done:
            r = train_arm(lambda: QuantumArm(k), qname, Xt, yt, Sva, yva, Ste, yte,
                          seed, base, LR_Q, f'ckpt_bottleneck_sweep_{qname}_s{seed}.pt')
            rows.append(r); pd.DataFrame(rows).to_csv(OUT, index=False)
        # --- classical arm: own lr grid, picked on validation macro-F1 ---
        mname = f"MLP_e2e_bottleneck{k}"
        if (seed, k, mname) not in done:
            grid = []
            for lr in LR_GRID:
                rr = train_arm(lambda: ClassicalArm(k), mname, Xt, yt, Sva, yva, Ste, yte,
                               seed, base, lr, f'ckpt_bottleneck_sweep_{mname}_k{k}_lr{lr:g}_s{seed}.pt',
                               score_tag=f'_lr{lr:g}')
                grid.append(rr)
            best_rr = max(grid, key=lambda d: d['val_f1'])
            best_rr['lr_grid_val_f1'] = ';'.join(f"{d['lr']}:{d['val_f1']:.4f}" for d in grid)
            for d in grid:
                d['lr_grid_val_f1'] = best_rr['lr_grid_val_f1']
            rows.append(best_rr); pd.DataFrame(rows).to_csv(OUT, index=False)
            print(seed, mname, 'lr grid picked', best_rr['lr'], 'val', round(best_rr['val_f1'], 4),
                  'grid', best_rr['lr_grid_val_f1'], flush=True)
print("DONE", flush=True)
