"""CLASSICAL-WITH-LAYERNORM CHECK (Text, embeddings only).

Dec 10, 2026. Pre-registered in classical_layernorm_check_PROTOCOL.md
BEFORE any fit runs. One question: does giving the classical MLP the
exact same layernorm angle mapping lift it?

Arms (k=8, seeds 0-3):
  control:   Step 1 ClassicalArm EXACTLY as in
             run_bottleneck_sweep_ckpt.py (Linear(384,8) ->
             Linear(8,8)->Tanh -> head Linear(8,17)->Tanh->
             Linear(17,1), 3323 params). Expected to reproduce the
             frozen Step 1 MLP tuned mean 0.7939; sanity check.
  layernorm: identical arm, ONE change: bottleneck output passes
             through the VQC's exact layernorm mapping (per-sample
             mean/std across the 8 dims, clip [-3,3], map to [0,pi])
             before the mid block. 0 added params, 3323 asserted.

Everything else identical to Step 1: same grouped splits, same
StandardScaler fit on train only, same train_arm (Adam, batch 64,
BCE, ReduceLROnPlateau, patience 10, max 40 epochs), same lr grid
[0.001, 0.003, 0.01, 0.03, 0.1] picked on validation macro-F1, same
threshold tuning (tau 0.05..0.95 step 0.01, first-max on validation,
test scored once). Same init order, so both arms start from
identical inits per (seed, lr).

Usage (local CPU, QML venv, from this folder):
  RES=<this folder>/ E2E_OUT=qubitsG_bottleneck_classical_layernorm.csv \
    <venv>/bin/python -u run_classical_layernorm_ckpt.py 0,1,2,3
Output: qubitsG_bottleneck_classical_layernorm.csv. 40 fits total
(2 variants x 4 seeds x 5 lrs); MLP fits take seconds to ~1 min
each on CPU.
"""
import os, sys, time, numpy as np, pandas as pd, torch
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
from hqtc import grouped_split, metrics
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, accuracy_score, balanced_accuracy_score
from sklearn.model_selection import train_test_split
SMOKE = os.environ.get('SMOKE') == '1'
RES = os.environ.get('RES', 'data/')
OUT = RES + os.environ.get('E2E_OUT', 'qubitsG_bottleneck_classical_layernorm.csv')
if SMOKE: OUT = RES + 'qubitsG_bottleneck_classical_layernorm_smoke.csv'
SEEDS = [int(s) for s in sys.argv[1].split(',')] if len(sys.argv) > 1 else [0, 1, 2, 3]
K = 8
LR_GRID = [0.001, 0.003, 0.01, 0.03, 0.1]
HEAD_HID_C = 17
SCALE, MAXEP, PATIENCE, BS, TIME_CAP = np.pi, 40, 10, 64, 41000
if SMOKE: MAXEP, PATIENCE, BS, TIME_CAP = 3, 2, 128, 120
TAUS = np.round(np.arange(0.05, 0.951, 0.01), 2)
E = np.load(RES + 'emb.npy', allow_pickle=True); meta = pd.read_parquet(RES + 'meta.parquet')
y = (meta.label == 'ai').astype(int).values; g = meta.base_doc_id.values
torch.set_num_threads(min(os.cpu_count() or 2, 2))  # local CPU run shares the VM with the Qiskit job; keep it polite
rows = pd.read_csv(OUT).to_dict('records') if os.path.exists(OUT) else []
done = {(r['seed'], str(r.get('variant', ''))) for r in rows}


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


def layernorm_map(h):
    """Verbatim from run_bottleneck_layernorm_k_ckpt.py QuantumArm:
    per-sample standardise across the feature dim, clip to [-3,3],
    map to [0,pi]. No fitted parameters, no leakage possible."""
    mu = h.mean(dim=1, keepdim=True); sd = h.std(dim=1, keepdim=True) + 1e-6
    return (torch.clamp((h - mu) / sd, -3, 3) + 3.0) / 6.0 * SCALE


class ClassicalArm(torch.nn.Module):
    """Step 1 classical arm, with an optional layernorm mapping on the
    bottleneck output (the ONE change under test). Construction order
    is identical for both variants, so both start from the same init
    per (seed, lr)."""
    def __init__(self, k, mapping='none'):
        super().__init__()
        self.k = k
        self.mapping = mapping
        self.bottleneck = torch.nn.Linear(384, k)
        self.mid = torch.nn.Linear(k, k)
        self.head = torch.nn.Sequential(torch.nn.Linear(k, HEAD_HID_C), torch.nn.Tanh(),
                                        torch.nn.Linear(HEAD_HID_C, 1))

    def forward(self, x):
        h = self.bottleneck(x)
        if self.mapping == 'layernorm':
            h = layernorm_map(h)
        h = torch.tanh(self.mid(h))
        return self.head(h).squeeze(-1)


def arm_scores(net, A):
    A = torch.tensor(A, dtype=torch.float32)
    with torch.no_grad():
        return torch.cat([net(A[i:i + 128].to(DEV)).cpu()
                          for i in range(0, len(A), 128)]).numpy()


def train_arm(make_net, model_name, Xt, yt, Vt, yva, Tt, yte, seed, base, lr, ckpt_path, score_tag=''):
    """Verbatim training loop from run_bottleneck_sweep_ckpt.py."""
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
    ep = start_ep - 1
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
    score_path = RES + f"scores_classical_layernorm_{model_name}_k{K}_s{seed}{score_tag}.npz"
    np.savez_compressed(score_path, val_logits=sv, test_logits=s, y_val=yva, y_test=yte)
    print(seed, model_name, 'saved scores to', score_path, flush=True)
    n_trainable = sum(p.numel() for p in net.parameters())
    assert n_trainable == 3323, f"capacity drift: {n_trainable} != 3323"
    r = metrics(yte, (s > 0).astype(int), s)
    r.update(base, model=model_name, feat='SBERT384-bottleneck', encoding='linear',
             readout='MLPhead', lr=lr, L='', val_f1=best[0],
             best_epoch=best[2] + 1, epochs_run=ep + 1, stop_reason=stop,
             fit_s=time.time() - t0, n_trainable=n_trainable,
             head_hidden=HEAD_HID_C, score_file=os.path.basename(score_path))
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
    base = dict(seed=seed, nq=K, n_features=384, bottleneck=K, n_train=len(itr), n_test=len(ite))
    print(seed, "classical layernorm check k", K, "train", len(itr), "val", len(iva), "test", len(ite), flush=True)
    for variant, mapping in [('control', 'none'), ('layernorm', 'layernorm')]:
        mname = f"MLP_layernorm_{variant}"
        if (seed, variant) in done: continue
        grid = []
        for lr in LR_GRID:
            rr = train_arm(lambda: ClassicalArm(K, mapping=mapping), mname, Xt, yt, Sva, yva, Ste, yte,
                           seed, base, lr, f'ckpt_classical_layernorm_{mname}_k{K}_lr{lr:g}_s{seed}.pt',
                           score_tag=f'_{variant}_lr{lr:g}')
            rr['variant'] = variant; rr['mapping'] = mapping
            grid.append(rr)
        best_rr = max(grid, key=lambda d: d['val_f1'])
        best_rr['lr_grid_val_f1'] = ';'.join(f"{d['lr']}:{d['val_f1']:.4f}" for d in grid)
        for d in grid:
            d['lr_grid_val_f1'] = best_rr['lr_grid_val_f1']
        rows.append(best_rr); pd.DataFrame(rows).to_csv(OUT, index=False)
        print(seed, mname, 'lr grid picked', best_rr['lr'], 'val', round(best_rr['val_f1'], 4),
              'grid', best_rr['lr_grid_val_f1'], flush=True)
print("DONE", flush=True)
