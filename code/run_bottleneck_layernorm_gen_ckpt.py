"""LAYERNORM GENERALISATION ON THE MATCHED BOTTLENECK TRACK (Text, embeddings only).

Third strategy experiment (Dec 9, 2026). Experiment (b) (the tune driver
run_bottleneck_tune_ckpt.py) found, at k=8 only: the layer-norm angle
mapping gives VQC tuned macro-F1 0.7976 (tau 0.5) / 0.7983 (tuned),
against a fairly tuned classical MLP at 0.7931 / 0.7939: quantum ahead
by +0.44, still a tie under the 1-point rule, but the FIRST time quantum
is ahead on any track. Layernorm HURT on the PLS track, so the effect
may be bottleneck-specific and k-specific. This driver tests whether it
generalises across bottleneck widths, and whether cosine/pool dragged
the combined variant (0.7959) below layernorm alone (0.7983).

Variants (L=2 fixed, same definitions as run_bottleneck_tune_ckpt.py):
  layernorm        lr 0.03 + layer-norm angle mapping (per-sample
                    standardise the bottleneck output across the feature
                    dim, clip to [-3,3], map to [0,pi]) INSTEAD of
                    pi*sigmoid. No fitted parameters, so no leakage is
                    possible. Run at k=6, 10, 12 (12 fits): the k=8
                    anchor already exists from experiment (b) and is
                    NOT re-run.
  layernorm_lr0003 layernorm mapping + Adam lr 0.003, plateau scheduler,
                    NO cosine, NO pool. Run at k=8 only (4 fits). This
                    isolates whether cosine/pool dragged combined below
                    layernorm alone: the combined variant in experiment
                    (b) picked lr 0.003 on validation and added cosine
                    + pool on top of layernorm; if this variant matches
                    or beats combined (0.7959), the drag came from
                    cosine/pool, not from the low lr.

What this can and cannot show: it tests whether the layernorm gain is
real at other widths and whether the combined shortfall was cosine/pool.
It CANNOT itself produce a counted win by itself: the classical
baselines are FROZEN from Step 1 (tuned MLP k6 0.7929, k8 0.7939,
k10 0.7918, k12 0.7953, NOT retrained here), and a counted win needs
quantum over the frozen MLP by more than 1 point at the same k
(above 0.8029 / 0.8039 / 0.8018 / 0.8053). Screening note: the
layer-norm mapping changes the hybrid definition vs the synopsis's
shared VQC family. 
Architecture (identical to Step 1 and to the tune driver): 384-dim
SBERT -> Linear(384,k) -> angle mapping -> Data Re-uploading VQC
(k qubits, L=2, fastsimRU) -> head Linear(k,16)->Tanh->Linear(16,1).
Same protocol as the tune driver: grouped splits, StandardScaler fit
on the train fold only, embeddings only (NO length feature; PLS9/PLS11
are closed), max 40 epochs / patience 10 on validation macro-F1,
threshold tuning (tau grid 0.05..0.95 step 0.01, first-max on
validation, test scored once), per-seed .npz val/test logits,
per-epoch atomic checkpoints with resume (including the
ep = start_ep - 1 fix), checkpoint deleted after the fit. VQC ONLY:
no classical arm in this driver.

Use (Kaggle GPU, from . with code/ on PYTHONPATH):
  PYTHONPATH=.:code python -u \
    run_bottleneck_layernorm_gen_ckpt.py 0,1,2,3 layernorm,layernorm_lr0003
Output: qubitsG_bottleneck_layernorm_gen.csv. Estimated time:
~4 min/fit on Kaggle T4 (Step 1 k=8 VQC fits averaged 257 s;
experiment (b) fits similar); 16 fits total (12 layernorm + 4
layernorm_lr0003), about 1 GPU-hour including setup.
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
WORK = RES + ('smoke_blgen/' if SMOKE else '')
if SMOKE:
    os.makedirs(WORK, exist_ok=True)
OUT = WORK + ('qubitsG_bottleneck_layernorm_gen_smoke.csv' if SMOKE else 'qubitsG_bottleneck_layernorm_gen.csv')
SEEDS = [int(s) for s in sys.argv[1].split(',')] if len(sys.argv) > 1 else [0, 1, 2, 3]
VARIANTS = {
    # name: lr, scheduler, angle mapping, EMA checkpoint pool
    'layernorm':        dict(lr=0.03,  sched='plateau', mapping='layernorm', pool=False),
    'layernorm_lr0003': dict(lr=0.003, sched='plateau', mapping='layernorm', pool=False),
}
# Bottleneck widths per variant: layernorm generalises across k (k=8
# already exists from experiment (b)); layernorm_lr0003 only at k=8,
# where the combined variant it is compared against was run.
VARIANT_KS = {
    'layernorm': [6, 10, 12],
    'layernorm_lr0003': [8],
}
VARLIST = [v for v in sys.argv[2].split(',')] if len(sys.argv) > 2 else list(VARIANTS)
for v in VARLIST:
    if v not in VARIANTS:
        raise SystemExit(f'unknown variant {v}; choose from {sorted(VARIANTS)}')
EMA_DECAY = 0.999
L = 2
HEAD_HID_Q = 16
SCALE, MAXEP, PATIENCE, BS, TIME_CAP = np.pi, 40, 10, 64, 41000
if SMOKE: MAXEP, PATIENCE, BS, TIME_CAP = 3, 2, 128, 120
TAUS = np.round(np.arange(0.05, 0.951, 0.01), 2)  # same as threshold_tune_vqc_scores.py
E = np.load(RES + 'emb.npy', allow_pickle=True); meta = pd.read_parquet(RES + 'meta.parquet')
y = (meta.label == 'ai').astype(int).values; g = meta.base_doc_id.values
torch.set_num_threads(os.cpu_count() or 2)
rows = pd.read_csv(OUT).to_dict('records') if os.path.exists(OUT) else []
done = {(int(r['seed']), int(r['bottleneck']), str(r['variant']), round(float(r.get('lr', 0.03)), 4)) for r in rows if 'VQC' in str(r.get('model', ''))}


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


def make_sched(opt, kind):
    if kind == 'cosine':
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAXEP, eta_min=1e-4)
    return torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='max', factor=0.5, patience=8, min_lr=1e-4)


class QuantumArm(torch.nn.Module):
    """Linear(384,k) -> angle mapping -> re-uploading VQC(k, L=2) -> head.
    mapping='sigmoid' is EXACTLY the Step 1 setup (pi*sigmoid); the
    construction order is identical to run_bottleneck_sweep_ckpt.py, so
    the control init is identical. mapping='layernorm' standardises the
    bottleneck output per sample across the feature dim, clips to
    [-3,3] and maps to [0,pi]; no fitted parameters, no leakage.
    Copied verbatim from run_bottleneck_tune_ckpt.py."""
    def __init__(self, k, mapping='sigmoid'):
        super().__init__()
        self.k = k
        self.mapping = mapping
        self.bottleneck = torch.nn.Linear(384, k)
        self.w = torch.nn.Parameter(0.1 * torch.randn(L, k, 3))
        self.a = torch.nn.Parameter(torch.ones(L, k))
        self.b = torch.nn.Parameter(torch.zeros(L, k))
        self.head = torch.nn.Sequential(torch.nn.Linear(k, HEAD_HID_Q), torch.nn.Tanh(),
                                        torch.nn.Linear(HEAD_HID_Q, 1))

    def forward(self, x):
        h = self.bottleneck(x)
        if self.mapping == 'layernorm':
            mu = h.mean(dim=1, keepdim=True); sd = h.std(dim=1, keepdim=True) + 1e-6
            ang = (torch.clamp((h - mu) / sd, -3, 3) + 3.0) / 6.0 * SCALE
        else:
            ang = torch.sigmoid(h) * SCALE
        return self.head(fastsimRU.expz_reupload(ang, self.w, self.a, self.b)).squeeze(-1)


def arm_scores(net, A):
    A = torch.tensor(A, dtype=torch.float32)
    with torch.no_grad():
        return torch.cat([net(A[i:i + 128].to(DEV)).cpu()
                          for i in range(0, len(A), 128)]).numpy()


def ema_init(net):
    return {k: v.detach().clone() for k, v in net.state_dict().items()}


def ema_step(ema, net, decay):
    """One EMA update over every parameter, keyed by state-dict name
    (identical to named_parameters names). No RNG is consumed."""
    with torch.no_grad():
        for name, p in net.named_parameters():
            ema[name].mul_(decay).add_(p.detach(), alpha=1.0 - decay)


def train_quantum(k, variant, spec, lr, Xt, yt, Vt, yva, Tt, yte, seed, base):
    """One VQC fit. Copied from run_bottleneck_tune_ckpt.py train_quantum:
    same init order, same batch order, same plateau scheduler and early
    stopping, plus the variant machinery (cosine scheduler, EMA pool,
    layer-norm mapping) kept intact though both variants here use
    plateau + no pool. The net is built AFTER the seed is set, so
    every fit for a given (seed, k) starts from the same init.
    Checkpoints per epoch; resumes on relaunch; deleted after the fit."""
    model_name = f"VQC_bottleneck_layernorm_gen_{variant}_lr{lr:g}_k{k}"
    ckpt_path = WORK + f'ckpt_bottleneck_layernorm_gen_{variant}_lr{lr:g}_k{k}_s{seed}.pt'
    torch.manual_seed(seed); rng = np.random.RandomState(seed); t0 = time.time()
    net = QuantumArm(k, mapping=spec['mapping']).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = make_sched(opt, spec['sched'])
    best = (-1, None, 0); stop = 'patience'; start_ep = 0
    ema, best_ema = None, None
    if spec['pool']:
        ema = ema_init(net)
        best_ema = (-1, None, 0)
    if os.path.exists(ckpt_path):  # resume mid-fit from last saved epoch
        ck = torch.load(ckpt_path, map_location=DEV, weights_only=False)
        net.load_state_dict(ck['net']); opt.load_state_dict(ck['opt'])
        if ck.get('sched_kind', 'plateau') == spec['sched']:
            sched.load_state_dict(ck['sched'])
        best = (ck['best_f1'], ck['best_net'], ck['best_ep'])
        if spec['pool'] and ck.get('ema') is not None:
            ema = {kk: vv for kk, vv in ck['ema'].items()}
            best_ema = (ck['best_ema_f1'], ck['best_ema_net'], ck['best_ema_ep'])
        rng.set_state(ck['rng']); torch.set_rng_state(ck['torch_rng'])
        start_ep = ck['epoch']; t0 = time.time() - ck['elapsed']
        print(seed, model_name, 'RESUMED from checkpoint at epoch', start_ep, 'best', round(best[0], 4), '@', best[2] + 1, flush=True)
    ep = start_ep - 1  # defined even if resume lands on the final epoch (no loop iterations run)
    for ep in range(start_ep, MAXEP):
        perm = torch.tensor(rng.permutation(len(Xt)), device=DEV)
        for i in range(0, len(perm), BS):
            bidx = perm[i:i + BS]; opt.zero_grad()
            torch.nn.functional.binary_cross_entropy_with_logits(net(Xt[bidx]), yt[bidx]).backward(); opt.step()
            if spec['pool']:
                ema_step(ema, net, EMA_DECAY)
        f1 = f1_score(yva, (arm_scores(net, Vt) > 0).astype(int), average='macro')
        if spec['sched'] == 'cosine':
            sched.step()
        else:
            sched.step(f1)
        if f1 > best[0]: best = (f1, {kk: vv.clone() for kk, vv in net.state_dict().items()}, ep)
        if spec['pool']:
            # Score the EMA weights on validation without disturbing the
            # live parameters: swap in, score, swap the raw state back.
            raw_state = {kk: vv.detach().clone() for kk, vv in net.state_dict().items()}
            net.load_state_dict(ema)
            f1e = f1_score(yva, (arm_scores(net, Vt) > 0).astype(int), average='macro')
            net.load_state_dict(raw_state)
            if f1e > best_ema[0]: best_ema = (f1e, {kk: vv.detach().clone() for kk, vv in ema.items()}, ep)
        print(seed, model_name, DEV, 'ep', ep + 1, 'val', round(f1, 4), 'best', round(best[0], 4), '@', best[2] + 1, round(time.time() - t0), 's', flush=True)
        tmp_ckpt = ckpt_path + '.tmp'
        ckpt = {'epoch': ep + 1, 'elapsed': time.time() - t0,
                'net': {kk: vv.clone() for kk, vv in net.state_dict().items()},
                'opt': opt.state_dict(), 'sched': sched.state_dict(), 'sched_kind': spec['sched'],
                'best_f1': best[0], 'best_net': best[1], 'best_ep': best[2],
                'rng': rng.get_state(), 'torch_rng': torch.get_rng_state()}
        if spec['pool']:
            ckpt['ema'] = {kk: vv.detach().clone() for kk, vv in ema.items()}
            ckpt['best_ema_f1'] = best_ema[0]; ckpt['best_ema_net'] = best_ema[1]; ckpt['best_ema_ep'] = best_ema[2]
        torch.save(ckpt, tmp_ckpt)
        os.replace(tmp_ckpt, ckpt_path)  # atomic: a restart never sees a half-written checkpoint
        if ep - best[2] >= PATIENCE: break
        if time.time() - t0 > TIME_CAP: stop = 'time_cap'; break
    else: stop = 'max_epochs'
    if spec['pool'] and best_ema[0] > best[0]:
        sel_state, pool_pick, sel_f1, sel_ep = best_ema[1], 'ema', best_ema[0], best_ema[2]
    else:
        sel_state, pool_pick, sel_f1, sel_ep = best[1], 'raw', best[0], best[2]
    net.load_state_dict(sel_state); s = arm_scores(net, Tt); sv = arm_scores(net, Vt)
    score_path = WORK + f"scores_bottleneck_layernorm_gen_VQC_k{k}_s{seed}_{variant}_lr{lr:g}.npz"
    np.savez_compressed(score_path, val_logits=sv, test_logits=s, y_val=yva, y_test=yte)
    print(seed, model_name, 'saved scores to', score_path, flush=True)
    n_trainable = sum(p.numel() for p in net.parameters())
    assert n_trainable == (384 * k + k) + 10 * k + (16 * k + 16 + 16 + 1), \
        f"capacity drift at k={k}: {n_trainable}"
    r = metrics(yte, (s > 0).astype(int), s)
    r.update(base, model=model_name, feat='SBERT384-bottleneck', encoding='angle-reupload',
             readout='Z-MLPhead', lr=lr, L=L, variant=variant, sched=spec['sched'],
             mapping=spec['mapping'], pool=int(spec['pool']),
             pool_pick=pool_pick, pool_val_f1_raw=best[0],
             pool_val_f1_ema=(best_ema[0] if spec['pool'] else ''),
             lr_grid_val_f1='', lr_source='fixed', val_f1=sel_f1,
             best_epoch=sel_ep + 1, epochs_run=ep + 1, stop_reason=stop,
             fit_s=time.time() - t0, n_trainable=n_trainable,
             head_hidden=HEAD_HID_Q, score_file=os.path.basename(score_path))
    return r, sv, s, yva, yte, sel_f1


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
    for variant in VARLIST:
        spec = VARIANTS[variant]
        lr = spec['lr']
        for k in VARIANT_KS[variant]:
            base = dict(seed=seed, nq=k, n_features=384, bottleneck=k, n_train=len(itr), n_test=len(ite))
            print(seed, "bottleneck layernorm-gen", variant, "k", k, "train", len(itr), "val", len(iva), "test", len(ite), flush=True)
            if (seed, k, variant, round(lr, 4)) in done: continue
            r, sv, s, _yva, _yte, sel_f1 = train_quantum(k, variant, spec, lr, Xt, yt, Sva, yva, Ste, yte, seed, base)
            r.update(tune_tau(sv, yva, s, yte))
            r['device'] = str(DEV)
            rows.append(r)
            print(seed, r['model'], 'VQC TEST f1', round(r['macro_f1'], 4),
                  'tuned', round(r['macro_f1_tuned'], 4), '@tau', r['tau_star'], 'auc', round(r['auc'], 4), flush=True)
            pd.DataFrame(rows).to_csv(OUT, index=False)
            ckpt_path = WORK + f"ckpt_bottleneck_layernorm_gen_{variant}_lr{lr:g}_k{k}_s{seed}.pt"
            if os.path.exists(ckpt_path): os.remove(ckpt_path)  # fit saved; checkpoint no longer needed
print("DONE", flush=True)
