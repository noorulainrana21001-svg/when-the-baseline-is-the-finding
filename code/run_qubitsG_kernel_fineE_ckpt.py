"""ABLATION RUN 4, PART C FINE-E: full-data kernel via explicit features
(from kernel-fine-tuning-spec.md, decision 2026-12-01: cheap
ones first, then full-data).

The maths: the fidelity kernel k(x, x') = |<phi(x)|phi(x')>|^2 equals the
Hilbert-Schmidt inner product of the density matrices rho(x) =
|phi(x)><phi(x)|, so a kernel SVM on it is EXACTLY a linear SVM on the
explicit real features vec(rho(x)) (65,536 numbers at 8 qubits). That
runs the kernel method on all 39,791 rows without ever building the
12.7 GB Gram matrix.

vec(rho) uses [diag; sqrt(2)*Re(upper); sqrt(2)*Im(upper)] so the
Euclidean dot product equals Tr(rho(x) rho(x')). Verified 2026-12-02
in /tmp/fineE_math_check.py: explicit Gram vs FidelityStatevectorKernel
max abs diff 3.6e-15 (train-train) and 9.7e-17 (val-train).

Two modes (FINE_E_MODE):
- exact (default): linear SVC on the explicit features. Used for the
  equivalence check at 400 rows: it must reproduce the Qiskit kernel
  result at the Fine-A setting (bw 0.1 seeds 0-3, 0.15 seed 4, C 0.001,
  mean 0.7047) before the driver is trusted at full data. The check
  also compares the explicit Gram against the Qiskit Gram and records
  the max abs diff in the row params.
- sgd: chunked SGD linear SVM (hinge loss) for full data. The full
  feature matrix (39,791 x 65,536) does not fit in memory, so rows are
  streamed in batches from cached statevectors and the weights are
  updated by partial_fit. Best epoch is picked on validation macro-F1
  (early stopping, same rule as the other drivers). The SGD-vs-exact
  gap is measured at 400 rows first; if it is large, the full-data SGD
  number is reported with that gap stated, not hidden. MEASURED
  2026-12-02: the default SGD settings (15 epochs, batch 512,
  lr 'optimal') do NOT learn at 400 rows: 0.4286/0.4286/0.2000/0.4286
  vs exact 0.7117/0.7032/0.6913/0.7208, a ~28-point gap. Do NOT run
  the full-data SGD until a tuned setting (small batch, many epochs,
  constant lr, averaged weights) matches the exact SVC at 400 rows
  within about 1 point.

Statevectors are cached to disk per (seed, bw, n_train) as
psi_E_s{seed}_bw{bw}_n{n_train}.npz (train/val/test psi arrays,
complex128). A relaunch reuses the cache.
Scoring uses the quadratic form psi^dagger W psi + b, where W is the
Hermitian matrix built from the weight vector w, so val/test features
are never materialised.

Setup is EXACTLY the Part B setup: balanced per class for n_train
rows (exact mode), TEST_N 5000 stratified, PLS8 features, grouped
60/15/25 splits by base_doc_id, seeds 0-4. Classical LR and MLP
retrained per seed on the same features and splits (run_improved grids).
Full-data mode (n_train 'full'): ALL train-pool rows (39,791), no
balanced subsample, because the point is the full-data kernel.
Rules: decisions on validation only; test scored once per seed;
pre-declared (bw, C), no win-conditioned stopping, no cherry-picking
seeds. Writes to its own files; never touches any other results file.

Checkpointing: the unit of work is one seed. After each seed the CSV
row is written immediately; a relaunch skips seeds already in the CSV.
Smoke test (SMOKE=1): tiny subsample (n_train=100, val/test 1000 rows),
seeds as given. Must pass before any real run: (1) an uninterrupted
smoke run records final macro-F1s; (2) a smoke run killed mid-way and
relaunched must give IDENTICAL macro-F1s and must resume from the
killed seed, not restart. If they differ, do NOT use this driver.

Usage:
  # Equivalence check, exact mode, Fine-A setting (must match 0.7047):
  FINE_OUT=qubitsG_kernel_fineE.csv FINE_BW=0.1 FINE_C=0.001 \
    RES=<...> venv/bin/python -u run_qubitsG_kernel_fineE_ckpt.py 0,1,2,3 400
  FINE_OUT=qubitsG_kernel_fineE.csv FINE_BW=0.15 FINE_C=0.001 \
    RES=<...> venv/bin/python -u run_qubitsG_kernel_fineE_ckpt.py 4 400
  # SGD-vs-exact gap at 400 rows (same setting, sgd mode):
  FINE_E_MODE=sgd FINE_OUT=qubitsG_kernel_fineE_sgd400.csv FINE_BW=0.1 FINE_C=0.001 \
    RES=<...> venv/bin/python -u run_qubitsG_kernel_fineE_ckpt.py 0,1,2,3 400
  # Full data, Fine-D winners per seed (bw 0.1, 0.075, 0.1, 0.05, 0.05; C 0.0003):
  FINE_E_MODE=sgd FINE_OUT=qubitsG_kernel_fineE_full.csv FINE_BW=0.1 FINE_C=0.0003 \
    RES=<...> venv/bin/python -u run_qubitsG_kernel_fineE_ckpt.py 0 full
"""
import os, sys, time, json, numpy as np, pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             roc_auc_score)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

SMOKE = os.environ.get('SMOKE') == '1'
RES = os.environ.get('RES', 'data/')
MODE = os.environ.get('FINE_E_MODE', 'exact')
if MODE not in ('exact', 'sgd', 'wsgd'):
    raise SystemExit(f"FINE_E_MODE must be exact, sgd or wsgd, got {MODE}")
MODEL = {'exact': 'B_QKE_Qiskit_E', 'sgd': 'B_QKE_Qiskit_E_sgd',
         'wsgd': 'B_QKE_Qiskit_E_wsgd'}[MODE]
DEFAULT_OUT = ('qubitsG_kernel_fineE_smoke.csv' if SMOKE else
               'qubitsG_kernel_fineE.csv' if MODE == 'exact' else
               'qubitsG_kernel_fineE_sgd400.csv' if MODE == 'sgd' else
               'qubitsG_kernel_fineE_wsgd.csv')
OUT = RES + os.environ.get('FINE_OUT', DEFAULT_OUT)
BW = float(os.environ.get('FINE_BW', '0.1'))
C_VAL = float(os.environ.get('FINE_C', '0.001'))
EPOCHS = int(os.environ.get('FINE_E_EPOCHS', '50' if MODE == 'wsgd' else '15'))
BATCH = int(os.environ.get('FINE_E_BATCH', '512'))
SGD_AVG = os.environ.get('FINE_E_AVG', '0') == '1'
SGD_LR = os.environ.get('FINE_E_LR', 'optimal')
SGD_ETA0 = float(os.environ.get('FINE_E_ETA0', '0.01'))
# class_weight='balanced' for the SGD (FINE_E_CLASS_W=1): the full-data
# train pool is UNBALANCED (~3:1 AI:human), unlike the balanced
# subsamples used at 400-1600 rows. Without it the SGD's unregularized
# intercept drifts toward the majority class and the model collapses
# to a constant predictor (val 0.4286 at every epoch, seed 0 full data,
# 2026-12-02). class_weight keeps all 39,791 rows while balancing the
# updates; it is the solver-level analogue of the balanced subsampling
# used at small data.
SGD_CLASS_W = os.environ.get('FINE_E_CLASS_W', '0') == '1'
E = np.load(RES + 'emb.npy', allow_pickle=True)
meta = pd.read_parquet(RES + 'meta.parquet')
y = (meta.label == 'ai').astype(int).values
g = meta.base_doc_id.values
SEEDS = [int(s) for s in sys.argv[1].split(',')] if len(sys.argv) > 1 else [0, 1, 2, 3, 4]
N_TRAIN_ARG = sys.argv[2] if len(sys.argv) > 2 else '400'
FULL = (N_TRAIN_ARG == 'full')
N_TRAIN = None if FULL else int(N_TRAIN_ARG)
TEST_N = 5000
if not FULL and N_TRAIN not in (100, 200, 400, 800):
    raise SystemExit(f"n_train {N_TRAIN} not allowed in exact mode: use "
                     f"100, 200, 400, 800 or 'full' (sgd mode only)")
if FULL and MODE not in ('sgd', 'wsgd'):
    raise SystemExit("full data needs FINE_E_MODE=sgd or wsgd (the exact "
                     "mode cannot hold the full feature matrix)")
if SMOKE:
    N_TRAIN, TEST_N, VAL_N = 100, 1000, 1000
    FULL = False
else:
    VAL_N = None

rows = pd.read_csv(OUT).to_dict('records') if os.path.exists(OUT) else []


def _params_of(r):
    try:
        return json.loads(r.get('params', '{}'))
    except Exception:
        return {}


done_kernel = {(r['seed']) for r in rows if str(r.get('model', '')) == MODEL}
done_classical = {(r['seed'], str(r.get('model', ''))) for r in rows
                  if str(r.get('model', '')) in ('LR', 'MLP')}


def save():
    pd.DataFrame(rows).to_csv(OUT, index=False)


def make_splits(y, groups, seed, test_n):
    """Exact replica of code/run_improved.py make_splits."""
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    tr_val_idx, test_idx = next(gss.split(np.zeros(len(y)), y, groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed + 1000)
    tr_idx, val_idx = next(gss2.split(np.zeros(len(tr_val_idx)), y[tr_val_idx],
                                      groups[tr_val_idx]))
    tr_idx, val_idx = tr_val_idx[tr_idx], tr_val_idx[val_idx]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_n, random_state=seed)
    _, test_sub = next(sss.split(np.zeros(len(test_idx)), y[test_idx]))
    test_idx = test_idx[test_sub]
    return tr_idx, val_idx, test_idx


def balanced_sample(y, idx, n_per_class, seed):
    """Exact replica of code/run_improved.py balanced_sample."""
    rng = np.random.RandomState(seed)
    out = []
    for c in (0, 1):
        pool = idx[y[idx] == c]
        out.append(rng.choice(pool, size=n_per_class, replace=False))
    return np.concatenate(out)


def build_pls8(X, y, tr_idx):
    """Exact replica of code/run_improved.py build_features for PLS8."""
    sc = StandardScaler().fit(X[tr_idx])
    Xs = sc.transform(X)
    m = PLSRegression(n_components=8)
    m.fit(Xs[tr_idx], y[tr_idx])
    return m.transform(Xs)


def metrics(y_true, y_pred, y_score):
    return {
        "acc": accuracy_score(y_true, y_pred),
        "bal_acc": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        "auc": roc_auc_score(y_true, y_score),
    }


def run_classical(X8, y, tr_s, val_idx, test_idx, model):
    """run_improved grids: LR C 0.01..1000; MLP hidden (16,)/(64,)."""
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
        clf.fit(X8[tr_s], y[tr_s])
        fit_s = time.time() - t0
        vpred = clf.predict(X8[val_idx])
        vf1 = f1_score(y[val_idx], vpred, average="macro")
        if best is None or vf1 > best["val_f1"]:
            best = {"clf": clf, "val_f1": vf1, "fit_s": fit_s}
    t0 = time.time()
    tpred = best["clf"].predict(X8[test_idx])
    infer_s = time.time() - t0
    clf = best["clf"]
    if hasattr(clf, "decision_function"):
        tscore = clf.decision_function(X8[test_idx])
    else:
        tscore = clf.predict_proba(X8[test_idx])[:, 1]
    m = metrics(y[test_idx], tpred, tscore)
    p = clf.get_params()
    params = {"C": p["C"]} if model == "LR" else {"h": p["hidden_layer_sizes"]}
    return m, best["val_f1"], best["fit_s"], infer_s, params


# ---- explicit-features kernel machinery (reps 1, full entanglement) ----

def _fmap():
    from qiskit.circuit.library import ZZFeatureMap
    return ZZFeatureMap(feature_dimension=8, reps=1, entanglement="full")


def psi_for_rows(X, fmap):
    """Statevectors (n, 256) complex128 for rows of X (already scaled by bw)."""
    from qiskit.quantum_info import Statevector
    n = X.shape[0]
    psi = np.empty((n, 256), dtype=np.complex128)
    for i, row in enumerate(X):
        psi[i] = Statevector(fmap.assign_parameters(row)).data
    return psi


def phi_batch(psi_batch, dtype=np.float64):
    """Real vec(rho) features (n, 65536); dot product = fidelity.
    Per-row loop (2026-12-02): a vectorized gather version was tried
    and measured SLOWER (9.8 ms/row vs 1.4 ms/row for the loop), because
    the fancy-index gathers on the upper-triangle pairs are strided
    reads. The loop stays. At 1.4 ms/row a full-data epoch (39,791
    rows) costs ~56 s of feature computation.
    """
    n, dim = psi_batch.shape
    iu = np.triu_indices(dim, k=1)
    out = np.empty((n, dim + 2 * len(iu[0])), dtype=dtype)
    for i, psi in enumerate(psi_batch):
        rho = np.outer(psi, psi.conj())
        out[i, :dim] = rho.diagonal().real
        out[i, dim:dim + len(iu[0])] = np.sqrt(2) * rho[iu].real
        out[i, dim + len(iu[0]):] = np.sqrt(2) * rho[iu].imag
    return out


def w_to_W(w):
    """Inverse of vec: weight vector (65536,) -> Hermitian matrix (256, 256)
    with w . vec(rho) = Tr(W rho) = psi^dagger W psi."""
    dim = 256
    iu = np.triu_indices(dim, k=1)
    M = len(iu[0])
    W = np.zeros((dim, dim), dtype=np.complex128)
    W[np.diag_indices(dim)] = w[:dim]
    a = w[dim:dim + M] / np.sqrt(2)
    b = w[dim + M:] / np.sqrt(2)
    # Upper triangle W_ij = (w_Re + i w_Im)/sqrt(2): matching
    # w . vec(rho) = Tr(W rho) needs Re(W_ij) = w_Re/sqrt(2) and
    # Im(W_ij) = w_Im/sqrt(2). (An earlier version had the sign of the
    # imaginary part flipped here; the 400-row equivalence check caught
    # it: the Gram matched to 1e-15 but the scores were wrong.)
    W[iu] = a + 1j * b
    W[(iu[1], iu[0])] = a - 1j * b
    return W


def score_psi(psi, W, b):
    """Decision scores psi^dagger W psi + b, chunked over rows."""
    out = np.empty(psi.shape[0], dtype=np.float64)
    for s in range(0, psi.shape[0], 1024):
        chunk = psi[s:s + 1024]
        out[s:s + 1024] = np.einsum('ij,jk,ik->i', chunk.conj(), W, chunk).real + b
    return out


def psi_cache_path(seed, n_tr):
    tag = f"s{seed}_bw{BW}_n{n_tr}" + ("_smoke" if SMOKE else "")
    return RES + f"psi_E_{tag}.npz"


def get_psi(X8, tr_s, val_idx, test_idx, seed):
    """Statevectors for train/val/test, cached to disk per (seed, bw,
    n_train). The cache key includes n_train because tr_s differs
    between the 400-row check and the full-data run."""
    path = psi_cache_path(seed, len(tr_s))
    if os.path.exists(path):
        z = np.load(path)
        print(f"  psi cache hit {os.path.basename(path)}", flush=True)
        return z["psi_tr"], z["psi_val"], z["psi_te"]
    fmap = _fmap()
    t0 = time.time()
    psi_tr = psi_for_rows(X8[tr_s] * BW, fmap)
    psi_val = psi_for_rows(X8[val_idx] * BW, fmap)
    psi_te = psi_for_rows(X8[test_idx] * BW, fmap)
    print(f"  psi computed in {time.time() - t0:.1f}s "
          f"({len(tr_s)}+{len(val_idx)}+{len(test_idx)} rows)", flush=True)
    np.savez(path, psi_tr=psi_tr, psi_val=psi_val, psi_te=psi_te)
    return psi_tr, psi_val, psi_te


def run_kernel_exact(X8, y, tr_s, val_idx, test_idx, seed):
    """Linear SVC on explicit features; also checks the explicit Gram
    against the Qiskit fidelity kernel Gram on the train rows."""
    from qiskit_machine_learning.kernels import FidelityStatevectorKernel
    psi_tr, psi_val, psi_te = get_psi(X8, tr_s, val_idx, test_idx, seed)
    t0 = time.time()
    Ftr = phi_batch(psi_tr, dtype=np.float64)
    clf = SVC(kernel="linear", C=C_VAL)
    clf.fit(Ftr, y[tr_s])
    w, b = clf.coef_[0], float(clf.intercept_[0])
    fit_s = time.time() - t0
    # Gram check against the Qiskit kernel on the same train rows.
    fmap = _fmap()
    kernel = FidelityStatevectorKernel(feature_map=fmap)
    Kq = kernel.evaluate(x_vec=X8[tr_s] * BW)
    Ke = Ftr @ Ftr.T
    gram_maxdiff = float(np.abs(Ke - Kq).max())
    print(f"  explicit Gram vs Qiskit Gram max abs diff {gram_maxdiff:.2e}",
          flush=True)
    t0 = time.time()
    W = w_to_W(w)
    vscore = score_psi(psi_val, W, b)
    vpred = (vscore > 0).astype(int)
    vf1 = f1_score(y[val_idx], vpred, average="macro")
    tscore = score_psi(psi_te, W, b)
    tpred = (tscore > 0).astype(int)
    infer_s = time.time() - t0
    m = metrics(y[test_idx], tpred, tscore)
    params = {"reps": 1, "ent": "full", "bw": BW, "C": C_VAL,
              "mode": "exact", "gram_maxdiff": gram_maxdiff}
    return m, vf1, fit_s, infer_s, params


def run_kernel_sgd(X8, y, tr_s, val_idx, test_idx, seed):
    """Chunked SGD linear SVM on explicit features; best epoch picked on
    validation macro-F1, test scored once with the best weights."""
    psi_tr, psi_val, psi_te = get_psi(X8, tr_s, val_idx, test_idx, seed)
    n = len(tr_s)
    alpha = 1.0 / (C_VAL * n)
    # The 400-row measurement (2026-12-02) showed the SGD with the
    # default settings (15 epochs, batch 512, lr 'optimal') does NOT
    # learn at all: it returns the constant predictor (0.4286) or worse
    # (0.2000), ~28 points below the exact SVC (0.7047). With only 15
    # updates and the 'optimal' schedule decaying as 1/(alpha*t), the
    # weights freeze near zero. The fix is many more updates (small
    # batch, many epochs), a constant learning rate, and averaged
    # weights; these are set by env (FINE_E_BATCH, FINE_E_EPOCHS,
    # FINE_E_AVG=1, FINE_E_LR=constant, FINE_E_ETA0) and must be tuned
    # at 400 rows until the SGD matches the exact SVC before any
    # full-data run is trusted.
    # class_weight='balanced' is NOT supported by partial_fit, so the
    # weights are computed explicitly from the training labels and
    # passed as a dict (see the SGD_CLASS_W note at the top).
    cw = None
    if SGD_CLASS_W:
        w = compute_class_weight('balanced', classes=np.array([0, 1]),
                                 y=y[tr_s])
        cw = {0: float(w[0]), 1: float(w[1])}
    clf = SGDClassifier(loss="hinge", penalty="l2", alpha=alpha,
                        learning_rate=SGD_LR, eta0=SGD_ETA0,
                        average=SGD_AVG, random_state=seed,
                        class_weight=cw)
    t0 = time.time()
    best = None
    rng = np.random.RandomState(seed)
    for ep in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Fb = phi_batch(psi_tr[idx], dtype=np.float32)
            clf.partial_fit(Fb, y[tr_s][idx], classes=np.array([0, 1]))
        W = w_to_W(clf.coef_[0])
        b = float(clf.intercept_[0])
        vscore = score_psi(psi_val, W, b)
        vf1 = f1_score(y[val_idx], (vscore > 0).astype(int), average="macro")
        print(f"  sgd epoch {ep}: val macro_f1 {vf1:.4f}", flush=True)
        if best is None or vf1 > best["val_f1"]:
            best = {"val_f1": vf1, "w": clf.coef_[0].copy(), "b": b}
    fit_s = time.time() - t0
    t0 = time.time()
    W = w_to_W(best["w"])
    tscore = score_psi(psi_te, W, best["b"])
    tpred = (tscore > 0).astype(int)
    infer_s = time.time() - t0
    m = metrics(y[test_idx], tpred, tscore)
    params = {"reps": 1, "ent": "full", "bw": BW, "C": C_VAL, "mode": "sgd",
              "epochs": EPOCHS, "batch": BATCH, "alpha": alpha,
              "avg": SGD_AVG, "lr": SGD_LR, "eta0": SGD_ETA0,
              "class_weight": "balanced" if SGD_CLASS_W else None,
              "best_val_f1": best["val_f1"]}
    return m, best["val_f1"], fit_s, infer_s, params


def run_kernel_wsgd(X8, y, tr_s, val_idx, test_idx, seed):
    """W-space SGD: the linear SVM on vec(rho) reparameterised by the
    Hermitian matrix W (256x256), so no 65,536-dim feature vector is
    ever formed. Score s = Re(psi^dagger W psi) + b; hinge loss;
    per-sample update W <- (1-eta*alpha) W + eta*y*psi psi^dagger
    (only when y*s < 1), b <- b + eta*y. Best epoch is picked on
    validation macro-F1 (early stopping), test scored once. The
    current weights are scored, NOT Polyak-averaged ones: the
    diagnostic (2026-12-02) showed the average of the oscillating
    weights washes out to a constant predictor. Mathematically the same
    objective and updates as the feature-space SGD (the vec mapping is
    an isometry, so the L2 penalty on w equals the Frobenius penalty
    on W); the point is speed: one rank-1 update on a 256x256 matrix
    instead of building a 65,536-dim feature vector per row, which
    makes the full-data run feasible. Verified at 400 rows against the
    exact SVC before any full-data run is trusted."""
    psi_tr, psi_val, psi_te = get_psi(X8, tr_s, val_idx, test_idx, seed)
    n = len(tr_s)
    alpha = 1.0 / (C_VAL * n)
    eta = SGD_ETA0 if SGD_ETA0 > 0 else 0.01
    y_pm = np.where(y[tr_s] == 1, 1.0, -1.0)
    W = np.zeros((256, 256), dtype=np.complex128)
    b = 0.0
    t0 = time.time()
    best = None
    rng = np.random.RandomState(seed)
    for ep in range(EPOCHS):
        for i in rng.permutation(n):
            psi = psi_tr[i]
            s = float(np.vdot(psi, W @ psi).real) + b
            W *= (1.0 - eta * alpha)
            if y_pm[i] * s < 1.0:
                W += (eta * y_pm[i]) * np.outer(psi, psi.conj())
                b += eta * y_pm[i]
        # Score with the CURRENT weights, not Polyak-averaged ones:
        # the diagnostic (2026-12-02, /tmp/fineE_wsgd_debug2.py) showed
        # the current W reaches val 0.7162 (epoch 2) and 0.7073
        # (epoch 19), matching the exact SVC, while the running average
        # of the oscillating weights washes out to a constant predictor
        # (val 0.3333). Best epoch is picked on validation, as usual.
        vscore = score_psi(psi_val, W, b)
        vf1 = f1_score(y[val_idx], (vscore > 0).astype(int), average="macro")
        print(f"  wsgd epoch {ep}: val macro_f1 {vf1:.4f}", flush=True)
        if best is None or vf1 > best["val_f1"]:
            best = {"val_f1": vf1, "W": W.copy(), "b": b}
    fit_s = time.time() - t0
    t0 = time.time()
    tscore = score_psi(psi_te, best["W"], best["b"])
    tpred = (tscore > 0).astype(int)
    infer_s = time.time() - t0
    m = metrics(y[test_idx], tpred, tscore)
    params = {"reps": 1, "ent": "full", "bw": BW, "C": C_VAL, "mode": "wsgd",
              "epochs": EPOCHS, "eta0": eta, "alpha": alpha,
              "best_val_f1": best["val_f1"]}
    return m, best["val_f1"], fit_s, infer_s, params


for seed in SEEDS:
    tr_idx, val_idx, test_idx = make_splits(y, g, seed, TEST_N)
    if VAL_N is not None:  # smoke only: subsample val, stratified, deterministic
        sss = StratifiedShuffleSplit(n_splits=1, test_size=VAL_N, random_state=seed)
        _, vsub = next(sss.split(np.zeros(len(val_idx)), y[val_idx]))
        val_idx = val_idx[vsub]
    tr_s = tr_idx if FULL else balanced_sample(y, tr_idx, N_TRAIN // 2, seed)
    X8 = build_pls8(E, y, tr_idx)
    base = dict(seed=seed, n_per_class=(len(tr_s) // 2 if not FULL else ""),
                n_train=(len(tr_s)), n_test=len(test_idx))
    print(f"seed {seed} n_train {len(tr_s)}: train_pool {len(tr_idx)} val "
          f"{len(val_idx)} test {len(test_idx)} sampled {len(tr_s)}", flush=True)
    for model in ("LR", "MLP"):
        if (seed, model) in done_classical:
            continue
        m, vf1, fit_s, infer_s, params = run_classical(
            X8, y, tr_s, val_idx, test_idx, model)
        rows.append({**base, "model": model, "feat": "PLS8", **m,
                     "val_f1": vf1, "fit_s": fit_s, "infer_s": infer_s,
                     "params": json.dumps(params), "n_trainable": ""})
        print(f"  {model} PLS8: macro_f1 {m['macro_f1']:.4f} val {vf1:.4f}",
              flush=True)
        save()
    if seed in done_kernel:
        continue
    run_kernel = {'exact': run_kernel_exact, 'sgd': run_kernel_sgd,
                  'wsgd': run_kernel_wsgd}[MODE]
    m, vf1, fit_s, infer_s, params = run_kernel(X8, y, tr_s, val_idx, test_idx, seed)
    rows.append({**base, "model": MODEL, "feat": "PLS8", **m,
                 "val_f1": vf1, "fit_s": fit_s, "infer_s": infer_s,
                 "params": json.dumps(params), "n_trainable": ""})
    print(f"  {MODEL} reps 1 full: macro_f1 {m['macro_f1']:.4f} "
          f"val {vf1:.4f} params {params}", flush=True)
    save()
print("DONE", flush=True)
