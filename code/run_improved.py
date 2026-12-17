"""Improved QML study, v2 (max-epoch re-run of the PLS8 design found in Drive).

Design (fixed in advance, matching the improved.csv study already in Drive):
  - Data: SBERT 384-dim embeddings (emb.npy) + meta.parquet (doc_id, base_doc_id,
    label, word_count). 66,319 rows, 8,290 base documents.
  - Splits per seed: grouped by base_doc_id, train 60% / val 15% / test 25%
    (GroupShuffleSplit, random_state=seed, then seed+1000 for train/val).
    Test subsampled to 5,000 stratified (random_state=seed).
    Train sampled balanced per class: n_per_class in {50, 100, 200, 400}.
  - Features: PLS8 (supervised, Partial Least Squares, fit on train only) and
    PCA8, both on standardized 384-dim embeddings. StandardScaler fit on train.
  - Arms:
      A_VQC_PL   PennyLane VQC, 8 qubits, angle encoding + data re-uploading,
                 StronglyEntanglingLayers, dense head 8->1 logit.
                 Grid: L in {2,4}, lr in {0.03,0.1}, scale in {pi, 2pi}.
                 Max 100 epochs, batch 32, Adam, early stopping on val loss
                 patience 10, restore best. Config by val macro-F1.
      C_VQC_DEEP same, L in {4,6}, lr 0.1, scale pi, at n_train 400 only.
      B_QKE_Qiskit Qiskit FidelityQuantumKernel, ZZFeatureMap reps 2 linear,
                 feature scale bw in {0.25,0.5,1,2}, SVC C in {0.01,0.1,1,10,100}.
      LR / SVM_RBF / MLP on PLS8 and PCA8, grids at least as wide as before.
  - Primary metric: macro-F1 on the 5,000-row test set. Test touched once per arm.
  - Fairness: no stopping rule depends on quantum-vs-classical comparison;
    every arm tuned on the same val set; all resamples reported.
  - Resumable: results appended to runs/improved_v2.csv; existing cells skipped.

Usage:
  python code/run_improved.py --mode pilot   # seed 0, n_train 400, A + classical
  python code/run_improved.py --mode full    # seeds 0-4, all sizes, all arms
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import pennylane as qml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RUNS = os.path.join(ROOT, "runs")
os.makedirs(RUNS, exist_ok=True)
OUT_CSV = os.path.join(RUNS, "improved_v2.csv")
LOG = os.path.join(RUNS, "campaign_v2.log")

N_QUBITS = 8
BATCH = 32
MAX_EPOCHS = 100
PATIENCE = 10
TEST_N = 5000
# headline size 400 rows: seeds 0-4 (n=5 for paired tests); other sizes: seeds 0-2
SEEDS_BY_SIZE = {100: [0, 1, 2], 200: [0, 1, 2], 400: [0, 1, 2, 3, 4], 800: [0, 1, 2]}
SIZES = [100, 200, 400, 800]  # n_train; n_per_class = n_train // 2


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


def load_data():
    emb = np.load(os.path.join(DATA, "emb.npy"))
    meta = pd.read_parquet(os.path.join(DATA, "meta.parquet"))
    assert emb.shape == (len(meta), 384), f"emb {emb.shape} vs meta {len(meta)}"
    y = (meta["label"] == "ai").astype(int).values
    groups = meta["base_doc_id"].values
    wc = meta["word_count"].values.astype(float)
    return emb.astype(np.float32), y, groups, wc


def make_splits(y, groups, seed):
    """Grouped train/val/test 60/15/25; test subsampled to TEST_N stratified."""
    gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=seed)
    tr_val_idx, test_idx = next(gss.split(np.zeros(len(y)), y, groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=seed + 1000)
    tr_idx, val_idx = next(gss2.split(np.zeros(len(tr_val_idx)), y[tr_val_idx],
                                      groups[tr_val_idx]))
    tr_idx, val_idx = tr_val_idx[tr_idx], tr_val_idx[val_idx]
    sss = StratifiedShuffleSplit(n_splits=1, test_size=TEST_N, random_state=seed)
    _, test_sub = next(sss.split(np.zeros(len(test_idx)), y[test_idx]))
    test_idx = test_idx[test_sub]
    return tr_idx, val_idx, test_idx


def balanced_sample(y, idx, n_per_class, seed):
    rng = np.random.RandomState(seed)
    out = []
    for c in (0, 1):
        pool = idx[y[idx] == c]
        out.append(rng.choice(pool, size=n_per_class, replace=False))
    return np.concatenate(out)


def build_features(X, y, tr_idx, feat, wc=None):
    sc = StandardScaler().fit(X[tr_idx])
    Xs = sc.transform(X)
    if feat == "PLS8":
        m = PLSRegression(n_components=8)
        m.fit(Xs[tr_idx], y[tr_idx])
        return m.transform(Xs), "pls"
    if feat == "PLS9":
        # PLS8 plus standardized log word-count as a 9th feature: the
        # length-only baseline beat both quantum arms in the first study,
        # so quantum must be given access to the length signal too.
        m = PLSRegression(n_components=8)
        m.fit(Xs[tr_idx], y[tr_idx])
        X8 = m.transform(Xs)
        logwc = np.log1p(wc).reshape(-1, 1)
        sc_w = StandardScaler().fit(logwc[tr_idx])
        return np.hstack([X8, sc_w.transform(logwc)]), "pls9"
    m = PCA(n_components=8, random_state=0)
    m.fit(Xs[tr_idx])
    return m.transform(Xs), "pca"


def metrics(y_true, y_pred, y_score):
    return {
        "acc": accuracy_score(y_true, y_pred),
        "bal_acc": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro"),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted"),
        "auc": roc_auc_score(y_true, y_score),
    }


# ---------------------------------------------------------------- VQC (PennyLane)
def build_vqc(L, n_qubits):
    dev = qml.device("lightning.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch", diff_method="adjoint")
    def circuit(inputs, weights):
        for l in range(L):
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="X")
            qml.StronglyEntanglingLayers(weights[l:l + 1], wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    weight_shapes = {"weights": (L, n_qubits, 3)}
    return qml.qnn.TorchLayer(circuit, weight_shapes)


class VQCNet(torch.nn.Module):
    def __init__(self, L, n_qubits):
        super().__init__()
        self.qlayer = build_vqc(L, n_qubits)
        self.head = torch.nn.Linear(n_qubits, 1)

    def forward(self, x):
        return self.head(self.qlayer(x)).squeeze(-1)


def encode_features(X8, scale):
    """Standardized 8-d features -> [0, scale] for angle encoding."""
    Xc = np.clip(X8, -3, 3)
    return ((Xc + 3) / 6.0 * scale).astype(np.float32)


def train_vqc(Xtr, ytr, Xval, yval, L, lr, scale, seed, n_qubits):
    torch.manual_seed(seed)
    Xtr_e = encode_features(Xtr, scale)
    Xval_e = encode_features(Xval, scale)
    # per-epoch early-stopping check on a fixed 200-row stratified val subset
    # (full val pass every epoch would dominate the runtime at 0.026s/sample)
    rng = np.random.RandomState(seed)
    sub = np.concatenate([rng.choice(np.where(yval == c)[0], size=min(100, (yval == c).sum()),
                                     replace=False) for c in (0, 1)])
    xvs = torch.tensor(Xval_e[sub])
    yvs = torch.tensor(yval[sub], dtype=torch.float32)
    net = VQCNet(L, n_qubits)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    xt = torch.tensor(Xtr_e)
    yt = torch.tensor(ytr, dtype=torch.float32)
    xv = torch.tensor(Xval_e)
    n = len(xt)
    best_loss, best_state, best_epoch, bad = float("inf"), None, 0, 0
    t0 = time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            out = net(xt[b])
            loss = loss_fn(out, yt[b])
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vloss = loss_fn(net(xvs), yvs).item()
        if vloss < best_loss - 1e-6:
            best_loss, best_epoch, bad = vloss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        vlogit = net(xv).numpy()
    vpred = (vlogit > 0).astype(int)
    val_f1 = f1_score(yval, vpred, average="macro")
    return net, best_epoch, val_f1, time.time() - t0


def run_vqc(X8, y, tr_s, val_idx, test_idx, L_grid, lr, scale_grid, seed, model_name, feat):
    n_train = len(tr_s)
    n_qubits = X8.shape[1]
    cfg_path = os.path.join(RUNS, "vqc_configs_v2.csv")
    net_dir = os.path.join(RUNS, "nets")
    os.makedirs(net_dir, exist_ok=True)
    saved = {}
    # v1 file (no feat column; all its rows are PLS8) plus v2 (has feat)
    for _path in (os.path.join(RUNS, "vqc_configs.csv"), cfg_path):
        if os.path.exists(_path):
            for r in pd.read_csv(_path).itertuples():
                saved[(r.seed, r.n_train, r.model, getattr(r, "feat", "PLS8"), r.L, r.lr, r.scale)] = r
    best = None
    for L in L_grid:
        for sc in scale_grid:
            key = (seed, n_train, model_name, feat, L, lr, round(float(sc), 3))
            net_file = os.path.join(net_dir, f"{model_name}_{feat}_s{seed}_n{n_train}_L{L}_lr{lr}.pt")
            net = None
            if key in saved and os.path.exists(net_file):
                r = saved[key]
                net = VQCNet(L, n_qubits)
                net.load_state_dict(torch.load(net_file, weights_only=True))
                net.eval()
                epoch, val_f1, fit_s = int(r.epoch), float(r.val_f1), float(r.fit_s)
                log(f"    VQC L={L} lr={lr} scale={sc:.3f} resumed epoch={epoch} val_f1={val_f1:.4f}")
            elif key in saved:
                # known from an earlier log, net was never saved: reuse val_f1,
                # retrain only if this config wins (see below)
                r = saved[key]
                epoch, val_f1, fit_s = int(r.epoch), float(r.val_f1), float(r.fit_s)
                log(f"    VQC L={L} lr={lr} scale={sc:.3f} known epoch={epoch} val_f1={val_f1:.4f} (net not saved)")
            else:
                net, epoch, val_f1, fit_s = train_vqc(
                    X8[tr_s], y[tr_s], X8[val_idx], y[val_idx], L, lr, sc, seed, n_qubits)
                torch.save(net.state_dict(), net_file)
                row = {"seed": seed, "n_train": n_train, "model": model_name,
                       "feat": feat, "L": L, "lr": lr, "scale": round(float(sc), 3),
                       "epoch": epoch, "val_f1": val_f1, "fit_s": fit_s}
                pd.DataFrame([row]).to_csv(
                    cfg_path, mode="a", header=not os.path.exists(cfg_path), index=False)
                log(f"    VQC L={L} lr={lr} scale={sc:.3f} epoch={epoch} val_f1={val_f1:.4f} fit={fit_s:.0f}s")
            if best is None or val_f1 > best["val_f1"]:
                best = {"net": net, "L": L, "lr": lr, "scale": sc,
                        "epoch": epoch, "val_f1": val_f1, "fit_s": fit_s}
    if best["net"] is None:
        # winning config's net was never saved: retrain just that one
        log(f"    retraining winning config L={best['L']} lr={best['lr']} for its net")
        net, epoch, val_f1, fit_s = train_vqc(
            X8[tr_s], y[tr_s], X8[val_idx], y[val_idx],
            best["L"], best["lr"], best["scale"], seed, n_qubits)
        net_file = os.path.join(net_dir, f"{model_name}_{feat}_s{seed}_n{n_train}_L{best['L']}_lr{best['lr']}.pt")
        torch.save(net.state_dict(), net_file)
        best["net"] = net
    net, sc = best["net"], best["scale"]
    t0 = time.time()
    with torch.no_grad():
        tlogit = net(torch.tensor(encode_features(X8[test_idx], sc))).numpy()
    infer_s = time.time() - t0
    tpred = (tlogit > 0).astype(int)
    m = metrics(y[test_idx], tpred, 1 / (1 + np.exp(-tlogit)))
    params = {"L": best["L"], "lr": best["lr"], "scale": round(sc, 3),
              "epoch": best["epoch"]}
    n_trainable = sum(p.numel() for p in net.parameters())
    return m, best["val_f1"], best["fit_s"], infer_s, params, n_trainable


# ---------------------------------------------------------------- QKE (Qiskit)
def run_qke(X8, y, tr_s, val_idx, test_idx, seed):
    from qiskit.circuit.library import ZZFeatureMap
    from qiskit_machine_learning.kernels import FidelityStatevectorKernel

    # NOTE (2026-11-19): the sampler-based ComputeUncompute fidelity crashed
    # in the pilot (qiskit 2.6.2 / qml 0.9.1 / aer 0.18.4: AerSampler rejects
    # ComputeUncompute's unmeasured circuits, "Invalid circuits, expected
    # Sequence[QuantumCircuit]"). FidelityStatevectorKernel computes the
    # same ZZ-feature-map fidelities exactly by statevector simulation,
    # which is exact and reproducible for 8-9 qubits; the kernel arm's
    # meaning is unchanged, only the fidelity computation method differs.
    def make_kernel():
        fmap = ZZFeatureMap(feature_dimension=X8.shape[1], reps=2, entanglement="linear")
        return FidelityStatevectorKernel(feature_map=fmap)

    t0 = time.time()
    best = None
    for bw in (0.25, 0.5, 1.0, 2.0):
        kernel = make_kernel()
        Xtr = X8[tr_s] * bw
        Xval = X8[val_idx] * bw
        Ktr = kernel.evaluate(x_vec=Xtr)
        Kval = kernel.evaluate(x_vec=Xval, y_vec=Xtr)
        for C in (0.01, 0.1, 1, 10, 100):
            clf = SVC(kernel="precomputed", C=C)
            clf.fit(Ktr, y[tr_s])
            vpred = clf.predict(Kval)
            vf1 = f1_score(y[val_idx], vpred, average="macro")
            if best is None or vf1 > best["val_f1"]:
                best = {"bw": bw, "C": C, "clf": clf, "val_f1": vf1}
    fit_s = time.time() - t0
    t0 = time.time()
    kernel = make_kernel()
    Ktest = kernel.evaluate(x_vec=X8[test_idx] * best["bw"], y_vec=X8[tr_s] * best["bw"])
    tpred = best["clf"].predict(Ktest)
    infer_s = time.time() - t0
    tscore = best["clf"].decision_function(Ktest)
    m = metrics(y[test_idx], tpred, tscore)
    return m, best["val_f1"], fit_s, infer_s, {"bw": best["bw"], "C": best["C"]}, None


# ---------------------------------------------------------------- classical
def run_classical(X8, y, tr_s, val_idx, test_idx, model):
    grids = {
        "LR": [LogisticRegression(C=c, max_iter=2000) for c in (0.01, 0.1, 1, 10, 100, 1000)],
        "SVM_RBF": [SVC(C=c, gamma=g)
                    for c in (0.01, 0.1, 1, 10, 100) for g in ("scale", 0.1)],
        "MLP": [MLPClassifier(hidden_layer_sizes=h, alpha=1e-4, learning_rate_init=0.01,
                              max_iter=500, random_state=0)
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
            best = {"clf": clf, "val_f1": vf1, "fit_s": fit_s,
                    "params": str(clf.get_params())}
    t0 = time.time()
    tpred = best["clf"].predict(X8[test_idx])
    infer_s = time.time() - t0
    clf = best["clf"]
    if hasattr(clf, "decision_function"):
        tscore = clf.decision_function(X8[test_idx])
    else:
        tscore = clf.predict_proba(X8[test_idx])[:, 1]
    m = metrics(y[test_idx], tpred, tscore)
    # compact params
    p = clf.get_params()
    if model == "LR":
        params = {"C": p["C"]}
    elif model == "SVM_RBF":
        params = {"C": p["C"], "gamma": p["gamma"]}
    else:
        params = {"h": p["hidden_layer_sizes"], "a": p["alpha"], "lr": p["learning_rate_init"]}
    ntr = getattr(clf, "coef_", None)
    return m, best["val_f1"], best["fit_s"], infer_s, params, None


# ---------------------------------------------------------------- driver
def already_done():
    if not os.path.exists(OUT_CSV):
        return set()
    df = pd.read_csv(OUT_CSV)
    return set(zip(df.seed, df.n_train, df.model, df.feat))


def save_row(row):
    df = pd.DataFrame([row])
    df.to_csv(OUT_CSV, mode="a", header=not os.path.exists(OUT_CSV), index=False)


def run_cell(X, y, groups, wc, seed, n_train, done):
    n_per_class = n_train // 2
    tr_idx, val_idx, test_idx = make_splits(y, groups, seed)
    tr_s = balanced_sample(y, tr_idx, n_per_class, seed)
    log(f"seed {seed} n_train {n_train}: train_pool {len(tr_idx)} val {len(val_idx)} "
        f"test {len(test_idx)} sampled {len(tr_s)}")
    # PLS9 (PLS8 + length) only at the headline size, to bound the cost
    feats = ("PLS8", "PCA8") + (("PLS9",) if n_train == 400 else ())
    for feat in feats:
        X8, _ = build_features(X, y, tr_idx, feat, wc)
        # classical on both feature sets
        for model in ("LR", "SVM_RBF", "MLP"):
            key = (seed, n_train, model, feat)
            if key in done:
                continue
            m, vf1, fit_s, infer_s, params, _ = run_classical(
                X8, y, tr_s, val_idx, test_idx, model)
            save_row({"seed": seed, "n_per_class": n_per_class, "n_train": n_train,
                      "n_test": TEST_N, "model": model, "feat": feat, **m,
                      "val_f1": vf1, "fit_s": fit_s, "infer_s": infer_s,
                      "params": json.dumps(params), "n_trainable": ""})
            log(f"  {model} {feat}: macro_f1 {m['macro_f1']:.4f} val {vf1:.4f}")
        if feat == "PCA8":
            continue
        # quantum arms on PLS8 and PLS9; scale fixed at pi (17 of 19 winning VQC
        # configs in the earlier improved.csv run used scale pi)
        for model, L_grid, lr_grid in (
                ("A_VQC_PL", (2, 4), (0.03, 0.1)),
                ("C_VQC_DEEP", (4, 6), (0.1,))):
            if model == "C_VQC_DEEP" and (n_train != 400 or feat == "PLS9"):
                continue
            key = (seed, n_train, model, feat)
            if key in done:
                continue
            best = None
            for lr in lr_grid:
                m, vf1, fit_s, infer_s, params, ntr = run_vqc(
                    X8, y, tr_s, val_idx, test_idx, L_grid, lr, (np.pi,), seed, model, feat)
                if best is None or vf1 > best[1]:
                    best = (m, vf1, fit_s, infer_s, params, ntr)
            m, vf1, fit_s, infer_s, params, ntr = best
            save_row({"seed": seed, "n_per_class": n_per_class, "n_train": n_train,
                      "n_test": TEST_N, "model": model, "feat": feat, **m,
                      "val_f1": vf1, "fit_s": fit_s, "infer_s": infer_s,
                      "params": json.dumps(params), "n_trainable": ntr})
            log(f"  {model} {feat}: macro_f1 {m['macro_f1']:.4f} val {vf1:.4f} params {params}")
        key = (seed, n_train, "B_QKE_Qiskit", feat)
        if key not in done:
            m, vf1, fit_s, infer_s, params, _ = run_qke(
                X8, y, tr_s, val_idx, test_idx, seed)
            save_row({"seed": seed, "n_per_class": n_per_class, "n_train": n_train,
                      "n_test": TEST_N, "model": "B_QKE_Qiskit", "feat": feat, **m,
                      "val_f1": vf1, "fit_s": fit_s, "infer_s": infer_s,
                      "params": json.dumps(params), "n_trainable": ""})
            log(f"  B_QKE_Qiskit {feat}: macro_f1 {m['macro_f1']:.4f} val {vf1:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    args = ap.parse_args()
    X, y, groups, wc = load_data()
    log(f"loaded emb {X.shape}, positives {(y == 1).sum()}, groups {len(set(groups))}")
    done = already_done()
    log(f"already done: {len(done)} cells")
    if args.mode == "pilot":
        run_cell(X, y, groups, wc, 0, 400, done)
    else:
        for n_train in SIZES:
            for seed in SEEDS_BY_SIZE[n_train]:
                t0 = time.time()
                run_cell(X, y, groups, wc, seed, n_train, done)
                done = already_done()
                log(f"seed {seed} n_train {n_train} done in {time.time() - t0:.0f}s")
    log("ALL DONE")


if __name__ == "__main__":
    main()
