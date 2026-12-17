"""Run 4 Part A2: PennyLane version of the Qiskit fidelity kernel (Ablation #4).

Qiskit side (already done, Fine-A, qubitsG_kernel_fine.csv):
  ZZFeatureMap(feature_dimension=8, reps=1, entanglement='full')
  + FidelityStatevectorKernel + SVC(kernel='precomputed').
  Per-seed (bw, C) picked on validation: bw 0.1, C 0.001 seeds 0-3;
  bw 0.15, C 0.001 seed 4. Features scaled by bw before the map (X8 * bw).

This driver builds the EXACT same kernel in PennyLane and runs it on the
same 400 rows, same grouped splits, same seeds, same bw/C per seed.
Quantum only: no classical model is trained or tuned here.

ZZFeatureMap circuit (verified by decomposing Qiskit 2.6.2 ZZFeatureMap
with bound parameters; also confirmed in fastsimZZ.py for the linear case):
  for j in 0..7: H(j), P(2*x_j) on j
  for j in 1..7, i in 0..j-1: CX(i,j), P(2*(pi-x_i)*(pi-x_j)) on j, CX(i,j)
P is the phase gate diag(1, exp(i*angle)). PennyLane: Hadamard, PhaseShift,
CNOT. Fidelity kernel: K[i,j] = |<psi_i|psi_j>|^2.

Verification gate (must pass before any full run): PennyLane Gram vs
Qiskit FidelityStatevectorKernel Gram on the same 20 train rows, same bw.
Max abs diff must be < 1e-6 (expected ~1e-15; fidelity is invariant to
global phase). Abort otherwise.

Data: emb.npy + meta.parquet, code/run_improved.py make_splits (grouped by
base_doc_id, 60/15/25, test subsampled to 5000 stratified),
build_features (PLS8, StandardScaler + PLSRegression fit on train only),
balanced_sample (n_train=400, 200 per class). Seeds 0-4.

Output: cloud_gpu/colab/run4_partA_kernel.csv, one row per framework per
seed. Columns: seed, framework, n_train, macro_f1, acc, auc, val_f1,
fit_s, infer_s, bw, C, max_gram_diff, params.
Qiskit rows are copied verbatim from qubitsG_kernel_fine.csv (NOT re-run);
their fit_s is the Fine-A grid time (30-combo grid), NOT a single-setting
fit time -- see the cost note in the log. The Gram-equivalence metric
(max_gram_diff) is computed per seed on the same 50-row subset in both
frameworks and recorded on both rows.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import f1_score, accuracy_score, roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))  # qml-thesis/
sys.path.insert(0, os.path.join(ROOT, "code"))
from run_improved import load_data, make_splits, balanced_sample, build_features  # noqa: E402

import pennylane as qml  # noqa: E402

N_QUBITS = 8
# Fine-A validation winners, fixed per seed (do NOT re-tune).
BW_C = {0: (0.1, 0.001), 1: (0.1, 0.001), 2: (0.1, 0.001),
        3: (0.1, 0.001), 4: (0.15, 0.001)}
VERIFY_N = 20      # rows for the pre-run Gram equivalence gate
EQUIV_N = 50       # rows for the per-seed Gram equivalence metric
EQUIV_TOL = 1e-6
OUT_CSV = os.path.join(HERE, "run4_partA_kernel.csv")
FINE_A_CSV = os.path.join(HERE, "qubitsG_kernel_fine.csv")
LOG = os.path.join(HERE, "run4_partA_kernel_pl.log")


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------- PennyLane ZZ kernel
def _make_device():
    try:
        dev = qml.device("lightning.qubit", wires=N_QUBITS)
        log("device: lightning.qubit")
        return dev
    except Exception as e:
        log(f"lightning.qubit unavailable ({e}); falling back to default.qubit")
        return qml.device("default.qubit", wires=N_QUBITS)


DEV = _make_device()


@qml.qnode(DEV)
def _zz_state(x):
    for j in range(N_QUBITS):
        qml.Hadamard(wires=j)
        qml.PhaseShift(2.0 * x[j], wires=j)
    for j in range(1, N_QUBITS):
        for i in range(j):
            qml.CNOT(wires=[i, j])
            qml.PhaseShift(2.0 * (np.pi - x[i]) * (np.pi - x[j]), wires=j)
            qml.CNOT(wires=[i, j])
    return qml.state()


def pl_states(X):
    """Statevector per row. X: (n, 8) already bw-scaled."""
    return np.array([_zz_state(x) for x in X], dtype=np.complex128)


def gram_from_states(S1, S2=None):
    """Fidelity Gram |<psi|phi>|^2 between rows of S1 and rows of S2 (or S1)."""
    if S2 is None:
        S2 = S1
    return np.abs(S1 @ S2.conj().T) ** 2


# ---------------------------------------------------------------- Qiskit ZZ kernel (subset only)
def qk_gram(X, Y=None):
    from qiskit.circuit.library import ZZFeatureMap
    from qiskit_machine_learning.kernels import FidelityStatevectorKernel
    fmap = ZZFeatureMap(feature_dimension=N_QUBITS, reps=1, entanglement="full")
    kernel = FidelityStatevectorKernel(feature_map=fmap)
    if Y is None:
        return kernel.evaluate(x_vec=X)
    return kernel.evaluate(x_vec=X, y_vec=Y)


def decompose_check():
    """Print the Qiskit ZZFeatureMap gate sequence for a bound example,
    to confirm the circuit structure this driver replicates."""
    from qiskit.circuit.library import ZZFeatureMap
    fmap = ZZFeatureMap(feature_dimension=N_QUBITS, reps=1, entanglement="full")
    vals = np.arange(N_QUBITS) * 0.3 + 0.1
    bound = fmap.assign_parameters({p: float(v) for p, v in zip(fmap.parameters, vals)})
    bound = bound.decompose(reps=3)  # expand the ZZFeatureMap block to raw gates
    ops = [(ci.operation.name, tuple(bound.find_bit(q).index for q in ci.qubits),
            tuple(float(p) for p in ci.operation.params))
           for ci in bound.data]
    log(f"Qiskit ZZFeatureMap(reps=1, full) decomposed: {len(ops)} ops")
    for name, qubits, params in ops[:12]:
        log(f"  {name} qubits={qubits} params={params}")
    n_h = sum(1 for n, _, _ in ops if n == "h")
    n_p = sum(1 for n, _, _ in ops if n == "p")
    n_cx = sum(1 for n, _, _ in ops if n == "cx")
    log(f"  counts: h={n_h} p={n_p} cx={n_cx} (expected h=8 p=36 cx=56)")
    return ops


# ---------------------------------------------------------------- per-seed run
def run_seed(X, y, groups, seed):
    bw, C = BW_C[seed]
    tr_idx, val_idx, test_idx = make_splits(y, groups, seed)
    X8, _ = build_features(X, y, tr_idx, "PLS8")
    tr_s = balanced_sample(y, tr_idx, 200, seed)

    Xtr, Xval, Xte = X8[tr_s] * bw, X8[val_idx] * bw, X8[test_idx] * bw
    ytr, yval, yte = y[tr_s], y[val_idx], y[test_idx]

    # --- Gram equivalence on a 50-row subset (same rows, same bw, both frameworks)
    sub = Xtr[:EQUIV_N]
    t0 = time.time()
    Spl_sub = pl_states(sub)
    Kpl_sub = gram_from_states(Spl_sub)
    pl_sub_s = time.time() - t0
    t0 = time.time()
    Kqk_sub = qk_gram(sub)
    qk_sub_s = time.time() - t0
    max_diff = float(np.max(np.abs(Kpl_sub - Kqk_sub)))
    log(f"seed {seed}: Gram equiv on {EQUIV_N} rows: max|diff|={max_diff:.3e} "
        f"(PL {pl_sub_s:.2f}s, QK {qk_sub_s:.2f}s for {EQUIV_N}x{EQUIV_N})")

    # --- PennyLane full run
    t0 = time.time()
    Str = pl_states(Xtr)
    Ktr = gram_from_states(Str)
    Sval = pl_states(Xval)
    Kval = gram_from_states(Sval, Str)
    clf = SVC(kernel="precomputed", C=C)
    clf.fit(Ktr, ytr)
    fit_s = time.time() - t0
    vpred = clf.predict(Kval)
    val_f1 = float(f1_score(yval, vpred, average="macro"))

    t0 = time.time()
    Ste = pl_states(Xte)
    Kte = gram_from_states(Ste, Str)
    tpred = clf.predict(Kte)
    tscore = clf.decision_function(Kte)
    infer_s = time.time() - t0

    m = {
        "seed": seed, "framework": "PennyLane", "n_train": 400,
        "macro_f1": float(f1_score(yte, tpred, average="macro")),
        "acc": float(accuracy_score(yte, tpred)),
        "auc": float(roc_auc_score(yte, tscore)),
        "val_f1": val_f1, "fit_s": fit_s, "infer_s": infer_s,
        "bw": bw, "C": C, "max_gram_diff": max_diff,
        "params": json.dumps({"reps": 1, "ent": "full", "bw": bw, "C": C}),
    }
    log(f"seed {seed} PennyLane: macro_f1 {m['macro_f1']:.4f} acc {m['acc']:.4f} "
        f"auc {m['auc']:.4f} val_f1 {val_f1:.4f} fit_s {fit_s:.2f} infer_s {infer_s:.2f}")
    return m


def qiskit_rows():
    """Qiskit rows copied verbatim from Fine-A (not re-run)."""
    df = pd.read_csv(FINE_A_CSV)
    df = df[df["model"] == "B_QKE_Qiskit"].copy()
    rows = []
    for _, r in df.sort_values("seed").iterrows():
        p = json.loads(r["params"])
        rows.append({
            "seed": int(r["seed"]), "framework": "Qiskit", "n_train": int(r["n_train"]),
            "macro_f1": float(r["macro_f1"]), "acc": float(r["acc"]),
            "auc": float(r["auc"]), "val_f1": float(r["val_f1"]),
            "fit_s": float(r["fit_s"]), "infer_s": float(r["infer_s"]),
            "bw": p["bw"], "C": p["C"], "max_gram_diff": np.nan,
            "params": json.dumps({"reps": 1, "ent": "full", "bw": p["bw"], "C": p["C"]}),
        })
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    log("=== Run 4 Part A2: PennyLane vs Qiskit fidelity kernel, 400 rows, PLS8 ===")
    decompose_check()

    X, y, groups, wc = load_data()
    log(f"loaded emb {X.shape}, positives {(y == 1).sum()}, groups {len(set(groups))}")

    # --- pre-run verification gate: seed 0, 20 train rows, bw 0.1
    seed0 = 0
    bw0, _ = BW_C[seed0]
    tr_idx, _, _ = make_splits(y, groups, seed0)
    X8, _ = build_features(X, y, tr_idx, "PLS8")
    tr_s = balanced_sample(y, tr_idx, 200, seed0)
    Xsub = X8[tr_s][:VERIFY_N] * bw0
    Kpl = gram_from_states(pl_states(Xsub))
    Kqk = qk_gram(Xsub)
    d = float(np.max(np.abs(Kpl - Kqk)))
    log(f"VERIFY gate: {VERIFY_N} rows, bw {bw0}: max|PL-QK Gram diff| = {d:.3e} (tol {EQUIV_TOL:.0e})")
    if d > EQUIV_TOL:
        log("VERIFY FAILED: Gram matrices do not match. Aborting full run.")
        print(f"VERIFY FAILED max_diff={d:.3e}")
        sys.exit(2)
    log("VERIFY PASSED: PennyLane ZZ circuit reproduces the Qiskit ZZFeatureMap kernel.")
    if args.verify_only:
        log("verify-only: stopping here.")
        return

    pl_rows = []
    # Resume: keep PennyLane rows already in the output CSV (per-seed checkpoint).
    done_seeds = set()
    if os.path.exists(OUT_CSV):
        try:
            prev = pd.read_csv(OUT_CSV)
            prev_pl = prev[prev["framework"] == "PennyLane"]
            pl_rows = prev_pl.to_dict("records")
            done_seeds = set(int(s) for s in prev_pl["seed"])
            if done_seeds:
                log(f"resuming: PennyLane seeds already done: {sorted(done_seeds)}")
        except Exception as e:
            log(f"could not read existing {OUT_CSV} ({e}); starting fresh")
    cols = ["seed", "framework", "n_train", "macro_f1", "acc", "auc", "val_f1",
            "fit_s", "infer_s", "bw", "C", "max_gram_diff", "params"]

    def write_out():
        qk_rows = qiskit_rows()
        diff_by_seed = {r["seed"]: r["max_gram_diff"] for r in pl_rows}
        for r in qk_rows:
            r["max_gram_diff"] = diff_by_seed.get(r["seed"], np.nan)
        out = pd.DataFrame(pl_rows + qk_rows, columns=cols).sort_values(["seed", "framework"])
        out.to_csv(OUT_CSV, index=False)
        return out

    for seed in args.seeds:
        if seed in done_seeds:
            log(f"seed {seed}: already done, skipping")
            continue
        pl_rows.append(run_seed(X, y, groups, seed))
        out = write_out()
        log(f"checkpoint: wrote {OUT_CSV} ({len(out)} rows, PL seeds done: "
            f"{sorted(r['seed'] for r in pl_rows)})")

    out = write_out()
    log(f"wrote {OUT_CSV} ({len(out)} rows)")
    for fw in ("PennyLane", "Qiskit"):
        sub = out[out["framework"] == fw]
        log(f"{fw}: mean macro_f1 {sub['macro_f1'].mean():.4f} "
            f"(seeds {list(sub['macro_f1'].round(4))}) "
            f"mean fit_s {sub['fit_s'].mean():.2f} mean infer_s {sub['infer_s'].mean():.2f}")
    log("NOTE: Qiskit fit_s is the Fine-A 30-combo grid time (~390s/seed), not a "
        "single-setting fit. Single-setting Qiskit cost is estimated from the "
        "50-row subset Gram timing in the log, not from fit_s.")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
