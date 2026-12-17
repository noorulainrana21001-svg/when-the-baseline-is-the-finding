"""Part A1 SPSA arm: Qiskit VQC with SPSA gradients (Run 4 Part A1).

Same controlled benchmark as run4_partA.py (text domain, PLS8, 400 train
rows, test 5000, val 9952, grouped split by base_doc_id, 8q L=2
angle-encoded re-uploading VQC, lr 0.03, batch 32, Adam, BCEWithLogitsLoss,
max 100 epochs, patience 10 on validation loss, best-validation restore,
tau tuned on validation, test scored once), with ONLY the gradient changed:
SPSAEstimatorGradient (epsilon 0.01, seeded per seed) instead of
ParamShiftEstimatorGradient. Circuit, init weights, head, batch order,
splits and hyperparameters are identical to run4_partA.py; the SPSA net
builder is a verbatim copy of run4_partA_sprint1.build_qk_net_spsa, which
measured Qiskit SPSA seed 0 at 0.6301, best epoch 13 of 23, 47.3 s/epoch
(Dec 3, 2026).

WHY THIS FILE EXISTS (Dec 9, 2026): Decision: BOTH parameter-shift and
SPSA will run, so the comparison shows why the switch was made. The
parameter-shift run keeps going under its watchdog meanwhile; this driver
runs SPSA seeds 0-1 fresh from scratch, then parameter-shift resumes. The
comparison table will show PennyLane-adjoint vs Qiskit-parameter-shift vs
Qiskit-SPSA. SPSA is reported alongside parameter-shift, not as a replacement.

SEPARATION (do not mix the arms):
- Checkpoints: run4_partA_ckpt_QK_SPSA_s{seed}.pt (never the ParamShift
  run4_partA_ckpt_QK_s{seed}.pt, which the live run owns).
- Logits: run4_partA_logits_QK_SPSA_s{seed}.npy.
- Log: run4_partA_spsa.log (not run4_partA.log, which the live run owns).
- CSV: the SAME run4_partA_vqc.csv, rows labelled gradient_method "spsa".
  The done-check is gradient-aware: only "spsa" Qiskit rows count as done
  for this driver, so ParamShift rows never mark a seed done here (and
  vice versa: the phase-2 ParamShift copy run4_partA_ps.py is gradient-aware
  the other way, because the original run4_partA.py counts EVERY Qiskit row
  and would skip seeds 0-1 outright once SPSA rows land).

RESUME CAVEAT (verified from installed qiskit-machine-learning 0.9.1
source, gradients/spsa/spsa_estimator_gradient.py): SPSAEstimatorGradient
holds a persistent np.random.default_rng(seed) created at construction and
draws one perturbation vector per backward call, so the perturbation stream
advances with training. On resume the net (and its gradient object) is
rebuilt with the same seed, so the stream RESTARTS while the model is
mid-training. A resumed SPSA run therefore matches an uninterrupted run
exactly up to the kill epoch and diverges after it. The checkpoint still
saves model + optimizer + batch-generator state, so resume is valid (SPSA
is stochastic by design; validation-only decisions and test-scored-once
still hold), but strict bit-reproducibility across a kill/resume does NOT
hold for SPSA the way it does for exact parameter-shift. Report resumed
runs as resumed, not as identical replays.

Usage:
  python run4_partA_spsa.py --verify-only   # statevector equivalence only
  python run4_partA_spsa.py --smoke         # seed 0, max 3 epochs
  python run4_partA_spsa.py --seeds 0 1     # full SPSA runs, seeds 0-1
  python run4_partA_spsa.py --seeds 0 1 --csv <path>   # test runs only:
      writes rows to <path> instead of run4_partA_vqc.csv (smoke/resume
      tests must use this so no test row pollutes the real results file).
"""
import argparse
import os
import sys
import time

# Thread pinning MUST precede numpy/torch/pennylane imports (see run4_partA.py).
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
import torch

COLAB = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(COLAB)))
sys.path.insert(0, COLAB)
import run4_partA as R

OUT_CSV = R.OUT_CSV
LOG = os.path.join(COLAB, "run4_partA_spsa.log")


def slog(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


# Redirect run4_partA's logging into this driver's own log file, so the SPSA
# run never interleaves with the live ParamShift run's run4_partA.log.
R.log = slog


def build_qk_net_spsa(pl_state, seed):
    """Verbatim copy of run4_partA_sprint1.build_qk_net_spsa: Qiskit net
    identical to run4_partA.build_qk_net except the gradient is
    SPSAEstimatorGradient (epsilon 0.01, seeded) instead of ParamShift."""
    from qiskit_aer.primitives import EstimatorV2 as AerEstimator
    from qiskit_machine_learning.gradients import SPSAEstimatorGradient
    from qiskit_machine_learning.neural_networks import EstimatorQNN
    from qiskit_machine_learning.connectors import TorchConnector
    from qiskit.quantum_info import SparsePauliOp

    qc, xs, w_flat = R.build_qiskit_circuit()
    obs = []
    for i in range(R.N_QUBITS):
        obs.append(SparsePauliOp("I" * (R.N_QUBITS - 1 - i) + "Z" + "I" * i))
    estimator = AerEstimator()
    qnn = EstimatorQNN(
        circuit=qc,
        observables=obs,
        input_params=xs,
        weight_params=w_flat,
        estimator=estimator,
        default_precision=0.0,
        gradient=SPSAEstimatorGradient(estimator, epsilon=0.01, seed=seed),
    )
    connector = TorchConnector(qnn)
    w0 = pl_state["qlayer.weights"].detach().reshape(-1).numpy()
    with torch.no_grad():
        for name, p in connector.named_parameters():
            if p.numel() == R.L * R.N_QUBITS * 3:
                p.copy_(torch.tensor(w0, dtype=p.dtype))
                slog(f"    qiskit-SPSA weights copied into param '{name}'")

    class QKNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.qlayer = connector
            self.head = torch.nn.Linear(R.N_QUBITS, 1)

        def forward(self, x):
            return self.head(self.qlayer(x)).squeeze(-1)

    net = QKNet()
    with torch.no_grad():
        net.head.weight.copy_(pl_state["head.weight"])
        net.head.bias.copy_(pl_state["head.bias"])
    return net


def ckpt_path(seed):
    return os.path.join(COLAB, f"run4_partA_ckpt_QK_SPSA_s{seed}.pt")


def already_done_spsa(csv_path):
    """Gradient-aware done-check: only Qiskit rows with gradient_method
    'spsa' (case-insensitive) count. ParamShift rows in the same CSV must
    never mark a seed done for SPSA."""
    if not os.path.exists(csv_path):
        return set()
    df = pd.read_csv(csv_path)
    if "gradient_method" not in df.columns:
        return set()
    gm = df["gradient_method"].astype(str).str.lower()
    mask = (df.framework == "Qiskit") & (gm == "spsa")
    return set(df.seed[mask])


def save_row(row, csv_path):
    pd.DataFrame([row]).to_csv(
        csv_path, mode="a", header=not os.path.exists(csv_path), index=False)


def run_seed_spsa(X, y, groups, seed, csv_path, max_epochs=R.MAX_EPOCHS):
    tr_idx, val_idx, test_idx = R.make_splits(y, groups, seed)
    tr_s = R.balanced_sample(y, tr_idx, R.N_TRAIN // 2, seed)
    X8, _ = R.build_features(X, y, tr_idx, "PLS8")
    slog(f"seed {seed}: train_pool {len(tr_idx)} val {len(val_idx)} "
         f"test {len(test_idx)} sampled {len(tr_s)}")
    if seed in already_done_spsa(csv_path):
        slog(f"  QK-SPSA seed {seed} already done, skipping")
        return
    # Same init weights and head as the PennyLane seed net (deterministic
    # from the seed), exactly as run4_partA.py does for ParamShift.
    pl_state0 = {k: v.detach().clone()
                 for k, v in R.build_pl_net(seed).state_dict().items()}
    qk_net = build_qk_net_spsa(pl_state0, seed)
    ck = ckpt_path(seed)
    qk_net, qk_epoch, qk_val_f1, qk_fit, qk_ep = R.train_net(
        qk_net, X8[tr_s], y[tr_s], X8[val_idx], y[val_idx], seed, max_epochs,
        ckpt_path=ck)
    qk_m, qk_logit, qk_infer = R.evaluate(qk_net, X8[test_idx], y[test_idx])
    n_params = sum(p.numel() for p in qk_net.parameters())
    f = os.path.join(COLAB, f"run4_partA_logits_PL_s{seed}.npy")
    if os.path.exists(f):
        pl_logit = np.load(f)
        logit_diff = float(np.max(np.abs(pl_logit - qk_logit)))
    else:
        logit_diff = ""
    slog(f"  QK-SPSA seed {seed}: macro_f1 {qk_m['macro_f1']:.4f} "
         f"acc {qk_m['acc']:.4f} auc {qk_m['auc']:.4f} "
         f"val_f1 {qk_val_f1:.4f} epoch {qk_epoch} "
         f"fit {qk_fit:.1f}s ({np.mean(qk_ep):.2f}s/ep) infer {qk_infer:.1f}s "
         f"max_logit_diff vs PL {logit_diff}")
    save_row({"seed": seed, "framework": "Qiskit", "n_train": R.N_TRAIN,
              "macro_f1": qk_m["macro_f1"], "acc": qk_m["acc"],
              "auc": qk_m["auc"], "val_f1": qk_val_f1,
              "fit_s": round(qk_fit, 1), "infer_s": round(qk_infer, 1),
              "gradient_method": "spsa",
              "max_logit_diff": round(logit_diff, 4) if logit_diff != "" else "",
              "params": n_params}, csv_path)
    np.save(os.path.join(COLAB,
                         f"run4_partA_logits_QK_SPSA_s{seed}.npy"), qk_logit)
    if os.path.exists(ck):
        os.remove(ck)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--max-epochs", type=int, default=R.MAX_EPOCHS)
    ap.add_argument("--csv", default=OUT_CSV,
                    help="CSV to append rows to (default: run4_partA_vqc.csv; "
                         "test runs must pass a scratch path)")
    args = ap.parse_args()
    torch.set_num_threads(1)

    max_diff = R.verify_equivalence()
    if max_diff >= 1e-6:
        slog("EQUIVALENCE FAILED (>= 1e-6). NOT training.")
        return
    if args.verify_only:
        return

    X, y, groups, wc = R.load_data()
    slog(f"loaded emb {X.shape}, positives {(y == 1).sum()}, "
         f"groups {len(set(groups))}")
    slog(f"already done (spsa): {sorted(already_done_spsa(args.csv))} "
         f"in {args.csv}")

    if args.smoke:
        run_seed_spsa(X, y, groups, 0, args.csv, max_epochs=3)
        slog("SMOKE DONE")
        return

    for seed in args.seeds:
        if seed in already_done_spsa(args.csv):
            slog(f"seed {seed} QK-SPSA already done, skipping")
            continue
        t0 = time.time()
        run_seed_spsa(X, y, groups, seed, args.csv,
                      max_epochs=args.max_epochs)
        slog(f"seed {seed} done in {time.time() - t0:.0f}s")
    slog("ALL DONE")


if __name__ == "__main__":
    main()
