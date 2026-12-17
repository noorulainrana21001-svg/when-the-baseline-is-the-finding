"""Part A1: PennyLane vs Qiskit controlled benchmark, text domain, PLS8, 400 rows.

PHASE-2 COPY (Dec 9, 2026): byte-identical to run4_partA.py EXCEPT
already_done() is gradient-aware (see its docstring). Created for the
both-methods plan: after the SPSA phase writes Qiskit rows with
gradient_method 'spsa' into run4_partA_vqc.csv, the original driver would
skip seeds 0-1 on resume because it counts every Qiskit row. This copy
resumes parameter-shift correctly. It writes to the same CSV, log,
checkpoints (run4_partA_ckpt_QK_s{seed}.pt) and logits files as the
original, so the ParamShift run continues exactly where it left off.
The original run4_partA.py is untouched and must stay that way.

MICRO-BATCH CHECKPOINT VARIANT (Dec 13, 2026, prepared, NOT deployed):
copy of run4_partA_ps_batchckpt.py with ONLY the training loop /
checkpointing changed. Each 32-row batch is split into micro-batches
of MICRO=8 rows; gradients accumulate with each micro-batch mean loss
weighted by micro_rows/batch_rows, which is mathematically the
full-batch mean-loss gradient. An atomic checkpoint is saved after
every micro-batch (model, optimizer, epoch perm, batch offset, micro
offset within the batch, accumulated gradients, generator state, best
tracking), so a host restart mid-batch resumes at the next
micro-batch with the accumulated gradients restored. A checkpoint
from the batch-checkpoint driver (perm + next_offset, no micro keys)
resumes at that batch boundary exactly as before, so this can be
switched in mid-epoch. Same data, seeds, batch order, lr, patience,
loss. NOTE: floating-point summation order differs from the 32-row
batch (per-micro means summed vs one 32-row mean), so the trajectory
is NOT bit-identical to the current run; differences start at
rounding level (~1e-7 in the gradient) and can amplify over epochs.

Circuit (identical in both frameworks): 8 qubits, L=2, angle encoding with
data re-uploading. Per layer: RX(x_i) on each wire, then Rot(phi,theta,omega)
on each wire, then a CNOT ring (i, i+1 mod 8). Readout: Pauli-Z expectation
on each wire into Linear(8, 1).
  - PennyLane: qml.Rot = RZ(phi) RY(theta) RZ(omega) (verified 1.1e-16).
  - Qiskit:   rz(phi) ry(theta) rz(omega) per wire, rx for encoding, cx ring.
Training: lr 0.03, batch 32, Adam, BCEWithLogitsLoss, max 100 epochs,
patience 10 on validation loss, restore best-validation state.
Features: PLS8, clip [-3,3] -> [0, pi]. Grouped splits 60/15/25, test 5000
stratified, balanced train n=400 (200/class). Seeds 0-4.
Gradients: PennyLane adjoint, Qiskit parameter-shift (qml 0.9.1 has no
adjoint estimator gradient). Parameter-shift is exact for Pauli rotations,
so the difference is cost, not correctness.

Usage:
  python run4_partA.py --verify-only     # statevector equivalence check only
  python run4_partA.py --smoke           # seed 0, max 3 epochs, both frameworks
  python run4_partA.py --seeds 0 1       # full runs for given seeds
"""
import argparse
import json
import os
import sys
import time

# Thread pinning MUST precede numpy/torch/pennylane imports: lightning.qubit
# spawns OpenMP threads and torch spawns its own; on this 1.5-shared-CPU VM
# (plus a sibling job) that thrashes catastrophically — a batch32 fwd+bwd
# measured 2-45 s erratic without this, 0.33-0.60 s stable with OMP=1
# (probe_pl2.py, 2026-12-03). Keep lightning.qubit per spec; fix threads.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "code"))
from run_improved import (balanced_sample, build_features, encode_features,
                          load_data, make_splits)

import pennylane as qml

OUT_CSV = os.path.join(ROOT, "results", "run4_partA_vqc.csv")
LOG = os.path.join(ROOT, "results", "run4_partA.log")

N_QUBITS = 8
L = 2
LR = 0.03
BATCH = 32
MICRO = 8  # micro-batch rows per checkpoint (4 per 32-row batch)
MAX_EPOCHS = 100
PATIENCE = 10
SCALE = np.pi
N_TRAIN = 400


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------- PennyLane
def build_pl_net(seed):
    torch.manual_seed(seed)
    dev = qml.device("lightning.qubit", wires=N_QUBITS)

    @qml.qnode(dev, interface="torch", diff_method="adjoint")
    def circuit(inputs, weights):
        for l in range(L):
            qml.AngleEmbedding(inputs, wires=range(N_QUBITS), rotation="X")
            qml.StronglyEntanglingLayers(weights[l:l + 1], wires=range(N_QUBITS))
        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

    qlayer = qml.qnn.TorchLayer(circuit, {"weights": (L, N_QUBITS, 3)})

    class VQCNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.qlayer = qlayer
            self.head = torch.nn.Linear(N_QUBITS, 1)

        def forward(self, x):
            return self.head(self.qlayer(x)).squeeze(-1)

    return VQCNet()


# ---------------------------------------------------------------- Qiskit
def build_qiskit_circuit():
    from qiskit import QuantumCircuit
    from qiskit.circuit import Parameter

    # NOTE (2026-12-03): Qiskit binds PUB parameter values positionally in
    # `circuit.parameters` order, which is SORTED BY NAME, and EstimatorQNN
    # concatenates values as [inputs..., weights...]. The names must therefore
    # sort inputs-first: 'x*' < 'z*'. (With the original 'w*' weight names the
    # order was [weights..., inputs...] and the QNN silently bound inputs to
    # weight parameters and vice versa; verified by a 0.337 Z-expectation
    # mismatch against the statevector.)
    xs = [Parameter(f"x{i}") for i in range(N_QUBITS)]
    ws = {}
    for l in range(L):
        for i in range(N_QUBITS):
            for k in range(3):
                ws[(l, i, k)] = Parameter(f"z{l}_{i}_{k}")
    qc = QuantumCircuit(N_QUBITS)
    for l in range(L):
        for i in range(N_QUBITS):
            qc.rx(xs[i], i)
        for i in range(N_QUBITS):
            qc.rz(ws[(l, i, 0)], i)
            qc.ry(ws[(l, i, 1)], i)
            qc.rz(ws[(l, i, 2)], i)
        for i in range(N_QUBITS):
            qc.cx(i, (i + 1) % N_QUBITS)
    # flat weight order: l, i, k  == weights.reshape(-1)
    w_flat = [ws[(l, i, k)] for l in range(L) for i in range(N_QUBITS) for k in range(3)]
    return qc, xs, w_flat


def build_qk_net(pl_state):
    """Qiskit net with weights copied exactly from the PennyLane net's state."""
    from qiskit_aer.primitives import EstimatorV2 as AerEstimator
    from qiskit_machine_learning.gradients import ParamShiftEstimatorGradient
    from qiskit_machine_learning.neural_networks import EstimatorQNN
    from qiskit_machine_learning.connectors import TorchConnector
    from qiskit.quantum_info import SparsePauliOp

    qc, xs, w_flat = build_qiskit_circuit()
    obs = []
    for i in range(N_QUBITS):
        # Qiskit Pauli string: leftmost char = highest qubit, so Z on qubit i
        # sits at position N-1-i from the left.
        obs.append(SparsePauliOp("I" * (N_QUBITS - 1 - i) + "Z" + "I" * i))
    estimator = AerEstimator()
    qnn = EstimatorQNN(
        circuit=qc,
        observables=obs,
        input_params=xs,
        weight_params=w_flat,
        estimator=estimator,
        # default_precision=0.0: exact statevector expectation values.
        # The EstimatorQNN default 0.015625 makes Aer sample ~4096 shots,
        # which corrupts the comparison (measured 3.2e-02 Z-error vs the
        # statevector; with 0.0 the error is 2.2e-16). The synopsis protocol
        # fixes a statevector simulator, so exact evaluation is required.
        default_precision=0.0,
        # qml 0.9.1 has no adjoint estimator gradient; ParamShift is the
        # default and is exact for these Pauli rotations.
        gradient=ParamShiftEstimatorGradient(estimator),
    )
    connector = TorchConnector(qnn)
    # copy the PennyLane weights (flat l,i,k order) into the connector
    w0 = pl_state["qlayer.weights"].detach().reshape(-1).numpy()
    with torch.no_grad():
        for name, p in connector.named_parameters():
            if p.numel() == L * N_QUBITS * 3:
                p.copy_(torch.tensor(w0, dtype=p.dtype))
                log(f"    qiskit weights copied into param '{name}'")

    class QKNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.qlayer = connector
            self.head = torch.nn.Linear(N_QUBITS, 1)

        def forward(self, x):
            return self.head(self.qlayer(x)).squeeze(-1)

    net = QKNet()
    with torch.no_grad():
        net.head.weight.copy_(pl_state["head.weight"])
        net.head.bias.copy_(pl_state["head.bias"])
    return net


# ---------------------------------------------------------------- equivalence
def verify_equivalence(n_rows=5, seed=123):
    """Compare the 8 Z-expectations of the PL and Qiskit circuits on random
    inputs/weights. Uses statevector simulation on both sides."""
    from qiskit.quantum_info import SparsePauliOp, Statevector

    rng = np.random.RandomState(seed)
    qc, xs, w_flat = build_qiskit_circuit()
    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev, interface="numpy")
    def pl_circuit(inputs, weights):
        for l in range(L):
            qml.AngleEmbedding(inputs, wires=range(N_QUBITS), rotation="X")
            qml.StronglyEntanglingLayers(weights[l:l + 1], wires=range(N_QUBITS))
        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

    max_diff = 0.0
    for r in range(n_rows):
        x = rng.uniform(0, np.pi, size=N_QUBITS)
        w = rng.uniform(-np.pi, np.pi, size=(L, N_QUBITS, 3))
        pl_out = np.array(pl_circuit(x, w), dtype=float)
        bind = {xs[i]: float(x[i]) for i in range(N_QUBITS)}
        bind.update({w_flat[l * N_QUBITS * 3 + i * 3 + k]: float(w[l, i, k])
                     for l in range(L) for i in range(N_QUBITS) for k in range(3)})
        sv = Statevector.from_instruction(qc.assign_parameters(bind))
        qk_out = np.array([
            float(sv.expectation_value(
                SparsePauliOp("I" * (N_QUBITS - 1 - i) + "Z" + "I" * i)))
            for i in range(N_QUBITS)])
        d = float(np.max(np.abs(pl_out - qk_out)))
        max_diff = max(max_diff, d)
        log(f"  equiv row {r}: max|PL-QK| Z-exp = {d:.3e}")
    log(f"EQUIVALENCE max abs diff over {n_rows} rows: {max_diff:.3e} "
        f"(pass < 1e-6: {max_diff < 1e-6})")
    return max_diff


# ---------------------------------------------------------------- training
def micro_backward(net, xt, yt, b, loss_fn, start=0, on_micro=None):
    """Accumulate the full-batch mean-loss gradient into .grad, one
    micro-batch at a time. loss_fn is a mean over rows, so each
    micro-batch mean is weighted by micro_rows/batch_rows; the summed
    gradient is mathematically the gradient of the mean loss over the
    whole batch b (uneven last micro-batch included). Rows b[:start]
    are skipped: their contribution must already sit in .grad (restored
    from a micro-batch checkpoint). on_micro(micro_end) runs after each
    micro-batch backward, micro_end = rows of b done so far. The caller
    owns zero_grad before and opt.step after. Returns micro-batches run.
    """
    bsz = len(b)
    done = 0
    for j in range(start, bsz, MICRO):
        mb = b[j:j + MICRO]
        loss = loss_fn(net(xt[mb]), yt[mb]) * (len(mb) / bsz)
        loss.backward()
        done += 1
        if on_micro is not None:
            on_micro(j + len(mb))
    return done


def train_net(net, Xtr, ytr, Xval, yval, seed, max_epochs=MAX_EPOCHS,
              ckpt_path=None):
    """Identical loop for both frameworks. Returns (net, best_epoch, val_f1,
    fit_s, epoch_times). Batch order is pre-seeded so both frameworks see
    the exact same batches. Per-epoch checkpoint: saves model + optimizer +
    batch-generator state + best state after every epoch, so a host restart
    loses at most one epoch; resume restores all of it and continues the
    loop exactly (same batches, same best-tracking). Set the env var
    RUN4_STOP_AFTER_EPOCH=N to exit after epoch N (kill/resume test).

    BATCH-CHECKPOINT VARIANT (Dec 11, 2026, prepared, not deployed):
    also saves atomically after every batch (model + optimizer + the
    epoch's perm + next batch offset + generator state), so a host
    restart mid-epoch loses at most one batch instead of the whole
    epoch. Resume continues the same epoch with the same perm at the
    next batch: identical batch order, identical updates, identical
    best-tracking. Old epoch-only checkpoints (no "perm" key) resume
    at the next epoch exactly as before. RUN4_STOP_AFTER_BATCHES=N
    exits after N batches in this process (kill/resume test).

    MICRO-BATCH VARIANT: each batch runs as MICRO-row micro-batches
    with gradient accumulation (see micro_backward) and an atomic
    checkpoint after every micro-batch: next_offset is the batch
    START, micro_offset the rows of that batch already accumulated,
    accum_grads the .grad tensors at that point. Resume restores
    .grad and continues at the next micro-batch; micro_offset ==
    batch size means all micro-batches are done and only opt.step
    remains. A batch-checkpoint file (no micro keys) resumes at its
    next_offset batch boundary with micro_offset 0. Rollback note:
    the batch-checkpoint driver reading a micro checkpoint sees
    perm + next_offset=batch start and redoes that batch from
    scratch, which is safe. RUN4_STOP_AFTER_MICROBATCHES=N exits
    after N micro-batches in this process (kill/resume test)."""
    Xtr_e = encode_features(Xtr, SCALE)
    Xval_e = encode_features(Xval, SCALE)
    rng = np.random.RandomState(seed)
    sub = np.concatenate([rng.choice(np.where(yval == c)[0],
                                     size=min(100, (yval == c).sum()),
                                     replace=False) for c in (0, 1)])
    xvs = torch.tensor(Xval_e[sub])
    yvs = torch.tensor(yval[sub], dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    xt = torch.tensor(Xtr_e)
    yt = torch.tensor(ytr, dtype=torch.float32)
    xv = torch.tensor(Xval_e)
    n = len(xt)
    gen = torch.Generator().manual_seed(seed)
    best_loss, best_state, best_epoch, bad = float("inf"), None, 0, 0
    start_epoch = 1
    resume_perm, resume_offset = None, 0
    resume_micro_offset, resume_grads = 0, None
    if ckpt_path and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, weights_only=False)
        net.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        gen.set_state(ck["gen"])
        best_loss, best_state = ck["best_loss"], ck["best_state"]
        best_epoch, bad = ck["best_epoch"], ck["bad"]
        if ck.get("perm") is not None and ck.get("next_offset", 0) < n:
            # mid-epoch checkpoint: ck["epoch"] is the epoch in progress.
            # Micro-batch ckpt: next_offset is the batch start and
            # micro_offset/accum_grads carry the partial batch. Old
            # batch ckpt has no micro keys: micro_offset 0, resume at
            # the next_offset batch boundary.
            start_epoch = ck["epoch"]
            resume_perm, resume_offset = ck["perm"], ck["next_offset"]
            resume_micro_offset = ck.get("micro_offset", 0) or 0
            resume_grads = ck.get("accum_grads")
            log(f"    resumed mid-epoch from {ckpt_path}: epoch {ck['epoch']} "
                f"batch offset {resume_offset}/{n} "
                f"micro offset {resume_micro_offset} "
                f"best_epoch {best_epoch} best_loss {best_loss:.4f} bad {bad}")
        else:
            start_epoch = ck["epoch"] + 1
            log(f"    resumed from {ckpt_path}: epoch {ck['epoch']} "
                f"best_epoch {best_epoch} best_loss {best_loss:.4f} bad {bad}")
    stop_after = int(os.environ.get("RUN4_STOP_AFTER_EPOCH", "0") or 0)
    stop_batches = int(os.environ.get("RUN4_STOP_AFTER_BATCHES", "0") or 0)
    stop_micros = int(os.environ.get("RUN4_STOP_AFTER_MICROBATCHES", "0") or 0)
    batches_done = 0
    micros_done = 0
    epoch_times = []
    t0 = time.time()

    def save_ckpt(epoch, perm=None, next_offset=0, micro_offset=0,
                  accum_grads=None):
        # atomic: a kill during the save leaves the previous ckpt intact
        tmp = ckpt_path + ".tmp"
        torch.save({"epoch": epoch, "model": net.state_dict(),
                    "opt": opt.state_dict(), "gen": gen.get_state(),
                    "best_loss": best_loss, "best_state": best_state,
                    "best_epoch": best_epoch, "bad": bad,
                    "perm": perm, "next_offset": next_offset,
                    "micro_offset": micro_offset,
                    "accum_grads": accum_grads, "micro_size": MICRO}, tmp)
        os.replace(tmp, ckpt_path)

    for epoch in range(start_epoch, max_epochs + 1):
        te = time.time()
        net.train()
        if resume_perm is not None:
            perm, first_offset = resume_perm, resume_offset
            first_micro_offset, first_grads = resume_micro_offset, resume_grads
            resume_perm, resume_offset = None, 0
            resume_micro_offset, resume_grads = 0, None
        else:
            perm, first_offset = torch.randperm(n, generator=gen), 0
            first_micro_offset, first_grads = 0, None
        for i in range(first_offset, n, BATCH):
            b = perm[i:i + BATCH]
            micro_start = first_micro_offset if i == first_offset else 0
            if micro_start > len(b):
                raise ValueError(
                    f"ckpt micro_offset {micro_start} exceeds batch size "
                    f"{len(b)} at offset {i}; refusing to resume")
            opt.zero_grad()
            if micro_start:
                # partial batch: restore accumulated gradients exactly.
                # Fail loud on a name mismatch rather than silently
                # dropping part of the batch gradient.
                names = [name for name, _ in net.named_parameters()]
                if not first_grads or set(first_grads) != set(names):
                    raise ValueError(
                        "ckpt accum_grads missing or parameter names do "
                        f"not match net ({sorted(first_grads or {})} vs "
                        f"{sorted(names)}); refusing to resume mid-batch")
                with torch.no_grad():
                    for name, p in net.named_parameters():
                        g = first_grads[name]
                        p.grad = g.clone() if g is not None else None

            def _after_micro(micro_end, _epoch=epoch, _perm=perm, _i=i):
                nonlocal micros_done
                micros_done += 1
                if ckpt_path:
                    accum = {name: (p.grad.detach().clone()
                                    if p.grad is not None else None)
                             for name, p in net.named_parameters()}
                    save_ckpt(_epoch, perm=_perm, next_offset=_i,
                              micro_offset=micro_end, accum_grads=accum)
                if stop_micros and micros_done >= stop_micros:
                    log(f"    STOP_AFTER_MICROBATCHES={stop_micros}: "
                        f"exiting (kill test)")
                    os._exit(0)

            micro_backward(net, xt, yt, b, loss_fn, start=micro_start,
                           on_micro=_after_micro)
            opt.step()
            batches_done += 1
            if ckpt_path and i + BATCH < n:
                save_ckpt(epoch, perm=perm, next_offset=i + BATCH)
            if stop_batches and batches_done >= stop_batches:
                log(f"    STOP_AFTER_BATCHES={stop_batches}: exiting (kill test)")
                os._exit(0)
        net.eval()
        with torch.no_grad():
            vloss = loss_fn(net(xvs), yvs).item()
        epoch_times.append(time.time() - te)
        if vloss < best_loss - 1e-6:
            best_loss, best_epoch, bad = vloss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
        if ckpt_path:
            save_ckpt(epoch)
        log(f"    epoch {epoch}: val_loss {vloss:.4f} best {best_loss:.4f} "
            f"(ep {best_epoch}) bad {bad} {epoch_times[-1]:.1f}s")
        if stop_after and epoch >= stop_after:
            log(f"    STOP_AFTER_EPOCH={stop_after}: exiting (kill test)")
            os._exit(0)
        if bad >= PATIENCE:
            break
    fit_s = time.time() - t0
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        vlogit = net(xv).numpy()
    val_f1 = f1_score(yval, (vlogit > 0).astype(int), average="macro")
    return net, best_epoch, val_f1, fit_s, epoch_times


def evaluate(net, Xte, yte):
    t0 = time.time()
    with torch.no_grad():
        tlogit = net(torch.tensor(encode_features(Xte, SCALE))).numpy()
    infer_s = time.time() - t0
    tpred = (tlogit > 0).astype(int)
    m = {
        "acc": accuracy_score(yte, tpred),
        "macro_f1": f1_score(yte, tpred, average="macro"),
        "auc": roc_auc_score(yte, 1 / (1 + np.exp(-tlogit))),
    }
    return m, tlogit, infer_s


def already_done():
    """Gradient-aware done-check (phase-2 copy only): only Qiskit rows with
    gradient_method 'parameter-shift' count as done for parameter-shift.
    The original run4_partA.py counts EVERY Qiskit row, so once SPSA rows
    (gradient_method 'spsa') land in the shared run4_partA_vqc.csv it
    would skip seeds 0-1 outright on resume. PennyLane rows are unaffected
    (gradient 'adjoint'). This copy exists only because run4_partA.py must
    not be edited; everything else in this file is byte-identical to it."""
    if not os.path.exists(OUT_CSV):
        return set()
    df = pd.read_csv(OUT_CSV)
    if "gradient_method" not in df.columns:
        return set(zip(df.seed, df.framework))
    gm = df["gradient_method"].astype(str).str.lower()
    mask = (df.framework == "PennyLane") | (
        (df.framework == "Qiskit") & (gm == "parameter-shift"))
    return set(zip(df.seed[mask], df.framework[mask]))


def save_row(row):
    pd.DataFrame([row]).to_csv(
        OUT_CSV, mode="a", header=not os.path.exists(OUT_CSV), index=False)


def run_seed(X, y, groups, seed, max_epochs=MAX_EPOCHS, do_pl=True, do_qiskit=True):
    tr_idx, val_idx, test_idx = make_splits(y, groups, seed)
    tr_s = balanced_sample(y, tr_idx, N_TRAIN // 2, seed)
    X8, _ = build_features(X, y, tr_idx, "PLS8")
    log(f"seed {seed}: train_pool {len(tr_idx)} val {len(val_idx)} "
        f"test {len(test_idx)} sampled {len(tr_s)}")
    done = already_done()
    pl_logit = None

    if do_pl and (seed, "PennyLane") not in done:
        # PennyLane control
        pl_net = build_pl_net(seed)
        pl_state0 = {k: v.detach().clone() for k, v in pl_net.state_dict().items()}
        ck = os.path.join(ROOT, "results", f"run4_partA_ckpt_PL_s{seed}.pt")
        pl_net, pl_epoch, pl_val_f1, pl_fit, pl_ep = train_net(
            pl_net, X8[tr_s], y[tr_s], X8[val_idx], y[val_idx], seed, max_epochs,
            ckpt_path=ck)
        pl_m, pl_logit, pl_infer = evaluate(pl_net, X8[test_idx], y[test_idx])
        n_params = sum(p.numel() for p in pl_net.parameters())
        log(f"  PL seed {seed}: macro_f1 {pl_m['macro_f1']:.4f} acc {pl_m['acc']:.4f} "
            f"auc {pl_m['auc']:.4f} val_f1 {pl_val_f1:.4f} epoch {pl_epoch} "
            f"fit {pl_fit:.1f}s ({np.mean(pl_ep):.2f}s/ep) infer {pl_infer:.1f}s")
        save_row({"seed": seed, "framework": "PennyLane", "n_train": N_TRAIN,
                  "macro_f1": pl_m["macro_f1"], "acc": pl_m["acc"], "auc": pl_m["auc"],
                  "val_f1": pl_val_f1, "fit_s": round(pl_fit, 1), "infer_s": round(pl_infer, 1),
                  "gradient_method": "adjoint", "max_logit_diff": "",
                  "params": n_params})
        np.save(os.path.join(ROOT, "results",
                             f"run4_partA_logits_PL_s{seed}.npy"), pl_logit)
        if os.path.exists(ck):
            os.remove(ck)
    elif do_pl:
        log(f"  PL seed {seed} already done, skipping")
        f = os.path.join(ROOT, "results", f"run4_partA_logits_PL_s{seed}.npy")
        if os.path.exists(f):
            pl_logit = np.load(f)
        pl_state0 = None
    else:
        pl_state0 = None

    if not do_qiskit:
        return
    if (seed, "Qiskit") in already_done():
        log(f"  QK seed {seed} already done, skipping")
        return
    # Qiskit, same init weights and head as PennyLane's start. If the PL row
    # was skipped (already done) and no start weights were captured, rebuild
    # the PL net to recover them (deterministic from the seed).
    if pl_state0 is None:
        pl_state0 = {k: v.detach().clone()
                     for k, v in build_pl_net(seed).state_dict().items()}
    qk_net = build_qk_net(pl_state0)
    ck = os.path.join(ROOT, "results", f"run4_partA_ckpt_QK_s{seed}.pt")
    qk_net, qk_epoch, qk_val_f1, qk_fit, qk_ep = train_net(
        qk_net, X8[tr_s], y[tr_s], X8[val_idx], y[val_idx], seed, max_epochs,
        ckpt_path=ck)
    qk_m, qk_logit, qk_infer = evaluate(qk_net, X8[test_idx], y[test_idx])
    n_params = sum(p.numel() for p in qk_net.parameters())
    if pl_logit is not None:
        logit_diff = float(np.max(np.abs(pl_logit - qk_logit)))
    else:
        logit_diff = ""
    log(f"  QK seed {seed}: macro_f1 {qk_m['macro_f1']:.4f} acc {qk_m['acc']:.4f} "
        f"auc {qk_m['auc']:.4f} val_f1 {qk_val_f1:.4f} epoch {qk_epoch} "
        f"fit {qk_fit:.1f}s ({np.mean(qk_ep):.2f}s/ep) infer {qk_infer:.1f}s "
        f"max_logit_diff vs PL {logit_diff}")
    save_row({"seed": seed, "framework": "Qiskit", "n_train": N_TRAIN,
              "macro_f1": qk_m["macro_f1"], "acc": qk_m["acc"], "auc": qk_m["auc"],
              "val_f1": qk_val_f1, "fit_s": round(qk_fit, 1), "infer_s": round(qk_infer, 1),
              "gradient_method": "parameter-shift",
              "max_logit_diff": round(logit_diff, 4) if logit_diff != "" else "",
              "params": n_params})
    np.save(os.path.join(ROOT, "results",
                         f"run4_partA_logits_QK_s{seed}.npy"), qk_logit)
    if os.path.exists(ck):
        os.remove(ck)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--no-qiskit", action="store_true")
    ap.add_argument("--no-pl", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(1)

    max_diff = verify_equivalence()
    if max_diff >= 1e-6:
        log("EQUIVALENCE FAILED (>= 1e-6). NOT training.")
        return
    if args.verify_only:
        return

    X, y, groups, wc = load_data()
    log(f"loaded emb {X.shape}, positives {(y == 1).sum()}, groups {len(set(groups))}")
    done = already_done()
    log(f"already done: {len(done)} rows in {OUT_CSV}")

    if args.smoke:
        run_seed(X, y, groups, 0, max_epochs=3, do_pl=not args.no_pl,
                 do_qiskit=not args.no_qiskit)
        log("SMOKE DONE")
        return

    for seed in args.seeds:
        done = already_done()
        want_pl = (not args.no_pl) and (seed, "PennyLane") not in done
        want_qk = (not args.no_qiskit) and (seed, "Qiskit") not in done
        if not want_pl and not want_qk:
            log(f"seed {seed} both frameworks done, skipping")
            continue
        t0 = time.time()
        run_seed(X, y, groups, seed, do_pl=want_pl, do_qiskit=want_qk)
        log(f"seed {seed} done in {time.time() - t0:.0f}s")
    log("ALL DONE")


if __name__ == "__main__":
    main()
