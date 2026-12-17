"""HQTC text-domain experiment library: grouped splits, tuned classical baselines,
PennyLane and Qiskit hybrid quantum text classifiers (same circuit, same budget)."""
import numpy as np, time, itertools, torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             roc_auc_score, cohen_kappa_score)

NQ = 8  # qubits = PCA components


def grouped_split(groups, seed, f_tr=0.6, f_va=0.15):
    """Split by passage id so the 8 rows of one passage never straddle splits."""
    ug = np.unique(groups); rng = np.random.RandomState(seed); rng.shuffle(ug)
    n = len(ug); a, b = int(f_tr * n), int((f_tr + f_va) * n)
    g_tr, g_va, g_te = set(ug[:a]), set(ug[a:b]), set(ug[b:])
    m = lambda s: np.array([g in s for g in groups])
    return m(g_tr), m(g_va), m(g_te)


def balanced_subset(y, mask, n_per_class, seed):
    rng = np.random.RandomState(seed); out = []
    for c in (0, 1):
        ix = np.where(mask & (y == c))[0]
        out.append(rng.choice(ix, min(n_per_class, len(ix)), replace=False))
    return np.sort(np.concatenate(out))


def metrics(y, pred, score):
    return dict(acc=accuracy_score(y, pred), bal_acc=balanced_accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, average='macro'),
                weighted_f1=f1_score(y, pred, average='weighted'),
                kappa=cohen_kappa_score(y, pred), auc=roc_auc_score(y, score))


# ---------------- classical baselines (8 configs per family) ----------------
def classical_grid():
    g = {}
    g['LR'] = [dict(C=c) for c in (1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3, 1e4)]
    g['SVM_RBF'] = [dict(C=c, gamma=gm) for c in (0.01, 0.1, 1, 10, 100) for gm in ('scale', 0.1, 0.5, 2)]
    g['MLP'] = [dict(h=h, a=a, lr=lr) for h in ((16,), (64,)) for a in (1e-4, 1e-2) for lr in (1e-3, 1e-2)]
    return g


def make_classical(name, p, seed):
    if name == 'LR':
        return LogisticRegression(C=p['C'], max_iter=2000, class_weight='balanced')
    if name == 'SVM_RBF':
        return SVC(C=p['C'], gamma=p['gamma'], kernel='rbf', class_weight='balanced', cache_size=500)
    return MLPClassifier(hidden_layer_sizes=p['h'], alpha=p['a'], learning_rate_init=p['lr'],
                         max_iter=300, early_stopping=True, random_state=seed)


def _score(m, X):
    return m.decision_function(X) if hasattr(m, 'decision_function') else m.predict_proba(X)[:, 1]


def run_classical(name, Xtr, ytr, Xva, yva, Xte, yte, seed):
    best, bp = -1, None
    for p in classical_grid()[name]:
        m = make_classical(name, p, seed).fit(Xtr, ytr)
        s = f1_score(yva, m.predict(Xva), average='macro')
        if s > best: best, bp = s, p
    t0 = time.time(); m = make_classical(name, bp, seed).fit(Xtr, ytr); fit_t = time.time() - t0
    t0 = time.time(); pred = m.predict(Xte); sc = _score(m, Xte); inf_t = time.time() - t0
    r = metrics(yte, pred, sc); r.update(val_f1=best, fit_s=fit_t, infer_s=inf_t, params=str(bp)); return r


# ---------------- quantum model ----------------
class Prep:
    """Standardise -> PCA(NQ) -> min-max to [0, scale] using TRAIN statistics only."""
    def __init__(self, scale): self.scale = scale
    def fit(self, X):
        self.ss = StandardScaler().fit(X); Z = self.ss.transform(X)
        self.pca = PCA(NQ, random_state=0).fit(Z); P = self.pca.transform(Z)
        self.lo, self.hi = np.percentile(P, 1, 0), np.percentile(P, 99, 0); return self
    def transform(self, X):
        P = self.pca.transform(self.ss.transform(X))
        return np.clip((P - self.lo) / (self.hi - self.lo + 1e-9), 0, 1) * self.scale


def quantum_grid():
    return [dict(L=L, lr=lr, scale=sc) for L in (2, 4) for lr in (0.03, 0.1) for sc in (np.pi, 2 * np.pi)]


def build_pl_layer(L):
    import pennylane as qml
    dev = qml.device('default.qubit', wires=NQ)
    @qml.qnode(dev, interface='torch', diff_method='backprop')
    def circ(x, w):  # x: (B,NQ) ; w: (L,NQ,3)  -- data re-uploading
        for l in range(L):
            qml.AngleEmbedding(x, wires=range(NQ), rotation='X')
            qml.StronglyEntanglingLayers(w[l:l + 1], wires=range(NQ))
        return [qml.expval(qml.PauliZ(i)) for i in range(NQ)]
    return circ


class QNet(torch.nn.Module):
    def __init__(self, L, backend, seed):
        super().__init__(); torch.manual_seed(seed); self.L = L; self.backend = backend
        self.w = torch.nn.Parameter(0.1 * torch.randn(L, NQ, 3, dtype=torch.float64))
        self.head = torch.nn.Linear(NQ, 1).double()
        if backend == 'pennylane': self.circ = build_pl_layer(L)
        else: self.qnn = build_qiskit_qnn(L)

    def forward(self, x):
        if self.backend == 'pennylane':
            z = torch.stack(self.circ(x, self.w), dim=1)
        else:
            z = self.qnn_forward(x)
        return self.head(z).squeeze(-1)

    def qnn_forward(self, x):
        return self.qconn(x).double()

    def n_params(self): return sum(p.numel() for p in self.parameters())


def build_qiskit_circuit(L):
    from qiskit import QuantumCircuit
    from qiskit.circuit import ParameterVector
    xs = ParameterVector('x', NQ); ws = ParameterVector('w', L * NQ * 3)
    qc = QuantumCircuit(NQ)
    for l in range(L):
        for i in range(NQ): qc.rx(xs[i], i)
        # StronglyEntanglingLayers (1 layer, range r=1): Rot(phi,theta,omega)=RZ(phi)RY(theta)RZ(omega), then CNOT ring
        for i in range(NQ):
            b = l * NQ * 3 + i * 3
            qc.rz(ws[b], i); qc.ry(ws[b + 1], i); qc.rz(ws[b + 2], i)
        for i in range(NQ): qc.cx(i, (i + 1) % NQ)
    return qc, xs, ws


def build_qiskit_qnn(L):
    from qiskit.quantum_info import SparsePauliOp
    from qiskit_machine_learning.neural_networks import EstimatorQNN
    from qiskit.primitives import StatevectorEstimator
    qc, xs, ws = build_qiskit_circuit(L)
    obs = [SparsePauliOp('I' * (NQ - 1 - i) + 'Z' + 'I' * i) for i in range(NQ)]
    return EstimatorQNN(circuit=qc, estimator=StatevectorEstimator(), observables=obs,
                        input_params=list(xs), weight_params=list(ws), input_gradients=False)


def fit_quantum(backend, p, Xtr, ytr, Xva, yva, seed, epochs=30, bs=50, log=None):
    prep = Prep(p['scale']).fit(Xtr); A, V = prep.transform(Xtr), prep.transform(Xva)
    net = QNet(p['L'], backend, seed)
    if backend == 'qiskit':
        from qiskit_machine_learning.connectors import TorchConnector
        conn = TorchConnector(build_qiskit_qnn(p['L']),
                              initial_weights=0.1 * np.random.RandomState(seed).randn(p['L'] * NQ * 3))
        net.qconn = conn; net.w.requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=p['lr'])
    At, yt = torch.tensor(A), torch.tensor(ytr, dtype=torch.float64)
    Vt = torch.tensor(V); rng = np.random.RandomState(seed); best = (-1, None, 0)
    for ep in range(epochs):
        perm = rng.permutation(len(At))
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]; opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(At[b]), yt[b])
            loss.backward(); opt.step()
        with torch.no_grad():
            sv = net(Vt).numpy(); f1 = f1_score(yva, (sv > 0).astype(int), average='macro')
        if f1 > best[0]:
            best = (f1, {k: v.clone() for k, v in net.state_dict().items()}, ep)
        if log: log(ep, float(loss), f1)
    net.load_state_dict(best[1])
    return net, prep, best[0], best[2]


def eval_quantum(net, prep, Xte, yte):
    T = torch.tensor(prep.transform(Xte))
    t0 = time.time()
    with torch.no_grad(): s = net(T).numpy()
    inf_t = time.time() - t0
    r = metrics(yte, (s > 0).astype(int), s); r['infer_s'] = inf_t; return r


def circuit_stats(L, backend):
    """Depth / gate counts after transpiling to a {rx,ry,rz,cx} basis (Qiskit) for both frameworks' identical circuit."""
    from qiskit import transpile
    qc, xs, ws = build_qiskit_circuit(L)
    bound = qc.assign_parameters({p: 0.1 for p in list(xs) + list(ws)})
    t = transpile(bound, basis_gates=['rx', 'ry', 'rz', 'cx'], optimization_level=1)
    return dict(depth=t.depth(), gates=sum(t.count_ops().values()), cx=t.count_ops().get('cx', 0))


# ---------------- Qiskit arm: quantum kernel estimation (QKE) + SVM, as in the base paper ----------------
def qiskit_states(X, reps=2):
    """Statevectors of a ZZFeatureMap(NQ, reps, linear) for every row of X (features already in [0, 2pi])."""
    from qiskit.circuit.library import ZZFeatureMap
    from qiskit.quantum_info import Statevector
    fm = ZZFeatureMap(NQ, reps=reps, entanglement='linear')
    S = np.empty((len(X), 2 ** NQ), dtype=np.complex128)
    for i, x in enumerate(X):
        S[i] = Statevector.from_instruction(fm.assign_parameters(x)).data
    return S


def qke_kernel(Sa, Sb): return np.abs(Sa @ Sb.conj().T) ** 2


def run_qke(Xtr, ytr, Xva, yva, Xte, yte, bandwidths=(0.25, 0.5, 1.0, 2.0), Cs=(0.01, 0.1, 1, 10, 100)):
    """Qiskit statevector kernel + SVC. 4 bandwidths x 5 C = 20 configs (same budget as classical RBF-SVM)."""
    prep = Prep(2 * np.pi).fit(Xtr)  # features in [0, 2pi] as in the base paper
    Ptr, Pva, Pte = prep.transform(Xtr), prep.transform(Xva), prep.transform(Xte)
    best, bp = -1, None
    t_state = 0
    for bw in bandwidths:
        t0 = time.time(); Str, Sva = qiskit_states(Ptr * bw), qiskit_states(Pva * bw); t_state += time.time() - t0
        Ktr, Kva = qke_kernel(Str, Str), qke_kernel(Sva, Str)
        for C in Cs:
            m = SVC(C=C, kernel='precomputed', class_weight='balanced').fit(Ktr, ytr)
            f = f1_score(yva, m.predict(Kva), average='macro')
            if f > best: best, bp = f, (bw, C)
    bw, C = bp
    t0 = time.time(); Str = qiskit_states(Ptr * bw); Ktr = qke_kernel(Str, Str)
    m = SVC(C=C, kernel='precomputed', class_weight='balanced').fit(Ktr, ytr); fit_t = time.time() - t0
    t0 = time.time(); Ste = qiskit_states(Pte * bw); Kte = qke_kernel(Ste, Str)
    pred = m.predict(Kte); sc = m.decision_function(Kte); inf_t = time.time() - t0
    r = metrics(yte, pred, sc); r.update(val_f1=best, fit_s=fit_t, infer_s=inf_t, params=str(dict(bw=bw, C=C))); return r


def qiskit_vqc_crosscheck(net, prep, Xte, n=60):
    """Run the PennyLane-trained VQC weights through the Qiskit circuit; return max |difference| of the 8 <Z_i>."""
    from qiskit.quantum_info import Statevector, SparsePauliOp
    L = net.L; qc, xs, ws = build_qiskit_circuit(L); w = net.w.detach().numpy().reshape(-1)
    P = prep.transform(Xte[:n]); circ = net.circ
    with torch.no_grad(): pl = torch.stack(circ(torch.tensor(P), net.w), dim=1).numpy()
    obs = [SparsePauliOp('I' * (NQ - 1 - i) + 'Z' + 'I' * i) for i in range(NQ)]
    t0 = time.time(); qk = np.zeros_like(pl)
    for r, x in enumerate(P):
        sv = Statevector.from_instruction(qc.assign_parameters(dict(zip(list(xs) + list(ws), list(x) + list(w)))))
        qk[r] = [sv.expectation_value(o).real for o in obs]
    return float(np.abs(pl - qk).max()), (time.time() - t0) / n


def run_vqc(Xtr, ytr, Xva, yva, Xte, yte, seed, epochs=30):
    """PennyLane VQC: 8 configs, best by validation macro-F1; returns metrics, best params, net for cross-check."""
    best = (-1, None, None, None, None); t_tune = time.time()
    for p in quantum_grid():
        net, prep, vf, ep = fit_quantum('pennylane', p, Xtr, ytr, Xva, yva, seed, epochs=epochs)
        if vf > best[0]: best = (vf, p, net, prep, ep)
    vf, p, net, prep, ep = best
    r = eval_quantum(net, prep, Xte, yte)
    r.update(val_f1=vf, fit_s=time.time() - t_tune, params=str(dict(L=p['L'], lr=p['lr'], scale=round(p['scale'], 3), epoch=ep)),
             n_trainable=p['L'] * NQ * 3 + NQ + 1)
    return r, net, prep, p
