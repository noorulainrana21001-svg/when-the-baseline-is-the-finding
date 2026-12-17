"""Brick-entanglement variant of the fastsimRU circuit (strategy screening, Dec 9, 2026).

Same circuit as fastsimRU.expz_reupload (per layer [RX(a[l]*x+b[l]) then
trainable Rot on each wire], fused into one 2x2 per wire), but the
entangling layer can be either the CNOT ring (control: exactly the
synopsis / Step 1 / experiment (b) circuit) or the brick pattern from
an external simulator draft lines 6-8: alternating CNOT pairs, open chain,

    pairs = [(i,i+1) for i in range(0,n-1,2)] + [(i,i+1) for i in range(1,n-1,2)]

i.e. even pairs first, then odd pairs. Pairs within a sub-layer are
disjoint, so they commute and each sub-layer is one amplitude
permutation; the two sub-layers compose into a single permutation
applied once per VQC layer, exactly like the ring's single permutation
in fastsimG. The ring path uses fastsimG._tables and is numerically
identical to fastsimRU.expz_reupload; the brick path only swaps the
permutation, so the two variants share the same init, weights and
readout and differ ONLY in entanglement.
"""
import numpy as np
import torch

from fastsimG import _gate, _tables

_brick_cache = {}


def _brick_perm(nq, dev):
    """Inverse amplitude permutation for one brick entangling layer.
    Same convention as fastsimG._tables: psi_new = psi[:, perm], where
    perm maps each output basis index to the input basis index whose
    amplitude moves there under the brick CNOTs (even pairs, then odd
    pairs, each CNOT using the current qubit values)."""
    k = (nq, str(dev))
    if k not in _brick_cache:
        idx = np.arange(2 ** nq)
        bits = ((idx[:, None] >> (nq - 1 - np.arange(nq))) & 1).copy()
        # sub-layer 1: even pairs (control i -> target i+1)
        for i in range(0, nq - 1, 2):
            bits[:, i + 1] ^= bits[:, i]
        # sub-layer 2: odd pairs (control i -> target i+1)
        for i in range(1, nq - 1, 2):
            bits[:, i + 1] ^= bits[:, i]
        new = (bits * (1 << (nq - 1 - np.arange(nq)))).sum(1)
        inv = np.empty_like(new)
        inv[new] = idx
        _brick_cache[k] = torch.tensor(inv, dtype=torch.long, device=dev)
    return _brick_cache[k]


def brick_pairs(nq):
    """The brick CNOT pair list in application order (external draft)."""
    return ([(i, i + 1) for i in range(0, nq - 1, 2)]
            + [(i, i + 1) for i in range(1, nq - 1, 2)])


def expz_reupload(x, w, a, b, ent='ring'):
    """(B, nq) base angles, (L, nq, 3) weights, (L, nq) scales,
    (L, nq) biases -> (B, nq) <Z_i>. ent='ring' is exactly
    fastsimRU.expz_reupload; ent='brick' uses the brick CNOT pattern."""
    if ent not in ('ring', 'brick'):
        raise ValueError(f"unknown entanglement {ent!r}; choose 'ring' or 'brick'")
    nq = x.shape[1]
    B, L = x.shape[0], w.shape[0]
    perm, zs = _tables(nq, x.device)
    if ent == 'brick':
        perm = _brick_perm(nq, x.device)
    psi = torch.zeros(B, 2 ** nq, dtype=torch.complex64, device=x.device)
    psi[:, 0] = 1.0
    for l in range(L):
        xl = a[l] * x + b[l]  # (B, nq) layer-specific angles
        G = _gate(xl, w[l])
        for q in range(nq):
            s = psi.view(B, 2 ** q, 2, 2 ** (nq - 1 - q))
            psi = torch.einsum('bij,bajc->baic', G[:, q], s).reshape(B, -1)
        psi = psi[:, perm]
    return (psi.real ** 2 + psi.imag ** 2) @ zs
