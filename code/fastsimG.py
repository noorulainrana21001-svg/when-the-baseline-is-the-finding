"""Exact batched n-qubit statevector simulator in torch, device-agnostic (CPU/GPU). Same circuit as fastsimN / hqtc.build_pl_layer:
per layer [RX(x_q) on each wire, then trainable Rot on each wire] (fused into one 2x2 per wire), then CNOT ring; output <Z_i> on every wire."""
import numpy as np, torch
_cache = {}


def _tables(nq, dev):
    k = (nq, str(dev))
    if k not in _cache:
        idx = np.arange(2 ** nq); bits = ((idx[:, None] >> (nq - 1 - np.arange(nq))) & 1).copy()
        for i in range(nq): bits[:, (i + 1) % nq] ^= bits[:, i]
        new = (bits * (1 << (nq - 1 - np.arange(nq)))).sum(1); inv = np.empty_like(new); inv[new] = idx
        zs = 1.0 - 2.0 * (((idx[:, None] >> (nq - 1 - np.arange(nq))) & 1))
        _cache[k] = (torch.tensor(inv, dtype=torch.long, device=dev), torch.tensor(zs, dtype=torch.float32, device=dev))
    return _cache[k]


def _gate(x, w):
    """x (B,nq) angles, w (nq,3) -> (B,nq,2,2) complex64 = Rot(w) @ RX(x)."""
    c, s = torch.cos(x / 2), torch.sin(x / 2)
    z = torch.zeros_like(c)
    rx = torch.stack([torch.complex(c, z), torch.complex(z, -s), torch.complex(z, -s), torch.complex(c, z)], -1).reshape(*c.shape, 2, 2)
    phi, theta, om = w[:, 0], w[:, 1], w[:, 2]
    ct, st = torch.cos(theta / 2), torch.sin(theta / 2)
    ep, em = torch.exp(-0.5j * (phi + om)), torch.exp(-0.5j * (phi - om))
    rot = torch.stack([ep * ct, -torch.conj(em) * st, em * st, torch.conj(ep) * ct], -1).reshape(-1, 2, 2)
    return torch.einsum('qij,bqjk->bqik', rot.to(torch.complex64), rx)


def expz(x, w):
    nq = x.shape[1]; B, L = x.shape[0], w.shape[0]; perm, zs = _tables(nq, x.device)
    psi = torch.zeros(B, 2 ** nq, dtype=torch.complex64, device=x.device); psi[:, 0] = 1.0
    for l in range(L):
        G = _gate(x, w[l])
        for q in range(nq):
            s = psi.view(B, 2 ** q, 2, 2 ** (nq - 1 - q))
            psi = torch.einsum('bij,bajc->baic', G[:, q], s).reshape(B, -1)
        psi = psi[:, perm]
    return (psi.real ** 2 + psi.imag ** 2) @ zs
