"""Data re-uploading variant of the fastsimG circuit (Step 3, Lever 3).

Same circuit as fastsimG.expz (per layer [RX(angle_q), then trainable Rot
on each wire] fused into one 2x2 per wire, then a CNOT ring; output <Z_i>
on every wire). The ONLY change is the encoding: instead of the same fixed
angles x at every layer, layer l uses TRAINABLE per-feature scaled angles

    x_l = a[l] * x + b[l]      a: (L, nq), b: (L, nq)

with a[l] and b[l] learned alongside the variational weights w. This
interleaves encoding and variational layers, expanding the Fourier
frequency spectrum without adding qubits or unencoded depth.

Initialization is the clean control point: a = 1, b = 0 for every layer,
so expz_reupload(x, w, a=1, b=0) is EXACTLY fastsimG.expz(x, w). Any
difference from the control therefore comes purely from learning a and b,
not from a different starting function. a and b are created with
torch.ones / torch.zeros (no RNG consumed), so the w and head
initialization with a given torch seed is identical to the control.

Angles are unconstrained: a[l] and b[l] may move x_l anywhere, which is
the point (the model can spread the angles to whatever range fits).
Angles are periodic mod 2pi, so large a just raises the frequency.
No clipping is applied to x_l; the base x is already scaled to [0, pi]
by the driver's mm_fit.
"""
import torch

from fastsimG import _gate, _tables


def expz_reupload(x, w, a, b):
    """(B, nq) base angles, (L, nq, 3) weights, (L, nq) scales,
    (L, nq) biases -> (B, nq) <Z_i>."""
    nq = x.shape[1]
    B, L = x.shape[0], w.shape[0]
    perm, zs = _tables(nq, x.device)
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
