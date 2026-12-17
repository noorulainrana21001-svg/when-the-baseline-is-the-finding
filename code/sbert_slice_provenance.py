"""Salvage analysis for the SBERT slice test (Dec 9 2026): the main script died
loading BAAI/bge-small-en-v1.5 (HF CDN download error, weights never arrived),
so this runs ONLY the parts computable from already-saved files:
provenance (MiniLM-L6-v2 vs emb.npy) and the current-vs-MiniLM comparison.
No model download, no re-embedding, no retry of the failed load.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import sys
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score

sys.path.insert(0, os.path.dirname(__file__))
import hqtc

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(BASE, "data")
OUT = os.path.join(BASE, "cloud_gpu", "colab")
SEED = 0

meta = pd.read_parquet(os.path.join(DATA, "meta.parquet"))
emb = np.load(os.path.join(DATA, "emb.npy")).astype(np.float32)
z = np.load(os.path.join(OUT, "sbert_slice_idx.npz"), allow_pickle=True)
idx, groups_s, y_s = z["idx"], z["groups"], z["y"]
E_minilm = np.load(os.path.join(OUT, "sbert_slice_emb_minilm.npy")).astype(np.float32)
E_cur = emb[idx]
print(f"slice {len(idx)} texts; minilm {E_minilm.shape}; current {E_cur.shape}")

# ---- provenance ----
def cos_rows(A, B):
    a = A / np.linalg.norm(A, axis=1, keepdims=True)
    b = B / np.linalg.norm(B, axis=1, keepdims=True)
    return (a * b).sum(axis=1)

cos = cos_rows(E_minilm, E_cur)
En = E_minilm / np.linalg.norm(E_minilm, axis=1, keepdims=True)
Cn = E_cur / np.linalg.norm(E_cur, axis=1, keepdims=True)
maxdiff = float(np.abs(En - Cn).max())
meandiff = float(np.abs(En - Cn).mean())
print(f"provenance MiniLM vs emb.npy: cosine mean {cos.mean():.6f} min {cos.min():.6f} "
      f"max {cos.max():.6f} frac>0.999 {(cos > 0.999).mean():.4f} frac>0.99 {(cos > 0.99).mean():.4f}")
print(f"row-normalised max abs diff {maxdiff:.6f} mean abs diff {meandiff:.6f}")
print(f"emb.npy norms mean {np.linalg.norm(E_cur, axis=1).mean():.4f}; "
      f"MiniLM norms mean {np.linalg.norm(E_minilm, axis=1).mean():.4f}")

# ---- comparison: same grouped split, PLS8 fit on train only ----
tr_m, va_m, te_m = hqtc.grouped_split(groups_s, SEED)
print(f"split: train {tr_m.sum()} val {va_m.sum()} test {te_m.sum()} "
      f"(test ai {(y_s[te_m] == 1).sum()})")


def run_set(E, tag):
    sc = StandardScaler().fit(E[tr_m])
    Es = sc.transform(E)
    pls = PLSRegression(n_components=8)
    pls.fit(Es[tr_m], y_s[tr_m])
    X8 = pls.transform(Es)
    out = {}
    best = None
    for C in (0.01, 0.1, 1, 10):
        clf = LogisticRegression(C=C, max_iter=2000).fit(X8[tr_m], y_s[tr_m])
        vf = f1_score(y_s[va_m], clf.predict(X8[va_m]), average="macro")
        if best is None or vf > best[0]:
            best = (vf, C, clf)
    out["LR"] = (float(f1_score(y_s[te_m], best[2].predict(X8[te_m]), average="macro")), best[0], best[1])
    best = None
    for h in ((16,), (64,)):
        clf = MLPClassifier(hidden_layer_sizes=h, alpha=1e-4, learning_rate_init=0.01,
                            max_iter=500, random_state=0).fit(X8[tr_m], y_s[tr_m])
        vf = f1_score(y_s[va_m], clf.predict(X8[va_m]), average="macro")
        if best is None or vf > best[0]:
            best = (vf, h, clf)
    out["MLP"] = (float(f1_score(y_s[te_m], best[2].predict(X8[te_m]), average="macro")), best[0], best[1])
    print(f"{tag}: LR test {out['LR'][0]:.4f} (val {out['LR'][1]:.4f}, C={out['LR'][2]}); "
          f"MLP test {out['MLP'][0]:.4f} (val {out['MLP'][1]:.4f}, h={out['MLP'][2]})")
    return out


rows = []
for E, tag in [(E_cur, "current_emb"), (E_minilm, "minilm-l6-v2")]:
    r = run_set(E, tag)
    for clf in ("LR", "MLP"):
        rows.append(dict(model=tag, classifier=clf, test_macro_f1=round(r[clf][0], 4),
                         val_macro_f1=round(r[clf][1], 4), best_param=str(r[clf][2]),
                         n_slice=len(idx), n_train=int(tr_m.sum()), n_val=int(va_m.sum()),
                         n_test=int(te_m.sum()), seed=SEED))
df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "sbert_slice_test.csv"), index=False)
print(df.to_string(index=False))
print(f"provenance: cos_mean={cos.mean():.6f} cos_min={cos.min():.6f} maxdiff={maxdiff:.6f}")
