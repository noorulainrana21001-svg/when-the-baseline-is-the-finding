"""Length-shortcut audit (paper Finding 1).

Reconstruction note: the original audit was run interactively; this script
re-implements exactly the check described in the paper so it can be rerun.
It does not redistribute data: place meta.parquet in ../data/ first
(see README, Dataset section).

Checks:
  1. Share of AI-generated texts inside vs outside the 453-494 word band.
  2. Depth-2 decision tree on word count alone, grouped split by
     base_doc_id, macro-F1 per seed (paper reports 0.819).
"""
import os
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score
from hqtc import grouped_split

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


def main():
    meta = pd.read_parquet(os.path.join(DATA, "meta.parquet"))
    y = meta["label"].values.astype(int)  # 1 = AI-generated
    wc = meta["word_count"].values.astype(float)
    inside = (wc >= 453) & (wc <= 494)
    print(f"texts: {len(meta)}  human: {(y == 0).sum()}  AI: {(y == 1).sum()}")
    print(f"inside 453-494 words: n={inside.sum()}, AI share={y[inside].mean():.3f}")
    print(f"outside band:         n={(~inside).sum()}, AI share={y[~inside].mean():.3f}")
    for seed in range(4):
        m_tr, m_va, m_te = grouped_split(meta["base_doc_id"].values, seed)
        clf = DecisionTreeClassifier(max_depth=2, random_state=seed)
        clf.fit(wc[m_tr].reshape(-1, 1), y[m_tr])
        pred = clf.predict(wc[m_te].reshape(-1, 1))
        print(f"seed {seed}: word-count-only depth-2 tree macro-F1 = "
              f"{f1_score(y[m_te], pred, average='macro'):.4f}")


if __name__ == "__main__":
    main()
