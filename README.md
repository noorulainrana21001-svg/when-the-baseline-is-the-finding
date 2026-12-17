# When the Baseline Is the Finding

**A Length Shortcut and Unfair Tuning Can Fake a Quantum Advantage in AI-Generated Text Detection**

Noor Ul Ain Rana, Department of Computer Science, COMSATS University Islamabad, Sahiwal Campus, Pakistan
Contact: noorulainrana23@gmail.com

Code and result tables for the UICIS 2027 paper of the same title.

## Summary

Hybrid quantum-classical models are often reported to beat classical baselines, but a reported gap can come from the setup rather than the circuit. On 66,319 texts represented as 384-dimensional sentence embeddings, three faults inflated the hybrid result in sequence: a leaking shipped split (7,782 of 8,290 base documents on both sides), a text-length shortcut (word count alone scores macro-F1 0.819), and an unfair baseline (the classical control trained at the quantum model's learning rate; fair tuning reversed the win by 5.06 to 6.00 points at every width). Under the final protocol the best hybrid recipe scores 0.7983 against 0.7957 for a parameter-matched, fairly tuned classical model: a 0.26 point lead inside seed noise of about 0.7 points. The honest claim is matched performance at matched parameters, with substantially higher computational cost, not a proven quantum advantage.

## Repository contents

- `code/` experiment drivers and shared libraries (see table below)
- `results/` summary CSVs behind the paper tables, `results/RESULTS.md` mapping each paper table/figure to its file, and `results/raw/` the original per-run CSVs
- `data/` empty on purpose: dataset files are not redistributed (see Dataset)
- `requirements.txt`, `.gitignore`

| File | What it runs |
| --- | --- |
| `code/hqtc.py` | Shared library: grouped split by base document, metrics, classical baselines, PennyLane/Qiskit hybrid heads |
| `code/fastsimG.py`, `code/fastsimRU.py`, `code/fastsimBRICK.py` | Exact statevector simulator used for the GPU VQC runs (custom PyTorch simulator, noiseless) |
| `code/length_shortcut_audit.py` | Finding 1: word-count band shares and depth-2 tree on word count alone |
| `code/run_bottleneck_sweep_ckpt.py` | Step 1 fair bottleneck sweep, widths 6/8/10/12 (Finding 2) |
| `code/run_bottleneck_tune_ckpt.py` | Bottleneck tuning incl. layer-norm mapping, headline recipe k=8, ring, L=2 |
| `code/run_classical_layernorm_ckpt.py` | Fairest classical rival: layer-norm MLP with its own tuning grid |
| `code/run_bottleneck_layernorm_gen_ckpt.py` | Layer-norm at widths 6/10/12 |
| `code/run_bottleneck_depth_ln_ckpt.py` | Depth L=1/2/3 under layer-norm |
| `code/run_bottleneck_brick_ckpt.py` | Brick entanglement control (closed, below ring) |
| `code/run_qubitsG.py`, `code/run_qubitsG_reupload_ckpt.py` | PLS track scaling, hybrid vs logistic regression vs MLP |
| `code/run_qubitsG_reupload_pls_len_ckpt.py` | PLS9/PLS11 confounded track (labelled confound ablation, withdrawn) |
| `code/run_qubitsG_kernel_fineE_ckpt.py` | Quantum kernel tuning track |
| `code/run4_partA.py` | Controlled PennyLane vs Qiskit VQC comparison (adjoint) |
| `code/run4_partA_kernel_pl.py` | Controlled kernel comparison, both frameworks |
| `code/run4_partA_spsa.py` | Qiskit SPSA gradient method |
| `code/run4_partA_ps_microbatch.py` | Qiskit parameter-shift driver (checkpointing; long-running) |
| `code/run_improved.py` | Data loading, splits and feature construction for the controlled comparison |
| `code/sbert_slice_provenance.py` | Embedder provenance check (all-MiniLM-L6-v2) |

## Dataset

Human-AI Parallel English Corpus (HAP-E): human texts from six genres continued by six large language models (two GPT-4o variants, four Llama 3 variants), 8,290 base documents. Our copy holds 66,319 labelled texts (16,580 human, 49,739 AI-generated). The corpus is distributed publicly through Hugging Face (doi:10.57967/hf/3770); cite Reinhart et al., PNAS 2025, doi:10.1073/pnas.2422455122.

This repository does **not** redistribute the corpus, the embeddings, or any text. The corpus licence/terms were not stated on the distribution pages we checked, so obtain the data from the source above and check its terms before reuse. To run the drivers, place two files in `data/`:

- `emb.npy`: 66,319 x 384 frozen embeddings from `sentence-transformers/all-MiniLM-L6-v2`
- `meta.parquet`: one row per text with at least `base_doc_id`, `label` (1 = AI-generated), `word_count`

Splits are grouped by `base_doc_id` (train 39,791 / validation 9,944 / test 16,584), redrawn per seed. Preprocessing fits on train only. Choices use validation data only; the test set is scored once per final configuration.

## Reproducing the headline results

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd code
python length_shortcut_audit.py            # Finding 1, minutes on CPU
RES=../data/ python run_bottleneck_sweep_ckpt.py      # Step 1 fair sweep
RES=../data/ python run_bottleneck_tune_ckpt.py       # headline hybrid recipe
RES=../data/ python run_classical_layernorm_ckpt.py   # fair classical rival
```

Notes, honestly stated:

- Drivers are checkpointing research scripts, not a polished package. Several take seed lists or environment variables; read the header docstring of each file before running. `SMOKE=1` runs a small slice where supported.
- Headline VQC training used a custom exact statevector simulator on GPU (free-tier Colab/Kaggle class hardware); CPU runs work but are slow. Simulation is noiseless exact statevector everywhere: no shot noise, no hardware runs.
- Seeds 0 to 3 for headline results. Each seed redraws the grouped split, so compare per-seed paired differences, never cross-seed averaged predictions.
- Classical learning-rate grid {0.001, 0.003, 0.01, 0.03, 0.1}; hybrid searched {0.003, 0.01, 0.03}, headline 0.03. The hybrid budget was smaller, which if anything favours the classical side.
- The Qiskit parameter-shift comparison is very slow (about 21 minutes per epoch on the controlled subset) and was still completing seeds at paper time; SPSA and PennyLane adjoint results are in `results/raw/run4_partA_vqc.csv`.
- Exact bit-level reproduction is not guaranteed across hardware/library versions; per-seed scores in `results/` are the record behind the paper.

## Requirements

See `requirements.txt` (numpy, pandas, scikit-learn, torch, pennylane, qiskit, qiskit-machine-learning, pyarrow). Versions used for the paper were current 2026 releases; pin your own if you need exactness.

## AI disclosure

The author acknowledges the use of generative AI tools in drafting and editing the manuscript and in audit checks. All experimental results were produced by the author, who reviewed and validated the content and takes full responsibility for it. This matches the acknowledgment in the paper.

## Licence

**Pending author decision.** An MIT licence text is included as `LICENSE.proposed` for convenience only; it is not in force until the author confirms it. Until then, all rights reserved. The dataset has its own terms (see Dataset); no dataset licence is claimed here.
