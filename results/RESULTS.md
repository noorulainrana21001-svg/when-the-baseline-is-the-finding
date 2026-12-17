# Results map

Summary CSVs are transcribed from the paper tables; `raw/` holds the original
per-run CSVs they were computed from (macro-F1 is the `macro_f1` column,
selected by name). Seeds 0 to 3 unless stated.

| Paper item | Summary file | Raw source |
| --- | --- | --- |
| Table I dataset/setup | README Dataset section | meta.parquet counts (not redistributed) |
| Fig. 1 audit protocol | n/a (diagram) | n/a |
| Fig. 2 length band, Table II length shortcut | length_shortcut.csv | code/length_shortcut_audit.py; raw/qubitsG_reupload_pls9.csv, raw/qubitsG_reupload_pls11.csv |
| Table III / Fig. 3 Step 1 fair sweep | step1_fair_sweep.csv | raw/qubitsG_bottleneck_sweep.csv |
| Fig. 4 per-seed, Table IV final comparison | final_comparison_per_seed.csv | raw/qubitsG_bottleneck_tune.csv (hybrid), raw/qubitsG_bottleneck_classical_layernorm.csv (classical) |
| Widths/depth/brick controls (text) | n/a | raw/qubitsG_bottleneck_layernorm_gen.csv, raw/qubitsG_bottleneck_depth_ln.csv, raw/qubitsG_bottleneck_brick.csv |
| Fig. 5 PLS scaling | pls_scaling.csv | raw/qubitsG.csv, raw/qubitsG_reupload_depth.csv |
| Kernel track (text) | kernel_and_cost.csv | raw/qubitsG_kernel_fineE_full.csv, raw/qubitsG_kernel_fine800.csv, raw/qubitsG_kernel_fineD.csv |
| Table V training cost | kernel_and_cost.csv | raw/run4_partA_vqc.csv, raw/run4_partA_kernel.csv |

Caveats: PLS9/PLS11 rows are a labelled confound ablation (length shortcut),
withdrawn as claims. Low-data rows in raw files fit PLS on the full train pool.
MLP per-epoch time was not recorded and is not quoted.
