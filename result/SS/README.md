# BSDS500 Results — Single-Scale (SS) Setting

Definite-output edge predictions of LoSAGE on the BSDS500 test set (200 images),
single-scale (SS) setting, corresponding to the SS row of Table 1 in the manuscript.

Metrics (matching the paper): **ODS 0.862 / OIS 0.884 / AP 0.918**.

## Contents

| Path | Content |
|---|---|
| `png/` | Definite-output edge probability maps (200 PNGs, one per test image) |
| `mat/` | The same predictions as MATLAB `.mat` files (`result` field, (H+1)x(W+1)), the format consumed by the evaluation toolbox |
| `eval/eval_bdry.txt` | Final summary: fixed-threshold recall/precision/F1 and the ODS / OIS / AP figures |
| `eval/eval_bdry_img.txt` | Per-image metric breakdown (200 rows) |
| `eval/eval_bdry_thr.txt` | Per-threshold precision/recall table (100 rows) |

The 11 multi-granularity candidate outputs (fusion-weight sweeps), the
NMS-processed variants and the per-image raw eval files are omitted here;
the definite output and the final metric files are sufficient to verify the
reported numbers.

## Reproducing

1. Run `demo.py` with the released checkpoint on the BSDS500 test split to
   regenerate `png/` and `mat/`.
2. Evaluate the `.mat` predictions with the standard BSDS500 benchmark toolbox
   to regenerate the `eval/` files.
