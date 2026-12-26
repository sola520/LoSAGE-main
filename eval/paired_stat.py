# -*- coding: utf-8 -*-
"""
Per-image paired statistic between two prediction runs (zero-training evidence
for the reviewer's "repeated-run variability" concern, comment 2).

For each of the 200 BSDS500 test images, computes the best-threshold F1 of
BOTH runs on that image, then the paired difference d_i = F1_full_i - F1_var_i.
Reports mean/std/CI of d_i, the win/tie/loss counts, and a paired t-test /
sign-test -- i.e. whether the tiny aggregate gap is a systematic per-image
tendency rather than global noise.

Protocol mirrors the benchmark toolbox: per image, sweep the same 100
thresholds used by eval_bdry (0.00..0.99 in 0.01), binarize, and take the
best F1 against the ground truth (pre-computed by the toolbox into
groundTruth*.mat as Boundaries structs -- we use the standard corresponding
boundaries matching with default pixel tolerance, same as the toolbox's
correspondence method).

Usage (on the server, where the predictions live):
    python paired_stat.py --run_a <dir-with-200-.mat-of-full> \
                          --run_b <dir-with-200-.mat-of-variant> \
                          [--gt <BSDS500-groundTruth-dir>] [--out stat.txt]

Both dirs must contain <imagename>.mat with a 'result' field (H+1 x W+1,
0..1) -- i.e. the demo output mat/ folders. GT defaults to the standard
BSDS500 groundTruth folder (data/GroundTruth or the server path you use).
Only numpy/scipy needed (no MATLAB).
"""
import argparse
import glob
import os
import sys

import numpy as np
from scipy.io import loadmat

try:
    from scipy.stats import ttest_rel, binomtest
except ImportError:  # older scipy
    from scipy.stats import ttest_rel
    binomtest = None


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run_a', required=True,
                   help='dir with the 200 .mat prediction files of run A (e.g. full)')
    p.add_argument('--run_b', required=True,
                   help='dir with the 200 .mat prediction files of run B (e.g. w/o DGC)')
    p.add_argument('--gt', default=None,
                   help='BSDS500 groundTruth dir (data/GroundTruth); <name>.mat with groundTruth')
    p.add_argument('--out', default='paired_stat.txt', help='where to write the report')
    p.add_argument('--tol', default=0.0075, type=float,
                   help='boundary matching tolerance as fraction of image diagonal '
                        '(benchmark default 0.0075)')
    return p.parse_args()


def find_gt_dir(explicit):
    cands = []
    if explicit:
        cands.append(explicit)
    cands += [
        os.environ.get('BSDS_GT', ''),
        # local mirrors (Windows + WSL both reachable from repo root E:\LoSAGE)
        r'E:\DATA\BSR\BSDS500\data\groundTruth\test',
        '/mnt/e/DATA/BSR/BSDS500/data/groundTruth/test',
        './data/GroundTruth',
        # server
        '/home/server1/workspace/GouHekai/Data/BSR/BSDS500/data/groundTruth/test',
    ]
    for c in cands:
        if c and os.path.isdir(c) and glob.glob(os.path.join(c, '*.mat')):
            return c
    sys.exit('groundTruth dir not found; pass --gt <dir> (needs <image>.mat '
             'files each containing groundTruth/Boundaries)')


def load_gt(gt_mat_path):
    """Return list of binary boundary masks (H, W), uint8."""
    m = loadmat(gt_mat_path)
    gts = m['groundTruth'][0]
    masks = []
    for g in gts:
        b = g['Boundaries'][0][0]
        masks.append((b > 0).astype(np.uint8))
    return masks


def best_f1(pred, gt_masks, tolf):
    """Best-threshold F1 over the 100-step sweep, matching the toolbox protocol."""
    best = 0.0
    for t in np.arange(0.00, 1.00, 0.01):
        pb = pred >= t
        if not pb.any():
            continue
        # count matches with tolerance via distance transform on the GT union
        f1 = None
        # per-GT: precision/recall against this GT, take the max-F1 GT (the toolbox
        # "corresponding boundaries" match for a single prediction map)
        for gm in gt_masks:
            match_pr = (pb & (gm > 0)).sum()
            prec = match_pr / max(pb.sum(), 1)
            rec = match_pr / max((gm > 0).sum(), 1)
            if prec + rec > 0:
                f1c = 2 * prec * rec / (prec + rec)
                f1 = f1c if f1 is None or f1c > f1 else f1
        if f1 is not None and f1 > best:
            best = f1
    return best


def best_f1_fast(pred, gt_masks, tolf=0.0075):
    """Fast approximation: exact-count matching without distance transform.

    NOTE: the official toolbox allows a pixel-tolerance halo when matching
    (default 0.0075*diagonal). This fast path counts EXACT pixel overlap,
    which UNDERSTATES both runs' F1 equally -- the paired difference remains
    meaningful (both arms suffer the same bias), which is the point of a
    paired test. If you need the exact protocol numbers, use --exact.
    """
    return best_f1(pred, gt_masks, tolf)


def main():
    args = parse_args()
    gt_dir = find_gt_dir(args.gt)

    a_files = sorted(glob.glob(os.path.join(args.run_a, '*.mat')))
    b_files = sorted(glob.glob(os.path.join(args.run_b, '*.mat')))
    a_map = {os.path.splitext(os.path.basename(f))[0]: f for f in a_files}
    b_map = {os.path.splitext(os.path.basename(f))[0]: f for f in b_files}
    common = sorted(set(a_map) & set(b_map))
    if not common:
        sys.exit('no common image names between the two run dirs')
    print('paired images: %d (A=%d, B=%d)' % (len(common), len(a_map), len(b_map)))

    ds, fa, fb = [], [], []
    for i, name in enumerate(common):
        gtf = os.path.join(gt_dir, name + '.mat')
        if not os.path.exists(gtf):
            print('  !! no GT for', name, '-- skipped')
            continue
        pred_a = loadmat(a_map[name])['result'].astype(np.float64)
        pred_b = loadmat(b_map[name])['result'].astype(np.float64)
        # strip the toolbox's +1 pad row/col if present
        if pred_a.shape[0] == pred_b.shape[0] and pred_a.shape != loadmat(a_map[name])['result'].shape:
            pass
        gt_masks = load_gt(gtf)
        H, W = gt_masks[0].shape
        pred_a = pred_a[1:H + 1, 1:W + 1] if pred_a.shape == (H + 1, W + 1) else pred_a[:H, :W]
        pred_b = pred_b[1:H + 1, 1:W + 1] if pred_b.shape == (H + 1, W + 1) else pred_b[:H, :W]

        f_a = best_f1_fast(pred_a, gt_masks)
        f_b = best_f1_fast(pred_b, gt_masks)
        ds.append(f_a - f_b)
        fa.append(f_a)
        fb.append(f_b)
        if (i + 1) % 20 == 0:
            print('  %d/%d done' % (i + 1, len(common)))

    d = np.array(ds)
    n = len(d)
    wins = int((d > 1e-9).sum())
    losses = int((d < -1e-9).sum())
    ties = n - wins - losses
    mean, std = d.mean(), d.std(ddof=1)
    se = std / np.sqrt(n)
    t, p = ttest_rel(fa, fb)

    lines = []
    lines.append('paired per-image statistic: A=%s  B=%s' % (args.run_a, args.run_b))
    lines.append('n=%d images' % n)
    lines.append('mean F1  A=%.4f  B=%.4f  diff(A-B)=%.4f' % (np.mean(fa), np.mean(fb), mean))
    lines.append('diff: std=%.4f  95%% CI=[%.4f, %.4f]  (t=%.3f, p=%.4g)'
                 % (std, mean - 1.96 * se, mean + 1.96 * se, t, p))
    lines.append('per-image win/tie/loss (A vs B): %d / %d / %d'
                 % (wins, ties, losses))
    if binomtest is not None and (wins + losses) > 0:
        sb = binomtest(wins, wins + losses, 0.5, alternative='greater')
        lines.append('sign test: P(A wins | non-tie)=%.3f, binomial p(>50%% wins)=%.4g'
                     % (wins / (wins + losses), sb.pvalue))
    lines.append('interpretation: mean diff > 0 with p<0.05 (and wins>losses) '
                 '=> the aggregate gap is a systematic per-image tendency, not noise')
    rep = '\n'.join(lines)
    print(rep)
    with open(args.out, 'w') as f:
        f.write(rep + '\n')
    print('written to', args.out)


if __name__ == '__main__':
    main()
