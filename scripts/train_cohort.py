"""Cohort level: learn the cohort fields and the observation model, optionally with one fold held out.

    python scripts/train_cohort.py --surf $SUBJECTS_DIR/fsaverage5/surf/lh.inflated \
        --cortex $SUBJECTS_DIR/fsaverage5/label/lh.cortex.label --scans scans_lh.npz \
        --participants participants.csv --fold 0 --out out/cohort_lh_fold0

Participants need at least two scans. Every consecutive scan pair is a training sample. With --fold k, the
participants of fold k (of --n_folds) are held out and scan 2 is predicted from scan 1 for each of them (zero-shot).
Writes <out>/model.npz (shared parameters, population prior, configuration), <out>/fields.npz (log D, gamma, log Dn on
the vertices) and, with --fold, <out>/zero_shot.csv.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eddyflow import cohort, io, metrics, mesh as hmesh, solver


def main(a):
    M = hmesh.load_freesurfer(a.surf)
    cortex = io.load_cortex(a.cortex, M.n_vertices)
    cfg = cohort.CohortConfig(n_iters=a.iters)
    modes, eigvals = hmesh.laplace_beltrami_modes(M, max(cfg.n_modes, cfg.n_modes_gamma))
    scans = {s: v for s, v in io.load_scans(a.scans).items() if len(v[0]) >= 2}
    P = pd.read_csv(a.participants, dtype={'subject': str}).set_index('subject')
    ids = sorted(set(scans) & set(P.index))
    X = {s: solver.normalize(scans[s][0], M.area) for s in ids}
    gaps = {s: np.diff(scans[s][1]) for s in ids}
    test = []
    if a.fold is not None:
        perm = np.random.default_rng(0).permutation(len(ids))
        test = sorted(ids[i] for i in perm[a.fold::a.n_folds])
    fit = [s for s in ids if s not in set(test)]
    cov = cohort.stage_covariates({s: float(P.loc[s, 'tau_meta']) for s in ids},
                                  {s: float(P.loc[s, 'amyloid']) for s in ids}, fit)
    print(f'{len(fit)} fitted participants, {sum(len(gaps[s]) for s in fit)} scan pairs, {len(test)} held out')
    model = cohort.make_model(M, cortex, modes, cfg)
    sh, _, Pm = cohort.train(model, X, gaps, cov, fit, eigvals, cfg, seed=a.seed)
    os.makedirs(a.out, exist_ok=True)
    cohort.save(os.path.join(a.out, 'model.npz'), sh, Pm, cfg)
    np.savez(os.path.join(a.out, 'fields.npz'), cortex=cortex, **cohort.field_maps(sh, modes, cfg))
    if test:
        pred = cohort.predict(model, sh, Pm, np.stack([X[s][0] for s in test]), np.array([gaps[s][0] for s in test]),
                              np.stack([cov[s] for s in test]), cfg)
        rows = [dict(subject=s, years=float(gaps[s][0]),
                     error_reduction=metrics.error_reduction(pred[i], X[s][0], X[s][1], M.area, cortex))
                for i, s in enumerate(test)]
        R = pd.DataFrame(rows)
        R.to_csv(os.path.join(a.out, 'zero_shot.csv'), index=False)
        print(f'zero-shot, {len(test)} held-out participants: median error reduction {R.error_reduction.median():.1f} %')
    print('->', a.out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--surf', required=True)
    ap.add_argument('--cortex', default=None)
    ap.add_argument('--scans', required=True)
    ap.add_argument('--participants', required=True, help='.csv with subject, tau_meta, amyloid')
    ap.add_argument('--out', required=True)
    ap.add_argument('--fold', type=int, default=None)
    ap.add_argument('--n_folds', type=int, default=5)
    ap.add_argument('--iters', type=int, default=800)
    ap.add_argument('--seed', type=int, default=0)
    main(ap.parse_args())
