"""Apply a trained cohort model to another cohort without refitting (zero-shot): scan 2 is predicted from scan 1.

    python scripts/predict_cohort.py --model out/cohort_lh_fold0/model.npz --surf .../lh.inflated \
        --cortex .../lh.cortex.label --scans external_lh.npz --participants external.csv --out out/external_lh

The stage covariates of the new participants are standardized with the statistics of the participants listed in
--reference (the training cohort, same .csv format). Writes <out>/zero_shot.csv and <out>/predictions.npz.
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
    sh, Pm, cfg = cohort.load(a.model)
    modes, _ = hmesh.laplace_beltrami_modes(M, max(cfg.n_modes, cfg.n_modes_gamma))
    scans = {s: v for s, v in io.load_scans(a.scans).items() if len(v[0]) >= 2}
    P = pd.read_csv(a.participants, dtype={'subject': str}).set_index('subject')
    ref = pd.read_csv(a.reference, dtype={'subject': str}).set_index('subject')
    ids = sorted(set(scans) & set(P.index))
    both = pd.concat([ref, P.loc[[s for s in ids if s not in ref.index]]])
    cov = cohort.stage_covariates(both.tau_meta.to_dict(), both.amyloid.astype(float).to_dict(), list(ref.index))
    X = {s: solver.normalize(scans[s][0], M.area) for s in ids}
    gaps = np.array([scans[s][1][1] - scans[s][1][0] for s in ids])
    model = cohort.make_model(M, cortex, modes, cfg)
    pred = cohort.predict(model, sh, Pm, np.stack([X[s][0] for s in ids]), gaps, np.stack([cov[s] for s in ids]), cfg)
    R = pd.DataFrame([dict(subject=s, years=float(gaps[i]),
                           error_reduction=metrics.error_reduction(pred[i], X[s][0], X[s][1], M.area, cortex))
                      for i, s in enumerate(ids)])
    os.makedirs(a.out, exist_ok=True)
    R.to_csv(os.path.join(a.out, 'zero_shot.csv'), index=False)
    np.savez(os.path.join(a.out, 'predictions.npz'), subject=np.array(ids), prediction=pred)
    print(f'{len(ids)} participants: median error reduction {R.error_reduction.median():.1f} %  ->', a.out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', required=True)
    ap.add_argument('--surf', required=True)
    ap.add_argument('--cortex', default=None)
    ap.add_argument('--scans', required=True)
    ap.add_argument('--participants', required=True)
    ap.add_argument('--reference', required=True, help='participants .csv of the training cohort')
    ap.add_argument('--out', required=True)
    main(ap.parse_args())
