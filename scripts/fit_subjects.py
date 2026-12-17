"""Subject level: learn D(x) and Phi(x) of every subject independently, then the obstacle and transport indices.

    python scripts/fit_subjects.py --surf $SUBJECTS_DIR/fsaverage5/surf/lh.inflated \
        --cortex $SUBJECTS_DIR/fsaverage5/label/lh.cortex.label --scans scans_lh.npz --out out/subject_lh

Each hemisphere is fit separately (run the script once per hemisphere). Subjects need at least three scans, and the
first three are used. Writes <out>/fields.npz (subject, D, Phi), <out>/indices.npz (obstacle index, transport index,
group means).
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eddyflow import io, mesh as hmesh, subject


def main(a):
    M = hmesh.load_freesurfer(a.surf)
    cortex = io.load_cortex(a.cortex, M.n_vertices)
    scans = {s: v for s, v in io.load_scans(a.scans).items() if len(v[0]) >= 3}
    cfg = subject.SubjectConfig(n_iters=a.iters, warmup_iters=min(a.warmup, a.iters))
    grad_fn, fields = subject.make_loss(M, cfg)
    ids, D, Phi = sorted(scans)[:a.limit], [], []
    print(f'{len(ids)} subjects with >= 3 scans, {M.n_vertices} vertices')
    for i, s in enumerate(ids):
        t0 = time.time()
        r = subject.fit_subject(M, scans[s][0][:3], cfg, grad_fn, fields)
        D.append(r['D']); Phi.append(r['Phi'])
        print(f'[{i + 1}/{len(ids)}] {s}  data loss {r["data_loss"]:.5f}  ({time.time() - t0:.0f} s)', flush=True)
    os.makedirs(a.out, exist_ok=True)
    D, Phi = np.array(D), np.array(Phi)
    np.savez(os.path.join(a.out, 'fields.npz'), subject=np.array(ids), D=D, Phi=Phi)
    z, f = subject.obstacle_index(D, M, cortex), subject.standardize(Phi, cortex)
    np.savez(os.path.join(a.out, 'indices.npz'), subject=np.array(ids), obstacle=z, transport=f,
             obstacle_mean=z.mean(0), transport_mean=f.mean(0), cortex=cortex)
    print('->', a.out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--surf', required=True, help='FreeSurfer surface of one hemisphere (inflated fsaverage5 in the paper)')
    ap.add_argument('--cortex', default=None, help='FreeSurfer cortex label (default: all vertices)')
    ap.add_argument('--scans', required=True, help='.npz with suvr, subject, years (see eddyflow/io.py)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--iters', type=int, default=400)
    ap.add_argument('--warmup', type=int, default=100)
    ap.add_argument('--limit', type=int, default=None, help='only the first N subjects')
    main(ap.parse_args())
