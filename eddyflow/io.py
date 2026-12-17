"""Input format of the command-line scripts.

scans (.npz)
    suvr      (N, V) float   SUVR map of every scan on the vertices of the surface passed with --surf
    subject   (N,)   str     participant of every scan
    years     (N,)   float   time of every scan in years (any common origin per participant)
participants (.csv, cohort level only)
    subject, tau_meta (mean baseline SUVR of the temporal meta-region), amyloid (0, 1 or empty)
"""
from collections import defaultdict

import numpy as np


def load_scans(path):
    """dict subject -> (suvr (n_scans, V) ordered in time, years (n_scans,))"""
    z = np.load(path, allow_pickle=False)
    by = defaultdict(list)
    for i, s in enumerate(z['subject']):
        by[str(s)].append(i)
    out = {}
    for s, idx in by.items():
        idx = np.array(idx)[np.argsort(z['years'][idx])]
        out[s] = (np.asarray(z['suvr'][idx], np.float64), np.asarray(z['years'][idx], float))
    return out


def load_cortex(label_path, n_vertices):
    """Cortex mask from a FreeSurfer label file, or all vertices."""
    mask = np.ones(n_vertices, bool)
    if label_path:
        from nibabel.freesurfer import read_label
        mask[:] = False
        mask[read_label(label_path)] = True
    return mask
