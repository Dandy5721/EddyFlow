<h1 align="center">EddyFlow</h1>

<p align="center">
  <b>Learning where the cortex holds tau, where tau is driven, and where it accumulates</b><br>
  A differentiable reaction, advection and diffusion model of tau PET on the cortical surface, written in JAX.<br>
  Reference implementation for <i>Learning the physics of pathology spread from longitudinal brain imaging</i>.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB" alt="python">
  <img src="https://img.shields.io/badge/JAX-differentiable%20solver-0F8B7C" alt="jax">
  <img src="https://img.shields.io/badge/mesh-fsaverage5%20(10%2C242%20vertices)-6a3d9a" alt="mesh">
</p>

<p align="center">
  <img src="assets/terms.gif" width="92%" alt="The three terms of EddyFlow acting on the mean tau map over five years">
</p>
<p align="center"><sub>
  Five years of the model on the left hemisphere, started from a mean baseline tau map and run with cohort-level fields.
  Each column switches on one term of the equation, the last column all three. Colour: change of tau against year 0
  (red: more, blue: less), scaled per column.
</sub></p>

---

## The model

Tau PET maps are treated as snapshots of a quantity that moves through a heterogeneous medium. On the triangulated
cortical surface, the tau distribution ρ(x, t) follows

```math
\frac{\partial \rho}{\partial t}
= \underbrace{\nabla\!\cdot\!\big(D(x)\,\nabla\rho\big)}_{\text{diffusion}}
\;-\; \underbrace{\nabla\!\cdot\!\big(\rho\,\nabla\Phi(x)\big)}_{\text{transport}}
\;+\; \underbrace{\rho\,\big(\gamma(x)-\langle\gamma\rangle_\rho\big)}_{\text{accumulation}}
```

| Field | Meaning | Reading |
|:--|:--|:--|
| **D(x)** | diffusivity | low values mark cortex that holds tau in place (**resistance**) |
| **Φ(x)** | transport potential | tau is carried up the gradient of Φ |
| **γ(x)** | local accumulation rate | where tau grows faster than the cortical average |

All three fields live on the vertices and are learned from longitudinal scans by differentiating through the solver.
Diffusion and transport only move tau (their discrete fluxes are antisymmetric, so total tau is conserved to machine
precision), and the accumulation term is the only one that changes the map without moving tau.

<p align="center">
  <img src="assets/overview.png" width="92%" alt="Overview of EddyFlow">
</p>

## Two levels

**Subject level.** `D(x)` and `Φ(x)` are free at every vertex and are fit to the three scans of one subject, with a
Dirichlet smoothness penalty and a Darcy-type prior on Φ. The *obstacle index* is the fitted `D` after removing mesh
geometry (vertex area and mean edge length), standardized within cortex.

**Cohort level.** One set of spatial patterns is shared by a whole cohort. `log D`, `Φ` and `γ` are expanded in
Laplace–Beltrami eigenmodes of the surface and trained jointly, each participant has its own amplitudes, and `γ` is
scaled with a disease-stage covariate. A learned
observation model (shrinkage of the input scan toward a population prior followed by a short heterogeneous diffusion)
separates measurement noise from change. A trained model predicts the next scan of unseen participants with no
refitting. `cohort.term_shares` splits the predicted change of a participant exactly into the contributions of
diffusion, transport and accumulation. `CohortConfig(use_transport=False)` gives the model with Φ = 0.

## What you get

| Output | Written by | Content |
|:--|:--|:--|
| `fields.npz` | `train_cohort.py` | the cohort maps `D`, `Phi` and `gamma` over the vertices, with the cortex mask |
| `zero_shot.csv` | `train_cohort.py`, `predict_cohort.py` | per participant, the error of the predicted next scan against carrying the input scan forward, the parcel correlation of the predicted change, and the share of that change taken by each term |
| `predictions.npz` | `predict_cohort.py` | the predicted next scan of every participant of an external cohort |
| `fields.npz`, `indices.npz` | `fit_subjects.py` | per subject `D` and `Phi`, and the obstacle and transport indices derived from them |

Every prediction decomposes exactly into the three terms, so a result can always be read as how much of the change
was tau moving and how much was tau growing in place.

## Installation

```bash
git clone <this repository> && cd EddyFlow
pip install -r requirements.txt        # jax, optax, numpy, scipy, pandas, nibabel
```

A GPU is optional. For GPU support, install the JAX build that matches your CUDA version
(see the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)).

## Quick start (no brain data needed)

```bash
python scripts/demo_synthetic.py
```

<p align="center">
  <img src="assets/sphere.gif" width="80%" alt="The forward model on a sphere">
</p>
<p align="center"><sub>
  The forward model on a triangulated sphere with synthetic fields (log colour scale for ρ, field strengths raised for display).
</sub></p>

The demo runs the three parts of the code on a sphere with 2,562 vertices (about five minutes on a CPU):

```text
sphere: 2562 vertices, 5120 triangles, area 12.55
1. forward model, 5 years: mass 1.000000 -> 1.000000, change of the map 0.0829
2. subject level: data loss 0.37224 (first scan carried forward) -> 0.00966 after 120 steps
3. cohort level: zero-shot on 10 held-out participants, median error reduction 70.1 % against carrying the input scan forward
   share of the predicted change (median): diffusion 0.07, transport 0.06, accumulation 0.88
```

The demo checks that the pipeline runs and that training lowers the error. It is not a recovery experiment.

## Use on your own data

Inputs are surface maps of tau PET SUVR, one hemisphere at a time.

| File | Content |
|:--|:--|
| `--surf` | FreeSurfer surface of the hemisphere (the paper uses `fsaverage5/surf/lh.inflated`, 10,242 vertices) |
| `--cortex` | FreeSurfer cortex label (`fsaverage5/label/lh.cortex.label`) |
| `--scans` | `.npz` with `suvr` (N × V), `subject` (N), `years` (N): one row per scan |
| `--participants` | `.csv` with `subject`, `tau_meta` (mean baseline SUVR of the temporal meta-region), `amyloid` (0, 1 or empty). Cohort level only |

```bash
FS=$SUBJECTS_DIR/fsaverage5

# Subject level: D(x), Phi(x) and the obstacle index of every subject with at least three scans
python scripts/fit_subjects.py --surf $FS/surf/lh.inflated --cortex $FS/label/lh.cortex.label \
    --scans scans_lh.npz --out out/subject_lh

# Cohort level: train with fold 0 held out and predict its participants zero-shot
python scripts/train_cohort.py --surf $FS/surf/lh.inflated --cortex $FS/label/lh.cortex.label \
    --scans scans_lh.npz --participants participants.csv --fold 0 --out out/cohort_lh_fold0

# Apply the trained model to another cohort with no refitting
python scripts/predict_cohort.py --model out/cohort_lh_fold0/model.npz \
    --surf $FS/surf/lh.inflated --cortex $FS/label/lh.cortex.label \
    --scans external_lh.npz --participants external.csv --reference participants.csv --out out/external_lh
```

The same building blocks are available from Python:

```python
import jax.numpy as jnp
from eddyflow import mesh, solver

M = mesh.load_freesurfer("fsaverage5/surf/lh.inflated")     # cotangent weights and vertex areas
m = solver.mesh_arrays(M)
rho0 = solver.normalize(suvr_scan, M.area)                  # SUVR map -> distribution with unit mass
# D, Phi, gamma: arrays over the vertices (zeros switch a term off)
rho5 = solver.simulate(jnp.asarray(rho0, jnp.float32), D, Phi, gamma, m, dt=0.0025, n_steps=2000)   # five years
```

## Repository layout

```text
eddyflow/
  mesh.py       triangle mesh, cotangent weights, vertex areas, Laplace–Beltrami eigenmodes
  solver.py     the three terms and the forward Euler solver (conservative fluxes, upwind transport)
  subject.py    subject-level inverse problem, Darcy prior, obstacle index
  cohort.py     cohort-level fields, observation model, training and zero-shot prediction
  metrics.py    relative error, error reduction, parcel change correlation
  io.py         input format of the scripts
scripts/
  demo_synthetic.py   end-to-end run on a sphere
  fit_subjects.py     subject level
  train_cohort.py     cohort level, cross-validation folds
  predict_cohort.py   zero-shot application to another cohort
```

## Data

No participant data are distributed with this repository. The paper uses flortaucipir PET from
[ADNI](https://adni.loni.usc.edu) and [OASIS-3](https://sites.wustl.edu/oasisbrains/), which are available from the
respective consortia under their data use agreements.

## Citation

```bibtex
@article{dan2026eddyflow,
  title   = {Learning the physics of pathology spread from longitudinal brain imaging},
  author  = {Dan, Tingting and Hao, Wenrui and Wu, Guorong},
  year    = {2026},
  note    = {Under review}
}
```

## Acknowledgements

Data collection and sharing for this project was funded in part by the Alzheimer's Disease Neuroimaging Initiative
(ADNI, National Institutes of Health grant U01 AG024904) and by OASIS-3 (principal investigators T. Benzinger,
D. Marcus and J. Morris, NIH grants P30 AG066444, P50 AG00561, P30 NS09857781, P01 AG026276, P01 AG003991,
R01 AG043434, UL1 TR000448 and R01 EB009352).
