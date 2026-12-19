# EddyFlow

### Recovering cortical resistance, transport and accumulation from longitudinal PET

A series of PET scans is read here as snapshots of a plume moving through a heterogeneous medium, the way
hydrogeology recovers the permeability of an aquifer from successive snapshots of a contaminant. Three
spatial fields are learned at every vertex of the cortical surface by back-propagating through a
finite-volume solver, so a measured change splits exactly into pathology that moved and pathology that grew
in place. The recovered flow circulates around resistant cortex instead of passing through it, which is
where the name comes from.

Reference implementation of *Learning the physics of pathology spread from longitudinal brain imaging*
(T. Dan, W. Hao, G. Wu). Nothing in the code is specific to tau. The same solver is used in the paper for
amyloid PET with three tracers.

![Python](https://img.shields.io/badge/Python-3.10%2B-3b4252?style=flat-square)
![JAX](https://img.shields.io/badge/JAX-differentiable_solver-c2410c?style=flat-square)
![Surface](https://img.shields.io/badge/Surface-fsaverage5-166534?style=flat-square)
![Paper](https://img.shields.io/badge/Paper-under_review-6b7280?style=flat-square)

![Overview of EddyFlow](assets/figure1.png)

<sub>**A**, Successive tau or amyloid PET scans of a participant are the input. **B**, A diffusivity
`D(x)`, a transport potential `Φ(x)` and an accumulation rate `γ(x)` are learned at every vertex by
differentiating through the solver. **C**, What the fitted fields are used for, from one field map per
tracer to the decomposition of the observed change, the prediction of an unseen follow-up scan, and the
comparison of participant groups.</sub>

**[Install](#install)** · **[A five-minute demo](#a-five-minute-demo)** · **[The equation](#the-equation)** ·
**[Two ways to fit](#two-ways-to-fit)** · **[Your own data](#your-own-data)** · **[From Python](#from-python)** ·
**[Reading the fields](#reading-the-fields)** · **[The paper](#the-paper)**

## Install

```bash
git clone https://github.com/Dandy5721/EddyFlow.git
cd EddyFlow
pip install -r requirements.txt     # jax, optax, numpy, scipy, pandas, nibabel
```

Everything runs on a CPU. For a GPU, install the JAX build that matches your CUDA version, following the
[JAX installation guide](https://docs.jax.dev/en/latest/installation.html).

## A five-minute demo

No brain data are needed. The demo builds a triangulated sphere with 2,562 vertices, runs the forward
model, fits one synthetic subject, and trains a cohort.

```bash
python scripts/demo_synthetic.py
```

```text
sphere: 2562 vertices, 5120 triangles, area 12.55
1. forward model, 5 years: mass 1.000000 -> 1.000000, change of the map 0.0829
2. subject level: data loss 0.37224 (first scan carried forward) -> 0.00966 after 120 steps
3. cohort level: zero-shot on 10 held-out participants, median error reduction 70.1 % against carrying the input scan forward
   share of the predicted change (median): diffusion 0.07, transport 0.06, accumulation 0.88
```

<p align="center">
  <img src="assets/sphere.gif" width="72%" alt="The forward model on a triangulated sphere">
</p>

<sub>The forward model on the sphere of the demo, with synthetic fields. Log colour scale, field strengths
raised for display. The demo checks that the pipeline runs and that training lowers the error. It is not a
recovery experiment.</sub>

## The equation

The distribution ρ(x, t) on the triangulated cortical surface follows

```math
\frac{\partial \rho}{\partial t}
= \underbrace{\nabla\!\cdot\!\big(D(x)\,\nabla\rho\big)}_{\text{diffusion}}
\;-\; \underbrace{\nabla\!\cdot\!\big(\rho\,\nabla\Phi(x)\big)}_{\text{transport}}
\;+\; \underbrace{\rho\,\big(\gamma(x)-\langle\gamma\rangle_\rho\big)}_{\text{accumulation}}
```

**`D(x)`, the diffusivity.** How readily the signal disperses out of a vertex. Low values mark cortex that
holds pathology in place, and the map of low values is the resistance map of the paper.

**`Φ(x)`, the transport potential.** Its gradient is the velocity field. Pathology is carried up the
gradient of `Φ`, so this field, and not `D`, carries the direction of movement.

**`γ(x)`, the accumulation rate.** Where the signal grows faster than the cortical average. The average is
subtracted, so this term changes the shape of the map without moving anything along the surface.

Diffusion and transport are discretized with antisymmetric fluxes, which conserves the total signal to
machine precision, and transport is upwinded. Accumulation is therefore the only term that can change the
map without moving the signal, and every predicted change decomposes exactly into the three parts.

<p align="center">
  <img src="assets/terms.gif" width="88%" alt="The three terms acting on a mean tau map over five years">
</p>

<sub>Five years on the left hemisphere from a mean baseline tau map with cohort-level fields. Each of the
first three columns switches on one term, the last column all three. Colour is the change against year 0
(red more, blue less), scaled per column.</sub>

## Two ways to fit

**One subject at a time.** `D(x)` and `Φ(x)` are free at every vertex and fit to three scans of a single
participant, with a Dirichlet smoothness penalty and a Darcy-type prior on `Φ`. This is the two-field fit
of the paper, so `γ` stays at zero here. The obstacle index is the fitted `D` after the mesh geometry is
removed (vertex area and mean edge length) and standardized within cortex.

**One cohort at a time.** `log D`, `Φ` and `γ` become spatial patterns shared by hundreds of participants,
expanded in the Laplace-Beltrami eigenmodes of the surface and trained jointly, with a separate amplitude
per participant and `γ` scaled by a covariate of disease stage. A learned observation model (shrinkage of
the input scan toward a population prior, then a short heterogeneous diffusion) keeps measurement noise out
of the fields. The trained model predicts the next scan of participants it has never seen, with no
refitting, and `cohort.term_shares` splits that prediction into the three terms.
`CohortConfig(use_transport=False)` gives the model without transport.

## Your own data

Inputs are surface maps of PET SUVR, one hemisphere at a time.

| Argument | Content |
|:--|:--|
| `--surf` | FreeSurfer surface of the hemisphere (the paper uses `fsaverage5/surf/lh.inflated`, 10,242 vertices) |
| `--cortex` | FreeSurfer cortex label (`fsaverage5/label/lh.cortex.label`) |
| `--scans` | `.npz` with `suvr` (N × V), `subject` (N), `years` (N), one row per scan |
| `--participants` | `.csv` with `subject`, `tau_meta`, `amyloid` (0, 1 or empty). Cohort level only |

`tau_meta` is the covariate of disease stage and holds the mean baseline SUVR of the temporal meta-region
for tau. For amyloid the paper puts the log mean cortical SUVR of the first scan in the same column, and
changes nothing else.

```bash
FS=$SUBJECTS_DIR/fsaverage5

# One fit per subject with at least three scans: D(x), Phi(x) and the obstacle index
python scripts/fit_subjects.py --surf $FS/surf/lh.inflated --cortex $FS/label/lh.cortex.label \
    --scans scans_lh.npz --out out/subject_lh

# One fit per cohort, fold 0 held out and predicted zero-shot
python scripts/train_cohort.py --surf $FS/surf/lh.inflated --cortex $FS/label/lh.cortex.label \
    --scans scans_lh.npz --participants participants.csv --fold 0 --out out/cohort_lh_fold0

# The trained model applied to another cohort, with no refitting
python scripts/predict_cohort.py --model out/cohort_lh_fold0/model.npz \
    --surf $FS/surf/lh.inflated --cortex $FS/label/lh.cortex.label \
    --scans external_lh.npz --participants external.csv --reference participants.csv --out out/external_lh
```

What lands in the output directory:

| File | Written by | Content |
|:--|:--|:--|
| `fields.npz` | `train_cohort.py` | the cohort maps `D`, `Phi` and `gamma` over the vertices, with the cortex mask |
| `zero_shot.csv` | `train_cohort.py`, `predict_cohort.py` | per participant, the error of the predicted next scan against carrying the input scan forward, the parcel correlation of the predicted change, and the share of that change taken by each term |
| `predictions.npz` | `predict_cohort.py` | the predicted next scan of every participant of an external cohort |
| `fields.npz`, `indices.npz` | `fit_subjects.py` | per subject `D` and `Phi`, and the obstacle and transport indices derived from them |

## From Python

```python
import jax.numpy as jnp
from eddyflow import mesh, solver

M = mesh.load_freesurfer("fsaverage5/surf/lh.inflated")     # cotangent weights and vertex areas
m = solver.mesh_arrays(M)
rho0 = solver.normalize(suvr_scan, M.area)                  # SUVR map -> distribution of unit mass
# D, Phi, gamma: arrays over the vertices, zeros switch a term off
rho5 = solver.simulate(jnp.asarray(rho0, jnp.float32), D, Phi, gamma, m, dt=0.0025, n_steps=2000)
```

## Package layout

```text
eddyflow/
  mesh.py       triangle mesh, cotangent weights, vertex areas, Laplace-Beltrami eigenmodes
  solver.py     the three terms and the forward Euler solver (conservative fluxes, upwind transport)
  subject.py    subject-level inverse problem, Darcy prior, obstacle index
  cohort.py     cohort-level fields, observation model, training, zero-shot prediction
  metrics.py    relative error, error reduction, parcel change correlation
  io.py         input format of the scripts
scripts/
  demo_synthetic.py   end-to-end run on a sphere
  fit_subjects.py     one fit per subject
  train_cohort.py     one fit per cohort, cross-validation folds
  predict_cohort.py   zero-shot application to another cohort
```

## Reading the fields

A fitted field is a property of the fitted equation before it is anything about biology, and the paper
reports four limits that are worth knowing before the maps are interpreted.

- **The cohort resistance map is supported by its reproducibility, not by accuracy.** A single homogeneous
  diffusivity predicts follow-up scans as well as the learned map does. What the learned map adds is that
  it returns across folds, seeds, hemispheres, disease stages, tracers and cohorts.
- **The map of one subject is close to a readout of one scan.** Refit a subject with the first scan
  repeated three times, which contains no change at all, and the same obstacle map comes back
  (`r_s = 0.95` over Desikan-Killiany parcels). Run the matching control on a cohort, with every follow-up
  scan replaced by the first scan, and the agreement with the real map falls to `r_s = 0.53` to `0.57`.
  Only the cohort map is learned from the change between scans.
- **The transport potential does not transfer between cohorts.** It is reliable inside a large cohort
  (split-half `r_s = 0.93`) and still differs between two of them (`r_s = 0.17`), and in the fit it is
  partly interchangeable with the accumulation rate.
- **Resistance does not depend on the order of the scans.** Training on time-reversed pairs leaves `D`
  in place and flips `Φ` and `γ`, so the direction of time lives in those two fields alone.

## The paper

| Cohort | Tracer | Participants | Role |
|:--|:--|:--|:--|
| ADNI | flortaucipir | 618 (1,734 scans, 1,116 pairs) | cohort level, cross-validation |
| ADNI | flortaucipir | 123 with three sessions | subject level |
| OASIS-3 | flortaucipir | 48, all tau-negative | external test, no refitting |
| ADNI | florbetapir, florbetaben | 775, 220 | second molecular target |
| OASIS-3 | Pittsburgh compound B, florbetapir | 281, 113 | second molecular target, external |

Three of the results obtained with this code.

1. The share of local accumulation in the predicted change rises from 5 % to 31 % along the Braak stages,
   and the entorhinal cortex becomes the most resistant region once tau reaches it.
2. On OASIS-3, with no refitting, the error reduction against carrying the scan forward is 24.4 %, against
   18.7 % for the best graph neural network, and the correlation between predicted and observed regional
   change is 0.38. Within ADNI the two are tied.
3. Trained unchanged on amyloid PET, the model returns a resistance map that agrees across three tracers
   and two cohorts and matches the one learned from tau.

## Data

No participant data are distributed here. The paper uses [ADNI](https://adni.loni.usc.edu) and
[OASIS-3](https://sites.wustl.edu/oasisbrains/), both available from the respective consortia under their
data use agreements.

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

Data collection and sharing for this project was funded in part by the Alzheimer's Disease Neuroimaging
Initiative (ADNI, National Institutes of Health grant U01 AG024904) and by OASIS-3 (principal investigators
T. Benzinger, D. Marcus and J. Morris, NIH grants P30 AG066444, P50 AG00561, P30 NS09857781, P01 AG026276,
P01 AG003991, R01 AG043434, UL1 TR000448 and R01 EB009352).
