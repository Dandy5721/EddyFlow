"""End-to-end run on synthetic data (a sphere, no brain data needed, about seven minutes on a CPU).

    python scripts/demo_synthetic.py

1. Forward model: the three terms on a triangulated sphere, with a check that mass is conserved.
2. Subject level: D and Phi of one synthetic subject with three scans.
3. Cohort level: fields and observation model learned from 40 synthetic participants, zero-shot prediction of 10
   held-out participants against carrying the input scan forward.
"""
import os
import sys
import time

import numpy as np
import jax.numpy as jnp

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eddyflow import cohort, mesh as hmesh, metrics, solver, subject


def main():
    rng = np.random.default_rng(0)
    M = hmesh.icosphere(level=4)
    m = solver.mesh_arrays(M)
    modes, eigvals = hmesh.laplace_beltrami_modes(M, 32)
    V = M.n_vertices
    cortex = np.ones(V, bool)
    print(f'sphere: {V} vertices, {len(M.tri)} triangles, area {M.area.sum():.2f}')

    # ---- 1. forward model
    D = 1e-3 * np.exp(0.8 * modes[0])
    Phi = 0.02 * modes[1]
    gamma = 0.05 * modes[2]
    rho0 = solver.normalize(np.exp(1.5 * modes[3] + 0.5 * modes[5]), M.area)
    f32 = lambda x: jnp.asarray(x, jnp.float32)
    rho5 = solver.simulate(f32(rho0), f32(D), f32(Phi), f32(gamma), m, 0.0025, 2000)
    print(f'1. forward model, 5 years: mass {float(solver.total_mass(f32(rho0), m)):.6f} -> '
          f'{float(solver.total_mass(rho5, m)):.6f}, change of the map {metrics.relative_error(np.asarray(rho5), rho0, M.area, cortex):.4f}')

    # ---- 2. subject level
    cfg = subject.SubjectConfig(n_iters=120, warmup_iters=30)
    traj = np.asarray(solver.simulate(f32(rho0), f32(10 * D), f32(5 * Phi), jnp.zeros(V), m, 0.005, 400, save_every=200))
    scans = np.stack([rho0, traj[0], traj[1]]) * (1 + 0.01 * rng.standard_normal((3, V)))
    t0 = time.time()
    fit = subject.fit_subject(M, scans, cfg)
    rho = solver.normalize(scans, M.area)
    e0 = sum(metrics.relative_error(rho[0], rho[k], M.area, cortex) for k in (1, 2))
    print(f'2. subject level: data loss {e0:.5f} (first scan carried forward) -> {fit["data_loss"]:.5f} after '
          f'{cfg.n_iters} steps ({time.time() - t0:.0f} s)')

    # ---- 3. cohort level
    ccfg = cohort.CohortConfig(n_modes=16, n_modes_gamma=16, n_iters=150, denoise_steps=100)
    ids = [f'P{i:02d}' for i in range(50)]
    stage = {s: rng.uniform(0, 1) for s in ids}
    X, gaps, tau_meta, amy = {}, {}, {}, {}
    for s in ids:
        base = solver.normalize(np.exp((0.5 + stage[s]) * modes[3] + 0.3 * rng.standard_normal(8) @ modes[4:12]), M.area)
        gap = rng.uniform(1.0, 3.0)
        L = cohort.n_steps(gap, ccfg)
        nxt = np.asarray(solver.simulate(f32(base), f32(0.3 * D), jnp.zeros(V), f32((0.5 + stage[s]) * gamma), m, gap / L, L))
        noise = lambda: 1 + 0.03 * rng.standard_normal(V)
        X[s] = solver.normalize(np.stack([base * noise(), nxt * noise()]), M.area)
        gaps[s] = np.array([gap])
        tau_meta[s] = float(1.0 + X[s][0][modes[3] > 1].mean() * M.area.sum())
        amy[s] = float(stage[s] > 0.5)
    fit_ids, test_ids = ids[:40], ids[40:]
    cov = cohort.stage_covariates(tau_meta, amy, fit_ids)
    model = cohort.make_model(M, cortex, modes, ccfg)
    t0 = time.time()
    sh, _, Pm = cohort.train(model, X, gaps, cov, fit_ids, eigvals, ccfg, log=None)
    pred = cohort.predict(model, sh, Pm, np.stack([X[s][0] for s in test_ids]), np.array([gaps[s][0] for s in test_ids]),
                          np.stack([cov[s] for s in test_ids]), ccfg)
    red = [metrics.error_reduction(pred[i], X[s][0], X[s][1], M.area, cortex) for i, s in enumerate(test_ids)]
    print(f'3. cohort level: zero-shot on {len(test_ids)} held-out participants, median error reduction '
          f'{np.median(red):.1f} % against carrying the input scan forward ({time.time() - t0:.0f} s)')
    sv = np.array([list(cohort.term_shares(model, sh, Pm, X[s][0], gaps[s][0], cov[s], ccfg).values()) for s in test_ids])
    print('   share of the predicted change (median): diffusion {:.2f}, transport {:.2f}, accumulation {:.2f}'.format(*np.median(sv, 0)))


if __name__ == '__main__':
    main()
