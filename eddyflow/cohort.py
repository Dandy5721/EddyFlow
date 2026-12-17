"""Cohort level: fields shared by a cohort, an observation model, and zero-shot prediction.

    log D_n(x) = a_n + sum_k wD_k e_k(x)
    Phi_n(x)   = b_n p0 sum_k wP_k e_k(x)
    gamma_n(x) = c_n s_n g0 sum_k wG_k e_k(x),   s_n = softplus(th_0 + th_tau tau_n + th_A A_n)

Observation model of the input scan: x <- (1 - kappa_n) x + kappa_n mu_n, then diffusion for a time T_n with
log Dn(x) = n_n + sum_k wN_k e_k(x).
"""
import json
from dataclasses import dataclass, asdict

import numpy as np
import jax
import jax.numpy as jnp
import optax

from . import solver

STEP_GRID = np.array([400, 800, 1200, 1600, 2400, 3200, 4800, 6400])


@dataclass
class CohortConfig:
    n_modes: int = 64
    n_modes_gamma: int = 128
    dt_max: float = 0.0025          # years
    D_max: float = 0.004
    gamma_unit: float = 0.01
    gamma_max: float = 0.5
    phi_unit: float = 0.002
    Phi_max: float = 0.05
    use_transport: bool = True      # learn Phi jointly with D and gamma (False: Phi = 0)
    denoise_time: float = 2.0
    denoise_steps: int = 400
    use_prior: bool = True
    stage_dependent_prior: bool = True
    lam_participant: float = 1e-3
    lam_smooth: float = 1e-3
    n_iters: int = 800
    batch_size: int = 8
    lr_fields: float = 0.02
    lr_participant: float = 0.05
    log_D0: float = float(np.log(2e-4))
    log_Dn0: float = float(np.log(1e-4))
    kappa0: float = 0.05


def n_steps(gap, cfg):
    k = int(np.searchsorted(STEP_GRID, gap / cfg.dt_max - 1e-6))
    assert k < len(STEP_GRID), f'interval of {gap:.2f} years exceeds the step grid'
    return int(STEP_GRID[k])


def stage_covariates(tau_meta, amyloid, fit_ids):
    """Stage covariates (tau_n, A_n), standardized with the fitted participants.

    tau_meta: dict id -> baseline SUVR of the temporal meta-region. amyloid: dict id -> 0, 1 or nan.
    """
    v = np.log(np.array([tau_meta[s] for s in fit_ids]))
    a = np.array([amyloid[s] for s in fit_ids], float)
    fill = float(np.nanmean(a))
    return {s: np.array([(np.log(tau_meta[s]) - v.mean()) / v.std(), fill if np.isnan(amyloid[s]) else amyloid[s]],
                        np.float32) for s in tau_meta}


def population_prior(X, cov, fit_ids):
    """mu = mu_0 + tau mu_tau + A mu_A by least squares. X: dict id -> (n_scans, V). Returns (3, V)."""
    Y = np.concatenate([np.asarray(X[s]) for s in fit_ids])
    C = np.concatenate([np.repeat(np.r_[1.0, cov[s]][None], len(X[s]), 0) for s in fit_ids])
    return np.linalg.lstsq(C, Y, rcond=None)[0].astype(np.float32)


def init_params(n_participants, cfg):
    shared = dict(wD=jnp.zeros(cfg.n_modes), wN=jnp.zeros(cfg.n_modes), wG=jnp.zeros(cfg.n_modes_gamma),
                  wP=jnp.zeros(cfg.n_modes),
                  mu_a=jnp.array(cfg.log_D0), mu_n=jnp.array(cfg.log_Dn0),
                  th=jnp.array([float(np.log(np.expm1(1.0))), 0.0, 0.0]),
                  kap=jnp.array([float(np.log(cfg.kappa0 / (1.0 - cfg.kappa0))), 0.0, 0.0]))
    part = dict(a=jnp.full(n_participants, cfg.log_D0), c=jnp.ones(n_participants), b=jnp.ones(n_participants),
                n=jnp.full(n_participants, cfg.log_Dn0))
    return shared, part


def make_model(mesh, cortex, modes, cfg=CohortConfig(), modes_gamma=None):
    """Cohort model on one hemisphere. modes: (K, V) Laplace-Beltrami eigenmodes."""
    m = solver.mesh_arrays(mesh)
    area_cx = m['area'] * jnp.asarray(cortex, jnp.float32)
    E = jnp.asarray(modes[:cfg.n_modes], jnp.float32)
    EG = jnp.asarray((modes if modes_gamma is None else modes_gamma)[:cfg.n_modes_gamma], jnp.float32)
    zero = jnp.zeros(mesh.n_vertices, jnp.float32)

    def fields(sh, a, c, n, v, b=1.0):
        D = jnp.clip(jnp.exp(a + sh['wD'] @ E), 1e-7, cfg.D_max)
        s = jax.nn.softplus(sh['th'][0] + v @ sh['th'][1:])
        gam = jnp.clip(c * s * cfg.gamma_unit * (sh['wG'] @ EG), -cfg.gamma_max, cfg.gamma_max)
        Dn = jnp.clip(jnp.exp(n + sh['wN'] @ E), 1e-7, cfg.D_max)
        Phi = jnp.clip(b * cfg.phi_unit * (sh['wP'] @ E), -cfg.Phi_max, cfg.Phi_max) if cfg.use_transport else zero
        return D, Phi, gam, Dn

    def observe(sh, Pm, n, v, r0):
        if cfg.use_prior:
            mu = jnp.maximum(Pm[0] + v[0] * Pm[1] + v[1] * Pm[2], 1e-8)
            mu = mu / jnp.sum(m['area'] * mu)
            kappa = jax.nn.sigmoid(sh['kap'][0] + v @ sh['kap'][1:])
            r0 = (1.0 - kappa) * r0 + kappa * mu
        Dn = jnp.clip(jnp.exp(n + sh['wN'] @ E), 1e-7, cfg.D_max)
        return solver.simulate(r0, Dn, zero, zero, m, cfg.denoise_time / cfg.denoise_steps, cfg.denoise_steps)

    def forward(sh, Pm, a, c, n, b, v, r0, dt, L):
        D, Phi, gam, _ = fields(sh, a, c, n, v, b)
        return solver.simulate(observe(sh, Pm, n, v, r0), D, Phi, gam, m, dt, L)

    def objective(sh, a, c, n, b, Pm, V, R0, R1, dts, L):
        def one(a_, c_, n_, b_, v_, r0, r1, dt):
            pred = forward(sh, Pm, a_, c_, n_, b_, v_, r0, dt, L)
            return jnp.sum(area_cx * (pred - r1) ** 2) / jnp.sum(area_cx * r1 ** 2)
        err = jax.vmap(one)(a, c, n, b, V, R0, R1, dts)
        shrink = cfg.lam_participant * ((a - sh['mu_a']) ** 2 + (c - 1.0) ** 2 + (n - sh['mu_n']) ** 2
                                        + (b - 1.0) ** 2)
        return jnp.sum(err + shrink), err

    def predict(sh, Pm, a, c, n, V, R0, dts, L):         # held-out participants: transport amplitude b = 1
        return jax.vmap(lambda a_, c_, n_, v_, r0, dt: forward(sh, Pm, a_, c_, n_, 1.0, v_, r0, dt, L))(a, c, n, V, R0, dts)

    return dict(fields=fields, forward=forward, observe=observe, mesh_arrays=m, area_cortex=area_cx,
                grad=jax.jit(jax.value_and_grad(objective, argnums=(0, 1, 2, 3, 4), has_aux=True), static_argnums=(10,)),
                predict=jax.jit(predict, static_argnums=(8,)))


def train(model, X, gaps, cov, fit_ids, eigvals, cfg=CohortConfig(), Pm=None, seed=0, log=print):
    """Learn the cohort fields.

    X: dict id -> (n_scans, V) unit-mass maps. gaps: dict id -> (n_scans - 1,) years between scans.
    Returns (shared, participant, Pm).
    """
    rng = np.random.default_rng(seed)
    if Pm is None:
        Pm = population_prior(X, cov, fit_ids) if cfg.use_prior else np.zeros((3, next(iter(X.values())).shape[1]), np.float32)
    Pm = jnp.asarray(Pm, jnp.float32)
    X = {s: jnp.asarray(X[s], jnp.float32) for s in fit_ids}
    n = len(fit_ids)
    sh, ps = init_params(n, cfg)
    index = {s: i for i, s in enumerate(fit_ids)}
    pairs = [(s, k) for s in fit_ids for k in range(len(gaps[s]))]
    B = min(cfg.batch_size, len(pairs))
    ev = np.asarray(eigvals) / eigvals[cfg.n_modes - 1]
    wD, wG = jnp.asarray(ev[:cfg.n_modes], jnp.float32), jnp.asarray(ev[:cfg.n_modes_gamma], jnp.float32)
    smooth = jax.jit(jax.grad(lambda q: cfg.lam_smooth * (jnp.sum(wD * q['wD'] ** 2) + jnp.sum(wD * q['wN'] ** 2)
                                                          + jnp.sum(wD * q['wP'] ** 2)
                                                          + jnp.sum(wG * q['wG'] ** 2))))
    opt_f = optax.adam(optax.cosine_decay_schedule(cfg.lr_fields, cfg.n_iters, alpha=0.1))
    opt_p = optax.adam(cfg.lr_participant)
    st_f, st_p = opt_f.init(sh), opt_p.init(ps)
    avg, n_avg, errs = None, 0, []
    for it in range(cfg.n_iters):
        sel = [pairs[j] for j in rng.choice(len(pairs), B, replace=False)]
        idx = jnp.array([index[s] for s, _ in sel])
        gp = np.array([gaps[s][k] for s, k in sel])
        L = n_steps(gp.max(), cfg)
        R0 = jnp.stack([X[s][k] for s, k in sel])
        R1 = jnp.stack([X[s][k + 1] for s, k in sel])
        V = jnp.stack([jnp.asarray(cov[s]) for s, _ in sel])
        (_, e), (g_sh, g_a, g_c, g_n, g_b) = model['grad'](sh, ps['a'][idx], ps['c'][idx], ps['n'][idx], ps['b'][idx], Pm, V, R0, R1,
                                                      jnp.asarray(gp / L, jnp.float32), L)
        if not all(bool(jnp.isfinite(x).all()) for x in jax.tree.leaves((g_sh, g_a, g_c, g_n, g_b))):
            continue
        errs.append(float(e.mean()))
        g_sh = jax.tree.map(lambda u, w: u / B + w, g_sh, smooth(sh))
        if not cfg.use_prior:
            g_sh['kap'] = jnp.zeros_like(g_sh['kap'])
        elif not cfg.stage_dependent_prior:
            g_sh['kap'] = g_sh['kap'].at[1:].set(0.0)
        g_ps = dict(a=jnp.zeros(n).at[idx].add(g_a), c=jnp.zeros(n).at[idx].add(g_c), n=jnp.zeros(n).at[idx].add(g_n),
                    b=jnp.zeros(n).at[idx].add(g_b))
        upd, st_f = opt_f.update(g_sh, st_f, sh)
        sh = optax.apply_updates(sh, upd)
        upd, st_p = opt_p.update(g_ps, st_p, ps)
        ps = optax.apply_updates(ps, upd)
        if it >= cfg.n_iters // 2:                      # Polyak average
            n_avg += 1
            avg = sh if avg is None else jax.tree.map(lambda a_, b_: a_ + (b_ - a_) / n_avg, avg, sh)
        if log is not None and (it % 100 == 0 or it == cfg.n_iters - 1):
            log(f'  iter {it:4d}  training error {np.mean(errs[-100:]):.5f}  D {float(jnp.exp(sh["mu_a"])):.2e}/y  '
                f'kappa {float(jax.nn.sigmoid(sh["kap"][0])):.3f}')
    return (sh if avg is None else avg), ps, np.asarray(Pm)


def predict(model, sh, Pm, scans, gaps, cov, cfg=CohortConfig(), chunk=16):
    """Zero-shot prediction. scans: (N, V), gaps: (N,) years, cov: (N, 2). Returns (N, V)."""
    scans, gaps, cov = np.asarray(scans, np.float32), np.asarray(gaps, float), np.asarray(cov, np.float32)
    Pm = jnp.asarray(Pm, jnp.float32)
    out = np.zeros(scans.shape, np.float64)
    order = np.argsort(gaps)
    for i in range(0, len(order), chunk):
        part = order[i:i + chunk]
        pad = np.r_[part, np.repeat(part[0], chunk - len(part))]
        L = n_steps(gaps[pad].max(), cfg)
        P = model['predict'](sh, Pm, jnp.full(chunk, float(sh['mu_a'])), jnp.ones(chunk),
                             jnp.full(chunk, float(sh['mu_n'])), jnp.asarray(cov[pad]), jnp.asarray(scans[pad]),
                             jnp.asarray(gaps[pad] / L, jnp.float32), L)
        out[part] = np.asarray(P, np.float64)[:len(part)]
    return out


def term_shares(model, sh, Pm, scan, gap, cov, cfg=CohortConfig()):
    """Share of diffusion, transport and accumulation in the zero-shot predicted change of one participant.

    The change is taken from the map after the observation model. Returns dict(diffusion, transport, accumulation).
    """
    L = n_steps(float(gap), cfg)
    v = jnp.asarray(cov, jnp.float32)
    D, Phi, gam, _ = model['fields'](sh, sh['mu_a'], 1.0, sh['mu_n'], v)
    r0 = model['observe'](sh, jnp.asarray(Pm, jnp.float32), sh['mu_n'], v, jnp.asarray(scan, jnp.float32))
    _, A = solver.term_contributions(r0, D, Phi, gam, model['mesh_arrays'], float(gap) / L, L)
    s = np.asarray(solver.term_shares(A, model['area_cortex']))
    return dict(diffusion=float(s[0]), transport=float(s[1]), accumulation=float(s[2]))


def field_maps(sh, modes, cfg=CohortConfig()):
    """log D, Phi, gamma and log Dn on the vertices."""
    modes = np.asarray(modes)
    return dict(log_D=np.asarray(sh['wD']) @ modes[:cfg.n_modes],
                Phi=cfg.phi_unit * (np.asarray(sh['wP']) @ modes[:cfg.n_modes]),
                gamma=cfg.gamma_unit * (np.asarray(sh['wG']) @ modes[:cfg.n_modes_gamma]),
                log_Dn=np.asarray(sh['wN']) @ modes[:cfg.n_modes])


def save(path, sh, Pm, cfg):
    np.savez(path, **{k: np.asarray(v) for k, v in sh.items()}, Pm=np.asarray(Pm),
             config=np.array(json.dumps(asdict(cfg))))


def load(path):
    z = np.load(path, allow_pickle=False)
    cfg = CohortConfig(**json.loads(str(z['config'])))
    sh = {k: jnp.asarray(z[k]) for k in ('wD', 'wN', 'wG', 'mu_a', 'mu_n', 'th', 'kap')}
    sh['wP'] = jnp.asarray(z['wP']) if 'wP' in z.files else jnp.zeros(cfg.n_modes)     # models saved without transport
    return sh, z['Pm'], cfg
