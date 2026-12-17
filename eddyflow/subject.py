"""Subject level: D(x) and Phi(x) of one subject, learned from its own scans (gamma = 0)."""
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import jax
import jax.numpy as jnp
import optax
from jax import lax
from scipy.spatial.distance import cdist

from . import solver


@dataclass
class SubjectConfig:
    times: Sequence[float] = (0.0, 1.0, 2.0)   # visit index
    n_steps: int = 400
    n_iters: int = 400
    warmup_iters: int = 100                    # D only
    lr: float = 1e-3
    grad_clip: float = 1.0
    D_scale: float = 0.01
    D_max: float = 0.01
    Phi_max: float = 0.1
    lambda_D: float = 1e-2
    lambda_Phi: float = 1e-2
    prior_scale: float = 0.01
    prior_iters: int = 3000
    source_percentile: float = 99.0
    sink_percentile: float = 85.0


def dirichlet_energy(f, m):
    """E(f) = 1 / (2 |M|) sum_ij c_ij (f_j - f_i)^2"""
    return 0.5 * jnp.sum(m['c'] * (f[m['ej']] - f[m['ei']]) ** 2) / jnp.sum(m['area'])


def darcy_prior(mesh, rho0, cfg=SubjectConfig(), omega=0.8):
    """Initial transport potential: Laplace equation with p = 1 at the tau hotspots and p = 0 far from them."""
    rho0 = np.asarray(rho0, np.float32)
    pt = np.asarray(mesh.pt, np.float32)
    source = rho0 >= np.percentile(rho0, cfg.source_percentile)
    dist = np.concatenate([cdist(pt[i:i + 5000], pt[source]).min(1) for i in range(0, len(pt), 5000)]).astype(np.float32)
    sink = (dist >= np.percentile(dist, cfg.sink_percentile)) & ~source
    return _jacobi(jnp.asarray(mesh.ei), jnp.asarray(mesh.ej), jnp.asarray(mesh.c, jnp.float32), cfg.prior_iters,
                   jnp.asarray(source), jnp.asarray(sink), omega)


def _jacobi(ei, ej, c, n, source, sink, omega):
    V = source.shape[0]
    c = jnp.maximum(c, 0.0)
    deg = jnp.maximum(jnp.zeros(V).at[ei].add(c), 1e-10)
    bc = lambda p: jnp.where(source, 1.0, jnp.where(sink, 0.0, p))

    def sweep(p, _):
        return bc((1.0 - omega) * p + omega * jnp.zeros(V).at[ei].add(c * p[ej]) / deg), None

    return lax.scan(sweep, bc(jnp.full(V, 0.5)), None, length=n)[0]


_jacobi = jax.jit(_jacobi, static_argnums=(3,))


def make_loss(mesh, cfg=SubjectConfig()):
    """Returns (grad_fn, fields) of the loss(u_D, Phi, rho0, rho_obs), rho_obs: (K, V) scans at cfg.times[1:]."""
    m = solver.mesh_arrays(mesh)
    t = np.asarray(cfg.times, float)
    dt = float((t[-1] - t[0]) / cfg.n_steps)
    obs_step = [int(round((x - t[0]) / (t[-1] - t[0]) * cfg.n_steps)) for x in t[1:]]
    seg = np.diff([0] + obs_step)
    assert (seg > 0).all(), 'every scan needs its own time step'
    zero = jnp.zeros(mesh.n_vertices, jnp.float32)

    def fields(u_D, Phi):
        return jnp.minimum(jax.nn.softplus(u_D) * cfg.D_scale, cfg.D_max), jnp.clip(Phi, -cfg.Phi_max, cfg.Phi_max)

    def loss(u_D, Phi, rho0, rho_obs):
        D, P = fields(u_D, Phi)
        r, data = rho0, 0.0
        for k, n in enumerate(seg):
            r = solver.simulate(r, D, P, zero, m, dt, int(n))
            data += jnp.sum(m['area'] * (r - rho_obs[k]) ** 2) / (jnp.sum(m['area'] * rho_obs[k] ** 2) + 1e-30)
        total = data + cfg.lambda_D * dirichlet_energy(D, m) + cfg.lambda_Phi * dirichlet_energy(P, m)
        return total, data

    return jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)), fields


def fit_subject(mesh, scans, cfg=SubjectConfig(), grad_fn=None, fields=None):
    """Learn D and Phi of one subject from scans (len(cfg.times), V).

    Returns dict(D, Phi, Phi_prior, loss, data_loss).
    """
    if grad_fn is None:
        grad_fn, fields = make_loss(mesh, cfg)
    rho = jnp.asarray(solver.normalize(scans, mesh.area), jnp.float32)
    rho0, rho_obs = rho[0], rho[1:]
    Phi_prior = cfg.prior_scale * darcy_prior(mesh, rho0, cfg)
    u_D = jnp.full(mesh.n_vertices, float(np.log(np.expm1(0.5))), jnp.float32)
    Phi = jnp.asarray(Phi_prior, jnp.float32)
    opt = optax.chain(optax.clip_by_global_norm(cfg.grad_clip), optax.adam(cfg.lr))
    state_D, state_P = opt.init(u_D), opt.init(Phi)
    total = data = float('nan')
    for it in range(cfg.n_iters):
        (total, data), (g_D, g_P) = grad_fn(u_D, Phi, rho0, rho_obs)
        if not (bool(jnp.isfinite(g_D).all()) and bool(jnp.isfinite(g_P).all())):
            break
        upd, state_D = opt.update(g_D, state_D, u_D)
        u_D = optax.apply_updates(u_D, upd)
        if it >= cfg.warmup_iters:
            upd, state_P = opt.update(g_P, state_P, Phi)
            Phi = optax.apply_updates(Phi, upd)
    D, P = fields(u_D, Phi)
    return dict(D=np.asarray(D), Phi=np.asarray(P), Phi_prior=np.asarray(Phi_prior), loss=float(total),
                data_loss=float(data))


def obstacle_index(D, mesh, cortex):
    """D (n_subjects, V) with vertex area and mean edge length regressed out, z-scored within cortex."""
    D = np.atleast_2d(np.asarray(D, np.float64))
    cols = [mesh.area, mesh.mean_edge_length()]
    G = np.stack([(c - c.mean()) / (c.std() + 1e-12) for c in cols] + [np.ones(D.shape[1])], axis=1)
    R = D - (G @ np.linalg.lstsq(G, D.T, rcond=None)[0]).T
    return standardize(R, cortex)


def standardize(X, cortex):
    """z-score of each map (n, V) within cortex."""
    X = np.atleast_2d(np.asarray(X, np.float64))
    return (X - X[:, cortex].mean(1, keepdims=True)) / (X[:, cortex].std(1, keepdims=True) + 1e-12)
