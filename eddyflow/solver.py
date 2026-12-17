"""Forward model on the cortical mesh.

    d rho / dt = div(D grad rho) - div(rho grad Phi) + rho (gamma - <gamma>_rho)

Edge fluxes are antisymmetric (cotangent weights, upwind transport), so total mass is conserved.
"""
import jax
import jax.numpy as jnp
from jax import lax


def mesh_arrays(mesh, dtype=jnp.float32):
    return dict(area=jnp.asarray(mesh.area, dtype), ei=jnp.asarray(mesh.ei), ej=jnp.asarray(mesh.ej),
                c=jnp.asarray(mesh.c, dtype))


def diffusion(rho, D, m):
    c = jnp.maximum(m['c'], 0.0)
    flux = 0.5 * (D[m['ei']] + D[m['ej']]) * c * (rho[m['ej']] - rho[m['ei']])
    return jnp.zeros_like(rho).at[m['ei']].add(flux) / m['area']


def advection(rho, Phi, m):
    c = jnp.maximum(m['c'], 0.0)
    v = c * (Phi[m['ej']] - Phi[m['ei']])                    # > 0: tau leaves i toward j
    flux = v * jnp.where(v > 0, rho[m['ei']], rho[m['ej']])  # upwind
    return -jnp.zeros_like(rho).at[m['ei']].add(flux) / m['area']


def reaction(rho, gamma, m):
    mean_rate = jnp.sum(m['area'] * gamma * rho) / jnp.sum(m['area'] * rho)
    return rho * (gamma - mean_rate)


def rhs(rho, D, Phi, gamma, m):
    return diffusion(rho, D, m) + advection(rho, Phi, m) + reaction(rho, gamma, m)


def simulate(rho0, D, Phi, gamma, m, dt, n_steps, save_every=None):
    """Forward Euler. Returns the final map, or the snapshots after every save_every steps."""
    @jax.checkpoint
    def step(r, _):
        return r + dt * rhs(r, D, Phi, gamma, m), None

    if save_every is None:
        return lax.scan(step, rho0, None, length=n_steps)[0]

    def block(r, _):
        r = lax.scan(step, r, None, length=save_every)[0]
        return r, r

    return lax.scan(block, rho0, None, length=n_steps // save_every)[1]


def term_contributions(rho0, D, Phi, gamma, m, dt, n_steps):
    """Exact split of the simulated change into the three terms.

    Returns (rho_T, A) with A of shape (3, V): rho_T - rho0 = A[0] (diffusion) + A[1] (transport) + A[2] (accumulation),
    where A[k] is the sum over the Euler steps of dt times term k.
    """
    def step(state, _):
        r, A = state
        t = jnp.stack([diffusion(r, D, m), advection(r, Phi, m), reaction(r, gamma, m)])
        return (r + dt * t.sum(0), A + dt * t), None

    return lax.scan(step, (rho0, jnp.zeros((3,) + rho0.shape, rho0.dtype)), None, length=n_steps)[0]


def term_shares(A, weight):
    """Share of each term in the change d = A.sum(0): <A_k, d> / <d, d> with vertex weights (the shares sum to one)."""
    d = A.sum(0)
    return jnp.sum(weight * A * d, axis=-1) / jnp.sum(weight * d * d)


def total_mass(rho, m):
    return jnp.sum(m['area'] * rho, axis=-1)


def normalize(scan, area, floor=1e-8):
    """SUVR map(s) (..., V) -> distribution with unit mass."""
    import numpy as np
    r = np.maximum(np.asarray(scan, np.float64), floor)
    return r / (r @ np.asarray(area, np.float64))[..., None]
