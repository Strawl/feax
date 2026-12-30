"""Krylov solves that report their iteration count.

``jax.scipy.sparse.linalg`` returns no iteration count (``info`` is always
``None``). :func:`monitored_solve` runs the same iterations with a counter and
hands one :class:`SolveInfo` per solve to a host function. It is used when
``KrylovSolverOptions(monitor=...)`` is set; without a monitor feax calls
``jax.scipy.sparse.linalg`` as before.
"""

from typing import NamedTuple

import jax
import jax.numpy as np


class SolveInfo(NamedTuple):
    """One finished Krylov solve, as passed to ``KrylovSolverOptions.monitor``."""

    label: str
    """``"forward"`` or ``"adjoint"`` (``"global"`` when the caller has no role)."""
    solver: str
    iterations: int
    """CG / BiCGSTAB iterations, or GMRES restart cycles."""
    residual: float
    """Residual norm the iteration stopped at (preconditioned for GMRES)."""
    target: float
    """The norm it had to reach, ``max(tol * |b|, atol)``."""

    @property
    def converged(self) -> bool:
        return self.residual <= self.target


def _cg(A, b, x0, M, target, maxiter):
    def cond(state):
        _, r, _, _, k = state
        return (np.linalg.norm(r) > target) & (k < maxiter)

    def body(state):
        x, r, gamma, p, k = state
        Ap = A(p)
        alpha = gamma / np.vdot(p, Ap)
        r = r - alpha * Ap
        z = M(r)
        gamma_new = np.vdot(r, z)
        return x + alpha * p, r, gamma_new, z + (gamma_new / gamma) * p, k + 1

    r = b - A(x0)
    z = M(r)
    x, r, _, _, k = jax.lax.while_loop(cond, body, (x0, r, np.vdot(r, z), z, 0))
    return x, k, np.linalg.norm(r)


def _bicgstab(A, b, x0, M, target, maxiter):
    def cond(state):
        _, r, *_, broken, k = state
        return (np.linalg.norm(r) > target) & (k < maxiter) & ~broken

    def body(state):
        x, r, rhat, alpha, omega, rho, p, q, _, k = state
        rho_new = np.vdot(rhat, r)
        beta = rho_new / rho * alpha / omega
        p = r + beta * (p - omega * q)
        phat = M(p)
        q = A(phat)
        alpha = rho_new / np.vdot(rhat, q)
        s = r - alpha * q
        early = np.linalg.norm(s) < target
        shat = M(s)
        t = A(shat)
        omega = np.vdot(t, s) / np.vdot(t, t)
        x = np.where(early, x + alpha * phat, x + (alpha * phat + omega * shat))
        r = np.where(early, s, s - omega * t)
        broken = (rho_new == 0) | (alpha == 0) | (omega == 0)
        return x, r, rhat, alpha, omega, rho_new, p, q, broken, k + 1

    r = b - A(x0)
    one = np.ones((), b.dtype)
    out = jax.lax.while_loop(
        cond, body, (x0, r, r, one, one, one, r, r, np.asarray(False), 0))
    return out[0], out[-1], np.linalg.norm(out[1])


def _gmres(A, b, x0, M, target, maxiter, tol, atol, restart):
    def cond(state):
        _, rnorm, k = state
        return (rnorm > target) & (k < maxiter)

    def body(state):
        x, _, k = state
        x, _ = jax.scipy.sparse.linalg.gmres(
            A, b, x0=x, M=M, tol=tol, atol=atol, restart=restart, maxiter=1)
        return x, np.linalg.norm(M(b - A(x))), k + 1

    x, rnorm, k = jax.lax.while_loop(cond, body, (x0, np.linalg.norm(M(b - A(x0))), 0))
    return x, k, rnorm


def monitored_solve(A, b, x0, M, *, solver, tol, atol, maxiter, restart, monitor, label):
    """Solve ``A x = b`` and call ``monitor(SolveInfo)`` on the host when done.

    The call goes through ``jax.debug.callback``: once per solve, not per
    iteration, also under ``jax.jit`` and in the adjoint solve of a gradient.
    """
    M = (lambda r: r) if M is None else M
    x0 = np.zeros_like(b) if x0 is None else x0

    def report(iterations, residual, target):
        monitor(SolveInfo(label, solver, int(iterations), float(residual), float(target)))

    def solve(matvec, rhs):
        target = np.maximum(tol * np.linalg.norm(rhs), atol)
        if solver == "cg":
            x, k, rnorm = _cg(matvec, rhs, x0, M, target, maxiter)
        elif solver == "bicgstab":
            x, k, rnorm = _bicgstab(matvec, rhs, x0, M, target, maxiter)
        else:
            x, k, rnorm = _gmres(matvec, rhs, x0, M, target, maxiter, tol, atol, restart)
        jax.debug.callback(report, k, rnorm, target)
        return x

    # differentiated by the implicit function theorem, as in jax.scipy
    return jax.lax.custom_linear_solve(
        A, b, solve=solve, transpose_solve=solve, symmetric=solver == "cg")
