"""``KrylovSolverOptions(monitor=...)``: iteration counts of the Krylov solves,
with the solutions and gradients of the unmonitored ones."""

import jax
import jax.numpy as np
import numpy as onp
import pytest

import feax as fe

L = 6.


class Elasticity(fe.Problem):
    def get_tensor_map(self):
        def stress(u_grad, rho):
            E, nu = 1e-3 + (1. - 1e-3) * rho ** 3, 0.3
            mu, lam = E / (2. * (1. + nu)), E * nu / ((1. + nu) * (1. - 2. * nu))
            eps = 0.5 * (u_grad + u_grad.T)
            return lam * np.trace(eps) * np.eye(3) + 2. * mu * eps
        return stress

    def get_surface_maps(self):
        return [lambda u, x, t: np.array([0., 0., t])]


@pytest.fixture(scope="module")
def setup():
    mesh = fe.mesh.box_mesh((L, 3., 3.), mesh_size=1.)
    problem = Elasticity(mesh, vec=3, dim=3, ele_type="HEX8",
                         location_fns=[lambda p: np.isclose(p[0], L)])
    bc = fe.DirichletBCConfig([fe.DirichletBCSpec(
        location=lambda p: np.isclose(p[0], 0.), component="all", value=0.)]).create_bc(problem)
    load = [(fe.TracedParams.create_uniform_surface_var(problem, 1e-2),)]
    rho = fe.TracedParams.create_node_var(problem, 0.5)
    rho = rho * (0.4 + 1.2 * jax.random.uniform(jax.random.PRNGKey(0), rho.shape))
    params = lambda r: fe.TracedParams(volume_vars=(r,), surface_vars=load)
    return problem, bc, rho, params, fe.zero_like_initial_guess(problem, bc)


def _run(setup, preconditioner=None, linear=True, **options):
    problem, bc, rho, params, u0 = setup
    solver = fe.create_solver(problem, bc, solver_options=fe.KrylovSolverOptions(**options),
                              linear=linear, traced_params=params(rho),
                              preconditioner=preconditioner or fe.jacobi())
    f = lambda r: (lambda u: (np.sum(u ** 2), u))(solver(params(r), u0).dofs)
    (_, u), g = jax.jit(jax.value_and_grad(f, has_aux=True))(rho)
    jax.block_until_ready(g)
    jax.effects_barrier()
    return onp.asarray(u), onp.asarray(g)


@pytest.mark.parametrize("solver", ["cg", "bicgstab", "gmres"])
def test_same_result_as_unmonitored(setup, solver):
    log = []
    kw = dict(solver=solver, tol=1e-8, atol=0., restart=30)
    u0, g0 = _run(setup, **kw)
    u, g = _run(setup, monitor=log.append, **kw)
    # the same iterates, so equal far below the tolerance
    onp.testing.assert_allclose(u, u0, rtol=1e-9, atol=1e-10 * onp.abs(u0).max())
    onp.testing.assert_allclose(g, g0, rtol=1e-9, atol=1e-10 * onp.abs(g0).max())
    assert sorted(s.label for s in log) == ["adjoint", "forward"]
    assert all(s.solver == solver and s.iterations > 0 and s.converged for s in log)


def test_cg_count_is_the_number_of_iterations(setup):
    """CG applies its preconditioner once per iteration, and once before."""
    applied, log = [0], []

    def counting(op):
        diag = op.diag

        def M(r):
            jax.debug.callback(lambda: applied.__setitem__(0, applied[0] + 1))
            return r / diag
        return M

    kw = dict(solver="cg", tol=1e-6, atol=0.)
    _run(setup, preconditioner=counting, **kw)                 # jax.scipy's cg
    unmonitored, applied[0] = applied[0], 0
    _run(setup, preconditioner=counting, monitor=log.append, **kw)
    assert applied[0] == unmonitored == sum(s.iterations + 1 for s in log)


def test_tolerance_and_maxiter(setup):
    counts = []
    for tol in (1e-2, 1e-5, 1e-8):
        log = []
        _run(setup, solver="cg", tol=tol, atol=0., monitor=log.append)
        counts.append(sum(s.iterations for s in log))
    assert counts[0] < counts[1] < counts[2]
    log = []
    _run(setup, solver="cg", tol=1e-12, atol=0., maxiter=3, monitor=log.append)
    assert all(s.iterations == 3 and not s.converged for s in log)


def test_traced_tolerance_compiles_once(setup):
    """The tolerance may change between optimization steps of one jitted function."""
    problem, bc, rho, params, u0 = setup
    log = []

    @jax.jit
    def step(r, tol):
        solver = fe.create_solver(
            problem, bc, linear=True, preconditioner=fe.jacobi(), traced_params=params(rho),
            solver_options=fe.KrylovSolverOptions(solver="cg", tol=tol, atol=0., monitor=log.append))
        return jax.grad(lambda r: np.sum(solver(params(r), u0).dofs ** 2))(r)

    for tol in (1e-2, 1e-8):
        jax.block_until_ready(step(rho, tol))
        jax.effects_barrier()
    assert step._cache_size() == 1
    forward = [s.iterations for s in log if s.label == "forward"]
    assert len(forward) == 2 and forward[0] < forward[1]


def test_newton_reports_every_linear_solve(setup):
    log = []
    _run(setup, linear=False, solver="cg", tol=1e-8, atol=0., monitor=log.append)
    labels = [s.label for s in log]
    assert labels.count("forward") >= 1 and labels.count("adjoint") == 1
