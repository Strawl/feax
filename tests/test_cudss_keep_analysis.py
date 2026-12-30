"""``Solver.factor`` / ``solver(..., factor=)``: optimization steps that keep
the cuDSS analysis give the solutions and gradients of ordinary solves."""

import jax
import jax.numpy as np
import numpy as onp
import pytest

import feax as fe


def _ngpu():
    try:
        return len(jax.devices("gpu"))
    except RuntimeError:
        return 0


try:
    from feax_cudss import cudss
except Exception:                                     # not installed, or no GPU
    cudss = None

needs_cudss = pytest.mark.skipif(cudss is None or _ngpu() < 1, reason="needs a GPU and feax-cudss")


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


def _setup(size=(8., 4., 4.)):
    mesh = fe.mesh.box_mesh(size, mesh_size=1.)
    problem = Elasticity(mesh, vec=3, dim=3, ele_type="HEX8",
                         location_fns=[lambda p: np.isclose(p[0], size[0])])
    bc = fe.DirichletBCConfig([fe.DirichletBCSpec(
        location=lambda p: np.isclose(p[0], 0.), component="all", value=0.)]).create_bc(problem)
    load = [(fe.TracedParams.create_uniform_surface_var(problem, 1e-2),)]
    rho = fe.TracedParams.create_node_var(problem, 0.5)
    return problem, bc, rho, lambda r: fe.TracedParams(volume_vars=(r,), surface_vars=load)


def _solver(problem, bc, tp, ts, **cudss_options):
    opts = fe.DirectSolverOptions(solver="cudss", reuse_factorization=True,
                                  cudss_options=fe.CUDSSOptions(**cudss_options))
    return fe.create_solver(problem, bc, solver_options=opts, linear=True,
                            traced_params=tp, traced_structure=ts)


@needs_cudss
@pytest.mark.parametrize("matrix_type", ["SPD", "SYMMETRIC"])
@pytest.mark.parametrize("devices", [None, (0, 1)])
def test_steps_keep_the_analysis(matrix_type, devices):
    if devices is not None and _ngpu() < 2:
        pytest.skip("needs 2 GPUs")
    problem, bc, rho, params = _setup()
    ts = fe.TracedStructure.from_problem(problem)
    solver = _solver(problem, bc, params(rho), ts, matrix_type=matrix_type, devices=devices)

    @jax.jit
    def plain(r):
        return jax.value_and_grad(
            lambda r: np.sum(solver(params(r), traced_structure=ts).dofs ** 2))(r)

    @jax.jit
    def step(r, factor):
        def loss(r):
            sol, new = solver(params(r), traced_structure=ts, factor=factor)
            return np.sum(sol.dofs ** 2), new
        return jax.value_and_grad(loss, has_aux=True)(r)

    keys = jax.random.split(jax.random.PRNGKey(0), 4)
    designs = [rho * (0.4 + 1.2 * jax.random.uniform(k, rho.shape)) for k in keys]
    refs = [jax.block_until_ready(plain(r)) for r in designs]

    first = factor = jax.block_until_ready(solver.factor(params(rho), traced_structure=ts))
    rebuilds = cudss.rebuild_count()
    for r, (j0, g0) in zip(designs, refs):
        (j, factor), g = jax.block_until_ready(step(r, factor))
        onp.testing.assert_allclose(j, j0, rtol=1e-9)
        onp.testing.assert_allclose(g, g0, rtol=1e-8, atol=1e-12 * onp.abs(g0).max())
    assert cudss.rebuild_count() == rebuilds           # no second analysis
    assert step._cache_size() == 1                     # one compilation

    (j, _), _ = step(designs[0], first)                # a used token: rebuilt, still right
    onp.testing.assert_allclose(j, refs[0][0], rtol=1e-9)


@needs_cudss
@pytest.mark.parametrize("matrix_type", ["SPD", "SYMMETRIC"])
def test_factor_of_another_mesh_is_an_error(matrix_type):
    """Two boxes with the same matrix size and number of nonzeros."""
    solvers = []
    for size in ((3., 2., 2.), (2., 3., 2.)):
        problem, bc, rho, params = _setup(size)
        ts = fe.TracedStructure.from_problem(problem)
        solvers.append((_solver(problem, bc, params(rho), ts, matrix_type=matrix_type),
                        params(rho), ts))
    (a, tp_a, ts_a), (b, tp_b, ts_b) = solvers
    right = b(tp_b, traced_structure=ts_b).dofs
    other = a.factor(tp_a, traced_structure=ts_a)
    assert other.nnz == b.factor(tp_b, traced_structure=ts_b).nnz
    other = jax.block_until_ready(a.factor(tp_a, traced_structure=ts_a))   # in the cache again
    with pytest.raises(Exception, match="fingerprint mismatch"):
        jax.block_until_ready(b(tp_b, traced_structure=ts_b, factor=other)[0].dofs)
    # the solver still works, with its own factor
    sol, _ = b(tp_b, traced_structure=ts_b, factor=b.factor(tp_b, traced_structure=ts_b))
    onp.testing.assert_allclose(sol.dofs, right, rtol=1e-9, atol=1e-12 * onp.abs(right).max())


def test_factor_needs_a_reusable_factorization():
    if jax.default_backend() != "cpu":
        pytest.skip("host solver")
    problem, bc, rho, params = _setup()
    solver = fe.create_solver(problem, bc, solver_options=fe.DirectSolverOptions(solver="spsolve"),
                              linear=True, traced_params=params(rho))
    with pytest.raises(ValueError, match="reuse_factorization"):
        solver.factor(params(rho))
