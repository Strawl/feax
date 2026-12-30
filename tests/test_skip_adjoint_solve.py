"""``create_solver(skip_adjoint_solve=True)``: the compliance gradient without a
backward solve, and an error wherever that gradient would be wrong."""

import jax
import jax.numpy as np
import numpy as onp
import pytest

import feax as fe
from feax.assembler import create_res_bc_parametric

CG = fe.KrylovSolverOptions(solver="cg", tol=1e-11, atol=0.)


class Elasticity(fe.Problem):
    """SIMP elasticity with a tip traction and a design-dependent body force."""
    skew = 0.       # > 0 makes the stiffness matrix non-symmetric

    def get_tensor_map(self):
        def stress(u_grad, rho):
            E, nu = 1e-3 + (1. - 1e-3) * rho ** 3, 0.3
            mu, lam = E / (2. * (1. + nu)), E * nu / ((1. + nu) * (1. - 2. * nu))
            eps = 0.5 * (u_grad + u_grad.T)
            out = lam * np.trace(eps) * np.eye(3) + 2. * mu * eps
            return out.at[0, 0].add(self.skew * E * u_grad[1, 1])
        return stress

    def get_mass_map(self):
        return lambda u, x, rho: np.array([0., 0., -1e-3 * rho])

    def get_surface_maps(self):
        return [lambda u, x, t: np.array([0., 0., t])]


class Skew(Elasticity):
    skew = 0.2


class SoftSkew(fe.Problem):
    """Non-symmetric only where rho = 0, a region 1e6 times softer than the rest."""

    def get_tensor_map(self):
        def stress(u_grad, rho):
            E = 1e-6 + rho ** 3
            return (E * 0.5 * (u_grad + u_grad.T)).at[0, 0].add(0.2 * E * (rho < 1e-3) * u_grad[1, 1])
        return stress

    get_surface_maps = Elasticity.get_surface_maps


class Setup:
    def __init__(self, cls=Elasticity, support=0.):
        mesh = fe.mesh.box_mesh((6., 3., 3.), mesh_size=1.)
        self.problem = cls(mesh, vec=3, dim=3, ele_type="HEX8",
                           location_fns=[lambda p: np.isclose(p[0], 6.)])
        self.bc = fe.DirichletBCConfig([fe.DirichletBCSpec(
            location=lambda p: np.isclose(p[0], 0.), component="all", value=support)]).create_bc(self.problem)
        self.residual = create_res_bc_parametric(self.problem)
        self.rho = 0.2 + 0.6 * jax.random.uniform(jax.random.PRNGKey(0), (mesh.points.shape[0],))

    def params(self, rho, traction=1e-2):
        surface = fe.TracedParams.create_uniform_surface_var(self.problem, 1.) * traction
        return fe.TracedParams(volume_vars=(rho,), surface_vars=[(surface,)])

    def solver(self, skip=True, options=CG, **kw):
        if isinstance(options, fe.KrylovSolverOptions):
            kw.setdefault("preconditioner", fe.jacobi())
        return fe.create_solver(self.problem, self.bc, solver_options=options, linear=True,
                                traced_params=self.params(self.rho), skip_adjoint_solve=skip, **kw)

    def load(self, tp):
        bc = self.bc.replace_vals(0. * self.bc.bc_vals)
        return -self.residual(np.zeros(self.problem.num_total_dofs_all_vars), tp, bc, None)

    def compliance(self, solver, traction=1e-2, scale=1.):
        def f(rho):
            tp = self.params(rho, traction)
            return scale * np.vdot(self.load(tp), solver(tp).dofs)
        return f


@pytest.fixture(scope="module")
def setup():
    return Setup()


def _close(a, b, rtol=1e-7):
    onp.testing.assert_allclose(a, b, rtol=rtol, atol=rtol * onp.abs(onp.asarray(b)).max())


@pytest.mark.parametrize("options", [CG, fe.DirectSolverOptions()], ids=["cg", "direct"])
def test_gradient(setup, options):
    """Equal to the solved adjoint and to finite differences."""
    f = jax.jit(setup.compliance(setup.solver(options=options), scale=-3.))
    g = jax.jit(jax.grad(f))(setup.rho)
    _close(g, jax.jit(jax.grad(setup.compliance(setup.solver(False, options), scale=-3.)))(setup.rho))
    d = jax.random.normal(jax.random.PRNGKey(1), setup.rho.shape)
    fd = (f(setup.rho + 1e-5 * d) - f(setup.rho - 1e-5 * d)) / 2e-5
    onp.testing.assert_allclose(np.vdot(g, d), fd, rtol=1e-6)


def test_gradient_of_support_values_and_vmap(setup):
    tp = setup.params(setup.rho)
    by_support = [jax.grad(lambda b: np.vdot(setup.load(tp), s(tp, bc=setup.bc.replace_vals(b)).dofs))(
        setup.bc.bc_vals) for s in (setup.solver(), setup.solver(False))]
    _close(*by_support)
    by_case = [jax.vmap(lambda t: jax.grad(setup.compliance(s, traction=t))(setup.rho))(np.array([1e-2, -3e-2]))
               for s in (setup.solver(), setup.solver(False))]
    _close(*by_case)


@pytest.mark.parametrize("skip, labels", [(True, ["forward"]), (False, ["adjoint", "forward"])])
def test_number_of_solves(setup, skip, labels):
    log = []
    options = fe.KrylovSolverOptions(solver="cg", tol=1e-6, monitor=log.append)
    jax.block_until_ready(jax.jit(jax.grad(setup.compliance(setup.solver(skip, options))))(setup.rho))
    jax.effects_barrier()
    assert sorted(s.label for s in log) == labels


def test_rough_solve_is_accepted(setup):
    """After one CG iteration the gradient is that of -u'K(rho)u + 2 f(rho)'u at that u."""
    solver = setup.solver(options=fe.KrylovSolverOptions(solver="cg", tol=0., atol=0., maxiter=1))
    u = solver(setup.params(setup.rho)).dofs
    want = jax.grad(lambda r: np.vdot(u, setup.load(setup.params(r)))
                    - np.vdot(u, setup.residual(u, setup.params(r), setup.bc, None)))(setup.rho)
    _close(jax.grad(setup.compliance(solver))(setup.rho), want)


@pytest.mark.parametrize("case", ["displacement", "sum of squares", "prescribed displacement",
                                  "non-symmetric matrix", "non-symmetric soft region", "one case of a batch"])
def test_wrong_gradients_are_errors(setup, case):
    options = CG
    if case == "prescribed displacement":
        setup = Setup(support=0.1)
    if case.startswith("non-symmetric"):
        setup = Setup(SoftSkew if "soft" in case else Skew)
        setup.rho = setup.rho * (setup.problem.mesh[0].points[:, 2] < 1.5) if "soft" in case else setup.rho
        options = fe.KrylovSolverOptions(solver="gmres", tol=1e-10, restart=50)
    solver = setup.solver(options=options)
    grad = jax.grad(setup.compliance(solver))
    if case == "displacement":
        grad = jax.grad(lambda r: solver(setup.params(r)).dofs[-1])
    if case == "sum of squares":
        grad = jax.grad(lambda r: np.sum(solver(setup.params(r)).dofs ** 2))
    if case == "one case of a batch":
        load = setup.load(setup.params(setup.rho))
        grad = lambda rho: jax.vmap(lambda w: jax.grad(lambda r: np.vdot(
            load.at[-1].multiply(w), solver(setup.params(r)).dofs))(rho))(np.array([1., 2.]))
    with pytest.raises(Exception, match="wrong gradient"):
        jax.block_until_ready(jax.jit(grad)(setup.rho))


def test_invalid_combinations(setup):
    with pytest.raises(ValueError, match="needs linear=True"):
        fe.create_solver(setup.problem, setup.bc, CG, skip_adjoint_solve=True)
    with pytest.raises(ValueError, match="adjoint_solver_options"):
        setup.solver(adjoint_solver_options=CG)
    with pytest.raises(NotImplementedError, match="skip_adjoint_solve"):
        fe.vmap(setup.solver(), in_axes=0)
