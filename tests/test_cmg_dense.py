"""Tests for feax.experimental.cmg_dense: the solution, the sensitivities and the
springs against a sparse direct solve of the feax-assembled operator, the start
from a given displacement, and the split over several devices.

The several-device cases need as many devices; on the CPU:
XLA_FLAGS=--xla_force_host_platform_device_count=4"""

import jax
import jax.numpy as jnp
import numpy as onp
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

import feax as fe
from feax.assembler import get_jacobian
from feax.experimental.cmg_dense import DenseCMG

NX, NY, NZ = 16, 8, 8
SHAPE = (NX + 1, NY + 1, NZ + 1, 3)


class SimpElasticity(fe.Problem):
    def get_tensor_map(self):
        def stress(u_grad, rho):
            E = 1e-3 + rho ** 3 * (1 - 1e-3)
            lam, mu = E * 0.3 / (1.3 * 0.4), E / 2.6
            eps = 0.5 * (u_grad + u_grad.T)
            return lam * jnp.trace(eps) * jnp.eye(3) + 2 * mu * eps
        return stress


def fixed_pred(i, j, k, nx, ny, nz):
    """Clamped at x=0, symmetry at y=ny (only the y component is held)."""
    clamp = i == 0
    return onp.stack([clamp, clamp | (j == ny), clamp], axis=-1)


@pytest.fixture(scope="module")
def case():
    grid = fe.StructuredGrid((NX, NY, NZ))
    rng = onp.random.default_rng(0)
    rho = rng.uniform(0.1, 1.0, (NX, NY, NZ))
    b = onp.zeros(SHAPE); b[NX, :, 0, 2] = -1.0
    l = onp.zeros(SHAPE); l[NX // 2, 2, :, 0] = 1.0        # on the plane two slabs share
    spring = onp.zeros(SHAPE); spring[NX, :3, :3, 0] = 0.2; spring[NX // 2, 1, 1, 2] = 0.3
    return dict(grid=grid, rho=rho, b=b, l=l, spring=spring)


def reference(case, rho, rhs, spring=None):
    problem = SimpElasticity(case["grid"].to_mesh(), vec=3, dim=3, ele_type="HEX8")
    tp = fe.TracedParams(volume_vars=(jnp.asarray(rho).reshape(-1),))
    u0 = problem.unflatten_fn_sol_list(jnp.zeros(problem.num_total_dofs_all_vars))
    J = get_jacobian(problem, u0, tp)
    K = sp.csr_matrix((onp.asarray(J.data), onp.asarray(J.indices), onp.asarray(J.indptr)), shape=J.shape)
    if spring is not None:
        K = K + sp.diags(spring.reshape(-1))
    i, j, k = onp.meshgrid(onp.arange(NX + 1), onp.arange(NY + 1), onp.arange(NZ + 1), indexing="ij")
    free = ~fixed_pred(i.ravel(), j.ravel(), k.ravel(), NX, NY, NZ).reshape(-1)
    u = onp.zeros(free.size)
    u[free] = spla.spsolve(K[free][:, free].tocsc(), rhs.reshape(-1)[free])
    return u.reshape(SHAPE)


def make(case, P=1, spring=None, **kw):
    if len(jax.devices()) < P:
        pytest.skip(f"needs {P} devices")
    cmg = DenseCMG(case["grid"], fixed_pred, n_slabs=P, n_levels=2, Emin=1e-3, cg_tol=1e-11,
                   spring=spring, **kw)
    return cmg, cmg.create_solver(), cmg.split_cells(jnp.ones((NX, NY, NZ), bool))


@pytest.mark.parametrize("P", [1, 2, 4])
@pytest.mark.parametrize("with_spring", [False, True])
def test_solution_matches_direct_solve(case, P, with_spring):
    spring = case["spring"] if with_spring else None
    cmg, solve, mask = make(case, P, spring)
    out = solve(cmg.split_cells(case["rho"]), mask, cmg.split_nodes(case["b"]))
    u = reference(case, case["rho"], case["b"], spring)
    onp.testing.assert_allclose(cmg.merge_nodes(out["u"]), u, atol=1e-8 * abs(u).max())
    assert out["c"] == pytest.approx(float((case["b"] * u).sum()), rel=1e-8)


@pytest.mark.parametrize("P", [1, 2, 4])
def test_sensitivity_of_a_general_output(case, P):
    """d(l^T u)/drho from two solves, against finite differences of direct solves."""
    cmg, solve, mask = make(case, P, case["spring"])
    rho_s = cmg.split_cells(case["rho"])
    l_s = cmg.split_nodes(case["l"])
    u = solve(rho_s, mask, cmg.split_nodes(case["b"]))["u"]
    w = solve(rho_s, mask, l_s)["u"]
    dc = onp.asarray(cmg.merge_cells(cmg.sensitivity(rho_s, mask, u, w)))
    d = onp.random.default_rng(1).normal(size=dc.shape)
    J = lambda t: (case["l"] * reference(case, case["rho"] + t * d, case["b"], case["spring"])).sum()
    h = 1e-4
    assert (dc * d).sum() == pytest.approx((J(h) - J(-h)) / (2 * h), rel=1e-5)
    assert float(cmg.dot(l_s, u)) == pytest.approx(J(0.0), rel=1e-8)


@pytest.mark.parametrize("P", [1, 2])
def test_slab_in_pieces(case, P, monkeypatch):
    """The products and sensitivities of large slabs, computed in pieces along x."""
    out = []
    for piece in (2**23, 200):
        monkeypatch.setattr("feax.experimental.cmg_dense.PIECE", piece)
        cmg, solve, mask = make(case, P, case["spring"])
        s = solve(cmg.split_cells(case["rho"]), mask, cmg.split_nodes(case["b"]))
        out.append((s["u"], s["dc"], cmg.sensitivity(cmg.split_cells(case["rho"]), mask, s["u"], s["u"])))
    for whole, pieces in zip(*out):
        onp.testing.assert_allclose(pieces, whole, atol=1e-8 * abs(whole).max())


@pytest.mark.parametrize("P", [1, 2])
@pytest.mark.parametrize("cg_norm", ["max", "l2"])
def test_start_from_a_displacement(case, P, cg_norm):
    cmg, solve, mask = make(case, P, cg_norm=cg_norm)
    args = cmg.split_cells(case["rho"]), mask, cmg.split_nodes(case["b"])
    cold = solve(*args)
    assert solve(*args, cold["u"], tol=1e-9)["iterations"] == 0
    first = solve(*args, maxit=3)
    assert first["iterations"] == 3
    rest = solve(*args, first["u"])
    onp.testing.assert_allclose(rest["u"], cold["u"], atol=1e-8 * float(abs(cold["u"]).max()))
    loose = solve(*args, tol=1e-2)
    assert loose["residual"] <= 1e-2 and loose["iterations"] < cold["iterations"]


@pytest.mark.parametrize("P", [1, 2])
def test_coarse_levels(case, P):
    """More levels cost no iterations on a uniform design, and the dense inverse of the
    coarsest level gives the same solution as the PCG on it."""
    cmg, solve, mask = make(case, P, case["spring"])
    args = cmg.split_cells(case["rho"]), mask, cmg.split_nodes(case["b"])
    u = cmg.merge_nodes(solve(*args)["u"])
    pcg, solve_pcg, _ = make(case, P, case["spring"], coarse_dense=0)
    onp.testing.assert_allclose(pcg.merge_nodes(solve_pcg(*args)["u"]), u, atol=1e-8 * abs(u).max())
    counts = []
    for n_levels in (2, 3):
        cmg = DenseCMG(case["grid"], fixed_pred, n_slabs=P, n_levels=n_levels, cg_tol=1e-8)
        half = cmg.split_cells(jnp.full((NX, NY, NZ), 0.5))
        counts.append(cmg.create_solver()(half, *args[1:])["iterations"])
    assert counts[1] <= counts[0] + 1 and counts[0] <= 10


def test_loose_piece_of_the_band(case):
    """An unloaded piece without support makes the coarsest matrix singular."""
    band = onp.ones((NX, NY, NZ), bool); band[8:12] = False
    b = onp.zeros(SHAPE); b[4, :, 0, 2] = -1.0
    results = []
    for coarse_dense in (5000, 0):
        cmg = DenseCMG(case["grid"], fixed_pred, n_levels=3, coarse_dense=coarse_dense)
        out = cmg.create_solver()(cmg.split_cells(jnp.asarray(case["rho"])), cmg.split_cells(band),
                                  cmg.split_nodes(b))
        assert out["residual"] <= 1e-8
        results.append(out["c"])
    assert results[0] == pytest.approx(results[1], rel=1e-7)


def test_wrong_arguments(case):
    with pytest.raises(ValueError, match="spring must be"):
        DenseCMG(case["grid"], fixed_pred, n_levels=2, spring=onp.zeros(3))
    with pytest.raises(ValueError, match="cg_norm"):
        DenseCMG(case["grid"], fixed_pred, n_levels=2, cg_norm="l1")
