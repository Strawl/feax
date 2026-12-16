"""cuDSS multi-GPU factorizations (``CUDSSOptions.devices``) through the
spineax shim.

Needs a GPU and spineax; the multi-GPU cases need >= 2 GPUs and a spineax
with multi-GPU support (cuDSS MG), and skip otherwise.
"""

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
    from feax.solvers import _cudss_compat
except ImportError:                                   # spineax not installed
    _cudss_compat = None

pytestmark = pytest.mark.skipif(_ngpu() == 0 or _cudss_compat is None,
                                reason="needs a GPU and spineax")
needs_mg = pytest.mark.skipif(
    _ngpu() < 2 or _cudss_compat is None or not _cudss_compat.has_multi_gpu(),
    reason="needs >= 2 GPUs and a spineax with multi-GPU support")


def _two_gpus():
    return tuple(g.local_hardware_id for g in jax.devices("gpu")[:2])


def _solve(cudss_options):
    class LinearElasticity(fe.Problem):
        def get_tensor_map(self):
            def stress(u_grad, E):
                nu = 0.3
                mu = E / (2. * (1. + nu))
                lam = E * nu / ((1. + nu) * (1. - 2. * nu))
                eps = 0.5 * (u_grad + u_grad.T)
                return lam * np.trace(eps) * np.eye(self.dim) + 2. * mu * eps
            return stress

        def get_surface_maps(self):
            return [lambda u, x, t: np.array([0., 0., t])]

    mesh = fe.mesh.box_mesh((4., 1., 1.), mesh_size=0.25)
    problem = LinearElasticity(mesh, vec=3, dim=3, ele_type="HEX8",
                               location_fns=[lambda p: np.isclose(p[0], 4., 1e-5)])
    bc = fe.DirichletBCConfig([fe.DirichletBCSpec(
        location=lambda p: np.isclose(p[0], 0., 1e-5), component="all", value=0.)]
    ).create_bc(problem)
    E = fe.TracedParams.create_node_var(problem, 70e3)
    tp = fe.TracedParams(volume_vars=(E,), surface_vars=[(
        fe.TracedParams.create_uniform_surface_var(problem, 1e-3),)])
    ts = fe.TracedStructure.from_problem(problem)
    opts = fe.DirectSolverOptions(solver="cudss", reuse_factorization=True,
                                  cudss_options=cudss_options)
    solver = fe.create_solver(problem, bc, solver_options=opts, linear=True,
                              traced_params=tp, traced_structure=ts,
                              return_solution=False)
    initial = fe.zero_like_initial_guess(problem, bc)
    u = jax.jit(lambda t, s: solver(t, initial, traced_structure=s))(tp, ts)
    return onp.asarray(u)


@needs_mg
@pytest.mark.parametrize("matrix_type", ["SPD", "GENERAL"])
def test_multi_gpu_matches_single_gpu(matrix_type):
    """SPD reuses the factorization (custom factor path), GENERAL goes through
    CuDSSSolver: both must pass ``devices`` on."""
    ref = _solve(fe.CUDSSOptions(matrix_type=matrix_type))
    u = _solve(fe.CUDSSOptions(matrix_type=matrix_type,
                               devices=_two_gpus()))
    assert onp.abs(ref).max() > 0
    onp.testing.assert_allclose(u, ref, rtol=1e-9, atol=1e-14)


@needs_mg
def test_devices_reach_spineax():
    """The token records the GPUs, so ``devices`` is not dropped."""
    values = np.array([4., 1., 3., 2.])
    offsets, columns = np.array([0, 2, 3, 4]), np.array([0, 1, 1, 2])
    token = _cudss_compat.factorize(values, offsets, columns,
                                    devices=_two_gpus())
    assert token.devices == _two_gpus()
    assert _cudss_compat.factorize(values, offsets, columns).devices == ()


def test_gpu_keyword_follows_the_spineax_version(monkeypatch):
    monkeypatch.setattr(_cudss_compat, "_HAS_MG", True)
    assert _cudss_compat._gpu_kwargs(0, (0, 1)) == {"devices": (0, 1)}
    monkeypatch.setattr(_cudss_compat, "_HAS_MG", False)
    assert _cudss_compat._gpu_kwargs(1, None) == {"device_id": 1}
    with pytest.raises(NotImplementedError):
        _cudss_compat._gpu_kwargs(0, (0, 1))
