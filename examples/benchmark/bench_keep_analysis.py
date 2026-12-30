"""Optimization steps (compliance and its gradient) with cuDSS, repeating the
symbolic analysis on every solve and keeping it (``solver(..., factor=)``).

    python bench_keep_analysis.py --dofs 100000 1000000 --gpus 1 4
"""
import argparse
import os
import time

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as np  # noqa: E402

import feax as fe  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dofs", type=int, nargs="+", default=[100_000])
ap.add_argument("--gpus", type=int, nargs="+", default=[1])
ap.add_argument("--steps", type=int, default=5)
ap.add_argument("--modes", nargs="+", default=["repeat", "keep"])
args = ap.parse_args()


class Elasticity(fe.Problem):
    def get_tensor_map(self):
        def stress(u_grad, rho):
            E, nu = 1e-6 + (1. - 1e-6) * rho ** 3, 0.3
            mu, lam = E / (2. * (1. + nu)), E * nu / ((1. + nu) * (1. - 2. * nu))
            eps = 0.5 * (u_grad + u_grad.T)
            return lam * np.trace(eps) * np.eye(3) + 2. * mu * eps
        return stress

    def get_surface_maps(self):
        return [lambda u, x, t: np.array([0., 0., t])]


for dofs in args.dofs:
    m = max(2, round((dofs / 6) ** (1 / 3)) - 1)              # a 2m x m x m box
    mesh = fe.mesh.box_mesh((2. * m, m, m), mesh_size=1.)
    problem = Elasticity(mesh, vec=3, dim=3, ele_type="HEX8",
                         location_fns=[lambda p: np.isclose(p[0], 2. * m)])
    bc = fe.DirichletBCConfig([fe.DirichletBCSpec(
        location=lambda p: np.isclose(p[0], 0.), component="all", value=0.)]).create_bc(problem)
    load = [(fe.TracedParams.create_uniform_surface_var(problem, 1e-2),)]
    rho = fe.TracedParams.create_node_var(problem, 0.5)
    params = lambda r: fe.TracedParams(volume_vars=(r,), surface_vars=load)
    ts = fe.TracedStructure.from_problem(problem)
    designs = [rho * (0.4 + 1.2 * jax.random.uniform(k, rho.shape))
               for k in jax.random.split(jax.random.PRNGKey(0), args.steps + 1)]
    for gpus in args.gpus:
        opts = fe.DirectSolverOptions(
            solver="cudss", reuse_factorization=True, prewarm=False,
            cudss_options=fe.CUDSSOptions(matrix_type="SPD",
                                          devices=None if gpus == 1 else tuple(range(gpus))))
        solver = fe.create_solver(problem, bc, solver_options=opts, linear=True,
                                  traced_params=params(rho), traced_structure=ts)

        @jax.jit
        def repeat(r, factor, ts):
            f = lambda r: np.sum(solver(params(r), traced_structure=ts).dofs ** 2)
            j, g = jax.value_and_grad(f)(r)
            return (j, factor), g

        @jax.jit
        def keep(r, factor, ts):
            def f(r):
                sol, new = solver(params(r), traced_structure=ts, factor=factor)
                return np.sum(sol.dofs ** 2), new
            return jax.value_and_grad(f, has_aux=True)(r)

        for mode in args.modes:
            step, factor, setup = repeat if mode == "repeat" else keep, None, 0.
            if mode == "keep":
                t = time.perf_counter()
                factor = jax.block_until_ready(solver.factor(params(rho), traced_structure=ts))
                setup = time.perf_counter() - t
            times, js = [], []
            for r in designs:                                 # the first step compiles
                t = time.perf_counter()
                (j, factor), g = jax.block_until_ready(step(r, factor, ts))
                times.append(time.perf_counter() - t)
                js.append(float(j))
            med = sorted(times[1:])[len(times[1:]) // 2]
            print(f"dofs={rho.size * 3} gpus={gpus} {mode:6s} setup={setup:.2f}s "
                  f"first={times[0]:.2f}s step(median)={med:.3f}s min={min(times[1:]):.3f}s "
                  f"J_last={js[-1]:.12e}", flush=True)
            del factor
