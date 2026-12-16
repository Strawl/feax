"""Multi-GPU cuDSS benchmark: the linear-elasticity cantilever of
``bench_linear_elasticity.py`` (same fixed geometry, mesh refined to a target
DOF count), solved with the direct (cuDSS) solver across the GPUs of one node.

Modes
-----
* ``single``  ``jax.jit`` of one solve on one GPU (the reference; runs with
              any spineax).
* ``mg``      the same solve with ONE factorization split over ``--gpus k``
              GPUs (cuDSS multi-GPU mode, ``CUDSSOptions(devices=(0, ..., k-1))``).
              Needs a spineax with multi-GPU support. Larger problems fit,
              since the factors are spread over k GPUs' memory.
* ``grad-mg`` ``jit(value_and_grad)`` of ½‖u‖² w.r.t. the nodal Young's
              modulus on ``k`` GPUs: forward + adjoint solve, the
              adjoint reusing the forward factors (``reuse_factorization``).

Every row records the compile time (trace + XLA compile, ahead of time, no
execution), the timed mean/min over ``--repeats`` runs, and the GPU memory in
use on each GPU right after the last run (``nvidia-smi``; cuDSS allocates
outside XLA's pool, so XLA's own statistics would miss the factors, and the
factors stay resident in spineax's cache, so this is the factor memory plus
XLA buffers), and ``rel_diff``, the relative difference to the single-GPU
solution saved in ``--ref-dir`` by the first run of a size (``single``, or
the first ``mg`` run when one GPU runs out of memory). Rows are appended
to a CSV.

Run (4-GPU node):
    python bench_multigpu.py --dofs 500000 1000000 --modes single mg --gpus 2 4
"""
import argparse
import csv
import os
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from time import perf_counter


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--dofs", type=int, nargs="+", default=[200_000, 500_000])
    p.add_argument("--dims", type=float, nargs=3, default=[8.0, 2.0, 2.0])
    p.add_argument("--modes", nargs="+", default=["single", "mg"],
                   choices=["single", "mg", "grad-mg"])
    p.add_argument("--gpus", type=int, nargs="+", default=[2, 4],
                   help="GPU counts for mg / grad-mg.")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--matrix-type", default="SPD", choices=["SPD", "SYMMETRIC"])
    p.add_argument("--output", default="bench_multigpu.csv")
    p.add_argument("--ref-dir", default=None,
                   help="Directory for the single-GPU solutions: 'single' saves "
                        "ref_<dof>.npy there, the other modes compare against it "
                        "(so modes may run in separate processes).")
    p.add_argument("--tag", default="")
    p.add_argument("--no-x64", dest="x64", action="store_false", default=True)
    return p.parse_args(argv)


def resolution_for_dof(target, dims):
    """``(nx, ny, nz, dof)`` of the ~cubic HEX8 mesh closest to ``target`` DOF."""
    lx, ly, lz = dims

    def dof_of(nx):
        s = nx / lx
        ny, nz = max(1, round(ly * s)), max(1, round(lz * s))
        return 3 * (nx + 1) * (ny + 1) * (nz + 1), ny, nz

    best = min(range(2, 2000), key=lambda n: abs(dof_of(n)[0] - target))
    dof, ny, nz = dof_of(best)
    return best, ny, nz, dof


def gpu_mem_used_mib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL)
        return [int(x) for x in out.split()]
    except Exception:
        return []


COLUMNS = ["timestamp", "tag", "spineax", "cudss", "dtype", "mode", "gpus", "dof",
           "nx", "ny", "nz", "compile_s", "mean_s", "min_s", "std_s",
           "rel_diff", "gpu_mem_mib", "note"]


def main(argv=None):
    args = parse_args(argv)
    os.environ["FEAX_X64"] = "1" if args.x64 else "0"
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

    import jax
    import jax.numpy as jnp
    import numpy as np
    from importlib.metadata import version
    import feax as fe
    from feax.solvers import _cudss_compat

    def pkg(name):
        try:
            return version(name)
        except Exception:
            return "?"

    meta = dict(tag=args.tag, spineax=pkg("spineax"), cudss=pkg("nvidia-cudss-cu13"),
                dtype="float64" if args.x64 else "float32")
    gpus = jax.devices("gpu")
    print(f"jax {jax.__version__}  {len(gpus)} GPU(s): {gpus[0].device_kind}  "
          f"spineax {meta['spineax']}  cuDSS {meta['cudss']}  "
          f"multi-GPU support: {_cudss_compat.has_multi_gpu()}")

    def write(row):
        row = {**meta, "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               **row}
        new = not os.path.exists(args.output) or os.path.getsize(args.output) == 0
        with open(args.output, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in COLUMNS})
        t = row.get("mean_s", float("nan"))
        print(f"  {row['mode']:8s} gpus={row['gpus']} dof={row['dof']:>9,} "
              f"compile={row.get('compile_s', float('nan')):7.2f}s mean={t:8.4f}s "
              f"min={row.get('min_s', float('nan')):8.4f}s  res={row.get('rel_diff', '')}"
              f"  mem={row.get('gpu_mem_mib', '')}  {row.get('note', '')}")

    nu = 0.3

    class LinearElasticity(fe.Problem):
        def get_tensor_map(self):
            def stress(u_grad, E):
                mu = E / (2. * (1. + nu))
                lam = E * nu / ((1. + nu) * (1. - 2. * nu))
                eps = 0.5 * (u_grad + u_grad.T)
                return lam * jnp.trace(eps) * jnp.eye(self.dim) + 2. * mu * eps
            return stress

        def get_surface_maps(self):
            return [lambda u, x, t: jnp.array([0., 0., t])]

    def build(nx, ny, nz, cudss_kw):
        lx, ly, lz = args.dims
        h = (lx / nx, ly / ny, lz / nz)
        mesh = fe.StructuredGrid((nx, ny, nz), spacing=h).to_mesh()
        problem = LinearElasticity(
            mesh, vec=3, dim=3, ele_type="HEX8",
            location_fns=[lambda p: jnp.isclose(p[0], lx, 1e-5 + 0.5 * h[0])])
        bc = fe.DirichletBCConfig([fe.DirichletBCSpec(
            location=lambda p: jnp.isclose(p[0], 0., 1e-5), component="all", value=0.)]
        ).create_bc(problem)
        E = fe.TracedParams.create_node_var(problem, 70e3)
        surf = [(fe.TracedParams.create_uniform_surface_var(problem, 1e-3),)]
        tp = fe.TracedParams(volume_vars=(E,), surface_vars=surf)
        ts = fe.TracedStructure.from_problem(problem)
        opts = fe.DirectSolverOptions(
            solver="cudss", reuse_factorization=True,
            cudss_options=fe.CUDSSOptions(matrix_type=args.matrix_type, **cudss_kw))
        solver = fe.create_solver(problem, bc, solver_options=opts, linear=True,
                                  traced_params=tp, traced_structure=ts,
                                  return_solution=False)
        initial = fe.zero_like_initial_guess(problem, bc)
        return solver, E, surf, ts, initial

    def timed(run):
        for _ in range(args.warmup):
            jax.block_until_ready(run())
        ts_ = []
        for _ in range(args.repeats):
            t0 = perf_counter()
            out = jax.block_until_ready(run())
            ts_.append(perf_counter() - t0)
        return out, ts_

    def stats(ts_):
        m = statistics.mean(ts_)
        return dict(mean_s=m, min_s=min(ts_),
                    std_s=statistics.stdev(ts_) if len(ts_) > 1 else 0.0)

    def aot(f, *a):
        t0 = perf_counter()
        c = jax.jit(f).lower(*a).compile()
        return perf_counter() - t0, c

    for target in args.dofs:
        nx, ny, nz, dof = resolution_for_dof(target, args.dims)
        geo = dict(dof=dof, nx=nx, ny=ny, nz=nz)
        print(f"target {target:,} -> {nx}x{ny}x{nz}  dof {dof:,}")
        ref_path = args.ref_dir and os.path.join(args.ref_dir, f"ref_{dof}.npy")

        def load_ref():
            return np.load(ref_path) if ref_path and os.path.exists(ref_path) else None

        def rel_diff(u):
            ref = load_ref()
            if ref is None:
                return ""
            u = np.asarray(u).reshape(ref.shape)
            return float(np.linalg.norm(u - ref) / np.linalg.norm(ref))

        runs = []
        if "single" in args.modes:
            runs.append(("single", 1))
        for mode in ("mg", "grad-mg"):
            if mode in args.modes:
                runs += [(mode, k) for k in args.gpus]
        for mode, k in runs:
            try:
                kw = {} if mode == "single" else {"devices": tuple(g.local_hardware_id for g in gpus[:k])}
                solver, E, surf, ts, initial = build(nx, ny, nz, kw)

                def solve(E_field, s):
                    tpi = fe.TracedParams(volume_vars=(E_field,), surface_vars=surf)
                    return solver(tpi, initial, traced_structure=s)

                if mode == "grad-mg":
                    f = jax.value_and_grad(lambda e, s: 0.5 * jnp.sum(solve(e, s) ** 2))
                else:
                    f = solve
                c_s, run = aot(f, E, ts)
                out, t = timed(lambda: run(E, ts))
                rel, note = "", ""
                if mode == "mg":
                    rel = rel_diff(out)
                # the first solution of a size becomes its reference (the
                # single-GPU one when it fits, else the first mg run)
                if mode != "grad-mg" and ref_path and load_ref() is None:
                    os.makedirs(args.ref_dir, exist_ok=True)
                    np.save(ref_path, np.asarray(out))
                    note = "reference solution"
                write(dict(mode=mode, gpus=k, compile_s=c_s, **stats(t), **geo,
                           rel_diff=rel, gpu_mem_mib=str(gpu_mem_used_mib()), note=note))
                del run, solver
            except Exception as e:
                write(dict(mode=mode, gpus=k, **geo,
                           note=f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"))
            jax.clear_caches()

        print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
