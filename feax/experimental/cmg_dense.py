"""
feax.experimental.cmg_dense — the narrow-band multigrid of :mod:`cmg` on dense
box arrays, without index arrays.
======================================================================

``NarrowBandCMG`` numbers the band compactly and reaches a cell's nodes through
an index table (``edof``, 8 nodes per cell on every level, plus the transfer
tables). On a GPU those indirect reads dominate the cost of a matvec, and the
tables dominate the memory. ``DenseCMG`` keeps the same solver -- the same
operator, the same level hierarchy, the same transfers, the same Chebyshev
smoother -- but stores every field as a dense array over the bounding box:

- a nodal field is ``(nx+1, ny+1, nz+1, vec)``, a cell field ``(nx, ny, nz)``;
- the 8 corners of every cell are 8 shifted slices of the nodal array;
- restriction / prolongation are strided slices (trilinear, coarse node
  ``(I, J, K)`` = fine node ``(2I, 2J, 2K)``);
- the band is a boolean cell mask: cells outside it have no stiffness, nodes
  outside it are held (like Dirichlet nodes), so the linear system is the band
  system exactly.

Nothing depends on the shape of the band, so a moving band needs no rebuild and
no recompilation: ``solve(rho, mask, b)`` is one compiled program per grid.

The memory follows the box, not the band: it pays when the band fills a fair
share of the box (tens of percent), and loses for a thin shell in a large box,
where ``NarrowBandCMG`` / ``SlabCMG`` remain the tool.

Several devices: the box is cut into ``n_slabs`` equal slabs along x (cuts on
the coarsest grid lines); a slab holds its cells and the node planes on both
its faces, the shared plane on both sides (consistent values). The per-slab
program runs under ``jax.shard_map``; the only communication is one node plane
per face (``ppermute``) and the reductions (``psum`` / ``pmax``).

Precision: float64. Smoother: Chebyshev (block-Jacobi scaled). The coarsest
level is inverted once per design if it is small (one reduction per cycle),
otherwise solved by block-Jacobi PCG (several reductions per PCG iteration,
which limits the gain from more devices).
"""
from __future__ import annotations

import numpy as onp
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, PartitionSpec

from .cmg import ScalarMaterial, _CORNERS, auto_levels, simp

_AXIS = "slab"
PIECE = 2**23   # cells whose 24 corner values are held at once; larger slabs go in pieces along x


def _corner(a, n):
    """Slices of a nodal array that give corner ``a`` of every cell (``n``: cell dims)."""
    dx, dy, dz = _CORNERS[a]
    return (slice(dx, dx + n[0]), slice(dy, dy + n[1]), slice(dz, dz + n[2]))


def _up(e, axis):
    """Linear interpolation to the twice finer node grid along ``axis``."""
    e = jnp.moveaxis(e, axis, 0)
    n = e.shape[0] - 1
    out = jnp.zeros((2 * n + 1,) + e.shape[1:], e.dtype)
    out = out.at[0::2].set(e).at[1::2].set(0.5 * (e[:-1] + e[1:]))
    return jnp.moveaxis(out, 0, axis)


def _down(r, axis):
    """Transpose of :func:`_up`."""
    r = jnp.moveaxis(r, axis, 0)
    odd = 0.5 * r[1::2]
    out = r[0::2].at[:-1].add(odd).at[1:].add(odd)
    return jnp.moveaxis(out, 0, axis)


class DenseCMG:
    """Matrix-free geometric multigrid PCG on dense box arrays (see the module docstring).

    ``grid``       : the :class:`feax.StructuredGrid` (bounding box of the band).
    ``fixed_pred`` : ``(ni, nj, nk, nx, ny, nz) -> bool`` over nodes (grid indices
                     and the cell dims of that level), as for ``NarrowBandCMG``;
                     ``(n,)`` or ``(n, vec)``.
    ``material``   : a :class:`~feax.experimental.cmg.ScalarMaterial` (default:
                     isotropic SIMP elasticity from ``nu, Emin, E0, penal``).
    ``n_slabs``    : number of devices (default 1); ``devices``: which ones.
    ``pre, post``  : Chebyshev degrees; ``cheb_ratio``: interval ``[lam/ratio, lam]``.
    ``coarse_dense`` : a coarsest level of at most this many unknowns is inverted
                     as a dense matrix, held by every device.
    ``coarse_tol, coarse_maxit`` : block-Jacobi PCG on a larger coarsest level.
    ``spring``     : optional nodal springs to the ground, ``(nx+1, ny+1, nz+1, vec)``:
                     a diagonal stiffness added to the operator on every level.
    ``cg_norm``    : the CG stops at ``|r| <= cg_tol * |b|`` in this norm,
                     ``"max"`` (default) or ``"l2"``.

    The box is padded with empty cells to a multiple of ``2**(L-1)`` cells per
    axis (and of ``n_slabs`` slabs along x), so every level halves exactly.
    """

    def __init__(self, grid, fixed_pred, *, material=None, n_levels=None, n_slabs=1, devices=None,
                 nu=0.3, Emin=1e-9, E0=1.0, penal=3.0, pre=3, post=3, cheb_ratio=8.0,
                 cg_tol=1e-8, cg_maxit=200, coarse_dense=5000, coarse_tol=1e-2, coarse_maxit=2000,
                 spring=None, cg_norm="max"):
        if cg_norm not in ("max", "l2"):
            raise ValueError(f"cg_norm must be 'max' or 'l2', got {cg_norm!r}")
        self.cg_norm = cg_norm
        self.grid = grid
        self.fixed_pred = fixed_pred
        if material is None:
            material = ScalarMaterial.isotropic_elastic(grid.spacing, nu, simp(Emin, E0, penal))
        if not isinstance(material, ScalarMaterial):
            raise TypeError("DenseCMG supports ScalarMaterial (a scalar stiffness scale per cell)")
        self.material = material
        self.vec = int(material.vec)
        self.L = n_levels or auto_levels((grid.nx, grid.ny, grid.nz))
        self.P = int(n_slabs)
        devices = list(devices) if devices is not None else jax.devices()[:self.P]
        if len(devices) != self.P:
            raise ValueError(f"{self.P} slabs need {self.P} devices, got {len(devices)} "
                             f"(on CPU: XLA_FLAGS=--xla_force_host_platform_device_count={self.P})")
        self.devices = devices
        self.mesh = Mesh(onp.array(devices), (_AXIS,))
        self.pre, self.post, self.cheb_ratio = int(pre), int(post), float(cheb_ratio)
        self.cg_tol, self.cg_maxit = float(cg_tol), int(cg_maxit)
        self.coarse_dense = coarse_dense
        self.coarse_tol, self.coarse_maxit = float(coarse_tol), int(coarse_maxit)

        m = 2 ** (self.L - 1)
        up = lambda n, k: -(-n // k) * k
        self.dims = (grid.nx, grid.ny, grid.nz)
        self.N = (up(grid.nx, m * self.P), up(grid.ny, m), up(grid.nz, m))     # padded cells
        self.W = self.N[0] // self.P                                            # cells per slab along x
        if spring is not None:
            spring = onp.asarray(spring, float)
            want = (grid.nx + 1, grid.ny + 1, grid.nz + 1, self.vec)
            if spring.shape != want:
                raise ValueError(f"spring must be {want}, got {spring.shape}")
        self.spring = spring
        # Largest eigenvalue of (diagonal blocks of KE)^-1 KE. It bounds that of Dinv A on
        # every level and for every design, because A and its blocks are sums of the same
        # cell matrices. An estimate that is too low makes the smoother amplify errors.
        KE = onp.asarray(self.material.KE)
        D = KE * onp.kron(onp.eye(8), onp.ones((self.vec, self.vec)))
        self.lam_max = float(onp.linalg.eigvals(onp.linalg.solve(D, KE)).real.max())
        self._static = self._build_static()
        self._jit = self._jit_dc = None

    # --- static structure (host, once) ----------------------------------------
    def _build_static(self):
        """Per level and slab: the Dirichlet mask, the x index of every node
        plane, the ownership of the planes (for dots) and their restriction
        weight (a shared plane counts half on each side)."""
        P, v, L = self.P, self.vec, self.L
        out = []
        spring = None
        if self.spring is not None:
            spring = onp.pad(self.spring, [(0, self.N[d] - self.dims[d]) for d in range(3)] + [(0, 0)])
        for l in range(L):
            f = 2 ** l
            W, Ny, Nz = self.W // f, self.N[1] // f, self.N[2] // f
            nx, ny, nz = [-(-d // f) for d in self.dims]                        # ceil-halved true dims
            fixed = onp.zeros((P, W + 1, Ny + 1, Nz + 1, v), bool)
            jj, kk = onp.meshgrid(onp.arange(ny + 1), onp.arange(nz + 1), indexing="ij")
            for s in range(P):
                for i in range(W + 1):
                    gi = s * W + i
                    if gi > nx:
                        continue
                    fp = onp.asarray(self.fixed_pred(onp.full(jj.size, gi), jj.reshape(-1), kk.reshape(-1),
                                                     nx, ny, nz))
                    fp = fp.reshape(ny + 1, nz + 1, -1) if fp.ndim == 2 else fp.reshape(ny + 1, nz + 1, 1)
                    fixed[s, i, :ny + 1, :nz + 1, :] = fp
            xi = onp.arange(P)[:, None] * W + onp.arange(W + 1)[None, :]
            own = onp.ones((P, W + 1)); own[1:, 0] = 0.0                        # the lower slab owns a shared plane
            half = onp.ones((P, W + 1)); half[1:, 0] = 0.5; half[:-1, W] = 0.5
            st = dict(notfixed=(~fixed).astype(onp.float64), xi=xi.astype(onp.int32), own=own, half=half)
            if spring is not None:                                              # full value on both sides of a cut
                st["spring"] = onp.stack([spring[s * W:(s + 1) * W + 1] for s in range(P)])
                for ax in range(3):
                    spring = onp.asarray(_down(spring, ax))
            out.append(st)
        return out

    # --- box <-> slab layout ----------------------------------------------------
    def split_cells(self, x):
        """Cell field ``(nx, ny, nz)`` -> ``(P, W, Ny, Nz)`` (zero-padded)."""
        x = jnp.asarray(x)
        pad = [(0, self.N[d] - self.dims[d]) for d in range(3)]
        return jnp.pad(x, pad).reshape((self.P, self.W) + self.N[1:])

    def merge_cells(self, xs):
        """``(P, W, Ny, Nz)`` (one row per device) -> ``(nx, ny, nz)`` on the first device."""
        xs = jax.device_put(xs, self.devices[0])
        nx, ny, nz = self.dims
        return xs.reshape(self.N)[:nx, :ny, :nz]

    def split_nodes(self, b):
        """Nodal field ``(nx+1, ny+1, nz+1, vec)`` -> ``(P, W+1, Ny+1, Nz+1, vec)``;
        a shared plane carries its full value in both slabs."""
        xp = onp if isinstance(b, onp.ndarray) else jnp      # a large host array stays there until put()
        pad = [(0, self.N[d] - self.dims[d]) for d in range(3)] + [(0, 0)]
        b = xp.pad(b, pad)
        return xp.stack([b[s * self.W:(s + 1) * self.W + 1] for s in range(self.P)])

    def merge_nodes(self, us):
        us = jax.device_put(us, self.devices[0])
        full = jnp.concatenate([us[s, :-1] for s in range(self.P - 1)] + [us[-1]], axis=0)
        nx, ny, nz = self.dims
        return full[:nx + 1, :ny + 1, :nz + 1]

    def put(self, x):
        """Place a ``(P, ...)`` array on the devices, one row each."""
        return jax.device_put(x, jax.sharding.NamedSharding(self.mesh, PartitionSpec(_AXIS)))

    # --- the per-slab program (runs inside shard_map) ---------------------------
    def _exchange(self, y):
        """Add the neighbour slabs' part on the two face planes of a nodal array."""
        P = self.P
        from_left = jax.lax.ppermute(y[-1], _AXIS, [(i, i + 1) for i in range(P - 1)])
        from_right = jax.lax.ppermute(y[0], _AXIS, [(i + 1, i) for i in range(P - 1)])
        return y.at[0].add(from_left).at[-1].add(from_right)

    def _scatter(self, fe, shape):
        """Cell-corner values ``(cells..., 8, ...)`` summed onto the nodes."""
        n = fe.shape[:3]
        y = jnp.zeros(shape, fe.dtype)
        for a in range(8):
            y = y.at[_corner(a, n)].add(fe[:, :, :, a])
        return y

    def _in_pieces(self, f, cells, *nodal):
        """``f(cells, *nodal)`` on pieces of the slab along x, stacked: ``(pieces, ...)``."""
        W, k = cells.shape[0], 1
        while cells.size // k > PIECE and W % (2 * k) == 0:
            k *= 2
        if k == 1:
            return f(cells, *nodal)[None]
        w = W // k

        def piece(i):
            cut = lambda x, planes: jax.lax.dynamic_slice_in_dim(x, i * w, planes)
            return f(cut(cells, w), *(cut(x, w + 1) for x in nodal))

        return jax.lax.map(piece, jnp.arange(k))

    def _mv(self, u, lev):
        v = self.vec

        def product(state, u):
            n = state.shape
            ue = jnp.stack([u[_corner(a, n)] for a in range(8)], axis=3).reshape(n + (8 * v,))
            ye = state[..., None] * (ue @ self.material.KE.astype(u.dtype))
            return self._scatter(ye.reshape(n + (8, v)), u.shape)

        y = self._in_pieces(product, lev["state"], u)
        k, w = y.shape[0], y.shape[1] - 1
        if k == 1:
            y = y[0]
        else:                                                # neighbours share a node plane
            ends = y[:, -1]
            y = jnp.concatenate([y[:, :-1].reshape((k * w,) + u.shape[1:]), jnp.zeros_like(u[:1])])
            y = y.at[w::w].add(ends)
        y = self._exchange(y)
        if "spring" in lev:
            y = y + lev["spring"] * u
        return y * lev["free"]

    def _dot(self, a, b, lev):
        return jax.lax.psum(jnp.sum(lev["own"][:, None, None, None] * a * b), _AXIS)

    def _level(self, state, mask, st):
        """Everything of one level that follows from the cell state and mask."""
        v = self.vec
        n = state.shape
        nshape = (n[0] + 1, n[1] + 1, n[2] + 1)
        cnt = jnp.zeros(nshape, state.dtype)
        blk = jnp.zeros(nshape + (v, v), state.dtype)
        KEd = self.material.KEd.astype(state.dtype)
        m = mask.astype(state.dtype)
        for a in range(8):
            sl = _corner(a, n)
            cnt = cnt.at[sl].add(m)
            blk = blk.at[sl].add(state[..., None, None] * KEd[a])
        cnt = self._exchange(cnt)
        blk = self._exchange(blk)
        if "spring" in st:
            blk = blk + st["spring"][..., None] * jnp.eye(v, dtype=state.dtype)
        free = (cnt > 0)[..., None] * st["notfixed"]                          # active and not Dirichlet
        blk = blk * free[..., :, None] * free[..., None, :] \
            + jnp.eye(v, dtype=state.dtype) * (1.0 - free)[..., :, None]
        lev = dict(state=state, free=free, Dinv=jnp.linalg.inv(blk), own=st["own"], half=st["half"],
                   xi=st["xi"])
        return {**lev, "spring": st["spring"]} if "spring" in st else lev

    def _apply_dinv(self, r, lev):
        return jnp.einsum("...ab,...b->...a", lev["Dinv"], r)

    def _smooth(self, u, b, lev, degree, zero_init=False):
        F = lev["free"]
        hi = self.lam_max; lo = hi / self.cheb_ratio
        theta, delta = 0.5 * (hi + lo), 0.5 * (hi - lo)
        sigma = theta / delta; rho = 1.0 / sigma
        r = b * F if zero_init else (b - self._mv(u, lev)) * F
        d = self._apply_dinv(r, lev) / theta
        u = u + d
        for _ in range(1, degree):
            rho_n = 1.0 / (2.0 * sigma - rho)
            r = (b - self._mv(u, lev)) * F
            d = rho_n * rho * d + (2.0 * rho_n / delta) * self._apply_dinv(r, lev)
            u = u + d
            rho = rho_n
        return u * F

    def _coarse_inverse(self, lev):
        """The inverse of the whole coarsest operator, and the rows of this slab's nodes."""
        v, n = self.vec, lev["state"].shape
        nodes = (self.N[0] // 2 ** (self.L - 1) + 1, n[1] + 1, n[2] + 1)
        size = v * int(onp.prod(nodes))
        dof = jnp.arange(size).reshape(nodes + (v,))[lev["xi"]]
        rows = dof.reshape(-1)
        cells = jnp.stack([dof[_corner(a, n)] for a in range(8)], axis=3).reshape(-1, 8 * v)
        A = jnp.zeros((size, size), lev["state"].dtype).at[cells[:, :, None], cells[:, None]].add(
            lev["state"].reshape(-1, 1, 1) * self.material.KE)
        whole = lambda x: jnp.zeros(size, A.dtype).at[rows].add((lev["own"][:, None, None, None] * x).reshape(-1))
        A, free, spring = jax.lax.psum((A, whole(lev["free"]), whole(lev.get("spring", 0.0 * lev["free"]))), _AXIS)
        A = A * free[:, None] * free + jnp.diag(1.0 - free + free * spring)
        A = A + 1e-10 * jnp.diag(jnp.diag(A))                 # a loose piece of the band makes A singular
        inv = jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(A), jnp.eye(size, dtype=A.dtype))
        return dict(inv=0.5 * (inv + inv.T), rows=rows)

    def _coarse_solve(self, b, lev):
        fc = lev["free"]
        if "inv" in lev:
            r = (lev["own"][:, None, None, None] * b).reshape(-1)
            r = jax.lax.psum(jnp.zeros(lev["inv"].shape[0], b.dtype).at[lev["rows"]].add(r), _AXIS)
            return (lev["inv"][lev["rows"]] @ r).reshape(b.shape) * fc
        A = lambda x: self._mv(x, lev) + (1.0 - fc) * x
        M = lambda r: self._apply_dinv(r, lev)
        b = b * fc
        tol2 = self.coarse_tol ** 2 * self._dot(b, b, lev)
        z = M(b); rz = self._dot(b, z, lev)

        def cond(st):
            x, r, p, rz, rr, k = st
            return (rr > tol2) & (k < self.coarse_maxit)

        def body(st):
            x, r, p, rz, rr, k = st
            Ap = A(p); alpha = rz / (self._dot(p, Ap, lev) + 1e-300)
            x = x + alpha * p; r = r - alpha * Ap
            z = M(r); rz_new = self._dot(r, z, lev)
            p = z + (rz_new / (rz + 1e-300)) * p
            return (x, r, p, rz_new, self._dot(r, r, lev), k + 1)

        st = (jnp.zeros_like(b), b, z, rz, self._dot(b, b, lev), 0)
        return jax.lax.while_loop(cond, body, st)[0] * fc

    def _vcycle(self, b, S, l):
        lev = S[l]
        if l == self.L - 1:
            return self._coarse_solve(b, lev)
        u = self._smooth(jnp.zeros_like(b), b, lev, self.pre, zero_init=True)
        r = (b - self._mv(u, lev)) * lev["free"]
        clev = S[l + 1]
        rc = r * lev["half"][:, None, None, None]            # a shared plane: half from each side
        for ax in range(3):
            rc = _down(rc, ax)
        rc = self._exchange(rc) * clev["free"]
        ec = self._vcycle(rc, S, l + 1)
        for ax in range(3):
            ec = _up(ec, ax)
        u = u + ec * lev["free"]
        return self._smooth(u, b, lev, self.post)

    def _solve_slab(self, static, rho, mask, b, u0, tol, maxit):
        L, mat = self.L, self.material
        static = [{k: a[0] for k, a in d.items()} for d in static]            # drop the slab axis
        rho, mask, b, u0 = rho[0], mask[0], b[0], u0[0]
        m = mask.astype(rho.dtype)
        state, cmask = mat.state0(rho) * m, m
        S = []
        for l in range(L):
            S.append(self._level(state, cmask > 0, static[l]))
            if l < L - 1:                                    # coarse cell: mean over its band children,
                                                             # times 2, the edge length (K ~ h in 3D)
                box = lambda a: a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2, a.shape[2] // 2, 2).sum((1, 3, 5))
                cnt = box(cmask)
                state = 2.0 * box(state) / jnp.maximum(cnt, 1.0)
                cmask = (cnt > 0).astype(rho.dtype)
        if self.vec * onp.prod([n // 2 ** (L - 1) + 1 for n in self.N]) <= self.coarse_dense:
            S[-1].update(self._coarse_inverse(S[-1]))
        l0 = S[0]; f0 = l0["free"]
        A = lambda x: self._mv(x, l0)
        M = lambda r: self._vcycle(r, S, 0)
        if self.cg_norm == "max":
            norm = lambda r: jax.lax.pmax(jnp.max(jnp.abs(r)), _AXIS)
        else:
            norm = lambda r: jnp.sqrt(self._dot(r, r, l0))

        b = b * f0
        u = u0 * f0
        r = b - A(u)
        r0 = norm(b) + 1e-30; tol = tol * r0
        z = M(r); rz = self._dot(r, z, l0)

        def cond(st):
            u, r, p, rz, k = st
            return (norm(r) > tol) & (k < maxit)

        def body(st):
            u, r, p, rz, k = st
            Ap = A(p); alpha = rz / (self._dot(p, Ap, l0) + 1e-30)
            u = u + alpha * p; r = r - alpha * Ap
            z = M(r); rz_new = self._dot(r, z, l0)
            p = z + (rz_new / (rz + 1e-30)) * p
            return (u, r, p, rz_new, k + 1)

        u, r, p, rz, k = jax.lax.while_loop(cond, body, (u, r, z, rz, 0))

        # compliance c = u^T K u and its design sensitivity dc = -u^T (dK/drho) u, cell by cell
        n = rho.shape
        v = self.vec
        e = self._energy(u, u, n)                                            # per unit stiffness scale
        ds = jax.jvp(mat.state0, (rho,), (jnp.ones_like(rho),))[1]
        one = jnp.ones((1,))
        c = jax.lax.psum(jnp.sum(l0["state"] * e), _AXIS)
        if "spring" in l0:
            c = c + self._dot(u, l0["spring"] * u, l0)
        return dict(u=u[None], dc=(-ds * e * m)[None], c=c * one,
                    iterations=k * one.astype(jnp.int32), residual=(norm(r) / r0) * one)

    def _energy(self, u, w, n):
        """``w_e^T KE u_e`` of every cell (``n``: cell dims)."""
        v = self.vec

        def energy(cells, u, w):
            m = cells.shape
            at = lambda x: jnp.stack([x[_corner(a, m)] for a in range(8)], axis=3).reshape(m + (8 * v,))
            return jnp.sum(at(w) * (at(u) @ self.material.KE.astype(u.dtype)), axis=-1)

        return self._in_pieces(energy, jnp.zeros(n, bool), u, w).reshape(n)

    def _sensitivity_slab(self, rho, mask, u, w):
        rho, mask, u, w = rho[0], mask[0], u[0], w[0]
        ds = jax.jvp(self.material.state0, (rho,), (jnp.ones_like(rho),))[1]
        return (-ds * self._energy(u, w, rho.shape) * mask)[None]

    # --- public -------------------------------------------------------------------
    def create_solver(self):
        """``solve(rho_s, mask_s, b_s, u0_s=None, tol=None, maxit=None) -> dict`` with ``u`` ``(P, W+1, Ny+1, Nz+1, vec)``,
        ``c`` (compliance), ``dc`` (its design sensitivity, shaped like ``rho_s``),
        ``iterations`` and ``residual``.

        ``rho_s``: design per slab (``split_cells``), ``mask_s``: the band as a
        boolean cell mask (``split_cells``), ``b_s``: the load (``split_nodes``).
        Nothing is rebuilt when the band changes: it is an argument.

        ``u0_s``: the displacement to start from, shaped like ``u`` (default:
        zero), e.g. ``u`` of the previous design. ``tol`` / ``maxit`` replace
        ``cg_tol`` / ``cg_maxit`` for this call, without recompiling. ``c`` is
        ``u^T K u``; it equals ``b^T u`` only for a converged solve."""
        spec = PartitionSpec(_AXIS)
        static = jax.tree_util.tree_map(self.put, self._static)
        if self._jit is None:
            def run(static, rho, mask, b, u0, tol, maxit):
                specs = jax.tree_util.tree_map(lambda _: spec, (static, rho, mask, b, u0))
                return jax.shard_map(self._solve_slab, mesh=self.mesh,
                                     in_specs=specs + (PartitionSpec(), PartitionSpec()),
                                     out_specs=spec)(static, rho, mask, b, u0, tol, maxit)
            self._jit = jax.jit(run)

        def solve(rho_s, mask_s, b_s, u0_s=None, tol=None, maxit=None):
            b_s = self.put(b_s)
            u0_s = jnp.zeros_like(b_s) if u0_s is None else self.put(u0_s)
            out = self._jit(static, self.put(rho_s), self.put(mask_s), b_s, u0_s,
                            jnp.asarray(self.cg_tol if tol is None else tol, jnp.float64),
                            jnp.asarray(self.cg_maxit if maxit is None else maxit, jnp.int32))
            return dict(out, c=float(out["c"][0]), iterations=int(out["iterations"][0]),
                        residual=float(out["residual"][0]))

        return solve

    def sensitivity(self, rho_s, mask_s, u_s, w_s):
        """``-w^T (dK/drho) u`` per cell, shaped like ``rho_s``: the gradient of
        ``J = l^T u`` when ``K u = b`` and ``K w = l``. For compliance ``w = u``
        and the solver's ``dc`` already is this."""
        spec = PartitionSpec(_AXIS)
        if self._jit_dc is None:
            self._jit_dc = jax.jit(jax.shard_map(self._sensitivity_slab, mesh=self.mesh,
                                                 in_specs=(spec,) * 4, out_specs=spec))
        return self._jit_dc(*(self.put(x) for x in (rho_s, mask_s, u_s, w_s)))

    def dot(self, a_s, b_s):
        """Inner product of two nodal fields in the slab layout; the plane two
        slabs share counts once."""
        own = jnp.asarray(self._static[0]["own"])[:, :, None, None, None]
        return jnp.sum(own * a_s * b_s)
