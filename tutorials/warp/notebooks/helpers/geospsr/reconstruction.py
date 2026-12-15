# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND CC-BY-NC-4.0
"""Scan simulation, blocked Cholesky factorization, launch helpers and rendering."""

import math
import os

import cuda.tile as ct
import numpy as np
import nvmath.tile.linalg as la
import warp as wp
import warp.examples
import warp.experimental.cutile as wpct
import warp.geometry
from nvmath.tile.linalg import DiagMode, FillMode, SideMode, TransposeMode
from pxr import Usd, UsdGeom

from .operators import kernel_matrix, kfv_grid, normalize_points

# tiling (blocked-Cholesky notation: B is the panel size)
B = 64  # Cholesky panel size, the MathDx tile provider's operand budget
Q = 8  # grid queries per tile: 8 queries x 64 samples = one 512-element foreign call per panel
PAD = 4  # xyz padded to a power of two
NRHS = Q * PAD  # right-hand sides of the per-panel solve, one per (query, xyz component); the pad lane solves to zero
WORKER_WARPS = 4  # 128 threads per CTA, enough for the 64 x 64 provider calls
VIEW_RES = 64  # next-best-view rays per side per camera
VIEW_SAMPLES = 4  # posterior samples per ray, straddling the expected surface hit
VIEW_STEP = 0.05  # spacing of those samples along the ray (radians)
Q_VIEW = 8 * VIEW_SAMPLES  # ray points per tile: 32 is the smallest tile length a foreign call accepts

# model (the reference implementation's example settings)
LENGTHSCALE = 0.01  # in period units; must stay below the ear thickness or the ears are lost
VARIANCE = 0.1
SIGMA = 0.02  # observation noise added to the kernel diagonal
NOISE = 0.02  # synthetic scan noise on positions and normals
GRID_MARGIN = 0.25  # posterior grid padding around the point cloud (radians)

# scans: a cap of the kept points is thinned so the variance has an under-observed region to flag
SCAN_RES = 160  # rays per side per camera
SCAN_FOV = np.pi / 3
CAM_RADIUS = 3.4
RING_ELEVATION_DEG = 25.0
CULL_CENTER = (1.0, 0.2, 0.8)  # the cull is centered on the nearest scan hit
CULL_RADIUS = 0.55  # radians
CULL_FRACTION = 0.95

# rendering
CAM_POS = wp.vec3(2.6, 1.3, 3.4)
LIGHT_DIR = wp.normalize(wp.vec3(0.4, 0.8, 0.6))
FOCAL = 1.7
MISS = 1.0e3  # far sentinel for rays that miss the reconstruction, masked out on the host
EPS = 1e-12


def mma(x, y, acc):
    """acc + x @ y on the tensor cores: TF32 inputs, fp32 accumulation.

    The rounding is far below what the cross-covariance grid's
    resolution contributes, so the result is unaffected.
    """
    return ct.mma(ct.astype(x, ct.tfloat32), ct.astype(y, ct.tfloat32), acc)


def l_panel(u, i, j):
    """Panel L_ij of the Cholesky factor; ``u`` stores L^T panel-wise, so L_ij = U_ji^T."""
    return ct.transpose(ct.load(u, (j, i), shape=(B, B)))


def build_factor_kernel(nb):
    """Specialize the factorization for nb panels of B samples each."""

    @ct.kernel(num_worker_warps=WORKER_WARPS)
    def factor_kernel(a, lower_mask, u, v, y, alpha, info_out):
        """Blocked Cholesky of the kernel matrix (one CTA), then the GP weights alpha = K^-1 v.

        ``a`` is consumed in place; ``u`` receives L^T panel by panel:
        potrf on each diagonal panel (cuSolverDx), trsm for the panel row
        (cuBLASDx), tensor-core trailing updates. The weights follow from a
        forward and a transposed back substitution with the same panels.
        """
        mask = ct.load(lower_mask, (0, 0), shape=(B, B))
        for k in range(nb):
            akk = ct.load(a, (k, k), shape=(B, B))
            lkk, info_k = la.cholesky_factor(akk, FillMode.LOWER)  # cuSolverDx: potrf
            ct.store(info_out, (k,), ct.reshape(info_k, (1,)))
            lkk = lkk * mask  # the provider passes the input's strict upper triangle through
            ct.store(u, (k, k), ct.transpose(lkk))
            for i in range(k + 1, nb):
                aki = ct.load(a, (k, i), shape=(B, B))
                # cuBLASDx: trsm
                ct.store(u, (k, i), la.triangular_solve(lkk, aki, FillMode.LOWER, DiagMode.NON_UNIT, SideMode.LEFT))
            for i in range(k + 1, nb):
                uki = ct.load(u, (k, i), shape=(B, B))
                for j in range(i, nb):  # only the upper triangle of ``a`` is ever read
                    ukj = ct.load(u, (k, j), shape=(B, B))
                    # cuTile: trailing update on the tensor cores
                    ct.store(a, (i, j), mma(-ct.transpose(uki), ukj, ct.load(a, (i, j), shape=(B, B))))
        # forward substitution y = L^-1 v
        for i in range(nb):
            t = ct.load(v, (i, 0), shape=(B, PAD))
            for j in range(i):
                t = t - ct.matmul(l_panel(u, i, j), ct.load(y, (j, 0), shape=(B, PAD)))
            # cuBLASDx: trsm
            ct.store(
                y,
                (i, 0),
                la.triangular_solve(l_panel(u, i, i), t, FillMode.LOWER, DiagMode.NON_UNIT, SideMode.LEFT),
            )
        # back substitution alpha = L^-T y (cuTile's range() needs a positive step, so count down by hand)
        for ii in range(nb):
            i = nb - 1 - ii
            t = ct.load(y, (i, 0), shape=(B, PAD))
            for j in range(i + 1, nb):
                t = t - ct.matmul(ct.transpose(l_panel(u, j, i)), ct.load(alpha, (j, 0), shape=(B, PAD)))
            lii = l_panel(u, i, i)
            # cuBLASDx: trsm with the transposed panel
            ai = la.triangular_solve(lii, t, FillMode.LOWER, DiagMode.NON_UNIT, SideMode.LEFT, TransposeMode.TRANS)
            ct.store(alpha, (i, 0), ai)

    return factor_kernel


# --- scan and rendering kernels (plain Warp, not called from cuTile) ------------------
@wp.func
def camera_ray(cam_pos: wp.vec3, x: int, y: int, width: int, height: int) -> wp.vec3:
    """Direction of the pinhole ray through pixel (x, y) for a camera looking at the origin."""
    sx = (2.0 * float(x) - float(width)) / float(height)
    sy = 2.0 * float(y) / float(height) - 1.0
    forward = wp.normalize(-cam_pos)
    right = wp.normalize(wp.cross(forward, wp.vec3(0.0, 1.0, 0.0)))
    up = wp.cross(right, forward)
    return wp.normalize(right * sx + up * sy + forward * FOCAL)


@wp.kernel
def scan_kernel(
    mesh: wp.handle,
    cam: wp.vec3,
    right: wp.vec3,
    up: wp.vec3,
    forward: wp.vec3,
    extent: float,
    density: int,
    hits: wp.array[wp.vec3],
    normals: wp.array[wp.vec3],
    valid: wp.array[wp.int32],
):
    """Simulate one depth scan: a density x density ray fan from a pinhole camera (the view pass reuses the fan)."""
    tid = wp.tid()
    ix = tid % density
    iy = tid // density
    sx = extent * (2.0 * float(ix) / float(density - 1) - 1.0)
    sy = extent * (2.0 * float(iy) / float(density - 1) - 1.0)
    rd = wp.normalize(forward + right * sx + up * sy)
    q = wp.mesh_query_ray(mesh, cam, rd, 1.0e6)
    if q.result:
        n = wp.normalize(q.normal)
        if wp.dot(n, rd) > 0.0:
            n = -n
        hits[tid] = cam + rd * q.t
        normals[tid] = n
        valid[tid] = 1
    else:
        valid[tid] = 0


@wp.kernel
def shade(mesh_id: wp.handle, cam_pos: wp.vec3, width: int, height: int, pixels: wp.array[wp.vec3]):
    """Normal-shaded ray cast of a mesh."""
    tid = wp.tid()
    rd = camera_ray(cam_pos, tid % width, tid // width, width, height)
    color = wp.vec3(1.0, 1.0, 1.0)
    query = wp.mesh_query_ray(mesh_id, cam_pos, rd, 1.0e6)
    if query.result:
        n = wp.normalize(query.normal)
        lite = wp.clamp(wp.dot(n, LIGHT_DIR), 0.0, 1.0)
        color = (n * 0.5 + wp.vec3(0.5, 0.5, 0.5)) * (0.35 + 0.65 * lite)
    pixels[tid] = color


@wp.func
def sample_scalar(vol: wp.array3d[float], u: wp.vec3) -> float:
    """Trilinearly interpolate a scalar volume at voxel-space position u (clamped)."""
    n = float(vol.shape[0] - 1)
    ux = wp.clamp(u[0], 0.0, n - 1e-3)
    uy = wp.clamp(u[1], 0.0, n - 1e-3)
    uz = wp.clamp(u[2], 0.0, n - 1e-3)
    i = wp.int32(ux)
    j = wp.int32(uy)
    k = wp.int32(uz)
    fx = ux - float(i)
    fy = uy - float(j)
    fz = uz - float(k)
    c00 = wp.lerp(vol[i, j, k], vol[i + 1, j, k], fx)
    c10 = wp.lerp(vol[i, j + 1, k], vol[i + 1, j + 1, k], fx)
    c01 = wp.lerp(vol[i, j, k + 1], vol[i + 1, j, k + 1], fx)
    c11 = wp.lerp(vol[i, j + 1, k + 1], vol[i + 1, j + 1, k + 1], fx)
    return wp.lerp(wp.lerp(c00, c10, fy), wp.lerp(c01, c11, fy), fz)


@wp.func
def heat_color(v: float) -> wp.vec3:
    """Three-stop cold-to-hot colormap for a value in [0, 1]."""
    cold = wp.vec3(0.16, 0.26, 0.58)
    mid = wp.vec3(0.78, 0.26, 0.18)
    hot = wp.vec3(1.0, 0.92, 0.35)
    if v < 0.5:
        return wp.lerp(cold, mid, 2.0 * v)
    return wp.lerp(mid, hot, 2.0 * (v - 0.5))


@wp.kernel
def shade_variance(
    mesh_id: wp.handle,
    cam_pos: wp.vec3,
    width: int,
    height: int,
    lo: wp.vec3,
    inv_cell: wp.vec3,
    var_vol: wp.array3d[float],
    vmin: float,
    inv_range: float,
    pixels: wp.array[wp.vec3],
):
    """Ray cast of the reconstructed mesh, colored by the interpolated posterior variance."""
    tid = wp.tid()
    rd = camera_ray(cam_pos, tid % width, tid // width, width, height)
    color = wp.vec3(1.0, 1.0, 1.0)
    query = wp.mesh_query_ray(mesh_id, cam_pos, rd, 1.0e6)
    if query.result:
        hit = cam_pos + rd * query.t
        u = wp.cw_mul(hit - lo, inv_cell)
        v = wp.clamp((sample_scalar(var_vol, u) - vmin) * inv_range, 0.0, 1.0)
        n = wp.normalize(query.normal)
        lite = wp.clamp(wp.dot(n, LIGHT_DIR), 0.0, 1.0)
        color = heat_color(v) * (0.45 + 0.55 * lite)
    pixels[tid] = color


@wp.kernel
def closest_dist(mesh_id: wp.handle, pts: wp.array[wp.vec3], out: wp.array[float]):
    """Unsigned distance from each point to the source mesh."""
    i = wp.tid()
    q = wp.mesh_query_point_no_sign(mesh_id, pts[i], 1.0e6)
    out[i] = wp.length(pts[i] - wp.mesh_eval_position(mesh_id, q.face, q.u, q.v))


# --- host helpers -----------------------------------------------------------------
def look_at(cam):
    """Orthonormal (forward, right, up) basis of a camera at ``cam`` looking at the origin."""
    cam = np.asarray(cam, dtype=np.float64)
    forward = -cam / np.linalg.norm(cam)
    upref = np.array([0.0, 1.0, 0.0]) if abs(forward[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    right = np.cross(forward, upref)
    right /= np.linalg.norm(right)
    return forward, right, np.cross(right, forward)


def pad4(x3):
    """(n, 3) -> (n, 4) float32 with a zero fourth lane."""
    out = np.zeros((len(x3), PAD), dtype=np.float32)
    out[:, :3] = x3
    return out


def to_rgb8(pixels, res):
    """(res * res,) vec3 pixels in [0, 1] -> (res, res, 3) uint8 with row 0 at the top."""
    return (np.clip(pixels.numpy().reshape(res, res, 3), 0.0, 1.0) * 255).astype(np.uint8)[::-1]


def farthest_point_subset(p, m, rng, dist=None, eligible=None):
    """Greedy farthest-point selection of m indices of p (O(m n)).

    ``dist`` holds each point's squared distance to a set already selected
    (as returned by a previous call) so the selection continues from it;
    ``eligible`` is a boolean mask of points allowed to be added. Returns
    the selected indices and the updated ``dist``.
    """
    elig = np.ones(len(p), bool) if eligible is None else eligible
    sel = []
    if dist is None:
        first = int(rng.choice(np.nonzero(elig)[0]))
        sel.append(first)
        dist = ((p - p[first]) ** 2).sum(axis=1)
    while len(sel) < m:
        nxt = int(np.argmax(np.where(elig, dist, -1.0)))
        sel.append(nxt)
        dist = np.minimum(dist, ((p - p[nxt]) ** 2).sum(axis=1))
    return np.array(sel, dtype=np.int64), dist


def nearest_neighbor_spacing(p, chunk=256):
    """Median nearest-neighbor distance of the points in p, computed in row chunks."""
    nn = np.empty(len(p))
    for s in range(0, len(p), chunk):
        d = np.linalg.norm(p[s : s + chunk, None, :] - p[None, :, :], axis=-1)
        d[np.arange(d.shape[0]), np.arange(s, s + d.shape[0])] = np.inf
        nn[s : s + chunk] = d.min(axis=1)
    return float(np.median(nn))


def normal_cdf(x):
    """Standard normal CDF (math.erfc vectorized, to avoid a SciPy dependency)."""
    return 0.5 * np.vectorize(math.erfc)(-x / math.sqrt(2.0))


class Reconstruction:
    """GeoSPSR reconstruction of the bunny, with one fused Warp + cuTile + MathDx Tile posterior kernel.

    Args:
        num_points: Scan points kept as GP samples after farthest-point
            subsampling. A positive multiple of ``B`` (64), the Cholesky
            panel size; the kernel matrix is ``num_points`` square in float32.
        grid: Posterior grid resolution per axis. Even and at least 4, so the
            ``grid**3`` queries split into tiles of ``Q`` (8).
        chunk: Query tiles per launch of the posterior kernel. Each tile in
            flight keeps the W blocks of the solved panels in a global scratch
            of ``num_points * NRHS`` floats, so a launch allocates
            ``chunk * num_points * 128`` bytes (512 MB at the defaults); the
            view pass sizes its own scratch to the same budget. Smaller
            values trade launch count for memory and do not change results.
        resolution: Render resolution per panel of the output image.
    """

    def __init__(self, num_points=4096, grid=80, chunk=1024, resolution=512):
        if num_points < B or num_points % B != 0:
            raise ValueError(f"num_points must be a positive multiple of {B}, got {num_points}")
        if grid < 4 or grid % 2 != 0:
            raise ValueError(f"grid must be even and at least 4, got {grid}")
        if chunk < 1 or resolution < 1:
            raise ValueError(f"chunk and resolution must be positive, got {chunk} and {resolution}")
        self.num_points = num_points
        self.num_panels = num_points // B
        self.grid = grid
        self.chunk = chunk
        self.resolution = resolution
        self.rng = np.random.default_rng(0)
        self.pixels = None
        self.recon = None

        self.cams = self._candidate_cameras()
        self._load_bunny()
        self._scan_and_subsample()
        self._build_host_operators()
        self._build_queries()
        self.factor_kernel = build_factor_kernel(self.num_panels)

    # -- setup ------------------------------------------------------------------
    @staticmethod
    def _candidate_cameras():
        """Eight camera poses looking at the origin: a ring at RING_ELEVATION_DEG plus top and bottom."""
        cams = []
        el = np.deg2rad(RING_ELEVATION_DEG)
        for k in range(6):
            az = np.deg2rad(60.0 * k + 15.0)
            cams.append(CAM_RADIUS * np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)]))
        for pole in (1.0, -1.0):
            v = np.array([0.05, pole, 0.1])  # nudged off the axis so the look-at basis is well defined
            cams.append(CAM_RADIUS * v / np.linalg.norm(v))
        return np.array(cams)

    def _load_bunny(self):
        """Load the bunny asset, normalized as GeoSPSR does (tight fit in [-pi/2, pi/2]^3)."""
        stage = Usd.Stage.Open(os.path.join(warp.examples.get_asset_directory(), "bunny.usd"))
        geom = UsdGeom.Mesh(stage.GetPrimAtPath("/root/bunny"))
        points = np.array(geom.GetPointsAttr().Get(), dtype=np.float64)
        indices = np.array(geom.GetFaceVertexIndicesAttr().Get(), dtype=np.int32)
        points = normalize_points(points)
        self.mesh = wp.Mesh(points=wp.array(points, dtype=wp.vec3), indices=wp.array(indices, dtype=int))

    def _scan_and_subsample(self):
        """Simulate depth scans from the candidate cameras, keep a farthest-point subset, thin one cap."""
        hits_all, normals_all = [], []
        n_rays = SCAN_RES * SCAN_RES
        hits = wp.zeros(n_rays, dtype=wp.vec3)
        normals = wp.zeros(n_rays, dtype=wp.vec3)
        valid = wp.zeros(n_rays, dtype=wp.int32)
        for cam in self.cams:
            forward, right, up = look_at(cam)
            wp.launch(
                scan_kernel,
                dim=n_rays,
                inputs=[
                    self.mesh.id,
                    wp.vec3(*cam),
                    wp.vec3(*right),
                    wp.vec3(*up),
                    wp.vec3(*forward),
                    float(np.tan(SCAN_FOV / 2)),
                    SCAN_RES,
                    hits,
                    normals,
                    valid,
                ],
            )
            ok = valid.numpy() == 1
            hits_all.append(hits.numpy()[ok])
            normals_all.append(normals.numpy()[ok])
        p_all = np.concatenate(hits_all).astype(np.float64)
        n_all = np.concatenate(normals_all).astype(np.float64)
        p_all += self.rng.standard_normal(p_all.shape) * NOISE
        n_all += self.rng.standard_normal(n_all.shape) * NOISE

        # subsample first, then thin a cap of the kept points and refill from
        # outside it by continuing the same selection: culling the raw hits
        # first would let farthest-point sampling fill the hole back in, since
        # it equalizes density
        sel, dist = farthest_point_subset(p_all, self.num_points, self.rng)
        center = p_all[sel][np.argmin(((p_all[sel] - np.array(CULL_CENTER)) ** 2).sum(axis=1))]
        in_cap = np.linalg.norm(p_all[sel] - center, axis=1) < CULL_RADIUS
        drop = in_cap & (self.rng.random(self.num_points) < CULL_FRACTION)
        outside = np.linalg.norm(p_all - center, axis=1) >= CULL_RADIUS
        refill, _ = farthest_point_subset(p_all, int(drop.sum()), self.rng, dist=dist, eligible=outside)
        sel = np.concatenate([sel[~drop], refill])
        self.points, self.normals = p_all[sel], n_all[sel]
        self.cull_center = center
        self.spacing = nearest_neighbor_spacing(self.points)
        print(
            f"{len(p_all)} scan hits -> {self.num_points} points, {int(drop.sum())} removed from the cap at "
            f"{np.round(center, 2).tolist()}; median spacing {self.spacing:.3f} rad"
        )

    def _build_host_operators(self):
        """Precompute the cross-covariance grid and the kernel matrix, and allocate the factor's device arrays."""
        grid, self.var_f = kfv_grid(LENGTHSCALE, VARIANCE)
        kmat = kernel_matrix(self.points, LENGTHSCALE, VARIANCE)
        kmat[np.diag_indices_from(kmat)] += SIGMA
        n = self.num_points

        self.kmat_dev = wp.array(kmat.astype(np.float32), dtype=wp.float32)  # K + sigma I
        self.factor_dev = wp.zeros((n, n), dtype=wp.float32)  # L^T, panel by panel
        self.mask_dev = wp.array(np.tril(np.ones((B, B), np.float32)), dtype=wp.float32)
        self.normals_dev = wp.array(pad4(self.normals), dtype=wp.float32)
        self.fwd_dev = wp.zeros((n, PAD), dtype=wp.float32)  # forward-substitution temporary
        self.alpha_dev = wp.zeros((n, PAD), dtype=wp.float32)  # GP weights
        self.info_dev = wp.zeros(self.num_panels, dtype=wp.int32)
        self.pts_dev = wp.array(pad4(self.points), dtype=wp.float32)
        self.grid_dev = wp.array(grid, dtype=wp.vec3)
        # the kfv grid crosses into the foreign call as a wp.array operand:
        # its address and extents, passed to the kernels as constants
        self.grid_operands = wpct.array_pointer_args(self.grid_dev)

    def _build_queries(self):
        """Lay out the posterior query points: the grid, then the data points (whose mean fixes the iso-level)."""
        self.lo = self.points.min(axis=0) - GRID_MARGIN
        self.hi = self.points.max(axis=0) + GRID_MARGIN
        axes = [np.linspace(self.lo[i], self.hi[i], self.grid) for i in range(3)]
        X, Y, Z = np.meshgrid(*axes, indexing="ij")
        self.n_grid = self.grid**3
        xq = np.concatenate([np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1), self.points], axis=0)
        self.q_dev = wp.array(pad4(xq), dtype=wp.float32)
        self.mean_dev = wp.zeros(len(xq), dtype=wp.float32)
        self.var_dev = wp.zeros(len(xq), dtype=wp.float32)

    # -- compute ----------------------------------------------------------------
    def _launch_chunked(self, kernel, n_tiles, chunk, constants, arrays):
        """Launch ``kernel`` over ``n_tiles`` tiles in chunks; the tile base follows the constants."""
        stream = wp.get_stream().cuda_stream
        for base in range(0, n_tiles, chunk):
            ct.launch(stream, (min(chunk, n_tiles - base),), kernel, (*constants, base, *arrays))

    def reconstruct(self, query_kernel):
        self.recon = None
        kmat = wp.clone(self.kmat_dev)  # the factorization consumes its input
        with wp.ScopedTimer("factor (plus cuTile compile if uncached)", synchronize=True):
            ct.launch(
                wp.get_stream().cuda_stream,
                (1,),
                self.factor_kernel,
                (kmat, self.mask_dev, self.factor_dev, self.normals_dev, self.fwd_dev, self.alpha_dev, self.info_dev),
            )
        bad = np.nonzero(self.info_dev.numpy())[0]
        if len(bad):
            raise RuntimeError(f"cuSolverDx potrf failed on panels {bad.tolist()}")

        # per-tile scratch for the W blocks of the panels solved so far (chunk tiles in flight)
        w_scratch = wp.zeros((self.chunk * self.num_points, NRHS), dtype=wp.float32)
        with wp.ScopedTimer("queries (plus cuTile compile if uncached)", synchronize=True):
            self._launch_chunked(
                query_kernel,
                len(self.q_dev) // Q,
                self.chunk,
                self.grid_operands,
                (self.q_dev, self.pts_dev, self.factor_dev, self.alpha_dev, w_scratch, self.mean_dev, self.var_dev),
            )
        mean = self.mean_dev.numpy().astype(np.float64)
        var = self.var_dev.numpy().astype(np.float64)
        # the zero level set is shifted by the mean at the data points, as in the paper
        self.iso = mean[self.n_grid :].mean()
        self.vol_mean = (mean[: self.n_grid] - self.iso).reshape(self.grid, self.grid, self.grid)
        self.vol_var = var[: self.n_grid].reshape(self.grid, self.grid, self.grid)
        self.var_floor = float(self.vol_var.min())
        print(
            f"posterior variance: prior {self.var_f:.2e}, best-observed point {self.var_floor:.2e} "
            f"({1.0 - self.var_floor / self.var_f:.1%} reduction; a few percent is typical, and the spread "
            "of this gap over the surface is what the next-best-view scores measure)"
        )

    def extract_surface(self):
        """Mesh the zero level set of the posterior mean and report its distance to the source mesh."""
        field = wp.array(self.vol_mean.astype(np.float32), dtype=wp.float32)
        verts, tris = warp.geometry.IsoSurfaceMarchingCubes.extract(
            field, 0.0, lower=wp.vec3(*self.lo), upper=wp.vec3(*self.hi)
        )
        self.recon = wp.Mesh(points=verts, indices=tris)
        dist = wp.zeros(len(verts), dtype=float)
        wp.launch(closest_dist, dim=len(verts), inputs=[self.mesh.id, verts, dist])
        d = dist.numpy()
        print(
            f"marching cubes: {len(verts)} vertices; distance to the source mesh median {np.median(d):.3f} rad, "
            f"95% {np.quantile(d, 0.95):.3f} rad (point spacing {self.spacing:.3f})"
        )

    def _view_rays(self):
        """Ray fans from every candidate camera, each ray repeated for its VIEW_SAMPLES posterior points."""
        extent = np.tan(SCAN_FOV / 2)
        sx = extent * (2.0 * np.arange(VIEW_RES) / (VIEW_RES - 1) - 1.0)
        gx, gy = np.meshgrid(sx, sx, indexing="xy")
        origins, dirs = [], []
        for cam in self.cams:
            forward, right, up = look_at(cam)
            rd = forward[None, :] + gx.reshape(-1, 1) * right[None, :] + gy.reshape(-1, 1) * up[None, :]
            rd /= np.linalg.norm(rd, axis=1, keepdims=True)
            origins.append(np.repeat(cam[None, :], len(rd), axis=0))
            dirs.append(rd)
        ray_o, ray_d = np.concatenate(origins), np.concatenate(dirs)
        offs = (np.arange(VIEW_SAMPLES) - 0.5 * (VIEW_SAMPLES - 1)) * VIEW_STEP
        o_dev = wp.array(pad4(np.repeat(ray_o, VIEW_SAMPLES, axis=0)), dtype=wp.float32)
        d_dev = wp.array(pad4(np.repeat(ray_d, VIEW_SAMPLES, axis=0)), dtype=wp.float32)
        off_dev = wp.array(np.tile(offs, len(ray_o)).astype(np.float32), dtype=wp.float32)
        return o_dev, d_dev, off_dev, len(ray_o)

    def _score_views(self, pos, mean, var, n_rays):
        """Per-camera mean posterior uncertainty of the visible surface, relative to the best-covered grid point.

        A ray's score is the posterior uncertainty where its surface crossing
        is first expected under a marginal occupancy model (the paper uses
        joint posterior samples): 0 = as certain as the well-scanned surface,
        1 = no reduction from the prior. Rays that miss, or whose samples carry
        no crossing probability, are excluded.
        """
        m = mean - self.iso
        s = np.sqrt(np.maximum(var, EPS))
        hit = (np.abs(pos) < 0.5 * MISS).all(axis=1).reshape(n_rays, VIEW_SAMPLES).all(axis=1)
        p_in = normal_cdf(-m / s).reshape(n_rays, VIEW_SAMPLES)  # P(f < iso) = inside, per sample
        trans = np.cumprod(np.concatenate([np.ones((n_rays, 1)), 1.0 - p_in[:, :-1]], axis=1), axis=1)
        mass = trans * p_in  # probability that the surface is first met at this sample
        unc = np.clip((var - self.var_floor) / max(self.var_f - self.var_floor, EPS), 0.0, 1.0)
        total = mass.sum(axis=1)
        unc_surf = (mass * unc.reshape(n_rays, VIEW_SAMPLES)).sum(axis=1) / np.maximum(total, EPS)
        unc_surf[~hit | (total < EPS)] = np.nan
        per_view = unc_surf.reshape(len(self.cams), -1)
        return np.array([np.nanmean(v) if np.isfinite(v).any() else np.nan for v in per_view])

    def score_views(self, view_kernel):
        """Score the candidate cameras by the posterior uncertainty of the surface they would see."""
        if self.recon is None:
            self.extract_surface()
        o_dev, d_dev, off_dev, n_rays = self._view_rays()
        n_pts = n_rays * VIEW_SAMPLES
        pos_dev = wp.zeros((n_pts, PAD), dtype=wp.float32)
        mean_dev = wp.zeros(n_pts, dtype=wp.float32)
        var_dev = wp.zeros(n_pts, dtype=wp.float32)
        # fewer, wider tiles than the grid pass: keep the scratch the same size
        chunk = max(1, self.chunk * NRHS // (Q_VIEW * PAD))
        w_scratch = wp.zeros((chunk * self.num_points, Q_VIEW * PAD), dtype=wp.float32)
        with wp.ScopedTimer("views (plus cuTile compile if uncached)", synchronize=True):
            self._launch_chunked(
                view_kernel,
                n_pts // Q_VIEW,
                chunk,
                (self.recon.id, *self.grid_operands),
                (
                    o_dev,
                    d_dev,
                    off_dev,
                    self.pts_dev,
                    self.factor_dev,
                    self.alpha_dev,
                    w_scratch,
                    pos_dev,
                    mean_dev,
                    var_dev,
                ),
            )
        return self._score_views(
            pos_dev.numpy()[:, :3], mean_dev.numpy().astype(np.float64), var_dev.numpy().astype(np.float64), n_rays
        )

    # -- output -----------------------------------------------------------------
    def render(self):
        """Ray trace the source mesh and the variance-colored reconstruction side by side into self.pixels."""
        if self.recon is None:
            self.extract_surface()
        res = self.resolution
        # the variance changes by a few percent of the prior: stretch the colors over
        # the 5-95% quantile band of the voxels near the surface
        near = np.abs(self.vol_mean) < 3.0 * np.std(self.vol_mean)
        vmin, vmax = (float(np.quantile(self.vol_var[near], q)) for q in (0.05, 0.95))
        var_vol = wp.array(self.vol_var.astype(np.float32), dtype=wp.float32)
        cell = (self.hi - self.lo) / (self.grid - 1)
        pixels = wp.zeros(res * res, dtype=wp.vec3)
        wp.launch(shade, dim=res * res, inputs=[self.mesh.id, CAM_POS, res, res, pixels])
        source = to_rgb8(pixels, res)
        wp.launch(
            shade_variance,
            dim=res * res,
            inputs=[
                self.recon.id,
                CAM_POS,
                res,
                res,
                wp.vec3(*self.lo),
                wp.vec3(*(1.0 / cell)),
                var_vol,
                vmin,
                1.0 / max(vmax - vmin, EPS),
                pixels,
            ],
        )
        self.pixels = np.concatenate([source, to_rgb8(pixels, res)], axis=1)
