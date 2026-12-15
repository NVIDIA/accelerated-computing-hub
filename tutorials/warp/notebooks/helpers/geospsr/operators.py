# SPDX-FileCopyrightText: Copyright (c) 2026 aterenin
# SPDX-License-Identifier: MIT
#
# Adapted from https://github.com/sholalkere/GeoSPSR (geospsr/kernels.py,
# geospsr/gp.py and experiments/utils.py).
#
# MIT License
#
# Copyright (c) 2026 aterenin
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import math

import numpy as np

KFV_RES = 256  # cross-covariance grid resolution (at least 2 * TRUNC + 1)
TRUNC = 50  # Fourier truncation per axis
SQRT3 = math.sqrt(3.0)


def normalize_points(points):
    """Fit the mesh into a cube of side pi centered at the origin."""
    points = points - points.min(axis=0)
    points = points / points.max()
    points = points - 0.5 * points.max(axis=0)
    return (points * np.pi).astype(np.float32)


def _matern_profile(d_unit, ell):
    """Unnormalized periodic Matern-3/2 profile in period units (stable form)."""
    w = SQRT3 * (np.abs(d_unit) - 0.5)
    w_star = SQRT3 / 2
    cosh_term = np.exp((w - w_star) / ell) + np.exp((-w - w_star) / ell)
    first = 2 * ell + SQRT3 / np.tanh(SQRT3 / (2 * ell))
    second = 2 * w * np.tanh(w / ell)
    return cosh_term * (np.pi**2 * ell / 3) * (first - second)


def k1d(diff, ell, var):
    """1D periodic Matern-3/2 kernel on [0, 2pi) for differences in radians."""
    d = (diff + np.pi) % (2.0 * np.pi) - np.pi
    return var * _matern_profile(d / (2.0 * np.pi), ell) / _matern_profile(0.0, ell)


def rho1d(n, ell, var):
    """Spectral density of k1d at integer frequency n."""
    second = (3 / ell**2 + 4 * np.pi**2 * n**2) ** (-2.0)
    first = 2 * SQRT3 * np.tanh(SQRT3 / (2 * ell)) / ((2.0 * np.pi) ** (-2) * ell)
    return var * first * second / _matern_profile(0.0, ell)


def kernel_matrix(X, ell, var):
    """Product kernel K[i, j] = prod_c k1d(X[i, c] - X[j, c]) for X (n, 3)."""
    K = np.ones((len(X), len(X)))
    for c in range(3):
        K *= k1d(X[:, c][:, None] - X[:, c][None, :], ell, var)
    return K


def kfv_grid(ell, var, res=KFV_RES, trunc=TRUNC):
    """Cross-covariance k_fv(delta) between the implicit field and the normal field.

    k_fv_c(delta) = sum_n n_c rho(n) / |n|^2 sin(n . delta), evaluated on a
    res^3 grid of delta in [0, 2pi)^3 by one inverse FFT per component.
    Returns the grid (res, res, res, 3) in float32 and the prior variance
    var_f of the field.
    """
    ns = np.arange(-trunc, trunc + 1)
    r = rho1d(ns.astype(float), ell, var)
    rho3 = r[:, None, None] * r[None, :, None] * r[None, None, :]
    n1, n2, n3 = np.meshgrid(ns, ns, ns, indexing="ij")
    nsq = (n1**2 + n2**2 + n3**2).astype(float)
    nsq0 = np.where(nsq > 0, nsq, 1.0)
    var_f = np.where(nsq > 0, rho3 / nsq0, 0.0).sum()
    grid = np.empty((res, res, res, 3), dtype=np.float32)
    for c, ni in enumerate((n1, n2, n3)):
        # one single-precision complex volume at a time keeps the peak memory at a single component
        F = np.zeros((res, res, res), dtype=np.complex64)
        F[np.ix_(ns % res, ns % res, ns % res)] = np.where(nsq > 0, ni * rho3 / nsq0, 0.0)
        grid[..., c] = np.fft.ifftn(F).imag
        grid[..., c] *= res**3
        del F
    return grid, float(var_f)
