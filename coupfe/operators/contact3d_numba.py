"""Optional numba contact narrow-phase kernels.

These @njit kernels (explicit scalar arithmetic) evaluate the vertex-face and
edge-edge cubic barrier with both Coulomb friction laws of ``contact3d.py``. The
per-pair loop is branch-heavy; @njit removes its Python dispatch overhead. The NumPy
functions in ``contact3d.py`` are the implementation reference: changes should
add or run parity checks over representative feature geometry and compare within
a documented numerical tolerance (the tests use a relative 1e-12). The LBVH
broad phase is implemented separately.

This is a modified numba translation of the corresponding CoupFE NumPy
adaptation. Upstream provenance and licensing are recorded in ``NOTICE``.
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _pe_coeff(p, e0, e1):
    """Closest-point weights (w0, w1) of p on segment e0-e1 (UNCLAMPED t) — matches point_edge_coeff."""
    rx = e1[0] - e0[0]; ry = e1[1] - e0[1]; rz = e1[2] - e0[2]
    d = rx * rx + ry * ry + rz * rz
    if d > 0.0:
        t = (rx * (p[0] - e0[0]) + ry * (p[1] - e0[1]) + rz * (p[2] - e0[2])) / d
        return 1.0 - t, t
    return 0.5, 0.5


@njit(cache=True)
def _pt_coeff(p, t0, t1, t2):
    """Barycentric weights of p's closest point on the triangle plane; degenerate → longest edge.
    Matches point_triangle_coeff; cross products retain thin-triangle area."""
    r0x = t1[0] - t0[0]; r0y = t1[1] - t0[1]; r0z = t1[2] - t0[2]
    r1x = t2[0] - t0[0]; r1y = t2[1] - t0[1]; r1z = t2[2] - t0[2]
    px = p[0] - t0[0]; py = p[1] - t0[1]; pz = p[2] - t0[2]
    nx = r0y * r1z - r0z * r1y
    ny = r0z * r1x - r0x * r1z
    nz = r0x * r1y - r0y * r1x
    det = nx * nx + ny * ny + nz * nz
    if det > 0.0:
        u = ((py * r1z - pz * r1y) * nx + (pz * r1x - px * r1z) * ny
             + (px * r1y - py * r1x) * nz) / det
        v = ((r0y * pz - r0z * py) * nx + (r0z * px - r0x * pz) * ny
             + (r0x * py - r0y * px) * nz) / det
        return 1.0 - u - v, u, v
    # degenerate triangle → longest edge
    e0l = (t1[0]-t0[0])**2 + (t1[1]-t0[1])**2 + (t1[2]-t0[2])**2
    e1l = (t2[0]-t1[0])**2 + (t2[1]-t1[1])**2 + (t2[2]-t1[2])**2
    e2l = (t0[0]-t2[0])**2 + (t0[1]-t2[1])**2 + (t0[2]-t2[2])**2
    if e0l >= e1l and e0l >= e2l:
        w0, w1 = _pe_coeff(p, t0, t1); return w0, w1, 0.0
    if e1l >= e2l:
        w0, w1 = _pe_coeff(p, t1, t2); return 0.0, w0, w1
    w0, w1 = _pe_coeff(p, t2, t0); return w1, 0.0, w0


@njit(cache=True)
def _pt_closest_feature_nb(p, t0, t1, t2):
    """Exact face/boundary minimum; same tie order as numpy."""
    r0x = t1[0]-t0[0]; r0y = t1[1]-t0[1]; r0z = t1[2]-t0[2]
    r1x = t2[0]-t0[0]; r1y = t2[1]-t0[1]; r1z = t2[2]-t0[2]
    nx = r0y*r1z-r0z*r1y; ny = r0z*r1x-r0x*r1z; nz = r0x*r1y-r0y*r1x
    c0, c1, c2 = _pt_coeff(p, t0, t1, t2)
    if nx*nx + ny*ny + nz*nz > 0.0 and min(c0, c1, c2) >= 0.0 and max(c0, c1, c2) <= 1.0:
        return c0, c1, c2, 0, -1, -1
    pts = (t0, t1, t2)
    best_d = np.inf
    w0, w1, w2 = 1.0, 0.0, 0.0
    kind, i0, i1 = 2, 0, -1
    for i in range(3):
        j = (i + 1) % 3
        a, b = pts[i], pts[j]
        ex = b[0]-a[0]; ey = b[1]-a[1]; ez = b[2]-a[2]
        px = p[0]-a[0]; py = p[1]-a[1]; pz = p[2]-a[2]
        l2 = ex*ex + ey*ey + ez*ez
        t = min(1.0, max(0.0, (ex*px + ey*py + ez*pz) / l2)) if l2 > 0.0 else 0.0
        dx = px-t*ex; dy = py-t*ey; dz = pz-t*ez
        d2 = dx*dx + dy*dy + dz*dz
        if d2 < best_d:
            if i == 0:
                w0, w1, w2 = 1.0-t, t, 0.0
            elif i == 1:
                w0, w1, w2 = 0.0, 1.0-t, t
            else:
                w0, w1, w2 = t, 0.0, 1.0-t
            if t <= 0.0:
                kind, i0, i1 = 2, i, -1
            elif t >= 1.0:
                kind, i0, i1 = 2, j, -1
            else:
                kind, i0, i1 = 1, i, j
            best_d = d2
    return w0, w1, w2, kind, i0, i1


@njit(cache=True)
def _pt_coeff_unclassified(p, t0, t1, t2):
    c0, c1, c2, _kind, _i0, _i1 = _pt_closest_feature_nb(p, t0, t1, t2)
    return c0, c1, c2


@njit(cache=True)
def _vf_branch_nb(p, t0, t1, t2):
    _c0, _c1, _c2, kind, i0, i1 = _pt_closest_feature_nb(p, t0, t1, t2)
    return kind, i0, i1


@njit(cache=True)
def _vf_res_on_branch_c(Xc, kind, i0, i1, dhat, kappa, out):
    """Barrier NORMAL residual, complex-safe, on the frozen branch.
    ``Xc`` complex128(12) = [p, t0, t1, t2]; result into ``out`` (12,)."""
    w0 = 0.0 + 0.0j; w1 = 0.0 + 0.0j; w2 = 0.0 + 0.0j
    if kind == 2:                                        # vertex i0
        if i0 == 0:
            w0 = 1.0 + 0.0j
        elif i0 == 1:
            w1 = 1.0 + 0.0j
        else:
            w2 = 1.0 + 0.0j
    elif kind == 1:                                      # edge i0-i1
        bi = 3 + 3 * i0; bj = 3 + 3 * i1
        ex = Xc[bj] - Xc[bi]; ey = Xc[bj+1] - Xc[bi+1]; ez = Xc[bj+2] - Xc[bi+2]
        s_ = (ex * (Xc[0] - Xc[bi]) + ey * (Xc[1] - Xc[bi+1])
              + ez * (Xc[2] - Xc[bi+2])) / (ex * ex + ey * ey + ez * ez)
        wi = 1.0 - s_
        if i0 == 0:
            w0 = wi
        elif i0 == 1:
            w1 = wi
        else:
            w2 = wi
        if i1 == 0:
            w0 = s_
        elif i1 == 1:
            w1 = s_
        else:
            w2 = s_
    else:                                                # interior: cross-product plane solve
        r0x = Xc[6] - Xc[3]; r0y = Xc[7] - Xc[4]; r0z = Xc[8] - Xc[5]
        r1x = Xc[9] - Xc[3]; r1y = Xc[10] - Xc[4]; r1z = Xc[11] - Xc[5]
        px = Xc[0] - Xc[3]; py = Xc[1] - Xc[4]; pz = Xc[2] - Xc[5]
        nx = r0y * r1z - r0z * r1y
        ny = r0z * r1x - r0x * r1z
        nz = r0x * r1y - r0y * r1x
        det = nx * nx + ny * ny + nz * nz
        u = ((py * r1z - pz * r1y) * nx + (pz * r1x - px * r1z) * ny
             + (px * r1y - py * r1x) * nz) / det
        v = ((r0y * pz - r0z * py) * nx + (r0z * px - r0x * pz) * ny
             + (r0x * py - r0y * px) * nz) / det
        w0 = 1.0 - u - v; w1 = u; w2 = v
    gvx = Xc[0] - (w0 * Xc[3] + w1 * Xc[6] + w2 * Xc[9])
    gvy = Xc[1] - (w0 * Xc[4] + w1 * Xc[7] + w2 * Xc[10])
    gvz = Xc[2] - (w0 * Xc[5] + w1 * Xc[8] + w2 * Xc[11])
    d = np.sqrt(gvx * gvx + gvy * gvy + gvz * gvz)       # complex sqrt (√Σv²)
    nx = gvx / d; ny = gvy / d; nz = gvz / d
    g = dhat - d
    f = -(kappa * g * g)
    out[0] = f * nx; out[1] = f * ny; out[2] = f * nz
    out[3] = f * (-w0 * nx); out[4] = f * (-w0 * ny); out[5] = f * (-w0 * nz)
    out[6] = f * (-w1 * nx); out[7] = f * (-w1 * ny); out[8] = f * (-w1 * nz)
    out[9] = f * (-w2 * nx); out[10] = f * (-w2 * ny); out[11] = f * (-w2 * nz)


@njit(cache=True)
def _feature_rot_nb(nx, ny, nz, n0x, n0y, n0z,
                    e1x, e1y, e1z, e2x, e2y, e2z, e3x, e3y, e3z,
                    f1x, f1y, f1z, f2x, f2y, f2z, f3x, f3y, f3z):
    """numba twin of ``contact3d.feature_rotation`` for up to three edges (a zero edge adds nothing): the current
    normal ``n`` and edges ``e*`` (float64 or complex128), the step-start ``n0`` and ``f*`` (float64).  Returns
    Q = R_s R_t row-major (9 values)."""
    vx = n0y * nz - n0z * ny
    vy = n0z * nx - n0x * nz
    vz = n0x * ny - n0y * nx
    c = n0x * nx + n0y * ny + n0z * nz
    flip = c.real < 0.0
    if flip:
        vx, vy, vz, c = -vx, -vy, -vz, -c
    f = 1.0 / (1.0 + c)
    t00 = c + vx * vx * f; t01 = -vz + vx * vy * f; t02 = vy + vx * vz * f
    t10 = vz + vy * vx * f; t11 = c + vy * vy * f; t12 = -vx + vy * vz * f
    t20 = -vy + vz * vx * f; t21 = vx + vz * vy * f; t22 = c + vz * vz * f
    if flip:
        # Compose with the half-turn about a = unit(n0 x e), e the axis least aligned with n0.
        ax = abs(n0x); ay = abs(n0y); az = abs(n0z)
        if ax <= ay and ax <= az:
            gx = 0.0; gy = n0z; gz = -n0y
        elif ay <= az:
            gx = -n0z; gy = 0.0; gz = n0x
        else:
            gx = n0y; gy = -n0x; gz = 0.0
        gl = np.sqrt(gx * gx + gy * gy + gz * gz)
        gx /= gl; gy /= gl; gz /= gl
        # Right multiply by 2 a a^T - I.
        h0 = 2.0 * (t00 * gx + t01 * gy + t02 * gz)
        h1 = 2.0 * (t10 * gx + t11 * gy + t12 * gz)
        h2 = 2.0 * (t20 * gx + t21 * gy + t22 * gz)
        t00 = h0 * gx - t00; t01 = h0 * gy - t01; t02 = h0 * gz - t02
        t10 = h1 * gx - t10; t11 = h1 * gy - t11; t12 = h1 * gz - t12
        t20 = h2 * gx - t20; t21 = h2 * gy - t21; t22 = h2 * gz - t22
    S = 0.0 * nx
    Cc = 0.0 * nx
    for k in range(3):
        if k == 0:
            ex = e1x; ey = e1y; ez = e1z; gx = f1x; gy = f1y; gz = f1z
        elif k == 1:
            ex = e2x; ey = e2y; ez = e2z; gx = f2x; gy = f2y; gz = f2z
        else:
            ex = e3x; ey = e3y; ez = e3z; gx = f3x; gy = f3y; gz = f3z
        d0 = gx * n0x + gy * n0y + gz * n0z
        px0 = gx - d0 * n0x; py0 = gy - d0 * n0y; pz0 = gz - d0 * n0z
        qx = t00 * px0 + t01 * py0 + t02 * pz0
        qy = t10 * px0 + t11 * py0 + t12 * pz0
        qz = t20 * px0 + t21 * py0 + t22 * pz0
        dd = ex * nx + ey * ny + ez * nz
        px = ex - dd * nx; py = ey - dd * ny; pz = ez - dd * nz
        Cc += qx * px + qy * py + qz * pz
        S += nx * (qy * pz - qz * py) + ny * (qz * px - qx * pz) + nz * (qx * py - qy * px)
    h = np.sqrt(S * S + Cc * Cc)
    cs = 1.0 + 0.0 * nx
    sn = 0.0 * nx
    if h.real > 1e-300:
        cs = Cc / h
        sn = S / h
    oc = 1.0 - cs
    s00 = cs + oc * nx * nx; s01 = -sn * nz + oc * nx * ny; s02 = sn * ny + oc * nx * nz
    s10 = sn * nz + oc * ny * nx; s11 = cs + oc * ny * ny; s12 = -sn * nx + oc * ny * nz
    s20 = -sn * ny + oc * nz * nx; s21 = sn * nx + oc * nz * ny; s22 = cs + oc * nz * nz
    return (s00 * t00 + s01 * t10 + s02 * t20, s00 * t01 + s01 * t11 + s02 * t21, s00 * t02 + s01 * t12 + s02 * t22,
            s10 * t00 + s11 * t10 + s12 * t20, s10 * t01 + s11 * t11 + s12 * t21, s10 * t02 + s11 * t12 + s12 * t22,
            s20 * t00 + s21 * t10 + s22 * t20, s20 * t01 + s21 * t11 + s22 * t21, s20 * t02 + s21 * t12 + s22 * t22)


@njit(cache=True)
def _face_rot_nb(ax, ay, az, bx, by, bz, cx, cy, cz, a0x, a0y, a0z, b0x, b0y, b0z, c0x, c0y, c0z):
    """numba twin of ``contact3d.face_rotation``: triangle A, B, C now (float64 or complex128) and at the step
    start (float64); normals unit((B - A) x (C - A)), edges B - A, C - B, A - C."""
    e1x = bx - ax; e1y = by - ay; e1z = bz - az
    e2x = cx - bx; e2y = cy - by; e2z = cz - bz
    e3x = ax - cx; e3y = ay - cy; e3z = az - cz
    mx = -(e1y * e3z - e1z * e3y); my = -(e1z * e3x - e1x * e3z); mz = -(e1x * e3y - e1y * e3x)
    ml = np.sqrt(mx * mx + my * my + mz * mz)
    f1x = b0x - a0x; f1y = b0y - a0y; f1z = b0z - a0z
    f2x = c0x - b0x; f2y = c0y - b0y; f2z = c0z - b0z
    f3x = a0x - c0x; f3y = a0y - c0y; f3z = a0z - c0z
    m0x = -(f1y * f3z - f1z * f3y); m0y = -(f1z * f3x - f1x * f3z); m0z = -(f1x * f3y - f1y * f3x)
    m0l = np.sqrt(m0x * m0x + m0y * m0y + m0z * m0z)
    if not (ml.real > 0.0 and m0l > 0.0):              # a degenerate (zero-area) face: no rotation
        one = 1.0 + 0.0 * mx
        zero = 0.0 * mx
        return (one, zero, zero, zero, one, zero, zero, zero, one)
    return _feature_rot_nb(mx / ml, my / ml, mz / ml, m0x / m0l, m0y / m0l, m0z / m0l,
                           e1x, e1y, e1z, e2x, e2y, e2z, e3x, e3y, e3z,
                           f1x, f1y, f1z, f2x, f2y, f2z, f3x, f3y, f3z)


@njit(cache=True)
def _entry_weight_nb(g0, gap, dhat):
    """numba twin of ``contact3d.entry_weight`` (complex-safe in ``gap``; clip decided on the real part).  A
    negative ``g0`` means no weight (1)."""
    one = 1.0 + 0.0 * gap
    if not g0 > dhat:
        return one
    den = g0 - gap
    if den.real > 0.0:
        tau = (g0 - dhat) / den
    else:
        tau = (g0 - dhat) * one
    if tau.real < 0.0:
        return one
    if tau.real > 1.0:
        return 0.0 * one
    return 1.0 - tau


@njit(cache=True)
def _vf_w_branch_c(Xc, kind, i0, i1):
    """Closest-point weights (w0, w1, w2) of a vertex-face pair on the frozen branch, complex-safe in ``Xc``."""
    w0 = 0.0 + 0.0j; w1 = 0.0 + 0.0j; w2 = 0.0 + 0.0j
    if kind == 2:
        if i0 == 0:
            w0 = 1.0 + 0.0j
        elif i0 == 1:
            w1 = 1.0 + 0.0j
        else:
            w2 = 1.0 + 0.0j
    elif kind == 1:
        bi = 3 + 3 * i0; bj = 3 + 3 * i1
        ex = Xc[bj] - Xc[bi]; ey = Xc[bj+1] - Xc[bi+1]; ez = Xc[bj+2] - Xc[bi+2]
        s_ = (ex * (Xc[0] - Xc[bi]) + ey * (Xc[1] - Xc[bi+1])
              + ez * (Xc[2] - Xc[bi+2])) / (ex * ex + ey * ey + ez * ez)
        wi = 1.0 - s_
        if i0 == 0:
            w0 = wi
        elif i0 == 1:
            w1 = wi
        else:
            w2 = wi
        if i1 == 0:
            w0 = s_
        elif i1 == 1:
            w1 = s_
        else:
            w2 = s_
    else:
        r0x = Xc[6] - Xc[3]; r0y = Xc[7] - Xc[4]; r0z = Xc[8] - Xc[5]
        r1x = Xc[9] - Xc[3]; r1y = Xc[10] - Xc[4]; r1z = Xc[11] - Xc[5]
        px = Xc[0] - Xc[3]; py = Xc[1] - Xc[4]; pz = Xc[2] - Xc[5]
        nx = r0y * r1z - r0z * r1y
        ny = r0z * r1x - r0x * r1z
        nz = r0x * r1y - r0y * r1x
        det = nx * nx + ny * ny + nz * nz
        u = ((py * r1z - pz * r1y) * nx + (pz * r1x - px * r1z) * ny
             + (px * r1y - py * r1x) * nz) / det
        v = ((r0y * pz - r0z * py) * nx + (r0z * px - r0x * pz) * ny
             + (r0x * py - r0y * px) * nz) / det
        w0 = 1.0 - u - v; w1 = u; w2 = v
    return w0, w1, w2


@njit(cache=True)
def _vf_full_res_on_branch_c(Xc, kind, i0, i1, dhat, kappa, mu, eps, kt, X0flat, up0, up1, up2, g0e, Qnf, has_qn,
                             slip, out):
    """Normal + Coulomb-friction residual of a vertex-face pair on the frozen branch, complex — the numba twin of
    ``contact3d._vf_full_residual`` (u* = w P(r - Q(r0 - u_prev)), Q the surface rotation, w the entry weight of a
    fresh pair from its step-start gap ``g0e``, w = 1 for ``g0e < 0``).  With ``has_qn`` the surface rotation is
    Q = sum_b w_b Qn_b (``Qnf`` (27,) the face nodes' rotations, real; the weights carry the perturbation), else
    the face's own rotation.  ``X0flat`` (12,) and ``up*`` (the carried elastic slip; the force / k_t for the
    fixed-stiffness law) are real step constants; ``slip`` freezes the stick/slip regime.  ``kt > 0``: the
    fixed-stiffness law, eps' = mu lam_n/kt (complex: the stick force is kt u); else eps' = eps."""
    _vf_res_on_branch_c(Xc, kind, i0, i1, dhat, kappa, out)
    w0, w1, w2 = _vf_w_branch_c(Xc, kind, i0, i1)
    gvx = Xc[0] - (w0 * Xc[3] + w1 * Xc[6] + w2 * Xc[9])
    gvy = Xc[1] - (w0 * Xc[4] + w1 * Xc[7] + w2 * Xc[10])
    gvz = Xc[2] - (w0 * Xc[5] + w1 * Xc[8] + w2 * Xc[11])
    d = np.sqrt(gvx * gvx + gvy * gvy + gvz * gvz)
    nx = gvx / d; ny = gvy / d; nz = gvz / d
    g = dhat - d
    lam_n = kappa * g * g
    c0 = 1.0 + 0.0j; c1 = -w0; c2 = -w1; c3 = -w2
    if has_qn:
        q = (w0 * Qnf[0] + w1 * Qnf[9] + w2 * Qnf[18], w0 * Qnf[1] + w1 * Qnf[10] + w2 * Qnf[19],
             w0 * Qnf[2] + w1 * Qnf[11] + w2 * Qnf[20], w0 * Qnf[3] + w1 * Qnf[12] + w2 * Qnf[21],
             w0 * Qnf[4] + w1 * Qnf[13] + w2 * Qnf[22], w0 * Qnf[5] + w1 * Qnf[14] + w2 * Qnf[23],
             w0 * Qnf[6] + w1 * Qnf[15] + w2 * Qnf[24], w0 * Qnf[7] + w1 * Qnf[16] + w2 * Qnf[25],
             w0 * Qnf[8] + w1 * Qnf[17] + w2 * Qnf[26])
    else:
        q = _face_rot_nb(Xc[3], Xc[4], Xc[5], Xc[6], Xc[7], Xc[8], Xc[9], Xc[10], Xc[11],
                         X0flat[3], X0flat[4], X0flat[5], X0flat[6], X0flat[7], X0flat[8],
                         X0flat[9], X0flat[10], X0flat[11])
    rx = c0 * Xc[0] + c1 * Xc[3] + c2 * Xc[6] + c3 * Xc[9]
    ry = c0 * Xc[1] + c1 * Xc[4] + c2 * Xc[7] + c3 * Xc[10]
    rz = c0 * Xc[2] + c1 * Xc[5] + c2 * Xc[8] + c3 * Xc[11]
    r0x = c0 * X0flat[0] + c1 * X0flat[3] + c2 * X0flat[6] + c3 * X0flat[9] - up0
    r0y = c0 * X0flat[1] + c1 * X0flat[4] + c2 * X0flat[7] + c3 * X0flat[10] - up1
    r0z = c0 * X0flat[2] + c1 * X0flat[5] + c2 * X0flat[8] + c3 * X0flat[11] - up2
    dx = rx - (q[0] * r0x + q[1] * r0y + q[2] * r0z)
    dy = ry - (q[3] * r0x + q[4] * r0y + q[5] * r0z)
    dz = rz - (q[6] * r0x + q[7] * r0y + q[8] * r0z)
    dn = dx * nx + dy * ny + dz * nz
    we = _entry_weight_nb(g0e, d, dhat)
    p0 = we * (dx - dn * nx); p1 = we * (dy - dn * ny); p2 = we * (dz - dn * nz)
    if slip:
        lam = mu * lam_n / np.sqrt(p0 * p0 + p1 * p1 + p2 * p2)
    elif kt > 0.0:
        lam = kt + 0.0j                                 # the stick force is kt u (also where lam_n is zero)
    else:
        lam = mu * lam_n / eps
    out[0] += c0 * lam * p0; out[1] += c0 * lam * p1; out[2] += c0 * lam * p2
    out[3] += c1 * lam * p0; out[4] += c1 * lam * p1; out[5] += c1 * lam * p2
    out[6] += c2 * lam * p0; out[7] += c2 * lam * p1; out[8] += c2 * lam * p2
    out[9] += c3 * lam * p0; out[10] += c3 * lam * p1; out[11] += c3 * lam * p2


@njit(cache=True)
def vf_exact_full_tangent_nb(Xr, kind, i0, i1, dhat, kappa, mu, eps, kt, X0flat, up0, up1, up2, g0e, Qnf, has_qn,
                             slip):
    """Exact ∂(R_normal + R_friction)/∂X (12,12) by complex-step of the
    frozen branch + frozen stick/slip regime (h=1e-30, matches the numpy oracle)."""
    J = np.zeros((12, 12))
    Xc = np.zeros(12, dtype=np.complex128)
    out = np.zeros(12, dtype=np.complex128)
    h = 1.0e-30
    for j in range(12):
        for r in range(12):
            Xc[r] = complex(Xr[r], h if r == j else 0.0)
        _vf_full_res_on_branch_c(Xc, kind, i0, i1, dhat, kappa, mu, eps, kt, X0flat, up0, up1, up2, g0e, Qnf,
                                 has_qn, slip, out)
        for r in range(12):
            J[r, j] = out[r].imag / h
    return J


@njit(cache=True)
def vf_exact_tangent_nb(Xr, kind, i0, i1, dhat, kappa):
    """Exact ∂R_normal/∂X (12,12) by complex-step of the frozen branch
    (h=1e-30, same as the numpy oracle).  Indefinite on clamped branches BY
    DESIGN — consistency, not definiteness, is the requirement."""
    J = np.zeros((12, 12))
    Xc = np.zeros(12, dtype=np.complex128)
    out = np.zeros(12, dtype=np.complex128)
    h = 1.0e-30
    for j in range(12):
        for r in range(12):
            Xc[r] = complex(Xr[r], h if r == j else 0.0)
        _vf_res_on_branch_c(Xc, kind, i0, i1, dhat, kappa, out)
        for r in range(12):
            J[r, j] = out[r].imag / h
    return J


@njit(cache=True)
def _tri_barrier_core_nb(P, A, B, C, dhat, kappa, mu, eps, kt, X0, uel, fresh, Qn, has_qn, has_fric,
                         exact_tangent, exact_friction_tangent):
    """The batched vertex-face kernel behind :func:`tri_barrier_eval_nb` (see there).  Returns R (n_pair,12),
    K (n_pair,12,12), active (n_pair,) and the committed elastic slip (n_pair,3).  ``kt > 0`` selects the
    fixed-stiffness law (eps' = mu lam_n/kt per pair, ``uel`` = the carried force / kt); else eps' = eps."""
    n_pair = P.shape[0]
    R = np.zeros((n_pair, 12))
    K = np.zeros((n_pair, 12, 12))
    active = np.zeros(n_pair, dtype=np.bool_)
    ucom = np.zeros((n_pair, 3))
    grad = np.empty(12)
    cc = np.empty(4)
    nvec = np.empty(3)
    Xr = np.empty(12)
    X0f = np.empty(12)
    Qnf = np.zeros(27)
    for i in range(n_pair):
        w0, w1, w2 = _pt_coeff_unclassified(P[i], A[i], B[i], C[i])
        clx = w0 * A[i, 0] + w1 * B[i, 0] + w2 * C[i, 0]
        cly = w0 * A[i, 1] + w1 * B[i, 1] + w2 * C[i, 1]
        clz = w0 * A[i, 2] + w1 * B[i, 2] + w2 * C[i, 2]
        gx = P[i, 0] - clx; gy = P[i, 1] - cly; gz = P[i, 2] - clz
        gap = np.sqrt(gx * gx + gy * gy + gz * gz)
        if gap >= dhat or gap == 0.0:
            continue
        active[i] = True
        nvec[0] = gx / gap; nvec[1] = gy / gap; nvec[2] = gz / gap
        g = dhat - gap
        cc[0] = 1.0; cc[1] = -w0; cc[2] = -w1; cc[3] = -w2
        for b in range(4):
            for a in range(3):
                grad[3 * b + a] = cc[b] * nvec[a]
        sgg = kappa * g * g
        # rank-1 part of dR/dX (n, w frozen).  The distance CURVATURE term -kappa g^2 grad^2(d) is left out;
        # exact_tangent includes it.
        tsg = 2.0 * kappa * g
        for r in range(12):
            R[i, r] = -sgg * grad[r]
        for a in range(3):
            Xr[a] = P[i, a]; Xr[3 + a] = A[i, a]
            Xr[6 + a] = B[i, a]; Xr[9 + a] = C[i, a]
        if exact_tangent:
            kind, i0, i1 = _vf_branch_nb(P[i], A[i], B[i], C[i])
            K[i] = vf_exact_tangent_nb(Xr, kind, i0, i1, dhat, kappa)
        else:
            for r in range(12):
                for cidx in range(12):
                    K[i, r, cidx] = tsg * grad[r] * grad[cidx]
        if not has_fric:
            continue
        for a in range(3):
            X0f[a] = X0[i, 0, a]; X0f[3 + a] = X0[i, 1, a]
            X0f[6 + a] = X0[i, 2, a]; X0f[9 + a] = X0[i, 3, a]
        # a fresh pair (new contact): zero carried slip and the entry weight from its step-start gap
        up0 = uel[i, 0]; up1 = uel[i, 1]; up2 = uel[i, 2]
        g0e = -1.0
        we = 1.0
        if fresh[i]:
            up0 = 0.0; up1 = 0.0; up2 = 0.0
            s0, s1, s2 = _pt_coeff_unclassified(X0[i, 0], X0[i, 1], X0[i, 2], X0[i, 3])
            hx = X0f[0] - (s0 * X0f[3] + s1 * X0f[6] + s2 * X0f[9])
            hy = X0f[1] - (s0 * X0f[4] + s1 * X0f[7] + s2 * X0f[10])
            hz = X0f[2] - (s0 * X0f[5] + s1 * X0f[8] + s2 * X0f[11])
            g0e = np.sqrt(hx * hx + hy * hy + hz * hz)
            we = _entry_weight_nb(g0e, gap, dhat)
        if has_qn:
            # the surface rotation interpolated from the face nodes' rotations (contact3d.surface_nodal_rotations)
            for b in range(3):
                for r in range(9):
                    Qnf[9 * b + r] = Qn[i, b, r // 3, r % 3]
            q = (w0 * Qnf[0] + w1 * Qnf[9] + w2 * Qnf[18], w0 * Qnf[1] + w1 * Qnf[10] + w2 * Qnf[19],
                 w0 * Qnf[2] + w1 * Qnf[11] + w2 * Qnf[20], w0 * Qnf[3] + w1 * Qnf[12] + w2 * Qnf[21],
                 w0 * Qnf[4] + w1 * Qnf[13] + w2 * Qnf[22], w0 * Qnf[5] + w1 * Qnf[14] + w2 * Qnf[23],
                 w0 * Qnf[6] + w1 * Qnf[15] + w2 * Qnf[24], w0 * Qnf[7] + w1 * Qnf[16] + w2 * Qnf[25],
                 w0 * Qnf[8] + w1 * Qnf[17] + w2 * Qnf[26])
        else:
            q = _face_rot_nb(A[i, 0], A[i, 1], A[i, 2], B[i, 0], B[i, 1], B[i, 2], C[i, 0], C[i, 1], C[i, 2],
                             X0f[3], X0f[4], X0f[5], X0f[6], X0f[7], X0f[8], X0f[9], X0f[10], X0f[11])
        # u* = P (r - Q (r0 - u_prev)), r = sum cc_b x_b, r0 = sum cc_b X0_b (contact3d.objective_slip)
        rx = cc[0] * P[i, 0] + cc[1] * A[i, 0] + cc[2] * B[i, 0] + cc[3] * C[i, 0]
        ry = cc[0] * P[i, 1] + cc[1] * A[i, 1] + cc[2] * B[i, 1] + cc[3] * C[i, 1]
        rz = cc[0] * P[i, 2] + cc[1] * A[i, 2] + cc[2] * B[i, 2] + cc[3] * C[i, 2]
        r0x = cc[0] * X0f[0] + cc[1] * X0f[3] + cc[2] * X0f[6] + cc[3] * X0f[9] - up0
        r0y = cc[0] * X0f[1] + cc[1] * X0f[4] + cc[2] * X0f[7] + cc[3] * X0f[10] - up1
        r0z = cc[0] * X0f[2] + cc[1] * X0f[5] + cc[2] * X0f[8] + cc[3] * X0f[11] - up2
        dx0 = rx - (q[0] * r0x + q[1] * r0y + q[2] * r0z)
        dx1 = ry - (q[3] * r0x + q[4] * r0y + q[5] * r0z)
        dx2 = rz - (q[6] * r0x + q[7] * r0y + q[8] * r0z)
        dn = dx0 * nvec[0] + dx1 * nvec[1] + dx2 * nvec[2]
        p0 = we * (dx0 - dn * nvec[0]); p1 = we * (dx1 - dn * nvec[1]); p2 = we * (dx2 - dn * nvec[2])
        ut = np.sqrt(p0 * p0 + p1 * p1 + p2 * p2)
        # radial return (contact3d._coulomb_update): lam = mu lam_n/max(eps', ut); beta = lam when sliding;
        # eps' = mu lam_n/kt for the fixed-stiffness law (stick force kt u), else eps
        eps_i = mu * sgg / kt if kt > 0.0 else eps
        denom = eps_i if eps_i > ut else ut
        lam = kt if (kt > 0.0 and ut <= eps_i) else mu * sgg / denom
        beta = lam if ut > eps_i else 0.0
        if ut > eps_i:
            ucom[i, 0] = eps_i * p0 / ut; ucom[i, 1] = eps_i * p1 / ut; ucom[i, 2] = eps_i * p2 / ut
        else:
            ucom[i, 0] = p0; ucom[i, 1] = p1; ucom[i, 2] = p2
        for b in range(4):
            R[i, 3 * b + 0] += cc[b] * lam * p0
            R[i, 3 * b + 1] += cc[b] * lam * p1
            R[i, 3 * b + 2] += cc[b] * lam * p2
        if exact_friction_tangent:
            # the FULL consistent tangent (normal+friction
            # complex-stepped together, stick/slip regime frozen from the real
            # ut) REPLACES K for this pair (numpy-oracle semantics)
            kind, i0, i1 = _vf_branch_nb(P[i], A[i], B[i], C[i])
            K[i] = vf_exact_full_tangent_nb(Xr, kind, i0, i1, dhat, kappa, mu, eps, kt, X0f,
                                            up0, up1, up2, g0e, Qnf, has_qn, ut > eps_i)
        else:
            uh0 = p0 / ut if ut > 0.0 else 0.0
            uh1 = p1 / ut if ut > 0.0 else 0.0
            uh2 = p2 / ut if ut > 0.0 else 0.0
            uh = (uh0, uh1, uh2)
            for b in range(4):
                for d in range(4):
                    ccd = we * cc[b] * cc[d]
                    for a in range(3):
                        for e in range(3):
                            pp = (1.0 if a == e else 0.0) - nvec[a] * nvec[e]
                            K[i, 3 * b + a, 3 * d + e] += ccd * (lam * pp - beta * uh[a] * uh[e])
    return R, K, active, ucom


def _friction_call_args(name, n_pair, mu, eps, has_fric, has_mass, uel_prev, fresh, friction_c1, friction_kt,
                        ft_prev, return_uel, return_ft):
    """Validated inputs of a raw kernel call.  The law follows ``friction_kt`` (as the numpy oracle):
    given, the fixed-stiffness law with the carried force ``ft_prev`` (``return_ft``); absent, the pressure-scaled
    law with the carried elastic slip ``uel_prev`` (``return_uel``) and ``eps > 0``.  ``X0`` is the plain
    step-start stencil, so the removed per-step law cannot be run by accident.  ``has_mass`` (the removed barrier
    mass), ``mu > 0`` without friction, the removed C1 mollifier, the state of the other law and a missing state
    raise.  Returns ``(uel, fresh, kt)``: the carried elastic slip (the force / k_t for the fixed-stiffness law)
    and ``kt`` (0 for the pressure-scaled law)."""
    from coupfe.operators.contact3d import (C1_REMOVED_MSG, MASS_REMOVED_MSG, REMOVED_FRICTION_MSG,
                                            check_friction_eps)
    if has_mass:
        raise ValueError(f"{name}: " + MASS_REMOVED_MSG)
    if friction_c1:
        raise ValueError(C1_REMOVED_MSG)
    if friction_kt is None and (ft_prev is not None or return_ft):
        raise ValueError(f"{name}: ft_prev/return_ft are the carried force of the fixed-stiffness law: pass "
                         "friction_kt")
    if friction_kt is not None and (uel_prev is not None or return_uel):
        raise ValueError(f"{name}: the fixed-stiffness law (friction_kt) carries the force ft_prev (return_ft), "
                         "not the elastic slip uel_prev (return_uel)")
    if mu > 0.0 and not has_fric:
        raise ValueError(f"{name}: mu > 0 with has_fric=False would drop the friction silently")
    if not (has_fric and mu > 0.0):                    # frictionless (mu == 0): the core skips friction
        return np.zeros((n_pair, 3)), np.zeros(n_pair, dtype=np.bool_), 0.0
    if friction_kt is None:
        if uel_prev is None:
            raise ValueError(f"{name}: pass the carried elastic slip uel_prev= (zeros at first contact; X0 is the "
                             "step-start stencil): " + REMOVED_FRICTION_MSG)
        check_friction_eps(eps)
        uel = np.ascontiguousarray(np.asarray(uel_prev, dtype=np.float64).reshape(n_pair, 3))
        kt = 0.0
    else:
        kt = float(friction_kt)
        if not kt > 0.0:
            raise ValueError(f"{name}: friction_kt (the fixed stick stiffness) must be > 0, got {friction_kt!r}")
        if ft_prev is None:
            raise ValueError(f"{name}: the fixed-stiffness law needs the carried force ft_prev= (zeros at first "
                             "contact): " + REMOVED_FRICTION_MSG)
        uel = np.ascontiguousarray(np.asarray(ft_prev, dtype=np.float64).reshape(n_pair, 3) / kt)
    fr = (np.zeros(n_pair, dtype=np.bool_) if fresh is None
          else np.ascontiguousarray(np.asarray(fresh, dtype=np.bool_).reshape(n_pair)))
    return uel, fr, kt


def _stencil(name, n_pair, points, X0, friction):
    """The arrays of a raw kernel call as contiguous float64 with checked shapes: the compiled code does not check
    them.  ``X0`` is read with friction only."""
    points = [np.ascontiguousarray(np.asarray(p, dtype=np.float64)) for p in points]
    if any(p.shape != (n_pair, 3) for p in points):
        raise ValueError(f"{name}: the points must all have the shape ({n_pair}, 3)")
    if not friction:
        return points, np.zeros((n_pair, 4, 3))
    X0 = np.ascontiguousarray(np.asarray(X0, dtype=np.float64))
    if X0.shape != (n_pair, 4, 3):
        raise ValueError(f"{name}: friction needs X0, the step-start stencil, with the shape ({n_pair}, 4, 3)")
    return points, X0


def tri_barrier_eval_nb(P, A, B, C, dhat, kappa, mass, mu, eps, X0, has_mass, has_fric,
                        exact_tangent=False, exact_friction_tangent=False, *, uel_prev=None, fresh=None,
                        Qn=None, return_uel=False, friction_c1=False, friction_kt=None, ft_prev=None,
                        return_ft=False):
    """numba port of contact3d.tri_barrier_eval (vertex-face cubic barrier + Coulomb friction).
    ``X0`` (n_pair,4,3), the step-start stencil, is always passed (dummy when off), gated by ``has_fric``.
    ``mass``/``has_mass`` are the slots of the removed barrier mass term (kept so that positional
    calls keep their order): pass a dummy and ``has_mass=False``; ``has_mass=True`` raises.  With friction the
    law follows ``friction_kt`` (keyword, as the numpy oracle): with it the carried force ``ft_prev`` (n_pair,3)
    is required ("coulomb_kt"; ``eps`` unused) and ``return_ft`` appends the committed force; without it the
    carried elastic slip ``uel_prev`` (n_pair,3) is required ("coulomb", with ``eps``) and ``return_uel``
    appends the committed elastic slip.  ``fresh`` (n_pair,) marks new contacts (zero carried state, entry
    weight); ``Qn`` (n_pair,3,3,3) the face nodes' rotations (the surface rotation at the contact is their
    interpolation with the contact weights; without them the face's own rotation).  ``exact_tangent`` replaces
    the rank-1 normal K with the consistent frozen-branch complex-step Jacobian (friction K still adds on top,
    same as the numpy oracle).  Returns R (n_pair,12), K (n_pair,12,12), active (n_pair,)[, committed state
    (n_pair,3)]."""
    n_pair = np.asarray(P).shape[0]
    uel, fr, kt = _friction_call_args("tri_barrier_eval_nb", n_pair, mu, eps, has_fric, has_mass, uel_prev, fresh,
                                      friction_c1, friction_kt, ft_prev, return_uel, return_ft)
    (P, A, B, C), X0 = _stencil("tri_barrier_eval_nb", n_pair, (P, A, B, C), X0, has_fric and mu > 0.0)
    qn = (np.zeros((1, 3, 3, 3)) if Qn is None
          else np.ascontiguousarray(np.asarray(Qn, dtype=np.float64).reshape(n_pair, 3, 3, 3)))
    eps_c = 0.0 if (kt > 0.0 or eps is None) else float(eps)      # eps is used by the pressure-scaled law only
    R, K, active, ucom = _tri_barrier_core_nb(P, A, B, C, dhat, kappa, mu, eps_c, kt, X0, uel, fr, qn,
                                              Qn is not None, bool(has_fric and mu > 0.0),
                                              exact_tangent, exact_friction_tangent)
    if return_ft:
        return R, K, active, kt * ucom
    return (R, K, active, ucom) if return_uel else (R, K, active)


@njit(cache=True)
def ee_pairs_nb(cand, ptr, edges, emin, emax, dhat, exclude_shared):
    """Edge-edge candidate pairs ``(i<j)`` from the LBVH CSR query: shared-vertex exclusion + AABB-to-AABB
    distance prune — the numba form of ``edge_edge_candidates._consider`` (the per-pair Python loop is the
    contact bottleneck; bit-identical superset to the numpy oracle). Two passes: count, then fill."""
    d2 = dhat * dhat
    n = ptr.shape[0] - 1
    cnt = 0
    for _pass in range(2):
        if _pass == 1:
            oi = np.empty(cnt, dtype=np.int64)
            oj = np.empty(cnt, dtype=np.int64)
            cnt = 0
        for i in range(n):
            for k in range(ptr[i], ptr[i + 1]):
                j = cand[k]
                if j <= i:
                    continue
                if exclude_shared:
                    a0 = edges[i, 0]; a1 = edges[i, 1]; b0 = edges[j, 0]; b1 = edges[j, 1]
                    if a0 == b0 or a0 == b1 or a1 == b0 or a1 == b1:
                        continue
                s2 = 0.0
                for ax in range(3):
                    g = emin[i, ax] - emax[j, ax]
                    g2 = emin[j, ax] - emax[i, ax]
                    if g2 > g:
                        g = g2
                    if g > 0.0:
                        s2 += g * g
                if s2 < d2:
                    if _pass == 1:
                        oi[cnt] = i; oj[cnt] = j
                    cnt += 1
    return oi, oj


@njit(cache=True)
def vf_drop_incident_nb(vert_ids, cand_faces, faces):
    """Self-contact incident-exclusion (numba). ``keep[m] = False`` where vertex ``vert_ids[m]`` is a
    node of candidate face ``cand_faces[m]`` — a surface vertex must not contact the faces incident to
    it (gap ≡ 0). Applied to the broad-phase pairs so BOTH the barrier closest-face and the CCD
    ``max_step`` skip them (an incident pair would otherwise pin the time-of-impact at 0)."""
    M = cand_faces.shape[0]
    keep = np.ones(M, dtype=np.bool_)
    for m in range(M):
        v = vert_ids[m]
        f = cand_faces[m]
        if v == faces[f, 0] or v == faces[f, 1] or v == faces[f, 2]:
            keep[m] = False
    return keep


@njit(cache=True)
def closest_faces_nb(pos, verts, faces, cand_flat, cand_ptr, dhat):
    """Per owned vertex, the closest candidate face (min closest-point gap) and that gap. Matches
    DeformableBarrierContact3D._closest_face over the broad-phase candidates (CSR: cand_flat / cand_ptr).
    Returns best_face (n_v,) [-1 if no candidate] and best_gap (n_v,)."""
    nv = verts.shape[0]
    best_f = np.full(nv, -1, dtype=np.int64)
    best_g = np.full(nv, np.inf)
    for vi in range(nv):
        v = verts[vi]
        for k in range(cand_ptr[vi], cand_ptr[vi + 1]):
            f = cand_flat[k]
            f0 = faces[f, 0]; f1 = faces[f, 1]; f2 = faces[f, 2]
            w0, w1, w2 = _pt_coeff_unclassified(pos[v], pos[f0], pos[f1], pos[f2])
            clx = w0 * pos[f0, 0] + w1 * pos[f1, 0] + w2 * pos[f2, 0]
            cly = w0 * pos[f0, 1] + w1 * pos[f1, 1] + w2 * pos[f2, 1]
            clz = w0 * pos[f0, 2] + w1 * pos[f1, 2] + w2 * pos[f2, 2]
            gx = pos[v, 0] - clx; gy = pos[v, 1] - cly; gz = pos[v, 2] - clz
            gap = np.sqrt(gx * gx + gy * gy + gz * gz)
            if gap < best_g[vi]:
                best_g[vi] = gap
                best_f[vi] = f
    return best_f, best_g


@njit(cache=True)
def gaps_against_faces_nb(pos, verts, face_ids, faces):
    """Closest-point gap of each vertex against its ASSIGNED face
    (``face_ids[vi]``, -1 = unassigned → gap 1e30).  The freeze-pairing
    analogue of :func:`closest_faces_nb`: no argmin, the face is fixed by the
    frozen map.  Bit-identical to recomputing the numpy `_closest_face` gap
    for the same face."""
    nv = verts.shape[0]
    g = np.full(nv, np.inf)
    for vi in range(nv):
        f = face_ids[vi]
        if f < 0:
            continue
        v = verts[vi]
        f0 = faces[f, 0]; f1 = faces[f, 1]; f2 = faces[f, 2]
        w0, w1, w2 = _pt_coeff_unclassified(pos[v], pos[f0], pos[f1], pos[f2])
        clx = w0 * pos[f0, 0] + w1 * pos[f1, 0] + w2 * pos[f2, 0]
        cly = w0 * pos[f0, 1] + w1 * pos[f1, 1] + w2 * pos[f2, 1]
        clz = w0 * pos[f0, 2] + w1 * pos[f1, 2] + w2 * pos[f2, 2]
        gx = pos[v, 0] - clx; gy = pos[v, 1] - cly; gz = pos[v, 2] - clz
        g[vi] = np.sqrt(gx * gx + gy * gy + gz * gz)
    return g


# ----------------------------------------------------------------- edge-edge barrier + ACCD (numba)
_EE_PARALLEL_SIN2 = (32 * np.finfo(np.float64).eps)**2


@njit(cache=True, inline="always")
def _ee_line_system_s(ax, ay, az, bx, by, bz, dx, dy, dz):
    """Scalar twin of contact3d._ee_line_system, for real or complex coordinates."""
    nx = ay * bz - az * by
    ny = az * bx - ax * bz
    nz = ax * by - ay * bx
    s = (dy * bz - dz * by) * nx + (dz * bx - dx * bz) * ny + (dx * by - dy * bx) * nz
    t = (dy * az - dz * ay) * nx + (dz * ax - dx * az) * ny + (dx * ay - dy * ax) * nz
    return s, t, nx * nx + ny * ny + nz * nz


@njit(cache=True)
def _ee_closest_nb(a0, a1, b0, b1):
    """Closest weights and branch (0 interior, 1 point-edge, 2 point-point)."""
    ax, ay, az = a1[0] - a0[0], a1[1] - a0[1], a1[2] - a0[2]
    bx, by, bz = b1[0] - b0[0], b1[1] - b0[1], b1[2] - b0[2]
    dx, dy, dz = b0[0] - a0[0], b0[1] - a0[1], b0[2] - a0[2]
    s, t, det = _ee_line_system_s(ax, ay, az, bx, by, bz, dx, dy, dz)
    if det > _EE_PARALLEL_SIN2 * (ax*ax + ay*ay + az*az) * (bx*bx + by*by + bz*bz):
        s, t = s / det, t / det
        if 0.0 < s < 1.0 and 0.0 < t < 1.0:
            return (1.0 - s, s, 1.0 - t, t), (0, -1, -1, -1)

    pts = (a0, a1, b0, b1)
    best_distance = np.inf
    weights = (0.0, 0.0, 0.0, 0.0)
    branch = (2, -1, -1, -1)
    for point in range(4):
        edge0 = 2 if point < 2 else 0
        edge1 = edge0 + 1
        p, e0, e1 = pts[point], pts[edge0], pts[edge1]
        ex, ey, ez = e1[0] - e0[0], e1[1] - e0[1], e1[2] - e0[2]
        dx, dy, dz = p[0] - e0[0], p[1] - e0[1], p[2] - e0[2]
        length2 = ex*ex + ey*ey + ez*ez
        ratio = min(max((dx*ex + dy*ey + dz*ez) / length2, 0.0), 1.0) if length2 > 0.0 else 0.0
        gx, gy, gz = dx - ratio*ex, dy - ratio*ey, dz - ratio*ez
        distance = gx*gx + gy*gy + gz*gz
        if distance < best_distance:
            best_distance = distance
            if point == 0:
                weights = (1.0, 0.0, 1.0 - ratio, ratio)
            elif point == 1:
                weights = (0.0, 1.0, 1.0 - ratio, ratio)
            elif point == 2:
                weights = (1.0 - ratio, ratio, 1.0, 0.0)
            else:
                weights = (1.0 - ratio, ratio, 0.0, 1.0)
            if 0.0 < ratio < 1.0:
                branch = (1, point, edge0, edge1)
            else:
                branch = (2, point, edge1 if ratio == 1.0 else edge0, -1)
    return weights, branch


@njit(cache=True)
def _ee_coeff_unclassified(ea0, ea1, eb0, eb1):
    return _ee_closest_nb(ea0, ea1, eb0, eb1)[0]


@njit(cache=True)
def _ee_branch_nb(ea0, ea1, eb0, eb1):
    return _ee_closest_nb(ea0, ea1, eb0, eb1)[1]


@njit(cache=True)
def _ee_res_on_branch_c(Xc, kind, i0, i1, i2, dhat, kappa, out):
    """EE barrier NORMAL residual on the frozen branch, complex-safe.
    ``Xc`` complex128(12) = [ea0, ea1, eb0, eb1]; result into ``out``."""
    wa0, wa1, wb0, wb1 = _ee_w_branch_c(Xc, kind, i0, i1, i2)
    gvx = (wa0*Xc[0] + wa1*Xc[3]) - (wb0*Xc[6] + wb1*Xc[9])
    gvy = (wa0*Xc[1] + wa1*Xc[4]) - (wb0*Xc[7] + wb1*Xc[10])
    gvz = (wa0*Xc[2] + wa1*Xc[5]) - (wb0*Xc[8] + wb1*Xc[11])
    d = np.sqrt(gvx*gvx + gvy*gvy + gvz*gvz)
    nx = gvx / d; ny = gvy / d; nz = gvz / d
    g = dhat - d
    f = -(kappa * g * g)
    out[0] = f * wa0 * nx; out[1] = f * wa0 * ny; out[2] = f * wa0 * nz
    out[3] = f * wa1 * nx; out[4] = f * wa1 * ny; out[5] = f * wa1 * nz
    out[6] = -f * wb0 * nx; out[7] = -f * wb0 * ny; out[8] = -f * wb0 * nz
    out[9] = -f * wb1 * nx; out[10] = -f * wb1 * ny; out[11] = -f * wb1 * nz


@njit(cache=True)
def ee_exact_tangent_nb(Xr, kind, i0, i1, i2, dhat, kappa):
    """Exact EE ∂R_normal/∂X (12,12) by complex-step of the frozen branch
    (h=1e-30, same as the numpy oracle)."""
    J = np.zeros((12, 12))
    Xc = np.zeros(12, dtype=np.complex128)
    out = np.zeros(12, dtype=np.complex128)
    h = 1.0e-30
    for j in range(12):
        for r in range(12):
            Xc[r] = complex(Xr[r], h if r == j else 0.0)
        _ee_res_on_branch_c(Xc, kind, i0, i1, i2, dhat, kappa, out)
        for r in range(12):
            J[r, j] = out[r].imag / h
    return J


@njit(cache=True)
def _ee_w_branch_c(Xc, kind, i0, i1, i2):
    """Signed closest-point weights (wa0, wa1, wb0, wb1) of an edge pair on the frozen branch, complex-safe."""
    wa0 = 0.0 + 0.0j; wa1 = 0.0 + 0.0j; wb0 = 0.0 + 0.0j; wb1 = 0.0 + 0.0j
    if kind == 2:                                        # point-point
        if i0 == 0:
            wa0 = 1.0 + 0.0j
        elif i0 == 1:
            wa1 = 1.0 + 0.0j
        elif i0 == 2:
            wb0 = 1.0 + 0.0j
        else:
            wb1 = 1.0 + 0.0j
        if i1 == 0:
            wa0 = 1.0 + 0.0j
        elif i1 == 1:
            wa1 = 1.0 + 0.0j
        elif i1 == 2:
            wb0 = 1.0 + 0.0j
        else:
            wb1 = 1.0 + 0.0j
    elif kind == 1:                                      # point vs edge
        bp = 3 * i0; be = 3 * i1; bj = 3 * i2
        ex = Xc[bj] - Xc[be]; ey = Xc[bj+1] - Xc[be+1]; ez = Xc[bj+2] - Xc[be+2]
        s_ = (ex * (Xc[bp] - Xc[be]) + ey * (Xc[bp+1] - Xc[be+1])
              + ez * (Xc[bp+2] - Xc[be+2])) / (ex * ex + ey * ey + ez * ez)
        wi = 1.0 - s_
        if i0 == 0:
            wa0 = 1.0 + 0.0j
        elif i0 == 1:
            wa1 = 1.0 + 0.0j
        elif i0 == 2:
            wb0 = 1.0 + 0.0j
        else:
            wb1 = 1.0 + 0.0j
        if i1 == 0:
            wa0 = wi
        elif i1 == 1:
            wa1 = wi
        elif i1 == 2:
            wb0 = wi
        else:
            wb1 = wi
        if i2 == 0:
            wa0 = s_
        elif i2 == 1:
            wa1 = s_
        elif i2 == 2:
            wb0 = s_
        else:
            wb1 = s_
    else:                                                # interior 2x2
        r0x = Xc[3]-Xc[0]; r0y = Xc[4]-Xc[1]; r0z = Xc[5]-Xc[2]
        r1x = Xc[9]-Xc[6]; r1y = Xc[10]-Xc[7]; r1z = Xc[11]-Xc[8]
        hx = Xc[6]-Xc[0]; hy = Xc[7]-Xc[1]; hz = Xc[8]-Xc[2]
        s, t, det = _ee_line_system_s(r0x, r0y, r0z, r1x, r1y, r1z, hx, hy, hz)
        x0, x1 = s / det, t / det
        wa0 = 1.0 - x0; wa1 = x0; wb0 = 1.0 - x1; wb1 = x1
    return wa0, wa1, wb0, wb1


@njit(cache=True)
def _ee_full_res_on_branch_c(Xc, kind, i0, i1, i2, dhat, kappa, mu, eps, kt, X0flat,
                             n0x, n0y, n0z, up0, up1, up2, g0e, slip, out):
    """Normal + Coulomb-friction residual of an edge pair on the frozen branch, complex — the numba twin of
    ``contact3d._ee_full_residual`` (Q the edge-pair rotation; ``n0`` the step-start contact normal; ``kt > 0``
    the fixed-stiffness law, as :func:`_vf_full_res_on_branch_c`)."""
    _ee_res_on_branch_c(Xc, kind, i0, i1, i2, dhat, kappa, out)
    wa0, wa1, wb0, wb1 = _ee_w_branch_c(Xc, kind, i0, i1, i2)
    gvx = (wa0*Xc[0] + wa1*Xc[3]) - (wb0*Xc[6] + wb1*Xc[9])
    gvy = (wa0*Xc[1] + wa1*Xc[4]) - (wb0*Xc[7] + wb1*Xc[10])
    gvz = (wa0*Xc[2] + wa1*Xc[5]) - (wb0*Xc[8] + wb1*Xc[11])
    d = np.sqrt(gvx*gvx + gvy*gvy + gvz*gvz)
    nx = gvx / d; ny = gvy / d; nz = gvz / d
    g = dhat - d
    lam_n = kappa * g * g
    c0 = wa0; c1 = wa1; c2 = -wb0; c3 = -wb1
    z = 0.0 * nx
    q = _feature_rot_nb(nx, ny, nz, n0x, n0y, n0z,
                        Xc[3] - Xc[0], Xc[4] - Xc[1], Xc[5] - Xc[2], Xc[9] - Xc[6], Xc[10] - Xc[7], Xc[11] - Xc[8],
                        z, z, z,
                        X0flat[3] - X0flat[0], X0flat[4] - X0flat[1], X0flat[5] - X0flat[2],
                        X0flat[9] - X0flat[6], X0flat[10] - X0flat[7], X0flat[11] - X0flat[8], 0.0, 0.0, 0.0)
    rx = c0 * Xc[0] + c1 * Xc[3] + c2 * Xc[6] + c3 * Xc[9]
    ry = c0 * Xc[1] + c1 * Xc[4] + c2 * Xc[7] + c3 * Xc[10]
    rz = c0 * Xc[2] + c1 * Xc[5] + c2 * Xc[8] + c3 * Xc[11]
    r0x = c0 * X0flat[0] + c1 * X0flat[3] + c2 * X0flat[6] + c3 * X0flat[9] - up0
    r0y = c0 * X0flat[1] + c1 * X0flat[4] + c2 * X0flat[7] + c3 * X0flat[10] - up1
    r0z = c0 * X0flat[2] + c1 * X0flat[5] + c2 * X0flat[8] + c3 * X0flat[11] - up2
    dx = rx - (q[0] * r0x + q[1] * r0y + q[2] * r0z)
    dy = ry - (q[3] * r0x + q[4] * r0y + q[5] * r0z)
    dz = rz - (q[6] * r0x + q[7] * r0y + q[8] * r0z)
    dn = dx * nx + dy * ny + dz * nz
    we = _entry_weight_nb(g0e, d, dhat)
    p0 = we * (dx - dn * nx); p1 = we * (dy - dn * ny); p2 = we * (dz - dn * nz)
    if slip:
        lam = mu * lam_n / np.sqrt(p0 * p0 + p1 * p1 + p2 * p2)
    elif kt > 0.0:
        lam = kt + 0.0j                                 # the stick force is kt u (also where lam_n is zero)
    else:
        lam = mu * lam_n / eps
    out[0] += c0 * lam * p0; out[1] += c0 * lam * p1; out[2] += c0 * lam * p2
    out[3] += c1 * lam * p0; out[4] += c1 * lam * p1; out[5] += c1 * lam * p2
    out[6] += c2 * lam * p0; out[7] += c2 * lam * p1; out[8] += c2 * lam * p2
    out[9] += c3 * lam * p0; out[10] += c3 * lam * p1; out[11] += c3 * lam * p2


@njit(cache=True)
def ee_exact_full_tangent_nb(Xr, kind, i0, i1, i2, dhat, kappa, mu, eps, kt, X0flat,
                             n0x, n0y, n0z, up0, up1, up2, g0e, slip):
    """Exact EE ∂(R_normal + R_friction)/∂X (12,12) by complex step of the frozen branch and stick/slip regime
    (h=1e-30, same as the numpy oracle ``contact3d.ee_exact_full_tangent``)."""
    J = np.zeros((12, 12))
    Xc = np.zeros(12, dtype=np.complex128)
    out = np.zeros(12, dtype=np.complex128)
    h = 1.0e-30
    for j in range(12):
        for r in range(12):
            Xc[r] = complex(Xr[r], h if r == j else 0.0)
        _ee_full_res_on_branch_c(Xc, kind, i0, i1, i2, dhat, kappa, mu, eps, kt, X0flat,
                                 n0x, n0y, n0z, up0, up1, up2, g0e, slip, out)
        for r in range(12):
            J[r, j] = out[r].imag / h
    return J


@njit(cache=True)
def _edge_edge_core_nb(P0, P1, Q0, Q1, dhat, kappa, mu, eps, kt, X0, uel, fresh, n0p, has_fric,
                       exact_tangent, exact_friction_tangent):
    """The batched edge-edge kernel behind :func:`edge_edge_barrier_eval_nb` (see there).  Also returns the
    committed elastic slip and the current contact normals (n_pair,3).  ``kt > 0``: the fixed-stiffness law
    (as :func:`_tri_barrier_core_nb`)."""
    n_pair = P0.shape[0]
    R = np.zeros((n_pair, 12)); K = np.zeros((n_pair, 12, 12)); active = np.zeros(n_pair, dtype=np.bool_)
    ucom = np.zeros((n_pair, 3))
    ncur = np.zeros((n_pair, 3))
    cc = np.empty(4); nvec = np.empty(3); grad = np.empty(12); Xr = np.empty(12); X0f = np.empty(12)
    for i in range(n_pair):
        (a0, a1, b0, b1), (kind, i0, i1, i2) = _ee_closest_nb(P0[i], P1[i], Q0[i], Q1[i])
        gx = (a0*P0[i, 0] + a1*P1[i, 0]) - (b0*Q0[i, 0] + b1*Q1[i, 0])
        gy = (a0*P0[i, 1] + a1*P1[i, 1]) - (b0*Q0[i, 1] + b1*Q1[i, 1])
        gz = (a0*P0[i, 2] + a1*P1[i, 2]) - (b0*Q0[i, 2] + b1*Q1[i, 2])
        gap = np.sqrt(gx*gx + gy*gy + gz*gz)
        if gap >= dhat or gap == 0.0:
            continue
        active[i] = True
        nvec[0] = gx/gap; nvec[1] = gy/gap; nvec[2] = gz/gap
        ncur[i, 0] = nvec[0]; ncur[i, 1] = nvec[1]; ncur[i, 2] = nvec[2]
        g = dhat - gap
        cc[0] = a0; cc[1] = a1; cc[2] = -b0; cc[3] = -b1
        for b in range(4):
            for a in range(3):
                grad[3*b + a] = cc[b]*nvec[a]
        sgg = kappa*g*g
        tsg = 2.0*kappa*g                                 # rank-1 dR/dX (n, weights frozen)
        for r in range(12):
            R[i, r] = -sgg*grad[r]
        for a in range(3):
            Xr[a] = P0[i, a]; Xr[3 + a] = P1[i, a]
            Xr[6 + a] = Q0[i, a]; Xr[9 + a] = Q1[i, a]
        if exact_tangent:
            K[i] = ee_exact_tangent_nb(Xr, kind, i0, i1, i2, dhat, kappa)
        else:
            for r in range(12):
                for cidx in range(12):
                    K[i, r, cidx] = tsg*grad[r]*grad[cidx]
        if not has_fric:
            continue
        for a in range(3):
            X0f[a] = X0[i, 0, a]; X0f[3 + a] = X0[i, 1, a]
            X0f[6 + a] = X0[i, 2, a]; X0f[9 + a] = X0[i, 3, a]
        # a fresh pair (new contact): zero carried slip and the entry weight from its step-start gap
        up0 = uel[i, 0]; up1 = uel[i, 1]; up2 = uel[i, 2]
        g0e = -1.0
        we = 1.0
        if fresh[i]:
            up0 = 0.0; up1 = 0.0; up2 = 0.0
            e0, e1, f0, f1 = _ee_coeff_unclassified(X0[i, 0], X0[i, 1], X0[i, 2], X0[i, 3])
            hx = (e0*X0f[0] + e1*X0f[3]) - (f0*X0f[6] + f1*X0f[9])
            hy = (e0*X0f[1] + e1*X0f[4]) - (f0*X0f[7] + f1*X0f[10])
            hz = (e0*X0f[2] + e1*X0f[5]) - (f0*X0f[8] + f1*X0f[11])
            g0e = np.sqrt(hx*hx + hy*hy + hz*hz)
            we = _entry_weight_nb(g0e, gap, dhat)
        # the contact normal committed with the carried slip; without it the step-start normal of X0
        # (contact3d.ee_step_start_normal), and the current one if the edges touched there
        if n0p[i, 0]*n0p[i, 0] + n0p[i, 1]*n0p[i, 1] + n0p[i, 2]*n0p[i, 2] > 0.0:
            n0x = n0p[i, 0]; n0y = n0p[i, 1]; n0z = n0p[i, 2]
        else:
            s0, s1, t0, t1 = _ee_coeff_unclassified(X0[i, 0], X0[i, 1], X0[i, 2], X0[i, 3])
            m0x = (s0*X0f[0] + s1*X0f[3]) - (t0*X0f[6] + t1*X0f[9])
            m0y = (s0*X0f[1] + s1*X0f[4]) - (t0*X0f[7] + t1*X0f[10])
            m0z = (s0*X0f[2] + s1*X0f[5]) - (t0*X0f[8] + t1*X0f[11])
            m0l = np.sqrt(m0x*m0x + m0y*m0y + m0z*m0z)
            if m0l > 0.0:
                n0x = m0x/m0l; n0y = m0y/m0l; n0z = m0z/m0l
            else:
                n0x = nvec[0]; n0y = nvec[1]; n0z = nvec[2]
        q = _feature_rot_nb(nvec[0], nvec[1], nvec[2], n0x, n0y, n0z,
                            Xr[3] - Xr[0], Xr[4] - Xr[1], Xr[5] - Xr[2], Xr[9] - Xr[6], Xr[10] - Xr[7],
                            Xr[11] - Xr[8], 0.0, 0.0, 0.0,
                            X0f[3] - X0f[0], X0f[4] - X0f[1], X0f[5] - X0f[2], X0f[9] - X0f[6],
                            X0f[10] - X0f[7], X0f[11] - X0f[8], 0.0, 0.0, 0.0)
        rx = cc[0]*Xr[0] + cc[1]*Xr[3] + cc[2]*Xr[6] + cc[3]*Xr[9]
        ry = cc[0]*Xr[1] + cc[1]*Xr[4] + cc[2]*Xr[7] + cc[3]*Xr[10]
        rz = cc[0]*Xr[2] + cc[1]*Xr[5] + cc[2]*Xr[8] + cc[3]*Xr[11]
        r0x = cc[0]*X0f[0] + cc[1]*X0f[3] + cc[2]*X0f[6] + cc[3]*X0f[9] - up0
        r0y = cc[0]*X0f[1] + cc[1]*X0f[4] + cc[2]*X0f[7] + cc[3]*X0f[10] - up1
        r0z = cc[0]*X0f[2] + cc[1]*X0f[5] + cc[2]*X0f[8] + cc[3]*X0f[11] - up2
        dx0 = rx - (q[0]*r0x + q[1]*r0y + q[2]*r0z)
        dx1 = ry - (q[3]*r0x + q[4]*r0y + q[5]*r0z)
        dx2 = rz - (q[6]*r0x + q[7]*r0y + q[8]*r0z)
        dn = dx0*nvec[0] + dx1*nvec[1] + dx2*nvec[2]
        p0 = we*(dx0 - dn*nvec[0]); p1 = we*(dx1 - dn*nvec[1]); p2 = we*(dx2 - dn*nvec[2])
        ut = np.sqrt(p0*p0 + p1*p1 + p2*p2)
        eps_i = mu*sgg/kt if kt > 0.0 else eps          # the slip at the onset of sliding (fixed k_t: mu lam_n/kt)
        denom = eps_i if eps_i > ut else ut
        lam = kt if (kt > 0.0 and ut <= eps_i) else mu*sgg/denom
        beta = lam if ut > eps_i else 0.0
        if ut > eps_i:
            ucom[i, 0] = eps_i*p0/ut; ucom[i, 1] = eps_i*p1/ut; ucom[i, 2] = eps_i*p2/ut
        else:
            ucom[i, 0] = p0; ucom[i, 1] = p1; ucom[i, 2] = p2
        for b in range(4):
            R[i, 3*b+0] += cc[b]*lam*p0; R[i, 3*b+1] += cc[b]*lam*p1; R[i, 3*b+2] += cc[b]*lam*p2
        if exact_friction_tangent:
            K[i] = ee_exact_full_tangent_nb(Xr, kind, i0, i1, i2, dhat, kappa, mu, eps, kt, X0f,
                                            n0x, n0y, n0z, up0, up1, up2, g0e, ut > eps_i)
        else:
            uh0 = p0/ut if ut > 0.0 else 0.0
            uh1 = p1/ut if ut > 0.0 else 0.0
            uh2 = p2/ut if ut > 0.0 else 0.0
            uh = (uh0, uh1, uh2)
            for b in range(4):
                for d in range(4):
                    ccd = we*cc[b]*cc[d]
                    for a in range(3):
                        for e in range(3):
                            pp = (1.0 if a == e else 0.0) - nvec[a]*nvec[e]
                            K[i, 3*b+a, 3*d+e] += ccd*(lam*pp - beta*uh[a]*uh[e])
    return R, K, active, ucom, ncur


def edge_edge_barrier_eval_nb(P0, P1, Q0, Q1, dhat, kappa, mass, mu, eps, X0, has_mass, has_fric,
                              exact_tangent=False, *, exact_friction_tangent=False, uel_prev=None, fresh=None,
                              return_uel=False, n0_prev=None, return_normal=False, friction_c1=False,
                              friction_kt=None, ft_prev=None, return_ft=False):
    """numba port of contact3d.edge_edge_barrier_eval (cubic barrier on the unclassified closest distance +
    Coulomb friction with the edge-pair rotation). Weights cc=[a0,a1,-b0,-b1] (Σcc=0 → action-reaction).
    ``X0`` (n_pair,4,3) is the step-start stencil; ``mass``/``has_mass`` are the removed mass slots (as in
    :func:`tri_barrier_eval_nb`; ``has_mass=True`` raises).  With friction the law follows ``friction_kt``: the
    carried force ``ft_prev`` (``return_ft``) for "coulomb_kt", else the carried elastic slip ``uel_prev``
    (``return_uel``) and ``eps`` for "coulomb" (keywords); ``fresh`` marks new contacts (zero carried state, entry
    weight).  ``exact_tangent``: the consistent frozen-branch normal Jacobian (friction K adds on top);
    ``exact_friction_tangent``: the complex-step tangent of the full residual replaces K.  ``n0_prev``: the contact
    normals committed with the carried state (the step-start normal of X0 where absent or zero);
    ``return_normal`` appends the current contact normals."""
    n_pair = np.asarray(P0).shape[0]
    uel, fr, kt = _friction_call_args("edge_edge_barrier_eval_nb", n_pair, mu, eps, has_fric, has_mass, uel_prev,
                                      fresh, friction_c1, friction_kt, ft_prev, return_uel, return_ft)
    (P0, P1, Q0, Q1), X0 = _stencil("edge_edge_barrier_eval_nb", n_pair, (P0, P1, Q0, Q1), X0,
                                    has_fric and mu > 0.0)
    n0p = (np.zeros((n_pair, 3)) if n0_prev is None
           else np.ascontiguousarray(np.asarray(n0_prev, dtype=np.float64).reshape(n_pair, 3)))
    eps_c = 0.0 if (kt > 0.0 or eps is None) else float(eps)      # eps is used by the pressure-scaled law only
    R, K, active, ucom, ncur = _edge_edge_core_nb(P0, P1, Q0, Q1, dhat, kappa, mu, eps_c, kt, X0, uel, fr, n0p,
                                                  bool(has_fric and mu > 0.0), exact_tangent,
                                                  exact_friction_tangent)
    state = (kt * ucom,) if return_ft else ((ucom,) if return_uel else ())
    return (R, K, active) + state + ((ncur,) if return_normal else ())


@njit(cache=True)
def _pt_sq_nb(x):                                          # x (4,3) = [P, t0, t1, t2]
    w0, w1, w2 = _pt_coeff_unclassified(x[0], x[1], x[2], x[3])
    yx = w0*(x[1,0]-x[0,0]) + w1*(x[2,0]-x[0,0]) + w2*(x[3,0]-x[0,0])
    yy = w0*(x[1,1]-x[0,1]) + w1*(x[2,1]-x[0,1]) + w2*(x[3,1]-x[0,1])
    yz = w0*(x[1,2]-x[0,2]) + w1*(x[2,2]-x[0,2]) + w2*(x[3,2]-x[0,2])
    return yx*yx + yy*yy + yz*yz


@njit(cache=True)
def _ee_sq_nb(x):                                          # x (4,3) = [p0, p1, q0, q1]
    a0, a1, b0, b1 = _ee_coeff_unclassified(x[0], x[1], x[2], x[3])
    dx = (a0*x[0,0] + a1*x[1,0]) - (b0*x[2,0] + b1*x[3,0])
    dy = (a0*x[0,1] + a1*x[1,1]) - (b0*x[2,1] + b1*x[3,1])
    dz = (a0*x[0,2] + a1*x[1,2]) - (b0*x[2,2] + b1*x[3,2])
    return dx*dx + dy*dy + dz*dz


@njit(cache=True)
def _accd_toi_nb(x0, dx, kind, offset, max_t, reduction, max_iter):
    """Additive-CCD time-of-impact. kind 0=point-triangle, 1=edge-edge. Matches contact3d.accd_toi
    (ppf accd::ccd_helper conservative advancement)."""
    C = x0.shape[0]
    u_max = 0.0
    for i in range(C):
        for j in range(i + 1, C):
            ddx = dx[i,0]-dx[j,0]; ddy = dx[i,1]-dx[j,1]; ddz = dx[i,2]-dx[j,2]
            s = ddx*ddx + ddy*ddy + ddz*ddz
            if s > u_max:
                u_max = s
    u_max = np.sqrt(u_max)
    if u_max == 0.0:
        return max_t
    d0 = _pt_sq_nb(x0) if kind == 0 else _ee_sq_nb(x0)
    toi = 0.0
    size = 0.0
    for c in range(C):
        for j in range(3):
            size = max(size, abs(x0[c, j]))
    if not np.sqrt(d0) - offset > 1e-13*size:              # touching up to rounding (contact3d.TOUCH_RTOL)
        return toi
    eps = reduction*(np.sqrt(d0) - offset)
    target = eps + offset
    eps_sqr = eps*eps
    inv = 1.0/u_max
    xt = np.empty((C, 3))
    for _ in range(max_iter):
        for c in range(C):
            xt[c, 0] = x0[c, 0] + toi*dx[c, 0]
            xt[c, 1] = x0[c, 1] + toi*dx[c, 1]
            xt[c, 2] = x0[c, 2] + toi*dx[c, 2]
        d2 = _pt_sq_nb(xt) if kind == 0 else _ee_sq_nb(xt)
        dmt = (d2 - target*target)/(np.sqrt(d2) + target)
        if (max_t - toi)*u_max < dmt - eps:
            return max_t
        if toi > 0.0 and dmt*dmt < eps_sqr:
            break
        toi_next = toi + dmt*inv
        if toi_next == toi:
            break
        toi = toi_next
        if toi > max_t:
            return max_t
    return toi


@njit(cache=True)
def _centerize4(a, b, c, d):                               # 4 points (each 3,) → centered (4,3)
    out = np.empty((4, 3))
    for j in range(3):
        m = 0.25*(a[j] + b[j] + c[j] + d[j])
        out[0, j] = a[j] - m; out[1, j] = b[j] - m; out[2, j] = c[j] - m; out[3, j] = d[j] - m
    return out


@njit(cache=True)
def point_triangle_toi_nb(p0, p1, t00, t01, t02, t10, t11, t12, offset, max_t, reduction, max_iter):
    x0 = _centerize4(p0, t00, t01, t02)
    d0 = np.empty((4, 3))
    for j in range(3):
        dv0 = p1[j]-p0[j]; dv1 = t10[j]-t00[j]; dv2 = t11[j]-t01[j]; dv3 = t12[j]-t02[j]
        m = 0.25*(dv0 + dv1 + dv2 + dv3)
        d0[0, j] = dv0 - m; d0[1, j] = dv1 - m; d0[2, j] = dv2 - m; d0[3, j] = dv3 - m
    return _accd_toi_nb(x0, d0, 0, offset, max_t, reduction, max_iter)


@njit(cache=True)
def edge_edge_toi_nb(a00, a01, b00, b01, a10, a11, b10, b11, offset, max_t, reduction, max_iter):
    x0 = _centerize4(a00, a01, b00, b01)
    d0 = np.empty((4, 3))
    for j in range(3):
        dv0 = a10[j]-a00[j]; dv1 = a11[j]-a01[j]; dv2 = b10[j]-b00[j]; dv3 = b11[j]-b01[j]
        m = 0.25*(dv0 + dv1 + dv2 + dv3)
        d0[0, j] = dv0 - m; d0[1, j] = dv1 - m; d0[2, j] = dv2 - m; d0[3, j] = dv3 - m
    return _accd_toi_nb(x0, d0, 1, offset, max_t, reduction, max_iter)


@njit(cache=True)
def min_toi_vf_nb(Pc, Pn, T0c, T0n, T1c, T1n, T2c, T2n, offset, max_t, reduction, max_iter):
    """Min point-triangle ACCD toi over a batch of (vertex, face) candidate pairs (current `*c` and
    predicted `*n` positions, each (n_pair,3))."""
    m = max_t
    for i in range(Pc.shape[0]):
        t = point_triangle_toi_nb(Pc[i], Pn[i], T0c[i], T1c[i], T2c[i], T0n[i], T1n[i], T2n[i],
                                  offset, max_t, reduction, max_iter)
        if t < m:
            m = t
    return m


@njit(cache=True)
def min_toi_ee_nb(A0c, A0n, A1c, A1n, B0c, B0n, B1c, B1n, offset, max_t, reduction, max_iter):
    """Min edge-edge ACCD toi over a batch of (edge i, edge j) candidate pairs."""
    m = max_t
    for i in range(A0c.shape[0]):
        t = edge_edge_toi_nb(A0c[i], A1c[i], B0c[i], B1c[i], A0n[i], A1n[i], B0n[i], B1n[i],
                             offset, max_t, reduction, max_iter)
        if t < m:
            m = t
    return m
