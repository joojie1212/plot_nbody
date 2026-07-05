import os

import numpy as np

from .models import Center, UnitSystem


def use_style():
    """设置一套和原脚本接近的 matplotlib 风格。"""
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "mathtext.fontset": "stix",
            "font.size": 14,
            "axes.labelsize": 16,
            "axes.titlesize": 16,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "legend.fontsize": 12,
            "figure.figsize": (6, 4),
            "lines.linewidth": 1.5,
            "axes.linewidth": 1.2,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": True,
        }
    )


def find_center(snapshot, n_iter=5, frac=0.2, min_particles=50):
    """
    shrinking sphere 方法找中心，返回 Center。

    示例
    ----
    center = find_center(snap)
    print(center.x, center.v)
    """
    idx = np.arange(len(snapshot.pos))
    x_center = np.sum(snapshot.pos * snapshot.mass[:, None], axis=0) / snapshot.mass.sum()

    for _ in range(n_iter):
        p = snapshot.pos[idx]
        dr = p - x_center
        r2 = np.sum(dr * dr, axis=1)
        k = int(frac * len(r2))
        if k < min_particles:
            break
        cut = np.partition(r2, k)[k]
        keep = r2 < cut
        if np.sum(keep) == 0:
            break
        idx = idx[keep]
        x_center = (
            np.sum(snapshot.pos[idx] * snapshot.mass[idx, None], axis=0)
            / snapshot.mass[idx].sum()
        )

    v_center = (
        np.sum(snapshot.vel[idx] * snapshot.mass[idx, None], axis=0)
        / snapshot.mass[idx].sum()
    )
    return Center(x=x_center, v=v_center, indices=idx)


def select_core(snapshot, center, mode="fraction", frac=0.1, nmin=200, nmax=None, rcut=None):
    """按最近粒子数或固定半径选取中心区域粒子。"""
    r = np.linalg.norm(snapshot.pos - center.x, axis=1)

    if mode == "fraction":
        idx = np.argsort(r)
        n_use = int(frac * len(r))
        n_use = max(n_use, nmin)
        if nmax is not None:
            n_use = min(n_use, nmax)
        n_use = min(n_use, len(r))
        sel = idx[:n_use]
        radius = float(r[sel].max())
        return sel, radius

    if mode == "radius":
        if rcut is None:
            raise ValueError("mode='radius' 需要提供 rcut")
        sel = np.flatnonzero(r < rcut)
        if len(sel) < 10:
            print(f"particle count small: n={len(sel)} at t={snapshot.t:.3f}")
        return sel, float(rcut)

    raise ValueError("mode must be 'fraction' or 'radius'")


def rhoc(snapshot, center=None, mode="fraction", frac=0.1, nmin=200, nmax=None, rcut=None):
    """计算中心密度 rho_c。"""
    center = find_center(snapshot) if center is None else center
    sel, r_c = select_core(snapshot, center, mode, frac, nmin, nmax, rcut)
    if len(sel) == 0:
        return 0.0
    return float(np.sum(snapshot.mass[sel]) / ((4.0 / 3.0) * np.pi * r_c**3))


def central_velocity_dispersion(
    snapshot, center=None, mode="fraction", frac=0.1, nmin=200, nmax=None, rcut=None
):
    """计算中心区域的一维速度弥散平方 sigma^2。"""
    center = find_center(snapshot) if center is None else center
    sel, _ = select_core(snapshot, center, mode, frac, nmin, nmax, rcut)
    if len(sel) < 2:
        return float("nan")
    dv = snapshot.vel[sel] - center.v
    return float(np.mean(np.var(dv, axis=0)))


def Lzc(snapshot, center=None, mode="fraction", frac=0.1, nmin=200, nmax=None, rcut=None):
    """计算中心区域 z 方向角动量。"""
    center = find_center(snapshot) if center is None else center
    sel, _ = select_core(snapshot, center, mode, frac, nmin, nmax, rcut)
    dr = snapshot.pos - center.x
    dv = snapshot.vel - center.v
    x = dr[:, 0]
    y = dr[:, 1]
    vx = dv[:, 0]
    vy = dv[:, 1]
    return float(np.sum(snapshot.mass[sel] * (x[sel] * vy[sel] - y[sel] * vx[sel])))


def core_rad(sigma_2, rho_c, units=None):
    """由 sigma^2 和 rho_c 计算 core radius。"""
    units = UnitSystem() if units is None else units
    if rho_c <= 0:
        raise ValueError("rho_c 必须大于 0")
    return float((9 * sigma_2 / (4 * np.pi * units.G * rho_c)) ** 0.5)


def n_enclose(snapshot, router, center=None):
    """计算中心 router 半径内的粒子数。"""
    center = find_center(snapshot) if center is None else center
    r = np.linalg.norm(snapshot.pos - center.x, axis=1)
    return int(np.sum(r < router))


def rhoc_center(snapshot, center=None, n=128, nmin=16, ratio=0.5, units=None):
    """自适应计算 rhoc0, sigma0, rcore0, n0, ncore, mcore。"""
    center = find_center(snapshot) if center is None else center
    while True:
        rhoc0 = rhoc(snapshot, center=center, mode="fraction", frac=0, nmin=n)
        sigma0 = central_velocity_dispersion(snapshot, center=center, mode="fraction", frac=0, nmin=n)
        rad = core_rad(sigma0, rhoc0, units=units)
        ncore = n_enclose(snapshot, rad, center=center)
        if ncore == 0:
            print(f"warning: particle number may too large at time {snapshot.t}")
            n = max(n // 2, 1)
        elif n / ncore < ratio or n <= nmin:
            break
        else:
            n = max(n // 2, 1)
            print(f"warning: particle number may too large at time {snapshot.t}")

    mcore = rhoc(snapshot, center=center, mode="radius", rcut=rad) * 4 * np.pi * rad**3 / 3
    return rhoc0, sigma0, rad, n, ncore, float(mcore)


def energy_angular_momentum(snapshot, center=None, bound_only=True):
    """计算 E 和 log10(L)，用于相空间图。"""
    center = find_center(snapshot) if center is None else center
    r = snapshot.pos - center.x
    v = snapshot.vel - center.v
    vv2 = np.sum(v * v, axis=1)
    if snapshot.pot is None:
        E = 0.5 * vv2 * snapshot.mass
    else:
        E = (0.5 * vv2 + snapshot.pot) * snapshot.mass
    Lvec = np.cross(r, v)
    L = np.linalg.norm(Lvec, axis=1) * snapshot.mass
    L = np.log10(L + 1e-12)
    mask = np.isfinite(E) & np.isfinite(L)
    if bound_only and snapshot.pot is not None:
        mask &= E < 0
    return E[mask], L[mask]


def fit_power_law(x, y):
    """拟合 y = A * x^a，返回 (A, a, R2)。"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if np.sum(mask) < 2:
        raise ValueError("正数有效点不足，无法拟合幂律")
    logx = np.log(x[mask])
    logy = np.log(y[mask])
    a, logA = np.polyfit(logx, logy, 1)
    pred = a * logx + logA
    ss_res = np.sum((logy - pred) ** 2)
    ss_tot = np.sum((logy - np.mean(logy)) ** 2)
    r2 = 1.0 if ss_tot == 0 else 1 - ss_res / ss_tot
    return float(np.exp(logA)), float(a), float(r2)
