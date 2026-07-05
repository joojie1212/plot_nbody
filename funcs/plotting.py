import os

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

from .analysis import (
    Lzc,
    central_velocity_dispersion,
    energy_angular_momentum,
    find_center,
    fit_power_law,
    rhoc,
    rhoc_center,
)
from .io import get_snapshot_files, read_particles


def plot_relation(data, x_col, y_col, title=None, xlabel=None, ylabel=None,
                  marker="o", linestyle="", show_grid=True, save=None,
                  logx=True, logy=True, mark_max=True):
    """绘制 core.txt 这类字典列表中两个字段的关系。"""
    x_vals = [row[x_col] for row in data]
    y_vals = [row[y_col] for row in data]

    plt.plot(x_vals, y_vals, marker=marker, linestyle=linestyle, markersize=2, alpha=0.7)

    if mark_max:
        max_y = max(y_vals)
        max_x = x_vals[y_vals.index(max_y)]
        plt.axvline(
            x=max_x,
            color="green",
            linestyle="--",
            linewidth=1.5,
            alpha=1,
            label=f"max {y_col} t={max_x*1000:.3f}kyr",
        )
        plt.legend()

    if title is None:
        title = f"{y_col} vs {x_col}"
    if title:
        plt.title(title)
    if logx:
        plt.xscale("log")
    if logy:
        plt.yscale("log")
    plt.xlabel(xlabel if xlabel else x_col)
    plt.ylabel(ylabel if ylabel else y_col)
    if show_grid:
        plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=300, bbox_inches="tight")
    plt.show()


def plot_relation_with_time(data, x_col, y_col, time_col="t", save=None,
                            time_window=None, title=None, xlabel=None, ylabel=None,
                            marker="o", linestyle="", show_grid=True,
                            cmap="viridis", show_colorbar=True,
                            power_law_fit=True, fit_show_legend=True):
    """绘制两个字段关系，点颜色表示时间，并可做幂律拟合。"""
    filtered_data = data[:]
    if time_window is not None:
        start, end = time_window
        filtered_data = [row for row in filtered_data if start <= row[time_col] <= end]
    if not filtered_data:
        raise ValueError("过滤后无数据，请检查时间窗口或数据内容。")

    sorted_data = sorted(filtered_data, key=lambda row: row[time_col])
    x_vals = np.array([row[x_col] for row in sorted_data])
    y_vals = np.array([row[y_col] for row in sorted_data])
    time_vals = np.array([row[time_col] for row in sorted_data])

    if linestyle:
        plt.plot(x_vals, y_vals, linestyle=linestyle, linewidth=1, alpha=0.5, color="gray", zorder=1)
    sc = plt.scatter(x_vals, y_vals, c=time_vals, cmap=cmap, marker=marker, alpha=0.8, s=8, zorder=2)

    if show_colorbar:
        cbar = plt.colorbar(sc)
        cbar.set_label(r"$t\,[\mathrm{Myr}]$")

    if power_law_fit:
        try:
            A, a, _ = fit_power_law(x_vals, y_vals)
            x_smooth = np.linspace(np.min(x_vals[x_vals > 0]), np.max(x_vals), 100)
            y_smooth = A * x_smooth**a
            label = f"Power law fit: $y \\propto x^{{{a:.3f}}}$" if fit_show_legend else None
            plt.plot(x_smooth, y_smooth, "r--", linewidth=2, label=label, zorder=3)
            if fit_show_legend:
                plt.legend()
        except ValueError as exc:
            print(f"警告：{exc}")

    if title:
        plt.title(title)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(xlabel if xlabel else x_col)
    plt.ylabel(ylabel if ylabel else y_col)
    if show_grid:
        plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=300, bbox_inches="tight")
    plt.show()


def plot_merger_evolution(data, title=None, xlabel="$t$[Myr]",
                          ylabel_left=r"$\rho_c\,[\mathrm{M_\odot}\,\mathrm{pc}^{-3}]$",
                          ylabel_right=r"$M_{max}\,[\mathrm{M_\odot}]$",
                          log_y=True, log_x=True, marker="o", linestyle="-",
                          show_grid=True, save=None, fit_power_law_after_peak=True):
    """绘制中心密度和最大质量随时间变化的双轴图。"""
    if not data:
        raise ValueError("数据为空，无法绘图。")

    sorted_data = sorted(data, key=lambda x: x["t"])
    times = np.array([row["t"] for row in sorted_data])
    rho = np.array([row["rhoc0"] for row in sorted_data])
    maxmass = np.array([row["maxmass"] for row in sorted_data])
    max_rho_time = times[np.argmax(rho)]

    fig, ax1 = plt.subplots(figsize=(6, 4))
    ax1.plot(times, rho, marker=marker, linestyle=linestyle, color="steelblue",
             markersize=2, alpha=0.7, label=r"$\rho_c$")
    ax1.set_xlabel(xlabel)
    ax1.set_ylabel(ylabel_left, color="black")
    if show_grid:
        ax1.grid(True, linestyle="--", alpha=0.6)

    ax2 = ax1.twinx()
    ax2.plot(times, maxmass, marker=marker, linestyle=linestyle, color="crimson",
             markersize=2, alpha=0.7, label=r"$M_{max}$")
    ax2.set_ylabel(ylabel_right)

    vline = ax1.axvline(
        x=max_rho_time,
        color="green",
        linestyle="--",
        linewidth=1.5,
        alpha=1,
        label=f"max $\\rho_c$ t={max_rho_time*1000:.3f}kyr",
    )

    if fit_power_law_after_peak:
        mask = times > max_rho_time
        if np.sum(mask) >= 2:
            A, b, _ = fit_power_law(times[mask], rho[mask])
            t_fit = np.linspace(max_rho_time, max(times), 100)
            rho_fit = A * t_fit**b
            ax1.plot(t_fit, rho_fit, linestyle="--", color="darkorange",
                     linewidth=1.5, alpha=1, label=f"$\\rho_c \\propto t^{{{b:.2f}}}$")
        else:
            print("警告：峰值之后的数据点不足2个，无法进行幂律拟合。")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    if vline not in lines1:
        lines1.append(vline)
        labels1.append(vline.get_label())
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    if title:
        ax1.set_title(title)
    if log_x:
        ax1.set_xscale("log")
    if log_y:
        ax1.set_yscale("log")
        ax2.set_yscale("log")
    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=300, bbox_inches="tight")
    plt.show()


def plot_density_map(snapshot, center=None, bins=200, vbins=None, cmap="viridis",
                     log_density=True, range=None, m_threshold=300,
                     flag_show=True, flag_title=False, flag_velocity=False,
                     flag_rcore=False, flag_legend=False, save=None, dpi=300):
    """绘制二维密度图，可叠加大质量粒子、速度场、core radius。"""
    center = find_center(snapshot) if center is None else center
    x = (snapshot.pos[:, 0] - center.x[0]) * 1000
    y = (snapshot.pos[:, 1] - center.x[1]) * 1000

    if range is not None:
        if len(range) != 6:
            raise ValueError("range must be [xmin, xmax, ymin, ymax, vmin, vmax]")
        x_min, x_max, y_min, y_max, v_min, v_max = range
        mask = (x >= x_min) & (x <= x_max) & (y >= y_min) & (y <= y_max)
    else:
        mask = np.ones_like(x, dtype=bool)
        x_min, x_max = np.percentile(x, [20, 80])
        y_min, y_max = np.percentile(y, [20, 80])
        v_min = None
        v_max = None

    H, xedges, yedges = np.histogram2d(x[mask], y[mask], bins=bins, range=[[x_min, x_max], [y_min, y_max]])
    if log_density:
        H = np.log10(H + 1)

    im = plt.pcolormesh(xedges, yedges, H.T, shading="auto", cmap=cmap, vmin=v_min, vmax=v_max)
    cbar = plt.colorbar(im)
    cbar.set_label("log density" if log_density else "counts")

    if m_threshold is not None:
        massive_mask = snapshot.mass > m_threshold
        xm = x[massive_mask]
        ym = y[massive_mask]
        mm = snapshot.mass[massive_mask]
        cut = (xm >= x_min) & (xm <= x_max) & (ym >= y_min) & (ym <= y_max)
        plt.scatter(xm[cut], ym[cut], s=60, edgecolors="red", facecolors="none",
                    linewidths=1.5, label="Massive BH")
        for xi, yi, mi in zip(xm[cut], ym[cut], mm[cut]):
            plt.annotate(f"{mi:.0f} $M_\\odot$", xy=(xi, yi), xytext=(xi + 0.2, yi + 0.2),
                         color="red", fontsize=10,
                         arrowprops=dict(arrowstyle="->", color="red", lw=1))

    if flag_velocity:
        vx = snapshot.vel[:, 0] - center.v[0]
        vy = snapshot.vel[:, 1] - center.v[1]
        vbins = bins if vbins is None else vbins
        vx_sum, xedges_v, yedges_v = np.histogram2d(x[mask], y[mask], bins=[vbins, vbins],
                                                    range=[[x_min, x_max], [y_min, y_max]],
                                                    weights=snapshot.mass[mask] * vx[mask])
        vy_sum, _, _ = np.histogram2d(x[mask], y[mask], bins=[vbins, vbins],
                                      range=[[x_min, x_max], [y_min, y_max]],
                                      weights=snapshot.mass[mask] * vy[mask])
        mass_sum, _, _ = np.histogram2d(x[mask], y[mask], bins=[vbins, vbins],
                                        range=[[x_min, x_max], [y_min, y_max]],
                                        weights=snapshot.mass[mask])
        ok = mass_sum > 0
        vx_mean = np.zeros_like(vx_sum)
        vy_mean = np.zeros_like(vy_sum)
        vx_mean[ok] = vx_sum[ok] / mass_sum[ok]
        vy_mean[ok] = vy_sum[ok] / mass_sum[ok]
        xv = 0.5 * (xedges_v[:-1] + xedges_v[1:])
        yv = 0.5 * (yedges_v[:-1] + yedges_v[1:])
        Xv, Yv = np.meshgrid(xv, yv, indexing="ij")
        v_norm = np.sqrt(vx_mean**2 + vy_mean**2)
        v_scale = np.nanmax(v_norm)
        if v_scale > 0:
            plt.quiver(Xv, Yv, vx_mean / v_scale, vy_mean / v_scale,
                       color="purple", scale=20, width=0.002, alpha=0.8)

    if flag_rcore:
        from matplotlib.patches import Circle

        _, _, rcore0, _, _, _ = rhoc_center(snapshot, center=center)
        circle = Circle((0.0, 0.0), rcore0 * 1000, fill=False, edgecolor="orange",
                        linewidth=1.5, linestyle="--", label=f"r = {rcore0*1000:.3f}")
        plt.gca().add_patch(circle)

    plt.xlabel(r"$x \,[\mathrm{10^{-3}pc}]$")
    plt.ylabel(r"$y \,[\mathrm{10^{-3}pc}]$")
    if flag_title:
        plt.title(f"t = {snapshot.t*1000:.3f} kyr")
    if flag_legend:
        plt.legend()
    plt.xlim(x_min, x_max)
    plt.ylim(y_min, y_max)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=dpi)
    if flag_show:
        plt.show()
    return x, y


def radial_density_profile(snapshot, center=None, bins=50, r_range=None,
                           log_radius=True, m_threshold=None):
    """计算径向密度 profile，返回 r_center, density。"""
    center = find_center(snapshot) if center is None else center
    r = np.linalg.norm(snapshot.pos - center.x, axis=1)
    mass = snapshot.mass.copy()
    if m_threshold is not None:
        mask = mass > m_threshold
        r = r[mask]
        mass = mass[mask]
    if len(r) == 0:
        return np.array([]), np.array([])

    if r_range is not None and len(r_range) == 2:
        r_min, r_max = r_range
    else:
        r_min = 0.0
        r_max = np.percentile(r, 99)

    if np.isscalar(bins):
        if log_radius:
            bin_edges = np.logspace(np.log10(max(r_min, 1e-10)), np.log10(r_max), bins + 1)
        else:
            bin_edges = np.linspace(r_min, r_max, bins + 1)
    else:
        bin_edges = np.asarray(bins)

    bin_indices = np.digitize(r, bin_edges) - 1
    n_bins = len(bin_edges) - 1
    r_center = np.zeros(n_bins)
    density = np.zeros(n_bins)
    density[:] = np.nan

    for i in range(n_bins):
        mask_bin = bin_indices == i
        if not np.any(mask_bin):
            r_center[i] = np.nan
            continue
        r_out = bin_edges[i + 1]
        r_in = bin_edges[i]
        volume = (4.0 / 3.0) * np.pi * (r_out**3 - r_in**3)
        density[i] = np.sum(mass[mask_bin]) / volume
        r_center[i] = np.sqrt(r_in * r_out) if log_radius else 0.5 * (r_in + r_out)

    valid = np.isfinite(density) & np.isfinite(r_center)
    return r_center[valid], density[valid]


def plot_radial_density(snapshot, center=None, bins=50, r_range=None,
                        log_density=True, log_radius=True, m_threshold=None,
                        flag_show=True, flag_title=True, save=None, dpi=300, **kwargs):
    """绘制单个 snapshot 的三维径向密度分布。"""
    r_center, density = radial_density_profile(
        snapshot, center=center, bins=bins, r_range=r_range,
        log_radius=log_radius, m_threshold=m_threshold
    )
    if len(r_center) == 0:
        print("No valid bins.")
        return r_center, density

    plot_kwargs = {"linestyle": "-", "marker": "o", "markersize": 4}
    plot_kwargs.update(kwargs)
    plt.plot(r_center, density, label=f"t={snapshot.t*1000:.3f}kyr", **plot_kwargs)
    if log_radius:
        plt.xscale("log")
    if log_density:
        plt.yscale("log")
    plt.xlabel(r"$r\, [\mathrm{pc}]$")
    plt.ylabel(r"$\rho_c\,[\mathrm{M_\odot}\,\mathrm{pc}^{-3}]$")
    if flag_title:
        plt.title(f"Radial density profile at t = {snapshot.t*1000:.3f} kyr")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=dpi)
    if flag_show:
        plt.show()
    return r_center, density


def plot_energy_angular_momentum(snapshot, center=None, bins=300, cmap="inferno",
                                 log_density=False, range=None,
                                 flag_show=True, flag_title=True):
    """绘制 Energy vs log10 Angular Momentum。"""
    E, L = energy_angular_momentum(snapshot, center=center)
    if range is not None:
        if len(range) != 6:
            raise ValueError("range must be [Emin, Emax, Lmin, Lmax, vmin, vmax]")
        e_min, e_max, l_min, l_max, v_min, v_max = range
    else:
        e_min, e_max = np.percentile(E, [0.5, 99.5])
        l_min, l_max = np.percentile(L, [0.5, 99.5])
        v_min = None
        v_max = None

    H, xedges, yedges = np.histogram2d(E, L, bins=bins, range=[[e_min, e_max], [l_min, l_max]])
    if log_density:
        H = np.log10(H + 1)
    plt.pcolormesh(xedges, yedges, H.T, shading="auto", cmap=cmap, vmin=v_min, vmax=v_max)
    plt.xlabel("Energy E")
    plt.ylabel(r"$\log_{10}(L)$")
    if flag_title:
        plt.title("Phase-space Density: Energy vs Angular Momentum")
    cbar = plt.colorbar()
    cbar.set_label("log10(N)" if log_density else "Counts")
    plt.xlim(e_min, e_max)
    plt.ylim(l_min, l_max)
    plt.tight_layout()
    if flag_show:
        plt.show()
    return E, L


def plot_quantity_t(file_patterns, quantity_func, ylabel, save_name=None,
                    flag_show=True, logy=False, logx=False, need_center=True,
                    plot_kwargs=None, read_kwargs=None, quantity_kwargs=None,
                    mark_max=True, fit_powerlaw=True, marker_style="*",
                    marker_size=10, fit_color="red"):
    """批量读取 snapshot，计算任意 quantity_func(snapshot, center=...) 随时间变化。"""
    plot_kwargs = {} if plot_kwargs is None else plot_kwargs
    read_kwargs = {} if read_kwargs is None else read_kwargs
    quantity_kwargs = {} if quantity_kwargs is None else quantity_kwargs

    for label, file_pattern in file_patterns:
        t_arr = []
        q_arr = []
        for fname in get_snapshot_files(file_pattern):
            try:
                snap = read_particles(fname, **read_kwargs)
                center = find_center(snap) if need_center else None
                q = quantity_func(snap, center=center, **quantity_kwargs)
            except Exception as exc:
                print(f"skip {fname}: {exc}")
                continue
            t_arr.append(snap.t)
            q_arr.append(q)

        if len(t_arr) == 0:
            continue
        t_arr = np.asarray(t_arr)
        q_arr = np.asarray(q_arr)
        idx = np.argsort(t_arr)
        t_sorted = t_arr[idx]
        q_sorted = q_arr[idx]
        plt.plot(t_sorted, q_sorted, **plot_kwargs, label=label)

        max_idx = int(np.argmax(q_sorted))
        if mark_max:
            plt.plot(t_sorted[max_idx], q_sorted[max_idx], marker=marker_style,
                     color=plot_kwargs.get("color", None), markersize=marker_size,
                     label="_nolegend_")
            plt.annotate(f"{q_sorted[max_idx]:.2e}", xy=(t_sorted[max_idx], q_sorted[max_idx]),
                         xytext=(5, 5), textcoords="offset points", fontsize=8,
                         bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.7))

        if fit_powerlaw and len(t_sorted) >= 3 and max_idx < len(t_sorted) - 1:
            try:
                A, alpha, r2 = fit_power_law(t_sorted[max_idx:], q_sorted[max_idx:])
                t_fine = np.linspace(t_sorted[max_idx], t_sorted[-1], 100)
                plt.plot(t_fine, A * t_fine**alpha, "--", color=fit_color,
                         linewidth=1.5, label=f"{label} fit: alpha = {alpha:.3f}")
                print(f"[{label}] q ∝ t^{alpha:.4f}  (R2 = {r2:.4f})")
            except ValueError as exc:
                print(f"[{label}] Skipping power-law fit: {exc}")

    plt.xlabel("t")
    plt.ylabel(ylabel)
    if logy:
        plt.yscale("log")
    if logx:
        plt.xscale("log")
    plt.legend()
    plt.tight_layout()
    if save_name:
        plt.savefig(save_name, dpi=300, bbox_inches="tight")
    if flag_show:
        plt.show()


def plot_total_mass_t(file_patterns, ylabel=r"$M_{\rm total}$", read_kwargs=None, **kwargs):
    """总质量随时间演化，内部调用 plot_quantity_t。"""
    def total_mass(snapshot, center=None):
        return np.sum(snapshot.mass)

    return plot_quantity_t(file_patterns, total_mass, ylabel=ylabel,
                           read_kwargs=read_kwargs, need_center=False, **kwargs)


def animate_snapshots(filetype, path, plot_func, fps=10, max_index=None,
                      interval=200, repeat=True, clear_each_frame=True,
                      save=None, dpi=150, read_kwargs=None, **plot_kwargs):
    """循环读取 snapshot 文件并制作动画。"""
    read_kwargs = {} if read_kwargs is None else read_kwargs
    files = get_snapshot_files(path, max_index=max_index)
    if len(files) == 0:
        raise ValueError("No snapshot files found.")

    fig = plt.gcf()

    def update(i):
        filename = files[i]
        if clear_each_frame:
            plt.clf()
        snap = read_particles(filename, filetype=filetype, **read_kwargs)
        center = find_center(snap)
        plot_func(snap, center=center, **plot_kwargs)
        plt.suptitle(f"Snapshot {i}   t = {snap.t:.3f}")
        return fig.axes

    ani = FuncAnimation(fig, update, frames=len(files), interval=interval, repeat=repeat)
    if save:
        ani.save(save, dpi=dpi, fps=fps)
    plt.show()
    return ani


def plot_maxmass_evolution(data, t_col="t", m1_col="m1", m2_col="m2",
                           cumulative_max=True, time_window=None, title=None,
                           xlabel=None, ylabel=None, marker="o", linestyle="-",
                           show_grid=True, power_law_fit=True,
                           fit_show_legend=True, save=None):
    """绘制并合事件中的最大质量随时间演化。"""
    filtered = data[:]
    if time_window is not None:
        start, end = time_window
        filtered = [row for row in filtered if start <= row[t_col] <= end]
    if not filtered:
        raise ValueError("过滤后无数据，请检查时间窗口或数据内容。")

    sorted_data = sorted(filtered, key=lambda x: x[t_col])
    times = np.array([row[t_col] for row in sorted_data])
    event_max = np.maximum(
        np.array([row[m1_col] for row in sorted_data]),
        np.array([row[m2_col] for row in sorted_data]),
    )
    y_vals = np.maximum.accumulate(event_max) if cumulative_max else event_max

    plt.figure(figsize=(6, 4))
    if linestyle:
        plt.plot(times, y_vals, linestyle=linestyle, linewidth=1.5, alpha=0.7, zorder=1)
    plt.scatter(times, y_vals, marker=marker, alpha=0.8, s=2, zorder=2)

    if power_law_fit:
        try:
            A, b, _ = fit_power_law(times, y_vals)
            t_smooth = np.linspace(times[times > 0].min(), times.max(), 100)
            label = f"$M \\propto t^{{{b:.3f}}}$" if fit_show_legend else None
            plt.plot(t_smooth, A * t_smooth**b, "r--", linewidth=1.5, label=label, zorder=3)
            if fit_show_legend:
                plt.legend()
        except ValueError as exc:
            print(f"警告：{exc}")

    if title is None:
        title = f"Maximum mass evolution ({'cumulative' if cumulative_max else 'event'})"
    plt.title(title)
    plt.xlabel(xlabel if xlabel else t_col)
    plt.ylabel(ylabel if ylabel else r"$M_{\max}/M_\odot$")
    plt.xscale("log")
    plt.yscale("log")
    if show_grid:
        plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=300, bbox_inches="tight")
    plt.show()
