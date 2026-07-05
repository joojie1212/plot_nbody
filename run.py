"""
本文件是实际画图入口。

使用方法：
1. 修改下面的 DATA_PATTERN / SNAPSHOT_FILE / CORE_FILE。
2. 想跑哪一段，就把对应示例取消注释。
3. 在本目录运行：python3 run.py

这个项目不需要 pip install；run.py 会直接调用本地 funcs/ 中的函数。
"""

from funcs import (
    Lzc,
    animate_snapshots,
    central_velocity_dispersion,
    extract_core_series,
    find_center,
    fit_power_law,
    get_snapshot_files,
    plot_density_map,
    plot_energy_angular_momentum,
    plot_maxmass_evolution,
    plot_merger_evolution,
    plot_quantity_t,
    plot_radial_density,
    plot_relation,
    plot_relation_with_time,
    plot_total_mass_t,
    radial_density_profile,
    read_data,
    read_particles,
    rhoc,
    rhoc_center,
    use_style,
    write_core,
)


use_style()


# =========================
# 0. 按你的机器修改路径
# =========================

DATA_PATTERN = "/home/joojie/datapetar/test29/data.*"
SNAPSHOT_FILE = "/home/joojie/datapetar/test29/data.90"
CORE_FILE = "outputs/core.txt"
MERGER_FILE = "outputs/merged_binary_params.txt"
FILE_GROUPS = [("core", DATA_PATTERN)]


# =========================
# 1. 读取数据
# =========================

# 读取并排序 snapshot 文件名
# files = get_snapshot_files(DATA_PATTERN, max_index=120)
# print(files[:5])

# 读取单个 snapshot
# snap = read_particles(SNAPSHOT_FILE, "PeTar")
# print("t =", snap.t, "N =", len(snap), "max mass =", snap.mass.max())

# 读取 outputs/core.txt / outputs/merged_binary_params.txt 这类表格
# col_names, core_data = read_data(CORE_FILE)
# print(col_names)
# print(core_data[0])


# =========================
# 2. 中心、密度、速度弥散、角动量
# =========================

# snap = read_particles(SNAPSHOT_FILE, "PeTar")
# center = find_center(snap)
# print("x_center =", center.x)
# print("v_center =", center.v)

# rho_c = rhoc(snap, center=center, mode="fraction", frac=0, nmin=30)
# sigma2 = central_velocity_dispersion(snap, center=center, mode="fraction", frac=0, nmin=30)
# lz = Lzc(snap, center=center, mode="fraction", frac=0, nmin=30)
# print("rhoc =", rho_c)
# print("sigma^2 =", sigma2)
# print("Lz =", lz)

# rhoc0, sigma0, rcore0, n0, ncore, mcore = rhoc_center(
#     snap, center=center, n=100, nmin=20, ratio=0.5
# )
# print(rhoc0, sigma0, rcore0, n0, ncore, mcore)

# A, alpha, r2 = fit_power_law([1, 2, 4], [3, 12, 48])
# print("y = A*x^alpha:", A, alpha, r2)


# =========================
# 3. 从一串 snapshot 生成 outputs/core.txt
# =========================

# extract_core_series(
#     FILE_GROUPS,
#     n_core=100,
#     read_kwargs={"filetype": "PeTar"},
#     nmin=20,
#     ratio=0.5,
#     output_dir="outputs",
# )

# 如果你已经自己准备好了 rows，也可以直接写：
# rows = [{"t": 0.001, "rhoc0": 1e6, "sigma0": 10, "rcore0": 0.01,
#          "maxmass": 100, "mcore": 50, "n0": 30, "ncore": 80}]
# write_core(rows, "outputs/my_core.txt")


# =========================
# 4. outputs/core.txt 的关系图
# =========================

# col_names, core_data = read_data(CORE_FILE)

# plot_relation(
#     core_data,
#     "t",
#     "rhoc0",
#     title="",
#     xlabel=r"$t\,[\mathrm{Myr}]$",
#     ylabel=r"$\rho_c\,[\mathrm{M_\odot}\,\mathrm{pc}^{-3}]$",
#     linestyle="-",
#     save="outputs/central_density.png",
# )

# plot_relation_with_time(
#     core_data,
#     x_col="maxmass",
#     y_col="rhoc0",
#     time_col="t",
#     xlabel=r"$M_{max}/M_\odot$",
#     ylabel=r"$\rho_c/[M_\odot\,pc^{-3}]$",
#     save="outputs/rhoc-M_max.png",
#     time_window=(0.0040, 0.0060),
# )

# plot_merger_evolution(core_data, title=None, save="outputs/mergerdensity.png")


# =========================
# 5. 单个 snapshot 的图
# =========================

# snap = read_particles(SNAPSHOT_FILE, "PeTar")
# center = find_center(snap)

# plot_density_map(
#     snap,
#     center=center,
#     bins=100,
#     range=[-1, 1, -1, 1, 0, 1],
#     log_density=True,
#     flag_velocity=False,
#     flag_legend=True,
#     flag_rcore=True,
#     flag_title=True,
#     vbins=200,
#     save="outputs/data90map.png",
# )

# r_center, density = radial_density_profile(
#     snap,
#     center=center,
#     bins=50,
#     r_range=[1e-6, 1e-2],
# )
# print(r_center[:5], density[:5])

# plot_radial_density(
#     snap,
#     center=center,
#     bins=50,
#     r_range=[1e-6, 1e-2],
#     log_density=True,
#     log_radius=True,
#     flag_title=False,
#     save="outputs/dataplot.png",
# )

# plot_energy_angular_momentum(
#     snap,
#     center=center,
#     bins=300,
#     log_density=True,
#     flag_title=True,
# )


# =========================
# 6. snapshot 序列图
# =========================

# plot_quantity_t(
#     FILE_GROUPS,
#     quantity_func=rhoc,
#     ylabel=r"$\rho_c$",
#     need_center=True,
#     read_kwargs={"filetype": "PeTar"},
#     logy=True,
#     logx=True,
#     quantity_kwargs={"mode": "fraction", "frac": 0, "nmin": 30},
# )

# plot_total_mass_t(
#     FILE_GROUPS,
#     read_kwargs={"filetype": "PeTar"},
#     logy=True,
#     logx=True,
# )

# animate_snapshots(
#     filetype="PeTar",
#     path=DATA_PATTERN,
#     plot_func=plot_density_map,
#     max_index=120,
#     save="outputs/densitymap.mp4",
#     bins=100,
#     cmap="viridis",
#     log_density=True,
#     range=[-1, 1, -1, 1, 0, 1],
#     flag_show=False,
#     flag_title=False,
#     fps=5,
# )


# =========================
# 7. 并合文件 outputs/merged_binary_params.txt
# =========================

# col_names, merger_data = read_data(MERGER_FILE)

# plot_maxmass_evolution(
#     merger_data,
#     save="outputs/maxmasstime.png",
#     cumulative_max=True,
#     time_window=(0.004, 0.006),
# )


if __name__ == "__main__":
    # 默认只打印提示，避免一运行就开始读大文件或生成 mp4。
    print("run.py 已加载。请取消注释你想运行的代码段，然后执行 python3 run.py")
