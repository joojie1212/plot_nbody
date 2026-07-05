import argparse
import csv
import sys
import numpy as np
import matplotlib.pyplot as plt


def read_data(filename):
    """
    读取数据文件，返回 (列名列表, 数据列表)。
    数据列表为字典列表，每个字典对应一行，键为列名，值为 float。
    """
    with open(filename, 'r') as f:
        # 处理可能的 BOM
        first_line = f.readline().lstrip('\ufeff').strip()
        # 跳过可能的额外注释行（如果首行不是以 # 开头，则视作第一行就是列名）
        if first_line.startswith('#'):
            # 去掉开头的 '#' 和空白，然后按空白分割得到列名
            col_names = first_line.lstrip('#').strip().split()
        else:
            # 没有 # 行，则第一行就是列名
            col_names = first_line.split()
            # 需要重新定位文件指针，因为已经读了一行
            f.seek(0)

        # 读取剩余行
        reader = csv.reader(f, skipinitialspace=True, delimiter=' ')
        data = []
        for row in reader:
            # 跳过空行
            if not row:
                continue
            # 跳过可能残留的注释行（以 # 开头的行）
            if row[0].startswith('#'):
                continue
            # 转换为浮点数并构建字典
            try:
                values = [float(x) for x in row]
            except ValueError:
                # 如果某行数据格式不对，跳过并打印警告
                print(f"警告：跳过无效行 {row}", file=sys.stderr)
                continue
            if len(values) != len(col_names):
                print(f"警告：跳过列数不匹配的行 {row}", file=sys.stderr)
                continue
            data.append(dict(zip(col_names, values)))

    if not data:
        raise ValueError("没有读到任何有效数据，请检查文件格式。")

    return col_names, data


def plot_relation(data, x_col, y_col, title=None, xlabel=None, ylabel=None,
                  marker='o', linestyle='', show_grid=True,save="central_qu"):
    """
    绘制 x_col 与 y_col 的关系图。
    data: 字典列表
    """
    x_vals = [row[x_col] for row in data]
    y_vals = [row[y_col] for row in data]

    max_rho = max(y_vals)
    max_rho_time = x_vals[y_vals.index(max_rho)]
    plt.plot(x_vals, y_vals, marker=marker, linestyle=linestyle, markersize=2, alpha=0.7)

    if title is None:
        title = f"{y_col} vs {x_col}"
    plt.title(title)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(xlabel if xlabel else x_col)
    plt.ylabel(ylabel if ylabel else y_col)
    
    vline = plt.axvline(x=max_rho_time, color='green', linestyle='--', 
                        linewidth=1.5, alpha=1,
                        label=f'max $\\rho_c$ $t$={max_rho_time*1000:.3f}kyr')
    
    plt.legend()
    if show_grid:
        plt.grid(True, linestyle='--', alpha=0.6)
    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=300)
    plt.show()


def plot_relation_with_time(data, x_col, y_col, time_col, save=None,time_window=None,
                            title=None, xlabel=None, ylabel=None,
                            marker='o', linestyle='', show_grid=True,
                            cmap='viridis', show_colorbar=True,
                            power_law_fit=True, fit_show_legend=True):
    """
    绘制 x_col 与 y_col 的关系图，点的颜色表示 time_col 的值，并可限定时间窗口。
    可选地对 xy 数据进行幂律拟合 y = x^a，并将拟合曲线绘制在图上。

    参数
    ----------
    data : list of dict
        数据列表，每个元素为字典，必须包含 x_col, y_col, time_col 对应的键。
    x_col : str
        x 轴数据对应的字段名。
    y_col : str
        y 轴数据对应的字段名。
    time_col : str
        时间数据对应的字段名（用于颜色映射和时间窗口过滤）。
    time_window : tuple or None, default=None
        时间窗口 (start, end)，仅保留 time_col 在闭区间内的数据。
        若为 None，则使用全部数据。
    title : str or None, default=None
        图表标题，若为 None 则自动生成。
    xlabel : str or None, default=None
        x 轴标签，若为 None 则使用 x_col。
    ylabel : str or None, default=None
        y 轴标签，若为 None 则使用 y_col。
    marker : str, default='o'
        散点的标记样式（传给 plt.scatter）。
    linestyle : str, default=''
        线的样式（如 '-'，'--' 等），若为空则不画连接线。
    show_grid : bool, default=True
        是否显示网格。
    cmap : str or Colormap, default='viridis'
        颜色映射名称，用于将 time_col 映射为颜色。
    show_colorbar : bool, default=True
        是否显示颜色条（标注时间值）。
    power_law_fit : bool, default=False
        是否对过滤后的数据拟合幂律关系 y = x^a，并将拟合曲线画在图上。
    fit_show_legend : bool, default=True
        是否显示拟合曲线的图例条目（仅当 power_law_fit=True 时有效）。
    """
    # 1. 根据时间窗口过滤数据
    filtered_data = data[:]  # 先复制，避免修改原数据
    if time_window is not None:
        start, end = time_window
        filtered_data = [row for row in filtered_data
                         if start <= row[time_col] <= end]

    if not filtered_data:
        raise ValueError("过滤后无数据，请检查时间窗口或数据内容。")

    # 2. 按时间排序（确保连接线按时间先后绘制）
    sorted_data = sorted(filtered_data, key=lambda row: row[time_col])

    # 3. 提取 x, y, 时间值
    x_vals = [row[x_col] for row in sorted_data]
    y_vals = [row[y_col] for row in sorted_data]
    time_vals = [row[time_col] for row in sorted_data]

    # 4. 创建画布


    # 5. 绘制连接线（如果需要）
    if linestyle:
        plt.plot(x_vals, y_vals, linestyle=linestyle, linewidth=1,
                 alpha=0.5, color='gray', zorder=1)

    # 6. 绘制散点，颜色表示时间
    sc = plt.scatter(x_vals, y_vals, c=time_vals, cmap=cmap,
                     marker=marker, alpha=0.8, s=8,zorder=2)

    # 7. 颜色条
    if show_colorbar:
        cbar = plt.colorbar(sc)
        cbar.set_label("$t\,[\mathrm{Myr}]$")

    # 8. 幂律拟合（如果需要）
    if power_law_fit:
        # 过滤掉非正数（因为要对数变换）
        x_pos = np.array(x_vals)
        y_pos = np.array(y_vals)
        mask = (x_pos > 0) & (y_pos > 0)
        if not np.any(mask):
            print("警告：没有同时为正的 x 和 y 值，无法进行幂律拟合。")
        else:
            x_fit = x_pos[mask]
            y_fit = y_pos[mask]
            logx = np.log(x_fit)
            logy = np.log(y_fit)
            # 线性拟合 logy = a * logx + b
            coeffs = np.polyfit(logx, logy, 1)
            a = coeffs[0]          # 幂指数
            b = coeffs[1]          # 对数截距
            # 生成平滑的拟合曲线（原始尺度）
            x_smooth = np.linspace(min(x_fit), max(x_fit), 100)
            logx_smooth = np.log(x_smooth)
            logy_smooth = a * logx_smooth + b
            y_smooth = np.exp(logy_smooth)
            # 绘制拟合曲线
            label = f'Power law fit: $y = x^{{{a:.3f}}}$' if fit_show_legend else ''
            plt.plot(x_smooth, y_smooth, 'r--', linewidth=2,
                     label=label, zorder=3)
            if fit_show_legend:
                plt.legend()

    # 9. 标题、坐标轴标签、刻度等
    if title is not None:
        
        plt.title(title)

    # 对数坐标（保持原函数行为）
    plt.xscale("log")
    plt.yscale("log")

    plt.xlabel(xlabel if xlabel else x_col)
    plt.ylabel(ylabel if ylabel else y_col)

    if show_grid:
        plt.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=300)
    
    plt.show()

import matplotlib.pyplot as plt
import numpy as np

def plot_merger_evolution(data, title=None, xlabel="$t$[Myr]", 
                          ylabel_left="$\\rho_c\,[\mathrm{M_\odot}\,\mathrm{pc}^{-3}]$", 
                          ylabel_right="$M_{max}\,$[$\mathrm{M_\\odot}$]", 
                          log_y=True, log_x=True,
                          marker='o', linestyle='-', show_grid=True, 
                          save=None, fit_power_law=True):
    """
    绘制随时间的并合演化（双轴）：
    - 左轴：中心密度 rho_c
    - 右轴：最大质量 M_max

    并在密度最高值处绘制竖直线，标注于图例中。
    可选：对密度峰值之后的数据进行幂律拟合（rho ∝ t^b），将拟合线及公式添加到图中。

    参数
    ----------
    data : list of dict
        每个字典必须包含 't', 'rhoc0', 'maxmass' 键。
    title : str or None
        图表标题，为 None 时自动生成。
    xlabel : str
        x 轴标签（时间）。
    ylabel_left : str
        左纵轴标签。
    ylabel_right : str
        右纵轴标签。
    marker : str
        数据点的标记样式。
    linestyle : str
        线的样式（如 '-'、'--' 等）。
    show_grid : bool
        是否显示网格（主网格对应左轴）。
    log_y : bool
        左、右轴是否使用对数刻度。
    log_x : bool
        x 轴是否使用对数刻度。
    save : str or None
        若提供文件路径，则保存图片（dpi=300）。
    fit_power_law : bool
        是否对密度峰值之后的数据进行幂律拟合（默认 True）。
    """
    if not data:
        raise ValueError("数据为空，无法绘图。")

    # 1. 按时间排序
    sorted_data = sorted(data, key=lambda x: x['t'])
    times = [row['t'] for row in sorted_data]
    rho = [row['rhoc0'] for row in sorted_data]
    maxmass = [row['maxmass'] for row in sorted_data]

    # 2. 找出 rho_c 最大值对应的时间（取第一个出现的最大值）
    max_rho = max(rho)
    max_rho_time = times[rho.index(max_rho)]

    # 3. 创建双轴图像
    fig, ax1 = plt.subplots(figsize=(6, 4))

    # 左轴：中心密度
    color_left = 'steelblue'
    ax1.plot(times, rho, marker=marker, linestyle=linestyle,
             color=color_left, markersize=2, alpha=0.7, 
             label="$\\rho_c$")

    ax1.set_xlabel(xlabel)
    ax1.set_ylabel(ylabel_left, color='black')
    ax1.tick_params(axis='y')
    
    if show_grid:
        ax1.grid(True, linestyle='--', alpha=0.6)

    # 右轴：最大质量演化
    ax2 = ax1.twinx()
    color_right = 'crimson'
    ax2.plot(times, maxmass, marker=marker, linestyle=linestyle,
             color=color_right, markersize=2, alpha=0.7,
             label="$M_{max}$")
    ax2.set_ylabel(ylabel_right)
    ax2.tick_params(axis='y')

    # 4. 在密度峰值处画竖直线（并加入图例）
    vline = plt.axvline(x=max_rho_time, color='green', linestyle='--', 
                        linewidth=1.5, alpha=1,
                        label=f'max $\\rho_c$ $t$={max_rho_time*1000:.3f}kyr')

    # 5. 幂律拟合（对峰值之后的点）
    fit_label = None
    if fit_power_law:
        # 提取峰值之后的数据点（时间 > max_rho_time）
        mask = np.array(times) > max_rho_time
        t_after = np.array(times)[mask]
        rho_after = np.array(rho)[mask]
        
        if len(t_after) >= 2:
            # 取对数
            log_t = np.log10(t_after)
            log_rho = np.log10(rho_after)
            
            # 线性拟合：log_rho = logA + b * log_t
            coeffs = np.polyfit(log_t, log_rho, 1)
            b = coeffs[0]          # 幂指数
            logA = coeffs[1]       # log10(A)
            A = 10 ** logA
            
            # 生成拟合曲线（从峰值时间到最大时间，足够点数）
            t_fit = np.linspace(max_rho_time, max(times), 100)
            rho_fit = A * (t_fit ** b)
            
            # 绘制拟合线（虚线，颜色与原始数据不同，如深蓝色）
            ax1.plot(t_fit, rho_fit, linestyle='--', color='darkorange', 
                     linewidth=1.5, alpha=1,
                     label=f'$\\rho_c \\propto t^{{{b:.2f}}}$')
            fit_label = f'$\\rho_c = {A:.2e} \\cdot t^{{{b:.2f}}}$'
        else:
            print("警告：峰值之后的数据点不足2个，无法进行幂律拟合。")

    # 6. 合并图例（左轴、右轴、竖直线、拟合线）
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    
    all_lines = lines1 + lines2
    all_labels = labels1 + labels2
    
    # 确保竖直线在列表中
    if vline not in all_lines:
        all_lines.append(vline)
        all_labels.append(vline.get_label())
    
    ax1.legend(all_lines, all_labels, loc='upper left')

    # 7. 标题
    if title is not None:
        ax1.set_title(title)

    # 8. 对数刻度设置（在绘制完所有内容后设置，以免影响布局）
    if log_x:
        ax1.set_xscale('log')
    if log_y:
        ax1.set_yscale('log')
        ax2.set_yscale('log')

    # 9. 保存与显示
    if save:
        plt.savefig(save, dpi=300, bbox_inches='tight')
    plt.tight_layout()
    plt.show()
if __name__ == '__main__':
    plt.rcParams.update({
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
        }) 
    col_names, data = read_data("core.txt")
    
    #plot_relation(data, "t", "rhoc0" ,title="", xlabel=r"$t\,[\mathrm{Myr}]$", ylabel=r"$\rho_c\,[\mathrm{M_\odot}\,\mathrm{pc}^{-3}]$",linestyle='-')
    #plot_relation(data, "t", "sigma0" ,title="", xlabel=r"$t\,[\mathrm{Myr}]$", ylabel=r"$v_c[\mathrm{km/s}]$",linestyle='-',save="central_v")
    #plot_relation_with_time(data, x_col="maxmass", y_col="rhoc0", time_col="t", xlabel="$M_{max} / M_\\odot$", ylabel="$\\rho _c / M_\odot pc^{-3}$",save="rhoc-M_max",time_window=(0.0040,0.0060))
    #plot_relation_with_time(data, x_col="rcore0", y_col="rhoc0", time_col="t", xlabel="$r\, [\mathrm{pc}]$", ylabel="$\\rho_c\,[\mathrm{M_\odot}\,\mathrm{pc}^{-3}]$",save="rhoc-r",time_window=(0,0.0040))
    plot_merger_evolution(data, title=None,save="mergerdensity")
                  
    