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
                  marker='o', linestyle='', show_grid=True, save="central_e"):
    """
    绘制 x_col 与 y_col 的关系图，并添加 y=0.98 水平线。
    data: 字典列表
    """
    x_vals = [row[x_col] for row in data]
    y_vals = [1 if row[y_col] > 1 else row[y_col] for row in data]

    # 绘制原始数据
    plt.plot(x_vals, y_vals, marker=marker, linestyle=linestyle, markersize=3, alpha=0.7)

    # 计算 y>0.98 和 y<0.98 的粒子数（等于0.98的不计入）
    count_above = sum(1 for y in y_vals if y > 0.99)
    count_below = sum(1 for y in y_vals if y < 0.99)

    # 绘制 y=0.98 水平线，并在图例中显示统计结果
    plt.axhline(y=0.99, color='r', linestyle='--',
                label=f'y=0.99 (>{0.99}: {count_above})')
    plt.legend()

    # 设置标题、坐标轴标签等
    if title is None:
        title = f"{y_col} vs {x_col}"
    plt.title(title)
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
                          ylabel_left="Cumulative mergers", 
                          ylabel_right="Max mass [$\mathrm{M_\\odot}$]",log_y=False, log_x=False,
                          marker='o', linestyle='-', show_grid=True, 
                          save=None, cumulative_max=True):
    """
    绘制随时间的并合演化（双轴）：
    - 左轴：总累计并合数量 + 与最大质量相关的累计并合数量
    - 右轴：最大质量演化（除以30）

    参数
    ----------
    data : list of dict
        每个字典必须包含 'm1', 'm2', 't' 键。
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
    save : str or None
        若提供文件路径，则保存图片（dpi=300）。
    cumulative_max : bool, default=True
        右轴最大质量的演化方式：
        - True: 绘制历史最大质量（单调不减）。
        - False: 绘制每个并合事件中 max(m1, m2) 的原始值。
    """
    if not data:
        raise ValueError("数据为空，无法绘图。")

    # 1. 按时间排序
    sorted_data = sorted(data, key=lambda x: x['t'])
    times = [row['t'] for row in sorted_data]
    n_events = len(times)

    # 2. 累计并合数量（总计数）
    cumulative_total = np.arange(1, n_events + 1)

    # 3. 计算每个事件的最大质量，并确定历史最大值
    event_max = [max(row['m1'], row['m2']) for row in sorted_data]
    historical_max = []
    current_max = -np.inf
    for m in event_max:
        if m > current_max:
            current_max = m
        historical_max.append(current_max)

    # 4. 计算“与最大质量相关的累计并合数量”
    # 定义：事件 i 的 event_max[i] 等于当前历史最大值 historical_max[i] 时，视为相关并合
    related_mask = [event_max[i] == historical_max[i] for i in range(n_events)]
    cumulative_related = np.cumsum(related_mask)  # 累计相关次数

    # 5. 右轴的最大质量曲线
    if cumulative_max:
        max_masses_plot = historical_max
    else:
        max_masses_plot = event_max
    max_masses_plot = np.array(max_masses_plot)  

    # 6. 创建双轴图像
    fig, ax1 = plt.subplots(figsize=(6, 4))

    # 左轴：总累计数量
    color_left1 = 'steelblue'
    ax1.plot(times, cumulative_total, marker=marker, linestyle=linestyle,
             color=color_left1, markersize=2, alpha=0.7, 
             label="Total merger counts")
    # 左轴：与最大质量相关的累计数量
    color_left2 = 'darkorange'
    ax1.plot(times, cumulative_related, marker=marker, linestyle=linestyle,
             color=color_left2, markersize=2, alpha=0.7,
             label="Mergers related to max mass")

    ax1.set_xlabel(xlabel)
    ax1.set_ylabel(ylabel_left, color='black')
    ax1.tick_params(axis='y')
    ax1.legend(loc='upper left')
    if show_grid:
        ax1.grid(True, linestyle='--', alpha=0.6)

    # 右轴：最大质量演化
    ax2 = ax1.twinx()
    color_right = 'crimson'
    ax2.plot(times, max_masses_plot, marker=marker, linestyle=linestyle,
             color=color_right, markersize=2, alpha=0.5,
             label="Max mass")
    ax2.set_ylabel(ylabel_right)
    ax2.tick_params(axis='y')
    ax2.legend(loc='lower right')

    # 标题
    if title is not None:
       plt.title(title)
    if log_y:
        ax1.set_yscale('log')
        ax2.set_yscale('log')
    if log_x:
        ax1.set_xscale('log')
    # 保存
    if save:
        plt.savefig(save, dpi=300, bbox_inches='tight')

    plt.tight_layout()
    plt.show()

import matplotlib.pyplot as plt
import numpy as np

def plot_maxmass_evolution(data, t_col='t', m1_col='m1', m2_col='m2',
                           cumulative_max=True, time_window=None,
                           title=None, xlabel=None, ylabel=None,
                           marker='o', linestyle='-', show_grid=True,
                           power_law_fit=True, fit_show_legend=True,
                           save=None):
    """
    绘制最大质量随时间的演化图（pyplot 风格）。
    - 可选绘制连接线（按时间顺序）。
    - 可选对数据（过滤后）进行幂律拟合，图例仅显示正比关系 M ∝ t^b。

    参数
    ----------
    data : list of dict
        数据列表，每个元素包含时间、m1、m2 等字段。
    t_col : str, default='t'
        时间字段名。
    m1_col : str, default='m1'
        第一个质量字段名。
    m2_col : str, default='m2'
        第二个质量字段名。
    cumulative_max : bool, default=True
        若 True，绘制历史最大质量（单调不减）；
        若 False，绘制每次并合事件中的 max(m1, m2) 原始值。
    time_window : tuple or None, default=None
        时间窗口 (start, end)，仅保留 t_col 在闭区间内的数据。
        若为 None，使用全部数据。
    title : str or None, default=None
        图表标题，若为 None 则自动生成。
    xlabel : str or None, default=None
        x 轴标签，若为 None 则使用 t_col。
    ylabel : str or None, default=None
        y 轴标签，若为 None 则根据 cumulative_max 自动生成。
    marker : str, default='o'
        散点标记样式。
    linestyle : str, default='-'
        连接线的样式（如 '-'、'--' 等），设为空字符串 '' 则不画连线。
    show_grid : bool, default=True
        是否显示网格。
    power_law_fit : bool, default=True
        是否对 (t, M_max) 进行幂律拟合（忽略 x 轴零值或负值）。
    fit_show_legend : bool, default=True
        是否在图上显示拟合公式的图例（仅显示正比关系）。
    save : str or None, default=None
        若提供文件路径，则保存图片（dpi=300）。
    """
    # 1. 根据时间窗口过滤
    filtered = data[:]
    if time_window is not None:
        start, end = time_window
        filtered = [row for row in filtered if start <= row[t_col] <= end]
    if not filtered:
        raise ValueError("过滤后无数据，请检查时间窗口或数据内容。")

    # 2. 按时间排序
    sorted_data = sorted(filtered, key=lambda x: x[t_col])
    times = np.array([row[t_col] for row in sorted_data])
    m1s = np.array([row[m1_col] for row in sorted_data])
    m2s = np.array([row[m2_col] for row in sorted_data])
    event_max = np.maximum(m1s, m2s)          # 每次并合的 max(m1, m2)

    # 3. 计算历史最大质量（累计单调不减）
    historical_max = np.maximum.accumulate(event_max)

    # 4. 选择要绘制的 y 值
    if cumulative_max:
        y_vals = historical_max
        default_ylabel = "Historical maximum mass $M_{\\rm max}^{\\rm hist}$ / $M_\\odot$"
    else:
        y_vals = event_max
        default_ylabel = "Event max mass $\\max(m_1,m_2)$ / $M_\\odot$"

    # 5. 创建画布并绘图（使用 pyplot 接口）
    plt.figure(figsize=(6, 4))

    # 6. 绘制连接线（按时间顺序）
    if linestyle:
        plt.plot(times, y_vals, linestyle=linestyle, linewidth=1.5,
                 alpha=0.7, zorder=1)

    # 7. 绘制散点（固定颜色，默认蓝色）
    plt.scatter(times, y_vals, marker=marker, alpha=0.8, s=2, zorder=2)

    # 8. 幂律拟合（使用正数数据），图例仅显示正比关系
    if power_law_fit:
        mask = (times > 0) & (y_vals > 0)
        if np.sum(mask) < 2:
            print("警告：正数值点不足2个，无法进行幂律拟合。")
        else:
            t_pos = times[mask]
            y_pos = y_vals[mask]
            logt = np.log(t_pos)
            logy = np.log(y_pos)
            coeffs = np.polyfit(logt, logy, 1)
            b = coeffs[0]          # 幂指数
            logA = coeffs[1]       # ln(A)
            A = np.exp(logA)
            # 生成平滑拟合曲线
            t_smooth = np.linspace(t_pos.min(), t_pos.max(), 100)
            y_smooth = A * (t_smooth ** b)
            label = None
            if fit_show_legend:
                # 只显示正比关系，不显示系数 A
                label = f'$M \propto t^{{{b:.3f}}}$'
            plt.plot(t_smooth, y_smooth, 'r--', linewidth=1.5,
                     label=label, zorder=3)
            if fit_show_legend:
                plt.legend()

    # 9. 标题与轴标签
    if title is None:
        title = f"Maximum mass evolution ({'cumulative' if cumulative_max else 'event'})"
    plt.title(title)

    plt.xlabel(xlabel if xlabel else t_col)
    plt.ylabel(ylabel if ylabel else default_ylabel)

    # 对数坐标（常见于天体物理演化）
    plt.xscale('log')
    plt.yscale('log')

    if show_grid:
        plt.grid(True, linestyle='--', alpha=0.6)

    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=300, bbox_inches='tight')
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
    col_names, data = read_data("merged_binary_params.txt")
    
    plot_relation(data, "t", "e",title="", xlabel="$t[\mathrm{Myr}]$", ylabel="$Eccentricity$",linestyle='')
    #plot_merger_evolution(data, title=None,   save="mergercount")
    #plot_maxmass_evolution(data,save='maxmasstime', cumulative_max=True, time_window=(0.004, 0.006))