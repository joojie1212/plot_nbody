import matplotlib.pyplot as plt
import numpy as np
np.random.seed(42)
from matplotlib.patches import Circle

# ===============================
# 1. 生成主体粒子：高斯分布 + 随机中心偏移
# ===============================
center_shift = np.random.uniform(-2.0, 2.0, size=2)   # 随机偏移
n_main = 3000
sigma = 1.5
x_main = np.random.normal(center_shift[0], sigma, n_main)
y_main = np.random.normal(center_shift[1], sigma, n_main)

# 添加均匀背景噪声粒子（外部随机背景）
n_noise = 600                                          # 噪声粒子数
x_noise = np.random.uniform(-6, 6, n_noise)
y_noise = np.random.uniform(-6, 6, n_noise)

# 合并所有粒子（用于计算和整体展示）
x_all = np.concatenate([x_main, x_noise])
y_all = np.concatenate([y_main, y_noise])

# 全局质心（基于所有粒子，包括噪声）
init_center = np.array([np.mean(x_all), np.mean(y_all)])

# ===============================
# 2. 定义收缩球迭代函数
# ===============================
def sphere_centroid(x, y, center, radius):
    """返回半径为 radius 的球内所有粒子的质心"""
    dx = x - center[0]
    dy = y - center[1]
    r2 = dx*dx + dy*dy
    mask = r2 < radius*radius
    if np.sum(mask) == 0:
        return center
    cx = np.mean(x[mask])
    cy = np.mean(y[mask])
    return np.array([cx, cy])

# ===============================
# 3. 设置四个迭代步骤的参数（逐步缩小半径、更新中心）
# ===============================
r0 = 4.0
c0 = init_center.copy()

r1 = 2.8
c1 = sphere_centroid(x_all, y_all, c0, r0)

r2 = 1.8
c2 = sphere_centroid(x_all, y_all, c1, r1)

r3 = 1.0
c3 = sphere_centroid(x_all, y_all, c2, r2)

# ===============================
# 4. 绘图：2行2列子图，区分主体与噪声
# ===============================
fig, axes = plt.subplots(2, 2, figsize=(10, 10))
ax1, ax2, ax3, ax4 = axes.flatten()

# 辅助绘图函数：绘制背景（所有点）+ 高亮球内粒子
def plot_scene(ax, x_all, y_all, x_main, y_main, x_noise, y_noise, center, radius, title):
    # 先绘制所有点（主体深灰，噪声浅蓝，区分明显）
    ax.scatter(x_main, y_main, s=1, color='gray', alpha=0.6, label='main')
    ax.scatter(x_noise, y_noise, s=1, color='lightblue', alpha=0.5, label='noise')
    # 高亮当前球体内的粒子（不论类型）
    dx = x_all - center[0]
    dy = y_all - center[1]
    inside = (dx*dx + dy*dy) < radius*radius
    ax.scatter(x_all[inside], y_all[inside], s=1, color='black', alpha=0.8)
    # 画红色圆圈和中心点
    circle = Circle(center, radius, edgecolor='red', facecolor='none', linewidth=1.5)
    ax.add_patch(circle)
    ax.plot(center[0], center[1], 'rx', markersize=10, markeredgewidth=2)
    ax.set_aspect('equal')
    ax.set_title(title)
    ax.set_xlim(-6, 6)
    ax.set_ylim(-6, 6)

# 子图1：初始大球（全局质心受噪声影响）
plot_scene(ax1, x_all, y_all, x_main, y_main, x_noise, y_noise, c0, r0,
           'Step 0: Initial large sphere\nCenter = global centroid (incl. noise)')

# 子图2：第一次收缩，中心更新为球内质心
plot_scene(ax2, x_all, y_all, x_main, y_main, x_noise, y_noise, c1, r1,
           'Step 1: Shrink sphere\nCenter = centroid of inner particles')

# 子图3：第二次收缩，进一步缩小半径
plot_scene(ax3, x_all, y_all, x_main, y_main, x_noise, y_noise, c2, r2,
           'Step 2: Further shrink\nCenter moving to high-density region')

# 子图4：最终核心，收敛至主体密度峰值（对噪声鲁棒）
plot_scene(ax4, x_all, y_all, x_main, y_main, x_noise, y_noise, c3, r3,
           'Step 3: Final core\nConverged to density peak (robust to noise)')

plt.tight_layout()
plt.savefig('shrinking_sphere_with_noise.png', dpi=300)
plt.show()