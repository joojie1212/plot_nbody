import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from collections import deque

# ================== 四叉树节点类 ==================
class QuadTreeNode:
    """四叉树节点，表示一个矩形区域"""
    def __init__(self, bounds, capacity, max_depth, depth=0):
        """
        bounds: (xmin, xmax, ymin, ymax) 矩形边界
        capacity: 节点内点数量阈值，超过则考虑分裂
        max_depth: 最大递归深度
        depth: 当前节点深度
        """
        self.bounds = bounds
        self.capacity = capacity
        self.max_depth = max_depth
        self.depth = depth
        self.points = []          # 存储该节点内的点（仅叶子节点有效）
        self.children = None      # 四个子节点，非 None 表示已分裂

    def is_leaf(self):
        """判断是否为叶子节点"""
        return self.children is None

    def subdivide(self):
        """将当前区域四等分，创建四个子节点"""
        xmin, xmax, ymin, ymax = self.bounds
        cx = (xmin + xmax) / 2.0
        cy = (ymin + ymax) / 2.0

        # 四个子区域的边界
        bounds_nw = (xmin, cx, cy, ymax)   # 左上
        bounds_ne = (cx, xmax, cy, ymax)   # 右上
        bounds_sw = (xmin, cx, ymin, cy)   # 左下
        bounds_se = (cx, xmax, ymin, cy)   # 右下

        # 创建子节点，深度+1
        self.children = [
            QuadTreeNode(bounds_nw, self.capacity, self.max_depth, self.depth + 1),
            QuadTreeNode(bounds_ne, self.capacity, self.max_depth, self.depth + 1),
            QuadTreeNode(bounds_sw, self.capacity, self.max_depth, self.depth + 1),
            QuadTreeNode(bounds_se, self.capacity, self.max_depth, self.depth + 1),
        ]

    def get_child_index(self, point):
        """判断点属于哪个子区域 (0:NW, 1:NE, 2:SW, 3:SE)"""
        x, y = point
        xmin, xmax, ymin, ymax = self.bounds
        cx = (xmin + xmax) / 2.0
        cy = (ymin + ymax) / 2.0
        if x < cx:
            if y >= cy:
                return 0  # NW
            else:
                return 2  # SW
        else:
            if y >= cy:
                return 1  # NE
            else:
                return 3  # SE

    def add_point(self, point):
        """向节点中添加一个点（构建树时使用，由外部递归构建函数调用）"""
        self.points.append(point)


# ================== 递归构建四叉树（自适应划分）==================
def build_quadtree(node):
    """
    递归构建四叉树：
    如果当前节点内点数超过容量且深度未达最大深度，则分裂并将点分配到子节点，
    然后对每个子节点递归构建。否则停止分裂，该节点成为叶子。
    """
    # 分裂条件：点数超限 且 未达最大深度 且 尚未分裂
    if len(node.points) > node.capacity and node.depth < node.max_depth and node.is_leaf():
        # 执行分裂
        node.subdivide()
        # 将当前节点的点分配到子节点
        for pt in node.points:
            child_idx = node.get_child_index(pt)
            node.children[child_idx].add_point(pt)
        # 清空当前节点的点（变为内部节点）
        node.points = []
        # 递归构建每个子节点
        for child in node.children:
            build_quadtree(child)


def collect_leaves(node, leaves):
    """递归收集所有叶子节点"""
    if node.is_leaf():
        leaves.append(node)
    else:
        for child in node.children:
            collect_leaves(child, leaves)


# ================== 生成中间密边缘稀疏的点云 ==================
def generate_dense_center_points(n_points, x_range=(-1, 1), y_range=(-1, 1)):
    """
    生成 n_points 个二维点，分布为中心密集、边缘稀疏。
    采用二维高斯分布（均值0，标准差0.35），然后裁剪到矩形边界内。
    """
    # 标准差0.35，使得大部分点集中在中心区域，边界处稀疏
    sigma = 0.35
    points = []
    while len(points) < n_points:
        x = np.random.normal(0, sigma)
        y = np.random.normal(0, sigma)
        # 确保点在范围内
        if x_range[0] <= x <= x_range[1] and y_range[0] <= y <= y_range[1]:
            points.append((x, y))
    return points


# ================== 绘制四叉树网格（实线） ==================
def draw_quadtree_grid(ax, node):
    """递归绘制四叉树的网格边界（每个节点边界都绘制，形成清晰的自适应网格）"""
    if node.is_leaf():
        # 绘制叶子节点边界（实线）
        xmin, xmax, ymin, ymax = node.bounds
        rect = patches.Rectangle(
            (xmin, ymin), xmax - xmin, ymax - ymin,
            linewidth=1, edgecolor='black', facecolor='none'
        )
        ax.add_patch(rect)
    else:
        for child in node.children:
            draw_quadtree_grid(ax, child)


# ================== 新增功能：虚线圆 + 中心连线 ==================
def draw_center_connections(ax, points, center=(0, 0), rin=0.3, rout=0.6):
    """
    在指定坐标系中绘制以 center 为圆心的两个虚线圆（半径 rin 和 rout），
    并将所有距离中心小于 rin 的点与中心点用实线连接。
    
    参数:
        ax: matplotlib axes 对象
        points: 点列表，每个元素为 (x, y)
        center: 圆心坐标 (cx, cy)，默认为 (0,0)
        rin: 内圆半径，圆内的点会与中心连线
        rout: 外圆半径，仅用于虚线标示
    """
    cx, cy = center

    # 1. 绘制两个虚线圆
    # 内圆 (rin)
    circle_in = patches.Circle(
        (cx, cy), rin, 
        linewidth=1.5, edgecolor='red', facecolor='none', 
        linestyle='dashed', label=f'rin = {rin}'
    )
    ax.add_patch(circle_in)
    # 外圆 (rout)
    circle_out = patches.Circle(
        (cx, cy), rout, 
        linewidth=1.5, edgecolor='blue', facecolor='none', 
        linestyle='dashed', label=f'rout = {rout}'
    )
    ax.add_patch(circle_out)

    # 2. 找出内圆内的所有点，并连接到中心点
    inside_points = []
    for pt in points:
        x, y = pt
        if (x - cx)**2 + (y - cy)**2 < rin**2:
            inside_points.append(pt)

    # 绘制连线（使用细灰线，半透明，避免过于突兀）
    for pt in inside_points:
        ax.plot([cx, pt[0]], [cy, pt[1]], color='green', linewidth=0.8, alpha=0.8)
    
    # 3. 可选：在中心点绘制一个明显的标记（红色星号或圆点）
    ax.scatter([cx], [cy], s=100, c='red', marker='*', edgecolors='black', zorder=5)


# ================== 主程序 ==================
def main():
    # 参数设置
    N_POINTS = 200               # 生成的点数
    CAPACITY = 3                 # 每个节点最多容纳点数，超过则分裂
    MAX_DEPTH = 10               # 最大细分深度
    BOUNDS = (-1, 1, -1, 1)      # 根区域范围 [xmin, xmax, ymin, ymax]
    xmin, xmax, ymin, ymax = BOUNDS

    # 新增参数：虚线圆的半径
    R_IN = 0.2    # 内圆半径，此范围内的点将与中心连线
    R_OUT = 0.6   # 外圆半径，仅作虚线标示

    # 1. 生成中间密边缘稀疏的点集
    print("正在生成中间密边缘稀疏的点云...")
    points = generate_dense_center_points(N_POINTS, (xmin, xmax), (ymin, ymax))

    # 2. 构建四叉树，将点集加入根节点
    root = QuadTreeNode(BOUNDS, CAPACITY, MAX_DEPTH, depth=0)
    for pt in points:
        root.add_point(pt)
    print("正在构建自适应四叉树...")
    build_quadtree(root)   # 递归划分

    # 统计叶子节点数量
    leaves = []
    collect_leaves(root, leaves)
    print(f"四叉树构建完成，共 {len(leaves)} 个叶子节点（网格单元）。")

    # 3. 绘图
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_aspect('equal')

    # --- 先绘制虚线圆和中心连线（避免覆盖点云）---
    # 注意：为了视觉效果，也可以先画点云再画连线，这里选择先画连线再画点云使连线在点下面
    draw_center_connections(ax, points, center=(0, 0), rin=R_IN, rout=R_OUT)

    # 绘制点云（半透明，便于观察网格）
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    ax.scatter(xs, ys, s=20, c='blue', alpha=0.6, edgecolors='none', label='Stars')

    # 绘制四叉树网格（实线）
    draw_quadtree_grid(ax, root)

    # 设置坐标轴范围（取消注释可显示坐标轴）
    # ax.set_xlim(xmin, xmax)
    # ax.set_ylim(ymin, ymax)
    # ax.set_title("Quadtree Adaptive Grid (Imitating Octree in 2D)\nDense Center, Sparse Periphery", fontsize=12)
    # ax.set_xlabel("X")
    # ax.set_ylabel("Y")

    ax.legend(loc='upper right')
    ax.grid(False)   # 不显示背景网格，只显示四叉树网格
    ax.axis('off')   # 隐藏坐标轴

    plt.tight_layout()
    plt.savefig("quadtree.png", dpi=300)  
    plt.show()


if __name__ == "__main__":
    main()
    


