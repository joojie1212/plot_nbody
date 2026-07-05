import os
import re
import glob
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation
class Plot_Nbody():
    def __init__(self):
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
        plt.figure()
        return
    def read_particles(self,filename,filetype,interrupt_mode='bse',ptype=1):
        #print("ENTER read_particles", filetype)
        if filetype=='PeTar':
            import petar
            particle = petar.Particle(interrupt_mode=interrupt_mode)
            header = petar.PeTarDataHeader(filename)
            particle.loadtxt(filename, skiprows=1)
            self.t=header.time
            self.pos = particle.pos
            self.mass = particle.mass
            self.vel = particle.vel
            self.pot=particle.pot
            
        elif filetype=='GADGET2':
            #("start reading ")
            from readgadget.readgadget import readsnap,readhead,readheader
            self.pos = readsnap(filename, "pos", ptype)
            self.vel = readsnap(filename, "vel", ptype)
            self.mass = readsnap(filename, "mass", ptype)
            self.t=readheader(filename,"time")
            #print(self.pos)
            
        else:
            print("")
        return
    def set_unit(self,UnitMass_in_g=1.989e33,UnitVelocity_in_cm_per_s=1e5,UnitLength_in_cm=3.085677581e18):
        """
        default:pc,km/s,M_sun
        """
        self.UnitMass_in_g = UnitMass_in_g
        self.UnitVelocity_in_cm_per_s = UnitVelocity_in_cm_per_s
        self.UnitLength_in_cm =UnitLength_in_cm
        UnitTime_in_s = self.UnitLength_in_cm / self.UnitVelocity_in_cm_per_s
        G_cgs = 6.67430e-8  # cm^3 g^-1 s^-2
        self.G = G_cgs * (self.UnitMass_in_g * UnitTime_in_s**2) / (self.UnitLength_in_cm**3)
        return

    def get_snapshot_files(self, path_pattern, max_index=None):
        files = glob.glob(path_pattern)
        valid_files = []
        
        for f in files:
            name = os.path.basename(f)
            
            # 只匹配 data.数字 格式
            match = re.match(r'^data\.(\d+)$', name)
            
            if match:
                idx = int(match.group(1))
                if max_index is None or idx <= max_index:
                    valid_files.append((idx, f))
        
        valid_files.sort(key=lambda x: x[0])
        return [f for _, f in valid_files]
    def find_center(self, n_iter=5, frac=0.2, vel_clip_iter=3, sigma=5.0):

        # ---------------------------
        # 1. shrinking sphere 找空间中心
        # ---------------------------
        idx = np.arange(len(self.pos))

        self.x_center = np.sum(
            self.pos * self.mass[:, None], axis=0
        ) / self.mass.sum()

        for _ in range(n_iter):

            p = self.pos[idx]
            m = self.mass[idx]

            dr = p - self.x_center
            r2 = np.sum(dr * dr, axis=1)

            k = int(frac * len(r2))
            if k < 50:
                break

            cut = np.partition(r2, k)[k]
            keep = r2 < cut

            if np.sum(keep) == 0:
                break

            idx = idx[keep]

            self.x_center = np.sum(
                self.pos[idx] * self.mass[idx, None], axis=0
            ) / self.mass[idx].sum()

        # ---------------------------
        # 2. 初始速度中心
        # ---------------------------
        vidx = idx.copy()

        self.v_center = np.sum(
            self.vel[vidx] * self.mass[vidx, None], axis=0
        ) / self.mass[vidx].sum()
        """
        # ---------------------------
        # 3. sigma clipping 去除高速离群星
        # ---------------------------
        for _ in range(vel_clip_iter):

            vrel = self.vel[vidx] - self.v_center
            vspeed = np.linalg.norm(vrel, axis=1)

            v_std = np.std(vspeed)

            if v_std == 0:
                break

            keep = vspeed < sigma * v_std

            if np.sum(keep) < 10:
                break

            vidx = vidx[keep]

            self.v_center = np.sum(
                self.vel[vidx] * self.mass[vidx, None], axis=0
            ) / self.mass[vidx].sum()
        """
        return self.x_center, self.v_center
    def plot_energy_angular_momentum(
        self,
        bins=300,
        cmap='inferno',
        log_density=False,
        range=None,flag_show=True,flag_title=True
    ):
        """
        Phase-space density plot: Energy vs log10 Angular Momentum

        Parameters
        ----------
        eminemaxlminlmax : array-like or None
            [Emin, Emax, logLmin, logLmax,vmin,vmax]
            If provided -> fixed plotting range
            If None -> percentile auto range
        """



        # -----------------------------------
        # center check
        # -----------------------------------
        if not hasattr(self, "x_center") or not hasattr(self, "v_center"):
            self.find_center()

        # -----------------------------------
        # center frame
        # -----------------------------------
        r = self.pos - self.x_center
        v = self.vel - self.v_center

        vv2 = np.sum(v * v, axis=1)

        # -----------------------------------
        # Energy
        # -----------------------------------
        E = (0.5 * vv2 + self.pot) * self.mass

        # -----------------------------------
        # Angular momentum
        # -----------------------------------
        Lvec = np.cross(r, v)
        L = np.linalg.norm(Lvec, axis=1) * self.mass

        # log transform
        L = np.log10(L + 1e-12)

        # -----------------------------------
        # mask valid particles
        # -----------------------------------
        mask = np.isfinite(E) & np.isfinite(L) & (E < 0)

        E = E[mask]
        L = L[mask]

        # -----------------------------------
        # range selection
        # -----------------------------------
        if range is not None:
            if len(range) != 6:
                raise ValueError("eminemaxlminlmax must be [Emin, Emax, Lmin, Lmax,vmin,vmax]")

            e_min, e_max, l_min, l_max,v_min,v_max = range
        else:
            e_min, e_max = np.percentile(E, [0.5, 99.5])
            l_min, l_max = np.percentile(L, [0.5, 99.5])
            v_min=None
            v_max=None

        # -----------------------------------
        # histogram
        # -----------------------------------
        H, xedges, yedges = np.histogram2d(
            E, L,
            bins=bins,
            range=[[e_min, e_max], [l_min, l_max]]
        )

        if log_density:
            H = np.log10(H + 1)

        # -----------------------------------
        # plot
        # -----------------------------------
        plt.pcolormesh(
            xedges,
            yedges,
            H.T,
            shading='auto',
            cmap=cmap,
            vmin=v_min,
            vmax=v_max
        )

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
    def plot_density_map(
        self,
        bins=200,
        vbins=None,
        cmap='viridis',
        log_density=True,
        range=None,
        m_threshold=300,
        flag_show=True,
        flag_title=False,
        flag_velocity=False,   # ⭐ 新增开关
        flag_rcore=False,
        flag_legend=False,
        save=None,
        dpi=300
    ):
        """
        2D spatial density map with optional massive particle overlay

        Parameters
        ----------
        range : [xmin, xmax, ymin, ymax, vmin, vmax] or None
            If None -> percentile auto range
        """



        # -----------------------------------
        # center check
        # -----------------------------------
        
        self.find_center()

        # -----------------------------------
        # center frame (physical units: mpc -> kpc scaling you used)
        # -----------------------------------
        pos = self.pos
        mass = self.mass

        center = self.x_center

        x = (pos[:, 0] - center[0]) * 1000
        y = (pos[:, 1] - center[1]) * 1000

        # -----------------------------------
        # mask region
        # -----------------------------------
        if range is not None:
            if len(range) != 6:
                raise ValueError("range must be [xmin, xmax, ymin, ymax]")

            x_min, x_max, y_min, y_max,v_min,v_max = range

            mask = (
                (x >= x_min) & (x <= x_max) &
                (y >= y_min) & (y <= y_max)
            )
        else:
            mask = np.ones_like(x, dtype=bool)

            x_min, x_max = np.percentile(x, [20, 80])
            y_min, y_max = np.percentile(y, [20, 80])
            v_min=None
            v_max=None

        x_plot = x[mask]
        y_plot = y[mask]

        # -----------------------------------
        # histogram (adaptive grid control)
        # -----------------------------------
        H, xedges, yedges = np.histogram2d(
            x_plot,
            y_plot,
            bins=bins,
            range=[[x_min, x_max], [y_min, y_max]]
        )

        if log_density:
            H = np.log10(H + 1)

        # -----------------------------------
        # plot
        # -----------------------------------


        im = plt.pcolormesh(
            xedges,
            yedges,
            H.T,
            shading='auto',
            cmap=cmap,
            vmin=v_min,
            vmax=v_max
        )

        cbar = plt.colorbar(im)
        cbar.set_label('log density' if log_density else 'counts')

        # -----------------------------------
        # massive particles
        # -----------------------------------
        if m_threshold is not None:
            massive_mask = mass > m_threshold

            x_massive = x[massive_mask]
            y_massive = y[massive_mask]
            m_massive = mass[massive_mask]

            # apply same range cut
            m_mask = np.ones_like(x_massive, dtype=bool)

            
            m_mask = (
                    (x_massive >= x_min) & (x_massive <= x_max) &
                    (y_massive >= y_min) & (y_massive <= y_max)
                )

            x_massive = x_massive[m_mask]
            y_massive = y_massive[m_mask]
            m_massive = m_massive[m_mask]

            plt.scatter(
                x_massive,
                y_massive,
                s=60,
                edgecolors='red',
                facecolors='none',
                linewidths=1.5,
                label='Massive BH'
            )

            # -----------------------------------
            # annotation
            # -----------------------------------
            for xi, yi, mi in zip(x_massive, y_massive, m_massive):
                plt.annotate(
                    f'{mi:.0f} $M_\\odot$',
                    xy=(xi, yi),
                    xytext=(xi + 0.2, yi + 0.2),
                    color='red',
                    fontsize=10,
                    arrowprops=dict(arrowstyle='->', color='red', lw=1)
                )
        if flag_velocity:
            if not hasattr(self, "vel"):
                raise AttributeError("self.vel is required for velocity field plotting")

            v = self.vel
            if not hasattr(self, "v_center"):
                raise AttributeError("self.v_center is required for velocity centering")

            # -----------------------------------
            # subtract bulk velocity
            # -----------------------------------
            v_center = self.v_center
            vx = v[:, 0] - v_center[0]
            vy = v[:, 1] - v_center[1]

            # -----------------------------------
            # mask selection
            # -----------------------------------
            vx_plot = vx[mask]
            vy_plot = vy[mask]
            x_vplot = x_plot
            y_vplot = y_plot

            mass = self.mass
            mass_plot = mass[mask]

            # -----------------------------------
            # vbins selection
            # -----------------------------------
            if vbins is None:
                vbins_x = bins
                vbins_y = bins
            else:
                vbins_x, vbins_y = vbins, vbins

            # -----------------------------------
            # mass-weighted momentum field
            # -----------------------------------
            vx_sum, xedges_v, yedges_v = np.histogram2d(
                x_vplot,
                y_vplot,
                bins=[vbins_x, vbins_y],
                range=[[x_min, x_max], [y_min, y_max]],
                weights=mass_plot * vx_plot
            )

            vy_sum, _, _ = np.histogram2d(
                x_vplot,
                y_vplot,
                bins=[vbins_x, vbins_y],
                range=[[x_min, x_max], [y_min, y_max]],
                weights=mass_plot * vy_plot
            )

            mass_sum, _, _ = np.histogram2d(
                x_vplot,
                y_vplot,
                bins=[vbins_x, vbins_y],
                range=[[x_min, x_max], [y_min, y_max]],
                weights=mass_plot
            )

            # -----------------------------------
            # avoid division by zero
            # -----------------------------------
            mask_v = mass_sum > 0

            vx_mean = np.zeros_like(vx_sum)
            vy_mean = np.zeros_like(vy_sum)

            vx_mean[mask_v] = vx_sum[mask_v] / mass_sum[mask_v]
            vy_mean[mask_v] = vy_sum[mask_v] / mass_sum[mask_v]

            # -----------------------------------
            # grid centers
            # -----------------------------------
            xv = 0.5 * (xedges_v[:-1] + xedges_v[1:])
            yv = 0.5 * (yedges_v[:-1] + yedges_v[1:])
            Xv, Yv = np.meshgrid(xv, yv, indexing='ij')

            # -----------------------------------
            # quiver plot
            # -----------------------------------
            v_norm = np.sqrt(vx_mean**2 + vy_mean**2)
            v_scale = np.nanmax(v_norm)
            plt.quiver(
                Xv,
                Yv,
                vx_mean / v_scale,
                vy_mean / v_scale,
                color='purple',
                scale=20,   # 可以再调大一点
                width=0.002,
                alpha=0.8
            )
        if flag_rcore:
            rhoc0, sigma0, rcore0, n0, ncore, mcore = self.rhoc_center()
            rcore = rcore0 * 1000

            # ========== 添加 rcore 半径的圆 ==========
            from matplotlib.patches import Circle

            # 圆心坐标 – 请根据你的实际情况设置（例如 self.center_x, self.center_y）
            

            # 绘制圆（空心，蓝色边框，线宽1.5，虚线）
            circle = Circle(
                (0.0, 0.0),
                rcore,
                fill=False,
                edgecolor='orange',
                linewidth=1.5,
                linestyle='--',
                label=f'r = {rcore:.3f}'
            )                                               
            plt.gca().add_patch(circle)
        # -----------------------------------
        # labels
        # -----------------------------------
        plt.xlabel('$x \,[\mathrm{10^{-3}pc}]$')
        plt.ylabel('$y \,[\mathrm{10^{-3}pc}]$')

        if flag_title:
            t = getattr(self, "t", None)
            if t is not None:
                plt.title(f't = {t*1000:.3f} kyr')
            else:
                plt.title('Density map')

        if flag_legend:

            plt.legend()

        plt.xlim(x_min, x_max)
        plt.ylim(y_min, y_max)
        plt.gca().set_aspect('equal', adjustable='box')
        plt.tight_layout()

        # -----------------------------------
        # save
        # -----------------------------------
        if save is not None:
            plt.savefig(save, dpi=dpi)

        # -----------------------------------
        # show
        # -----------------------------------
        if flag_show:
            plt.show()

        return x, y
    def animate_snapshots(
        self,
        filetype,
        path,
        plot_func,
        fps=10,
        max_index=None,
        interval=200,
        repeat=True,
        clear_each_frame=True,
        save=None,
        dpi=150,
        **plot_kwargs
    ):
        """
        循环读取 snapshot 文件并制作动画

        Parameters
        ----------
        path : str
            文件匹配路径，例如 "./data.*"

        plot_func : function or str
            传入绘图函数
            可以是:
                self.plot_energy_angular_momentum
            或字符串:
                "plot_energy_angular_momentum"

        max_index : int or None
            最大 snapshot 编号

        interval : int
            每帧间隔(ms)

        repeat : bool
            是否循环播放

        clear_each_frame : bool
            每帧是否清空画布

        save : str or None
            若给定文件名，则保存动画
            例如 "movie.mp4" 或 "movie.gif"

        dpi : int
            保存分辨率

        **plot_kwargs :
            传给绘图函数的参数
        """

       

        # ----------------------------
        # 找文件
        # ----------------------------
        files = self.get_snapshot_files(path, max_index=max_index)

        if len(files) == 0:
            raise ValueError("No snapshot files found.")

        # ----------------------------
        # 处理函数输入
        # ----------------------------
        if isinstance(plot_func, str):
            draw_func = getattr(self, plot_func)
        else:
            draw_func = plot_func

        fig = plt.gcf()

        # ----------------------------
        # 更新函数
        # ----------------------------
        def update(i):

            filename = files[i]

            if clear_each_frame:
                plt.clf()

            # 读取数据
            self.read_particles(filename, filetype=filetype)

            # 重算中心
            self.find_center()

            # 调用用户传入绘图函数
            draw_func(**plot_kwargs)

            # 加时间标题
            plt.suptitle(f"Snapshot {i}   t = {self.t:.3f}")

            return fig.axes

        # ----------------------------
        # 动画
        # ----------------------------
        ani = FuncAnimation(
            fig,
            update,
            frames=len(files),
            interval=interval,
            repeat=repeat
        )

        # ----------------------------
        # 保存
        # ----------------------------
        if save is not None:
            ani.save(save, dpi=dpi,fps=fps)

        plt.show()

        return ani
    def plot_quantity_t(
        self,
        file_patterns,
        quantity_func,
        ylabel,
        save_name=None,
        flag_show=True,
        logy=False,
        logx=False,
        need_center=True,
        plot_kwargs=None,
        read_kwargs=None,
        quantity_kwargs=None,
        mark_max=True,                # 是否标记最大值点
        fit_powerlaw=True,            # 是否对峰值后的数据做幂律拟合
        fit_start_from_max=True,      # 拟合起点是否从最大值点开始（若False则从最大值后第n个点开始）
        fit_offset=0,                 # 偏移点数，若fit_start_from_max=False，则从max_idx+fit_offset开始
        show_fit_alpha_on_plot=True,  # 是否在图上显示拟合出的alpha值
        fit_color='red',              # 拟合线的颜色
        marker_style='*',             # 最大值标记样式
        marker_size=10,              # 标记大小
    ):
        """
        通用函数：画任意物理量 vs t（多组模型画在同一张图）
        新增功能：
        1. 自动寻找每条曲线的最大值并标记
        2. 对峰值之后的部分进行幂律拟合 q ∝ t^alpha，给出alpha值并绘制拟合线

        Parameters
        ----------
        ... (原有参数) ...
        mark_max : bool, default=True
            是否在曲线上标记最大值点
        fit_powerlaw : bool, default=True
            是否对峰值后的数据点进行幂律拟合
        fit_start_from_max : bool, default=True
            拟合是否从最大值点开始；若False，则从最大值后第fit_offset个点开始
        fit_offset : int, default=0
            当fit_start_from_max=False时，从max_idx+fit_offset处开始拟合（可用于跳过可能的不稳定点）
        show_fit_alpha_on_plot : bool, default=True
            是否在图上使用文本框显示拟合出的alpha值
        fit_color : str, default='red'
            拟合线条的颜色
        marker_style : str, default='*'
            最大值标记点的样式（传给plt.plot）
        marker_size : float, default=100
            标记点的大小
        """
        import numpy as np
        import matplotlib.pyplot as plt
        from scipy import stats   # 用于线性回归

        plot_kwargs = {} if plot_kwargs is None else plot_kwargs
        read_kwargs = {} if read_kwargs is None else read_kwargs
        quantity_kwargs = {} if quantity_kwargs is None else quantity_kwargs

        for label, file_pattern in file_patterns:
            t_arr = []
            q_arr = []
            files = self.get_snapshot_files(file_pattern)
            for fname in files:
                self.read_particles(fname, **read_kwargs)
                if need_center:
                    self.find_center()
                try:
                    q = quantity_func(self, **quantity_kwargs)
                except Exception as e:
                    print(f"skip {fname}: {e}")
                    continue
                t_arr.append(self.t)
                q_arr.append(q)

            if len(t_arr) == 0:
                continue

            t_arr = np.array(t_arr)
            q_arr = np.array(q_arr)
            idx = np.argsort(t_arr)
            t_sorted = t_arr[idx]
            q_sorted = q_arr[idx]

            # 绘制原始曲线
            plt.plot(t_sorted, q_sorted, **plot_kwargs, label=label)

            # ---------- 1. 最大值标记 ----------
            if mark_max:
                max_idx = np.argmax(q_sorted)
                t_max = t_sorted[max_idx]
                q_max = q_sorted[max_idx]
                plt.plot(t_max, q_max, marker=marker_style, color=plot_kwargs.get('color', None),
                        markersize=marker_size, label='_nolegend_')
                # 标注数值（可选，放在点附近）
                plt.annotate(f'{q_max:.2e}', xy=(t_max, q_max), xytext=(5, 5),
                            textcoords='offset points', fontsize=8,
                            bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7))

            # ---------- 2. 幂律拟合（峰值之后） ----------
            if fit_powerlaw and len(t_sorted) >= 3:   # 需要至少3个点才能可靠拟合
                if fit_start_from_max:
                    start_idx = max_idx
                else:
                    start_idx = min(max_idx + fit_offset, len(t_sorted)-2)

                # 确保起点索引有效，并且至少有2个点用于拟合
                if start_idx < len(t_sorted) - 1:
                    t_fit = t_sorted[start_idx:]
                    q_fit = q_sorted[start_idx:]

                    # 要求所有q_fit > 0，t_fit > 0（幂律要求）
                    if np.all(q_fit > 0) and np.all(t_fit > 0):
                        log_t = np.log10(t_fit)
                        log_q = np.log10(q_fit)

                        # 线性回归 (log10(q) = log10(C) + alpha * log10(t))
                        slope, intercept, r_value, p_value, std_err = stats.linregress(log_t, log_q)
                        alpha = slope
                        logC = intercept
                        C = 10**logC

                        # 构造拟合曲线用于绘图（在t_fit范围内）
                        t_fine = np.linspace(t_fit[0], t_fit[-1], 100)
                        q_fit_line = C * (t_fine ** alpha)
                        plt.plot(t_fine, q_fit_line, '--', color=fit_color, linewidth=1.5,
                                label=f'{label} fit: α = {alpha:.3f}' if show_fit_alpha_on_plot else '_nolegend_')

                        # 控制台输出拟合结果
                        print(f"[{label}] Power-law fit after t = {t_fit[0]:.3e}: "
                            f"q ∝ t^{alpha:.4f}  (R² = {r_value**2:.4f})")

                        if show_fit_alpha_on_plot:
                            # 将alpha值添加到图例中（已在label中体现），或单独文本框
                            pass   # 上面已经做了带alpha的图例
                    else:
                        print(f"[{label}] Skipping power-law fit: non-positive q or t values after peak.")
                else:
                    print(f"[{label}] Not enough points after peak for power-law fit.")

        # 绘图设置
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
    def rhoc(
        self,
        mode="fraction",
        frac=0.1,
        nmin=200,
        nmax=None,
        rcut=None
    ):
        """
        计算 halo central density rho_c

        Parameters
        ----------
        mode : str
            "fraction" : 最近 frac 粒子
            "radius"   : r < rcut

        frac : float
            fraction 模式使用

        rcut : float
            radius 模式使用（必须给）

        """

        if not hasattr(self, "x_center"):
            raise ValueError("请先运行 find_center()")

        # ------------------------
        # 距离中心
        # ------------------------
        dr = self.pos - self.x_center
        r = np.linalg.norm(dr, axis=1)

        # ========================
        # MODE 1: fraction / N-particle
        # ========================
        if mode == "fraction":

            idx = np.argsort(r)
            N = len(r)

            n_use = int(frac * N)

            if n_use < nmin:
                n_use = nmin

            if nmax is not None:
                n_use = min(n_use, nmax)

            n_use = min(n_use, N)

            sel = idx[:n_use]

            r_c = r[sel].max()

        # ========================
        # MODE 2: fixed radius
        # ========================
        elif mode == "radius":

            if rcut is None:
                raise ValueError("mode='radius' 需要提供 rcut")

            sel = r < rcut

            if np.sum(sel) < 10:
                print(f"particle count small: n={np.sum(sel)} at t={self.t:.3f}")

            r_c = rcut

        else:
            raise ValueError("mode must be 'fraction' or 'radius'")

        # ------------------------
        # 质量
        # ------------------------
        M_c = np.sum(self.mass[sel])

        # ------------------------
        # 密度
        # ------------------------
        rho_c = M_c / ((4.0/3.0) * np.pi * r_c**3)

        return rho_c
    def Lzc(
        self,
        mode="fraction",
        frac=0.1,
        nmin=200,
        nmax=None,
        rcut=None
    ):
        """
        计算 halo 中心区域的 z-方向角动量 Lz

        Parameters
        ----------
        mode : str
            "fraction" : 最近 frac 粒子
            "radius"   : r < rcut

        frac : float
            fraction 模式使用

        rcut : float
            radius 模式使用
        """

        if not hasattr(self, "x_center"):
            raise ValueError("请先运行 find_center()")

        # ------------------------
        # 相对坐标 + 速度
        # ------------------------
        dr = self.pos - self.x_center
        dv = self.vel - self.v_center

        x = dr[:, 0]
        y = dr[:, 1]
        vx = dv[:, 0]
        vy = dv[:, 1]

        r = np.linalg.norm(dr, axis=1)

        # ========================
        # MODE 1: fraction
        # ========================
        if mode == "fraction":

            idx = np.argsort(r)
            N = len(r)

            n_use = int(frac * N)

            if n_use < nmin:
                n_use = nmin

            if nmax is not None:
                n_use = min(n_use, nmax)

            n_use = min(n_use, N)

            sel = idx[:n_use]

        # ========================
        # MODE 2: radius cut
        # ========================
        elif mode == "radius":

            if rcut is None:
                raise ValueError("mode='radius' 需要 rcut")

            sel = r < rcut

            if np.sum(sel) < 10:
                print(f"particle count small: n={np.sum(sel)} at t={self.t:.3f}")

        else:
            raise ValueError("mode must be 'fraction' or 'radius'")

        # ------------------------
        # Lz 计算
        # ------------------------
        Lz = np.sum(
            self.mass[sel] * (x[sel] * vy[sel] - y[sel] * vx[sel])
        )

        return Lz
    def central_velocity_dispersion(
        self,
        mode="fraction",
        frac=0.1,
        nmin=200,
        nmax=None,
        rcut=None
    ):
        """
        计算中心区域的一维速度弥散（三个方向弥散的平均值）

        Parameters
        ----------
        mode : str
            "fraction" : 选取距离中心最近的 frac 比例粒子
            "radius"   : 选取半径 r < rcut 的粒子
        frac : float
            fraction 模式使用
        rcut : float
            radius 模式使用

        Returns
        -------
        disp : float
            三个方向速度弥散的平均值（即 sqrt(⟨v_x^2⟩+⟨v_y^2⟩+⟨v_z^2⟩/3) 等价于 (σ_x+σ_y+σ_z)/3）
        """
        if not hasattr(self, "x_center"):
            raise ValueError("请先运行 find_center()")

        # 相对坐标和相对速度
        dr = self.pos - self.x_center
        dv = self.vel - self.v_center

        x = dr[:, 0]
        y = dr[:, 1]
        z = dr[:, 2]
        vx = dv[:, 0]
        vy = dv[:, 1]
        vz = dv[:, 2]

        r = np.linalg.norm(dr, axis=1)

        # ---------- 粒子选取 ----------
        if mode == "fraction":
            idx = np.argsort(r)
            N = len(r)
            n_use = int(frac * N)
            if n_use < nmin:
                n_use = nmin
            if nmax is not None:
                n_use = min(n_use, nmax)
            n_use = min(n_use, N)
            sel = idx[:n_use]

        elif mode == "radius":
            if rcut is None:
                raise ValueError("mode='radius' 需要 rcut")
            sel = r < rcut
            if np.sum(sel) < 2:
                print(f"Warning: only {np.sum(sel)} particles in core at t={self.t:.3f}")
                # 少于2个粒子时无法计算标准差，返回NaN
                return float('nan')
        else:
            raise ValueError("mode must be 'fraction' or 'radius'")

        # 提取选中粒子的速度分量
        vx_sel = vx[sel]
        vy_sel = vy[sel]
        vz_sel = vz[sel]

        # 计算三个方向的标准差（速度弥散）
        if len(vx_sel) < 2:
            return float('nan')

        sigma_x = np.std(vx_sel)
        sigma_y = np.std(vy_sel)
        sigma_z = np.std(vz_sel)

        # 平均一维速度弥散
        sigma_2 = (sigma_x**2 + sigma_y**2 + sigma_z**2) / 3.0
        return sigma_2
    def core_rad(self,sigma_2,rho_c):
        return (9*sigma_2/(4*3.1415926*self.G*rho_c))**0.5
    def n_enclose(self,router):
        if not hasattr(self, "x_center"):
            raise ValueError("请先运行 find_center()")

        # 相对坐标和相对速度
        dr = self.pos - self.x_center
        


        r = np.linalg.norm(dr, axis=1)
        sel = r < router
        return np.sum(sel)
    def rhoc_center(
        self,
        
        n=128,
        nmin=16,
        ratio=0.5

    ):
        flag=True
        while(flag):
            rhoc0=self.rhoc(mode="fraction",frac=0,nmin=n)
            sigma0=self.central_velocity_dispersion(mode="fraction",frac=0,nmin=n)
            rad=self.core_rad(sigma0,rhoc0)
            ncore=self.n_enclose(rad)
            if ncore==0:
                print(f"warning: when calculating central density, particle number may too large at time {self.t}")
                n=n//2
                pass
            elif n/ncore<ratio or n<=nmin:
                flag=False
            else:
                n=n//2
                print(f"warning: when calculating central density, particle number may too large at time {self.t}")
            
        mcore=self.rhoc(mode="radius",rcut=rad)*4*3.14159265*rad**3/3
        return rhoc0,sigma0,rad,n,ncore,mcore
    def write_core(
        self,
        file_patterns,
        n_core,
        read_kwargs=None,
        nmin=20,
        ratio=0.5,
        output_dir=".",
    ):
        """
        从多个快照文件中提取核参数，按时间排序后写入 txt 文件。

        参数
        ----------
        file_patterns : list of tuple
            每个元素为 (label, file_pattern)，label 用于输出文件名。
        n_core : int
            传递给 rhoc_center 的核粒子数。
        read_kwargs : dict, optional
            传递给 read_particles 的额外参数。
        nmin : int, default=20
            传递给 rhoc_center 的最小粒子数。
        ratio : float, default=0.5
            传递给 rhoc_center 的比率。
        output_dir : str, default='.'
            输出目录，将在此目录下为每个 label 生成 {label}.txt 文件。
        """
        read_kwargs = {} if read_kwargs is None else read_kwargs

        for label, file_pattern in file_patterns:
            t_list = []
            rhoc0_list = []
            sigma0_list = []
            rcore0_list = []
            n0_list = []
            ncore_list = []
            maxmass_list=[]
            mcore_list=[]

            files = self.get_snapshot_files(file_pattern)
            for fname in files:
                self.read_particles(fname, **read_kwargs)
                self.find_center()
                try:
                    rhoc0, sigma0, rcore0, n0, ncore,mcore= self.rhoc_center(
                        n=n_core, nmin=nmin, ratio=ratio
                    )
                except Exception as e:
                    print(f"skip {fname}: {e}")
                    continue

                t_list.append(self.t)
                rhoc0_list.append(rhoc0)
                sigma0_list.append(sigma0)
                rcore0_list.append(rcore0)
                n0_list.append(n0)
                ncore_list.append(ncore)
                maxmass_list.append(np.max(self.mass))
                mcore_list.append(mcore)

            if len(t_list) == 0:
                continue

            # 按时间排序
            idx = np.argsort(t_list)
            t_sorted = np.array(t_list)[idx]
            rhoc0_sorted = np.array(rhoc0_list)[idx]
            sigma0_sorted = np.array(sigma0_list)[idx]
            rcore0_sorted = np.array(rcore0_list)[idx]
            n0_sorted = np.array(n0_list)[idx]
            ncore_sorted = np.array(ncore_list)[idx]
            maxmass_sorted=np.array(maxmass_list)[idx]
            mcore_sorted=np.array(mcore_list)[idx]

            # 写入 txt 文件
            os.makedirs(output_dir, exist_ok=True)
            outfile = os.path.join(output_dir, f"{label}.txt")
            with open(outfile, "w") as f:
                f.write("# t rhoc0 sigma0 rcore0 maxmass mcore n0 ncore\n")
                for i in range(len(t_sorted)):
                    f.write(
                        f"{t_sorted[i]} {rhoc0_sorted[i]} {sigma0_sorted[i]} "
                        f"{rcore0_sorted[i]} {maxmass_sorted[i]} {mcore_sorted[i]} {n0_sorted[i]} {ncore_sorted[i]}\n"
                    )
            print(f"Written {outfile}")
    def plot_radial_density(
        self,
        bins=50,
        r_range=None,          # [r_min, r_max] in pc (same as plot_density_map)
        log_density=True,
        log_radius=True,
        m_threshold=None,    # optional: only consider particles with mass > m_threshold
        flag_show=True,
        flag_title=True,
        save=None,
        dpi=300,
        **kwargs           # extra arguments passed to plt.plot
    ):
        """
        绘制三维径向密度分布 ρ(r)（质量加权球壳平均密度）

        Parameters
        ----------
        bins : int or array_like
            半径方向的分 bin 数目或 bin 边界（单位：mpc）
        range : [r_min, r_max] or None
            半径范围（单位：mpc）。若 None，自动使用 [0, 99% 半径分位数]
        log_density : bool
            纵轴（密度）是否使用对数坐标
        log_radius : bool
            横轴（半径）是否使用对数坐标
        m_threshold : float or None
            仅考虑质量大于该阈值的粒子（例如用于突出黑洞周围）
        flag_show : bool
            是否显示图像
        flag_title : bool
            是否自动添加标题（时间信息）
        save : str or None
            保存路径，不为 None 时保存图片
        dpi : int
            保存分辨率
        **kwargs
            传递给 plt.plot 的其他参数（如 color, linestyle, marker 等）
        """
        

        # 中心检查
        self.read_particles('/home/joojie/datapetar/test29/data.0','PeTar')
        self.find_center()

        # 坐标转换：pos 假设为 pc，转换为 mpc (与 plot_density_map 一致)
        pos = self.pos
        mass = self.mass
        center = self.x_center
        dr = pos - center
        # 半径：单位 mpc
        r = np.linalg.norm(dr, axis=1)

        # 质量阈值过滤
        if m_threshold is not None:
            mask_mass = mass > m_threshold
            r = r[mask_mass]
            mass = mass[mask_mass]

        if len(r) == 0:
            print("No particles after mass threshold.")
            return

        # 确定半径范围
        if r_range is not None and len(r_range) == 2:
            r_min, r_max = r_range
        else:
            r_min = 0.0
            # 使用 99% 分位数作为最大值，避免异常远点
            r_max = np.percentile(r, 99)

        # 生成 bin 边界
        if np.isscalar(bins):
            if log_radius:
                # 对数坐标时 bin 边界取对数均匀
                bin_edges = np.logspace(np.log10(max(r_min, 1e-10)), np.log10(r_max), bins + 1)
            else:
                bin_edges = np.linspace(r_min, r_max, bins + 1)
        else:
            bin_edges = np.asarray(bins)

        # 分配每个粒子所属的 bin
        bin_indices = np.digitize(r, bin_edges) - 1
        n_bins = len(bin_edges) - 1
        r_center = np.zeros(n_bins)
        density = np.zeros(n_bins)

        # 计算每个 bin 的总质量和体积，得到密度
        for i in range(n_bins):
            mask_bin = (bin_indices == i)
            if not np.any(mask_bin):
                r_center[i] = np.nan
                density[i] = np.nan
                continue

            # 球壳质量
            m_shell = np.sum(mass[mask_bin])
            # 球壳体积
            r_out = bin_edges[i+1]
            r_in = bin_edges[i]
            volume = (4.0/3.0) * np.pi * (r_out**3 - r_in**3)
            # 密度 (质量单位 / mpc^3)
            density[i] = m_shell / volume
            # 半径中心（几何平均或算术平均）
            r_center[i] = np.sqrt(r_in * r_out) if log_radius else 0.5*(r_in + r_out)

        # 移除 NaN 点
        valid = ~np.isnan(density)
        r_center = r_center[valid]
        density = density[valid]

        if len(r_center) == 0:
            print("No valid bins.")
            return

        # 绘图


        # 传递额外绘图参数，例如 'color', 'linewidth', 'marker' 等
        plot_kwargs = { 'linestyle': '-', 'marker': 'o', 'markersize': 4}
        plot_kwargs.update(kwargs)

        plt.plot(r_center, density, label=f"t={self.t*1000:.3f}kyr")
        self.read_particles('/home/joojie/datapetar/test29/data.50','PeTar')
        self.find_center()

        # 坐标转换：pos 假设为 pc，转换为 mpc (与 plot_density_map 一致)
        pos = self.pos
        mass = self.mass
        center = self.x_center
        dr = pos - center
        # 半径：单位 mpc
        r = np.linalg.norm(dr, axis=1)

        # 质量阈值过滤
        if m_threshold is not None:
            mask_mass = mass > m_threshold
            r = r[mask_mass]
            mass = mass[mask_mass]

        if len(r) == 0:
            print("No particles after mass threshold.")
            return

        # 确定半径范围
        if r_range is not None and len(r_range) == 2:
            r_min, r_max = r_range
        else:
            r_min = 0.0
            # 使用 99% 分位数作为最大值，避免异常远点
            r_max = np.percentile(r, 99)

        # 生成 bin 边界
        if np.isscalar(bins):
            if log_radius:
                # 对数坐标时 bin 边界取对数均匀
                bin_edges = np.logspace(np.log10(max(r_min, 1e-10)), np.log10(r_max), bins + 1)
            else:
                bin_edges = np.linspace(r_min, r_max, bins + 1)
        else:
            bin_edges = np.asarray(bins)

        # 分配每个粒子所属的 bin
        bin_indices = np.digitize(r, bin_edges) - 1
        n_bins = len(bin_edges) - 1
        r_center = np.zeros(n_bins)
        density = np.zeros(n_bins)

        # 计算每个 bin 的总质量和体积，得到密度
        for i in range(n_bins):
            mask_bin = (bin_indices == i)
            if not np.any(mask_bin):
                r_center[i] = np.nan
                density[i] = np.nan
                continue

            # 球壳质量
            m_shell = np.sum(mass[mask_bin])
            # 球壳体积
            r_out = bin_edges[i+1]
            r_in = bin_edges[i]
            volume = (4.0/3.0) * np.pi * (r_out**3 - r_in**3)
            # 密度 (质量单位 / mpc^3)
            density[i] = m_shell / volume
            # 半径中心（几何平均或算术平均）
            r_center[i] = np.sqrt(r_in * r_out) if log_radius else 0.5*(r_in + r_out)

        # 移除 NaN 点
        valid = ~np.isnan(density)
        r_center = r_center[valid]
        density = density[valid]

        if len(r_center) == 0:
            print("No valid bins.")
            return

        # 绘图


        # 传递额外绘图参数，例如 'color', 'linewidth', 'marker' 等
        plot_kwargs = {'linestyle': '-', 'marker': 'o', 'markersize': 4}
        plot_kwargs.update(kwargs)

        plt.plot(r_center, density, label=f"t={self.t*1000:.3f}kyr")
        self.read_particles('/home/joojie/datapetar/test29/data.80','PeTar')
        self.find_center()

        # 坐标转换：pos 假设为 pc，转换为 mpc (与 plot_density_map 一致)
        pos = self.pos
        mass = self.mass
        center = self.x_center
        dr = pos - center
        # 半径：单位 mpc
        r = np.linalg.norm(dr, axis=1)

        # 质量阈值过滤
        if m_threshold is not None:
            mask_mass = mass > m_threshold
            r = r[mask_mass]
            mass = mass[mask_mass]

        if len(r) == 0:
            print("No particles after mass threshold.")
            return

        # 确定半径范围
        if r_range is not None and len(r_range) == 2:
            r_min, r_max = r_range
        else:
            r_min = 0.0
            # 使用 99% 分位数作为最大值，避免异常远点
            r_max = np.percentile(r, 99)

        # 生成 bin 边界
        if np.isscalar(bins):
            if log_radius:
                # 对数坐标时 bin 边界取对数均匀
                bin_edges = np.logspace(np.log10(max(r_min, 1e-10)), np.log10(r_max), bins + 1)
            else:
                bin_edges = np.linspace(r_min, r_max, bins + 1)
        else:
            bin_edges = np.asarray(bins)

        # 分配每个粒子所属的 bin
        bin_indices = np.digitize(r, bin_edges) - 1
        n_bins = len(bin_edges) - 1
        r_center = np.zeros(n_bins)
        density = np.zeros(n_bins)

        # 计算每个 bin 的总质量和体积，得到密度
        for i in range(n_bins):
            mask_bin = (bin_indices == i)
            if not np.any(mask_bin):
                r_center[i] = np.nan
                density[i] = np.nan
                continue

            # 球壳质量
            m_shell = np.sum(mass[mask_bin])
            # 球壳体积
            r_out = bin_edges[i+1]
            r_in = bin_edges[i]
            volume = (4.0/3.0) * np.pi * (r_out**3 - r_in**3)
            # 密度 (质量单位 / mpc^3)
            density[i] = m_shell / volume
            # 半径中心（几何平均或算术平均）
            r_center[i] = np.sqrt(r_in * r_out) if log_radius else 0.5*(r_in + r_out)

        # 移除 NaN 点
        valid = ~np.isnan(density)
        r_center = r_center[valid]
        density = density[valid]

        if len(r_center) == 0:
            print("No valid bins.")
            return

        # 绘图


        # 传递额外绘图参数，例如 'color', 'linewidth', 'marker' 等
        plot_kwargs = { 'linestyle': '-', 'marker': 'o', 'markersize': 4}
        plot_kwargs.update(kwargs)

        plt.plot(r_center, density, label=f"t={self.t*1000:.3f}kyr")

        # 坐标轴设置
        if log_radius:
            plt.xscale('log')
        if log_density:
            plt.yscale('log')

        plt.xlabel(r'$r\, [\mathrm{pc}]$')
        plt.ylabel(r"$\rho_c\,[\mathrm{M_\odot}\,\mathrm{pc}^{-3}]$")

        if flag_title:
            t = getattr(self, "t", None)
            if t is not None:
                plt.title(f'Radial density profile at t = {t*1000:.3f} kyr')
            else:
                plt.title('Radial density profile')

        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.legend()
        if save is not None:
            plt.savefig(save, dpi=dpi)

        if flag_show:
            plt.show()

        return r_center, density
    def plot_total_mass_t(
        self,
        file_patterns,
        ylabel=r"$M_{\rm total}$",
        save_name=None,
        flag_show=True,
        logy=False,
        logx=False,
        need_center=True,
        plot_kwargs=None,
        read_kwargs=None,
        mark_max=True,
        fit_powerlaw=True,
        fit_start_from_max=True,
        fit_offset=0,
        show_fit_alpha_on_plot=True,
        fit_color='red',
        marker_style='*',
        marker_size=10,
    ):
        """
        绘制星系总质量随时间的演化曲线（支持多条曲线叠加）。

        本方法自动从每个快照文件中读取粒子数据，计算所有粒子的总质量（通常为粒子质量之和），
        并绘制总质量 M_total 与时间 t 的关系图。支持对数坐标、峰值标记、峰值后幂律拟合等功能。

        Parameters
        ----------
        file_patterns : list of tuple
            每个元素为 (label, file_pattern)，例如 [("Model A", "snap_*.hdf5"), ...]。
            file_pattern 将传给 self.get_snapshot_files 用于获取快照文件列表。
        ylabel : str, default=r"$M_{\rm total}$"
            y 轴标签，可自定义。
        save_name : str or None, default=None
            若提供，则保存图像到该路径。
        flag_show : bool, default=True
            是否在绘图后调用 plt.show()。
        logy : bool, default=False
            是否对 y 轴（总质量）使用对数坐标。
        logx : bool, default=False
            是否对 x 轴（时间）使用对数坐标。
        need_center : bool, default=True
            是否在读取粒子后调用 self.find_center()（某些量需要中心信息，总质量通常不需要，
            但保留该参数以保持接口一致性）。
        plot_kwargs : dict or None, default=None
            传给 plt.plot 的额外关键字参数，如 color, linestyle, linewidth 等。
        read_kwargs : dict or None, default=None
            传给 self.read_particles 的额外关键字参数。
        mark_max : bool, default=True
            是否在曲线上标记最大值点。
        fit_powerlaw : bool, default=True
            是否对峰值后的数据点进行幂律拟合（M ∝ t^α）。
        fit_start_from_max : bool, default=True
            拟合是否从最大值点开始；若 False，则从最大值后第 fit_offset 个点开始。
        fit_offset : int, default=0
            当 fit_start_from_max=False 时，拟合起点为 max_idx + fit_offset。
        show_fit_alpha_on_plot : bool, default=True
            是否在图例或文本框中显示拟合出的 α 值。
        fit_color : str, default='red'
            拟合曲线的颜色。
        marker_style : str, default='*'
            最大值标记点的样式（传给 plt.plot）。
        marker_size : float, default=10
            最大值标记点的大小。

        Notes
        -----
        - 总质量的计算方式：假设 self.read_particles 后，粒子质量存储在 self.particles['mass'] 中。
        若粒子数据中质量字段名称不同，请自行调整内部 quantity_func。
        - 本方法内部调用了与 plot_quantity_t 相同的幂律拟合和标记逻辑，但直接封装了总质量计算，
        使用时无需再传入 quantity_func。
        """
        import numpy as np
        import matplotlib.pyplot as plt
        from scipy import stats

        # 默认绘图参数
        plot_kwargs = {} if plot_kwargs is None else plot_kwargs
        read_kwargs = {} if read_kwargs is None else read_kwargs

        # 定义计算总质量的函数（内部使用）
        def compute_total_mass(sim_obj, **kwargs):
            # 假设粒子质量存储在 sim_obj.particles['mass'] 中，直接求和
            # 如果粒子数据是结构化数组，也可以使用 sim_obj.particles['mass']
            # 根据实际情况可修改
            if hasattr(sim_obj, 'particles') and 'mass' in sim_obj.particles.dtype.names:
                return np.sum(sim_obj.particles['mass'])
            else:
                # 后备方案：假设有 self.masses 属性
                if hasattr(sim_obj, 'mass'):
                    return np.sum(sim_obj.mass)
                else:
                    raise AttributeError("无法找到粒子质量数据，请检查 read_particles 后的数据存储方式。")

        # 循环处理每个模型/模拟
        for label, file_pattern in file_patterns:
            t_arr = []
            m_arr = []
            files = self.get_snapshot_files(file_pattern)
            for fname in files:
                self.read_particles(fname, **read_kwargs)
                if need_center:
                    self.find_center()          # 可选，总质量通常不依赖中心，但保留调用
                try:
                    total_mass = compute_total_mass(self)
                except Exception as e:
                    print(f"跳过 {fname}: {e}")
                    continue
                t_arr.append(self.t)
                m_arr.append(total_mass)

            if len(t_arr) == 0:
                continue

            t_arr = np.array(t_arr)
            m_arr = np.array(m_arr)
            idx = np.argsort(t_arr)
            t_sorted = t_arr[idx]
            m_sorted = m_arr[idx]

            # 绘制原始曲线
            plt.plot(t_sorted, m_sorted, **plot_kwargs, label=label)

            # ---------- 1. 最大值标记 ----------
            if mark_max:
                max_idx = np.argmax(m_sorted)
                t_max = t_sorted[max_idx]
                m_max = m_sorted[max_idx]
                plt.plot(t_max, m_max, marker=marker_style,
                        color=plot_kwargs.get('color', None),
                        markersize=marker_size, label='_nolegend_')
                # 在点附近标注数值
                plt.annotate(f'{m_max:.2e}', xy=(t_max, m_max), xytext=(5, 5),
                            textcoords='offset points', fontsize=8,
                            bbox=dict(boxstyle='round,pad=0.2', fc='white', alpha=0.7))

            # ---------- 2. 幂律拟合（峰值之后） ----------
            if fit_powerlaw and len(t_sorted) >= 3:
                if fit_start_from_max:
                    start_idx = max_idx
                else:
                    start_idx = min(max_idx + fit_offset, len(t_sorted) - 2)

                if start_idx < len(t_sorted) - 1:
                    t_fit = t_sorted[start_idx:]
                    m_fit = m_sorted[start_idx:]

                    if np.all(m_fit > 0) and np.all(t_fit > 0):
                        log_t = np.log10(t_fit)
                        log_m = np.log10(m_fit)
                        slope, intercept, r_value, p_value, std_err = stats.linregress(log_t, log_m)
                        alpha = slope
                        C = 10 ** intercept

                        t_fine = np.linspace(t_fit[0], t_fit[-1], 100)
                        m_fit_line = C * (t_fine ** alpha)
                        plt.plot(t_fine, m_fit_line, '--', color=fit_color, linewidth=1.5,
                                label=f'{label} fit: α = {alpha:.3f}' if show_fit_alpha_on_plot else '_nolegend_')

                        print(f"[{label}] 峰值后幂律拟合 (t ≥ {t_fit[0]:.3e}): "
                            f"M ∝ t^{alpha:.4f}  (R² = {r_value**2:.4f})")
                    else:
                        print(f"[{label}] 跳过幂律拟合：峰值后存在非正的质量或时间值。")
                else:
                    print(f"[{label}] 峰值后有效数据点不足，无法拟合。")

        # 绘图设置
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