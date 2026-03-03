#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Taichi APIC-FLIP MPM (compressible Euler) 2D Rayleigh–Taylor instability (RTI) example
roughly aligned with Peddavarapu & Huang (2025) Fig.32.

特点：
- 支持任意 nx, ny, ppc（每格 ppc×ppc 粒子）。
- APIC + FLIP 混合（A-FLIP）：flip_alpha 控制 FLIP 比例。
- 张量人工粘性（“vor” 模式），在剪切区尽量不抹涡旋。
- 输出三种图：密度场、材料标记、压强场。

依赖：
  pip install taichi numpy matplotlib
"""

import argparse
import os
import math
import numpy as np
import taichi as ti
import matplotlib.pyplot as plt
from PIL import Image

# ---------------------------
# 物理参数（与论文 RTI 设置一致）
# ---------------------------
Lx, Ly = 0.75, 1.0
gamma = 1.4
g = 0.0

# Fig.32 中的时间截面
SNAPSHOTS = [0.0, 0.1, 0.15,0.17, 0.25,0.4, 0.5, 0.6, 0.75, 0.8, 0.9,  1, 1.25,1.5, 1.6, 1.75, 1.8, 1.98, 2,2.1,2.25,2.3, 2.5, 2.75, 2.8,2.9, 3.0,3.25, 3.3,3.4,3.5,3.75,3.8,3.9, 4.0, 4.1,4.25,4.3,4.5]

# ---------------------------
# Taichi 小工具：外积
# ---------------------------
@ti.func
def outer2(a: ti.template(), b: ti.template()):
    return ti.Matrix([[a[0] * b[0], a[0] * b[1]],
                      [a[1] * b[0], a[1] * b[1]]])

# ---------------------------
# Quadratic B-spline 权重 & 导数
# ---------------------------
@ti.func
def w_quadratic(fx):
    w = ti.Vector([0.0, 0.0, 0.0])
    w[0] = 0.5 * (1.5 - fx) * (1.5 - fx)
    w[1] = 0.75 - (fx - 1.0) * (fx - 1.0)
    w[2] = 0.5 * (fx - 0.5) * (fx - 0.5)
    return w

@ti.func
def dw_quadratic(fx):
    dw = ti.Vector([0.0, 0.0, 0.0])
    dw[0] = -(1.5 - fx)
    dw[1] = -2.0 * (fx - 1.0)
    dw[2] = (fx - 0.5)
    return dw

# ---------------------------
# 主模拟类：RTI_APIC_FLIP
# ---------------------------
@ti.data_oriented
class RTI_APIC_FLIP:
    def __init__(self,
                 nx=75,
                 ny=100,
                 ppc=2,
                 dt_fixed=1e-4,
                 cfl=0.4,
                 dv_clip_k=None,
                 av_cl=0.2,
                 av_cq=1.5,
                 # AV: 推荐用 vor（对剪切更稳、同时不把涡旋完全抹掉）
                 av_mode="vor",          # "none" | "scalar" | "div" | "gra" | "vor"
                 # A-FLIP: 低 ppc 下过强 FLIP 会产生颗粒化/空洞；默认更保守一些
                 flip_alpha=0.92,        # 初始/参考 alpha（0=pure PIC(APIC)，1=pure FLIP）
                 alpha_min=0.85,
                 alpha_max=0.95,
                 alpha_relax=0.2,       # 时间平滑系数 beta
                 alpha_exp_max=0.94,    # expansion cap for alpha (reduce FLIP in expansion)
                 alpha_void_max=0.9,    # low-density cap for alpha (avoid particle voids)
                 rho_void_ratio=0.8,    # density threshold (rho/rho0) for void mitigation
                 # void-mitigation: 通过“向网格密度做轻微回拉 + 粒子平移”抑制空洞
                 # density_relax: 0~1，越大越强（过大将过度耗散/偏离物理）
                 density_relax=0.05,
                 # particle shifting (XSPH/shift) to prevent particle clumping & voids
                 shift_eps=0.04,        # typical 0.0~0.05; 0 disables shifting
                 shift_max_frac=0.25,   # max shift per step: shift_max_frac * dx
                 shift_every=1,         # apply shifting every N steps
                 shift_iters=6,         # multi-pass shifting iterations when triggered (helps fill macro-voids)
                 # adaptive shifting gates (try to shift only when needed)
                 # NOTE: shift triggers are designed to detect particle sampling degradation (void/clumping),
                 #       not physical compressibility. We therefore use number-density + non-uniformity
                 #       and a particle-vs-grid consistency check, instead of rho/rho0 alone.
                 shift_rho_trigger=0.85, # global: enable shifting only if min(gn)/mean(gn) < this
                 shift_n_ratio=0.80,     # local: only shift if n_p < shift_n_ratio * mean(gn)
                 shift_rho_ratio=0.85,   # local: only shift if (rho_from_V / rho_grid_p) < shift_rho_ratio
                 shift_nonuni_thr=0.15,  # local: only shift if dx*|grad_n|/n_p > this (avoid uniform rarefaction)
                 vol_fac_min=0.5,
                 vol_fac_max=2.0,
                 rho_cap=50.0,
                 out_dir="out_rti"):

        # 网格与粒子基本参数
        self.nx = int(nx)
        self.ny = int(ny)
        self.ppc = int(ppc)  # 每格 ppc×ppc 粒子
        self.dx = Lx / self.nx
        self.inv_dx = 1.0 / self.dx
        self.dt_fixed = float(dt_fixed)
        self.cfl = float(cfl)

        # Grid dv limiter: dv <= k * dx / dt
        # Smaller k is more stable (less spiky velocities), but more diffusive.
        if dv_clip_k is None:
            self.dv_clip_k = 2.0 if self.ppc >= 4 else 3.0
        else:
            self.dv_clip_k = float(dv_clip_k)
        # For higher ppc, reduce CFL slightly (smoother fields can allow dt to grow too much for explicit coupling).
        if self.ppc >= 4 and self.cfl > 0.3:
            self.cfl = 0.25

        # 人工粘性参数
        self.av_cl = float(av_cl)
        self.av_cq = float(av_cq)
        self.av_mode = av_mode

        # 体积/密度保护
        self.vol_fac_min = float(vol_fac_min)
        self.vol_fac_max = float(vol_fac_max)
        self.rho_cap = float(rho_cap)

        # FLIP / A-FLIP 参数
        # - flip_alpha: 初始/参考 alpha
        # - alpha_min/alpha_max: 自适应 alpha 的范围
        # - alpha_relax: 时间平滑系数 beta
        self.flip_alpha = float(flip_alpha)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.alpha_relax = float(alpha_relax)
        self.alpha_exp_max = float(alpha_exp_max)
        self.alpha_void_max = float(alpha_void_max)
        self.rho_void_ratio = float(rho_void_ratio)
        self.density_relax = float(density_relax)

        # 粒子平移（particle shifting）参数：抑制颗粒化/空洞。
        # 注意：这是数值正则项，shift_eps 过大会“抹平”小尺度结构。
        self.shift_eps = float(shift_eps)
        self.shift_max_frac = float(shift_max_frac)
        self.shift_every = int(shift_every)
        self.shift_iters = int(shift_iters)

        # adaptive shift thresholds
        # - shift_rho_trigger: global trigger uses min(gn)/mean(gn) on interior grid, not rho/rho0
        # - shift_rho_ratio: local consistency trigger uses (rho_from_V / rho_grid_p)
        self.shift_rho_trigger = float(shift_rho_trigger)
        self.shift_n_ratio = float(shift_n_ratio)
        self.shift_rho_ratio = float(shift_rho_ratio)
        self.shift_nonuni_thr = float(shift_nonuni_thr)


        # grid 尺寸（节点）
        self.gx = self.nx + 1
        self.gy = self.ny + 1

        # 粒子总数
        self.np = self.nx * self.ny * self.ppc * self.ppc

        self.out_dir = out_dir
        os.makedirs(self.out_dir, exist_ok=True)

        # ---------------- 粒子场 ----------------
        self.xp = ti.Vector.field(2, dtype=ti.f32, shape=self.np)
        self.vp = ti.Vector.field(2, dtype=ti.f32, shape=self.np)
        self.Cp = ti.Matrix.field(2, 2, dtype=ti.f32, shape=self.np)   # APIC 仿射
        self.mp = ti.field(dtype=ti.f32, shape=self.np)
        self.Vp = ti.field(dtype=ti.f32, shape=self.np)
        self.e = ti.field(dtype=ti.f32, shape=self.np)                 # internal energy
        self.rho = ti.field(dtype=ti.f32, shape=self.np)               # current density
        self.rho0 = ti.field(dtype=ti.f32, shape=self.np)              # initial/base density (for soft limiting)
        self.mat = ti.field(dtype=ti.i32, shape=self.np)               # material id
        # global indicators for adaptive shifting
        self.rho_ratio_min = ti.field(dtype=ti.f32, shape=())  # (debug) min(rho/rho0)
        self.n_ratio_min = ti.field(dtype=ti.f32, shape=())    # min(gn)/mean(gn) on interior grid (global shift trigger)
        self.gn_mean = ti.field(dtype=ti.f32, shape=())       # mean(gn) on interior grid (for local threshold)
        self.gn_sum = ti.field(dtype=ti.f32, shape=())        # sum(gn) on interior grid (reduction)
        self.gn_count = ti.field(dtype=ti.i32, shape=())      # count of interior nodes (reduction)
        self.gn_min = ti.field(dtype=ti.f32, shape=())        # min(gn) on interior grid (reduction)
        # 每个粒子的自适应 alpha（A-FLIP 混合系数）
        self.alpha = ti.field(dtype=ti.f32, shape=self.np)

        # ---------------- 网格场 ----------------
        self.gm = ti.field(dtype=ti.f32, shape=(self.gx, self.gy))
        self.gmv = ti.Vector.field(2, dtype=ti.f32, shape=(self.gx, self.gy))
        self.gv = ti.Vector.field(2, dtype=ti.f32, shape=(self.gx, self.gy))
        self.gv_old = ti.Vector.field(2, dtype=ti.f32, shape=(self.gx, self.gy))  # for FLIP
        self.gf = ti.Vector.field(2, dtype=ti.f32, shape=(self.gx, self.gy))

        # 粒子数密度（number density）网格：用于 particle shifting
        self.gn = ti.field(dtype=ti.f32, shape=(self.gx, self.gy))

        # time
        self.t = 0.0
        self.step = 0

        # NaN detection helpers
        self.nan_detected = ti.field(dtype=ti.i32, shape=())
        self.nan_p = ti.field(dtype=ti.i32, shape=())

    # ---------------------------
    # 初始化粒子（支持任意 nx, ny, ppc）
    # ---------------------------
    @ti.kernel
    def init_particles(self):
        # RMI: shock from HEAVY (top) into LIGHT (bottom), moving downward (-y)
        # Two materials separated by a sinusoidal interface.
        # Uniform pre-shock pressure (g should be 0 for pure RMI).

        V0 = ti.cast((Lx / self.nx) * (Ly / self.ny) /
                    (self.ppc * self.ppc), ti.f32)

        # ---------- materials ----------
        rho_L = ti.cast(0.5, ti.f32)   # light density
        rho_H = ti.cast(4.0, ti.f32)   # heavy density
        p_pre = ti.cast(2.5, ti.f32)   # pre-shock pressure (uniform)

        # interface: y = y0 + a cos(2π * mode * x / Lx)
        y0 = ti.cast(0.5, ti.f32)
        a  = ti.cast(0.05 * Ly, ti.f32)   # 建议比 0.02 稍小一点，先让它稳（可再调大）
        mode = 2

        # optional smoothing band around interface (reduces particle noise)
        # set to 0.0 if you want a perfectly sharp interface
        eps = ti.cast(2.0 * (Ly / self.ny), ti.f32)   # ~2 cells thickness

        # shock settings: in heavy fluid at top, moving -y
        Ms = ti.cast(1.8, ti.f32)          # 你 ρ 比例很大，Ms 稍高一点更容易看到卷吸
        y_shock = ti.cast(0.65 * Ly, ti.f32)

        # pre-shock sound speed in heavy fluid (upstream state)
        c1 = ti.sqrt(ti.cast(gamma, ti.f32) * p_pre / rho_H)

        # normal shock relations (ideal gas, upstream at rest)
        gma = ti.cast(gamma, ti.f32)
        p_ratio = 1.0 + 2.0 * gma / (gma + 1.0) * (Ms * Ms - 1.0)
        rho_ratio = (gma + 1.0) * Ms * Ms / ((gma - 1.0) * Ms * Ms + 2.0)

        # shock speed Us = Ms*c1, particle speed behind shock (lab frame):
        Us = Ms * c1
        u_post = Us * (1.0 - 1.0 / rho_ratio)   # downward speed magnitude

        for p in range(self.np):
            cell_id = p // (self.ppc * self.ppc)
            sub_id = p % (self.ppc * self.ppc)
            a_id = sub_id // self.ppc
            b_id = sub_id % self.ppc

            i = cell_id % self.nx
            j = cell_id // self.nx

            ox = (ti.cast(a_id, ti.f32) + 0.5) / ti.cast(self.ppc, ti.f32)
            oy = (ti.cast(b_id, ti.f32) + 0.5) / ti.cast(self.ppc, ti.f32)

            x = (ti.cast(i, ti.f32) + ox) * ti.cast(Lx / self.nx, ti.f32)
            y = (ti.cast(j, ti.f32) + oy) * ti.cast(Ly / self.ny, ti.f32)

            # interface position
            y_int = y0 + a * ti.cos(2.0 * math.pi * ti.cast(mode, ti.f32) * x / ti.cast(Lx, ti.f32))

            # -------- base material assignment (optionally smoothed) --------
            # sharp:
            #   heavy if y > y_int else light
            # smoothed: blend density across a band of thickness eps
            mat_id = 0
            rho_base = rho_L

            if eps > 0.0:
                # signed distance to interface
                s = (y - y_int) / eps
                # smooth step [-1,1] -> [0,1]
                t = 0.5 * (1.0 + ti.tanh(s))
                rho_base = rho_L * (1.0 - t) + rho_H * t
                # material id still based on sharp side (for coloring)
                if y > y_int:
                    mat_id = 1
            else:
                if y > y_int:
                    rho_base = rho_H
                    mat_id = 1

            # IMPORTANT: keep particle mass fixed to its base density (mass conservation)
            mp0 = rho_base * V0

            # default pre-shock state
            rho_eff = rho_base
            Vp0 = V0
            p0 = p_pre
            v = ti.Vector([0.0, 0.0])

            # -------- impose shock in HEAVY region above y_shock --------
            # apply ONLY if particle is in heavy side (y > y_int) and above y_shock
            if (y > y_int) and (y > y_shock):
                rho_eff = rho_base * rho_ratio     # compress whatever rho_base is (smooth ok)
                p0 = p_pre * p_ratio
                v = ti.Vector([0.0, -u_post])      # downward
                Vp0 = mp0 / rho_eff                # compression via volume

            e0 = p0 / ((gma - 1.0) * rho_eff)

            self.xp[p] = ti.Vector([x, y])
            self.vp[p] = v
            self.Cp[p] = ti.Matrix.zero(ti.f32, 2, 2)

            self.Vp[p] = Vp0
            self.mp[p] = mp0
            self.e[p] = e0
            self.rho[p] = rho_eff
            self.rho0[p] = rho_base  # store base/initial density for density limiting
            self.mat[p] = mat_id

    # ---------------------------
    # 清网格
    # ---------------------------

    @ti.kernel
    def init_alpha(self, alpha0: ti.f32):
        for p in range(self.np):
            self.alpha[p] = alpha0

    def validate_initial_state(self):
        """检查初始状态的合理性"""
        xp = self.xp.to_numpy()
        vp = self.vp.to_numpy()
        mp = self.mp.to_numpy()
        rho = self.rho.to_numpy()
        e = self.e.to_numpy()
        V = self.Vp.to_numpy()
        
        print("[INIT CHECK]")
        print(f"  pos: x in [{xp[:,0].min():.3g}, {xp[:,0].max():.3g}], "
              f"y in [{xp[:,1].min():.3g}, {xp[:,1].max():.3g}]")
        print(f"  vel: |v| in [{np.linalg.norm(vp,axis=1).min():.3g}, "
              f"{np.linalg.norm(vp,axis=1).max():.3g}]")
        print(f"  mass: m in [{mp.min():.3g}, {mp.max():.3g}]")
        print(f"  dens: ρ in [{rho.min():.3g}, {rho.max():.3g}]")
        print(f"  ener: e in [{e.min():.3g}, {e.max():.3g}]")
        print(f"  vol:  V in [{V.min():.3g}, {V.max():.3g}]")
        
        # 检查是否有NaN或Inf
        has_issue = False
        if np.any(~np.isfinite(xp)) or np.any(~np.isfinite(vp)) or np.any(~np.isfinite(mp)) or \
           np.any(~np.isfinite(rho)) or np.any(~np.isfinite(e)) or np.any(~np.isfinite(V)):
            print("[WARN] Initial state contains NaN/Inf!")
            has_issue = True
        if np.any(rho <= 0) or np.any(e <= 0) or np.any(V <= 0) or np.any(mp <= 0):
            print("[WARN] Initial state contains non-positive values!")
            has_issue = True
        
        return not has_issue

    @ti.kernel
    def check_and_set_nan(self):
        # set flags if any particle has NaN/Inf in key fields
        for p in range(self.np):
            x = self.xp[p]
            v = self.vp[p]
            # NaN test: NaN != NaN
            if x[0] != x[0] or x[1] != x[1] or v[0] != v[0] or v[1] != v[1] or self.e[p] != self.e[p] or self.rho[p] != self.rho[p] or self.Vp[p] != self.Vp[p] or self.mp[p] != self.mp[p]:
                ti.atomic_or(self.nan_detected, 1)
                self.nan_p[None] = p

    @ti.kernel
    def clear_grid(self):
        for I in ti.grouped(self.gm):
            self.gm[I] = 0.0
            self.gmv[I] = ti.Vector([0.0, 0.0])
            self.gf[I] = ti.Vector([0.0, 0.0])
            self.gv[I] = ti.Vector([0.0, 0.0])
            self.gv_old[I] = ti.Vector([0.0, 0.0])
            self.gn[I] = 0.0

    @ti.kernel
    def clear_gn(self):
        for I in ti.grouped(self.gn):
            self.gn[I] = 0.0

    # ---------------------------
    # x 方向周期边界：网格索引 wrap（只改 x，其余保持不变）
    # ---------------------------
    @ti.func
    def wrap_x(self, ix: ti.i32) -> ti.i32:
        # 按 nx 周期（0..nx-1），避免重复的 x=Lx 节点
        nxn = ti.static(self.nx)
        r = ix % nxn
        return ti.select(r < 0, r + nxn, r)

    # ---------------------------
    # P2G：质量 + 动量（APIC）
    # ---------------------------
    @ti.kernel
    def p2g_mass_mom(self):
        inv_dx = ti.cast(self.inv_dx, ti.f32)
        for p in range(self.np):
            x = self.xp[p] * inv_dx
            base = ti.floor(x - 0.5).cast(int)
            fx = x - base.cast(ti.f32)

            wx = w_quadratic(fx[0])
            wy = w_quadratic(fx[1])

            mp = self.mp[p]
            vp = self.vp[p]
            Cp = self.Cp[p]

            for i, j in ti.static(ti.ndrange(3, 3)):
                w = wx[i] * wy[j]
                node = ti.Vector([self.wrap_x(base[0] + i), base[1] + j])
                if 0 <= node[1] < self.gy:
                    dpos = (ti.Vector([ti.cast(i, ti.f32),
                                       ti.cast(j, ti.f32)]) - fx) / inv_dx
                    v_aff = vp + Cp @ dpos
                    self.gm[node] += w * mp
                    self.gmv[node] += w * mp * v_aff

    # ---------------------------
    # P2G：粒子数密度（number density），用于 particle shifting
    # ---------------------------
    @ti.kernel
    def p2g_particle_count(self):
        inv_dx = ti.cast(self.inv_dx, ti.f32)
        for p in range(self.np):
            x = self.xp[p] * inv_dx
            base = ti.floor(x - 0.5).cast(int)
            fx = x - base.cast(ti.f32)
            wx = w_quadratic(fx[0])
            wy = w_quadratic(fx[1])
            for i, j in ti.static(ti.ndrange(3, 3)):
                w = wx[i] * wy[j]
                node = ti.Vector([self.wrap_x(base[0] + i), base[1] + j])
                if 0 <= node[1] < self.gy:
                    self.gn[node] += w

    # ---------------------------
    # 归一化网格速度 + 反射边界 + 保存 gv_old（给 FLIP 用）
    # ---------------------------
    @ti.kernel
    def grid_normalize_and_bc(self):
        for I in ti.grouped(self.gm):
            m = self.gm[I]
            # avoid division by extremely small mass
            if m > 1e-8:
                self.gv[I] = self.gmv[I] / m
            else:
                self.gv[I] = ti.Vector([0.0, 0.0])
            
            # 检查网格速度是否合理，防止极端值
            gv_mag = ti.sqrt(self.gv[I][0]*self.gv[I][0] + self.gv[I][1]*self.gv[I][1] + 1e-30)
            # 软钳制：比“直接清零”更物理，也更不容易制造空洞/断裂
            gv_cap = ti.cast(50.0, ti.f32)
            if gv_mag > gv_cap:
                self.gv[I] = self.gv[I] * (gv_cap / gv_mag)

        # y 方向仍用反射/滑移边界：法向速度为 0（x 方向周期边界不施加固壁条件）
        for i in range(self.gx):
            self.gv[i, 0].y = 0.0
            self.gv[i, 1].y = 0.0
            self.gv[i, self.gy - 1].y = 0.0
            self.gv[i, self.gy - 2].y = 0.0

        # 记录“旧”速度（v^n），后面 FLIP 用
        for I in ti.grouped(self.gv):
            self.gv_old[I] = self.gv[I]

    # ---------------------------
    # P2G：内力（压强 + 张量 AV）+ 重力
    # ---------------------------
    @ti.kernel
    def p2g_forces(self, dt: ti.f32):
        inv_dx = ti.cast(self.inv_dx, ti.f32)
        dx = ti.cast(self.dx, ti.f32)
        I2 = ti.Matrix.identity(ti.f32, 2)
        rho_eps = ti.cast(1e-6, ti.f32)
        e_eps = ti.cast(1e-8, ti.f32)

        for p in range(self.np):
            Vp_safe = ti.max(self.Vp[p], rho_eps)
            rho = self.mp[p] / Vp_safe
            rho = ti.max(rho, rho_eps)  # 防止密度过小
            self.rho[p] = rho
            
            e_safe = ti.max(self.e[p], e_eps)
            p_gas = (ti.cast(gamma, ti.f32) - 1.0) * rho * e_safe
            p_gas = ti.max(p_gas, e_eps)  # 防止压强为负或过小
            
            c = ti.sqrt(
                ti.cast(gamma, ti.f32) * p_gas / rho
            )

            x = self.xp[p] * inv_dx
            base = ti.floor(x - 0.5).cast(int)
            fx = x - base.cast(ti.f32)

            wx = w_quadratic(fx[0])
            wy = w_quadratic(fx[1])
            dwx = dw_quadratic(fx[0]) * inv_dx
            dwy = dw_quadratic(fx[1]) * inv_dx

            grad_v = ti.Matrix.zero(ti.f32, 2, 2)

            for i, j in ti.static(ti.ndrange(3, 3)):
                node = ti.Vector([self.wrap_x(base[0] + i), base[1] + j])
                if 0 <= node[1] < self.gy:
                    wgx = dwx[i] * wy[j]
                    wgy = wx[i] * dwy[j]
                    gradN = ti.Vector([wgx, wgy])
                    vI = self.gv[node]
                    grad_v += outer2(vI, gradN)

            div_v = grad_v[0, 0] + grad_v[1, 1]
            div_v = ti.max(ti.min(div_v, 10.0), -10.0)
            div_hat = ti.min(div_v, 0.0)
            # 限制发散速率（只是数值保护，正常情况下不会触发）
            div_v = ti.max(ti.min(div_v, 10.0), -10.0)
            div_hat = ti.min(div_v, 0.0)  # \langle \nabla\cdot v \rangle ：只取压缩区

            # 张量人工粘性
            q_tensor = ti.Matrix.zero(ti.f32, 2, 2)
            if ti.static(self.av_mode != "none"):
                l = dx
                sym = 0.5 * (grad_v + grad_v.transpose())
                sym_norm_sq = (
                    sym[0, 0] * sym[0, 0]
                    + sym[0, 1] * sym[0, 1]
                    + sym[1, 0] * sym[1, 0]
                    + sym[1, 1] * sym[1, 1]
                )
                sym_norm = ti.sqrt(sym_norm_sq + 1e-12)
                
                abs_div = ti.abs(div_v)
                psi0 = ti.min(1.0, abs_div / (sym_norm + 1e-12))
                # 论文的“实质差异”点：psi1 只关掉线性项；二次项仍随 |div| 变化。
                psi1 = ti.select(div_v < 0.0, 1.0, 0.0)

                mu_av = ti.max(rho * (
                    ti.cast(self.av_cl, ti.f32) * c * psi0 * psi1 * l
                    + ti.cast(self.av_cq, ti.f32) * l * l * abs_div
                ), 0.0)

                if ti.static(self.av_mode == "scalar"):
                    q = mu_av * div_hat
                    q_tensor = q * I2
                elif ti.static(self.av_mode == "div"):
                    q_tensor = mu_av * div_hat * I2
                elif ti.static(self.av_mode == "gra"):
                    q_tensor = mu_av * grad_v
                else:  # "vor"
                    q_tensor = mu_av * ((1.0 - psi0) * div_hat * I2 + psi0 * grad_v)

            sigma = -ti.max(p_gas, 0.0) * I2 + q_tensor  # 防止负压
            Vp_f = ti.max(self.Vp[p], rho_eps)  # 安全的体积值

            for i, j in ti.static(ti.ndrange(3, 3)):
                node = ti.Vector([self.wrap_x(base[0] + i), base[1] + j])
                if 0 <= node[1] < self.gy:
                    wgx = dwx[i] * wy[j]
                    wgy = wx[i] * dwy[j]
                    gradN = ti.Vector([wgx, wgy])
                    fint = -Vp_f * (sigma @ gradN)
                    # 检查force是否有问题
                    fint_norm = ti.sqrt(fint[0]*fint[0] + fint[1]*fint[1] + 1e-30)
                    if fint_norm < 1e20:  # 只加合理的力
                        self.gf[node] += fint

        # 重力
        for I in ti.grouped(self.gm):
            self.gf[I].y += self.gm[I] * ti.cast(g, ti.f32)

    # ---------------------------
    # 网格动量更新
    # ---------------------------
    @ti.kernel
    def grid_update(self, dt: ti.f32):
        for I in ti.grouped(self.gm):
            m = self.gm[I]
            if m > 1e-8:
                self.gv[I] = self.gv[I] + dt * self.gf[I] / m
            else:
                self.gv[I] = ti.Vector([0.0, 0.0])

        # y boundary: enforce no-penetration on 2 layers (more stable for higher ppc)
        for i in range(self.gx):
            self.gv[i, 0].y = 0.0
            self.gv[i, 1].y = 0.0
            self.gv[i, self.gy - 1].y = 0.0
            self.gv[i, self.gy - 2].y = 0.0

    @ti.kernel
    def g2p_and_update(self, dt: ti.f32):
        inv_dx = ti.cast(self.inv_dx, ti.f32)
        dx = ti.cast(self.dx, ti.f32)
        I2 = ti.Matrix.identity(ti.f32, 2)
        alpha_min = ti.cast(self.alpha_min, ti.f32)
        alpha_max = ti.cast(self.alpha_max, ti.f32)
        beta = ti.cast(self.alpha_relax, ti.f32)
        alpha_exp_max = ti.cast(self.alpha_exp_max, ti.f32)
        alpha_void_max = ti.cast(self.alpha_void_max, ti.f32)
        rho_void_ratio = ti.cast(self.rho_void_ratio, ti.f32)
        density_relax = ti.cast(self.density_relax, ti.f32)

        for p in range(self.np):
            x = self.xp[p] * inv_dx
            base = ti.floor(x - 0.5).cast(int)
            fx = x - base.cast(ti.f32)

            wx = w_quadratic(fx[0])
            wy = w_quadratic(fx[1])
            dwx = dw_quadratic(fx[0]) * inv_dx
            dwy = dw_quadratic(fx[1]) * inv_dx

            v_pic = ti.Vector([0.0, 0.0])
            dv_flip = ti.Vector([0.0, 0.0])
            C_new = ti.Matrix.zero(ti.f32, 2, 2)
            grad_v = ti.Matrix.zero(ti.f32, 2, 2)

            for i, j in ti.static(ti.ndrange(3, 3)):
                node = ti.Vector([self.wrap_x(base[0] + i), base[1] + j])
                if 0 <= node[1] < self.gy:
                    w = wx[i] * wy[j]
                    v_new = self.gv[node]
                    v_old = self.gv_old[node]

                    v_pic += w * v_new
                    dv_flip += w * (v_new - v_old)

                    wgx = dwx[i] * wy[j]
                    wgy = wx[i] * dwy[j]
                    gradN = ti.Vector([wgx, wgy])
                    grad_v += outer2(v_new, gradN)

                    C_new += 4.0 * inv_dx * w * outer2(
                        v_new,
                        (ti.Vector([ti.cast(i, ti.f32),
                                    ti.cast(j, ti.f32)]) - fx)
                    )

            # --- 自适应 alpha: 利用 div_v 与 涡量 ---
            div_v = grad_v[0, 0] + grad_v[1, 1]
            # 数值保护：避免极端梯度导致 exp/div 直接炸
            div_v = ti.max(ti.min(div_v, 10.0), -10.0)
            # \langle \nabla\cdot v \rangle：用于 divergence 分支（压缩区才起作用）
            div_hat = ti.min(div_v, 0.0)
            omega = grad_v[1, 0] - grad_v[0, 1]  # 2D vorticity

            abs_div = ti.abs(div_v)
            abs_omg = ti.abs(omega)
            # r in [0,1]: 越接近 1 越像压缩（div dominates）
            r = abs_div / (abs_div + abs_omg + 1e-6)

            # 压缩区（r~1）更偏 PIC(APIC)：alpha -> alpha_min
            # 旋涡/剪切区（r~0）更偏 FLIP：alpha -> alpha_max
            alpha_tar = alpha_max - (alpha_max - alpha_min) * r
            alpha_tar = ti.max(alpha_min, ti.min(alpha_tar, alpha_max))

            # Expansion/low-density safeguards to reduce particle voids.
            rho_ratio = self.rho[p] / (self.rho0[p] + 1e-6)
            if div_v > 0.0:
                alpha_tar = ti.min(alpha_tar, alpha_exp_max)
            if rho_ratio < rho_void_ratio:
                alpha_tar = ti.min(alpha_tar, alpha_void_max)

            # 时间平滑：alpha_new = (1-β)*alpha_old + β*alpha_tar
            alpha_old = self.alpha[p]
            alpha_new = (1.0 - beta) * alpha_old + beta * alpha_tar
            self.alpha[p] = alpha_new

            # A-FLIP 混合
            v_flip = self.vp[p] + dv_flip
            v_new_p = (1.0 - alpha_new) * v_pic + alpha_new * v_flip

            # ===== 关键稳定性修正：限制速度增长 =====
            v_mag = ti.sqrt(v_new_p[0]*v_new_p[0] + v_new_p[1]*v_new_p[1] + 1e-30)
            v_old_mag = ti.sqrt(self.vp[p][0]*self.vp[p][0] + self.vp[p][1]*self.vp[p][1] + 1e-30)
            
            # 如果速度在一个时间步内增长超过1.5倍，则限制它（更激进）
            max_growth = 3.0
            if v_mag > max_growth * v_old_mag + 1e-6:
                v_new_p = v_new_p * (max_growth * v_old_mag / ti.max(v_mag, 1e-20))
            
            # 绝对速度限制（基于网格和声速）
            # 限制为1个网格每时间步（更激进）
            max_v_grid = 2.0 * dx / ti.max(dt, 1e-8)
            if v_mag > max_v_grid:
                v_new_p = v_new_p * (max_v_grid / ti.max(v_mag, 1e-20))
            
            # NaN检查
            if v_new_p[0] != v_new_p[0] or v_new_p[1] != v_new_p[1]:
                v_new_p = self.vp[p]  # 回退到旧速度

            self.vp[p] = v_new_p
            self.xp[p] += dt * v_new_p

            # 边界：
            # - x 方向周期边界：位置 wrap，不做速度清零
            # - y 方向仍为反射/滑移边界：夹紧并清零法向速度
            if self.xp[p].x < 0.0:
                self.xp[p].x += ti.cast(Lx, ti.f32)
            if self.xp[p].x >= ti.cast(Lx, ti.f32):
                self.xp[p].x -= ti.cast(Lx, ti.f32)

            # NOTE: keep particles at least 1.5*dx away from y-walls so the 3x3
            # stencil stays in-bounds (prevents Taichi int-cast truncation issues near y=0/Ly).
            pad = 1.5 * dx
            hit_wall = 0
            if self.xp[p].y < pad:
                self.xp[p].y = pad
                self.vp[p].y = 0.0
                hit_wall = 1
            if self.xp[p].y > ti.cast(Ly, ti.f32) - pad:
                self.xp[p].y = ti.cast(Ly, ti.f32) - pad
                self.vp[p].y = 0.0
                hit_wall = 1
            if hit_wall == 1:
                # zero normal affine row so APIC won't re-inject penetration momentum
                C_new[1, 0] = 0.0
                C_new[1, 1] = 0.0

            # APIC 仿射
            self.Cp[p] = C_new

            # 体积 / 密度 - 加强稳定性
            vol_fac_min = ti.cast(self.vol_fac_min, ti.f32)
            vol_fac_max = ti.cast(self.vol_fac_max, ti.f32)
            
            # --- volume update (mass-conserving) ---
            # 这里仍沿用你原来的 exp(div*dt) 形式，但修正为使用 clip 后的 div，避免瞬时体积爆涨/崩塌。
            div_v_clipped = ti.max(ti.min(div_v, 5.0), -5.0)
            s = div_v_clipped * dt
            s = ti.max(ti.min(s, 2.0), -2.0)
            fac = ti.exp(s)
            fac = ti.min(ti.max(fac, vol_fac_min), vol_fac_max)

            Vnew = ti.max(self.Vp[p] * fac, 1e-10)

            # --- density correction (void mitigation, more physical) ---
            # 关键：不再强行拉回 rho0（会“造压/造质量感”），而是只在出现空洞趋势时
            # 轻微地向“网格上的平滑密度”回拉。
            rho_from_V = ti.min(self.mp[p] / Vnew, ti.cast(self.rho_cap, ti.f32))

            rho_grid_p = ti.cast(0.0, ti.f32)
            cell_area = dx * dx
            wsum_rho = ti.cast(0.0, ti.f32)
            for i, j in ti.static(ti.ndrange(3, 3)):
                node = ti.Vector([self.wrap_x(base[0] + i), base[1] + j])
                if 0 <= node[1] < self.gy:
                    w = wx[i] * wy[j]
                    rho_grid_p += w * (self.gm[node] / cell_area)
                    wsum_rho += w

            rho_grid_p = rho_grid_p / ti.max(wsum_rho, 1e-6)

            # 只在“粒子密度显著低于局部网格密度”时介入（抑制空洞），否则完全由质量守恒决定
            ratio = rho_from_V / (rho_grid_p + 1e-6)
            voidness = ti.max(0.0, (ti.cast(self.rho_void_ratio, ti.f32) - ratio) / ti.cast(self.rho_void_ratio, ti.f32))
            beta_rho = ti.min(density_relax * voidness, ti.cast(0.25, ti.f32))
            rho_corr = (1.0 - beta_rho) * rho_from_V + beta_rho * rho_grid_p
            rho_corr = ti.max(rho_corr, ti.cast(1e-6, ti.f32))
            rho_corr = ti.min(rho_corr, ti.cast(self.rho_cap, ti.f32))

            self.Vp[p] = self.mp[p] / rho_corr
            self.rho[p] = rho_corr
            rho = rho_corr

            # 能量更新 - 加强稳定性
            e_safe = ti.max(self.e[p], 1e-8)
            p_gas = (ti.cast(gamma, ti.f32) - 1.0) * rho * e_safe
            p_gas = ti.max(p_gas, 1e-12)  # 防止负压
            
            c = ti.sqrt(
                ti.cast(gamma, ti.f32) * p_gas / ti.max(rho, 1e-8)
            )

            q_tensor = ti.Matrix.zero(ti.f32, 2, 2)
            if ti.static(self.av_mode != "none"):
                l = dx
                sym = 0.5 * (grad_v + grad_v.transpose())
                sym_norm_sq = (
                    sym[0, 0] * sym[0, 0]
                    + sym[0, 1] * sym[0, 1]
                    + sym[1, 0] * sym[1, 0]
                    + sym[1, 1] * sym[1, 1]
                )
                sym_norm = ti.sqrt(sym_norm_sq + 1e-12)
                
                abs_div_g2p = ti.abs(div_v)
                psi0 = ti.min(1.0, abs_div_g2p / (sym_norm + 1e-12))
                psi1 = ti.select(div_v < 0.0, 1.0, 0.0)
                
                mu_av = ti.max(rho * (
                    ti.cast(self.av_cl, ti.f32) * c * psi0 * psi1 * l
                    + ti.cast(self.av_cq, ti.f32) * l * l * abs_div_g2p
                ), 0.0)
                
                if ti.static(self.av_mode == "scalar"):
                    q = mu_av * div_hat
                    q_tensor = q * I2
                elif ti.static(self.av_mode == "div"):
                    q_tensor = mu_av * div_hat * I2
                elif ti.static(self.av_mode == "gra"):
                    q_tensor = mu_av * grad_v
                else:
                    q_tensor = mu_av * ((1.0 - psi0) * div_hat * I2 + psi0 * grad_v)

            sigma = -ti.max(p_gas, 0.0) * I2 + q_tensor
            power = (sigma[0, 0] * grad_v[0, 0]
                     + sigma[0, 1] * grad_v[0, 1]
                     + sigma[1, 0] * grad_v[1, 0]
                     + sigma[1, 1] * grad_v[1, 1])
            
            # 限制功率以防止能量爆炸
            power = ti.max(ti.min(power, 100.0), -100.0)
            de = (power / ti.max(rho, 1e-8)) * dt
            de = ti.max(ti.min(de, 10.0), -10.0)  # 限制能量变化率
            
            self.e[p] += de
            self.e[p] = ti.max(self.e[p], 1e-8)  # 防止能量过小

    # ---------------------------
    # 粒子平移（particle shifting）：抑制粒子团聚/空洞
    # - 使用 number density 网格 gn，并沿 -∇gn 方向做小位移
    # - 位移量严格限制在 O(dx) 的小比例，避免过度“抹平”
    @ti.kernel
    def compute_rho_ratio_min(self):
        # compute min(rho/rho0) using atomics (for adaptive shifting trigger)
        self.rho_ratio_min[None] = ti.cast(1e9, ti.f32)
        for p in range(self.np):
            r = self.rho[p] / (self.rho0[p] + 1e-12)
            ti.atomic_min(self.rho_ratio_min[None], r)

    @ti.kernel
    def compute_n_ratio_min(self):
        """Compute min(gn)/mean(gn) on interior grid nodes.

        Why grid-based?
        - A purely particle-based min(n_p/ppc) cannot see an *empty* region, because there are no
          particles there to sample it.
        - Using gn statistics on grid nodes detects true voids (gn~0) and triggers shifting
          even when the void region contains no particles.
        """
        self.gn_sum[None] = ti.cast(0.0, ti.f32)
        self.gn_count[None] = 0
        self.gn_min[None] = ti.cast(1e9, ti.f32)

        # ignore a thin y-band at the very boundary to avoid kernel truncation artifacts
        y_pad = 1
        for I in ti.grouped(self.gn):
            if I[1] >= y_pad and I[1] < self.gy - y_pad:
                v = self.gn[I]
                ti.atomic_add(self.gn_sum[None], v)
                ti.atomic_add(self.gn_count[None], 1)
                ti.atomic_min(self.gn_min[None], v)

        mean = self.gn_sum[None] / ti.max(ti.cast(self.gn_count[None], ti.f32), 1.0)
        self.gn_mean[None] = mean
        self.n_ratio_min[None] = self.gn_min[None] / (mean + 1e-12)



    # ---------------------------
    @ti.kernel
    def shift_particles(self, dt: ti.f32):
        """Adaptive particle shifting (XSPH-like) to reduce voids/clumping.
        This is a numerical regularization: we gate it to act only where needed (void-like regions).
        """
        eps0 = ti.cast(self.shift_eps, ti.f32)
        ppc_f = ti.cast(self.ppc, ti.f32)
        # scale shifting with ppc: higher ppc -> weaker shifting needed
        eps = eps0 * (ti.cast(3.0, ti.f32) / ti.max(ppc_f, 1.0))
        if eps > 0.0:
            inv_dx = ti.cast(self.inv_dx, ti.f32)
            dx = ti.cast(self.dx, ti.f32)
            max_shift = ti.cast(self.shift_max_frac, ti.f32) * dx

            # avoid boundary artifacts: near y=0/Ly the kernel support is truncated
            y_low = ti.cast(1.5, ti.f32) * dx
            y_high = ti.cast(Ly, ti.f32) - y_low

            for p in range(self.np):
                y = self.xp[p].y
                if y > y_low and y < y_high:
                    x = self.xp[p] * inv_dx
                    base = ti.floor(x - 0.5).cast(int)
                    fx = x - base.cast(ti.f32)

                    wx = w_quadratic(fx[0])
                    wy = w_quadratic(fx[1])
                    dwx = dw_quadratic(fx[0]) * inv_dx
                    dwy = dw_quadratic(fx[1]) * inv_dx

                    n_p = ti.cast(0.0, ti.f32)
                    rho_grid_p = ti.cast(0.0, ti.f32)
                    grad_n = ti.Vector([0.0, 0.0])

                    for i, j in ti.static(ti.ndrange(3, 3)):
                        node = ti.Vector([self.wrap_x(base[0] + i), base[1] + j])
                        if 0 <= node[1] < self.gy:
                            w = wx[i] * wy[j]
                            nI = self.gn[node]
                            n_p += w * nI
                            rho_grid_p += w * self.gm[node]

                            wgx = dwx[i] * wy[j]
                            wgy = wx[i] * dwy[j]
                            gradN = ti.Vector([wgx, wgy])
                            grad_n += nI * gradN

                    # ---- local gates: only shift in void/clumping-like regions ----                    # 1) number-density gate (relative to global mean gn)
                    n_ref = ti.max(self.gn_mean[None], 1e-6)
                    n_thr = ti.cast(self.shift_n_ratio, ti.f32) * n_ref
                    gate_n = ti.max(0.0, (n_thr - n_p) / (n_thr + 1e-6))

                    # 2) particle-vs-grid consistency gate
                    #    rho_from_V = mp/Vp, rho_grid_p = sum(w*gm).
                    rho_from_V = self.mp[p] / ti.max(self.Vp[p], 1e-12)
                    cons_ratio = rho_from_V / (rho_grid_p + 1e-12)  # <1 tends to indicate local under-sampling/void
                    cons_thr = ti.cast(self.shift_rho_ratio, ti.f32)
                    gate_c = ti.max(0.0, (cons_thr - cons_ratio) / (cons_thr + 1e-6))

                    gate = ti.max(gate_n, gate_c)

                    # 3) non-uniformity gate: avoid shifting in *uniform* rarefaction/compression
                    grad_mag = ti.sqrt(grad_n.dot(grad_n) + 1e-30)
                    nonuni = dx * grad_mag / (n_p + 1e-6)  # dimensionless
                    nonuni_thr = ti.cast(self.shift_nonuni_thr, ti.f32)
                    # Smooth ramp: 0 below thr, ~1 when nonuni >= 2*thr
                    gate_u = ti.max(0.0, (nonuni - nonuni_thr) / (nonuni_thr + 1e-6))
                    gate_u = ti.min(gate_u, 1.0)

                    # If the region is *severely* under-sampled, allow shifting even when the
                    # non-uniformity metric is not very strong (this helps fill large voids).
                    severe = ti.max(gate_n, gate_c)
                    # allow larger move in severe voids (macro-voids need multi-cell migration)
                    max_shift_local = max_shift * (1.0 + 2.0 * severe)
                    max_shift_local = ti.min(max_shift_local, 1.0 * dx)
                    if severe < 0.4:
                        gate *= gate_u

                    if gate > 0.0:
                        delta = -eps * gate * dx * grad_n / (n_p + 1e-6)
                        dn = ti.sqrt(delta.dot(delta) + 1e-30)
                        if dn > max_shift_local and dn > 1e-20:
                            delta = delta * (max_shift_local / dn)

                        self.xp[p] += delta

                        # x periodic
                        if self.xp[p].x < 0.0:
                            self.xp[p].x += ti.cast(Lx, ti.f32)
                        if self.xp[p].x >= ti.cast(Lx, ti.f32):
                            self.xp[p].x -= ti.cast(Lx, ti.f32)

                        # y clamp
                        if self.xp[p].y < 0.0:
                            self.xp[p].y = 0.0
                        if self.xp[p].y > ti.cast(Ly, ti.f32):
                            self.xp[p].y = ti.cast(Ly, ti.f32)
    def suggest_dt_cfl(self):
        """CFL time step suggestion with NaN/Inf guards.

        Notes:
        - We ignore extremely low-density / invalid particles for vmax estimation.
        - We add a small safety factor because we also do particle shifting
          (a non-advective positional regularization) and explicit stress work.
        """
        v = self.vp.to_numpy()
        rho = self.rho.to_numpy()
        e = self.e.to_numpy()

        # mask invalid
        mask = np.isfinite(rho) & np.isfinite(e)
        mask &= np.isfinite(v).all(axis=1)
        # ignore near-vacuum (helps avoid dt collapsing or going NaN due to voids)
        # Use half of the minimum initial density as a heuristic floor.
        try:
            rho0_min = float(self.rho0.to_numpy().min())
        except Exception:
            rho0_min = float(np.min(rho[np.isfinite(rho)])) if np.any(np.isfinite(rho)) else 1.0
        rho_floor = 0.5 * rho0_min
        mask &= (rho >= rho_floor)

        if not np.any(mask):
            # fall back to a conservative small dt
            return float(0.05 * self.dx)

        v_m = v[mask]
        rho_m = rho[mask]
        e_m = e[mask]

        # robust pressure/sound speed
        p = (gamma - 1.0) * rho_m * e_m
        p = np.maximum(p, 1e-12)
        c = np.sqrt(np.maximum(gamma * p / np.maximum(rho_m, 1e-12), 1e-12))

        vmax = np.max(np.linalg.norm(v_m, axis=1) + c)
        if not np.isfinite(vmax) or vmax <= 0:
            return float(0.05 * self.dx)

        safety = 0.65 if self.ppc >= 4 else 0.7  # extra safety for explicit coupling + shifting
        return float(safety * self.cfl * self.dx / (vmax + 1e-12))

    # ---------------------------
    # 可视化：密度场
    # ---------------------------
    def save_density_png(self, t, tag):
        xp = self.xp.to_numpy()
        rho = self.rho.to_numpy()

        W, H = 600, 800
        img = np.zeros((H, W), dtype=np.float32)
        cnt = np.zeros((H, W), dtype=np.float32)

        x = xp[:, 0] / Lx * (W - 1)
        y = xp[:, 1] / Ly * (H - 1)
        ix = np.clip(x.astype(np.int32), 0, W - 1)
        iy = np.clip(y.astype(np.int32), 0, H - 1)

        np.add.at(img, (H - 1 - iy, ix), rho)
        np.add.at(cnt, (H - 1 - iy, ix), 1.0)
        img = img / np.maximum(cnt, 1.0)

        plt.figure(figsize=(6, 8))
        plt.imshow(img, origin="upper", extent=[0, Lx, 0, Ly],
                   aspect="equal", cmap="inferno")
        plt.colorbar(label="density")
        plt.title(f"RTI density, t={t:.2f}")
        out = os.path.join(self.out_dir, f"density_{tag}.png")
        plt.tight_layout()
        plt.savefig(out, dpi=180)
        plt.close()
        print("Saved", out)

    # ---------------------------
    # 可视化：材料标记
    # ---------------------------
    def save_material_png(self, t, tag):
        xp = self.xp.to_numpy()
        mat = self.mat.to_numpy()

        plt.figure(figsize=(6, 8))
        idx0 = (mat == 0)
        idx1 = (mat == 1)

        plt.scatter(xp[idx0, 0], xp[idx0, 1], s=0.2,
                    c="blue", label="rho=1")
        plt.scatter(xp[idx1, 0], xp[idx1, 1], s=0.2,
                    c="red", label="rho=2")

        plt.xlim(0, Lx)
        plt.ylim(0, Ly)
        plt.gca().set_aspect("equal", "box")
        plt.legend()
        plt.title(f"Material t={t:.2f}")

        out = os.path.join(self.out_dir, f"mat_{tag}.png")
        plt.tight_layout()
        plt.savefig(out, dpi=180)
        plt.close()
        print("Saved", out)

    # ---------------------------
    # 可视化：压强场
    # ---------------------------
    def save_pressure_png(self, t, tag):
        xp = self.xp.to_numpy()
        rho = self.rho.to_numpy()
        e = self.e.to_numpy()
        p = (gamma - 1.0) * rho * e

        W, H = 600, 800
        img = np.zeros((H, W), dtype=np.float32)
        cnt = np.zeros((H, W), dtype=np.float32)

        x = xp[:, 0] / Lx * (W - 1)
        y = xp[:, 1] / Ly * (H - 1)
        ix = np.clip(x.astype(np.int32), 0, W - 1)
        iy = np.clip(y.astype(np.int32), 0, H - 1)

        np.add.at(img, (H - 1 - iy, ix), p)
        np.add.at(cnt, (H - 1 - iy, ix), 1.0)
        img = img / np.maximum(cnt, 1.0)

        plt.figure(figsize=(6, 8))
        plt.imshow(img, origin="upper", extent=[0, Lx, 0, Ly],
                   aspect="equal", cmap="inferno")
        plt.colorbar(label="pressure")
        plt.title(f"RTI pressure, t={t:.2f}")
        out = os.path.join(self.out_dir, f"press_{tag}.png")
        plt.tight_layout()
        plt.savefig(out, dpi=180)
        plt.close()
        print("Saved", out)

    # ---------------------------
    # GIF 生成：从快照创建动画
    # ---------------------------
    def create_gif(self, field_type="density", duration=200):
        """
        从保存的PNG快照创建GIF动画
        
        Args:
            field_type: 'density', 'mat', 或 'press'
            duration: 每帧时间（毫秒），默认200ms
        """
        prefix_map = {
            "density": "density_",
            "mat": "mat_",
            "press": "press_"
        }
        prefix = prefix_map.get(field_type, "density_")
        
        # 查找所有匹配的PNG文件
        png_files = []
        for fname in sorted(os.listdir(self.out_dir)):
            if fname.startswith(prefix) and fname.endswith(".png"):
                png_files.append(os.path.join(self.out_dir, fname))
        
        if not png_files:
            print(f"[WARN] No {field_type} PNG files found in {self.out_dir}")
            return
        
        # 打开所有PNG并转换为PIL Image
        images = []
        for fpath in png_files:
            try:
                img = Image.open(fpath).convert('RGB')
                images.append(img)
            except Exception as e:
                print(f"[WARN] Failed to load {fpath}: {e}")
                continue
        
        if not images:
            print(f"[ERROR] No valid PNG images for {field_type}")
            return
        
        # 保存为GIF
        gif_out = os.path.join(self.out_dir, f"{field_type}_animation.gif")
        images[0].save(
            gif_out,
            save_all=True,
            append_images=images[1:],
            duration=duration,
            loop=0  # 0 = 无限循环
        )
        print(f"✓ Saved GIF: {gif_out} ({len(images)} frames, {duration}ms per frame)")
        
        return gif_out

    # ---------------------------
    # 单步
    # ---------------------------
    def step_once(self, dt):
        dt_f = np.float32(dt)
        self.clear_grid()
        self.p2g_mass_mom()
        self.grid_normalize_and_bc()
        self.p2g_forces(dt_f)
        self.grid_update(dt_f)
        self.g2p_and_update(dt_f)

        # --- particle shifting (adaptive; optional) ---
        if self.shift_eps > 0.0 and (self.step % self.shift_every == 0):
            # global trigger uses grid gn statistics (can see true empty regions)
            # do multi-pass shifting when triggered to migrate particles across multiple cells
            for _ in range(self.shift_iters):
                self.clear_gn()
                self.p2g_particle_count()
                self.compute_n_ratio_min()
                if float(self.n_ratio_min[None]) >= self.shift_rho_trigger:
                    break
                self.shift_particles(dt_f)

        self.t += float(dt)
        self.step += 1


# ---------------------------
# main
# ---------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=str, default="cuda",
                    choices=["cuda", "cpu", "vulkan"])
    ap.add_argument("--nx", type=int, default=75)
    ap.add_argument("--ny", type=int, default=100)
    ap.add_argument("--ppc", type=int, default=5)
    ap.add_argument("--dt", type=float, default=-1.0,
                    help="fixed dt; set <=0 to use CFL (recommended)")
    ap.add_argument("--cfl", type=float, default=0.4)
    ap.add_argument("--dv_clip_k", type=float, default=None,
                    help="Grid dv clip factor k in dv<=k*dx/dt. Smaller is more stable, but more diffusive.")
    ap.add_argument("--t_end", type=float, default=2.6)
    ap.add_argument("--av_mode", type=str, default="vor",
                    choices=["none", "scalar", "div", "gra", "vor"])
    ap.add_argument("--av_cl", type=float, default=0.2)
    ap.add_argument("--av_cq", type=float, default=1.5)
    ap.add_argument("--flip_alpha", type=float, default=0.98,
                    help="0=PIC/APIC, 1=FLIP")
    ap.add_argument("--alpha_min", type=float, default=None,
                    help="adaptive alpha lower bound (default: flip_alpha-0.07)")
    ap.add_argument("--alpha_max", type=float, default=None,
                    help="adaptive alpha upper bound (default: flip_alpha)")
    ap.add_argument("--alpha_relax", type=float, default=0.2,
                    help="adaptive alpha time smoothing beta")
    ap.add_argument("--alpha_exp_max", type=float, default=0.94,
                    help="cap alpha during expansion to reduce voids")
    ap.add_argument("--alpha_void_max", type=float, default=0.9,
                    help="cap alpha when rho/rho0 is low")
    ap.add_argument("--rho_void_ratio", type=float, default=0.8,
                    help="rho/rho0 threshold for void mitigation")
    ap.add_argument("--density_relax", type=float, default=0.05,
                    help="void-mitigation: blend rho toward grid density (0 disables)")
    ap.add_argument("--shift_eps", type=float, default=0.0,
                    help="particle shifting strength (0 disables)")
    ap.add_argument("--shift_max_frac", type=float, default=0.25,
                    help="max shift per step = shift_max_frac * dx")
    ap.add_argument("--shift_every", type=int, default=1,
                    help="apply shifting every N steps")
    ap.add_argument("--shift_iters", type=int, default=6,
                    help="multi-pass shift iterations when triggered (helps fill macro-voids)")
    ap.add_argument("--shift_rho_trigger", type=float, default=0.85,
                    help="adaptive shift global trigger: shift only if min(gn)/mean(gn) < this")
    ap.add_argument("--shift_n_ratio", type=float, default=0.80,
                    help="adaptive shift local gate: only shift if n_p < shift_n_ratio*mean_gn")
    ap.add_argument("--shift_rho_ratio", type=float, default=0.85,
                    help="adaptive shift local gate: only shift if (rho_from_V/rho_grid_p) < shift_rho_ratio")
    ap.add_argument("--shift_nonuni_thr", type=float, default=0.15,
                    help="adaptive shift non-uniformity gate: require dx*|grad_n|/n_p > this (avoid uniform rarefaction)")
    ap.add_argument("--out", type=str, default="out_rti")
    args = ap.parse_args()

    # 输出路径：默认在当前 .py 所在目录下的 out_rti
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = args.out
    if not os.path.isabs(out_dir):
        out_dir = os.path.join(script_dir, out_dir)

    import tempfile, datetime
    try:
        os.makedirs(out_dir, exist_ok=True)
    except PermissionError:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = os.path.join(
            tempfile.gettempdir(), f"out_rti_{stamp}"
        )
        os.makedirs(out_dir, exist_ok=True)
        print(f"[WARN] No permission in script folder. "
              f"Redirect output to: {out_dir}")
    args.out = out_dir

    # Taichi arch
    if args.arch == "cuda":
        arch = ti.cuda
    elif args.arch == "vulkan":
        arch = ti.vulkan
    else:
        arch = ti.cpu

    ti.init(arch=arch, default_fp=ti.f32,
            cpu_max_num_threads=os.cpu_count())

    # --- adaptive alpha defaults (keep backward compatibility) ---
    alpha_max = args.alpha_max if args.alpha_max is not None else args.flip_alpha
    alpha_min = args.alpha_min if args.alpha_min is not None else max(0.0, alpha_max - 0.07)

    sim = RTI_APIC_FLIP(
        nx=args.nx,
        ny=args.ny,
        ppc=args.ppc,
        dt_fixed=args.dt,
        cfl=args.cfl,
        dv_clip_k=args.dv_clip_k,
        av_cl=args.av_cl,
        av_cq=args.av_cq,
        av_mode=args.av_mode,
        flip_alpha=args.flip_alpha,
        alpha_min=alpha_min,
        alpha_max=alpha_max,
        alpha_relax=args.alpha_relax,
        alpha_exp_max=args.alpha_exp_max,
        alpha_void_max=args.alpha_void_max,
        rho_void_ratio=args.rho_void_ratio,
        density_relax=args.density_relax,
        shift_eps=args.shift_eps,
        shift_max_frac=args.shift_max_frac,
        shift_every=args.shift_every,
        shift_iters=args.shift_iters,
            shift_rho_trigger=args.shift_rho_trigger,
            shift_n_ratio=args.shift_n_ratio,
            shift_rho_ratio=args.shift_rho_ratio,
            shift_nonuni_thr=args.shift_nonuni_thr,
        out_dir=args.out,
    )

    sim.init_particles()
    sim.init_alpha(np.float32(alpha_max))
    
    # 验证初始状态
    if not sim.validate_initial_state():
        print("[ERROR] Initial state is invalid!")
        return

    # t = 0 的快照
    sim.save_density_png(0.0, "t000")
    sim.save_material_png(0.0, "t000")
    sim.save_pressure_png(0.0, "t000")

    snap_idx = 1
    t_end = args.t_end
    dt_prev = None

    while sim.t < t_end - 1e-12:
        if args.dt > 0:
            dt = args.dt
        else:
            dt = sim.suggest_dt_cfl()

        # 对齐快照时间
        if snap_idx < len(SNAPSHOTS):
            T = SNAPSHOTS[snap_idx]
            if sim.t + dt > T:
                dt = T - sim.t

        if sim.t + dt > t_end:
            dt = t_end - sim.t

        # Prevent dt from increasing too aggressively between steps.
        # This is important for explicit stress work + particle shifting:
        # ppc increases can make fields smoother, allowing CFL to pick a larger dt
        # that is still unstable for the explicit coupling.
        if dt_prev is not None:
            dt = min(dt, 1.15 * dt_prev)
        dt_prev = dt

        sim.step_once(dt)

        # quick NaN check: set flags on device, then inspect on host
        sim.check_and_set_nan()
        try:
            nan_flag = int(sim.nan_detected.to_numpy())
        except Exception:
            nan_flag = int(sim.nan_detected[None])
        if nan_flag != 0:
            try:
                pidx = int(sim.nan_p.to_numpy())
            except Exception:
                pidx = int(sim.nan_p[None])
            # save debug npz with key fields for offline inspection
            try:
                out = os.path.join(args.out, f"debug_nan_step{sim.step:06d}.npz")
                np.savez(out,
                         xp=sim.xp.to_numpy(), vp=sim.vp.to_numpy(), rho=sim.rho.to_numpy(), e=sim.e.to_numpy(), mp=sim.mp.to_numpy(), Vp=sim.Vp.to_numpy(), mat=sim.mat.to_numpy(), step=sim.step, t=sim.t)
                print("Saved debug npz:", out)
            except Exception as ex:
                print("Failed saving debug npz:", ex)
            raise RuntimeError(f"NaN detected at particle {pidx}; aborting run")

        if snap_idx < len(SNAPSHOTS):
            T = SNAPSHOTS[snap_idx]
            if abs(sim.t - T) < 5e-4:  # 宽一点，避免浮点误差
                tag = f"t{int(round(100 * T)):03d}"
                sim.save_density_png(sim.t, tag)
                sim.save_material_png(sim.t, tag)
                sim.save_pressure_png(sim.t, tag)
                snap_idx += 1

        if sim.step % 500 == 0:
            rho = sim.rho.to_numpy()
            alpha_vals = sim.alpha.to_numpy()
            e_vals = sim.e.to_numpy()
            V_vals = sim.Vp.to_numpy()
            v_vals = sim.vp.to_numpy()
            v_mag = np.linalg.norm(v_vals, axis=1)
            print(f"[{sim.step:6d}] t={sim.t:.4f} "
                  f"rho[{rho.min():.3g},{rho.max():.3g}] "
                  f"e[{e_vals.min():.3g},{e_vals.max():.3g}] "
                  f"V[{V_vals.min():.3g},{V_vals.max():.3g}] "
                  f"|v|[{v_mag.min():.3g},{v_mag.max():.3g}] "
                  f"alpha[{alpha_vals.min():.3f},{alpha_vals.max():.3f}]")

    # 生成GIF动画
    print("\n========== Generating GIFs ==========")
    sim.create_gif(field_type="density", duration=150)
    sim.create_gif(field_type="press", duration=150)
    sim.create_gif(field_type="mat", duration=150)
    print("===================================\n")
    
    print("Done. Output in:", args.out)


if __name__ == "__main__":
    main()
