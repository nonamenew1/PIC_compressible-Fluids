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
Lx, Ly = 0.75, 2.0
gamma = 1.4
g = 10.0  # RTI acceleration magnitude along +y (override via --g)

# Fig.32 中的时间截面
SNAPSHOTS = [round(i * 0.02, 10) for i in range(0, 200)]  # 0.0 ~ 3.98, step 0.02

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
                 Cp_clip_k=0.5,
                 mach_cap=10.0,
                 av_cl=0.2,
                 av_cq=1.5,
                 # AV: 推荐用 vor（对剪切更稳、同时不抹掉涡旋）
                 av_mode="vor",          # "none" | "scalar" | "div" | "gra" | "vor"
                 # FLIP/PIC 混合：alpha=0 纯 PIC(APIC)，alpha=1 纯 FLIP
                 flip_alpha=0.92,
                 # affine velocity transfer: 'apic' (default) | 'pic'
                 affine="apic",
                 affine_softswitch=False,
                 affine_soft_low=0.45,
                 affine_soft_high=0.90,
                 support_soft_low=0.60,
                 support_soft_high=1.00,
                 omega_soft_low=0.10,
                 omega_soft_high=0.60,
                 # --- single-mode RTI setup ---
                 rti_rho_L=0.5,
                 rti_rho_H=4.0,
                 rti_y0=0.5,
                 rti_amp=0.01,
                 rti_mode=1,
                 rti_eps=0.0,
                 rti_p_ref=50.0,
                 rti_g=1.0,
                 vol_fac_min=0.5,
                 vol_fac_max=2.0,
                 rho_cap=50.0,
                 # transfer mode: "linear" | "cpdi" | "hybrid"
                 transfer="linear",
                 cpdi_kk=0.6,
# --- resampling (split & merge) to prevent voids/clumping ---
resample_enable=True,
resample_every=5,
resample_cap=1.3,
resample_hole_frac=0.5,
resample_merge_frac=1.8,
resample_interface_protect=True,
resample_interface_frac=0.75,
resample_radius=2,
resample_max_new_frac=0.15,
resample_jitter=0.25,
                 resample_soft_surplus=True,
                 out_dir="out_rti",
                 **_unused_kwargs):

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

        # APIC affine matrix clipping (limits Cp to prevent energy injection, esp. near y-boundaries)
        # Cp has unit 1/s; typical safe scale is O((|v|+c)/dx).
        self.Cp_clip_k = float(Cp_clip_k)

        # --- Cp risk gate disabled in 'clear' build (kept only to satisfy taichi compile) ---
        self.Cp_risk_gate = False
        self.Cp_np_ref = float(self.ppc * self.ppc)
        # thresholds below are unused unless Cp_risk_gate is enabled
        self.cpr_lo = 0.8
        self.cpr_hi = 1.2
        self.kappa_lo = 10.0
        self.kappa_hi = 50.0
        self.np_lo = 0.6
        self.np_hi = 1.0

        self.mach_cap = float(mach_cap)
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

        # FLIP/PIC 混合系数（常数，不做自适应/增粘性）
        self.flip_alpha = float(flip_alpha)

        # ---------------- Affine transfer switch (APIC vs PIC) ----------------
        # APIC: use affine Cp in P2G momentum + update Cp in G2P.
        # PIC : ignore Cp entirely (equivalent to setting Cp=0 always).
        affine_mode = str(affine).lower().strip()
        if affine_mode not in ("apic", "pic"):
            raise ValueError(f"Unknown affine mode: {affine} (use 'apic' or 'pic')")
        self.affine_mode = 1 if affine_mode == "apic" else 0  # 1=APIC, 0=PIC

        # ---------------- Hybrid CPDI-lite (4-corner domain sampling) ----------------
        # transfer: "linear" | "cpdi" | "hybrid"
        tmode = str(transfer).lower()
        if tmode not in ("linear", "cpdi", "hybrid"):
            raise ValueError(f"Unknown transfer mode: {transfer}")
        self.transfer_mode = 0 if tmode == "linear" else (1 if tmode == "cpdi" else 2)
        self.cpdi_kk = float(cpdi_kk)

        # grid 尺寸（节点）
        self.gx = self.nx      # x periodic: no duplicate x=Lx column
        self.gy = self.ny + 1
        # --- resampling controls (split & merge) ---
        self.resample_enable = bool(resample_enable)
        self.resample_every = int(resample_every)
        self.resample_cap = float(resample_cap)
        self.resample_hole_frac = float(resample_hole_frac)
        self.resample_merge_frac = float(resample_merge_frac)
        self.resample_interface_protect = bool(resample_interface_protect)
        self.resample_interface_frac = float(resample_interface_frac)
        self.resample_radius = int(resample_radius)
        self.resample_max_new_frac = float(resample_max_new_frac)
        self.resample_jitter = float(resample_jitter)
        self.resample_soft_surplus = bool(resample_soft_surplus)

        # Particle counts: allocate a bit of extra capacity so split has free slots.
        self.np0 = self.nx * self.ny * self.ppc * self.ppc   # initial active particles
        self.np_max = int(math.ceil(self.np0 * self.resample_cap))
        self.np = self.np_max  # capacity for Taichi fields

        # Domain size (store for CPU-side resampling helpers)
        self.Lx = float(Lx)
        self.Ly = float(Ly)

        # Number of active particles (some arrays are over-allocated for split-only resampling)
        self.out_dir = out_dir
        os.makedirs(self.out_dir, exist_ok=True)
        # --- RTI single-mode parameters (stored as Python floats; compiled into Taichi kernels) ---
        self.rti_rho_L = float(rti_rho_L)
        self.rti_rho_H = float(rti_rho_H)
        self.rti_y0 = float(rti_y0)
        self.rti_amp = float(rti_amp)
        self.rti_mode = int(rti_mode)
        self.rti_eps = float(rti_eps)
        self.rti_p_ref = float(rti_p_ref)
        self.rti_g = float(rti_g)


        # ---------------- 粒子场 ----------------
        self.xp = ti.Vector.field(2, dtype=ti.f32, shape=self.np)
        self.vp = ti.Vector.field(2, dtype=ti.f32, shape=self.np)
        self.Cp = ti.Matrix.field(2, 2, dtype=ti.f32, shape=self.np)   # APIC 仿射
        self.w_apic_p = ti.field(dtype=ti.f32, shape=self.np)          # APIC权重(0=PIC,1=APIC), 由A指标更新
        self.psi0_p = ti.field(dtype=ti.f32, shape=self.np)            # AV psi0 = |div|/||sym|| (clipped), from forces
        self.A01_p = ti.field(dtype=ti.f32, shape=self.np)             # A01 = A_raw / max(A_raw) in [0,1]
        self.A02_p = ti.field(dtype=ti.f32, shape=self.np)             # A02 = |omega| / max(|omega|) in [0,1]
        self.A_raw_p = ti.field(dtype=ti.f32, shape=self.np)           # A_raw = |div|*dt (raw)
        self.omega_p = ti.field(dtype=ti.f32, shape=self.np)           # omega = dv_y/dx - dv_x/dy (raw)
        self.mp = ti.field(dtype=ti.f32, shape=self.np)
        self.A_raw_max = ti.field(dtype=ti.f32, shape=())        # max(A_raw)=max(|div(v)|*dt) per step, for normalization
        self.omega_max = ti.field(dtype=ti.f32, shape=())        # max(|omega|) per step, for normalization
        self.Vp = ti.field(dtype=ti.f32, shape=self.np)
        self.e = ti.field(dtype=ti.f32, shape=self.np)                 # internal energy
        self.rho = ti.field(dtype=ti.f32, shape=self.np)               # current density
        self.rho0 = ti.field(dtype=ti.f32, shape=self.np)              # initial/base density (for soft limiting)
        self.mat = ti.field(dtype=ti.i32, shape=self.np)               # material id


        # active particle counter (host-updated during resampling)
        self.n_active = ti.field(dtype=ti.i32, shape=())
        self.n_active[None] = int(self.np0)
        # ---------------- 网格场 ----------------
        self.gm = ti.field(dtype=ti.f32, shape=(self.gx, self.gy))
        self.gmv = ti.Vector.field(2, dtype=ti.f32, shape=(self.gx, self.gy))
        self.gv = ti.Vector.field(2, dtype=ti.f32, shape=(self.gx, self.gy))
        self.gv_old = ti.Vector.field(2, dtype=ti.f32, shape=(self.gx, self.gy))  # for FLIP
        self.gf = ti.Vector.field(2, dtype=ti.f32, shape=(self.gx, self.gy))


        # cell particle count for hybrid CPDI (cell-centered, size nx*ny)
        self.cell_np = ti.field(dtype=ti.i32, shape=(self.nx, self.ny))

        # time
        self.t = 0.0
        self.step = 0

        # NaN detection helpers
        self.nan_detected = ti.field(dtype=ti.i32, shape=())
        self.nan_p = ti.field(dtype=ti.i32, shape=())

        # runtime switch (can be changed before stepping if needed)
        
        # runtime switch (can be changed before stepping if needed)
        self.affine_on = ti.field(dtype=ti.i32, shape=())
        self.affine_on[None] = int(self.affine_mode)

        # --- soft APIC->PIC switch based on local particle support (cell_np) ---
        self.affine_softswitch = bool(affine_softswitch)
        self.affine_soft_on = ti.field(dtype=ti.i32, shape=())
        self.affine_soft_on[None] = 1 if self.affine_softswitch else 0
        self.affine_soft_low = ti.field(dtype=ti.f32, shape=())
        self.affine_soft_high = ti.field(dtype=ti.f32, shape=())
        # Clamp to sane range to avoid division-by-zero in kernels
        lo = float(affine_soft_low)
        hi = float(affine_soft_high)
        if hi <= lo + 1e-6:
            hi = lo + 1e-2
        lo = max(0.0, min(1.0, lo))
        hi = max(0.0, min(1.0, hi))
        self.affine_soft_low[None] = np.float32(lo)
        self.affine_soft_high[None] = np.float32(hi)

        # --- support gate thresholds for cell particle count (scheme 2) ---
        self.support_soft_low = ti.field(dtype=ti.f32, shape=())
        self.support_soft_high = ti.field(dtype=ti.f32, shape=())
        s_lo = float(support_soft_low)
        s_hi = float(support_soft_high)
        if s_hi <= s_lo + 1e-6:
            s_hi = s_lo + 1e-2
        s_lo = max(0.0, min(1.0, s_lo))
        s_hi = max(0.0, min(1.0, s_hi))
        self.support_soft_low[None] = np.float32(s_lo)
        self.support_soft_high[None] = np.float32(s_hi)

        # --- omega gate thresholds for A02 (vorticity indicator) ---
        self.omega_soft_low = ti.field(dtype=ti.f32, shape=())
        self.omega_soft_high = ti.field(dtype=ti.f32, shape=())
        o_lo = float(omega_soft_low)
        o_hi = float(omega_soft_high)
        if o_hi <= o_lo + 1e-6:
            o_hi = o_lo + 1e-2
        o_lo = max(0.0, min(1.0, o_lo))
        o_hi = max(0.0, min(1.0, o_hi))
        self.omega_soft_low[None] = np.float32(o_lo)
        self.omega_soft_high[None] = np.float32(o_hi)


    # ---------------------------
    # 初始化粒子（支持任意 nx, ny, ppc）
    # ---------------------------
    @ti.func
    def frac1(self, x):
        return x - ti.floor(x)

    @ti.func
    def hash2(self, i, j):
        # 返回两个 [0,1) 的确定性伪随机数（不依赖 ti.random，可复现）
        a = ti.sin(ti.cast(i, ti.f32) * 12.9898 + ti.cast(j, ti.f32) * 78.233) * 43758.5453
        b = ti.sin(ti.cast(i, ti.f32) * 93.9898 + ti.cast(j, ti.f32) * 67.345) * 12345.6789
        return self.frac1(a), self.frac1(b)


    @ti.kernel
    def init_particles(self):
        """Initialize single-mode Rayleigh–Taylor instability (RTI) with hydrostatic equilibrium.

        Conventions used here (standard RTI):
        - y increases upward (domain y in [0, Ly]).
        - the body force is DOWNWARD with magnitude g (=self.rti_g, passed via --g).
          In the grid update kernel we apply: f_y += -m*g.
        - RTI unstable configuration: heavy fluid is ABOVE the interface, light fluid is BELOW.

        The initial pressure satisfies hydrostatic equilibrium for downward gravity:
            dp/dy = -rho*g
        (piecewise-constant rho), so we don't launch spurious acoustic transients at t=0.
        """

        V0 = ti.cast((Lx / self.nx) * (Ly / self.ny) /
                    (self.ppc * self.ppc), ti.f32)

        gma = ti.cast(gamma, ti.f32)
        g_acc = ti.cast(self.rti_g, ti.f32)

        # materials
        rho_L = ti.cast(self.rti_rho_L, ti.f32)   # light
        rho_H = ti.cast(self.rti_rho_H, ti.f32)   # heavy

        # interface: y = y0 + amp * cos(2π * mode * x / Lx)
        y0 = ti.cast(self.rti_y0, ti.f32)
        amp = ti.cast(self.rti_amp, ti.f32)
        mode = ti.static(self.rti_mode)

        # smoothing band around interface (set 0 for sharp)
        eps = ti.cast(self.rti_eps, ti.f32)

        # hydrostatic reference pressure at y=y0
        p_ref = ti.cast(self.rti_p_ref, ti.f32)

        for p in range(self.np0):
            cell_id = p // (self.ppc * self.ppc)
            sub_id = p % (self.ppc * self.ppc)
            a_id = sub_id // self.ppc
            b_id = sub_id % self.ppc

            i = cell_id % self.nx
            j = cell_id // self.nx

            ppcf = ti.cast(self.ppc, ti.f32)
            ox = (ti.cast(a_id, ti.f32) + 0.5) / ppcf
            oy = (ti.cast(b_id, ti.f32) + 0.5) / ppcf

            # Break exact sub-cell symmetry for odd PPC (avoids periodic-seam lattice resonance).
            # Even PPC is unchanged.
            #if ti.static(self.ppc % 2 == 1):
            #    sx = 0.5 / (ppcf * ppcf)
            #    sy = 0.37 / (ppcf * ppcf)  # use a different shift in y to avoid mirror locking
            #    ox = ox + sx
            #    oy = oy + sy
            #    ox = ox - ti.floor(ox)
            #    oy = oy - ti.floor(oy)

            r0, r1 = self.hash2(i, j)

            A_1 = 0.5 / (ppcf * ppcf)     # 你可以调强度：0.5、1.0、2.0 都试试
            sx = (r0 - 0.5) * 2.0 * A_1 # ∈ [-A, A]
            #sy = (r1 - 0.5) * 2.0 * A_1
            sy = 0.

            ox = ox + sx
            oy = oy + sy
            ox = ox - ti.floor(ox)    # 等价于 mod 1
            oy = oy - ti.floor(oy)

            dx = ti.cast(Lx / self.nx, ti.f32)
            dy = ti.cast(Ly / self.ny, ti.f32)
            x = (ti.cast(i, ti.f32) + ox) * dx
            y = (ti.cast(j, ti.f32) + oy) * dy

            # Deterministic micro-jitter (very small) to avoid exact alignment with the periodic seam.
            # This is NOT a physical diffusion; it only breaks perfect lattice symmetry at t=0.
            j0 = ti.sin((ti.cast(p, ti.f32) + 1.0) * 12.9898) * 43758.5453
            j1 = ti.sin((ti.cast(p, ti.f32) + 1.0) * 78.233) * 12345.6789
            jx = (j0 - ti.floor(j0)) - 0.5
            jy = (j1 - ti.floor(j1)) - 0.5
            micro = 1e-6 * dx
            x = x + jx * micro
            y = y + jy * micro


            y_int = y0 + amp * ti.cos(2.0 * math.pi * ti.cast(mode, ti.f32) * x / ti.cast(Lx, ti.f32))

            # heavy above, light below (unstable under downward gravity)
            mat_id = 0
            rho_base = rho_L

            if eps > 0.0:
                s = (y - y_int) / eps  # positive in heavy side (above interface)
                t = 0.5 * (1.0 + ti.tanh(s))  # t~1 above interface (heavy), t~0 below (light)
                rho_base = rho_L * (1.0 - t) + rho_H * t
                if y > y_int:
                    mat_id = 1
            else:
                if y > y_int:
                    rho_base = rho_H
                    mat_id = 1

            mp0 = rho_base * V0
            # hydrostatic background based on FLAT interface at y0 (avoid pressure jump across perturbed interface)
            # NOTE: using rho_base (which depends on y_int(x)) would create a pressure discontinuity across the interface
            # and launch strong spurious waves that reflect at the y-boundaries.
            rho_h = ti.select(y > y0, rho_H, rho_L)
            p0 = p_ref - rho_h * g_acc * (y - y0)
            p0 = ti.max(p0, ti.cast(1e-6, ti.f32))

            rho_eff = rho_base
            Vp0 = mp0 / rho_eff
            v = ti.Vector([0.0, 0.0])
            e0 = p0 / ((gma - 1.0) * rho_eff)

            self.xp[p] = ti.Vector([x, y])
            self.vp[p] = v
            self.Cp[p] = ti.Matrix.zero(ti.f32, 2, 2)

            self.Vp[p] = Vp0
            self.mp[p] = mp0
            self.e[p] = e0
            self.rho[p] = rho_eff
            self.rho0[p] = rho_base
            self.mat[p] = mat_id
        # Deactivate extra capacity particles (reserve for split).
        for p in range(self.np):
            if p >= self.np0:
                self.xp[p] = ti.Vector([0.0, 0.0])
                self.vp[p] = ti.Vector([0.0, 0.0])
                self.Cp[p] = ti.Matrix.zero(ti.f32, 2, 2)
                self.mp[p] = 0.0
                self.Vp[p] = 0.0
                self.e[p] = 0.0
                self.rho[p] = 0.0
                self.rho0[p] = 0.0
                self.mat[p] = 0

    
    # ---------------------------
    # 清网格
    # ---------------------------

    def _active_n(self) -> int:
        try:
            return int(self.n_active.to_numpy())
        except Exception:
            return int(self.n_active[None])

    def validate_initial_state(self):
        """检查初始状态的合理性"""
        n = self._active_n()
        xp = self.xp.to_numpy()[:n]
        vp = self.vp.to_numpy()[:n]
        mp = self.mp.to_numpy()[:n]
        rho = self.rho.to_numpy()[:n]
        e = self.e.to_numpy()[:n]
        V = self.Vp.to_numpy()[:n]
        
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

    # ---------------------------
    # Post-processing: interface amplitude (single-mode RTI)
    # ---------------------------
    def measure_interface_amplitude(self, nbins=256):
        """Estimate interface amplitude eta(t) by x-binning + sinusoidal least-squares fit.

        We use particle material id (mat) to locate the interface in each x-bin:
        - heavy is mat==1 (above interface), light is mat==0 (below interface).
        For each bin, y_int is approximated as 0.5*(min_y_heavy + max_y_light).
        Then we fit y_int(x) = y_mean + a cos(kx) + b sin(kx), with eta = sqrt(a^2+b^2).
        """
        n = self._active_n()
        xp = self.xp.to_numpy()[:n]
        mat = self.mat.to_numpy().astype(np.int32)[:n]
        x = xp[:, 0]
        y = xp[:, 1]

        bins = np.linspace(0.0, float(Lx), int(nbins) + 1)
        # ensure x in [0,Lx)
        x = np.mod(x, float(Lx))
        bid = np.clip(np.digitize(x, bins) - 1, 0, int(nbins) - 1)

        y_int = np.full(int(nbins), np.nan, dtype=np.float64)
        for b in range(int(nbins)):
            m = (bid == b)
            if not np.any(m):
                continue
            yb = y[m]
            mb = mat[m]
            hasH = np.any(mb == 1)
            hasL = np.any(mb == 0)
            if not (hasH and hasL):
                continue
            yH = np.min(yb[mb == 1])  # bottommost heavy (heavy is above)
            yL = np.max(yb[mb == 0])  # topmost light (light is below)
            y_int[b] = 0.5 * (yH + yL)

        xc = 0.5 * (bins[:-1] + bins[1:])
        ok = np.isfinite(y_int)
        if np.count_nonzero(ok) < max(8, int(0.2 * nbins)):
            return np.nan, np.nan, float(np.count_nonzero(ok)) / float(nbins)

        xk = xc[ok]
        yk = y_int[ok]
        k = 2.0 * np.pi * float(self.rti_mode) / float(Lx)
        A = np.stack([np.ones_like(xk), np.cos(k * xk), np.sin(k * xk)], axis=1)
        coef, *_ = np.linalg.lstsq(A, yk, rcond=None)
        y_mean = float(coef[0])
        a = float(coef[1])
        b = float(coef[2])
        eta = float(np.sqrt(a * a + b * b))
        return eta, y_mean, float(np.count_nonzero(ok)) / float(nbins)

    def measure_spike_tip(self, nbins=256):
        """Return (x_tip, y_tip, frac_valid) for the heavy-fluid downward spike."""
        n = self._active_n()
        xp = self.xp.to_numpy()[:n]
        mat = self.mat.to_numpy().astype(np.int32)[:n]
        x = np.mod(xp[:, 0], float(Lx))
        y = xp[:, 1]

        bins = np.linspace(0.0, float(Lx), int(nbins) + 1)
        bid = np.clip(np.digitize(x, bins) - 1, 0, int(nbins) - 1)

        yHmin = np.full(int(nbins), np.nan, dtype=np.float64)
        for b in range(int(nbins)):
            m = (bid == b)
            if not np.any(m):
                continue
            yb = y[m]
            mb = mat[m]
            if np.any(mb == 1):
                yHmin[b] = np.min(yb[mb == 1])

        xc = 0.5 * (bins[:-1] + bins[1:])
        ok = np.isfinite(yHmin)
        if np.count_nonzero(ok) < max(8, int(0.2 * nbins)):
            return np.nan, np.nan, float(np.count_nonzero(ok)) / float(nbins)

        i = int(np.nanargmin(yHmin))
        return float(xc[i]), float(yHmin[i]), float(np.count_nonzero(ok)) / float(nbins)

    def theory_sigma_incompressible(self):
        """Incompressible, inviscid, no-surface-tension single-mode RTI growth rate.

        sigma = sqrt(A * g * k), where k = 2pi*mode/Lx and A=(rhoH-rhoL)/(rhoH+rhoL).
        Here we use g = global g (accel along +y) and rhoH/rhoL from setup.
        """
        rhoH = float(self.rti_rho_H)
        rhoL = float(self.rti_rho_L)
        A = (rhoH - rhoL) / (rhoH + rhoL)
        k = 2.0 * np.pi * float(self.rti_mode) / float(Lx)
        gg = abs(float(self.rti_g))
        return float(np.sqrt(max(A * gg * k, 0.0)))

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

    @ti.kernel
    def clear_cell_np(self):
        for I in ti.grouped(self.cell_np):
            self.cell_np[I] = 0

    @ti.kernel
    def p2g_cell_count(self):
        inv_dx = ti.cast(self.inv_dx, ti.f32)
        ny = ti.static(self.ny)
        for p in range(self.np):
            if self.mp[p] <= 0.0:
                continue
            x = self.xp[p] * inv_dx
            ix = ti.cast(ti.floor(x[0]), ti.i32)
            iy = ti.cast(ti.floor(x[1]), ti.i32)
            ix = self.wrap_x(ix)
            iy = ti.min(ny - 1, ti.max(0, iy))
            ti.atomic_add(self.cell_np[ix, iy], 1)

    
    @ti.func
    def apic_weight_from_cell_np(self, x_nd: ti.template()) -> ti.f32:
        """Return APIC affine weight w in [0,1] based on local cell particle count.

        - w=0  => PIC-like (ignore Cp)
        - w=1  => full APIC
        Smoothstep between (low, high) thresholds of cell_np/(ppc^2).

        Note: if global affine_on is PIC (0), returns 0 regardless.
        """
        w = ti.cast(1.0, ti.f32)
        apic = self.affine_on[None]
        if apic == 0:
            w = ti.cast(0.0, ti.f32)

        soft = self.affine_soft_on[None]
        if apic != 0 and soft != 0:
            ny = ti.static(self.ny)
            ix = ti.cast(ti.floor(x_nd[0]), ti.i32)
            iy = ti.cast(ti.floor(x_nd[1]), ti.i32)
            ix = self.wrap_x(ix)
            iy = ti.min(ny - 1, ti.max(0, iy))

            np_cell = ti.cast(self.cell_np[ix, iy], ti.f32)
            np_ref = ti.cast(self.ppc * self.ppc, ti.f32)
            r = np_cell / (np_ref + 1e-6)

            lo = self.support_soft_low[None]
            hi = self.support_soft_high[None]
            t = (r - lo) / (hi - lo + 1e-6)
            t = ti.max(0.0, ti.min(1.0, t))
            # smoothstep
            w = t * t * (3.0 - 2.0 * t)
        return w

    @ti.func
    def use_cpdi_for_particle(self, x_nd: ti.template()) -> ti.i32:
        # x_nd is particle position in grid units (xp*inv_dx)
        if ti.static(self.transfer_mode == 0):
            return 0
        elif ti.static(self.transfer_mode == 1):
            return 1
        else:
            ny = ti.static(self.ny)
            ix = ti.cast(ti.floor(x_nd[0]), ti.i32)
            iy = ti.cast(ti.floor(x_nd[1]), ti.i32)
            ix = self.wrap_x(ix)
            iy = ti.min(ny - 1, ti.max(0, iy))
            nP = self.cell_np[ix, iy]
            thr = ti.cast(self.cpdi_kk, ti.f32) * ti.cast(self.ppc * 2, ti.f32)
            return ti.cast(ti.cast(nP, ti.f32) < thr, ti.i32)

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
    # y 方向镜像边界（ghost reflection）
    # - 返回 (iy_ref, sy)
    #   iy_ref: 映射到 [0, gy-1] 的合法索引
    #   sy: 反射奇偶（用于向量/动量/力的 y 分量翻转；标量场不需要）
    #
    # 约定：
    #   - 标量（gm, gn）: 镜像后直接累加
    #   - 向量（gv, gmv, gf）: 若发生 y 方向反射，则 y 分量乘 sy（= -1）
    #
    @ti.func
    def reflect_y(self, iy: ti.i32):
        j = iy
        sy = ti.cast(1.0, ti.f32)
        gy = ti.static(self.gy)
        # 支撑半径为 1 (3x3)，理论上最多越界 1~2 层；这里用固定次数保险处理
        for _ in ti.static(range(6)):
            if j < 0:
                j = -j
                sy = -sy
            if j >= gy:
                j = 2 * (gy - 1) - j
                sy = -sy
        return j, sy


    # ---------------------------
    # P2G：质量 + 动量（APIC）
    # ---------------------------
    @ti.kernel
    def p2g_mass_mom(self):
        inv_dx = ti.cast(self.inv_dx, ti.f32)
        h = ti.cast(0.5, ti.f32) / ti.cast(self.ppc, ti.f32)
        for p in range(self.np):
            mp = self.mp[p]
            if mp <= 0.0:
                continue
            x_nd = self.xp[p] * inv_dx
            use_cpdi = self.use_cpdi_for_particle(x_nd)
            vp = self.vp[p]
            Cp = self.Cp[p]
            apic = self.affine_on[None]
            if use_cpdi == 0:
                base = ti.cast(ti.floor(x_nd - 0.5), ti.i32)
                fx = x_nd - ti.cast(base, ti.f32)
                wx = w_quadratic(fx[0])
                wy = w_quadratic(fx[1])
                for i, j in ti.static(ti.ndrange(3, 3)):
                    w = wx[i] * wy[j]
                    iy_ref, sy = self.reflect_y(base[1] + j)
                    node = ti.Vector([self.wrap_x(base[0] + i), iy_ref])
                    dpos = (ti.Vector([ti.cast(i, ti.f32), ti.cast(j, ti.f32)]) - fx) / inv_dx
                    dpos = ti.Vector([dpos.x, dpos.y * sy])
                    # APIC uses affine term; PIC ignores Cp
                    w_apic = ti.max(0.0, ti.min(1.0, self.w_apic_p[p]))
                    v_aff = vp + (w_apic * Cp) @ dpos
                    v_aff = ti.Vector([v_aff.x, v_aff.y * sy])
                    self.gm[node] += w * mp
                    self.gmv[node] += w * mp * v_aff
            else:
                for cx, cy in ti.static(ti.ndrange(2, 2)):
                    sx = (ti.cast(cx, ti.f32) * 2.0 - 1.0) * h
                    syc = (ti.cast(cy, ti.f32) * 2.0 - 1.0) * h
                    x_c = x_nd + ti.Vector([sx, syc])
                    base = ti.cast(ti.floor(x_c - 0.5), ti.i32)
                    fx = x_c - ti.cast(base, ti.f32)
                    wx = w_quadratic(fx[0])
                    wy = w_quadratic(fx[1])
                    for i, j in ti.static(ti.ndrange(3, 3)):
                        w = wx[i] * wy[j] * 0.25
                        iy_ref, sy = self.reflect_y(base[1] + j)
                        node = ti.Vector([self.wrap_x(base[0] + i), iy_ref])
                        dpos = (ti.Vector([ti.cast(i, ti.f32), ti.cast(j, ti.f32)]) - fx) / inv_dx
                        dpos = ti.Vector([dpos.x, dpos.y * sy])
                        # APIC uses affine term; PIC ignores Cp
                        w_apic = ti.max(0.0, ti.min(1.0, self.w_apic_p[p]))
                        v_aff = vp + (w_apic * Cp) @ dpos
                        v_aff = ti.Vector([v_aff.x, v_aff.y * sy])
                        self.gm[node] += w * mp
                        self.gmv[node] += w * mp * v_aff

    # ---------------------------
    # P2G：粒子数密度（number density），用于 particle shifting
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
            self.gv[i, self.gy - 1].y = 0.0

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
        h = ti.cast(0.5, ti.f32) / ti.cast(self.ppc, ti.f32)

        for p in range(self.np):
            if self.mp[p] <= 0.0:
                continue

            Vp_safe = ti.max(self.Vp[p], rho_eps)
            rho = self.mp[p] / Vp_safe
            rho = ti.max(rho, rho_eps)
            self.rho[p] = rho

            e_safe = ti.max(self.e[p], e_eps)
            p_gas = (ti.cast(gamma, ti.f32) - 1.0) * rho * e_safe
            p_gas = ti.max(p_gas, e_eps)

            c = ti.sqrt(ti.cast(gamma, ti.f32) * p_gas / rho)

            x_nd = self.xp[p] * inv_dx
            use_cpdi = self.use_cpdi_for_particle(x_nd)

            grad_v = ti.Matrix.zero(ti.f32, 2, 2)

            if use_cpdi == 0:
                base = ti.cast(ti.floor(x_nd - 0.5), ti.i32)
                fx = x_nd - ti.cast(base, ti.f32)

                wx = w_quadratic(fx[0])
                wy = w_quadratic(fx[1])
                dwx = dw_quadratic(fx[0]) * inv_dx
                dwy = dw_quadratic(fx[1]) * inv_dx

                for i, j in ti.static(ti.ndrange(3, 3)):
                    iy_ref, sy = self.reflect_y(base[1] + j)
                    node = ti.Vector([self.wrap_x(base[0] + i), iy_ref])

                    wgx = dwx[i] * wy[j]
                    wgy = wx[i] * dwy[j]
                    gradN = ti.Vector([wgx, wgy * sy])

                    vI = self.gv[node]
                    vI = ti.Vector([vI.x, vI.y * sy])
                    grad_v += outer2(vI, gradN)
            else:
                for cx, cy in ti.static(ti.ndrange(2, 2)):
                    sx = (ti.cast(cx, ti.f32) * 2.0 - 1.0) * h
                    syc = (ti.cast(cy, ti.f32) * 2.0 - 1.0) * h
                    x_c = x_nd + ti.Vector([sx, syc])

                    base = ti.cast(ti.floor(x_c - 0.5), ti.i32)
                    fx = x_c - ti.cast(base, ti.f32)

                    wx = w_quadratic(fx[0])
                    wy = w_quadratic(fx[1])
                    dwx = dw_quadratic(fx[0]) * inv_dx
                    dwy = dw_quadratic(fx[1]) * inv_dx

                    for i, j in ti.static(ti.ndrange(3, 3)):
                        iy_ref, sy = self.reflect_y(base[1] + j)
                        node = ti.Vector([self.wrap_x(base[0] + i), iy_ref])

                        wgx = dwx[i] * wy[j]
                        wgy = wx[i] * dwy[j]
                        gradN = ti.Vector([wgx, wgy * sy])

                        vI = self.gv[node]
                        vI = ti.Vector([vI.x, vI.y * sy])
                        grad_v += 0.25 * outer2(vI, gradN)

            div_v = grad_v[0, 0] + grad_v[1, 1]
            div_v = ti.max(ti.min(div_v, 10.0), -10.0)
            div_hat = ti.min(div_v, 0.0)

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

                self.psi0_p[p] = psi0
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
                else:
                    q_tensor = mu_av * ((1.0 - psi0) * div_hat * I2 + psi0 * grad_v)

            sigma = -ti.max(p_gas, 0.0) * I2 + q_tensor
            Vp_f = ti.max(self.Vp[p], rho_eps)

            if use_cpdi == 0:
                base = ti.cast(ti.floor(x_nd - 0.5), ti.i32)
                fx = x_nd - ti.cast(base, ti.f32)
                wx = w_quadratic(fx[0])
                wy = w_quadratic(fx[1])
                dwx = dw_quadratic(fx[0]) * inv_dx
                dwy = dw_quadratic(fx[1]) * inv_dx

                for i, j in ti.static(ti.ndrange(3, 3)):
                    iy_ref, sy = self.reflect_y(base[1] + j)
                    node = ti.Vector([self.wrap_x(base[0] + i), iy_ref])

                    wgx = dwx[i] * wy[j]
                    wgy = wx[i] * dwy[j]
                    gradN = ti.Vector([wgx, wgy * sy])

                    fint = -Vp_f * (sigma @ gradN)
                    fint = ti.Vector([fint.x, fint.y * sy])
                    self.gf[node] += fint
            else:
                for cx, cy in ti.static(ti.ndrange(2, 2)):
                    sx = (ti.cast(cx, ti.f32) * 2.0 - 1.0) * h
                    syc = (ti.cast(cy, ti.f32) * 2.0 - 1.0) * h
                    x_c = x_nd + ti.Vector([sx, syc])

                    base = ti.cast(ti.floor(x_c - 0.5), ti.i32)
                    fx = x_c - ti.cast(base, ti.f32)
                    wx = w_quadratic(fx[0])
                    wy = w_quadratic(fx[1])
                    dwx = dw_quadratic(fx[0]) * inv_dx
                    dwy = dw_quadratic(fx[1]) * inv_dx

                    for i, j in ti.static(ti.ndrange(3, 3)):
                        iy_ref, sy = self.reflect_y(base[1] + j)
                        node = ti.Vector([self.wrap_x(base[0] + i), iy_ref])

                        wgx = dwx[i] * wy[j]
                        wgy = wx[i] * dwy[j]
                        gradN = ti.Vector([wgx, wgy * sy])

                        fint = -Vp_f * (sigma @ gradN) * 0.25
                        fint = ti.Vector([fint.x, fint.y * sy])
                        self.gf[node] += fint

        for I in ti.grouped(self.gm):
            self.gf[I].y += self.gm[I] * (-ti.cast(g, ti.f32))

    # ---------------------------
    # 网格动量更新
    # ---------------------------
    @ti.kernel
    def grid_update(self, dt: ti.f32):
        m_eps = ti.cast(1e-8, ti.f32)
        huge = ti.cast(1e20, ti.f32)  # 降低阈值
        dx = ti.cast(self.dx, ti.f32)
        
        # dv 限幅（量纲正确：~k*dx/dt）
        dv_clip_k = ti.cast(self.dv_clip_k, ti.f32)

        for I in ti.grouped(self.gm):
            m = self.gm[I]
            if m > m_eps:
                f = self.gf[I]
                # 先检查力是否合理
                f_norm = ti.sqrt(f[0]*f[0] + f[1]*f[1] + 1e-30)
                if f_norm > huge:
                    f = ti.Vector([0.0, 0.0])
                
                dv = dt * f / m

                # NaN/Inf 清理
                ok0 = (dv[0] == dv[0])
                ok1 = (dv[1] == dv[1])
                too_big = (ti.abs(dv[0]) > huge) or (ti.abs(dv[1]) > huge)
                if (not ok0) or (not ok1) or too_big:
                    dv = ti.Vector([0.0, 0.0])
                else:
                    # dv 按模长限幅（量纲正确：~k*dx/dt）
                    dv_clip = dv_clip_k * dx / ti.max(dt, 1e-8)
                    dvn = ti.sqrt(dv.dot(dv) + 1e-30)
                    if dvn > dv_clip and dvn > 1e-20:
                        dv = dv * (dv_clip / dvn)

                self.gv[I] += dv
            else:
                self.gv[I] = ti.Vector([0.0, 0.0])
            # y 边界（滑移墙）：只在本节点属于上下边界时清零法向速度
            if I[1] == 0 or I[1] == self.gy - 1:
                self.gv[I].y = 0.0


    # ---------------------------
    # G2P：APIC-FLIP + 体积 + 能量
    # ---------------------------
    @ti.kernel
    def g2p_and_update(self, dt: ti.f32):
        inv_dx = ti.cast(self.inv_dx, ti.f32)
        dx = ti.cast(self.dx, ti.f32)
        I2 = ti.Matrix.identity(ti.f32, 2)
        alpha_const = ti.cast(self.flip_alpha, ti.f32)
        h = ti.cast(0.5, ti.f32) / ti.cast(self.ppc, ti.f32)
        apic = self.affine_on[None]

        for p in range(self.np):
            if self.mp[p] <= 0.0:
                continue

            x_nd = self.xp[p] * inv_dx
            use_cpdi = self.use_cpdi_for_particle(x_nd)

            # center weights (used for Cp-gating + density relax sampling)
            base_c = ti.cast(ti.floor(x_nd - 0.5), ti.i32)
            fx_c = x_nd - ti.cast(base_c, ti.f32)

            wx_c = w_quadratic(fx_c[0])
            wy_c = w_quadratic(fx_c[1])
            dwx_c = dw_quadratic(fx_c[0]) * inv_dx
            dwy_c = dw_quadratic(fx_c[1]) * inv_dx

            v_pic = ti.Vector([0.0, 0.0])
            dv_flip = ti.Vector([0.0, 0.0])
            C_new = ti.Matrix.zero(ti.f32, 2, 2)
            grad_v = ti.Matrix.zero(ti.f32, 2, 2)

            if use_cpdi == 0:
                for i, j in ti.static(ti.ndrange(3, 3)):
                    iy_ref, sy = self.reflect_y(base_c[1] + j)
                    node = ti.Vector([self.wrap_x(base_c[0] + i), iy_ref])

                    w = wx_c[i] * wy_c[j]
                    v_new = self.gv[node]
                    v_old = self.gv_old[node]
                    v_new = ti.Vector([v_new.x, v_new.y * sy])
                    v_old = ti.Vector([v_old.x, v_old.y * sy])

                    v_pic += w * v_new
                    dv_flip += w * (v_new - v_old)

                    wgx = dwx_c[i] * wy_c[j]
                    wgy = wx_c[i] * dwy_c[j]
                    gradN = ti.Vector([wgx, wgy * sy])
                    grad_v += outer2(v_new, gradN)

                    dC = ti.Vector([
                        ti.cast(i, ti.f32) - fx_c[0],
                        (ti.cast(j, ti.f32) - fx_c[1]) * sy,
                    ])
                    if apic == 1:
                        C_new += 4.0 * inv_dx * w * outer2(v_new, dC)
            else:
                # CPDI-lite: 4-corner averaging
                for cx, cy in ti.static(ti.ndrange(2, 2)):
                    sx = (ti.cast(cx, ti.f32) * 2.0 - 1.0) * h
                    syc = (ti.cast(cy, ti.f32) * 2.0 - 1.0) * h
                    x_c = x_nd + ti.Vector([sx, syc])

                    base = ti.cast(ti.floor(x_c - 0.5), ti.i32)
                    fx = x_c - ti.cast(base, ti.f32)

                    wx = w_quadratic(fx[0])
                    wy = w_quadratic(fx[1])
                    dwx = dw_quadratic(fx[0]) * inv_dx
                    dwy = dw_quadratic(fx[1]) * inv_dx

                    for i, j in ti.static(ti.ndrange(3, 3)):
                        iy_ref, sy = self.reflect_y(base[1] + j)
                        node = ti.Vector([self.wrap_x(base[0] + i), iy_ref])

                        w = wx[i] * wy[j] * 0.25
                        v_new = self.gv[node]
                        v_old = self.gv_old[node]
                        v_new = ti.Vector([v_new.x, v_new.y * sy])
                        v_old = ti.Vector([v_old.x, v_old.y * sy])

                        v_pic += w * v_new
                        dv_flip += w * (v_new - v_old)

                        wgx = dwx[i] * wy[j]
                        wgy = wx[i] * dwy[j]
                        gradN = ti.Vector([wgx, wgy * sy])
                        grad_v += outer2(v_new, gradN) * 0.25

                        dC = ti.Vector([
                            ti.cast(i, ti.f32) - fx[0],
                            (ti.cast(j, ti.f32) - fx[1]) * sy,
                        ])
                        if apic == 1:
                            C_new += 4.0 * inv_dx * w * outer2(v_new, dC)
            # velocity divergence (for volume update + AV)
            div_v = grad_v[0, 0] + grad_v[1, 1]
            div_v = ti.max(ti.min(div_v, 10.0), -10.0)
            # vorticity (2D curl): omega = dv_y/dx - dv_x/dy
            self.omega_p[p] = grad_v[1, 0] - grad_v[0, 1]
            div_hat = ti.min(div_v, 0.0)
            if ti.static(self.affine_softswitch):

                # --- A 指标(体积变化强度，原始值)：A_raw = |div(v)| * dt
                # 用于画图时不做 0-1 映射（保留真实量纲尺度）。
                A_raw = ti.abs(div_v) * dt
                self.A_raw_p[p] = A_raw
                ti.atomic_max(self.A_raw_max[None], A_raw)
                ti.atomic_max(self.omega_max[None], ti.abs(self.omega_p[p]))

                # --- 乘积前先把两个指标各自映射到 [0,1] ---
                # 注意：这里先不做归一化/softswitch。我们需要整步的 max(A_raw)，
                # 否则在同一个 for p 循环里“边更新 max 边归一化”会导致结果依赖遍历顺序。
                # 权重会在 kernel 结束后由 update_softswitch_weights() 统一计算。
                self.w_apic_p[p] = 1.0
            else:
                self.w_apic_p[p] = 1.0
                # 仍然记录原始 A_raw 方便检查/画图
                self.A_raw_p[p] = ti.abs(div_v) * dt
                ti.atomic_max(self.omega_max[None], ti.abs(self.omega_p[p]))
            # --- APIC stability: clip Cp and damp near y-walls ---
            rho_loc = ti.max(self.rho[p], 1e-6)
            e_loc = ti.max(self.e[p], 1e-8)
            p_loc = (ti.cast(gamma, ti.f32) - 1.0) * rho_loc * e_loc
            p_loc = ti.max(p_loc, 1e-12)
            c_loc = ti.sqrt(ti.cast(gamma, ti.f32) * p_loc / rho_loc)
            Cp_cap = ti.cast(self.Cp_clip_k, ti.f32) * (ti.sqrt(v_pic.dot(v_pic) + 1e-30) + c_loc) / dx
            Cp_norm = ti.sqrt(
                C_new[0, 0] * C_new[0, 0]
                + C_new[0, 1] * C_new[0, 1]
                + C_new[1, 0] * C_new[1, 0]
                + C_new[1, 1] * C_new[1, 1]
                + 1e-30
            )
            Cp_ratio = Cp_norm / (Cp_cap + 1e-6)

            # --- risk gate: suppress Cp where (Cp_ratio is high) AND (support is ill-conditioned / under-resolved) ---
            if ti.static(self.Cp_risk_gate):
                # np_ratio in [0, ~1+]  (reference is ppc^2)
                np_ratio = n_p / ti.cast(self.Cp_np_ref, ti.f32)
                np_ratio = ti.max(0.0, np_ratio)

                # kappa = lambda_max / lambda_min of support moment matrix M
                a = M[0, 0] + 1e-12
                b = M[0, 1]
                c = M[1, 1] + 1e-12
                tr = a + c
                disc = ti.sqrt((a - c) * (a - c) + 4.0 * b * b)
                lam_max = 0.5 * (tr + disc)
                lam_min = 0.5 * (tr - disc)
                kappa = lam_max / (lam_min + 1e-12)

                # smoothstep helper (inline)
                # Cp_ratio gate
                cpr_lo = ti.cast(self.cpr_lo, ti.f32)
                cpr_hi = ti.cast(self.cpr_hi, ti.f32)
                tt = (Cp_ratio - cpr_lo) / (cpr_hi - cpr_lo + 1e-6)
                tt = ti.max(0.0, ti.min(1.0, tt))
                gC = tt * tt * (3.0 - 2.0 * tt)

                # kappa gate (bad if large)
                k_lo = ti.cast(self.kappa_lo, ti.f32)
                k_hi = ti.cast(self.kappa_hi, ti.f32)
                tk = (kappa - k_lo) / (k_hi - k_lo + 1e-6)
                tk = ti.max(0.0, ti.min(1.0, tk))
                gK = tk * tk * (3.0 - 2.0 * tk)

                # np gate (bad if small)
                np_lo = ti.cast(self.np_lo, ti.f32)
                np_hi = ti.cast(self.np_hi, ti.f32)
                tn = (np_ratio - np_lo) / (np_hi - np_lo + 1e-6)
                tn = ti.max(0.0, ti.min(1.0, tn))
                np_good = tn * tn * (3.0 - 2.0 * tn)
                gN = 1.0 - np_good  # badness

                support_bad = ti.max(gK, gN)
                risk = gC * support_bad
                C_new = C_new * (1.0 - risk)

                # update norm after suppression
                Cp_norm = ti.sqrt(
                    C_new[0, 0] * C_new[0, 0]
                    + C_new[0, 1] * C_new[0, 1]
                    + C_new[1, 0] * C_new[1, 0]
                    + C_new[1, 1] * C_new[1, 1]
                    + 1e-30
                )

            # final cap (safety)
            if Cp_norm > Cp_cap:
                C_new = C_new * (Cp_cap / Cp_norm)

            y_p = self.xp[p].y
            if y_p < 1.25 * dx or y_p > ti.cast(Ly, ti.f32) - 1.25 * dx:
                C_new = 0.0 * C_new
            # --- constant FLIP/PIC blend (no adaptive viscosity) ---
            v_flip = self.vp[p] + dv_flip
            v_new_p = (1.0 - alpha_const) * v_pic + alpha_const * v_flip

            # --- stability clamps (keep your original logic) ---
            v_mag = ti.sqrt(v_new_p[0]*v_new_p[0] + v_new_p[1]*v_new_p[1] + 1e-30)
            v_old_mag = ti.sqrt(self.vp[p][0]*self.vp[p][0] + self.vp[p][1]*self.vp[p][1] + 1e-30)

            max_growth = 3.0
            if v_mag > max_growth * v_old_mag + 1e-6:
                v_new_p = v_new_p * (max_growth * v_old_mag / ti.max(v_mag, 1e-20))

            v_mag = ti.sqrt(v_new_p[0]*v_new_p[0] + v_new_p[1]*v_new_p[1] + 1e-30)

            max_v_grid = 2.0 * dx / ti.max(dt, 1e-8)
            max_v_mach = ti.cast(self.mach_cap, ti.f32) * c_loc
            v_cap = ti.min(max_v_grid, max_v_mach)
            if v_mag > v_cap:
                v_new_p = v_new_p * (v_cap / ti.max(v_mag, 1e-20))

            if v_new_p[0] != v_new_p[0] or v_new_p[1] != v_new_p[1]:
                v_new_p = self.vp[p]

            self.vp[p] = v_new_p
            self.xp[p] += dt * v_new_p

            # periodic x, reflective y
            if self.xp[p].x < 0.0:
                self.xp[p].x += ti.cast(Lx, ti.f32)
            if self.xp[p].x >= ti.cast(Lx, ti.f32):
                self.xp[p].x -= ti.cast(Lx, ti.f32)

            ymin = ti.cast(1e-6, ti.f32)
            ymax = ti.cast(Ly, ti.f32) - ymin
            if self.xp[p].y < ymin:
                self.xp[p].y = 2.0 * ymin - self.xp[p].y
                self.vp[p].y = 0.0
            if self.xp[p].y > ymax:
                self.xp[p].y = 2.0 * ymax - self.xp[p].y
                self.vp[p].y = 0.0

            w_apic = ti.max(0.0, ti.min(1.0, self.w_apic_p[p]))

            self.Cp[p] = C_new * w_apic
            # --- volume + density correction (unchanged, but use center weights) ---
            vol_fac_min = ti.cast(self.vol_fac_min, ti.f32)
            vol_fac_max = ti.cast(self.vol_fac_max, ti.f32)

            div_v_clipped = ti.max(ti.min(div_v, 5.0), -5.0)
            s = div_v_clipped * dt
            s = ti.max(ti.min(s, 2.0), -2.0)
            fac = ti.exp(s)
            fac = ti.min(ti.max(fac, vol_fac_min), vol_fac_max)

            Vnew = ti.max(self.Vp[p] * fac, 1e-10)

            rho_from_V = ti.min(self.mp[p] / Vnew, ti.cast(self.rho_cap, ti.f32))

                        # --- volume -> density (no grid-blend relax) ---
            rho_corr = ti.max(rho_from_V, ti.cast(1e-6, ti.f32))
            rho_corr = ti.min(rho_corr, ti.cast(self.rho_cap, ti.f32))
            self.Vp[p] = self.mp[p] / rho_corr
            self.rho[p] = rho_corr
            rho = rho_corr

            # --- energy update (keep your original) ---
            e_safe = ti.max(self.e[p], 1e-8)
            p_gas = (ti.cast(gamma, ti.f32) - 1.0) * rho * e_safe
            p_gas = ti.max(p_gas, 1e-12)

            c = ti.sqrt(ti.cast(gamma, ti.f32) * p_gas / ti.max(rho, 1e-8))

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

            power = ti.max(ti.min(power, 100.0), -100.0)
            de = (power / ti.max(rho, 1e-8)) * dt
            de = ti.max(ti.min(de, 10.0), -10.0)

            self.e[p] += de
            self.e[p] = ti.max(self.e[p], 1e-8)




    # ---------------------------
    # 粒子平移（particle shifting）：抑制粒子团聚/空洞
    # - 使用 number density 网格 gn，并沿 -∇gn 方向做小位移
    # - 位移量严格限制在 O(dx) 的小比例，避免过度“抹平”

    @ti.kernel
    def update_softswitch_weights(self):
        # 用整步的 max(A_raw) 做归一化：A01 = A_raw / max(A_raw)
        maxA = ti.cast(self.A_raw_max[None], ti.f32)
        maxW = ti.cast(self.omega_max[None], ti.f32)
        lo = ti.cast(self.affine_soft_low[None], ti.f32)
        hi = ti.cast(self.affine_soft_high[None], ti.f32)
        o_lo = ti.cast(self.omega_soft_low[None], ti.f32)
        o_hi = ti.cast(self.omega_soft_high[None], ti.f32)
        inv_dx = ti.cast(self.inv_dx, ti.f32)

        for p in range(self.np):
            # A 指标（原始量纲）：A_raw = |div(v)| * dt（已在 g2p_and_update 里写到 A_raw_p）
            A_raw = ti.cast(self.A_raw_p[p], ti.f32)
            A01 = A_raw / (maxA + 1e-12)
            A01 = ti.max(0.0, ti.min(1.0, A01))
            self.A01_p[p] = A01
            A02 = ti.abs(self.omega_p[p]) / (maxW + 1e-12)
            A02 = ti.max(0.0, ti.min(1.0, A02))
            A02 = ti.sqrt(A02)
            self.A02_p[p] = A02

            # smoothstep 映射到 wA∈[0,1]
            tA = (A01 - lo) / (hi - lo + 1e-12)
            tA = ti.max(0.0, ti.min(1.0, tA))
            s = tA * tA * (3.0 - 2.0 * tA)  # smoothstep

            # A 小(体积变化弱)->APIC(1), A 大(体积变化强)->PIC(0)
            wA = 1.0 - s

            # 支撑映射：wSup 已经是 smoothstep(cell_np/(ppc^2)) ∈ [0,1]
            x_nd = self.xp[p] * inv_dx
            wSup = self.apic_weight_from_cell_np(x_nd)

            # 两个指标相乘后再开根，避免权重过小
            # omega gate (A02): high vorticity -> keep APIC
            tW = (A02 - o_lo) / (o_hi - o_lo + 1e-12)
            tW = ti.max(0.0, ti.min(1.0, tW))
            wOmega = tW * tW * (3.0 - 2.0 * tW)

            w_prod = wA * wSup * wOmega
            
            #self.w_apic_p[p] = ti.max(w_prod, 0.0)
            self.w_apic_p[p] = ti.pow(ti.max(w_prod, 0.0), 1.0 / 3.0)

    def suggest_dt_cfl(self):
        """CFL time step suggestion with NaN/Inf guards.

        Notes:
        - We ignore extremely low-density / invalid particles for vmax estimation.
        - We add a small safety factor because we also do particle shifting
          (a non-advective positional regularization) and explicit stress work.
        """
        n = self._active_n()
        v = self.vp.to_numpy()[:n]
        rho = self.rho.to_numpy()[:n]
        e = self.e.to_numpy()[:n]

        # mask invalid
        mask = np.isfinite(rho) & np.isfinite(e)
        mask &= np.isfinite(v).all(axis=1)
        # ignore near-vacuum (helps avoid dt collapsing or going NaN due to voids)
        # Use half of the minimum initial density as a heuristic floor.
        try:
            rho0_min = float(self.rho0.to_numpy()[:n].min())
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

        safety = 0.65 if self.ppc >= 8 else 0.7  # extra safety for explicit coupling + shifting
        return float(safety * self.cfl * self.dx / (vmax + 1e-12))

    @ti.kernel
    def sync_periodic_x(self):
        """(deprecated) x 方向周期不再使用重复列，因此无需同步。"""
        pass

    # ---------------------------
    # split & merge（守恒重采样）：减少空洞/团聚，同时严格控制粒子总数（净变化为 0）
    # - 思路：在过密 cell 内 merge 产生空闲槽位，然后在过稀 cell 内 split 填充这些槽位
    # - 守恒：每次 merge/split 都保持质量、动量、总内能（m*e）守恒（浮点舍入误差除外）
    # - 界面保持：只在同一材料内部 merge；若 cell 同时含两种材料，merge 会更严格（或跳过）
    def _resample_cell_ids_numpy(self, xp: np.ndarray) -> np.ndarray:
        """Map particle positions to cell ids consistent with kernels (uses dx for BOTH x and y)."""
        ix = np.floor(xp[:, 0] / float(self.dx)).astype(np.int32)
        iy = np.floor(xp[:, 1] / float(self.dx)).astype(np.int32)
        ix %= int(self.nx)  # periodic in x
        iy = np.clip(iy, 0, int(self.ny) - 1)  # clamp in y for cell count
        return ix + int(self.nx) * iy

    def _resample_neighbor_majority(self, cell: int, counts: np.ndarray, r_max: int) -> tuple:
        """Return (mat_id, dominant_frac, total_neighbors) from neighbor cells."""
        nx, ny = int(self.nx), int(self.ny)
        cx, cy = cell % nx, cell // nx
        for r in range(1, max(1, int(r_max)) + 1):
            s0 = 0
            s1 = 0
            # square ring
            for dy in range(-r, r + 1):
                jy = cy + dy
                if jy < 0 or jy >= ny:
                    continue
                for dx in range(-r, r + 1):
                    if abs(dx) != r and abs(dy) != r:
                        continue
                    ix = (cx + dx) % nx
                    c = ix + nx * jy
                    s0 += int(counts[c, 0])
                    s1 += int(counts[c, 1])
            tot = s0 + s1
            if tot > 0:
                if s0 >= s1:
                    return 0, float(s0) / float(tot), tot
                else:
                    return 1, float(s1) / float(tot), tot
        return None, 0.0, 0

    def _resample_pair_order_periodic_x(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Return an order that pairs nearby particles, handling periodic x by circular-mean shift."""
        Lx_ = float(self.Lx)
        if len(x) == 0:
            return np.array([], dtype=np.int64)
        theta = (2.0 * np.pi * x) / max(Lx_, 1e-12)
        c = np.mean(np.exp(1j * theta))
        # if c is ~0, fall back
        if abs(c) < 1e-8:
            x_shift = x
        else:
            mean_angle = np.angle(c)
            shift = (mean_angle * Lx_) / (2.0 * np.pi)
            x_shift = (x - shift) % Lx_
        return np.lexsort((y, x_shift))

    def resample_split_then_merge(self, verbose: bool = False):
        """Resampling strategy: split-first (grow particles) then merge-later (trim clumps).

        User-requested behavior:
        - Do NOT pre-merge to "create free slots".
        - Only do SPLIT while total active particles <= 1.30*np0 (capacity must allow it).
        - Once active particles exceed +30%, do MERGE in high-density regions to reduce clumps
          and bring particle count back down (with hysteresis).

        Conservation:
        - Each split conserves mass, momentum and total internal energy (m*e) by construction.
        - Each merge conserves mass, momentum and total internal energy (m*e) by construction.
        """
        if not self.resample_enable:
            return

        # thresholds (hysteresis to avoid oscillation)
        overfill_hi = 2.5
        overfill_lo = 1.5

        # Pull device arrays to host
        xp = self.xp.to_numpy()
        vp = self.vp.to_numpy()
        Cp = self.Cp.to_numpy()
        mp = self.mp.to_numpy()
        Vp = self.Vp.to_numpy()
        e = self.e.to_numpy()
        rho = self.rho.to_numpy()
        rho0 = self.rho0.to_numpy()
        mat = self.mat.to_numpy().astype(np.int32)

        n_cells = int(self.nx) * int(self.ny)
        target = int(self.ppc) * int(self.ppc)
        hole_target = max(4, int(round(target * float(self.resample_hole_frac))))
        hole_target = min(hole_target, target)

        # merge trigger/keep
        merge_trigger = max(hole_target + 2, int(round(target * float(self.resample_merge_frac))))
        merge_keep = max(4, int(round(1.5 * target)))  # keep at least ~target (avoid over-merge)

        max_new = max(8, int(float(self.resample_max_new_frac) * float(self.np0)))
        r_max = max(1, int(self.resample_radius))
        jitter = float(self.resample_jitter) * float(self.dx)

        active = mp > 0.0
        n_active = int(np.count_nonzero(active))
        if n_active == 0:
            return

        # if we've grown too much already -> merge-only; else -> split-only
        do_merge = (n_active > int(round(overfill_hi * float(self.np0))))

        rng = np.random.default_rng(int(self.step) * 1337 + 2025)

        def _push_back():
            n_active_new = int(np.count_nonzero(mp > 0.0))
            self.xp.from_numpy(xp.astype(np.float32))
            self.vp.from_numpy(vp.astype(np.float32))
            self.Cp.from_numpy(Cp.astype(np.float32))
            self.mp.from_numpy(mp.astype(np.float32))
            self.Vp.from_numpy(Vp.astype(np.float32))
            self.e.from_numpy(e.astype(np.float32))
            self.rho.from_numpy(rho.astype(np.float32))
            self.rho0.from_numpy(rho0.astype(np.float32))
            self.mat.from_numpy(mat.astype(np.int32))
            self.n_active[None] = int(n_active_new)
            return n_active_new

        def _try_merge_pair(i_keep: int, i_kill: int) -> bool:
            nonlocal xp, vp, Cp, mp, Vp, e, rho, rho0, mat
            m1 = float(mp[i_keep]); m2 = float(mp[i_kill])
            if m1 <= 0.0 or m2 <= 0.0:
                return False
            if int(mat[i_keep]) != int(mat[i_kill]):
                return False

            # avoid merging very different states (shock/contact)
            r1 = float(rho[i_keep]); r2 = float(rho[i_kill])
            e1 = float(e[i_keep]);   e2 = float(e[i_kill])
            if r1 > 0 and r2 > 0 and abs(r1 - r2) / max(r1, r2) > 0.6:
                return False
            if e1 > 0 and e2 > 0 and abs(e1 - e2) / max(e1, e2) > 0.8:
                return False

            m = m1 + m2
            w1 = m1 / m
            w2 = m2 / m

            x1 = xp[i_keep].copy()
            x2 = xp[i_kill].copy()

            # periodic x-aware blending (minimum image)
            Lx_ = float(self.Lx)
            dx_ = x2[0] - x1[0]
            dx_wrap = ((dx_ + 0.5 * Lx_) % Lx_) - 0.5 * Lx_
            x2u = x1[0] + dx_wrap

            x_new = (w1 * x1 + w2 * np.array([x2u, x2[1]], dtype=np.float32)).astype(np.float32)
            x_new[0] = x_new[0] % Lx_

            v_new = (w1 * vp[i_keep] + w2 * vp[i_kill]).astype(np.float32)
            Cp_new = (w1 * Cp[i_keep] + w2 * Cp[i_kill]).astype(np.float32)

            V_new = float(Vp[i_keep] + Vp[i_kill])
            V_new = max(V_new, 1e-12)
            e_new = (m1 * e1 + m2 * e2) / m

            rho_new = m / V_new
            rho0_new = (w1 * float(rho0[i_keep]) + w2 * float(rho0[i_kill]))

            xp[i_keep] = x_new
            vp[i_keep] = v_new
            Cp[i_keep] = Cp_new
            mp[i_keep] = np.float32(m)
            Vp[i_keep] = np.float32(V_new)
            e[i_keep] = np.float32(max(e_new, 1e-8))
            rho[i_keep] = np.float32(min(max(rho_new, 1e-6), float(self.rho_cap)))
            rho0[i_keep] = np.float32(rho0_new)

            # kill
            mp[i_kill] = 0.0
            Vp[i_kill] = 0.0
            e[i_kill] = 0.0
            rho[i_kill] = 0.0
            rho0[i_kill] = 0.0
            vp[i_kill] = np.array([0.0, 0.0], dtype=np.float32)
            xp[i_kill] = np.array([0.0, 0.0], dtype=np.float32)
            Cp[i_kill] = np.zeros((2, 2), dtype=np.float32)
            return True

        def _place_in_cell(cell: int) -> np.ndarray:
            nx = int(self.nx)
            cx = cell % nx
            cy = cell // nx
            x = (cx + rng.random()) * float(self.dx)
            y = (cy + rng.random()) * float(self.dx)
            x = x % float(self.Lx)
            y = float(np.clip(y, 1e-6, float(self.Ly) - 1e-6))
            if jitter > 0.0:
                x = (x + rng.uniform(-jitter, jitter)) % float(self.Lx)
                y = float(np.clip(y + rng.uniform(-jitter, jitter), 1e-6, float(self.Ly) - 1e-6))
            return np.array([x, y], dtype=np.float32)

        def _split_one(donor: int, new_idx: int, cell: int, m0: int) -> bool:
            nonlocal xp, vp, Cp, mp, Vp, e, rho, rho0, mat
            if donor is None:
                return False
            if mp[donor] <= 0.0:
                return False
            if int(mat[donor]) != int(m0):
                return False

            m_old = float(mp[donor])
            V_old = float(Vp[donor])
            if m_old <= 0.0 or V_old <= 0.0:
                return False

            # split mass & volume equally (keeps density)
            mp[donor] = np.float32(0.5 * m_old)
            Vp[donor] = np.float32(0.5 * V_old)

            xp[new_idx] = _place_in_cell(cell)
            vp[new_idx] = vp[donor].copy()
            Cp[new_idx] = Cp[donor].copy()
            mp[new_idx] = np.float32(0.5 * m_old)
            Vp[new_idx] = np.float32(0.5 * V_old)
            e[new_idx] = e[donor]
            rho0[new_idx] = rho0[donor]
            mat[new_idx] = np.int32(m0)

            # update density for both (cap)
            rho_d = float(mp[donor]) / max(float(Vp[donor]), 1e-12)
            rho_n = float(mp[new_idx]) / max(float(Vp[new_idx]), 1e-12)
            rho[donor] = np.float32(min(max(rho_d, 1e-6), float(self.rho_cap)))
            rho[new_idx] = np.float32(min(max(rho_n, 1e-6), float(self.rho_cap)))
            return True

        # ---------------- split-only ----------------
        if not do_merge:
            active_idx = np.nonzero(active)[0]
            cell_id = self._resample_cell_ids_numpy(xp[active_idx])
            m_active = mat[active_idx]

            counts = np.zeros((n_cells, 2), dtype=np.int32)
            for k in (0, 1):
                mk = (m_active == k)
                if mk.any():
                    counts[:, k] = np.bincount(cell_id[mk], minlength=n_cells).astype(np.int32)
            total = counts[:, 0] + counts[:, 1]
            dom_mat = np.where(counts[:, 1] > counts[:, 0], 1, 0).astype(np.int32)
            dom_cnt = np.maximum(counts[:, 0], counts[:, 1]).astype(np.int32)
            dom_frac = dom_cnt / np.maximum(total, 1).astype(np.float32)

            if bool(self.resample_interface_protect):
                interface = (counts[:, 0] > 0) & (counts[:, 1] > 0) & (dom_frac < float(self.resample_interface_frac))
            else:
                interface = np.zeros(n_cells, dtype=bool)

            # groups (cell,mat)->particle indices (for donors)
            key = cell_id * 2 + m_active
            order = np.argsort(key, kind='mergesort')
            key_s = key[order]
            idx_s = active_idx[order]
            group_starts = np.flatnonzero(np.r_[True, key_s[1:] != key_s[:-1]])
            group_ends = np.r_[group_starts[1:], len(key_s)]
            groups = {}
            for s, e0 in zip(group_starts, group_ends):
                groups[int(key_s[s])] = idx_s[s:e0]

            # build hole requests
            holes = []
            under_cells = np.where((total > 0) & (~interface) & (dom_cnt < hole_target))[0]
            for c in under_cells:
                m0 = int(dom_mat[c])
                deficit = int(hole_target - counts[c, m0])
                if deficit > 0:
                    holes.append((int(c), m0, deficit))

            empty_cells = np.where(total == 0)[0]
            for c in empty_cells:
                m0, frac, _ = self._resample_neighbor_majority(int(c), counts, r_max=r_max)
                if m0 is None:
                    continue
                if bool(self.resample_interface_protect) and (frac < float(self.resample_interface_frac)):
                    continue
                holes.append((int(c), int(m0), int(hole_target)))

            holes.sort(key=lambda x: (-x[2], x[0]))
            free_idx = np.nonzero(mp <= 0.0)[0].tolist()
            if (not free_idx) or (not holes):
                return

            split_limit = min(len(free_idx), max_new)
            splits_done = 0
            local_counts = counts.copy()

            def _pick_donor(cell: int, m0: int):
                nx, ny = int(self.nx), int(self.ny)
                cx, cy = cell % nx, cell // nx
                for r in range(0, r_max + 1):
                    for dy in range(-r, r + 1):
                        jy = cy + dy
                        if jy < 0 or jy >= ny:
                            continue
                        for dx_ in range(-r, r + 1):
                            if r > 0 and (abs(dx_) != r and abs(dy) != r):
                                continue
                            ix = (cx + dx_) % nx
                            c = ix + nx * jy
                            if interface[c]:
                                continue
                            if local_counts[c, m0] > 0:
                                k = c * 2 + m0
                                arr = groups.get(k, None)
                                if arr is not None and len(arr) > 0:
                                    return int(arr[rng.integers(0, len(arr))])
                # fallback global
                all_keys = [k for k in groups.keys() if (k % 2) == m0]
                if not all_keys:
                    return None
                k = int(all_keys[rng.integers(0, len(all_keys))])
                arr = groups[k]
                return int(arr[rng.integers(0, len(arr))])

            for cell, m0, deficit in holes:
                if splits_done >= split_limit:
                    break
                if interface[cell]:
                    continue
                cur = int(local_counts[cell, m0])
                if cur >= hole_target:
                    continue
                need = min(int(deficit), hole_target - cur)
                for _ in range(need):
                    if splits_done >= split_limit or (not free_idx):
                        break
                    donor = _pick_donor(cell, m0)
                    new_i = free_idx.pop()
                    if _split_one(donor, new_i, cell, m0):
                        splits_done += 1
                        local_counts[cell, m0] += 1
                    else:
                        free_idx.append(new_i)

            n_active_new = _push_back()
            if verbose:
                print(f"[RESAMPLE split-only] step={self.step} splits={splits_done} n_active={n_active_new}")
            return

        # ---------------- merge-only ----------------
        active = mp > 0.0
        active_idx = np.nonzero(active)[0]
        cell_id = self._resample_cell_ids_numpy(xp[active_idx])
        m_active = mat[active_idx]

        counts = np.zeros((n_cells, 2), dtype=np.int32)
        for k in (0, 1):
            mk = (m_active == k)
            if mk.any():
                counts[:, k] = np.bincount(cell_id[mk], minlength=n_cells).astype(np.int32)
        total = counts[:, 0] + counts[:, 1]
        dom_frac = np.maximum(counts[:, 0], counts[:, 1]) / np.maximum(total, 1).astype(np.float32)
        if bool(self.resample_interface_protect):
            interface = (counts[:, 0] > 0) & (counts[:, 1] > 0) & (dom_frac < float(self.resample_interface_frac))
        else:
            interface = np.zeros(n_cells, dtype=bool)

        key = cell_id * 2 + m_active
        order = np.argsort(key, kind='mergesort')
        key_s = key[order]
        idx_s = active_idx[order]

        group_starts = np.flatnonzero(np.r_[True, key_s[1:] != key_s[:-1]])
        group_ends = np.r_[group_starts[1:], len(key_s)]

        groups = {}
        group_counts = {}
        for s, e0 in zip(group_starts, group_ends):
            k0 = int(key_s[s])
            groups[k0] = (int(s), int(e0))
            group_counts[k0] = int(e0 - s)

        candidates = []
        for k0, cnt in group_counts.items():
            cell = k0 // 2
            if interface[cell]:
                continue
            if cnt >= 2 and cnt > merge_trigger:
                candidates.append((cnt, k0))
        candidates.sort(reverse=True)

        merges_done = 0
        n_active = int(np.count_nonzero(active))
        target_hi = int(round(overfill_lo * float(self.np0)))

        for cnt, k0 in candidates:
            if n_active <= target_hi:
                break
            s, e0 = groups[k0]
            idxs = idx_s[s:e0]
            idxs = idxs[mp[idxs] > 0.0]
            if len(idxs) <= merge_keep:
                continue
            can_merge = int(len(idxs) - merge_keep)
            todo = min(can_merge, n_active - target_hi)
            if todo <= 0:
                continue

            xg = xp[idxs, 0].astype(np.float64)
            yg = xp[idxs, 1].astype(np.float64)
            ordp = self._resample_pair_order_periodic_x(xg, yg)
            idxs2 = idxs[ordp]

            merged_here = 0
            i = 0
            while merged_here < todo and i + 1 < len(idxs2):
                a = int(idxs2[i])
                b = int(idxs2[i + 1])
                if _try_merge_pair(a, b):
                    merged_here += 1
                    n_active -= 1
                i += 2
            merges_done += merged_here

        n_active_new = _push_back()
        if verbose:
            print(f"[RESAMPLE merge-only] step={self.step} merges={merges_done} n_active={n_active_new}")
        return



    def save_density_png(self, t, tag):
        n = self._active_n()
        xp = self.xp.to_numpy()[:n]
        rho = self.rho.to_numpy()[:n]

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
                   aspect="equal", cmap="jet", vmin=0.0, vmax=7.0)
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
        import numpy as np
        import matplotlib.pyplot as plt
        import os

        n = self._active_n()
        xp = self.xp.to_numpy()[:n]
        mat = self.mat.to_numpy()[:n]  # active only

        # === x 方向周期平铺三份：x-Lx, x, x+Lx ===
        xp_left = xp.copy()
        xp_left[:, 0] -= Lx
        xp_right = xp.copy()
        xp_right[:, 0] += Lx

        xp3 = np.vstack([xp_left, xp, xp_right])
        mat3 = np.hstack([mat, mat, mat])

        idx0 = (mat3 == 0)
        idx1 = (mat3 == 1)

        plt.figure(figsize=(6, 8), dpi=180)
        plt.scatter(xp3[idx0, 0], xp3[idx0, 1], s=0.2, c="blue", marker=".",
                    label=f"rho_L={self.rti_rho_L:g}")
        plt.scatter(xp3[idx1, 0], xp3[idx1, 1], s=0.2, c="red",  marker=".",
                    label=f"rho_H={self.rti_rho_H:g}")

        # 视窗略微超出主域，检查跨边界连续性（关键）
        pad = 0.02 * Lx
        plt.xlim(-pad, Lx + pad)
        plt.ylim(0, Ly)

        plt.gca().set_aspect("equal", "box")
        plt.legend(loc="upper right", framealpha=0.8)
        plt.title(f"Material t={t:.2f}")
        plt.tight_layout()

        out = os.path.join(self.out_dir, f"mat_{tag}.png")
        plt.savefig(out)
        plt.close()
        print("Saved", out)


    # ---------------------------
    # 可视化：压强场
    # ---------------------------
    def save_pressure_png(self, t, tag):
        n = self._active_n()
        xp = self.xp.to_numpy()[:n]
        rho = self.rho.to_numpy()[:n]
        e = self.e.to_numpy()[:n]
        p = (gamma - 1.0) * rho * e

        # Plot gauge pressure: P - P_static (hydrostatic background used in init_particles)
        y_phys = xp[:, 1]
        rho_h = np.where(y_phys > self.rti_y0, self.rti_rho_H, self.rti_rho_L).astype(np.float32)
        p_static = float(self.rti_p_ref) - rho_h * float(self.rti_g) * (y_phys - float(self.rti_y0))
        p_plot = p - p_static

        W, H = 600, 800
        img = np.zeros((H, W), dtype=np.float32)
        cnt = np.zeros((H, W), dtype=np.float32)

        x = xp[:, 0] / Lx * (W - 1)
        y = xp[:, 1] / Ly * (H - 1)
        ix = np.clip(x.astype(np.int32), 0, W - 1)
        iy = np.clip(y.astype(np.int32), 0, H - 1)

        np.add.at(img, (H - 1 - iy, ix), p_plot)
        np.add.at(cnt, (H - 1 - iy, ix), 1.0)
        img = img / np.maximum(cnt, 1.0)

        plt.figure(figsize=(6, 8))
        plt.imshow(img, origin="upper", extent=[0, Lx, 0, Ly],
                   aspect="equal", cmap="jet", vmin=-10.0, vmax=10.0)
        plt.colorbar(label="P - P_static")
        plt.title(f"RTI P - P_static, t={t:.2f}")
        out = os.path.join(self.out_dir, f"press_{tag}.png")
        plt.tight_layout()
        plt.savefig(out, dpi=180)
        plt.close()
        print("Saved", out)

    # ---------------------------
    # GIF 生成：从快照创建动画
    # ---------------------------

    # ---------------------------
    # 可视化：A指标 A=|div|*dt 以及对应的APIC权重 w_apic
    # ---------------------------
    def save_bindicator_png(self, t, tag, which="psi0"):
        """Save a PNG of the A-indicator field.

        Args:
            which: "psi0" (raw A指标 A=|div|*dt, clipped) or "w" (APIC权重 = 1-smoothstep(A)).
        """
        n = self._active_n()
        xp = self.xp.to_numpy()[:n]
        if which == "w":
            val = self.w_apic_p.to_numpy()[:n]
            vmin, vmax = 0.0, 1.0
            title = f"APIC weight w (from A), t={t:.2f}"
            cbar = "w_apic"
        elif which == "A02":
            val = self.A02_p.to_numpy()[:n]
            vmin, vmax = 0.0, 1.0
            title = f"A02 = |omega| / max(|omega|), t={t:.2f}"
            cbar = "A02"
        else:
            # 默认改为画 A01（归一化到[0,1]，用于观测 softswitch 权重前的指标）
            try:
                val = self.A01_p.to_numpy()[:n]
                vmin, vmax = 0.0, 1.0
                title = f"A01 = A_raw / max(A_raw), t={t:.2f}"
                cbar = "A01"
            except Exception:
                val = self.psi0_p.to_numpy()[:n]
                vmax_raw = float(val.max()) if val.size > 0 else 0.0
                vmin = 0.0
                vmax = max(vmax_raw, 1e-12)
                title = f"A-indicator A=|div|*dt (raw), t={t:.2f}, max={vmax_raw:.3e}"
                cbar = "A=|div|*dt"
        W, H = 600, 800
        img = np.zeros((H, W), dtype=np.float32)
        cnt = np.zeros((H, W), dtype=np.float32)

        x = xp[:, 0] / Lx * (W - 1)
        y = xp[:, 1] / Ly * (H - 1)
        ix = np.clip(x.astype(np.int32), 0, W - 1)
        iy = np.clip(y.astype(np.int32), 0, H - 1)

        np.add.at(img, (H - 1 - iy, ix), val.astype(np.float32))
        np.add.at(cnt, (H - 1 - iy, ix), 1.0)
        img = img / np.maximum(cnt, 1.0)

        plt.figure(figsize=(6, 8))
        plt.imshow(img, origin="upper", extent=[0, Lx, 0, Ly],
                   aspect="equal", cmap="jet", vmin=vmin, vmax=vmax)
        plt.colorbar(label=cbar)
        plt.title(title)
        out = os.path.join(self.out_dir, f"b_{which}_{tag}.png")
        plt.tight_layout()
        plt.savefig(out, dpi=180)
        plt.close()
        print("Saved", out)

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
        # build per-cell particle count when needed (hybrid CPDI and/or affine softswitch)
        need_cell_np = (self.transfer_mode == 2 and self.cpdi_kk > 0.0) or self.affine_softswitch
        if need_cell_np:
            self.clear_cell_np()
            self.p2g_cell_count()
        self.p2g_mass_mom()
        self.grid_normalize_and_bc()
        self.p2g_forces(dt_f)
        self.grid_update(dt_f)
        if self.affine_softswitch:
            self.A_raw_max[None] = 0.0
            self.omega_max[None] = 0.0
        self.g2p_and_update(dt_f)
        if self.affine_softswitch:
            self.update_softswitch_weights()

        # --- split & merge resampling (CPU-side, conservative) ---
        if self.resample_enable and (self.step % self.resample_every == 0):
            self.resample_split_then_merge(verbose=False)

        self.t += float(dt)
        self.step += 1


# ---------------------------
# main
# ---------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=str, default="cuda",
                    choices=["cuda", "cpu", "vulkan"])
    ap.add_argument("--nx", type=int, default=120)
    ap.add_argument("--ny", type=int, default=200)
    ap.add_argument("--ppc", type=int, default=5)
    ap.add_argument("--transfer", type=str, default="cpdi", choices=["linear", "cpdi", "hybrid"],
                    help="P2G/G2P transfer: linear(point), cpdi(CPDI-lite), hybrid(CPDI-lite only in low-nP cells)")
    ap.add_argument("--cpdi_kk", type=float, default=0.5,
                    help="Hybrid CPDI trigger: enable CPDI-lite if cell n_P < cpdi_kk * ppc * 2 (0 disables CPDI in hybrid)")
    ap.add_argument("--dt", type=float, default=-1.0,
                    help="fixed dt; set <=0 to use CFL (recommended)")
    ap.add_argument("--cfl", type=float, default=0.15)
    ap.add_argument("--dv_clip_k", type=float, default=None,
                    help="Grid dv clip factor k in dv<=k*dx/dt. Smaller is more stable, but more diffusive.")
    ap.add_argument("--t_end", type=float, default=0.5)
    ap.add_argument("--av_mode", type=str, default="vor",
                    choices=["none", "scalar", "div", "gra", "vor"])
    ap.add_argument("--av_cl", type=float, default=0.4)
    ap.add_argument("--av_cq", type=float, default=0.8)
    ap.add_argument("--flip_alpha", type=float, default=0.96,
                    help="0=PIC/APIC, 1=FLIP")
    ap.add_argument("--affine", type=str, default="apic", choices=["apic", "pic"],
                    help="velocity transfer: apic uses affine Cp (FLIP+APIC); pic ignores Cp (FLIP+PIC)")
    ap.add_argument("--rho_void_ratio", type=float, default=0.8,
                    help="rho/rho0 threshold for void mitigation")

    # --- APIC Cp (affine) free-surface / low-support gate ---
    # Enable by default for fair comparison with PIC-like behavior near under-resolved regions.
    ap.add_argument("--Cp_clip_k", type=float, default=0.5,
                help="APIC Cp clip safety factor k in Cp_cap = k*(|v|+c)/dx")
    # --- APIC->PIC soft switch in under-sampled cells (helps prevent RTI spike-head voids) ---
    ap.add_argument(
        "--affine_softswitch", action="store_true",
        help="开启 APIC↔PIC 软切换：最终 APIC 权重 w = wA * wSup (w=1全APIC, w=0全PIC)"
    )

    ap.add_argument(
        "--affine_soft_low", type=float, default=0.85,
        help="A门阈值(下限)：A=|div(v)|*dt <= low 时，wA≈1（倾向APIC）"
    )

    ap.add_argument(
        "--affine_soft_high", type=float, default=0.93,
        help="A门阈值(上限)：A=|div(v)|*dt >= high 时，wA≈0（强制PIC）；low~high之间平滑过渡"
    )

    ap.add_argument(
        "--support_soft_low", type=float, default=0.85,
        help="支撑门阈值(下限)：r=cell_np/(ppc^2) <= support_soft_low 时，wSup≈0（粒子不足→强制PIC）"
    )

    ap.add_argument(
        "--support_soft_high", type=float, default=0.96,
        help="支撑门阈值(上限)：r=cell_np/(ppc^2) >= support_soft_high 时，wSup≈1（粒子充足→允许APIC）；中间平滑过渡"
)
    ap.add_argument(
        "--omega_soft_low", type=float, default=0.15,
        help="涡量门阈值(下限)：A02=|omega|/max(|omega|)；A02<=low 时 wOmega≈0（抑制APIC）"
    )
    ap.add_argument(
        "--omega_soft_high", type=float, default=0.3,
        help="涡量门阈值(上限)：A02>=high 时 wOmega≈1（保留APIC）；low~high 平滑过渡"
    )



    # --- single-mode RTI setup for theory comparison ---
    ap.add_argument("--g", type=float, default=1.0,
                    help="gravity/acceleration magnitude (applied downward); RTI unstable with heavy above")
    ap.add_argument("--rho_L", type=float, default=0.5)
    ap.add_argument("--rho_H", type=float, default=4.0)
    ap.add_argument("--y0", type=float, default=0.5)
    ap.add_argument("--amp", type=float, default=0.01,
                    help="initial interface amplitude (physical units)")
    ap.add_argument("--mode", type=int, default=1,
                    help="sinusoidal mode number along x")
    ap.add_argument("--eps", type=float, default=0.02,
                    help="interface smoothing thickness (0 for sharp)")
    ap.add_argument("--p_ref", type=float, default=50.0,
                    help="reference pressure at y=y0 (raise to reduce Mach)")
    ap.add_argument("--measure_every", type=int, default=20,
                    help="measure interface amplitude every N steps")
    ap.add_argument("--measure_bins", type=int, default=256)
    ap.add_argument("--compare_theory", action="store_true",
                    help="write eta(t) CSV and plot against incompressible theory")
    # split & merge resampling (conservative; avoids nonphysical voids in under-sampled regions)
    ap.add_argument("--no_resample", action="store_true",
                    help="disable split&merge resampling (not recommended for strong RTI roll-up)")
    ap.add_argument("--resample_every", type=int, default=4,
                    help="run split&merge resampling every N steps")
    ap.add_argument("--resample_cap", type=float, default=1.8,
                    help="particle capacity multiplier (np_max = np0 * cap)")
    ap.add_argument("--resample_hole_frac", type=float, default=0.85,
                    help="hole target = max(4, round(ppc^2 * hole_frac))")
    ap.add_argument("--resample_merge_frac", type=float, default=1.8,
                    help="merge trigger = round(ppc^2 * merge_frac)")
    ap.add_argument("--no_resample_interface_protect", action="store_true",
                    help="allow operations in mixed (interface) cells (may smear interface)")
    ap.add_argument("--resample_interface_frac", type=float, default=0.60,
                    help="dominant fraction threshold for declaring 'interface' cells")
    ap.add_argument("--resample_radius", type=int, default=2,
                    help="donor search radius in cells for hole filling")
    ap.add_argument("--resample_max_new_frac", type=float, default=0.85,
                    help="max new particles per resample (fraction of np0)")
    ap.add_argument("--resample_jitter", type=float, default=0.25,
                    help="new particle placement jitter (fraction of dx)")
    ap.add_argument("--no_resample_soft_surplus", action="store_true",
                    help="disable using extra free slots to fill 'soft' holes (keeps operations minimal)")

    ap.add_argument("--out", type=str, default="out_rti")
    args = ap.parse_args()

    # default: protect interface during resampling unless explicitly disabled
    args.resample_interface_protect = not getattr(args, 'no_resample_interface_protect', False)
    args.resample_soft_surplus = not getattr(args, 'no_resample_soft_surplus', False)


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

    # Set global acceleration used in kernels (grid body force)
    global g
    g = float(args.g)

    # Taichi arch
    if args.arch == "cuda":
        arch = ti.cuda
    elif args.arch == "vulkan":
        arch = ti.vulkan
    else:
        arch = ti.cpu

    ti.init(arch=arch, default_fp=ti.f32,
            cpu_max_num_threads=os.cpu_count())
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
        affine=args.affine,
        affine_softswitch=args.affine_softswitch,
        affine_soft_low=args.affine_soft_low,
        affine_soft_high=args.affine_soft_high,
        support_soft_low=args.support_soft_low,
        support_soft_high=args.support_soft_high,
        omega_soft_low=args.omega_soft_low,
        omega_soft_high=args.omega_soft_high,
        rho_void_ratio=args.rho_void_ratio,
        transfer=args.transfer,
        cpdi_kk=args.cpdi_kk,
        Cp_clip_k=args.Cp_clip_k,
resample_enable=(not args.no_resample),
resample_every=args.resample_every,
resample_cap=args.resample_cap,
resample_hole_frac=args.resample_hole_frac,
resample_merge_frac=args.resample_merge_frac,
resample_interface_protect=args.resample_interface_protect,
resample_interface_frac=args.resample_interface_frac,
resample_radius=args.resample_radius,
resample_max_new_frac=args.resample_max_new_frac,
resample_jitter=args.resample_jitter,
        resample_soft_surplus=args.resample_soft_surplus,
        out_dir=args.out,
        rti_rho_L=args.rho_L,
        rti_rho_H=args.rho_H,
        rti_y0=args.y0,
        rti_amp=args.amp,
        rti_mode=args.mode,
        rti_eps=args.eps,
        rti_p_ref=args.p_ref,
        rti_g=args.g,
    )

    sim.init_particles()
    
    # 验证初始状态
    if not sim.validate_initial_state():
        print("[ERROR] Initial state is invalid!")
        return

    # t = 0 的快照
    sim.save_density_png(0.0, "t000")
    sim.save_material_png(0.0, "t000")
    sim.save_pressure_png(0.0, "t000")
    sim.save_bindicator_png(0.0, "t000", which="psi0")
    sim.save_bindicator_png(0.0, "t000", which="w")
    sim.save_bindicator_png(0.0, "t000", which="A02")

    snap_idx = 1
    t_end = args.t_end
    dt_prev = None

    # --- interface amplitude tracking for theory comparison ---
    eta_hist = []  # list of (t, eta, y_mean, frac_valid)
    csv_path = None
    spike_hist = []  # list of (t, x_tip, y_tip, frac_valid)
    eta0 = float(args.amp)
    sigma_th = sim.theory_sigma_incompressible()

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

        if sim.step % max(1, args.measure_every) == 0:
            if args.compare_theory:
                eta, ymean, frac = sim.measure_interface_amplitude(nbins=args.measure_bins)
                eta_hist.append((float(sim.t), float(eta), float(ymean), float(frac)))
            x_tip, y_tip, frac2 = sim.measure_spike_tip(nbins=args.measure_bins)
            spike_hist.append((float(sim.t), float(x_tip), float(y_tip), float(frac2)))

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
                sim.save_bindicator_png(sim.t, tag, which="psi0")
                sim.save_bindicator_png(sim.t, tag, which="w")
                sim.save_bindicator_png(sim.t, tag, which="A02")
                snap_idx += 1

        if sim.step % 500 == 0:
            rho = sim.rho.to_numpy()
            e_vals = sim.e.to_numpy()
            V_vals = sim.Vp.to_numpy()
            v_vals = sim.vp.to_numpy()
            v_mag = np.linalg.norm(v_vals, axis=1)
            n_active = sim._active_n()
            n_total = sim.np_max
            print(f"[{sim.step:6d}] t={sim.t:.4f} nP={n_active}/{n_total} "
                  f"rho[{rho.min():.3g},{rho.max():.3g}] "
                  f"e[{e_vals.min():.3g},{e_vals.max():.3g}] "
                  f"V[{V_vals.min():.3g},{V_vals.max():.3g}] "
                  f"|v|[{v_mag.min():.3g},{v_mag.max():.3g}] ")


    # --- write theory comparison outputs ---
    if args.compare_theory and len(eta_hist) > 5:
        import csv

        csv_path = os.path.join(args.out, "rti_eta_vs_time.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "eta", "y_mean", "valid_frac"])
            for row in eta_hist:
                w.writerow(row)

        if len(spike_hist) > 0:
            csv_path2 = os.path.join(args.out, "rti_spike_tip_vs_time.csv")
            with open(csv_path2, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["t", "x_tip", "y_tip", "valid_frac"])
                for row in spike_hist:
                    w.writerow(row)

    # --- always write spike tip history (independent of compare_theory) ---
    if len(spike_hist) > 0:
        import csv
        csv_path2 = os.path.join(args.out, "rti_spike_tip_vs_time.csv")
        with open(csv_path2, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t", "x_tip", "y_tip", "valid_frac"])
            for row in spike_hist:
                w.writerow(row)

        # estimate numerical growth rate from early-time window
        arr = np.array(eta_hist, dtype=np.float64)
        t_arr = arr[:, 0]
        eta_arr = arr[:, 1]

        # --- NEW: use measured initial amplitude for normalization/fit ---
        eta0_input = float(eta0)  # eta0 was set earlier as args.amp
        good0 = np.isfinite(eta_arr) & (eta_arr > 0.0)
        if np.any(good0):
            # use first valid measured eta as eta0_fit
            eta0_fit = float(eta_arr[good0][0])
        else:
            eta0_fit = eta0_input
        eta0n = max(eta0_fit, 1e-12)
        print(f"[eta0] input amp={eta0_input:.6g}, measured eta0_fit={eta0_fit:.6g}")

        good = np.isfinite(eta_arr) & (eta_arr > 0.0)

        # linear regime heuristic: eta/eta0_fit in [1.05, 1.8]
        good &= (eta_arr / eta0n >= 1.05) & (eta_arr / eta0n <= 1.8)

        if np.count_nonzero(good) >= 5:
            yfit = np.log(eta_arr[good] / eta0n)
            xfit = t_arr[good]
            coef = np.polyfit(xfit, yfit, 1)
            sigma_num = float(coef[0])
        else:
            sigma_num = float("nan")

        # plot eta(t) and ln-growth
        fig1 = plt.figure()
        plt.plot(t_arr, eta_arr, label="MPM/PIC")
        plt.plot(
            t_arr,
            eta0_fit * np.exp(sigma_th * t_arr),
            label=f"theory eta0_fit*exp(sigma t), sigma={sigma_th:.4g}",
        )
        plt.xlabel("t")
        plt.ylabel("eta")
        plt.legend()
        plt.title("Single-mode RTI amplitude")
        fig1_path = os.path.join(args.out, "rti_eta_compare.png")
        plt.savefig(fig1_path, dpi=180)
        plt.close(fig1)

        fig2 = plt.figure()
        plt.plot(
            t_arr,
            np.log(np.maximum(eta_arr, 1e-30) / eta0n),
            label="MPM/PIC",
        )
        plt.plot(t_arr, sigma_th * t_arr, label="theory sigma*t")
        plt.xlabel("t")
        plt.ylabel("ln(eta/eta0_fit)")
        plt.legend()
        ttl = f"Growth rate: theory sigma={sigma_th:.4g}"
        if np.isfinite(sigma_num):
            ttl += f", fitted sigma_num={sigma_num:.4g}"
        plt.title(ttl)
        fig2_path = os.path.join(args.out, "rti_growthrate.png")
        plt.savefig(fig2_path, dpi=180)
        plt.close(fig2)

        print("\n[RTI THEORY COMPARISON]")
        if csv_path is not None:
            print("  wrote:", csv_path)
        print("  wrote:", fig1_path)
        print("  wrote:", fig2_path)
        print(f"  sigma_theory = {sigma_th:.6g}")
        if np.isfinite(sigma_num):
            rel = abs(sigma_num - sigma_th) / max(sigma_th, 1e-12)
            print(f"  sigma_num(fit) = {sigma_num:.6g} (rel err {rel:.2%})")
        else:
            print("  sigma_num(fit) = NaN (not enough linear-regime samples)")


    # 生成GIF动画
    print("\n========== Generating GIFs ==========")
    sim.create_gif(field_type="density", duration=150)
    sim.create_gif(field_type="press", duration=150)
    sim.create_gif(field_type="mat", duration=150)
    print("===================================\n")
    
    print("Done. Output in:", args.out)


if __name__ == "__main__":
    main()
