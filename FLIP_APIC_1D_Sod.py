#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Taichi APIC-FLIP MPM (compressible Euler) 1D Sod shock tube

This script is adapted from a 2D RTI APIC-FLIP MPM example by:
- removing 2D/RTI-specific parts (gravity, y-boundaries, CPDI, resampling)
- converting particle/grid fields and transfers to 1D
- adding an exact Riemann solver for the Sod problem for verification

Default Sod initial condition (gamma=1.4, x0=0.5 on [0,1]):
  Left : (rho,u,p) = (1.0,   0.0, 1.0)
  Right: (rho,u,p) = (0.125, 0.0, 0.1)

We keep t_end small (default 0.2) so waves do not reach boundaries.
Boundaries are reflective (grid velocity set to 0 at ends), but should not
affect the solution before waves arrive.

Dependencies:
  pip install taichi numpy matplotlib
"""

import argparse
import os
import math
import numpy as np
import taichi as ti
import matplotlib.pyplot as plt

# ---------------------------
# Quadratic B-spline weights & derivative (1D)
# ---------------------------
@ti.func
def w_quadratic_1d(fx: ti.f32):
    w0 = 0.5 * (1.5 - fx) * (1.5 - fx)
    w1 = 0.75 - (fx - 1.0) * (fx - 1.0)
    w2 = 0.5 * (fx - 0.5) * (fx - 0.5)
    return ti.Vector([w0, w1, w2])

@ti.func
def dw_quadratic_1d(fx: ti.f32):
    dw0 = -(1.5 - fx)
    dw1 = -2.0 * (fx - 1.0)
    dw2 = (fx - 0.5)
    return ti.Vector([dw0, dw1, dw2])

# ---------------------------
# Exact Riemann solver (CPU / NumPy)
# ---------------------------
def _prefun(p, state, gamma):
    """Toro (2009) pressure function f(p) and derivative for Newton iteration."""
    rho, u, p_i = state
    if p <= p_i:  # rarefaction
        a = math.sqrt(gamma * p_i / rho)
        pr = p / p_i
        f = (2 * a / (gamma - 1.0)) * (pr ** ((gamma - 1.0) / (2 * gamma)) - 1.0)
        fd = (1.0 / (rho * a)) * pr ** (-(gamma + 1.0) / (2 * gamma))
        return f, fd
    else:         # shock
        a = math.sqrt(gamma * p_i / rho)
        A = 2.0 / ((gamma + 1.0) * rho)
        B = (gamma - 1.0) / (gamma + 1.0) * p_i
        sq = math.sqrt(A / (p + B))
        f = (p - p_i) * sq
        fd = sq * (1.0 - 0.5 * (p - p_i) / (p + B))
        return f, fd

def sod_star_region(left, right, gamma, tol=1e-10, itmax=50):
    """Solve for (p*, u*) in the star region."""
    rhoL, uL, pL = left
    rhoR, uR, pR = right

    # PVRS initial guess (Toro)
    aL = math.sqrt(gamma * pL / rhoL)
    aR = math.sqrt(gamma * pR / rhoR)
    p_pv = 0.5 * (pL + pR) - 0.125 * (uR - uL) * (rhoL + rhoR) * (aL + aR)
    p0 = max(tol, p_pv)

    p = p0
    for _ in range(itmax):
        fL, fdL = _prefun(p, left, gamma)
        fR, fdR = _prefun(p, right, gamma)
        g = fL + fR + (uR - uL)
        gd = fdL + fdR
        dp = -g / max(gd, 1e-30)
        p_new = p + dp
        if p_new < tol:
            p_new = tol
        if abs(p_new - p) / (p_new + p) < tol:
            p = p_new
            break
        p = p_new

    # star velocity
    fL, _ = _prefun(p, left, gamma)
    fR, _ = _prefun(p, right, gamma)
    u = 0.5 * (uL + uR) + 0.5 * (fR - fL)
    return p, u

def sod_exact_profile(x, t, left, right, gamma, x0=0.5):
    """Return arrays (rho,u,p) at positions x at time t for Sod Riemann problem."""
    x = np.asarray(x, dtype=np.float64)
    rhoL, uL, pL = left
    rhoR, uR, pR = right

    if t <= 0:
        rho = np.where(x < x0, rhoL, rhoR)
        u = np.where(x < x0, uL, uR)
        p = np.where(x < x0, pL, pR)
        return rho, u, p

    p_star, u_star = sod_star_region(left, right, gamma)

    # Left wave
    if p_star <= pL:  # rarefaction
        aL = math.sqrt(gamma * pL / rhoL)
        a_star_L = aL * (p_star / pL) ** ((gamma - 1.0) / (2 * gamma))
        shL = uL - aL
        stL = u_star - a_star_L
        rho_star_L = rhoL * (p_star / pL) ** (1.0 / gamma)
    else:             # shock
        aL = math.sqrt(gamma * pL / rhoL)
        sL = uL - aL * math.sqrt((gamma + 1.0) / (2.0 * gamma) * (p_star / pL) +
                                 (gamma - 1.0) / (2.0 * gamma))
        rho_star_L = rhoL * ((p_star / pL + (gamma - 1.0) / (gamma + 1.0)) /
                             ((gamma - 1.0) / (gamma + 1.0) * p_star / pL + 1.0))
        shL = sL
        stL = sL  # no fan

    # Right wave
    if p_star <= pR:  # rarefaction (rare for Sod)
        aR = math.sqrt(gamma * pR / rhoR)
        a_star_R = aR * (p_star / pR) ** ((gamma - 1.0) / (2 * gamma))
        shR = uR + aR
        stR = u_star + a_star_R
        rho_star_R = rhoR * (p_star / pR) ** (1.0 / gamma)
    else:             # shock (Sod)
        aR = math.sqrt(gamma * pR / rhoR)
        sR = uR + aR * math.sqrt((gamma + 1.0) / (2.0 * gamma) * (p_star / pR) +
                                 (gamma - 1.0) / (2.0 * gamma))
        rho_star_R = rhoR * ((p_star / pR + (gamma - 1.0) / (gamma + 1.0)) /
                             ((gamma - 1.0) / (gamma + 1.0) * p_star / pR + 1.0))
        shR = sR
        stR = sR

    # Sample solution
    xi = (x - x0) / t

    rho = np.empty_like(xi)
    u = np.empty_like(xi)
    p = np.empty_like(xi)

    # Regions:
    # 1) Left data
    # 2) Left fan (if rarefaction)
    # 3) Left star
    # 4) Right star
    # 5) Right data

    # Left
    if p_star <= pL:
        # rarefaction fan between shL and stL
        # region 1
        m1 = xi <= shL
        rho[m1] = rhoL
        u[m1] = uL
        p[m1] = pL

        # region 2 (fan)
        m2 = (xi > shL) & (xi <= stL)
        aL = math.sqrt(gamma * pL / rhoL)
        u_f = (2.0 / (gamma + 1.0)) * (aL + 0.5 * (gamma - 1.0) * uL + xi[m2])
        a_f = (2.0 / (gamma + 1.0)) * (aL + 0.5 * (gamma - 1.0) * (uL - xi[m2]))
        rho[m2] = rhoL * (a_f / aL) ** (2.0 / (gamma - 1.0))
        p[m2] = pL * (a_f / aL) ** (2.0 * gamma / (gamma - 1.0))
        u[m2] = u_f

        # region 3 (left star)
        m3 = (xi > stL) & (xi <= u_star)
        rho[m3] = rho_star_L
        u[m3] = u_star
        p[m3] = p_star
    else:
        # left shock at shL
        m1 = xi <= shL
        rho[m1] = rhoL
        u[m1] = uL
        p[m1] = pL
        m3 = (xi > shL) & (xi <= u_star)
        rho[m3] = rho_star_L
        u[m3] = u_star
        p[m3] = p_star

    # Right star
    m4 = (xi > u_star) & (xi <= shR)
    rho[m4] = rho_star_R
    u[m4] = u_star
    p[m4] = p_star

    # Right data
    m5 = xi > shR
    rho[m5] = rhoR
    u[m5] = uR
    p[m5] = pR

    return rho, u, p

# ---------------------------
# 1D APIC-FLIP MPM solver
# ---------------------------
@ti.data_oriented
class Sod1D_APIC_FLIP:
    def __init__(self,
                 nx=400,
                 ppc=4,
                 L=1.0,
                 gamma=1.4,
                 cfl=0.4,
                 dt_fixed=-1.0,
                 flip_alpha=0.95,
                 av_cl=0.2,
                 av_cq=1.0,
                 dv_clip_k=3.0,
                 rho_cap=100.0):

        self.nx = int(nx)
        self.ppc = int(ppc)
        self.L = float(L)
        self.dx = self.L / self.nx
        self.inv_dx = 1.0 / self.dx

        self.gamma = float(gamma)
        self.cfl = float(cfl)
        self.dt_fixed = float(dt_fixed)
        self.flip_alpha = float(flip_alpha)

        self.av_cl = float(av_cl)
        self.av_cq = float(av_cq)
        self.dv_clip_k = float(dv_clip_k)
        self.rho_cap = float(rho_cap)

        # Particles
        self.np0 = self.nx * self.ppc
        self.np = self.np0

        self.xp = ti.field(dtype=ti.f32, shape=self.np)
        self.vp = ti.field(dtype=ti.f32, shape=self.np)
        self.Cp = ti.field(dtype=ti.f32, shape=self.np)  # 1D affine coefficient
        self.mp = ti.field(dtype=ti.f32, shape=self.np)
        self.Vp = ti.field(dtype=ti.f32, shape=self.np)
        self.e = ti.field(dtype=ti.f32, shape=self.np)
        self.rho = ti.field(dtype=ti.f32, shape=self.np)

        # Grid nodes (nx+1)
        self.gn = self.nx + 1
        self.gm = ti.field(dtype=ti.f32, shape=self.gn)
        self.gmv = ti.field(dtype=ti.f32, shape=self.gn)  # momentum
        self.gv = ti.field(dtype=ti.f32, shape=self.gn)   # velocity
        self.gv_old = ti.field(dtype=ti.f32, shape=self.gn)
        self.gf = ti.field(dtype=ti.f32, shape=self.gn)   # force

        self.t = 0.0
        self.step = 0

    @ti.kernel
    def init_particles_sod(self,
                           x0: ti.f32,
                           rhoL: ti.f32, uL: ti.f32, pL: ti.f32,
                           rhoR: ti.f32, uR: ti.f32, pR: ti.f32):
        V0 = ti.cast(self.dx / ti.cast(self.ppc, ti.f32), ti.f32)
        gma = ti.cast(self.gamma, ti.f32)
        for p in range(self.np):
            cell = p // self.ppc
            a = p - cell * self.ppc
            x = (ti.cast(cell, ti.f32) + (ti.cast(a, ti.f32) + 0.5) / ti.cast(self.ppc, ti.f32)) * ti.cast(self.dx, ti.f32)

            isL = x < x0
            rho = ti.select(isL, rhoL, rhoR)
            u = ti.select(isL, uL, uR)
            pr = ti.select(isL, pL, pR)

            mp = rho * V0
            e0 = pr / ((gma - 1.0) * rho)
            Vp = mp / rho

            self.xp[p] = x
            self.vp[p] = u
            self.Cp[p] = 0.0
            self.mp[p] = mp
            self.Vp[p] = Vp
            self.e[p] = e0
            self.rho[p] = rho

    @ti.kernel
    def clear_grid(self):
        for i in range(self.gn):
            self.gm[i] = 0.0
            self.gmv[i] = 0.0
            self.gv[i] = 0.0
            self.gv_old[i] = 0.0
            self.gf[i] = 0.0

    @ti.func
    def clamp_base(self, base: ti.i32) -> ti.i32:
        # base used for quadratic kernel needs [0, nx-1] at least; we clamp
        return ti.max(0, ti.min(self.nx - 1, base))

    @ti.kernel
    def p2g_mass_mom(self):
        inv_dx = ti.cast(self.inv_dx, ti.f32)
        for p in range(self.np):
            mp = self.mp[p]
            x_nd = self.xp[p] * inv_dx
            base = ti.cast(ti.floor(x_nd - 0.5), ti.i32)
            base = self.clamp_base(base)
            fx = x_nd - ti.cast(base, ti.f32)
            w = w_quadratic_1d(fx)

            vp = self.vp[p]
            Cp = self.Cp[p]

            for i in ti.static(range(3)):
                node = base + i
                # physical dpos from node to particle
                dpos = (ti.cast(i, ti.f32) - fx) / inv_dx  # (i-fx)*dx
                v_aff = vp + Cp * dpos
                self.gm[node] += w[i] * mp
                self.gmv[node] += w[i] * mp * v_aff

    @ti.kernel
    def grid_normalize_and_bc(self):
        for i in range(self.gn):
            m = self.gm[i]
            if m > 1e-10:
                self.gv[i] = self.gmv[i] / m
            else:
                self.gv[i] = 0.0
        # reflective boundaries
        self.gv[0] = 0.0
        self.gv[self.gn - 1] = 0.0

        for i in range(self.gn):
            self.gv_old[i] = self.gv[i]

    @ti.kernel
    def p2g_forces(self, dt: ti.f32):
        inv_dx = ti.cast(self.inv_dx, ti.f32)
        dx = ti.cast(self.dx, ti.f32)
        gma = ti.cast(self.gamma, ti.f32)

        for p in range(self.np):
            mp = self.mp[p]
            Vp = ti.max(self.Vp[p], 1e-12)
            rho = mp / Vp
            rho = ti.min(ti.max(rho, 1e-8), ti.cast(self.rho_cap, ti.f32))
            self.rho[p] = rho

            e = ti.max(self.e[p], 1e-10)
            p_gas = (gma - 1.0) * rho * e
            p_gas = ti.max(p_gas, 1e-10)
            c = ti.sqrt(gma * p_gas / rho)

            x_nd = self.xp[p] * inv_dx
            base = ti.cast(ti.floor(x_nd - 0.5), ti.i32)
            base = self.clamp_base(base)
            fx = x_nd - ti.cast(base, ti.f32)
            w = w_quadratic_1d(fx)
            dw = dw_quadratic_1d(fx) * inv_dx  # dN/dx

            # velocity gradient (dv/dx) from grid
            dv_dx = ti.cast(0.0, ti.f32)
            for i in ti.static(range(3)):
                node = base + i
                dv_dx += self.gv[node] * dw[i]

            # artificial viscosity in compression only
            div_v = dv_dx
            q = ti.cast(0.0, ti.f32)
            if div_v < 0.0:
                l = dx
                mu = rho * (ti.cast(self.av_cl, ti.f32) * c * l + ti.cast(self.av_cq, ti.f32) * l * l * (-div_v))
                q = mu * (-div_v)  # positive

            sigma = -(p_gas + q)  # 1D Cauchy stress (scalar)

            for i in ti.static(range(3)):
                node = base + i
                gradN = dw[i]
                fint = -Vp * sigma * gradN
                self.gf[node] += fint

    @ti.kernel
    def grid_update(self, dt: ti.f32):
        dx = ti.cast(self.dx, ti.f32)
        dv_cap = ti.cast(self.dv_clip_k, ti.f32) * dx / ti.max(dt, 1e-8)

        for i in range(self.gn):
            m = self.gm[i]
            if m > 1e-10:
                dv = dt * self.gf[i] / m
                # clip dv
                if ti.abs(dv) > dv_cap:
                    dv = ti.math.sign(dv) * dv_cap
                self.gv[i] += dv
            else:
                self.gv[i] = 0.0

        # reflective boundaries
        self.gv[0] = 0.0
        self.gv[self.gn - 1] = 0.0

    @ti.kernel
    def g2p_and_update(self, dt: ti.f32):
        inv_dx = ti.cast(self.inv_dx, ti.f32)
        dx = ti.cast(self.dx, ti.f32)
        gma = ti.cast(self.gamma, ti.f32)
        alpha = ti.cast(self.flip_alpha, ti.f32)

        for p in range(self.np):
            mp = self.mp[p]
            x_nd = self.xp[p] * inv_dx
            base = ti.cast(ti.floor(x_nd - 0.5), ti.i32)
            base = self.clamp_base(base)
            fx = x_nd - ti.cast(base, ti.f32)
            w = w_quadratic_1d(fx)
            dw = dw_quadratic_1d(fx) * inv_dx

            v_pic = ti.cast(0.0, ti.f32)
            dv_flip = ti.cast(0.0, ti.f32)
            C_new = ti.cast(0.0, ti.f32)
            dv_dx = ti.cast(0.0, ti.f32)

            for i in ti.static(range(3)):
                node = base + i
                v_new = self.gv[node]
                v_old = self.gv_old[node]
                v_pic += w[i] * v_new
                dv_flip += w[i] * (v_new - v_old)
                dv_dx += v_new * dw[i]

                # APIC affine update
                dC = ti.cast(i, ti.f32) - fx
                C_new += 4.0 * inv_dx * w[i] * v_new * dC

            v_flip = self.vp[p] + dv_flip
            v_new_p = (1.0 - alpha) * v_pic + alpha * v_flip

            # advect
            x_new = self.xp[p] + dt * v_new_p

            # reflective walls (particle)
            if x_new < 0.0:
                x_new = -x_new
                v_new_p = 0.0
            if x_new > ti.cast(self.L, ti.f32):
                x_new = 2.0 * ti.cast(self.L, ti.f32) - x_new
                v_new_p = 0.0

            self.xp[p] = x_new
            self.vp[p] = v_new_p
            self.Cp[p] = C_new  # (optionally could clip)

            # volume update: dV/dt = V * div_v
            div_v = dv_dx
            s = ti.max(ti.min(div_v * dt, 2.0), -2.0)
            fac = ti.exp(s)
            Vnew = ti.max(self.Vp[p] * fac, 1e-12)

            rho = ti.min(mp / Vnew, ti.cast(self.rho_cap, ti.f32))
            rho = ti.max(rho, 1e-8)
            self.Vp[p] = mp / rho
            self.rho[p] = rho

            # energy update: de = (-(p+q)*div_v)/rho * dt
            e = ti.max(self.e[p], 1e-10)
            p_gas = (gma - 1.0) * rho * e
            p_gas = ti.max(p_gas, 1e-10)
            c = ti.sqrt(gma * p_gas / rho)

            q = ti.cast(0.0, ti.f32)
            if div_v < 0.0:
                l = dx
                mu = rho * (ti.cast(self.av_cl, ti.f32) * c * l + ti.cast(self.av_cq, ti.f32) * l * l * (-div_v))
                q = mu * (-div_v)

            sigma = -(p_gas + q)
            power = sigma * div_v
            de = (power / rho) * dt
            de = ti.max(ti.min(de, 10.0), -10.0)
            self.e[p] = ti.max(self.e[p] + de, 1e-10)

    def suggest_dt_cfl(self):
        if self.dt_fixed > 0:
            return float(self.dt_fixed)
        # host-side compute max(|v|+c)
        v = self.vp.to_numpy()
        rho = self.rho.to_numpy()
        e = self.e.to_numpy()
        p = (self.gamma - 1.0) * rho * e
        p = np.maximum(p, 1e-12)
        c = np.sqrt(np.maximum(self.gamma * p / np.maximum(rho, 1e-12), 1e-12))
        vmax = float(np.max(np.abs(v) + c))
        return float(self.cfl * self.dx / max(vmax, 1e-12))

    def step_once(self, dt):
        dt_f = np.float32(dt)
        self.clear_grid()
        self.p2g_mass_mom()
        self.grid_normalize_and_bc()
        self.p2g_forces(dt_f)
        self.grid_update(dt_f)
        self.g2p_and_update(dt_f)
        self.t += float(dt)
        self.step += 1

    def sample_eulerian(self, nbins=None):
        """Bin particle fields into Eulerian cell averages on [0,L]."""
        if nbins is None:
            nbins = self.nx
        nbins = int(nbins)
        xp = self.xp.to_numpy()
        rho = self.rho.to_numpy()
        v = self.vp.to_numpy()
        p = (self.gamma - 1.0) * rho * self.e.to_numpy()

        # bins
        edges = np.linspace(0.0, self.L, nbins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        bid = np.clip(np.digitize(xp, edges) - 1, 0, nbins - 1)

        out_rho = np.zeros(nbins, dtype=np.float64)
        out_v = np.zeros(nbins, dtype=np.float64)
        out_p = np.zeros(nbins, dtype=np.float64)
        cnt = np.zeros(nbins, dtype=np.float64)

        np.add.at(out_rho, bid, rho)
        np.add.at(out_v, bid, v)
        np.add.at(out_p, bid, p)
        np.add.at(cnt, bid, 1.0)

        cnt = np.maximum(cnt, 1.0)
        out_rho /= cnt
        out_v /= cnt
        out_p /= cnt
        return centers, out_rho, out_v, out_p

# ---------------------------
# Main
# ---------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", type=str, default="cpu", choices=["cpu", "cuda", "vulkan"])
    ap.add_argument("--nx", type=int, default=400)
    ap.add_argument("--ppc", type=int, default=4)
    ap.add_argument("--L", type=float, default=1.0)
    ap.add_argument("--gamma", type=float, default=1.4)
    ap.add_argument("--x0", type=float, default=0.5)
    ap.add_argument("--t_end", type=float, default=0.2)
    ap.add_argument("--cfl", type=float, default=0.4)
    ap.add_argument("--dt", type=float, default=-1.0, help="fixed dt; set >0 to override CFL")
    ap.add_argument("--flip_alpha", type=float, default=0.95, help="0=PIC/APIC, 1=FLIP")
    ap.add_argument("--av_cl", type=float, default=0.2)
    ap.add_argument("--av_cq", type=float, default=1.0)
    ap.add_argument("--dv_clip_k", type=float, default=3.0)
    ap.add_argument("--nbins", type=int, default=None, help="Eulerian sampling bins for comparison (default nx)")
    ap.add_argument("--out", type=str, default="out_sod_1d")
    ap.add_argument("--plot_every", type=int, default=0, help="if >0, dump intermediate plots every N steps")
    args = ap.parse_args()

    # Init Taichi
    if args.arch == "cuda":
        arch = ti.cuda
    elif args.arch == "vulkan":
        arch = ti.vulkan
    else:
        arch = ti.cpu
    ti.init(arch=arch, default_fp=ti.f32)

    os.makedirs(args.out, exist_ok=True)

    sim = Sod1D_APIC_FLIP(
        nx=args.nx,
        ppc=args.ppc,
        L=args.L,
        gamma=args.gamma,
        cfl=args.cfl,
        dt_fixed=args.dt,
        flip_alpha=args.flip_alpha,
        av_cl=args.av_cl,
        av_cq=args.av_cq,
        dv_clip_k=args.dv_clip_k,
    )

    # Sod IC
    left = (1.0, 0.0, 1.0)
    right = (0.125, 0.0, 0.1)
    sim.init_particles_sod(
        np.float32(args.x0),
        np.float32(left[0]), np.float32(left[1]), np.float32(left[2]),
        np.float32(right[0]), np.float32(right[1]), np.float32(right[2]),
    )

    # march
    dt_prev = None
    while sim.t < args.t_end - 1e-12:
        dt = sim.suggest_dt_cfl()
        if dt_prev is not None:
            dt = min(dt, 1.2 * dt_prev)
        dt_prev = dt
        if sim.t + dt > args.t_end:
            dt = args.t_end - sim.t
        sim.step_once(dt)

        if args.plot_every and (sim.step % args.plot_every == 0):
            centers, rho_n, u_n, p_n = sim.sample_eulerian(args.nbins)
            rho_e, u_e, p_e = sod_exact_profile(centers, sim.t, left, right, args.gamma, args.x0)
            fig = plot_compare(centers, rho_n, u_n, p_n, rho_e, u_e, p_e,
                               title=f"Sod t={sim.t:.4f} (step {sim.step})")
            fig.savefig(os.path.join(args.out, f"sod_t{sim.t:.4f}.png"), dpi=160)
            plt.close(fig)

    # final compare
    centers, rho_num, u_num, p_num = sim.sample_eulerian(args.nbins)
    rho_ex, u_ex, p_ex = sod_exact_profile(centers, sim.t, left, right, args.gamma, args.x0)

    # errors (L1 over domain)
    dx_s = centers[1] - centers[0] if len(centers) > 1 else 1.0
    def L1(a, b): return float(np.sum(np.abs(a - b)) * dx_s)

    err_rho = L1(rho_num, rho_ex)
    err_u = L1(u_num, u_ex)
    err_p = L1(p_num, p_ex)

    fig = plot_compare(centers, rho_num, u_num, p_num, rho_ex, u_ex, p_ex,
                       title=f"Sod shock tube t={sim.t:.3f}")
    out_png = os.path.join(args.out, "sod_compare.png")
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

    # dump csv
    out_csv = os.path.join(args.out, "sod_profile.csv")
    np.savetxt(out_csv,
               np.c_[centers, rho_num, u_num, p_num, rho_ex, u_ex, p_ex],
               delimiter=",",
               header="x,rho_num,u_num,p_num,rho_exact,u_exact,p_exact",
               comments="")
    print("\n[SOD 1D] Done")
    print(f"  t_end = {sim.t:.6f}, steps = {sim.step}")
    print(f"  L1 errors: rho={err_rho:.6g}, u={err_u:.6g}, p={err_p:.6g}")
    print(f"  wrote: {out_png}")
    print(f"  wrote: {out_csv}")

def plot_compare(x, rho_n, u_n, p_n, rho_e, u_e, p_e, title="Sod"):
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    axes[0].plot(x, rho_e, label="exact")
    axes[0].plot(x, rho_n, ".", ms=3, label="MPM (binned)")
    axes[0].set_ylabel("density")
    axes[0].legend()

    axes[1].plot(x, u_e, label="exact")
    axes[1].plot(x, u_n, ".", ms=3, label="MPM (binned)")
    axes[1].set_ylabel("velocity")
    axes[1].legend()

    axes[2].plot(x, p_e, label="exact")
    axes[2].plot(x, p_n, ".", ms=3, label="MPM (binned)")
    axes[2].set_ylabel("pressure")
    axes[2].set_xlabel("x")
    axes[2].legend()

    fig.suptitle(title)
    fig.tight_layout()
    return fig

if __name__ == "__main__":
    main()
