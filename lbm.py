"""
Vortex shedding behind a cylinder in a channel — Lattice Boltzmann (D2Q9, BGK).

Reproduces the classic Schäfer & Turek (1996) "2D-2" benchmark: flow past a
cylinder in a channel at Re = 100, which develops a periodic von Kármán vortex
street. The drag and lift on the cylinder are computed with the
momentum-exchange method and compared with the published reference ranges:

    Strouhal number   St     = 0.2950 – 0.3050
    max drag coeff.   Cd_max = 3.2200 – 3.2400
    max lift coeff.   Cl_max = 0.9900 – 1.0100

Geometry (in cylinder diameters D):  channel 22 D long, 4.1 D high, cylinder
centre 2 D downstream of the inlet and 2 D above the bottom wall (slightly
off-centre, which triggers the shedding). Parabolic inflow with mean velocity
U_mean; Re = U_mean * D / nu.

Numerics: D2Q9 lattice, BGK collision, fused collide-and-stream (pull scheme),
half-way bounce-back on the channel walls, Bouzidi interpolated bounce-back
on the curved cylinder surface, equilibrium
velocity inlet, fixed-pressure outlet. The hot loop is compiled with numba.

    python lbm.py                     # D = 40 cells, writes figures to docs/
    python lbm.py --d 20 --steps 40000
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
from numba import njit, prange

# D2Q9 lattice
EX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int64)
EY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int64)
W = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int64)

# Schäfer & Turek (1996), test case 2D-2, Re = 100
REFERENCE = {"St": (0.2950, 0.3050), "Cd_max": (3.2200, 3.2400), "Cl_max": (0.9900, 1.0100)}


@dataclass
class Setup:
    d: int = 40                 # cylinder diameter in lattice cells
    re: float = 100.0
    u_max: float = 0.1          # peak inflow velocity (lattice units, keeps Ma low)

    @property
    def nx(self) -> int:
        return int(round(22 * self.d))

    @property
    def ny(self) -> int:        # fluid rows + 2 wall rows
        return int(round(4.1 * self.d)) + 2

    @property
    def u_mean(self) -> float:  # mean of a parabolic profile
        return 2.0 / 3.0 * self.u_max

    @property
    def nu(self) -> float:
        return self.u_mean * self.d / self.re

    @property
    def tau(self) -> float:
        return 3.0 * self.nu + 0.5


def build_masks(s: Setup) -> tuple[np.ndarray, np.ndarray]:
    """Return (solid, cylinder) boolean masks of shape (nx, ny)."""
    x = np.arange(s.nx)[:, None]
    y = np.arange(s.ny)[None, :]
    # walls are the first and last rows; with half-way bounce-back the fluid
    # region spans y in [0.5, ny - 1.5], i.e. exactly 4.1 D
    xc, yc = 2.0 * s.d, 0.5 + 2.0 * s.d
    cyl = (x - xc) ** 2 + (y - yc) ** 2 <= (s.d / 2) ** 2
    solid = cyl.copy()
    solid[:, 0] = True
    solid[:, -1] = True
    return solid, cyl


def wall_distances(s: Setup, solid: np.ndarray, cyl: np.ndarray) -> np.ndarray:
    """q[o, x, y]: fraction of the link x -> x + e_o at which the cylinder surface lies.

    Only set for fluid nodes whose neighbour in direction o is inside the
    cylinder; -1 elsewhere. Used by the interpolated (Bouzidi) bounce-back.
    """
    q = -np.ones((9, s.nx, s.ny))
    xc, yc, r = 2.0 * s.d, 0.5 + 2.0 * s.d, s.d / 2
    fx, fy = np.nonzero(~solid)
    for o in range(1, 9):
        nx_, ny_ = fx + EX[o], fy + EY[o]
        ok = (nx_ >= 0) & (nx_ < s.nx)
        hit = np.zeros_like(fx, dtype=bool)
        hit[ok] = cyl[nx_[ok], ny_[ok]]
        x0, y0 = fx[hit] - xc, fy[hit] - yc
        dx, dy = EX[o], EY[o]
        a = dx * dx + dy * dy
        b = 2 * (x0 * dx + y0 * dy)
        c = x0 * x0 + y0 * y0 - r * r
        t = (-b - np.sqrt(np.maximum(b * b - 4 * a * c, 0))) / (2 * a)
        q[o, fx[hit], fy[hit]] = np.clip(t, 1e-6, 1.0)
    return q


def inlet_profile(s: Setup) -> np.ndarray:
    """Parabolic inflow u(y) on the fluid rows."""
    y = np.arange(s.ny) - 0.5                # distance from the bottom wall
    h = s.ny - 2
    u = 4.0 * s.u_max * y * (h - y) / h**2
    u[0] = u[-1] = 0.0
    return u


@njit(cache=True)
def _feq(i, rho, ux, uy, ex, ey, w):
    eu = ex[i] * ux + ey[i] * uy
    return w[i] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * (ux * ux + uy * uy))


@njit(parallel=True, cache=True)
def step(f, fpost, solid, qw, omega, u_in, ex, ey, w, opp):
    """One time step. Returns the force (Fx, Fy) on the cylinder."""
    nx, ny = f.shape[1], f.shape[2]
    # collision
    for x in prange(nx):
        for y in range(ny):
            if solid[x, y]:
                continue
            rho = 0.0
            mx = 0.0
            my = 0.0
            for i in range(9):
                rho += f[i, x, y]
                mx += f[i, x, y] * ex[i]
                my += f[i, x, y] * ey[i]
            ux = mx / rho
            uy = my / rho
            for i in range(9):
                fpost[i, x, y] = f[i, x, y] - omega * (f[i, x, y] - _feq(i, rho, ux, uy, ex, ey, w))
    # streaming (pull) with half-way bounce-back; momentum exchange on the cylinder
    fx_part = np.zeros(nx)
    fy_part = np.zeros(nx)
    for x in prange(nx):
        for y in range(ny):
            if solid[x, y]:
                continue
            for i in range(9):
                xs = x - ex[i]
                ys = y - ey[i]
                if xs < 0 or xs >= nx:
                    f[i, x, y] = fpost[i, x, y]      # boundary columns are overwritten below
                    continue
                if solid[xs, ys]:
                    o = opp[i]                       # direction pointing into the wall
                    q = qw[o, x, y]
                    if q < 0.0:                      # straight channel wall: half-way bounce-back
                        f[i, x, y] = fpost[o, x, y]
                        continue
                    # cylinder: Bouzidi linear interpolated bounce-back
                    xb = x + ex[i]
                    yb = y + ey[i]
                    if q < 0.5 and not solid[xb, yb]:
                        fi = 2.0 * q * fpost[o, x, y] + (1.0 - 2.0 * q) * fpost[o, xb, yb]
                    elif q >= 0.5:
                        fi = fpost[o, x, y] / (2.0 * q) + (2.0 * q - 1.0) / (2.0 * q) * fpost[i, x, y]
                    else:
                        fi = fpost[o, x, y]
                    f[i, x, y] = fi
                    # momentum exchange: o left towards the wall, i came back
                    fx_part[x] += (fpost[o, x, y] + fi) * ex[o]
                    fy_part[x] += (fpost[o, x, y] + fi) * ey[o]
                else:
                    f[i, x, y] = fpost[i, xs, ys]
    # inlet: equilibrium with the prescribed velocity, density from the next column
    for y in range(1, ny - 1):
        rho = 0.0
        for i in range(9):
            rho += f[i, 1, y]
        for i in range(9):
            f[i, 0, y] = _feq(i, rho, u_in[y], 0.0, ex, ey, w)
    # outlet: fixed pressure (rho = 1) with the velocity extrapolated from upstream,
    # so mass cannot accumulate in the channel over long runs
    for y in range(1, ny - 1):
        rho = 0.0
        mx = 0.0
        my = 0.0
        for i in range(9):
            rho += f[i, nx - 2, y]
            mx += f[i, nx - 2, y] * ex[i]
            my += f[i, nx - 2, y] * ey[i]
        for i in range(9):
            f[i, nx - 1, y] = _feq(i, 1.0, mx / rho, my / rho, ex, ey, w)
    return fx_part.sum(), fy_part.sum()


@njit(cache=True)
def macroscopic(f, solid, ex, ey):
    nx, ny = f.shape[1], f.shape[2]
    ux = np.zeros((nx, ny))
    uy = np.zeros((nx, ny))
    for x in range(nx):
        for y in range(ny):
            if solid[x, y]:
                continue
            rho = 0.0
            mx = 0.0
            my = 0.0
            for i in range(9):
                rho += f[i, x, y]
                mx += f[i, x, y] * ex[i]
                my += f[i, x, y] * ey[i]
            ux[x, y] = mx / rho
            uy[x, y] = my / rho
    return ux, uy


@dataclass
class Result:
    setup: Setup
    t: np.ndarray       # time in convective units  t * U_mean / D
    cd: np.ndarray
    cl: np.ndarray
    ux: np.ndarray
    uy: np.ndarray
    solid: np.ndarray


def run(s: Setup, steps: int | None = None, record_every: int = 10) -> Result:
    if steps is None:
        steps = int(80 * s.d / s.u_mean)           # 80 convective times D / U_mean
    solid, cyl = build_masks(s)
    qw = wall_distances(s, solid, cyl)
    u_in = inlet_profile(s)
    f = np.zeros((9, s.nx, s.ny))
    for i in range(9):
        eu = EX[i] * u_in[None, :]
        f[i] = W[i] * (1 + 3 * eu + 4.5 * eu**2 - 1.5 * u_in[None, :] ** 2)
    f[:, solid] = 0.0
    fpost = f.copy()
    omega = 1.0 / s.tau
    scale = 0.5 * s.u_mean**2 * s.d               # rho = 1
    cd, cl, t = [], [], []
    for n in range(steps):
        fx, fy = step(f, fpost, solid, qw, omega, u_in, EX, EY, W, OPP)
        if n % record_every == 0:
            cd.append(fx / scale)
            cl.append(fy / scale)
            t.append(n * s.u_mean / s.d)
    ux, uy = macroscopic(f, solid, EX, EY)
    return Result(s, np.array(t), np.array(cd), np.array(cl), ux, uy, solid)


def analyse(res: Result, last_fraction: float = 0.25) -> dict:
    """Strouhal number and force-coefficient peaks over the last part of the run."""
    n0 = int(len(res.t) * (1 - last_fraction))
    t, cd, cl = res.t[n0:], res.cd[n0:], res.cl[n0:]
    # Strouhal from upward zero crossings of the lift coefficient (t is already in D / U_mean)
    c = cl - cl.mean()
    idx = np.where((c[:-1] < 0) & (c[1:] >= 0))[0]
    tc = t[idx] - c[idx] * (t[idx + 1] - t[idx]) / (c[idx + 1] - c[idx])
    st = 1.0 / np.mean(np.diff(tc)) if len(tc) > 2 else float("nan")
    cd_f = lowpass(t, cd, 3.0 * st) if np.isfinite(st) else cd
    return {"St": float(st), "Cd_max": float(cd_f.max()), "Cl_max": float(cl.max()),
            "Cd_max_raw": float(cd.max()), "Cd_mean": float(cd.mean()),
            "periods": int(max(len(tc) - 1, 0))}


def lowpass(t: np.ndarray, sig: np.ndarray, f_cut: float) -> np.ndarray:
    """Remove content above f_cut (FFT). Drag oscillates at 2 x the shedding
    frequency; anything much faster is pressure-wave noise between inlet and outlet."""
    dt = t[1] - t[0]
    spec = np.fft.rfft(sig - sig.mean())
    freq = np.fft.rfftfreq(len(sig), dt)
    spec[freq > f_cut] = 0.0
    return np.fft.irfft(spec, len(sig)) + sig.mean()


def plot(res: Result, stats: dict, out_dir: str) -> None:
    import os

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    s = res.setup
    vort = (np.gradient(res.uy, axis=0) - np.gradient(res.ux, axis=1)) * s.d / s.u_mean
    vort[res.solid] = np.nan
    fig, ax = plt.subplots(figsize=(11, 2.6))
    lim = 6
    ax.imshow(vort.T, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim,
              extent=(0, s.nx / s.d, 0, s.ny / s.d), interpolation="bilinear")
    ax.set_xlabel("x / D")
    ax.set_ylabel("y / D")
    ax.set_title(f"Vorticity, Re = {s.re:g} — von Kármán vortex street (LBM, D = {s.d} cells)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "vorticity.png"), dpi=110)
    plt.close(fig)

    n0 = int(len(res.t) * 0.7)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 4.6), sharex=True)
    a1.plot(res.t[n0:], res.cd[n0:], lw=0.8, color="tab:blue", alpha=0.35, label="raw")
    a1.plot(res.t[n0:], lowpass(res.t[n0:], res.cd[n0:], 3.0 * stats["St"]), lw=1.6,
            color="tab:blue", label="filtered (< 3 f_shedding)")
    a1.axhspan(*REFERENCE["Cd_max"], color="tab:orange", alpha=0.25, label="Schäfer & Turek Cd,max")
    a1.set_ylabel("Cd")
    a1.legend(loc="lower right", fontsize=8)
    a2.plot(res.t[n0:], res.cl[n0:], lw=1.4, color="tab:green")
    a2.axhspan(*REFERENCE["Cl_max"], color="tab:orange", alpha=0.25, label="Schäfer & Turek Cl,max")
    a2.set_ylabel("Cl")
    a2.set_xlabel("t · U_mean / D")
    a2.legend(loc="lower right", fontsize=8)
    a1.set_title(f"St = {stats['St']:.3f}   Cd,max = {stats['Cd_max']:.3f}   Cl,max = {stats['Cl_max']:.3f}")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "forces.png"), dpi=110)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--d", type=int, default=40, help="cylinder diameter in cells")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--out", default="docs")
    a = ap.parse_args()
    import os
    os.makedirs(a.out, exist_ok=True)
    s = Setup(d=a.d)
    print(f"grid {s.nx} x {s.ny}, tau = {s.tau:.4f}, nu = {s.nu:.5f}")
    res = run(s, a.steps)
    np.savez_compressed(f"{a.out}/history_d{s.d}.npz", t=res.t, cd=res.cd, cl=res.cl)
    stats = analyse(res)
    print("              this solver   Schäfer & Turek (1996)")
    for k in ("St", "Cd_max", "Cl_max"):
        lo, hi = REFERENCE[k]
        print(f"  {k:<8}    {stats[k]:9.4f}     {lo:.4f} – {hi:.4f}")
    plot(res, stats, a.out)
    print(f"figures written to {a.out}/")


if __name__ == "__main__":
    main()
