"""A silicon p-n junction from reverse to forward bias, solved by the core:
the animation of docs/PHYSICS.md (docs/anim/pn_bias.gif).

    python3 docs/anim/pn_bias.py [out.gif]

A 1-D abrupt junction (p 1e17 / n 1e17 cm^-3, 400 nm each side, made with
semiagent's 'pn' family).  The anode is stepped from -2 V to +0.75 V in
0.05 V steps; every frame is one converged solve: the band edges Ec, Ev,
the quasi-Fermi levels, the electron and hole densities and the anode
current density.  Needs NumPy, Matplotlib and Pillow (as the program).
"""
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

import numpy as np                                             # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg    # noqa: E402
from matplotlib.figure import Figure                           # noqa: E402
from PIL import Image                                          # noqa: E402

import semiagent as A                                          # noqa: E402  (imports main.py without a window)
M = A.M

BG, PANEL, TEXT, SUB = "#05090f", "#0b1422", "#dae8fb", "#5a8aaa"
BLUE, GREEN, YELLOW, RED, PURPLE = "#00a8f0", "#00cc80", "#f0c020", "#ff3050", "#b060ff"


def solve_frames(Vs):
    d = A.new_device("pn", mat="Si", Na=1e17, Nd=1e17, Wp=400., Wn=400., sweep="iv")
    t, solver, models, T, graded = A.unpack(d)
    M.setup_device(t, solver=solver, models=models, T=T, graded=graded)
    if not M.api_resolve():
        raise RuntimeError("the equilibrium solve did not converge")
    a = [c.label for c in t["cons"]].index("Anode")
    for V in np.arange(0.0, Vs[0] - 1e-9, -0.05):             # to the first bias from equilibrium
        M.api_setV(a, float(V)); M.api_resolve()
    out = []
    for V in Vs:
        M.api_setV(a, float(V))
        if not M.api_resolve():
            raise RuntimeError(f"no convergence at {V:+.2f} V")
        s = M.pull()
        kz, kx = s["Nz"] // 2, s["Nx"] // 2
        col = {k: np.asarray(s[k])[kz, :, kx].copy() for k in ("Ec", "Ev", "Efn", "Efp", "n", "p", "Nnet")}
        col["y"] = np.asarray(s["y"], float)
        col["J"] = float(s["I"][a]) / (float(s["A"][a]) * 1e4)    # A/cm^2
        col["V"] = float(V)
        out.append(col)
        print(f"  {V:+.2f} V  J = {col['J']:.3e} A/cm2", flush=True)
    return out


def frame(fr, allf, fig, axes):
    ax1, ax2, ax3 = axes
    for ax in axes:
        ax.clear(); ax.set_facecolor(PANEL)
        ax.tick_params(colors=SUB, labelsize=9)
        for sp in ax.spines.values():
            sp.set_color(SUB)
        ax.grid(alpha=0.18, color=SUB)
    y = fr["y"]; V = fr["V"]
    rho = fr["p"] - fr["n"] + fr["Nnet"]
    sc = np.abs(rho) > 0.5 * np.abs(fr["Nnet"])                 # space charge: under half the doping neutralised
    if sc.any():
        i0, i1 = np.where(sc)[0][[0, -1]]
        ax1.axvspan(y[i0], y[i1], color=PURPLE, alpha=0.13, lw=0)
        ax1.text((y[i0] + y[i1]) / 2, 0.9, "space charge", transform=ax1.get_xaxis_transform(), ha="center",
                 va="top", color=PURPLE, fontsize=9)
    ax1.plot(y, fr["Ec"], color=BLUE, lw=2.2, label="$E_c$")
    ax1.plot(y, fr["Ev"], color=RED, lw=2.2, label="$E_v$")
    ax1.plot(y, fr["Efn"], color=GREEN, lw=1.8, ls="--", label="$E_{Fn}$ (electrons)")
    ax1.plot(y, fr["Efp"], color=YELLOW, lw=1.8, ls="--", label="$E_{Fp}$ (holes)")
    lo = min(np.nanmin(f["Ev"]) for f in allf); hi = max(np.nanmax(f["Ec"]) for f in allf)
    ax1.set_ylim(lo - 0.15, hi + 0.55); ax1.set_xlim(y[0], y[-1])
    ax1.set_xlabel("depth (nm)   p side → n side", color=SUB, fontsize=10)
    ax1.set_ylabel("energy (eV)", color=SUB, fontsize=10)
    ax1.legend(loc="center right", fontsize=8.5, facecolor=PANEL, edgecolor=SUB, labelcolor=TEXT, ncol=2)
    kind = "reverse" if V < -1e-6 else ("forward" if V > 1e-6 else "equilibrium")
    ax1.set_title(f"Si p-n junction, anode at {V:+.2f} V ({kind})", color=TEXT, fontsize=12, loc="left")
    if V > 0.04:                                                 # the law of the junction
        split = float(np.nanmax(fr["Efn"] - fr["Efp"]))
        note = f"quasi-Fermi levels split by {split:.2f} eV:  n·p = nᵢ² exp(qV/kT) at the junction"
    elif V < -0.04:
        note = "reverse: n·p ≪ nᵢ², the space charge is swept free of carriers"
    else:
        note = "equilibrium: one Fermi level, n·p = nᵢ²"
    ax1.text(0.015, 0.975, note, transform=ax1.transAxes, ha="left", va="top", color=TEXT, fontsize=9)

    ax2.semilogy(y, fr["n"], color=GREEN, lw=2, label="n")
    ax2.semilogy(y, fr["p"], color=YELLOW, lw=2, label="p")
    ax2.set_ylim(1e0, 3e18); ax2.set_xlim(y[0], y[-1])
    ax2.set_ylabel("density (cm⁻³)", color=SUB, fontsize=9)
    ax2.set_xlabel("depth (nm)", color=SUB, fontsize=9)
    ax2.legend(loc="lower right", fontsize=8.5, facecolor=PANEL, edgecolor=SUB, labelcolor=TEXT, ncol=2)
    ax2.set_title("electrons and holes", color=TEXT, fontsize=10, loc="left")

    Vv = np.array([f["V"] for f in allf]); J = np.array([f["J"] for f in allf])
    ax3.plot(Vv, J, color=SUB, lw=1.5)
    ax3.plot([V], [fr["J"]], "o", color=BLUE, ms=8)
    ax3.set_xlabel("anode voltage (V)", color=SUB, fontsize=9)
    ax3.set_ylabel("J (A/cm²)", color=SUB, fontsize=9)
    ax3.set_title("current density", color=TEXT, fontsize=10, loc="left")
    ax3.set_xlim(Vv.min(), Vv.max())


def main(out):
    Vs = np.round(np.arange(-2.0, 0.7501, 0.05), 3)
    frames = solve_frames(Vs)
    fig = Figure(figsize=(9.6, 5.4), dpi=100, facecolor=BG)
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1.0], left=0.075, right=0.985, top=0.93, bottom=0.1,
                          hspace=0.42, wspace=0.22)
    axes = (fig.add_subplot(gs[:, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1]))
    imgs = []
    for fr in frames:
        frame(fr, frames, fig, axes)
        fig.canvas.draw()
        imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
    order = list(range(len(imgs))) + list(range(len(imgs) - 2, 0, -1))      # up and back down
    pal = imgs[-1].quantize(colors=96)
    q = [imgs[k].quantize(palette=pal, dither=Image.Dither.NONE) for k in order]
    dur = [90] * len(q)
    dur[0] = 1200; dur[len(imgs) - 1] = 1500
    q[0].save(out, save_all=True, append_images=q[1:], duration=dur, loop=0, optimize=True)
    print(f"{out}: {len(q)} frames, {os.path.getsize(out) / 1e6:.2f} MB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "pn_bias.gif"))
