"""Reverse recovery of a silicon PiN diode, solved by the transient core:
the animation of docs/PHYSICS.md (docs/anim/reverse_recovery.gif).

    python3 docs/anim/reverse_recovery.py [out.gif]

The template 'Transient: Si PiN reverse recovery (t_rr)' as it comes: a
600 V PiN diode (10 mm^2, lifetime 1 us) carries ~10 A, then the source
ramps to -300 V (the first 2 us of the template's run).  The run keeps the solved state (potential and both
quasi-Fermi potentials of every node) at evenly spaced moments; every frame
puts one of them back into the core and draws the electron and hole
densities across the diode under the current waveform.  Needs NumPy,
Matplotlib and Pillow (as the program).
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
NAME = "Transient: Si PiN reverse recovery (t_rr)"


def run(nsnap):
    d, _ = A.load_device(NAME)
    t, solver, models, T, graded = A.unpack(d)
    M.setup_device(t, solver=solver, models=models, T=T, graded=graded)
    if not M.api_resolve():
        raise RuntimeError("the DC start does not converge")
    s = M.tr_settings(d.get("transient"))
    s["t_end"] = 2e-6                                          # the turn-off and the recovery (the template: 6 us)
    s["dtmax"] = 3e-8                                          # the template's longest step (its t_end / 200)
    R = M.run_transient_dev(t["cons"], s, (t["Lx"], t["Ly"], t["Lz"]), d.get("power"), nsnap=nsnap)
    frames = []
    tt = np.asarray(R["t"], float); VV = np.asarray(R["V"], float)
    for ts, st in R["snaps"]:
        i = int(np.argmin(np.abs(tt - ts)))
        for c, V in enumerate(VV[i]):
            M.api_setV(c, float(V))
        if not M.set_state(st):
            raise RuntimeError("the core did not take a snapshot")
        p = M.pull()
        kz, kx = p["Nz"] // 2, p["Nx"] // 2
        frames.append(dict(t=float(ts), y=np.asarray(p["y"], float) * 1e-3,
                           n=np.asarray(p["n"])[kz, :, kx].copy(), p=np.asarray(p["p"])[kz, :, kx].copy()))
    return R, frames


def draw(fr, R, fig, axes):
    a1, a2 = axes
    for ax in (a1, a2):
        ax.clear(); ax.set_facecolor(PANEL)
        ax.tick_params(colors=SUB, labelsize=9)
        for sp in ax.spines.values():
            sp.set_color(SUB)
        ax.grid(alpha=0.18, color=SUB)
    m = float(R["m"]); tg = list(R["tgt"]); met = R["metrics"]
    t = np.asarray(R["t"], float) * 1e6
    I = np.asarray(R["I"], float)[:, tg].sum(axis=1) * m
    V = np.asarray(R["V"], float)[:, tg[0]]
    now = fr["t"] * 1e6
    a1.plot(t, I, color=BLUE, lw=2, label="diode current")
    a1.axhline(0, color=SUB, lw=0.8)
    a1.axvline(now, color=YELLOW, lw=1.5)
    k = int(np.argmin(np.abs(t - now)))
    a1.plot([now], [I[k]], "o", color=YELLOW, ms=7)
    a1.set_ylabel("current (A)", color=BLUE, fontsize=10)
    a1.set_xlabel("time (µs)", color=SUB, fontsize=9)
    a1.set_xlim(t[0], t[-1])
    b = a1.twinx(); b.set_facecolor("none")
    b.plot(t, V, color=PURPLE, lw=1.4, ls="--", label="diode voltage")
    b.set_ylabel("voltage (V)", color=PURPLE, fontsize=10)
    b.tick_params(colors=SUB, labelsize=9)
    for sp in b.spines.values():
        sp.set_color(SUB)
    h = [l for l in a1.get_lines()[:1]] + b.get_lines()
    a1.legend(h, [x.get_label() for x in h], loc="lower left", fontsize=8.5, facecolor=PANEL, edgecolor=SUB,
              labelcolor=TEXT)
    txt = (f"I_RM = {met['IRM']:.1f} A   t_rr = {met['trr'] * 1e9:.0f} ns   Q_rr = {met['Qrr'] * 1e6:.2f} µC"
           if "trr" in met else "")
    a1.set_title(f"Si PiN diode, 600 V, τ = 1 µs: reverse recovery      {txt}", color=TEXT, fontsize=11,
                 loc="left")
    fig._twin = b

    y = fr["y"]
    for (y0, y1, lab, col) in ((0, 5, "p+", RED), (5, 65, "n− drift", BLUE), (65, 70, "n+", BLUE)):
        a2.axvspan(y0, y1, color=col, alpha=0.07 if lab == "n− drift" else 0.16, lw=0)
        a2.text((y0 + y1) / 2, 0.03, lab, transform=a2.get_xaxis_transform(), ha="center", va="bottom",
                color=SUB, fontsize=9)
    a2.semilogy(y, fr["n"], color=GREEN, lw=2, label="electrons n")
    a2.semilogy(y, fr["p"], color=YELLOW, lw=2, label="holes p")
    a2.axhline(1e14, color=SUB, lw=0.8, ls=":")
    a2.text(35, 1.3e14, "drift doping 1e14", color=SUB, fontsize=8, ha="center", va="bottom")
    a2.set_ylim(1e8, 5e19); a2.set_xlim(y[0], y[-1])
    a2.set_xlabel("depth (µm)", color=SUB, fontsize=9)
    a2.set_ylabel("density (cm⁻³)", color=SUB, fontsize=10)
    a2.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=8.5, frameon=False, labelcolor=TEXT, ncol=2,
              borderaxespad=0.1)
    a2.set_title(f"the stored electron-hole plasma at t = {now:.2f} µs", color=TEXT, fontsize=10, loc="left")


def main(out):
    R, frames = run(nsnap=100)
    met = R["metrics"]
    print("metrics:", {k: met[k] for k in ("IF", "IRM", "trr", "Qrr", "S") if k in met})
    fig = Figure(figsize=(9.6, 5.4), dpi=100, facecolor=BG)
    FigureCanvasAgg(fig)
    gs = fig.add_gridspec(2, 1, left=0.085, right=0.915, top=0.93, bottom=0.09, hspace=0.42)
    axes = (fig.add_subplot(gs[0]), fig.add_subplot(gs[1]))
    imgs = []
    for fr in frames:
        if getattr(fig, "_twin", None) is not None:
            fig._twin.remove(); fig._twin = None
        draw(fr, R, fig, axes)
        fig.canvas.draw()
        imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
    pal = imgs[len(imgs) // 2].quantize(colors=96)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in imgs]
    dur = [110] * len(q); dur[0] = 1000; dur[-1] = 2000
    q[0].save(out, save_all=True, append_images=q[1:], duration=dur, loop=0, optimize=True)
    print(f"{out}: {len(q)} frames, {os.path.getsize(out) / 1e6:.2f} MB")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else
         os.path.join(os.path.dirname(os.path.abspath(__file__)), "reverse_recovery.gif"))
