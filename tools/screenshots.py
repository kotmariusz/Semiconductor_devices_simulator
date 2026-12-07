#!/usr/bin/env python3
"""Regenerate the screenshots of the README and the manual (docs/screenshots).

Starts the program, sets up each view as the README shows it, runs what has to
be solved and grabs the window.  It needs a display; on Linux without one:

    xvfb-run -a -s "-screen 0 1720x1050x24" python3 tools/screenshots.py

    python3 tools/screenshots.py                      # every shot
    python3 tools/screenshots.py cmos_transfer jfet_current
    python3 tools/screenshots.py --list
    python3 tools/screenshots.py --out /tmp/shots    # somewhere else

A fresh settings file is used (dark theme, default panels) and matplotlib's
own defaults (a matplotlibrc of this computer is ignored), so the pictures do
not depend on how the program was left, and every shot starts from the same
state (no pinned sweeps, 300 K, the dark theme).  Some shots solve 3-D
devices or run sweeps: all of them take about ten minutes on two cores (the
LDO sweep alone two).  The transient pictures are the plots alone, as File →
Export visible plot saves them.  The GIFs and the C-V picture are made
elsewhere (the Current tab's GIF export; docs/anim for the physics page).
"""
import argparse
import os
import sys
import tempfile
import time
import traceback

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
_TMP = tempfile.mkdtemp(prefix="semisim_shots_")
os.environ["HOME"] = _TMP                                   # a fresh settings file
os.environ["SEMISIM_SETTINGS"] = os.path.join(_TMP, "settings.json")
os.environ["MATPLOTLIBRC"] = _TMP                           # matplotlib's own defaults (fonts, dpi), not
os.environ["MPLCONFIGDIR"] = _TMP                           # a matplotlibrc of this computer

import main as M                                             # noqa: E402

SHOTS = {}


def shot(name, size=(1600, 900), window="main"):
    """Register a shot: f(app) sets the view up; the window is grabbed after
    (window "fig": f returns (figure, dpi) and the plot alone is saved)."""
    def deco(f):
        SHOTS[name] = (f, size, window)
        return f
    return deco


class Runner:
    def __init__(self):
        self.errors = []
        M.messagebox.showerror = lambda *a, **k: self.errors.append(("error",) + a)
        M.messagebox.showwarning = lambda *a, **k: self.errors.append(("warning",) + a)
        M.messagebox.showinfo = lambda *a, **k: None
        M.messagebox.askyesno = lambda *a, **k: True
        M.messagebox.askokcancel = lambda *a, **k: True
        self.app = M.App()
        self.app.report_callback_exception = lambda e, v, tb: self.errors.append(
            "".join(traceback.format_exception(e, v, tb)))

    def pump(self, t=0.3):
        end = time.time() + t
        while time.time() < end:
            self.app.update()
            time.sleep(0.02)

    def wait(self, tmax=3600):
        t0 = time.time()
        while self.app.busy and time.time() - t0 < tmax:
            self.pump(0.3)
        self.pump(0.6)

    def load(self, name):
        self.app._load(name)
        self.pump(0.5)

    def grab(self, widget, path, size):
        """Grab size (w, h) of the screen from the window's top left corner -
        for the main window that is the screen's corner (its geometry is +0+0),
        so the menu bar above the window's own area is in the picture."""
        widget.update_idletasks()
        self.pump(0.8)
        if widget is self.app:
            x, y = 0, 0
        else:
            x, y = widget.winfo_rootx(), widget.winfo_rooty()
        w, h = size
        try:
            from PIL import ImageGrab
            img = ImageGrab.grab(bbox=(x, y, x + w, y + h))
        except Exception:                                    # no ImageGrab back end: ImageMagick
            import subprocess
            raw = path + ".full.png"
            subprocess.run(["import", "-window", "root", raw], check=True)
            from PIL import Image
            img = Image.open(raw).crop((x, y, x + w, y + h))
            os.remove(raw)
        img.convert("RGB").save(path, optimize=True)


def nearest(vals, v):
    """Index of the value in vals nearest to v."""
    return min(range(len(vals)), key=lambda i: abs(float(vals[i]) - v))


def coords(app):
    """The solved mesh's node coordinates (nm) along x, y and z."""
    s = app.sol
    return [list(map(float, s[k])) for k in ("x", "y", "z")]


# ── the shots ────────────────────────────────────────────────────────────────
@shot("finfet_structure")
def _finfet(r):
    a = r.app
    r.load("FinFET (tapered, rounded fin)")
    a.sec_plane.set("YZ"); a.sec_mesh.set(True); a.sec_3d.set(True)
    a._sec_range(45.0); a._ddev()
    a.nb.select(a.td)


@shot("gaa_slicer")
def _gaa(r):
    a = r.app
    r.load("GAA nanowire FET (round)")
    a._run(); r.wait()
    a.nb.select(a.ts); r.pump(0.5)
    a.sl_axis.set("Z"); a.sl_qty.set("log10(n)")
    a.sl_pos.set(nearest(coords(a)[2], 10.7)); a._upd_slice()


@shot("jfet_current")
def _jfet(r):
    a = r.app
    r.load("n-JFET")
    a._run(); r.wait()
    a.nb.select(a.tc); r.pump(0.5)
    x, y, z = coords(a)
    a.cur_axis.set("X"); a.cur_n2d.set(40); a.cur_n3d.set(14)
    a.cur_p1.set(nearest(y, 0.)); a.cur_p2.set(nearest(z, 133.3))
    a._upd_curr_plot()


@shot("cmos_transfer")
def _cmos(r):
    a = r.app
    r.load("CMOS Inverter (0.25um)")
    a._sweep(); r.wait()
    a.nb.select(a.ti)


@shot("defects_structure")
def _defects(r):
    a = r.app
    r.load("Defects: leaky p-n junction (particle, void, dislocation)")
    a.dnb.select(3); r.pump(0.3)
    kids = a.dtree.get_children()
    if kids:
        a.dtree.selection_set(kids[0]); a.dtree.focus(kids[0]); a._loaddef()
    a.sec_plane.set("XY"); a.sec_mesh.set(True); a.sec_3d.set(True)
    a._sec_range(None); a._ddev()
    a.nb.select(a.td)


@shot("comb_bjt_structure")
def _comb(r):
    a = r.app
    r.load("RW: Si PNP power BJT 250V (MJ21193)")
    a.sec_plane.set("XZ"); a.sec_mesh.set(True); a.sec_3d.set(True)
    a._sec_range(1000.0); a._ddev()
    a.nb.select(a.td)


@shot("ldo_dropout")
def _ldo(r):
    a = r.app
    r.load("RW: Si lateral PNP LDO 1A (LM2940)")
    a._sweep(); r.wait()
    a.nb.select(a.ti)


@shot("kirk_ab_iv")
def _kirk(r):
    a = r.app
    r.load("BJT effects: Kirk effect (f_T vs I_C)")
    a._ab_win(); r.pump(0.5)
    for slot, lab in (("A", "collector 1e16 (early Kirk)"), ("B", "collector 1e17 (late Kirk)")):
        a.ab_var.set(lab); a._ab_variant(slot); r.pump(0.3)
    a._ab_run(); r.wait()
    try:
        a._ab_top.destroy()
    except Exception:
        pass
    a.nb.select(a.ti); a._plot_iv()


@shot("crowding_current")
def _crowding(r):
    a = r.app
    r.load("BJT effects: emitter current crowding")
    a._run(); r.wait()
    a.nb.select(a.tc); r.pump(0.5)
    x, y, z = coords(a)
    a.cur_axis.set("X"); a.cur_n2d.set(22); a.cur_n3d.set(8)
    a.cur_p1.set(nearest(y, 0.)); a.cur_p2.set(nearest(z, 1000.))
    a._prof_choices()
    vals = [v for v in a.cb_prof["values"] if v.startswith("Emitter")]
    if vals:
        a.cur_prof.set(vals[0]); a._prof_pick()
    else:
        a._upd_curr_plot()


@shot("current_structure")
def _fin_current(r):
    a = r.app
    r.load("FinFET (bulk tri-gate)")
    a._run(); r.wait()
    a.nb.select(a.tc); r.pump(0.5)
    x, y, z = coords(a)
    a.cur_axis.set("X"); a.cur_n2d.set(22); a.cur_n3d.set(8)
    a.cur_p1.set(nearest(y, 7.4)); a.cur_p2.set(nearest(z, 20.7))
    a.cur_bg.set("|J| + structure"); a.cur_st3.set(True); a.cur_sa.set(0.22)
    a._upd_curr_plot()


@shot("param_table", size=(1600, 1000))
def _ptable(r):
    a = r.app
    r.load("NMOS")
    gate = next(d for d, k in a._gmap.items() if "Gate" in d)  # the transfer curve I_D(V_G)
    a.iv_tgt.set(gate); a.ivS.set(0.0); a.ivE.set(1.5); a.ivN.set(16)
    for T in (300., 350., 400.):
        a.T.set(T); a._sweep(); r.wait()
        if T < 400.:
            a._pin_sweep(); a.pins[-1]["name"] = f"{T:.0f} K"
    if a._drawer_on:
        a._toggle_drawer()
    a.nb.select(a.ti); a._plot_iv(); r.pump(0.5)
    a._ptab_docked(); r.pump(0.5)                         # the table under the plots
    a.ptab_ref.set("300 K"); a.ptab_mode.set("Values and differences"); a._ptab_fill()
    a.update_idletasks(); a.iv_pw.sashpos(0, int(0.56 * a.iv_pw.winfo_height()))
    r.pump(0.8)


@shot("compare_mosfet_doping", size=(1600, 1000), window="cmp")
def _cmp_mos(r):
    a = r.app
    a._cmp_win(); r.pump(0.5)
    a._cmp_top.geometry("1600x1000+0+0"); r.pump(0.3)
    a._cmp_example(os.path.join(M.CMP_EXAMPLES, "si_mosfets_doping.json")); r.pump(1.0)
    a.cmp_view.set("maps"); a.cmp_qty.set("electric field |E|"); a.cmp_same.set(True); a.cmp_eq.set(True)
    a._cmp_view_changed(); r.pump(1.0)


@shot("short_channel_grid", size=(1720, 1000), window="cmp")
def _cmp_sce(r):
    a = r.app
    a._cmp_win(); r.pump(0.5)
    a._cmp_top.geometry("1720x1000+0+0"); r.pump(0.3)
    a._cmp_example(os.path.join(M.CMP_EXAMPLES, "short_channel_planar_finfet_gaa.json")); r.pump(1.5)
    a.cmp_view.set("depletion"); a._cmp_view_changed(); r.pump(1.5)


@shot("bjt_design_grid", size=(1720, 1000), window="cmp")
def _cmp_bjt(r):
    a = r.app
    a._cmp_win(); r.pump(0.5)
    a._cmp_top.geometry("1720x1000+0+0"); r.pump(0.3)
    a._cmp_bjt_open(); r.pump(1.5)


@shot("bjt_design_maps", size=(1720, 1000), window="cmp")
def _cmp_bjt_maps(r):
    a = r.app
    a._cmp_win(); r.pump(0.5)
    a._cmp_top.geometry("1720x1000+0+0"); r.pump(0.3)
    a._cmp_bjt_open(); r.pump(1.0)
    a.cmp_view.set("bjt_maps"); a._cmp_view_changed(); r.pump(1.5)


@shot("circuit_double_pulse", size=(1600, 1000))
def _dpt(r):
    a = r.app
    r.load("Circuit: double-pulse test, PiN as the DUT")
    a.nb.select(a.tsw) if hasattr(a, "tsw") else None
    a._sweep(); r.wait()
    a.nb.select(a.tt); r.pump(1.0)


@shot("ac_nmos", size=(1600, 900))
def _ac(r):
    a = r.app
    r.load("NMOS")
    a.run_mode.set("ac"); a._run_mode_changed(); r.pump(0.3)
    disp = {a._gmap[k]: k for k in a._gmap}
    a.ac_in.set(disp["Gate"]); a.ac_out.set(disp["Drain"])
    a.ac_f0.set("1e8"); a.ac_f1.set("1e12"); a.ac_ppd.set("4")
    a._sweep(); r.wait()
    a.nb.select(a.ta); a.dnb.select(5); r.pump(1.0)            # the drawer on its Sweep page (the AC form)


@shot("selfheat_irlz44n", size=(1600, 900))
def _selfheat(r):
    a = r.app
    r.load("Self-heating: Si power MOSFET on-state (IRLZ44N)")    # (self-heating on, Drain on 0.2 K·cm²/W)
    a._run(); r.wait()
    a.nb.select(a.ts); a.sl_qty.set("lattice T"); a._upd_slice(); r.pump(0.6)
    a.dnb.select(4); r.pump(0.4)                                # the drawer on its Solver page, scrolled to the switch
    sf = a.dnb.nametowidget(a.dnb.tabs()[4])

    def walk(w):
        for c in w.winfo_children():
            yield c
            yield from walk(c)
    cb = next((w for w in walk(sf) if isinstance(w, M.ttk.Checkbutton) and "Self-heating" in str(w.cget("text"))), None)
    if cb is not None and hasattr(sf, "canvas"):
        y = cb.winfo_rooty() - sf.inner.winfo_rooty()
        sf.canvas.yview_moveto(max(0., (y - sf.canvas.winfo_height() / 3) / max(1, sf.inner.winfo_height())))
    r.pump(0.8)


@shot("failed_run", size=(1600, 900))
def _failed(r):
    a = r.app
    r.load("PN Diode")
    a.m_ii.set(True); r.pump(0.2)                               # impact ionisation on (Solver page)
    a.cons[0].V = -25.0                                         # past the 20.8 V breakdown: no steady state
    a._run(); r.wait()
    a.nb.select(a.tb); r.pump(0.6)                              # Bands, with the red strip above
    a.geometry("1600x870+0+0"); r.pump(0.8)                     # the red status bar inside the picture too


@shot("light_theme", size=(1500, 900))
def _light(r):
    a = r.app
    a._set_theme("Light"); r.pump(0.8)
    r.load("PN Diode")
    a._run(); r.wait()
    a.nb.select(a.tb); r.pump(0.5)


# ── plots alone, as File → Export visible plot (and the Compare window's PNG…) save them ──
def export(fig, redraw, size_in, dpi):
    """Redraw a plot at a set size; main() saves it at this dpi."""
    fig.set_size_inches(*size_in, forward=False)
    redraw()
    return fig, dpi


@shot("transient_reverse_recovery", window="fig")
def _tr_rr(r):
    a = r.app
    r.load("Transient: Si PiN reverse recovery (t_rr)")
    a._sweep(); r.wait()
    snaps = a.trd["R"]["snaps"]
    k = min(range(len(snaps)), key=lambda i: abs(snaps[i][0] - 713e-9))   # the plasma being swept out
    a.tr_scale.set(k); a._tr_slider(k); r.pump(0.5)
    a.nb.select(a.tt); r.pump(0.5)
    return export(a.ftr, a._plot_tr, (10.6, 7.9), 100)


@shot("transient_stabilized_cycles", window="fig")
def _tr_sc(r):
    a = r.app
    r.load("Transient: Si PiN half-wave rectifier with capacitor")
    a._sweep(); r.wait()
    a.nb.select(a.tt); r.pump(0.5)
    return export(a.ftr, a._plot_tr, (10.6, 7.9), 90)


@shot("transient_rectifier_grid", window="fig")
def _tr_grid(r):
    a = r.app
    a._cmp_win(); r.pump(0.5)
    a._cmp_top.geometry("1600x1000+0+0"); r.pump(0.3)
    a._cmp_example(os.path.join(M.CMP_EXAMPLES, "pin_rectifier_frequency_lifetime.json")); r.pump(1.0)
    a.cmp_view.set("curves"); a.cmp_overlay.set(False); a._cmp_view_changed(); r.pump(1.0)
    return export(a._cmp_fig, a._cmp_draw, (14.3, 6.3), 150)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("names", nargs="*", help="shots to make (default: all)")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "screenshots"))
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args(argv)
    if a.list:
        print("\n".join(SHOTS))
        return 0
    names = a.names or list(SHOTS)
    bad = [n for n in names if n not in SHOTS]
    if bad:
        print("unknown:", ", ".join(bad), "- see --list")
        return 2
    os.makedirs(a.out, exist_ok=True)
    r = Runner()
    fails = 0
    for n in names:
        f, size, window = SHOTS[n]
        t0 = time.time()
        r.errors.clear()
        try:
            r.app.geometry(f"{size[0]}x{size[1]}+0+0"); r.pump(0.6)
            r.app.dnb.select(0)                                  # the drawer on its Device page
            r.app.run_mode.set("sweep"); r.app._run_mode_changed()   # (an AC shot leaves its mode, a self-heating one its switch)
            r.app.sh_on.set(False); r.app.sh_sinks.set(""); r.pump(0.2)
            res = f(r)
            if window == "fig":                                  # a plot alone
                fig, dpi = res
                fig.savefig(os.path.join(a.out, n + ".png"), dpi=dpi, facecolor=M.C["bg"])
            else:
                r.pump(1.0)
                w = r.app._cmp_top if window == "cmp" else r.app
                r.grab(w, os.path.join(a.out, n + ".png"), size)
            print(f"{n}: {time.time() - t0:.0f} s" + (f"  (messages: {r.errors[:2]})" if r.errors else ""), flush=True)
        except Exception:
            fails += 1
            print(f"{n}: FAILED\n{traceback.format_exc()}", flush=True)
        finally:
            r.app._ptab_clear()
            for t in ("_cmp_top", "_ab_top", "_pin_top"):
                top = getattr(r.app, t, None)
                try:
                    if top is not None and top.winfo_exists():
                        top.destroy()
                except Exception:
                    pass
            if not r.app._drawer_on:
                r.app._toggle_drawer()
            if M.THEME_NOW[0] != "Dark":
                r.app._set_theme("Dark")
            if r.app.pins:                                       # no pinned sweeps carried into the next shot
                r.app.pins = []
                r.app._pins_fill()
            r.app.T.set(300.0)                                   # nor a temperature
            r.pump(0.3)
    r.app.destroy()
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
