#!/usr/bin/env python3
"""GUI smoke test: opens the main window, solves two templates, visits every
tab, changes the arrow density of the Current tab, hides and shows every
panel, uses the Layers window (per-part opacity) and the structure under the
current arrows, pins a sweep and runs an A/B compare of two template
variants, fills the parameter table (copy, CSV), toggles the editor panel,
fill-screen, the text size, Help and About, shows a failed run (the red
strip, Trace breakdown, a thermal runaway), then quits.  Fails on any
exception or error dialog.  Needs a display (Linux CI: xvfb-run).

    python3 tests/gui_smoke.py            # as the platform draws it
    python3 tests/gui_smoke.py --flat     # with the macOS-style label buttons
"""
import os, sys, time, tempfile, traceback

for _s in (sys.stdout, sys.stderr):        # a Windows console may not be UTF-8
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if "--flat" in sys.argv:
    os.environ["SEMISIM_FLAT_BUTTONS"] = "1"
TMP = tempfile.mkdtemp(prefix="semisim_smoke_")                  # every file the test writes
os.environ["HOME"] = TMP                                         # fresh settings file (Linux, macOS)
os.environ["SEMISIM_SETTINGS"] = os.path.join(TMP, "settings.json")   # ... and on Windows
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import main as M  # noqa: E402
import numpy as np  # noqa: E402

ERRORS = []
M.messagebox.showerror = lambda *a, **k: ERRORS.append(("error dialog",) + a)
M.messagebox.showwarning = lambda *a, **k: print("warning dialog:", a, flush=True)
M.messagebox.showinfo = lambda *a, **k: print("info dialog:", a, flush=True)
M.messagebox.askyesno = lambda *a, **k: True
M.messagebox.askyesnocancel = lambda *a, **k: False

app = M.App()
_orig_report = app.report_callback_exception
def report(exc, val, tb):
    ERRORS.append(("callback exception", "".join(traceback.format_exception(exc, val, tb))))
    _orig_report(exc, val, tb)
app.report_callback_exception = report


def pump(t=0.3):
    end = time.time() + t
    while time.time() < end:
        app.update(); time.sleep(0.02)


def wait(tmax=300):
    t0 = time.time()
    while app.busy and time.time() - t0 < tmax:
        pump(0.3)
    assert not app.busy, "solver did not finish"
    pump(0.8)


ONLY = os.environ.get("SEMISIM_SMOKE_ONLY", "")             # run only the steps whose name contains this


def step(name, fn):
    if ONLY and not any(o.strip().lower() in name.lower() for o in ONLY.split("|")):
        return
    t0 = time.time(); n0 = len(ERRORS)
    fn()
    print(f"  ok  {name} ({time.time() - t0:.1f} s)", flush=True)
    for e in ERRORS[n0:]:                    # (where an error dialog or a callback exception came from)
        print(f"  !!  during this step: {str(e)[:300]}", flush=True)


try:
    pump(1.0)
    print(f"windowing system: {app.tk.call('tk', 'windowingsystem')}, Tk {app.tk.call('info', 'patchlevel')}, "
          f"flat buttons: {M.FLAT_BUTTONS}, core: {M._SO}", flush=True)

    def diode():
        app._load("PN Diode"); pump(0.5); app._run(); wait()
        assert "CONVERGED" in app.sv.get() and "NOT" not in app.sv.get(), app.sv.get()
    step("PN diode solves", diode)

    def physics_check():                 # Analysis → Check the device's physics (semiagent.py), and a family device
        import json
        import semiagent as SA
        app._load("NMOS"); pump(0.3)
        app._physics_check(); pump(0.5)
        title, text = app._last_report
        assert title.startswith("Check the device's physics") and "Gates" in text and "Junctions" in text, title
        d = SA.new_device("pn", bias=0.5)
        p = os.path.join(TMP, "agent_pn.json")
        with open(p, "w", encoding="utf-8") as f: json.dump(d, f)
        M.filedialog.askopenfilename = lambda *a, **k: p
        app._open_device(); pump(0.3)
        assert "made by semiagent" in app.t_doc.get("1.0", "end") and app.tdesc, "device description"
        assert app._device_json()["desc"] == d["desc"]
        app._run(); wait()
        assert "CONVERGED" in app.sv.get() and "NOT" not in app.sv.get(), app.sv.get()
        app._load("PN Diode"); pump(0.3)
        assert app.tdesc == "" and "desc" not in app._device_json()
        app._run(); wait()                      # the next steps look at the PN diode's solution
    step("Analysis → Check the device's physics; a device made by semiagent.py opens and solves", physics_check)

    def tabs():
        for i in range(len(app._TABS)):
            app.nb.select(i); pump(0.6)
        for q in ("net doping", "ionised doping", "trapped charge"):     # 3-D slicer maps
            app.sl_qty.set(q); app._upd_slice(); pump(0.2)
    step("every plot tab draws", tabs)

    def arrows():
        app.nb.select(app.tc); pump(0.5)
        for n2, n3 in ((40, 16), (90, 30), (6, 2), (22, 8)):
            app.cur_n2d.set(n2); app.cur_n3d.set(n3); app._arrows_changed(); pump(0.6)
            app._upd_curr_plot(); pump(0.6)
            q3 = [a for a in app.fc.axes if getattr(a, "name", "") == "3d"]
            assert q3 and "arrows" in q3[0].get_title(), "3-D arrow title"
        app.cur_n2d.set(999); app._arrows_changed(); pump(0.4)
        assert app._arrow_n()[0] == M.ARROWS_2D[1], app._arrow_n()
        app.cur_n2d.set(22); app._arrows_changed(); pump(0.4)
    step("Current tab arrow density", arrows)

    def flow():                                  # what flows, threshold, flowlines, log map, animation, GIF
        app.nb.select(app.tc); pump(0.4)
        for fld in M.CUR_FIELDS:
            app.cur_field.set(fld); app.cur_thr.set("1 %"); app.cur_lines.set(True); app.cur_log.set(True)
            app._upd_curr_plot(); pump(0.5)
            maps = [a for a in app.fc.axes if "plane" in a.get_title()]
            assert maps and any("flowlines" in t.get_text() or "streamlines" in t.get_text() for t in maps[0].texts), fld
        app.cur_field.set("current J"); app._anim_toggle(); pump(1.5)
        assert app._anim is not None and app._anim_art is not None and app._anim_bg is not None, "animation running"
        P0 = app._anim.P.copy(); pump(0.6)
        assert np.abs(app._anim.P - P0).max() > 0, "particles move"
        app._anim_toggle(); pump(0.3); assert not app._anim_on and app._anim is None
        gif = os.path.join(TMP, "flow.gif")
        app._anim_gif(path=gif, frames=8); pump(0.3)
        from PIL import Image
        with Image.open(gif) as im:
            assert im.n_frames == 8, im.n_frames
            cols = set()                         # one palette for all frames: the colour scale cannot drift
            for k in range(im.n_frames):
                im.seek(k); cols |= set(map(tuple, np.asarray(im.convert("RGB")).reshape(-1, 3)[::7].tolist()))
            assert len(cols) <= M.GIF_COLORS, len(cols)
        app.cur_thr.set("off"); app.cur_lines.set(False); app.cur_log.set(False); app._upd_curr_plot(); pump(0.3)
        # the 3-D view animated alone, turned while it runs, and saved as a GIF
        vis0 = {k: v.get() for k, v in app.pv["tc"].items()}
        for k in app.pv["tc"]: app.pv["tc"][k].set(k == "3d")
        app.cur_anim3.set(True); app._anim_toggle(); pump(1.5)
        ok2, ok3 = app._anim_ready(); assert ok3 and not ok2, (ok2, ok3)
        Q0 = app._anim3.P.copy(); pump(0.6)
        assert np.abs(app._anim3.P - Q0).max() > 0, "3-D particles move"
        app._anim3_ax.view_init(elev=30, azim=-40); app.cvc.draw(); pump(0.6)
        assert app._anim_ready()[1], "3-D background kept after a turn"
        app._anim_toggle(); pump(0.3); assert app._anim3 is None and app._anim3_art is None
        app._anim_gif(path=gif, frames=6); pump(0.3)
        with Image.open(gif) as im: assert im.n_frames == 6, im.n_frames
        for k, v in vis0.items(): app.pv["tc"][k].set(v)
        app._upd_curr_plot(); pump(0.3)
    step("Current tab: electron / hole flow, threshold, flowlines, animation (map and 3-D), GIF", flow)

    def defects3d():                             # the defects of the solved device in the 3-D current view
        app._load("Defects: leaky p-n junction (particle, void, dislocation)"); pump(0.4); app._run(); wait()
        app.nb.select(app.tc); pump(0.3)
        vis0 = {k: v.get() for k, v in app.pv["tc"].items()}
        for k in app.pv["tc"]: app.pv["tc"][k].set(k == "3d")
        app._upd_curr_plot(); pump(0.6)
        a3 = [a for a in app.fc.axes if hasattr(a, "get_zlim")][0]
        assert "3 defects" in a3.get_title(), a3.get_title()
        app.lay_def.set(False); app._lay_redraw(); pump(0.6)
        a3 = [a for a in app.fc.axes if hasattr(a, "get_zlim")][0]
        assert "defect" not in a3.get_title(), a3.get_title()
        app.lay_def.set(True)
        for k, v in vis0.items(): app.pv["tc"][k].set(v)
        app._load("PN Diode"); pump(0.4); app._run(); wait()
    step("defects shown in the 3-D current view (Layers → Defects)", defects3d)

    def mosfet():                                # C-V sweep, capacitances and on-resistance tools, R_DS(on)
        app._load("RW: Si MOSFET 55V (IRLZ44N)"); pump(0.5)
        disp = {v: k for k, v in app._gmap.items()}
        for c in app.cons:
            if c.bc == 2: c.V = 0.
        app.iv_tgt.set(disp["Drain"]); app.ivS.set(0.); app.ivE.set(20.); app.ivN.set(3); app.iv_cap.set(True)
        app._sweep(); wait()
        R = app.ivd["R"]; assert "K" in R and np.isfinite(R["K"]).all(), "capacitance matrices"
        assert any(a.get_title().startswith("Capacitances") for a in app.fiv.axes), "C-V panel"
        par = app.res_par.get("1.0", "end"); assert "C_iss" in par and "C_rss" in par and "C_o(tr)" in par, par
        app._cap_here(); wait(); assert "C_iss" in app._last_report[1], app._last_report
        app.iv_capf.set("1e6"); app.ivN.set(2); app._sweep(); wait()          # 0.3.0: the C-V at 1 MHz (small-signal AC)
        R = app.ivd["R"]; assert "K" in R and np.isfinite(R["K"]).all(), "HF capacitance matrices"
        par = app.res_par.get("1.0", "end"); assert "small-signal capacitances at 1 MHz" in par, par[-400:]
        app.iv_capf.set("0"); app.iv_cap.set(False)
        for c in app.cons:
            if c.bc == 2: c.V = 5.
        app.ivS.set(0.); app.ivE.set(0.4); app.ivN.set(3); app._sweep(); wait()
        assert "R_DS(on)" in app.res_par.get("1.0", "end"), app.res_par.get("1.0", "end")
        app._ron_here(); pump(0.3); assert "R_i" in app._last_report[1] and "n epi" in app._last_report[1], app._last_report
    step("MOSFET: C-V sweep (C_iss, C_oss, C_rss), Analysis menu, R_DS(on)", mosfet)

    def nmos_sweep():
        app._load("NMOS"); pump(0.5)
        app.ivN.set(6); app._sweep(); wait()
        app.nb.select(app.ti); pump(0.8)
    step("NMOS short sweep", nmos_sweep)

    def ac():                            # small-signal AC: a two-port (f_T, f_max) and a one-port, CSV, panels
        app._load("NMOS"); pump(0.5)
        app.run_mode.set("ac"); app._run_mode_changed(); pump(0.2)
        disp = {app._gmap[d]: d for d in app._gmap}
        app.ac_in.set(disp["Gate"]); app.ac_out.set(disp["Drain"]); app.ac_f0.set("1e8"); app.ac_f1.set("1e12")
        app.ac_ppd.set("1"); app._sweep(); wait()
        R = app.acd["R"]; assert R["m"]["kind"] == "two" and R["m"]["fT"] and R["m"]["fT"] > 1e9, R["m"].get("fT")
        assert "f_T" in app.sv.get(), app.sv.get()
        fn = os.path.join(TMP, "ac.csv"); M.filedialog.asksaveasfilename = lambda *a, **k: fn
        app._ac_csv(); assert open(fn).read().count("\n") == len(R["f"]) + 2
        for key, _ in app._PANELS["ta"]:
            app.pv["ta"][key].set(False); app._plot_ac(); pump(0.1); app.pv["ta"][key].set(True)
        app._plot_ac(); pump(0.2)
        png = os.path.join(TMP, "ac.png"); M.filedialog.asksaveasfilename = lambda *a, **k: png
        app.nb.select(app.ta); pump(0.2); app._xplt(); assert os.path.getsize(png) > 10000   # File → Export visible plot
        app.ac_out.set(M.AC_ONEPORT); app._sweep(); wait()
        assert app.acd["R"]["m"]["kind"] == "one" and np.all(app.acd["R"]["m"]["C"] > 0)
        js = app._device_json(); assert js["run"] == "ac" and js["ac"]["inp"] == "Gate", js.get("ac")
        app.run_mode.set("sweep"); app._run_mode_changed()
    step("small-signal AC: NMOS gate → drain (f_T, f_max), CSV, panels, one-port, device file", ac)

    def light():                         # a solar cell under AM1.5G: J_sc, V_oc, FF, efficiency; the light map
        app._load("Si Solar"); pump(0.5)
        assert app.lt_on.get() and app._light()["spectrum"] == "AM1.5G", app._light()
        app._sweep(); wait()
        txt = app.res_par.get("1.0", "end")
        assert "J_sc" in txt and "V_oc" in txt and "efficiency" in txt, txt
        assert (app.ivd.get("light") or {}).get("on"), app.ivd.get("light")
        app.nb.select(app.ts); pump(0.3)
        app.sl_qty.set("log10 G light"); app._upd_slice(); pump(0.5)
        app.lt_on.set(False); app._sweep(); wait()            # dark: no solar numbers
        assert "J_sc" not in app.res_par.get("1.0", "end")
    step("light: a solar cell under AM1.5G (J_sc, V_oc, FF, efficiency), the light map, dark again", light)

    def zener():                         # band-to-band tunnelling + avalanche: the 5.1 V Zener's voltage at I_ZT
        app._load("RW: Si Zener 5.1V (1N4733A)"); pump(0.5)
        assert app.m_btb.get() and app.m_ii.get()
        app._sweep(); wait()
        txt = app.res_par.get("1.0", "end")
        assert "BV" in txt or "breakdown" in txt.lower(), txt
    step("band-to-band tunnelling: the 5.1 V Zener template's sweep and its breakdown", zener)

    def snapback():                      # current drive: the BV_CES transistor snaps back; arc length; a load line
        app._load("Snapback: NPN, base shorted to emitter (current drive)"); pump(0.5)
        assert app.iv_drive.get() == "current" and app.m_ii.get(), app.iv_drive.get()
        app._sweep(); wait()
        txt = app.res_par.get("1.0", "end")
        assert "Snapback: trigger" in txt and "holding" in txt, txt
        assert (app.ivd.get("drive") or "") == "current", app.ivd.get("drive")
        app.iv_drive.set("arc length"); app.ivN.set(12); app.iv_I1.set(1e-9); app._sweep(); wait()
        assert len(app.ivd["R"]["V"]) >= 10 and app.ivd.get("drive") == "arc length", len(app.ivd["R"]["V"])
        app._load("PN Diode"); pump(0.4)
        app.iv_drive.set("load line"); app.iv_R.set(1e9); app.ivS.set(0.); app.ivE.set(1.); app.ivN.set(5)
        app._sweep(); wait()
        assert "Load line" in app.res_par.get("1.0", "end"), app.res_par.get("1.0", "end")
        app.iv_drive.set("voltage")
    step("current drive: the snapback template (trigger, holding), arc length, a load line", snapback)

    def trapdyn():                       # the trap-dynamics switch reaches the core's model bits and the device file
        app._load("Defects: leaky p-n junction (particle, void, dislocation)"); pump(0.4)
        assert not app.m_trd.get()
        app.m_trd.set(True); assert app._models() & M.M_TRD
        d = app._device_json(); assert d["solver"].get("trapdyn") is True, d["solver"]
        app.m_trd.set(False)
    step("trap dynamics: the Solver page switch, the model bit and the device file", trapdyn)

    def fd_selfheat():                   # 0.3.0: Fermi-Dirac switch; self-heating of the bias point, the T map, the file
        app._load("NMOS"); pump(0.4)
        app.m_fd.set(True); assert app._models() & M.M_FD
        d = app._device_json(); assert d["solver"].get("fermi_dirac") is True, d["solver"]
        app.m_fd.set(False)
        app.sh_on.set(True); app.sh_sinks.set("Bulk=0")
        app._run(); wait()
        log = app.res_log.get("1.0", "end"); assert "Self-heating: P =" in log and "T_max" in log, log[-500:]
        assert app.sol is not None and app.sol.get("Tlat") is not None and app.sol["Tlat"].max() > 300.5, "T map"
        app.nb.select(app.ts); app.sl_qty.set("lattice T"); app._upd_slice(); pump(0.4)
        d = app._device_json(); assert d["solver"]["selfheat"] == {"on": True, "sinks": {"Bulk": 0.0}}, d["solver"]
        app.sh_on.set(False); app.sh_sinks.set("")
    step("Fermi-Dirac switch; self-heating of the bias point, the lattice-T slice, the device file", fd_selfheat)

    def failed_run():                    # 0.3.0: a failed run - the red strip, the status bar, Trace breakdown
        app._load("PN Diode"); pump(0.4)
        app.m_ii.set(True); app.cons[0].V = -25.0                 # past its 20.8 V breakdown: no steady state
        app._run(); wait()
        assert app.banner.winfo_ismapped() and app._st_kind == "fail", (app._st_kind, app.sv.get())
        assert app.ban_act.winfo_ismapped() and "Trace breakdown" in app.ban_act.cget("text"), app.ban_lbl.cget("text")
        assert "NOT converged" in app._nc_text, app._nc_text
        app.nb.select(app.tb); pump(0.3)                          # a solution plot with its badge
        app.ban_act.invoke(); wait()                              # the current-driven sweep through the breakdown
        R = (app.ivd or {}).get("R") or {}
        assert len(R.get("V", [])) > 5 and all(R.get("conv", [])), R.get("conv")
        assert not app.banner.winfo_ismapped() and app._st_kind is None, (app._st_kind, app.sv.get())
        app._load("Self-heating: NPN at fixed V_BE, thermal runaway"); pump(0.4)
        app._run(); wait()
        assert app.banner.winfo_ismapped() and "runaway" in app.ban_lbl.cget("text").lower(), app.ban_lbl.cget("text")
        app._load("PN Diode"); pump(0.4)                          # another device: the strip goes
        assert not app.banner.winfo_ismapped() and app._st_kind is None, app._st_kind
    step("failed run: the red strip and status bar, Trace breakdown through avalanche, a thermal runaway", failed_run)

    def panels():
        redraw = {"td": app._ddev, "ts": app._upd_slice, "tb": app._upd_band_plot, "tc": app._upd_curr_plot,
                  "tf": app._upd_fi_plot, "ti": app._replot_iv, "tt": app._plot_tr, "ta": app._plot_ac}
        for tab, keys in M.App._PANELS.items():
            for k, _ in keys:                      # each panel off on its own, then all off, then all on
                app._panels_all(tab, True); app.pv[tab][k].set(False); redraw[tab](); pump(0.15)
            app._panels_all(tab, False); redraw[tab](); pump(0.15)
            app._panels_all(tab, True); redraw[tab](); pump(0.15)
        app._layers_win(); pump(0.3)
        for what in ("semi", "nocon", "glass", "all"):
            app._lay_set(what); pump(0.2)
        app.lay_ins3d.set(True); app.lay_sec.set(True); app._ddev(); pump(0.2)
        tv = app._lay_tv; parts = [i for i in tv.get_children() if i != "d"]
        tv.selection_set(parts[:2]); pump(0.2)                 # own opacity for two parts
        app.lay_sa.set(0.8); app._lay_sel_alpha(); pump(0.5)
        assert len(app.lay_alpha) == 2 and "0.80" in tv.set(parts[0], "opac"), tv.item(parts[0])
        app.nb.select(app.tc); pump(0.3)                       # the structure under the current arrows
        for bg, st3 in (("|J| + structure", True), ("structure", True), ("|J|", False)):
            app.cur_bg.set(bg); app.cur_st3.set(st3); app.cur_sa.set(0.4); app._upd_curr_plot(); pump(0.5)
        assert app._cur_sa_lbl.cget("text") == "0.40", app._cur_sa_lbl.cget("text")
        app._lay_sel_auto(); pump(0.3)
        assert not app.lay_alpha, app.lay_alpha
        app.lay_ins3d.set(False); app.lay_sec.set(False); app._lay_set("all"); app._lay_top.destroy()
    step("panel toggles of every tab, Layers window, structure under the current", panels)

    def compare():
        app._load("BJT effects: Kirk effect (f_T vs I_C)"); pump(0.5)
        app.ivS.set(0.75); app.ivE.set(0.95); app.ivN.set(3); app._sweep(); wait()
        assert app.ivd is not None and np.isfinite(app.ivd["R"]["Qp"]).all(), "stored charge per point"
        assert "f_T,max" in app.res_par.get("1.0", "end"), "BJT panel parameters"
        app._pin_sweep(); pump(0.3); app._pins_win(); pump(0.3)
        app._prof_choices(); em = [v for v in app.cb_prof.cget("values") if v.startswith("Emitter")][0]
        app.cur_prof.set(em); app._prof_pick(); pump(0.4)
        app._ab_win(); pump(0.3)
        v = list(app.ab_vcb.cget("values")); assert len(v) == 2, v
        app.ab_var.set(v[0]); app._ab_variant("A"); app.ab_var.set(v[1]); app._ab_variant("B")
        app.ivS.set(0.75); app.ivE.set(0.95); app.ivN.set(3); app._ab_run(); wait()
        assert len(app.pins) == 3 and app.pins[-1]["s"] is not None, [p["name"] for p in app.pins]
        app._pin_tv.selection_set("1"); app._pins_fields(); pump(0.4)
        app._ab_load("A"); pump(0.4)
        app._ab_top.destroy(); app._pin_top.destroy()
        app._ptab_win(); pump(0.4)                             # the parameter table of A and B
        t = app._ptab_table(); names = t[0][2:4]; rows = {r[0]: r for r in t[1:]}
        assert names == [p["name"] for p in app.pins[1:]], (names, [p["name"] for p in app.pins])
        assert "Current gain β,max" in rows and "Transit frequency f_T,max" in rows, list(rows)
        assert "%" in rows["Transit frequency f_T,max"][-1], rows["Transit frequency f_T,max"]
        app.ptab_all.set(True); app.ptab_ref.set(names[1]); app.ptab_mode.set("Differences only"); app._ptab_fill()
        pump(0.3); assert len(app._ptab_table()[0]) == 2 + 3 + 2, app._ptab_table()[0]
        app._ptab_copy(); assert app.clipboard_get().count("\t") > 20
        csv_path = os.path.join(TMP, "ptab.csv")
        M.filedialog.asksaveasfilename = lambda *a, **k: csv_path
        app._ptab_csv(); assert open(csv_path, encoding="utf-8").read().startswith("Parameter,Unit,")
        app._ptab_docked(); pump(0.3)                         # the table under the plots, not over them
        assert app._ptab_host == "dock" and app._ptab_top is None and len(app._ptab_tv.get_children()) > 5
        app._ptab_win(); pump(0.3); assert app._ptab_host == "window" and app._ptab_top.winfo_exists()
        app._ptab_docked(); pump(0.3); assert app._ptab_host == "dock" and app._ptab_top is None
        app._ptab_show(); pump(0.2); assert app._ptab_host == "dock"
        app._ptab_clear(); assert app._ptab_host is None
    step("pinned sweeps, A/B compare of template variants, current under a contact, parameter table", compare)

    def bad_file():                      # a malformed device file: one error dialog, editor unchanged
        import json
        app._load("NMOS"); pump(0.2)
        d = app._device_json(); d["regs"][0]["x1"] = d["regs"][0]["x0"] - 1.
        p = os.path.join(TMP, "bad_device.json")
        with open(p, "w") as f: json.dump(d, f)
        M.filedialog.askopenfilename = lambda *a, **k: p
        before = (app.tname, len(app.regs), len(app.cons)); n0 = len(ERRORS)
        app._open_device(); pump(0.2)
        assert len(ERRORS) == n0 + 1 and "region 1" in str(ERRORS[-1]), ERRORS[n0:]
        assert (app.tname, len(app.regs), len(app.cons)) == before
        del ERRORS[n0:]
    step("a malformed device file is refused", bad_file)

    def caxis_file():                    # the 4H-SiC c-axis travels with a device file
        import json
        app._load("NMOS"); pump(0.2)
        app.caxis.set("x"); d = app._device_json()
        assert d["solver"]["caxis"] == "x" and app._device_dict()["caxis"] == "x", d["solver"]
        p = os.path.join(TMP, "caxis_device.json")
        with open(p, "w", encoding="utf-8") as f: json.dump(d, f)
        app.caxis.set("y"); M.filedialog.askopenfilename = lambda *a, **k: p
        app._open_device(); pump(0.2)
        assert app.caxis.get() == "x", app.caxis.get()
        app._load("NMOS"); pump(0.2)
        assert app.caxis.get() == "y", app.caxis.get()      # a template: the wafer normal
    step("the c-axis option travels with a device file", caxis_file)

    def profiles():                      # doping profiles: editor, structure view, device file (version 2)
        import json
        app._load("RW: Si MOSFET 55V (IRLZ44N), diffused"); pump(0.5)
        assert len(app.implants) == 4 and len(app.itree.get_children()) == 4
        app.nb.select(0); pump(0.8)                                  # Structure: junction contours, windows
        app.ib_dt.set("n"); app.ib_kind.set("erfc"); app.ib_face.set("y0"); app._fullimp()
        app.ib_peak.set("1e18"); app.ib_Lv.set("50"); app._addimp(); pump(0.3)
        assert len(app.implants) == 5 and app.implants[-1].kind == "erfc"
        app._select(app.itree, 4); pump(0.2); app._delimp(); pump(0.3)
        assert len(app.implants) == 4
        d = app._device_json()
        assert d["version"] == 2 and len(d["implants"]) == 4, (d["version"], len(d.get("implants", [])))
        p = os.path.join(TMP, "profiles_device.json")
        with open(p, "w", encoding="utf-8") as f: json.dump(d, f)
        app._load("NMOS"); pump(0.3)
        assert not app.implants and app._device_json()["version"] == 1 and "implants" not in app._device_json()
        M.filedialog.askopenfilename = lambda *a, **k: p
        app._open_device(); pump(0.5)
        assert len(app.implants) == 4 and app.implants[0].label == "p-body L (diffused)"
    step("doping profiles: editor, structure view, device file", profiles)

    def results_files():                 # File -> Save results / Open results: no solving, then continue
        app._load("NMOS"); pump(0.3)
        app.ivN.set(4); app._sweep(); wait()
        I_before = list(app.sol["I"]); n_iv = len(app.ivd["R"]["V"])
        p = os.path.join(TMP, "nmos_results.npz")
        M.filedialog.asksaveasfilename = lambda *a, **k: p
        app._save_results(); pump(0.3)
        assert os.path.isfile(p), "results file not written"
        app._load("PN Diode"); pump(0.3); app._run(); wait()       # another device in the editor and the core
        app._load_results(p); wait()
        assert "Results opened" in app.sv.get(), app.sv.get()
        assert app.tname.startswith("NMOS") and app.ivd is not None and len(app.ivd["R"]["V"]) == n_iv
        assert np.allclose(app.sol["I"], I_before, rtol=1e-3, atol=1e-18), (app.sol["I"], I_before)
        for tab in (app.tb, app.ti): app.nb.select(tab); pump(0.5)
        app._run(); wait()                                          # continues from the opened solution
        assert "continued" in app.cv2.get(), app.cv2.get()
    step("results files: save, open without solving, continue", results_files)

    def short_channel():                 # the grid in Compare devices: one cell computed, every view, PNG, GIF, opened
        app._cmp_sce_open(); pump(0.6)
        assert app._cmp_is_sce() and len(app._cmp_sce) == 9, app._cmp_status.cget("text")
        p = os.path.join(TMP, "sce", "sce.json"); os.makedirs(os.path.dirname(p), exist_ok=True)
        M.filedialog.asksaveasfilename = lambda *a, **k: p
        app._cmp_select(M.sce_cmp_key(app._cmp, "planar", 100.)); app._cmp_sce_run("sel"); wait()
        c = app._cmp_sce[("planar", 100.)]
        assert not c.get("bundled") and c["metrics"]["verdict"] == "works", app._cmp_status.cget("text")
        for v in ("maps", "curves", "depletion", "barrier", "transfer"):
            app.cmp_view.set(v); app._cmp_view_changed(); pump(0.4)
        app.cmp_view.set("curves"); app.cmp_overlay.set(True); app._cmp_draw(); pump(0.4); app.cmp_overlay.set(False)
        app.cmp_view.set("depletion"); app._cmp_view_changed(); pump(0.3)
        png, gif = os.path.join(TMP, "grid.png"), os.path.join(TMP, "grid.gif")
        M.filedialog.asksaveasfilename = lambda *a, **k: png; app._cmp_png(); pump(0.2)
        M.filedialog.asksaveasfilename = lambda *a, **k: gif; app._cmp_gif(); pump(0.2)
        assert os.path.getsize(png) > 10000 and os.path.getsize(gif) > 10000
        app._cmp_open_cell(); wait()
        assert "Results opened" in app.sv.get() and any(p["name"].startswith("V_D") for p in app.pins), app.sv.get()
        app._cmp_top.destroy(); pump(0.3)
        app.nb.select(app.ti); pump(0.6)
    step("short-channel grid in Compare devices: one cell, every view, PNG and GIF, the cell in the main window",
         short_channel)

    def sce_bundled():                   # the grid that comes with the program: shown without computing, a cell opened
        app._cmp_win(); pump(0.4)
        app._cmp_example(os.path.join(M.CMP_EXAMPLES, "short_channel_planar_finfet_gaa.json")); pump(0.5)
        assert len(app._cmp_sce) == 9 and all(c["bundled"] and c["light"] for c in app._cmp_sce.values()), \
            app._cmp_status.cget("text")
        app.cmp_sce_fine.set(True); app._cmp_reload(); pump(0.3)
        assert len(app._cmp_sce) == 9 and all(c["fine"] for c in app._cmp_sce.values())
        app.cmp_sce_fine.set(False); app._cmp_reload(); pump(0.3)
        for v in ("maps", "depletion", "barrier", "transfer"):
            app.cmp_view.set(v); app._cmp_view_changed(); pump(0.3)
        app._cmp_select(M.sce_cmp_key(app._cmp, "planar", 100.)); app._cmp_open_cell(); wait()
        assert "light copy" in app.sv.get() and app.sol is not None, app.sv.get()
        app._cmp_top.destroy(); pump(0.3)
    step("short-channel grid: the bundled results, a light cell opened (solved)", sce_bundled)

    def bjt_grid():                      # the BJT design grid: bundled cells, both views, one cell recomputed, PNG, opened
        app._cmp_bjt_open(); pump(0.6)
        assert app._cmp_is_bjt() and len(app._cmp_bjt) == 12 and all(c["bundled"] for c in app._cmp_bjt.values()), \
            app._cmp_status.cget("text")
        for v in ("bjt_char", "bjt_maps"):
            app.cmp_view.set(v); app._cmp_view_changed(); pump(0.4)
        p = os.path.join(TMP, "bjt", "bjt.json"); os.makedirs(os.path.dirname(p), exist_ok=True)
        M.filedialog.asksaveasfilename = lambda *a, **k: p
        app._cmp_select(M.bjt_cmp_key(app._cmp, "early", 0)); app._cmp_bjt_run("sel"); wait()
        c = app._cmp_bjt[("early", 0)]
        assert not c.get("bundled") and 3 < c["metrics"]["VA"] < 10, app._cmp_status.cget("text")
        png = os.path.join(TMP, "bjt.png")
        M.filedialog.asksaveasfilename = lambda *a, **k: png; app._cmp_png(); pump(0.2)
        assert os.path.getsize(png) > 10000
        assert len(app._cmp_rows()) == 12
        app._cmp_select(M.bjt_cmp_key(app._cmp, "crowd", 2)); app._cmp_open_cell(); wait()
        assert app.sol is not None, app.sv.get()
        app._cmp_top.destroy(); pump(0.3)
        app.nb.select(app.ti); pump(0.6)
    step("BJT design grid: bundled cells, both views, one cell computed, PNG, a cell opened", bjt_grid)

    def transient():                     # Sweep page in Transient mode: run, slider, every tab, GIF, results file
        app._load("Transient: Si PiN reverse recovery (t_rr)"); pump(0.4)
        assert app.run_mode.get() == "transient", app.run_mode.get()
        app._sweep(); wait()
        m = app.trd["R"]["metrics"]
        assert -13. < m.get("IRM", 0) < -8.5 and 450e-9 < m.get("trr", 0) < 800e-9, M.tr_summary(m)
        for v in (0, 20, 59): app.tr_scale.set(v); pump(0.3)
        app._tr_show_snap(); wait()
        for tab in (app.tb, app.ts, app.tc, app.tt): app.nb.select(tab); pump(0.4)
        png = os.path.join(TMP, "rr.png"); M.filedialog.asksaveasfilename = lambda *a, **k: png
        app._xplt(); assert os.path.getsize(png) > 10000                   # File → Export visible plot (Transient tab)
        gif, p = os.path.join(TMP, "rr.gif"), os.path.join(TMP, "rr.npz")
        M.filedialog.asksaveasfilename = lambda *a, **k: gif; app._tr_gif(); pump(0.2)
        M.filedialog.asksaveasfilename = lambda *a, **k: p; app._save_results(); pump(0.3)
        assert os.path.getsize(gif) > 10000 and os.path.isfile(p)
        app._load("PN Diode"); pump(0.3)
        app._load_results(p); wait()
        assert app.trd and app.run_mode.get() == "transient" and app.trd["R"]["metrics"].get("trr"), app.sv.get()
        js = app._device_json(); M.check_device_json(js)
        assert js["run"] == "transient" and js["transient"]["wave"]["kind"] == "step"
        app._load("Transient: Si PiN rectifier vs frequency"); pump(0.3)
        app.tr_f.set(1e6); app.tr_periods.set(2); app._sweep(); wait()
        assert app.trd["R"]["metrics"].get("eta", 1.) < 0.6, M.tr_summary(app.trd["R"]["metrics"])
        app.run_mode.set("sweep"); app._run_mode_changed(); pump(0.3)
    step("transient: reverse recovery, slider into every tab, GIF, results file; a rectifier at 1 MHz", transient)

    def circuit():                       # a circuit netlist: the double-pulse template, its views, the file, a preset
        app._load("Circuit: double-pulse test, PiN as the DUT"); pump(0.4)
        assert app._tr_key(app.tr_circ, M.TR_CIRCUITS) == "net" and "Lload" in app._tr_net_get()
        app._sweep(); wait()
        R = app.trd["R"]; m = R["metrics"]
        assert R.get("nodes") and "sw" in R["nodes"] and -60. < m.get("IRM", 0) < -20. and abs(m.get("Ebal", 1.)) < 1e-4, \
            M.tr_summary(m)
        for v in (0, 30, 59): app.tr_scale.set(v); pump(0.3)
        app.nb.select(app.tt); pump(0.4)
        p = os.path.join(TMP, "dpt.npz")
        M.filedialog.asksaveasfilename = lambda *a, **k: p; app._save_results(); pump(0.3)
        app._load("PN Diode"); pump(0.3); app._load_results(p); wait()
        assert app.trd and app.trd["R"].get("branches") and "Lload" in app.trd["R"]["branches"], app.sv.get()
        js = app._device_json(); M.check_device_json(js)
        assert js["transient"]["circ"]["kind"] == "net" and "Lload" in js["transient"]["netlist"]
        rect = [txt for name, txt in M.NL_PRESETS if name.startswith("Half-wave rectifier")][0]
        app._tr_net_set(rect); app.tr_tend.set(2e-5); pump(0.2)
        s_ = app._tr_settings(); assert not M.tr_check(s_, M.con_groups(app._snapshot()[0]["cons"])), M.tr_check(s_, [])
        app.run_mode.set("sweep"); app._run_mode_changed(); pump(0.3)
    step("circuit netlist: the double-pulse template, its views and results file, a preset", circuit)

    def gatecharge():                    # a gate-driven NMOS in a netlist: the gate-charge view and its numbers
        app._load("NMOS"); pump(0.4)
        app.run_mode.set("transient"); app._run_mode_changed(); pump(0.2)
        app.tr_circ.set(dict(M.TR_CIRCUITS)["net"]); app._tr_kind_changed(); pump(0.2)
        app._tr_net_set("Vdd dd 0 1.0\nIld dd d 1e-5\nDcl d dd is=1e-12 n=1\nIg 0 g pwl(0 0 1p 2e-11)\n"
                        "device Gate=g Drain=d Source=0 Bulk=0\n")
        app.tr_tend.set(2e-5); app.tr_tgt.set(next(k for k, v in app._gmap.items() if v == "Drain")); pump(0.2)
        app._sweep(); wait()
        m = app.trd["R"]["metrics"]
        assert m.get("Qg_curve") and 0.8 < m.get("Vpl", 0) < 1.2 and m.get("Qgd", 0) > 0, M.tr_summary(m)
        app.nb.select(app.tt); pump(0.4)
        assert "Q_g" in M.tr_summary(m)
        app.run_mode.set("sweep"); app._run_mode_changed(); pump(0.3)
    step("switching: an NMOS gate charge in a netlist (current into the gate), its plot and numbers", gatecharge)

    def transient_steady():              # stabilized cycles with a smoothing capacitor: the search, the views, the file
        app._load("Transient: Si PiN half-wave rectifier with capacitor"); pump(0.4)
        assert app.tr_ss.get() and app.tr_C.get() == 5e-6 and app.tr_Rp.get() == 200., (app.tr_ss.get(), app.tr_C.get())
        app._sweep(); wait()
        m = app.trd["R"]["metrics"]
        assert m.get("stable") and m.get("cycles", 99) <= 30 and 75. < m.get("Vo", 0) < 82. \
            and 0.5 < m.get("ripple", 0) < 1.5, M.tr_summary(m)
        app.nb.select(app.tt); pump(0.3)
        app.tr_onlyss.set(True); app._plot_tr(); pump(0.3)
        for v in (0, 59): app.tr_scale.set(v); pump(0.3)
        p = os.path.join(TMP, "steady.npz")
        M.filedialog.asksaveasfilename = lambda *a, **k: p; app._save_results(); pump(0.3)
        app._load("PN Diode"); pump(0.3)
        app._load_results(p); wait()
        sd = app.trd["R"]["stats"].get("steady") or {}
        assert sd.get("converged") and sd.get("jumps", 0) >= 1 and app.tr_ss.get() and app.tr_C.get() == 5e-6, sd
        app.tr_onlyss.set(False); app._plot_tr(); pump(0.2)
        app.run_mode.set("sweep"); app._run_mode_changed(); pump(0.3)
    step("transient: stabilized cycles of a rectifier with a smoothing capacitor, only those shown, results file",
         transient_steady)

    def transient_cmp():                 # the PiN rectifier example: bundled time-domain cells, views
        app._cmp_win(); pump(0.4)
        app._cmp_example(os.path.join(M.CMP_EXAMPLES, "pin_rectifier_frequency_lifetime.json")); pump(0.5)
        tr = [d for d in app._cmp_data.values() if d.get("tr") is not None]
        assert len(tr) == 9, app._cmp_status.cget("text")
        for v, ov in (("maps", False), ("curves", False), ("curves", True)):
            app.cmp_view.set(v); app.cmp_overlay.set(ov); app._cmp_view_changed(); pump(0.4)
        app.cmp_overlay.set(False); app.cmp_view.set("maps")
        app._cmp_top.destroy(); pump(0.3)
    step("comparison: the PiN rectifier example (time-domain cells that come with the program)", transient_cmp)

    def comparison():                    # a grid made by hand: device in, a row filled, run, views, exports, opened
        app._load("Avalanche: Si p+n diode breakdown"); pump(0.4)
        app._cmp_win(); pump(0.5)
        app._cmp_set(M.cmp_new(1, 1, "smoke test")); pump(0.3)
        app._cmp_put_editor(); pump(0.3)
        assert "0,0" in app._cmp["cells"], app._cmp_status.cget("text")
        vals, labs = M.cmp_parse_values("doping", "1e16, 3e16")
        M.cmp_fill(app._cmp, 0, 0, "row", "doping", 0, vals, labs); app._cmp_changed(); app._cmp_reload(); pump(0.3)
        assert len(app._cmp["cols"]) == 2
        p = os.path.join(TMP, "cmp", "smoke.json"); os.makedirs(os.path.dirname(p), exist_ok=True)
        M.filedialog.asksaveasfilename = lambda *a, **k: p
        app._cmp_run("missing"); wait()
        assert os.path.isfile(p) and len(app._cmp_data) == 2, app._cmp_status.cget("text")
        # breakdown: BV, or where the solver stalls with the leakage still below its resolution - near
        # avalanche the numbers differ a little between compilers and CPUs, the voltage does not
        bv = {k: d["metrics"].get("BV", d["metrics"].get("BV_stall")) for k, d in app._cmp_data.items()}
        assert bv.get("0,0") and bv.get("0,1") and 45. < bv["0,0"] < 60. and 20. < bv["0,1"] < 32., \
            [d["metrics"] for d in app._cmp_data.values()]
        for v, ov in (("maps", False), ("curves", False), ("curves", True)):
            app.cmp_view.set(v); app.cmp_overlay.set(ov); app._cmp_draw(); pump(0.3)
        app.cmp_overlay.set(False); app.cmp_view.set("maps")
        for q in M.CMP_QTY:
            app.cmp_qty.set(q[1]); app._cmp_draw(); pump(0.2)
        outs = {e: os.path.join(TMP, f"cmp.{e}") for e in ("png", "gif", "csv")}
        for e, fn in (("png", app._cmp_png), ("gif", app._cmp_gif), ("csv", app._cmp_csv)):
            M.filedialog.asksaveasfilename = lambda *a, e=e, **k: outs[e]; fn(); pump(0.2)
            assert os.path.getsize(outs[e]) > 200, e
        app._cmp_select("0,1"); app._cmp_open_cell(); wait()
        assert "Results opened" in app.sv.get(), app.sv.get()
        M.filedialog.askopenfilename = lambda *a, **k: p
        app._cmp_open(); pump(0.4)
        assert len(app._cmp_data) == 2 and not any(d["stale"] for d in app._cmp_data.values())
        ex = sorted(M.glob_files(M.CMP_EXAMPLES, ".json"))
        assert ex, "no example comparisons"
        app._cmp_example(ex[0]); pump(0.4)
        app._cmp_top.destroy(); pump(0.3)
    step("comparison grid: a device in, a row filled, run, views, PNG/GIF/CSV, opened", comparison)

    def comparison_edit():               # the Fill dialog (doping along a row, materials down a column) and editing
        from tkinter import simpledialog
        simpledialog.askstring = lambda *a, **k: "renamed"
        app._load("VDMOS"); pump(0.3)
        app._cmp_win(); pump(0.3); app._cmp_set(M.cmp_new(1, 1, "edit")); app._cmp_put_editor(); app._cmp_select("0,0")
        def walk(w):
            yield w
            for c in w.winfo_children(): yield from walk(c)
        def fill(direction, kind_index, values):
            app._cmp_fill_win(); pump(0.3)
            dlg = [w for w in app._cmp_top.winfo_children() if isinstance(w, M.tk.Toplevel)][-1]
            [w for w in walk(dlg) if isinstance(w, M.tk.Radiobutton)][0 if direction == "row" else 1].invoke()
            cb = [w for w in walk(dlg) if isinstance(w, M.ttk.Combobox)][0]
            cb.set([lab for _, lab in M.CMP_VARY][kind_index]); cb.event_generate("<<ComboboxSelected>>"); pump(0.2)
            e = [w for w in walk(dlg) if type(w) is M.tk.Entry][0]; e.delete(0, "end"); e.insert(0, values)
            [w for w in walk(dlg) if isinstance(w, (M.tk.Button, M.FlatButton)) and w.cget("text") == "Fill"][0].invoke()
            pump(0.3)
        fill("row", 0, "2e15, 5e15, 1e16")
        assert len(app._cmp["cols"]) == 3 and app._cmp["cells"]["0,2"]["device"]["regs"][0]["doping"] == 1e16
        app._cmp_select("0,0"); fill("col", 2, "Si, 4H-SiC, GaN")
        assert app._cmp["rows"] == ["Si", "4H-SiC", "GaN"]
        assert all(r["mat"] == "GaN" for r in app._cmp["cells"]["2,0"]["device"]["regs"])
        app._cmp_select("0,0"); app._cmp_same_sweep(); app._cmp_rename("0,1"); app._cmp_header("row", 0); pump(0.2)
        assert app._cmp["cells"]["0,1"]["name"] == "renamed" and app._cmp["rows"][0] == "renamed"
        app._cmp_size(0, -1); app._cmp_select("1,0"); app._cmp_clear(); pump(0.3)
        assert sorted(app._cmp["cells"]) == ["0,0", "0,1", "2,0"], sorted(app._cmp["cells"])
        app._cmp_top.destroy(); pump(0.3)
    step("comparison grid editing: the Fill dialog, same sweep, rename, resize, clear", comparison_edit)

    def themes():                        # Options: theme switched live, plot colours changed and kept
        import json
        dark = {M.THEMES["Dark"][k].lower() for k in M.CHROME_KEYS}
        light = {M.THEMES["Light"][k].lower() for k in M.CHROME_KEYS}
        def stale(w, old, bad):
            for o in app._COLOUR_OPTS:
                try: v = str(w.cget(o)).lower()
                except Exception: continue
                if v in old and not (getattr(w, "_autofg", False) and o in ("foreground", "activeforeground")):
                    bad.append((str(w), o, v))
            for ch in w.winfo_children(): stale(ch, old, bad)
        app._help(); app._cmp_win(); pump(0.5)
        app._set_theme("Light"); pump(0.8)
        bad = []; stale(app, dark - light, bad)
        assert not bad, bad[:5]
        app._plot_colours_win(); pump(0.4)
        app._pc_cm["phi"].set("viridis"); app._pc_set_cmap("phi")
        app._pc_pal.set("Tableau 10"); app._pc_set_palette(); pump(0.6)
        assert M.cmap_for("phi") == "viridis" and M.TCOLS[0] == M.LINE_PALETTES["Tableau 10"][0]
        st = json.load(open(os.environ["SEMISIM_SETTINGS"], encoding="utf-8"))
        assert st.get("theme") == "Light" and st["plot_colors"]["cmaps"]["phi"] == "viridis", st
        app._set_theme("Dark"); pump(0.8)
        bad = []; stale(app, light - dark, bad)
        assert not bad, bad[:5]
        app._pc_reset(); pump(0.6)
        assert M.cmap_for("phi") == "RdBu_r" and M.TCOLS[0] == M.LINE_PALETTES["SemiSim bright"][0]
        for w in (app._pc_top, app._cmp_top, app._helpwin): w.destroy()
        pump(0.3)
    step("themes (dark ↔ light, live) and plot colours", themes)

    def window():
        app._toggle_drawer(); pump(0.4); app._toggle_drawer(); pump(0.4)
        app._text_step(1); pump(0.4); app._text_step(None); pump(0.4)
        app._toggle_fill(); pump(1.0); app._toggle_fill(); pump(1.0)
        app._reset_window(); pump(0.6)
    step("drawer, text size, fill screen", window)

    def fields031():                     # 0.3.1: field maps, contour lines, slicer field and strain, paths
        app._load("PN Diode"); pump(0.4); app._run(); wait()
        for tab in (app.tf, app.tc, app.ts):
            app.nb.select(tab); pump(0.4)
        for m in M.FI_MAPS:
            app.fi_map.set(m); app._upd_fi_plot(); pump(0.2)
        app.fi_flines.set(True); app.fi_comp.set(True); app.fi_crit.set(True); app._upd_fi_plot(); pump(0.3)
        for k in ("ln_depl", "ln_eq", "ln_iso", "ln_junc"): getattr(app, k).set(True)
        app._lines_changed(); pump(0.4)
        for q in M.EQTY:
            app.sl_qty.set(q); app._upd_slice(); pump(0.2)
        for k in ("ln_depl", "ln_eq", "ln_iso"): getattr(app, k).set(False)
        app._lines_changed(); pump(0.2)
        s = app.sol; x, y = s["x"], s["y"]; zc = float(s["z"][len(s["z"]) // 2])
        p = app._path_get(True)
        p["pts"] = [[float(x[1]), float(y[1]), zc], [float(x[len(x) // 2]), float(y[len(y) // 3]), zc],
                    [float(x[-2]), float(y[len(y) // 2]), zc]]
        app._path_changed(); pump(0.3)
        for tab, var, upd in ((app.tb, app.bd_axis, app._upd_band_axis), (app.tc, app.cur_axis, app._upd_curr_axis),
                              (app.tf, app.fi_axis, app._upd_fi_axis)):
            app.nb.select(tab); var.set("Path"); upd(); pump(0.4)
        js = app._device_json(); M.check_device_json(js)
        assert js.get("paths") and js["paths"][0]["pts"], "the path travels with the device file"
        app.nb.select(app.td); app.sec_dop.set(True); app._ddev(); pump(0.4)
        assert "ionisation integral" in app.res_fld.cget("text") or app.res_fld.cget("text") == "", app.res_fld.cget("text")
        for tab, var, upd in ((app.tb, app.bd_axis, app._upd_band_axis), (app.tc, app.cur_axis, app._upd_curr_axis),
                              (app.tf, app.fi_axis, app._upd_fi_axis)):
            var.set("X"); upd(); pump(0.2)
    step("0.3.1 plots: field maps and the critical field, contour lines, slicer field, a path cut, doping map", fields031)

    def cmos65():                        # 0.3.1: process implants, layers, strain, 65 nm templates, halo grid
        app._load("65nm PMOS, embedded SiGe source/drain"); pump(0.4)
        assert app.implants and app.layers and any(getattr(r, "xge", 0) for r in app.regs), "implants, layers, SiGe"
        app._run(); wait()
        assert "CONVERGED" in app.sv.get() and "NOT" not in app.sv.get(), app.sv.get()
        assert app.sol.get("strain") and "sxx" in app.sol, "the stress of the solution"
        for q in M.SQTY:
            app.sl_qty.set(q); app._upd_slice(); pump(0.2)
        app.nb.select(app.td); app._ddev(); pump(0.4)
        js = app._device_json(); M.check_device_json(js)
        assert js.get("layers") and js.get("implants"), "layers and implants in the file (strain: only when not 'computed')"
        d2 = M.device_from_json(js)[0]; assert len(d2["layers"]) == len(app.layers)
        app.strain_mode.set("typed"); app.strain_typed.set("-0.5, 0, 0"); pump(0.1)
        assert app._strain_set() == dict(on=True, typed=[-0.5, 0., 0.]), app._strain_set()
        app.strain_mode.set("computed"); pump(0.1)
        app._cmp_halo_open(); pump(2.0)
        assert app._cmp.get("title") == M.HALO_CMP_TITLE and len(app._cmp_data) == 10, len(app._cmp_data)
        app._cmp_top.destroy(); pump(0.3)
    step("0.3.1 65 nm CMOS: implants, layers and SiGe, the stress in the slicer, typed stress, the halo grid", cmos65)

    def hot031():                        # 0.3.1: hot carriers - gate current now, a short ageing run
        app._load("65nm NMOS (halo, LDD, spacers)"); pump(0.4); app._run(); wait()
        app._hot_win(); pump(0.4)
        app._hot_now(); pump(0.4)
        assert app._hot_last and app._hot_last["lucky"]["ID"] > 0, "gate current at this bias"
        v = app._hot_vars; v["times"].set("1e3, 1e5"); v["mN"].set("7"); v["VG"].set("1.2"); v["VD"].set("1.8")
        app._hot_age(); wait(600)
        A = app._hot_last.get("age"); assert A and len(A["rows"]) == 2, "ageing rows"
        app._hot_top.destroy(); pump(0.2)
    step("0.3.1 hot carriers: the lucky-electron gate current, a short ageing run", hot031)

    def buttons():
        b = app.b_run   # a toolbar button: disabled while busy, invokable when idle
        assert str(b.cget("state")) in ("normal", "active"), b.cget("state")
        app._set_busy(True); pump(0.2)
        assert str(b.cget("state")) == "disabled"
        app._set_busy(False); pump(0.2)
    step("toolbar button states", buttons)

    def helpwin():
        app._help("Keyboard shortcuts"); pump(0.8)
        app._help("Sources"); pump(0.5)
        txt = app._help_text.get("1.0", "end")
        assert "Scharfetter" in txt and "Status and terms" in [t for t, _ in app._help_marks], "help topics"
        app._about(); pump(0.8)
    step("help (incl. status and sources) and about", helpwin)
except Exception:
    ERRORS.append(("exception", traceback.format_exc()))

try:
    app._quit()
except Exception:
    ERRORS.append(("quit", traceback.format_exc()))

if ERRORS:
    print("\nFAILED:")
    for e in ERRORS:
        print(" ", *e)
    sys.exit(1)
print("GUI smoke test passed")
