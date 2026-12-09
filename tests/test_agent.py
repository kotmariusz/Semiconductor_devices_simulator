#!/usr/bin/env python3
"""Tests of the agent toolkit (semiagent.py): its material mirror against the
solver core, its breakdown calculator against the program's own results, the
physics check on every template, the device families (check, run, assess),
derive, results files, comparison grids, the quasi-static waveform, the
transient solver (reverse recovery, rectification against frequency) and the
command line.  No display needed; about a minute and a half on two cores.

    python3 tests/test_agent.py
"""
import os, sys, json, time, shutil, tempfile, subprocess, math, copy

for _s in (sys.stdout, sys.stderr):        # a Windows console may not be UTF-8
    try:
        _s.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
os.environ.setdefault("MPLBACKEND", "Agg")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import main as M  # noqa: E402
import semiagent as SA  # noqa: E402

TMP = tempfile.mkdtemp(prefix="semiagent_test_")
RESULTS = []


def check(name, ok, info=""):
    RESULTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{': ' + info if info else ''}", flush=True)
    return ok


def rel(a, b):
    return abs(a / b - 1.)


def section(title):
    print(f"\n{title}", flush=True)


def t_materials():
    section("1. Material mirror against the core (n_i, E_g at 300 and 400 K)")
    for T in (300., 400.):
        M.api_init()
        worst = 0.; worst_eg = 0.
        for mat in SA.MATERIALS:
            slot = M.api_addmat(M.MATS[mat], T)
            ni_core = M.api_mat_ni(slot) * 1e-6               # m^-3 -> cm^-3
            eg_core = M.api_mat_Eg(slot)
            worst = max(worst, rel(SA.ni(mat, T), ni_core)); worst_eg = max(worst_eg, abs(SA.Eg(mat, T) - eg_core))
        check(f"n_i of {len(SA.MATERIALS)} semiconductors at {T:g} K", worst < 1e-6, f"worst relative difference {worst:.1e}")
        check(f"E_g at {T:g} K", worst_eg < 1e-9, f"worst {worst_eg:.1e} eV")


def t_mobility():
    section("2. Low-field mobility mirror against a solved resistor")
    for mat, typ, N in (("Si", "n", 1e16), ("Si", "p", 1e17), ("Si", "n", 1e19), ("4H-SiC", "n", 1e16), ("GaAs", "n", 1e17)):
        d = SA.new_device("resistor", mat=mat, dtype=typ, N=N, L=2000., V=0.02, points=3)
        d["solver"]["ionisation"] = False                     # full ionisation: N carriers
        d["solver"]["bgn"] = False
        d["solver"]["vsat"] = False                           # the low-field value alone (GaAs: beta = 1 bends early)
        P = SA.run_device(d, out=os.path.join(TMP, f"res_{mat}_{typ}_{N:.0e}"), point=False, plot=False)
        data = np.genfromtxt(os.path.join(P["out"], "sweep.csv"), delimiter=",", names=True)
        V = data[data.dtype.names[0]]; I = data[[n for n in data.dtype.names if n.startswith("I_Right")][0]]
        R = (V[-1] - V[0]) / (I[-1] - I[0])
        R0 = d["agent"]["design"]["R_ohm"]
        check(f"{mat} {typ} {N:.0e}: R against L/(q mu N A)", rel(R, R0) < 0.01, f"{R:.5g} vs {R0:.5g} ({(R / R0 - 1) * 100:+.2f} %)")


def t_breakdown():
    section("3. Breakdown calculator against the bundled comparison results (Si / 4H-SiC / GaN diodes)")
    path = os.path.join(M.CMP_EXAMPLES, "blocking_si_sic_gan.json")
    cmp = M.cmp_load(path); folder = M.cmp_results_dir(path)
    for key in sorted(cmp["cells"], key=M.cmp_rc):
        cell = cmp["cells"][key]
        res = M.cmp_load_cell(M.cmp_cell_path(folder, cell))
        bv_sim = res["metrics"].get("BV")
        R = SA.check_device(cell["device"])
        est = [j["BV"] for j in R.facts["junctions"] if j.get("BV")]
        if bv_sim and est:
            check(f"{cell['name']}: 1-D ionisation integral", rel(min(est), bv_sim) < 0.06,
                  f"{min(est):.4g} V vs simulated {bv_sim:.4g} V")
    p = SA._abrupt_profile("Si", 1e19, 1e16, 1000., 4000., 300., n=6000, Wnp=500., Nnp=1e19)
    b = p.breakdown(p.junctions()[0])
    check("Si p+ (1e19) / n (1e16, 4 um): BV", abs(b["BV"] - 51.9) < 1.0, f"{b['BV']:.2f} V (validate.py's integral: 51.9 V)")


def t_templates():
    section("4. The physics check on every template")
    n_err = n_exc = 0; warns = 0; t0 = time.time()
    for name in M.TEMPLATES:
        try:
            R = SA.check_device(name)
        except Exception as e:
            n_exc += 1; print(f"     {name}: {type(e).__name__}: {e}"); continue
        c = R.counts(); warns += c["warn"]
        if c["error"]:
            n_err += 1; print(f"     {name}: " + "; ".join(f["msg"][:90] for f in R.findings if f["level"] == "error"))
    check(f"{len(M.TEMPLATES)} templates checked without an exception", n_exc == 0, f"{time.time() - t0:.0f} s")
    check("no template has an error finding", n_err == 0, f"{warns} warnings in all (see semiagent.py check NAME)")
    # 0.3.0: every description has the same parts; the listing shows its first line
    bad = []
    for name in M.TEMPLATES:
        labs = [M.doc_label(ln) for ln in M.template_doc(name).split("\n")]
        if not all(k in labs for k in ("Device", "Run", "Look at", "Expect", "Try", "Limits", "Sources")):
            bad.append(name)
    check("every template's description has Device, Run, Look at, Expect, Try, Limits and Sources", not bad,
          ", ".join(bad[:4]))
    L = SA.list_templates()
    check("templates: the listing gives each description's first line", len(L) == len(M.TEMPLATES) and
          all("\n" not in e["doc"] and e["doc"] == M.template_doc(e["name"]).split("\n")[0][:200] for e in L),
          f"{len(L)} entries")
    # power MOSFET gates lie mostly over the n-type JFET / drift: the channel is still the p-body
    for name in ("VDMOS", "RW: Si MOSFET 55V (IRLZ44N)", "RW: Si superjunction 600V", "NMOS"):
        g = SA.check_device(name).facts["gates"][0]
        check(f"{name}: the gate's channel is found in the p-body", g["body"].startswith("p") and g["Vth"] > 0
              and (g["L_nm"] or 0) > 50, f"{g['body']} cm⁻³, V_th {g['Vth']:.2f} V, L {g['L_nm'] or 0:.0f} nm")


def t_families():
    section("5. Device families: valid, clean check, solve, assessment")
    quick = dict(pn={}, schottky={}, moscap={}, resistor={}, nmos=dict(points=13), pmos=dict(points=13),
                 npn=dict(points=7), pnp=dict(points=7), pin=dict(bv=200, sweep="forward", points=11))
    for fam, kw in quick.items():
        d = SA.new_device(fam, **kw)
        R = SA.check_device(d); c = R.counts()
        check(f"{fam}: check has no error or warning", not c["error"] and not c["warn"],
              "; ".join(f["msg"][:80] for f in R.findings if f["level"] in ("error", "warn")))
        P = SA.run_device(d, out=os.path.join(TMP, f"fam_{fam}"), plot=(fam == "nmos"))
        sw = P.get("sweep") or {}
        check(f"{fam}: bias point and all {sw.get('points')} sweep points converge",
              P["bias_point"]["converged"] and sw.get("converged") == sw.get("points"), f"{P['seconds']:.1f} s")
        A = SA.assess(P["out"])
        check(f"{fam}: assessment has no error", not A.counts()["error"],
              "; ".join(f["msg"][:90] for f in A.findings if f["level"] == "error"))


def t_pn_physics():
    section("6. The PN Diode template against Shockley's theory")
    P = SA.run_device("PN Diode", out=os.path.join(TMP, "pn_template"), plot=False)
    dio = P["metrics"]["extras"]["diode"]
    check("ideality factor", 0.98 <= dio["n"] <= 1.06, f"n = {dio['n']:.4f}")
    A = SA.assess(P["out"])
    j0t = A.facts.get("J0_theory_A_cm2")
    check("J0 against the Shockley estimate", j0t and 0.7 <= dio["J0_A_cm2"] / j0t <= 1.4,
          f"{dio['J0_A_cm2']:.3g} vs {j0t:.3g} A/cm²")
    # the results file opens the way File -> Open results does: same mesh, state accepted
    res = M.read_results(os.path.join(P["out"], "results.npz"))
    t, solver, models, T, graded = SA.unpack(res["device"])
    M.setup_device(t, solver=solver, models=models, T=T, graded=graded)
    try:
        s = M.restore_state(res, 0); ok = s is not None
    except ValueError as e:
        ok = False; print("    ", e)
    check("results.npz reopens on the same mesh (File → Open results)", ok)


def t_derive():
    section("7. derive: edits by path")
    d, ch = SA.derive("PN Diode", sets=["regs[n-Si cathode].doping=2e17", "cons[Anode].V=0.4", "sweep.Ve=0.7"])
    check("label, contact and sweep edits", d["regs"][1]["doping"] == 2e17 and d["cons"][0]["V"] == 0.4
          and d["sweep"]["Ve"] == 0.7, "; ".join(ch))
    d, ch = SA.derive(SA.new_device("pin", bv=300, sweep="forward"), sets=["regs[*].mat=4H-SiC"])
    check("wildcard: every semiconductor region", all(r["mat"] == "4H-SiC" for r in d["regs"]), ch[0])
    d, ch = SA.derive("NMOS", sets=["cons[Gate].stack=SiO2 0.5, HfO2 2"])
    check("gate stack from text", d["cons"][2]["stack"] == [["SiO2", 0.5], ["HfO2", 2.0]], str(d["cons"][2]["stack"]))
    for bad, why in ((["regs[n].doping=1e17"], "an ambiguous label"), (["regs[0].doping=lots"], "a non-number"),
                     (["regs[0].mat=Unobtainium"], "an unknown material")):
        try:
            SA.derive("NMOS", sets=bad); ok = False
        except SA.AgentError:
            ok = True
        check(f"refuses {why}", ok)


def t_grid():
    section("8. Comparison grid: made, solved, readable by the program")
    base = SA.new_device("pn", Na=1e19, Nd=1e16, Wn=6000., sweep="breakdown")
    p = SA.make_grid(base, "regs[1].doping=1e16,3e16", out=os.path.join(TMP, "grid.json"), auto_bv=True)
    tab = SA.run_grid(p)
    bvs = [r[3] for r in tab["rows"]]
    check("both cells break down", all(b for b in bvs), str([SA._fmt(b) for b in bvs]))
    check("BV falls with doping", bvs[0] > bvs[1] if all(bvs) else False)
    cmp = M.cmp_load(p)
    cells = [M.cmp_load_cell(M.cmp_cell_path(M.cmp_results_dir(p), c)) for c in cmp["cells"].values()]
    check("the cells open as the GUI's comparison results", all(c is not None and c["metrics"] for c in cells))
    for name, sign in (("PN Diode", -1.), ("NMOS", 1.)):          # forward I-V / transfer sweeps, avalanche off
        d, _ = SA.derive(name)
        txt, why = SA.auto_breakdown_sweep(d)
        sw = d["sweep"]
        check(f"--auto-bv makes '{name}' a breakdown sweep ({'-' if sign < 0 else '+'})",
              bool(txt) and sw["Vs"] == 0. and sw["Ve"] * sign > 1. and d["solver"].get("avalanche") is True, txt or why)


def t_waveform():
    section("9. Quasi-static waveform (experimental)")
    r = SA.waveform(SA.new_device("moscap"), "Gate", shape="sine", offset=-0.5, amplitude=1.0, freq=1e3, points=24,
                    out=os.path.join(TMP, "wf_mos"))
    data = np.genfromtxt(os.path.join(r["out"], "waveform.csv"), delimiter=",", names=True)
    Qs = [n for n in data.dtype.names if n.startswith("Q_")]; Its = [n for n in data.dtype.names if n.startswith("I_total")]
    Qsum = np.abs(sum(data[q] for q in Qs)); Qmax = max(np.max(np.abs(data[q])) for q in Qs)
    check("charge neutrality of the terminal charges", np.max(Qsum) < 1e-6 * Qmax, f"max |ΣQ| / max|Q| = {np.max(Qsum) / Qmax:.1e}")
    Isum = np.abs(sum(data[i] for i in Its)); Imax = max(np.max(np.abs(data[i])) for i in Its)
    # The charging currents cancel (up to the derivative of the neutrality residual, |ΣQ|/h).  The DC parts are
    # ~1e-18 A, below the core's current resolution, and their noise depends on the platform's round-off (macOS
    # arm64 went past a fixed 1e-4 of the peak current): judge them by the floor the core reports at each point.
    h = data["t_s"][1] - data["t_s"][0]
    lim = sum(data[f] for f in data.dtype.names if f.startswith("I_floor")) + 2. * np.max(Qsum) / h + 1e-12 * Imax
    check("Kirchhoff with the displacement current", np.all(Isum <= lim),
          f"max |ΣI| = {np.max(Isum):.1e} A, {np.max(Isum / lim):.2f} of the DC resolution floor (peak {Imax:.1e} A)")
    ph = r["harmonics"]["Gate"]["phase_vs_V_deg"]
    check("the gate current leads the voltage by 90° (a capacitor)", abs(ph - 90.) < 3., f"{ph:+.2f}°")
    r = SA.waveform(SA.new_device("pn"), "Anode", shape="sine", amplitude=0.7, freq=50., points=32,
                    out=os.path.join(TMP, "wf_pn"))
    data = np.genfromtxt(os.path.join(r["out"], "waveform.csv"), delimiter=",", names=True)
    Idc = data["I_dc_Anode_A"][:-1]; Itot = data["I_total_Anode_A"][:-1]
    check("over a period the charging current averages out", abs(Itot.mean() - Idc.mean()) < 1e-6 * np.max(np.abs(Idc)),
          f"mean I_total {Itot.mean():.4g} A, mean I_dc {Idc.mean():.4g} A")
    check("a 50 Hz signal is quasi-static for a Si diode", bool(r["valid"]), f"limit {r['f_quasi_static_Hz']:.3g} Hz")


def t_transient():
    section("10. Transient: reverse recovery and rectification (the core's time-domain solver)")
    P = SA.transient("PiN reverse recovery", out=os.path.join(TMP, "tr_rr"), plot=False)
    m = P["transient"]["metrics"]
    check("the run reaches its end", m.get("done") and P["transient"]["stats"].get("steps", 0) > 50,
          f"{P['transient']['stats'].get('steps')} steps, {P['seconds']:.1f} s")
    check("I_RM, t_rr, Q_rr of the switching template", -13. < m.get("IRM", 0) < -8.5 and 450e-9 < m.get("trr", 0) < 800e-9
          and 2.5e-6 < m.get("Qrr", 0) < 4.5e-6, M.tr_summary(m))
    res = M.read_results(P["files"]["results"]); tr = M.tr_from_results(res)
    g = tr["tgt"][0]; Rs = tr["s"]["circ"]["R"]
    kvl = np.asarray(tr["Vs"]) - np.asarray(tr["V"])[:, g] - Rs * np.asarray(tr["I"])[:, g] * tr["m"]
    kv = np.max(np.abs(kvl)) / np.max(np.abs(tr["Vs"]))
    check("the circuit: source = V(anode) + R·I at every step (die values)", kv < 1e-6, f"max error {kv:.1e} of the source")
    check("the results file holds the run (states for the time slider)", (res.get("extra") or {}).get("tool") == "transient"
          and len(res["states"]) >= 10, f"{len(res['states'])} states")
    A = SA.assess(P["out"]); lv = {f["code"]: f["level"] for f in A.findings}
    check("assess: Q_rr within the plasma stored at the zero crossing, I_RM ≈ di/dt·t_a",
          lv.get("physics.qrr_charge") == "ok" and lv.get("physics.ta") == "ok" and not A.counts()["error"], str(lv))
    eta = {}
    for f in (1e4, 1e6):
        P = SA.transient("PiN rectifier", out=os.path.join(TMP, f"tr_f{f:g}"), plot=False, freq=f, periods=2)
        eta[f] = P["transient"]["metrics"].get("eta", float("nan"))
    check("a PiN rectifier (τ = 1 µs) rectifies at 10 kHz and fails at 1 MHz", eta[1e4] > 0.98 and eta[1e6] < 0.6,
          f"η = {eta[1e4]:.3f} at 10 kHz, {eta[1e6]:.3f} at 1 MHz")
    P = SA.transient("half-wave rectifier with capacitor", out=os.path.join(TMP, "tr_cap"), C=1e-6)
    m = P["transient"]["metrics"]; sd = P["transient"]["stats"].get("steady") or {}
    check("stabilized cycles, a PiN rectifier into 1 µF ∥ 200 Ω: the search converges (with jumps of the capacitor's "
          "voltage)", m.get("stable") and m.get("cycles", 99) <= 20 and sd.get("jumps", 0) >= 1 and 70. < m.get("Vo", 0) < 82.,
          M.tr_summary(m))
    A = SA.assess(P["out"]); lv = {f["code"]: f["level"] for f in A.findings}
    check("assess: stabilized, the ripple within the capacitor's charge balance", lv.get("run.steady") == "ok"
          and lv.get("physics.ripple") == "ok" and os.path.isfile(P["files"].get("plot", "")), str(lv))
    d, ch = SA.derive("PiN rectifier", sets=["transient.wave.f=2e5", "transient.circ.R=5", "solver.tau0=1e-7"])
    check("derive edits the transient block (nested paths)", d["transient"]["wave"]["f"] == 2e5
          and d["transient"]["circ"]["R"] == 5 and d["transient"]["wave"]["kind"] == "sine", "; ".join(ch))


def t_cli():
    section("11. Command line")
    exe = [sys.executable, os.path.join(HERE, "semiagent.py")]
    r = subprocess.run(exe + ["check", "PN Diode", "--json"], capture_output=True, text=True, encoding="utf-8")
    try:
        js = json.loads(r.stdout); ok = js["kind"] == "check" and r.returncode == 0
    except Exception:
        ok = False
    check("check --json gives JSON", ok, r.stderr.strip()[-200:])
    out = os.path.join(TMP, "cli_nmos.json")
    r = subprocess.run(exe + ["new", "nmos", "--L", "120", "--tox", "3", "-o", out], capture_output=True, text=True,
                       encoding="utf-8")
    ok = r.returncode == 0 and os.path.isfile(out)
    if ok:
        with open(out, encoding="utf-8") as f:
            ok = json.load(f)["agent"]["params"]["L"] == 120.
    check("new FAMILY --param value -o FILE", ok, r.stderr.strip()[-200:])
    r = subprocess.run(exe + ["new", "jfet"], capture_output=True, text=True, encoding="utf-8")
    check("an unknown family is refused with exit code 2", r.returncode == 2, r.stderr.strip()[-120:])
    r = subprocess.run(exe + ["transient", "PiN reverse recovery", "--no-plot", "--json", "--rtol", "3e-3",
                              "-o", os.path.join(TMP, "cli_tr")], capture_output=True, text=True, encoding="utf-8")
    try:
        js = json.loads(r.stdout); ok = js["kind"] == "transient" and js["transient"]["metrics"]["trr"] > 0
    except Exception:
        ok = False
    check("transient --json gives the reverse recovery", ok, r.stderr.strip()[-200:])
    r = subprocess.run(exe + ["transient", "PiN rectifier", "--freq", "1e6", "--C", "1e-6", "--Rload", "200", "--stabilize",
                              "--max-cycles", "5", "--no-accel", "--no-plot", "--json", "-o", os.path.join(TMP, "cli_ss")],
                       capture_output=True, text=True, encoding="utf-8")
    try:
        js = json.loads(r.stdout); s = js["transient"]["settings"]; m = js["transient"]["metrics"]
        ok = (s["circ"]["C"] == 1e-6 and s["circ"]["Rp"] == 200. and s["steady"]["on"] and s["steady"]["max"] == 5
              and s["steady"]["acc"] is False and m.get("steady") and m.get("cycles", 99) <= 5 and m.get("Vo") is not None)
    except Exception:
        ok = False
    check("transient --C --Rload --stabilize --max-cycles --no-accel reach the run", ok, r.stderr.strip()[-200:])
    net = os.path.join(TMP, "half.cir")
    with open(net, "w", encoding="utf-8") as f:
        f.write("* half-wave rectifier\nV1 in 0 sin(0 100 100k)\nR1 in a 10\nCL k 0 2u\nRL k 0 100\n"
                "device Anode=a Cathode=k\n")
    r = subprocess.run(exe + ["transient", "PiN rectifier", "--netlist", net, "--periods", "2", "--no-plot", "--json",
                              "-o", os.path.join(TMP, "cli_net")], capture_output=True, text=True, encoding="utf-8")
    try:
        js = json.loads(r.stdout); s = js["transient"]["settings"]; m = js["transient"]["metrics"]
        ok = (s["circ"]["kind"] == "net" and "CL k 0 2u" in s["netlist"] and abs(m.get("Ebal", 1.)) < 1e-6
              and m.get("E_RL", 0.) > 0. and m.get("P_device", 0.) > 0. and m.get("done"))
    except Exception:
        ok = False
    check("transient --netlist: two terminals in a circuit, the energy of every element", ok, r.stderr.strip()[-300:])
    with open(net, "w", encoding="utf-8") as f:
        f.write("V1 in 0 5\nX1 in 0 3\ndevice Anode=in\n")
    r = subprocess.run(exe + ["transient", "PiN rectifier", "--netlist", net, "--no-plot"], capture_output=True, text=True,
                       encoding="utf-8")
    check("a bad netlist is refused with its line", r.returncode != 0 and "line 2" in r.stderr, r.stderr.strip()[-200:])


def t_029():
    section("12. 0.2.9: tune and calibrate from the command line, light (check, run, assess, a light pulse), "
            "band-to-band tunnelling in the check, a netlist with stabilized cycles")
    exe = [sys.executable, os.path.join(HERE, "semiagent.py")]
    # tune: the solar template's emitter doping for the highest efficiency, four runs
    r = subprocess.run(exe + ["tune", "Si Solar", "--vary", "regs[1].doping=1e18:3e19:log", "--maximize", "eta",
                              "--budget", "4", "--json", "-o", os.path.join(TMP, "tune")],
                       capture_output=True, text=True, encoding="utf-8")
    try:
        js = json.loads(r.stdout); ok = js["evaluations"] == 4 and js["best"]["metrics"]["eta"] > 0.05
    except Exception:
        ok = False
    check("tune --maximize eta: four runs of the solar cell, the best efficiency found", ok, r.stderr.strip()[-200:])
    # calibrate: a diode's lifetime from three points of its own forward I-V
    dd, _ = SA.derive("PN Diode", sets=["solver.tau0=1e-6"])
    tt, solver, models, T, graded = SA.unpack(dd); cons = tt["cons"]; g = M.group_of(cons, "Anode")
    M.setup_device(tt, solver=solver, models=models, T=T, graded=graded); M.api_resolve()
    data = os.path.join(TMP, "iv.csv")
    with open(data, "w") as f:
        f.write("V,I\n")
        for v in (0.35, 0.45, 0.55):
            for c in g:
                M.api_setV(c, v)
            M.api_resolve(); f.write(f"{v},{sum(M.api_conI(c) for c in g):.8e}\n")
    r = subprocess.run(exe + ["calibrate", "PN Diode", "--data", data, "--fit", "solver.tau0=1e-7:1e-5:log",
                              "--terminal", "Anode", "--budget", "12", "--json", "-o", os.path.join(TMP, "cal")],
                       capture_output=True, text=True, encoding="utf-8")
    try:
        js = json.loads(r.stdout); v = js["fit"][0]["value"]; ok = rel(v, 1e-6) < 0.02
    except Exception:
        ok = False; v = float("nan")
    check("calibrate: the lifetime back from the diode's own I-V", ok, f"{v:.4g} s " + r.stderr.strip()[-200:])
    # light: the check's estimate, a run, the assessment
    sol = os.path.join(TMP, "solar.json")
    d, _ = SA.derive("Si Solar"); SA.save_device(d, sol)
    rc = SA.check_device(sol)
    lv = {f["code"]: f["level"] for f in rc.findings}
    check("check: the light's absorbed share (Si Solar)", lv.get("light.absorbed") == "info", str(lv))
    P = SA.run_device(sol, out=os.path.join(TMP, "solar_run"), plot=False)
    ex = (P.get("metrics") or {}).get("extras") or {}
    sm = ex.get("solar") or {}
    check("run under AM1.5G: J_sc, V_oc, FF and the efficiency in the extras",
          0.015 < sm.get("Jsc", 0) < 0.025 and 0.45 < sm.get("Voc", 0) < 0.6 and 0.7 < sm.get("FF", 0) < 0.86, str(sm))
    ra = SA.assess(os.path.join(TMP, "solar_run"))
    lv = {f["code"]: f["level"] for f in ra.findings}
    check("assess: the fill factor against Green's, the collection", lv.get("light.ff") == "ok"
          and lv.get("light.collection") == "ok", str(lv))
    r = subprocess.run(exe + ["transient", "RW: Ge photodiode 1550nm", "--terminal", "Anode (p+)", "--shape", "dc",
                              "--high", "-2", "--circuit", "V", "--t-end", "1.5e-9", "--light-pulse",
                              "1e-10, 1e-11, 8e-10, 1e-11", "--no-plot", "--json", "-o", os.path.join(TMP, "ge_tr")],
                       capture_output=True, text=True, encoding="utf-8")
    try:
        m = json.loads(r.stdout)["transient"]["metrics"]
        ok = 2e-11 < m.get("tr_ph", 0) < 5e-10 and 0.8 < m.get("coll", 0) < 1.01
    except Exception:
        ok = False; m = {}
    check("transient --light-pulse: a Ge photodiode's photocurrent rise and collected charge", ok,
          f"rise {m.get('tr_ph')}, collected {m.get('coll')} " + r.stderr.strip()[-200:])
    # band-to-band tunnelling: the check estimates it, and warns when it is off
    zen = os.path.join(TMP, "zen.json"); zoff = os.path.join(TMP, "zen_off.json")
    d, _ = SA.derive("RW: Si Zener 5.1V (1N4733A)"); SA.save_device(d, zen)
    d, _ = SA.derive("RW: Si Zener 5.1V (1N4733A)", sets=["solver.btbt=false"]); SA.save_device(d, zoff)
    lv = {f["code"]: f["level"] for f in SA.check_device(zen).findings}
    lw = {f["code"]: f["level"] for f in SA.check_device(zoff).findings}
    check("check: the Zener's tunnelling estimate; a warning with tunnelling off",
          lv.get("junction.tunnelling") == "info" and lw.get("junction.no_btbt") == "warn", f"{lv} / {lw}")
    # a netlist with stabilized cycles: a half-wave rectifier into 2 uF || 100 ohm, 100 kHz
    net = os.path.join(TMP, "half_ss.cir")
    with open(net, "w", encoding="utf-8") as f:
        f.write("V1 in 0 sin(0 100 100k)\nR1 in a 10\nCL k 0 2u\nRL k 0 100\ndevice Anode=a Cathode=k\n")
    r = subprocess.run(exe + ["transient", "PiN rectifier", "--netlist", net, "--stabilize", "--max-cycles", "8",
                              "--no-plot", "--json", "-o", os.path.join(TMP, "net_ss")],
                       capture_output=True, text=True, encoding="utf-8")
    try:
        m = json.loads(r.stdout)["transient"]["metrics"]; ok = bool(m.get("steady")) and m.get("cycles", 99) <= 8
    except Exception:
        ok = False; m = {}
    check("transient --netlist --stabilize: the cycles compared, the run stops when they repeat", ok,
          f"cycles {m.get('cycles')} " + r.stderr.strip()[-200:])
    # trap dynamics: the emission rate, and the check's notes on a transient with deep levels
    import semidefects as SD
    lv = SD.Level("A", "Ec", 0.40, 1e-15, 1e-15)
    en, ep = SA.trap_emission(lv, "Si", 300.)
    ref = 1e-15 * math.sqrt(3 * 1.380649e-23 * 300 / (0.26 * 9.1093837015e-31)) * 100 * 2.86e19 * \
        math.exp(-0.40 / (1.380649e-23 * 300 / 1.602176634e-19))
    check("trap_emission: e_n of Si Ec - 0.40 eV, 1e-15 cm^2 at 300 K (sigma v_th N_c exp(-E/kT))", rel(en, ref) < 1e-9,
          f"{en:.4g} vs {ref:.4g} /s")
    dd, _ = SA.derive("PN Diode", sets=["run=transient", "transient.t_end=1e-6"])
    dd["defects"] = [SD.Defect("Deep trap (custom)", shape="everywhere", density=1e14,
                               level=("A", "Ec", 0.40, 1e-15, 1e-15)).to_dict()]
    p_off = os.path.join(TMP, "trap_off.json"); SA.save_device(dd, p_off)
    dd2 = copy.deepcopy(dd); dd2["solver"]["trapdyn"] = True
    p_on = os.path.join(TMP, "trap_on.json"); SA.save_device(dd2, p_on)
    lo = {f["code"]: f["level"] for f in SA.check_device(p_off).findings}
    ln = {f["code"]: f["level"] for f in SA.check_device(p_on).findings}
    check("check: a slow deep level in a 1 us transient - a note with trap dynamics off, its emission time with it on",
          lo.get("traps.static") == "info" and ln.get("traps.dynamics") == "info" and "trapdyn" in
          SA.models_text(M.M_TRD), f"{lo} / {ln}")
    # snapback: the trigger and holding points of an S-shaped curve
    Ii = np.geomspace(1e-12, 1e-4, 40)
    Vv = np.where(Ii < 1e-8, 30. + 4. * (np.log10(Ii) + 12.) / 4., 34. - 13. * np.tanh((np.log10(Ii) + 8.) / 1.5))
    sb = M.snapback_points(Vv, Ii)
    check("snapback_points: the trigger and holding points of an S-curve", sb is not None and abs(sb["Vt1"] - 34.) < 0.5
          and sb["Vh"] < 22., str(sb))


def t_0210():
    section("13. 0.2.10: a gate-driven switch in a netlist - its switching numbers, no diode-recovery checks; "
            "the drain's voltage peak against the device's breakdown")
    exe = [sys.executable, os.path.join(HERE, "semiagent.py")]
    recovery = ("physics.qrr_charge", "physics.storage", "physics.ta", "physics.triangle", "physics.softness",
                "physics.kingston", "typical.trr", "physics.recovery")
    # a small NMOS turned off and on through R_G (validate.py section 30's double pulse), from the command line
    net = os.path.join(TMP, "dp_nmos.cir")
    with open(net, "w", encoding="utf-8") as f:
        f.write("Vdc dc 0 1\nLload dc sw 1 ic=1e-5\nDfw sw dc is=1e-12 n=1 cj=1e-17\n"
                "Vg gd 0 pwl(0 1.5 0.2n 1.5 0.3n 0 3n 0 3.1n 1.5)\nRg gd g 2meg\n"
                "device Gate=g Drain=sw Source=0 Bulk=0\n")
    out = os.path.join(TMP, "dp_nmos")
    r = subprocess.run(exe + ["transient", "NMOS", "--netlist", net, "--t-end", "6e-9", "--no-plot", "--json", "-o", out],
                       capture_output=True, text=True, encoding="utf-8")
    try:
        m = json.loads(r.stdout)["transient"]["metrics"]
        rk = [k for k in M.TR_RECOVERY_KEYS if k in m and k != "didt"]     # (di/dt: the turn-on's)
        ok = m.get("Eoff", 0) > 0 and m.get("Eon", 0) > 0 and not rk
    except Exception:
        ok = False; m = {}; rk = []
    check("transient --netlist, an NMOS double pulse: E_off and E_on, and none of a diode's recovery numbers", ok,
          f"{rk} " + r.stderr.strip()[-200:])
    lv = {}
    if ok:
        lv = {f["code"]: f["level"] for f in SA.assess(out).findings}
    check("assess: the switching numbers, no diode-recovery check", lv.get("physics.switching") == "info"
          and not [c for c in recovery if c in lv], str(lv))
    # a run of 0.2.9 (its metrics still carry the recovery numbers): the 2-D MOSFET's drain overshooting to 103 V
    d, _ = SA.load_device("Circuit: double-pulse test, Si power MOSFET")
    m = dict(Eoff=1.46e-6, tdoff=8.512e-9, tf=2.33e-9, VDSpk=103.1, dvdt=6.231e9, Ioff=20.07, Voff=28.7,
             IRM=-4.2, trr=3.1e-9, Qrr=6e-9, S=0.4, ta=2.2e-9, tb=0.9e-9, t0=3.3e-8, IF=20.07, didt=-1.47e10,
             QsF=2e-9, Qs0=1e-9, Erec=-1e-7, done=False, npts=900, t_end=1.359e-7)
    run = os.path.join(TMP, "dpt029"); os.makedirs(run, exist_ok=True)
    P = dict(device=d.get("name"), kind="transient", seconds=9780., die_cells=1., out=run,
             transient=dict(settings=M.tr_settings(d.get("transient")), text="circuit netlist", t_end=1.359e-7,
                            metrics=m, stats=dict(steps=900, rejected=40), path="coupled Newton",
                            lifetime=dict(tau_n=1e-6, tau_p=1e-6, region="n epi", material="Si", doping=8e15)))
    SA.save_device(d, os.path.join(run, "device.json"))
    with open(os.path.join(run, "params.json"), "w", encoding="utf-8") as f:
        json.dump(P, f)
    ra = SA.assess(run); lv = {f["code"]: f["level"] for f in ra.findings}
    bv = ra.facts.get("breakdown_estimate_V")
    check("assess of a 0.2.9 run: no recovery checks; the 103 V peak past the breakdown estimate (impact ionisation "
          "off) is a warning", lv.get("physics.overshoot_bv") == "warn" and lv.get("physics.switching") == "info"
          and not [c for c in recovery if c in lv] and bv is not None and 50. < bv < 80., f"BV ≈ {bv} V, {lv}")
    txt = SA.transient_text(P)
    check("transient text: turn-off on its own line, no recovery lines", "turn-off of 20.07 A at 28.7 V" in txt
          and "recovery energy" not in txt and "forward current before" not in txt and "turn-on" not in txt, txt[-300:])
    m.update(VDSpk=42.)
    with open(os.path.join(run, "params.json"), "w", encoding="utf-8") as f:
        json.dump(P, f)
    lv = {f["code"]: f["level"] for f in SA.assess(run).findings}
    check("... a 42 V peak is below it (ok)", lv.get("physics.overshoot") == "ok" and "physics.overshoot_bv" not in lv,
          str(lv))


def t_ac():
    section("14. Small-signal AC (0.3.0)")
    exe = [sys.executable, os.path.join(HERE, "semiagent.py")]
    out = os.path.join(TMP, "cli_ac")
    r = subprocess.run(exe + ["ac", "NMOS", "--f0", "1e8", "--f1", "1e11", "--ppd", "1", "--json", "-o", out],
                       capture_output=True, text=True, encoding="utf-8")
    try:
        js = json.loads(r.stdout); p = js["points"][0]
        ok = (js["kind"] == "ac" and js["input"] == "Gate" and js["output"] == "Drain" and p["ac_ok"]
              and 1e10 < p["fT_Hz"] < 1e11 and p["fmax_Hz"] > p["fT_Hz"] and p["gm_S"] > 0 and p["Cin_F"] > p["Crss_F"] > 0)
    except Exception as e:
        ok = False; p = str(e)
    check("ac NMOS --json: f_T 10-100 GHz, f_max above it, g_m > 0, C_in > C_rss > 0", ok, str(p)[:200] + r.stderr.strip()[-200:])
    check("... ac.csv, ac.png and params.json written", all(os.path.isfile(os.path.join(out, f))
                                                           for f in ("ac.csv", "ac.png", "params.json")), out)
    txt = SA.ac_text(js) if ok else ""
    check("ac text: the ports and f_T on the bias line", "Gate → Drain" in txt and "f_T" in txt, txt[:300])
    r = subprocess.run(exe + ["ac", "PN Diode", "--in", "Anode", "--f0", "1e3", "--f1", "1e3", "--json", "-o",
                              os.path.join(TMP, "cli_ac1")], capture_output=True, text=True, encoding="utf-8")
    try:
        js = json.loads(r.stdout); p = js["points"][0]; ok = js["output"] is None and p["C_lowf_F"] > 0 and p["ac_ok"]
    except Exception as e:
        ok = False; p = str(e)
    check("ac PN Diode --in Anode (no output terminal): a one-port, its capacitance", ok, str(p)[:200] + r.stderr.strip()[-200:])


def t_fd():
    section("15. Fermi-Dirac statistics (0.3.0)")
    exe = [sys.executable, os.path.join(HERE, "semiagent.py")]
    dev = os.path.join(TMP, "nmos_fd.json")
    r = subprocess.run(exe + ["derive", "NMOS", "--set", "solver.fermi_dirac=true", "-o", dev], capture_output=True,
                       text=True, encoding="utf-8")
    ok = r.returncode == 0 and os.path.isfile(dev)
    if ok:
        with open(dev, encoding="utf-8") as f:
            ok = json.load(f)["solver"].get("fermi_dirac") is True
    check("derive --set solver.fermi_dirac=true: the switch in the device file", ok, r.stderr.strip()[-200:])
    r = subprocess.run(exe + ["check", dev, "--json"], capture_output=True, text=True, encoding="utf-8")
    try:
        codes = [f["code"] for f in json.loads(r.stdout)["findings"]]
    except Exception as e:
        codes = [str(e)]
    check("check: Fermi-Dirac with band-gap narrowing on is pointed out (stats.fd_bgn)", "stats.fd_bgn" in codes, str(codes)[:200])
    I = []
    for d in ("NMOS", dev):
        r = subprocess.run(exe + ["run", d, "--no-sweep", "--no-plot", "--json", "--out", os.path.join(TMP, "fd_run")],
                           capture_output=True, text=True, encoding="utf-8")
        try:
            bp = json.loads(r.stdout)["bias_point"]
            I.append(bp["terminals"][1]["I_A"] if bp["converged"] else float("nan"))
        except Exception:
            I.append(float("nan"))
    ok = all(x == x for x in I) and abs(I[1] / I[0] - 1) < 0.03
    check("run NMOS with and without it: both converge, I_D within 3 % (the channel is barely degenerate)", ok, str(I))


def t_selfheat():
    section("16. Self-heating (0.3.0)")
    exe = [sys.executable, os.path.join(HERE, "semiagent.py")]
    r = subprocess.run(exe + ["run", "NMOS", "--no-sweep", "--no-plot", "--json", "--selfheat", "Bulk=0",
                              "--out", os.path.join(TMP, "sh_run")], capture_output=True, text=True, encoding="utf-8")
    try:
        sh = json.loads(r.stdout)["bias_point"]["self_heating"]
        ok = (sh["sinks"] == ["Bulk"] and 300. < sh["T_dev"] <= sh["Tmax"] < 310. and abs(sh["P_joule"] + sh["P_rec"] - sh["P_VI"])
              < 1e-6 * sh["P_VI"] and not sh["runaway"])
    except Exception as e:
        ok = False; sh = str(e)
    check("run NMOS --selfheat Bulk=0: T_max a little above 300 K, the heat = sum V I", ok, str(sh)[:300] + r.stderr.strip()[-200:])
    r = subprocess.run(exe + ["run", "NMOS", "--no-sweep", "--no-plot", "--selfheat", "Nowhere=0",
                              "--out", os.path.join(TMP, "sh_run2")], capture_output=True, text=True, encoding="utf-8")
    check("run --selfheat with a sink that is not a contact: refused with a message", r.returncode != 0 and "Nowhere" in r.stderr,
          r.stderr.strip()[-200:])
    dev = os.path.join(TMP, "nmos_sh.json")
    subprocess.run(exe + ["derive", "NMOS", "--set", 'solver.selfheat={"on": true, "sinks": {}}', "-o", dev],
                   capture_output=True, text=True, encoding="utf-8")
    r = subprocess.run(exe + ["check", dev, "--json"], capture_output=True, text=True, encoding="utf-8")
    try:
        codes = [f["code"] for f in json.loads(r.stdout)["findings"]]
    except Exception as e:
        codes = [str(e)]
    check("check: self-heating without a heat sink is an error (selfheat.nosink)", "selfheat.nosink" in codes, str(codes)[:200])


def t_031():
    section("17. Paths, process implants, strain and hot carriers (0.3.1)")
    exe = [sys.executable, os.path.join(HERE, "semiagent.py")]
    out = os.path.join(TMP, "cut.csv")
    r = subprocess.run(exe + ["cut", "PN Diode", "--path", "10,20,100; 500,120,100; 990,180,100", "--out", out, "--json"],
                       capture_output=True, text=True, encoding="utf-8")
    try:
        js = json.loads(r.stdout); ok = js["converged"] and js["samples"] > 20 and os.path.isfile(out)
        with open(out, encoding="utf-8") as f:
            head = [ln for ln in f if not ln.startswith("#")][0]
        ok = ok and head.startswith("s_nm,x_nm,y_nm,z_nm,Ec_eV") and "E_along_Vcm" in head
    except Exception as e:
        ok = False; head = str(e)
    check("cut: a smooth path through the PN Diode -> CSV with the bands and the field along it", ok,
          (r.stderr.strip()[-200:] or head[:120]))
    r = subprocess.run(exe + ["hot", "65nm NMOS (halo, LDD, spacers)", "--bias", "Drain=1.5", "--json"],
                       capture_output=True, text=True, encoding="utf-8")
    try:
        js = json.loads(r.stdout)
        ok = js["converged"] and 0 < js["Ig_A"] < js["Isub_est_A"] < js["ID_A"] and js["Em_Vcm"] > 1e5
    except Exception as e:
        ok = False; js = {"error": str(e)}
    check("hot: the 65 nm NMOS at V_D = 1.5 V - 0 < I_g < I_sub < I_D, a peak field above 1e5 V/cm", ok,
          (r.stderr.strip()[-200:] or str({k: js.get(k) for k in ("Ig_A", "Isub_est_A", "ID_A", "Em_Vcm")})))
    t = M._mos65("p", sige=0.25); js = M.template_device_json("x", t)
    M.check_device_json(js)
    d = M.device_from_json(json.loads(json.dumps(js)))[0]
    ok = (len(d["layers"]) == len(t["layers"]) and len(d["implants"]) == len(t["implants"]) and
          any(getattr(q, "xge", 0.) == 0.25 for q in d["regs"]) and d["implants"][0].species == t["implants"][0].species)
    check("device file: layers, recipe implants (species, tilt, rotations, masks, anneal) and SiGe travel", ok)
    bad = dict(js, layers=[dict(mat="Si3N4", x0=0, x1=10, z0=0, z1=1e9, h0=5, h1=2, stress=1.)])
    try:
        M.check_device_json(bad); ok = False
    except ValueError:
        ok = True
    check("device file: a layer whose top lies below its bottom is refused", ok)
    names = [k for k in M.TEMPLATES if k.startswith("65nm")]
    check("six 65 nm templates, each with an A/B variant", len(names) == 6 and all(k in M.TEMPLATE_VARIANTS for k in names),
          ", ".join(names))

if __name__ == "__main__":
    t0 = time.time()
    try:
        for fn in (t_materials, t_mobility, t_breakdown, t_templates, t_families, t_pn_physics, t_derive, t_grid,
                   t_waveform, t_transient, t_cli, t_029, t_0210, t_ac, t_fd, t_selfheat, t_031):
            fn()
    finally:
        shutil.rmtree(TMP, ignore_errors=True)
    bad = [n for n, ok in RESULTS if not ok]
    print(f"\n{len(RESULTS) - len(bad)}/{len(RESULTS)} passed in {time.time() - t0:.0f} s")
    if bad:
        print("FAILED: " + "; ".join(bad))
        sys.exit(1)
