#!/usr/bin/env python3
"""Release check on your own computer: runs the test suites and writes one
short report (check_release_output.txt) to paste back - only the summary
lines, every failure and the key numbers, not the whole logs.

    python tests/check_release.py              # standard, about 20-30 minutes
    python tests/check_release.py --full       # + every template and the full GUI smoke
                                               #   test in both layouts, about 1.5 hours
    python tests/check_release.py --only gui   # one stage: env, platform, validate, agent,
                                               #   gui, numbers (comma-separated)

Windows: run it from the unzipped folder (py tests\\check_release.py) after
install.bat; WSL/Linux: python3 tests/check_release.py.  The full logs go to
check_release_logs/ next to the report, in case a failure needs them.
"""
import os, sys, time, json, platform, subprocess, argparse, hashlib, re

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
OUT = os.path.join(os.getcwd(), "check_release_output.txt")
LOGS = os.path.join(os.getcwd(), "check_release_logs")
REPORT = []


def say(line=""):
    print(line, flush=True); REPORT.append(line)


def run(name, args, timeout, env=None):
    """Run one stage; its whole output goes to the log folder."""
    t0 = time.time()
    e = dict(os.environ); e.setdefault("MPLBACKEND", "Agg"); e.pop("MATPLOTLIBRC", None)
    if env: e.update(env)
    try:
        r = subprocess.run([PY] + args, cwd=HERE, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout, env=e)
        out, code = (r.stdout or "") + (r.stderr or ""), r.returncode
    except subprocess.TimeoutExpired as ex:
        out = ((ex.stdout or b"").decode("utf-8", "replace") if isinstance(ex.stdout, bytes) else (ex.stdout or "")) + \
            f"\n!! timed out after {timeout} s"
        code = -1
    os.makedirs(LOGS, exist_ok=True)
    with open(os.path.join(LOGS, name + ".log"), "w", encoding="utf-8") as f:
        f.write(out)
    return out, code, time.time() - t0


def tail_lines(out, pat, n=40):
    return [ln.rstrip() for ln in out.splitlines() if re.search(pat, ln)][:n]


def stage_env():
    say("== environment")
    say(f"python {platform.python_version()} on {platform.platform()}, {os.cpu_count()} CPUs")
    try:
        import numpy, matplotlib
        say(f"numpy {numpy.__version__}, matplotlib {matplotlib.__version__}")
    except Exception as e:
        say(f"!! numpy/matplotlib: {e}")
    sys.path.insert(0, HERE)
    try:
        import main as M
        core = getattr(M, "_SO", "?")
        h = hashlib.sha256(open(core, "rb").read()).hexdigest()[:12] if os.path.isfile(str(core)) else "?"
        say(f"SemiSim {M.VERSION}, core {os.path.basename(str(core))} sha256 {h}, {len(M.TEMPLATES)} templates")
    except Exception as e:
        say(f"!! main.py does not load: {e}")
    try:
        r = subprocess.run(["git", "log", "--oneline", "-1"], cwd=HERE, capture_output=True, text=True)
        if r.returncode == 0: say("git " + r.stdout.strip())
    except Exception:
        pass


def stage_platform():
    out, code, dt = run("platform", [os.path.join("tests", "test_platform.py")], 900)
    last = [ln for ln in out.strip().splitlines()][-1:] or ["(no output)"]
    say(f"== platform test: {'passed' if code == 0 else 'FAILED'} ({dt:.0f} s): {last[0][:200]}")
    if code != 0:
        for ln in out.strip().splitlines()[-15:]: say("   " + ln[:220])


def stage_validate(full):
    args = ["validate.py"] + (["--templates"] if full else ["--only", "42,43"])
    out, code, dt = run("validate_new" if not full else "validate_full", args, 4 * 3600 if full else 1800)
    summ = tail_lines(out, r"checks passed")
    say(f"== validate.py {' '.join(args[1:])} ({dt / 60:.1f} min): " + (summ[-1] if summ else f"no summary, exit {code}"))
    for ln in tail_lines(out, r"\[FAIL\]|Traceback|Error", 40): say("   " + ln[:240])
    if not full:
        out, code, dt = run("validate_quick", ["validate.py", "--quick"], 3600)
        summ = tail_lines(out, r"checks passed")
        say(f"== validate.py --quick, every section's first checks ({dt / 60:.1f} min): " +
            (summ[-1] if summ else f"no summary, exit {code}"))
        for ln in tail_lines(out, r"\[FAIL\]|Traceback", 40): say("   " + ln[:240])
    # the numbers of the new sections, for comparing computers
    for ln in tail_lines(out if full else open(os.path.join(LOGS, "validate_new.log"), encoding="utf-8").read(),
                         r"65nm|SiGe 25|breakdown estimate|lucky", 20):
        say("   " + ln.strip()[:200])


def stage_agent():
    out, code, dt = run("agent", [os.path.join("tests", "test_agent.py")], 3600)
    summ = tail_lines(out, r"^\d+/\d+ passed")
    say(f"== tests/test_agent.py ({dt / 60:.1f} min): " + (summ[-1] if summ else f"no summary, exit {code}"))
    for ln in tail_lines(out, r"\[FAIL\]|Traceback|FAILED", 30): say("   " + ln[:240])


def stage_gui(full):
    for flat in ((False, True) if full else (False,)):
        args = [os.path.join("tests", "gui_smoke.py")] + (["--flat"] if flat else [])
        env = None if full else {"SEMISIM_SMOKE_ONLY": "0.3.1|PN diode solves|every plot tab draws|panel toggles|"
                                                       "pinned sweeps|doping profiles|failed run"}
        out, code, dt = run("gui" + ("_flat" if flat else ""), args, 3 * 3600 if full else 1800, env)
        ok = len(tail_lines(out, r"^\s+ok\s", 500))
        say(f"== tests/gui_smoke.py{' --flat' if flat else ''}{'' if full else ' (0.3.1 steps + a few)'} "
            f"({dt / 60:.1f} min): {ok} steps ok, " + ("passed" if code == 0 else f"FAILED (exit {code})"))
        for ln in tail_lines(out, r"!!|FAILED|Traceback|Error", 30): say("   " + ln[:240])


NUMBERS = r'''
import sys, time, json; sys.path.insert(0, ".")
import numpy as np, main as M, semihot as H
out = {}
def fom(t, sg=1.):
    cons = t["cons"]; M.setup_device(t, models=t.get("models", 255))
    def tr(VD):
        v = [0., VD, 0., 0.]; M.run_point(cons, [], None, v)
        R = M.run_sweep(cons, [2], 0., sg * 1.2, 13, vapp=v, refine=False)
        return np.abs(np.asarray(R["V"])), np.abs(np.asarray(R["I"])[:, 1]) / (t["Lz"] * 1e-3)
    V, Il = tr(sg * 0.05); vt = H.vth_gm(V, Il, 0.05)[0]; V2, Is = tr(sg * 1.2)
    return dict(Vth=round(float(vt), 4), Ion_uA_um=round(float(Is[-1] * 1e6), 1), Ioff_A_um=float("%.3g" % Is[0]))
t0 = time.time()
for nm, kw, sg in (("NMOS", {}, 1.), ("NMOS no halo", dict(halo=False), 1.), ("NMOS liner", dict(liner=1.5), 1.),
                   ("PMOS", dict(pol="p"), -1.), ("PMOS eSiGe", dict(pol="p", sige=0.25), -1.)):
    out[nm] = fom(M._mos65(**kw), sg)
for nm, st in (("inverter", False), ("inverter strained", True)):
    t = M._inv65(strain=st); cons = t["cons"]; M.setup_device(t, models=255)
    vin = M.group_of(cons, "Vin"); o = M.group_of(cons, "Out"); v = [c.V for c in cons]
    for k in vin: v[k] = 0.
    M.run_point(cons, o, None, v)
    R = M.run_sweep(cons, vin, 0., 1.2, 13, flt=o, vapp=v, refine=True)
    V = np.asarray(R["V"]); Vo = np.asarray(R["Vf"], float).ravel()[:len(V)]
    k = int(np.argmin(np.abs(Vo - V))); out[nm] = dict(V_M=round(float(V[k]), 3), converged=bool(all(R["conv"])))
out["seconds"] = round(time.time() - t0)
print("NUMBERS " + json.dumps(out))
'''


def stage_numbers():
    out, code, dt = run("numbers", ["-c", NUMBERS], 3600)
    m = [ln for ln in out.splitlines() if ln.startswith("NUMBERS ")]
    say(f"== 65 nm numbers ({dt / 60:.1f} min)" + ("" if m else f": FAILED (exit {code})"))
    if m:
        d = json.loads(m[-1][8:])
        for k, v in d.items():
            say(f"   {k}: {v}")
    else:
        for ln in out.strip().splitlines()[-12:]: say("   " + ln[:220])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    st = [s.strip() for s in a.only.split(",") if s.strip()] or ["env", "platform", "validate", "agent", "gui", "numbers"]
    t0 = time.time()
    say(f"SemiSim 3D release check ({'full' if a.full else 'standard'}), {time.strftime('%Y-%m-%d %H:%M')}")
    for s in st:
        try:
            {"env": stage_env, "platform": stage_platform, "validate": lambda: stage_validate(a.full),
             "agent": stage_agent, "gui": lambda: stage_gui(a.full), "numbers": stage_numbers}[s]()
        except Exception as e:
            say(f"!! stage {s}: {type(e).__name__}: {e}")
        with open(OUT, "w", encoding="utf-8") as f:            # written after every stage
            f.write("\n".join(REPORT) + "\n")
    say(f"== done in {(time.time() - t0) / 60:.1f} min")
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(REPORT) + "\n")
    print(f"\nReport: {OUT}  (paste it back; full logs in {LOGS})")


if __name__ == "__main__":
    main()
