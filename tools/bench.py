#!/usr/bin/env python3
"""Timing benchmark of the solver on the 2-D power devices.

    python3 tools/bench.py                    # every case, table on screen + bench.json
    python3 tools/bench.py vdmos_transfer     # one case (names: --list)
    python3 tools/bench.py --method gummel    # force a solver method (when the core offers a choice)
    python3 tools/bench.py --compare old.json # put an earlier run's times beside these

The cases are the work that a faster 2-D solver has to speed up: DC sweeps of
the VDMOS, IGBT and GaN HEMT templates, an IGBT blocking sweep, and two 2-D
transients (a VDMOS gate ramp and an IGBT turn-off).  Each case has a time
budget; a case that runs out of it is stopped and reported as such.  Run it
on an otherwise idle computer: the numbers are wall-clock times.
"""
import argparse
import json
import os
import sys
import threading
import time

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import numpy as np                       # noqa: E402

import semiagent as A                    # noqa: E402  (imports main.py without a window)
M = A.M
METHODS = ("auto", "newton", "gummel")


def _setup(name, nets=None, bias=None, method=None):
    """Load a template, join contacts into nets ({label prefix: net}), set
    contact voltages ({net or label: V}), build it in the core."""
    d, _ = A.load_device(name)
    t, solver, models, T, graded = A.unpack(d)
    cons = t["cons"]
    for c in cons:
        for pre, net in (nets or {}).items():
            if c.label.startswith(pre):
                c.net = net
    for c in cons:
        key = (getattr(c, "net", "") or c.label)
        if bias and key in bias:
            c.V = float(bias[key])
    if method is not None:                    # (setup_device sets the solver tuple's method)
        solver = tuple(solver[:7]) + (method,)
    M.setup_device(t, solver=solver, models=models, T=T, graded=graded)
    return d, t, cons, models


def _size(t):
    st = M.get_state()
    return int(len(st[0])) if st is not None else 0


class Budget:
    """Stops the core after `sec` seconds (the run then returns what it has)."""

    def __init__(self, sec):
        self.sec, self.hit = sec, False
        self.tm = threading.Timer(sec, self._stop)

    def _stop(self):
        self.hit = True
        M.api_stop()

    def __enter__(self):
        M.api_unstop(); self.tm.start(); return self

    def __exit__(self, *a):
        self.tm.cancel(); M.api_unstop()


def case_sweep(name, sweep_net, Vs, Ve, N, nets=None, bias=None, max_fail=0, budget=900, method=None):
    d, t, cons, models = _setup(name, nets, bias, method)
    vapp = [float(c.V) for c in cons]
    tgt = M.group_of(cons, sweep_net)
    t0 = time.time()
    with Budget(budget) as b:
        ok, _ = M.run_point(cons, None, None, vapp)
        t_point = time.time() - t0
        R = M.run_sweep(cons, tgt, Vs, Ve, N, None, None, vapp=vapp, refine=True,
                        max_fail=max_fail if models & M.M_II else 0)
    conv = np.asarray(R["conv"], bool)
    V = np.asarray(R["V"], float)
    return dict(nodes=_size(t), seconds=time.time() - t0, point_s=t_point, point_ok=bool(ok),
                points=int(len(V)), converged=int(conv.sum()),
                reached=float(V[conv][-1]) if conv.any() else None, stopped=b.hit,
                newton_its=int(M.api_stat(4)), V=[float(x) for x in V],
                I=[[float(x) for x in i] for i in R["I"]])


def case_transient(name, drive_net, wave, circ, t_end, nets=None, bias=None, rtol=1e-3, budget=900, method=None):
    d, t, cons, models = _setup(name, nets, bias, method)
    vapp = [float(c.V) for c in cons]
    t0 = time.time()
    with Budget(budget) as b:
        ok, _ = M.run_point(cons, None, None, vapp)
        s = M.tr_settings(dict(tgt=drive_net, wave=wave, circ=circ, t_end=t_end, periods=0., rtol=rtol))
        R = M.run_transient_dev(cons, s, (t["Lx"], t["Ly"], t["Lz"]), d.get("power"), nsnap=0)
    st = R.get("stats", {})
    tt = np.asarray(R.get("t", [0.]), float)
    drv = M.group_of(cons, drive_net)
    I = np.asarray(R.get("I", []), float)
    return dict(nodes=_size(t), seconds=time.time() - t0, point_ok=bool(ok), steps=int(st.get("steps", 0)),
                rejected=int(st.get("rejected", 0)), t_reached=float(tt[-1]) if len(tt) else 0.,
                t_end=t_end, newton=bool(st.get("newton", False)), stopped=b.hit,
                t=[float(x) for x in tt], I=[float(x) for x in (I[:, drv[0]] if I.ndim == 2 else I)])


MOS_NETS = {"Gate": "Gate", "Source": "Source"}
IGBT_NETS = {"Gate": "Gate", "Emitter": "Emitter"}
CASES = {
    "vdmos_output": ("VDMOS output sweep, drain 0-20 V (V_GS 10 V)",
                     lambda m, b: case_sweep("VDMOS", "Drain", 0., 20., 21, MOS_NETS, method=m, budget=b)),
    "vdmos_transfer": ("VDMOS transfer sweep, gate 0-10 V (V_DS 5 V)",
                       lambda m, b: case_sweep("VDMOS", "Gate", 0., 10., 21, MOS_NETS, method=m, budget=b)),
    "igbt_on": ("IGBT on-state sweep, collector 0-5 V (V_GE 15 V)",
                lambda m, b: case_sweep("IGBT", "Collector", 0., 5., 26, IGBT_NETS, method=m, budget=b)),
    "gan_output": ("GaN HEMT output sweep, drain 0-10 V",
                   lambda m, b: case_sweep("GaN HEMT", "Drain", 0., 10., 21, method=m, budget=b)),
    "igbt_block": ("IGBT blocking, gate 0 V, collector 0-400 V (impact ionisation on)",
                   lambda m, b: case_sweep("IGBT", "Collector", 0., 400., 21, IGBT_NETS,
                                        bias={"Gate": 0., "Collector": 0.}, max_fail=1, method=m, budget=b)),
    "vdmos_gate_ramp": ("VDMOS transient: gate 10 -> 0 V in 10 ns through 1 kOhm (V_DS 5 V)",
                        lambda m, b: case_transient("VDMOS", "Gate",
                                                 dict(kind="step", v0=10., v1=0., td=2e-9, tr=10e-9),
                                                 dict(kind="RL", R=1e3, L=0.), 20e-9, MOS_NETS, method=m, budget=b)),
    "igbt_turn_off": ("IGBT transient: gate 15 -> 0 V in 50 ns, V_CE 2 V held (tail)",
                      lambda m, b: case_transient("IGBT", "Gate",
                                               dict(kind="step", v0=15., v1=0., td=20e-9, tr=50e-9),
                                               dict(kind="RL", R=10., L=0.), 1e-6, IGBT_NETS, method=m, budget=b)),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("names", nargs="*", help="cases (default: all)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--method", default=None, choices=sorted(METHODS),
                    help="the DC/transient solver, when the core has the choice")
    ap.add_argument("--out", default="bench.json")
    ap.add_argument("--budget", type=float, default=900., help="seconds per case before it is stopped")
    ap.add_argument("--compare", default=None, help="an earlier bench.json")
    a = ap.parse_args(argv)
    if a.list:
        for k, (txt, _) in CASES.items():
            print(f"{k:18s} {txt}")
        return 0
    names = a.names or list(CASES)
    old = json.load(open(a.compare)) if a.compare else {}
    res = {"program": M.VERSION, "threads": M.api_threads(0) if hasattr(M, "api_threads") else None,
           "method": a.method or "default", "created": time.strftime("%Y-%m-%d %H:%M:%S"), "cases": {}}
    for n in names:
        txt, f = CASES[n]
        print(f"{n}: {txt} ...", flush=True)
        r = f(a.method, a.budget)
        res["cases"][n] = r
        print("   " + json.dumps(r), flush=True)
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"\n| case | nodes | time (s) | result |" + (" earlier (s) | speed-up |" if old else ""))
    print("|---|---|---|---|" + ("---|---|" if old else ""))
    for n, r in res["cases"].items():
        if "points" in r:
            what = f"{r['converged']}/{r['points']} points" + (f", up to {r['reached']:g} V" if r["reached"] is not None else "")
        else:
            what = f"{r['steps']} steps, {r['rejected']} rejected, t = {r['t_reached']:.3g} of {r['t_end']:.3g} s"
        if r.get("stopped"):
            what += " (time budget hit)"
        line = f"| {n} | {r['nodes']} | {r['seconds']:.1f} | {what} |"
        if old:
            o = old.get("cases", {}).get(n)
            line += (f" {o['seconds']:.1f} | {o['seconds'] / max(r['seconds'], 1e-9):.2f}x |" if o else " - | - |")
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
