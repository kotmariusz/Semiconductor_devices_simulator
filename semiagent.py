#!/usr/bin/env python3
"""SemiSim 3D agent toolkit - the tools an AI assistant (or you) uses to
design, check, run and judge devices without the window.

    python3 semiagent.py info                      # program, core, CPU threads
    python3 semiagent.py templates [--search TEXT] # the template library
    python3 semiagent.py show "NMOS"               # what a device is made of
    python3 semiagent.py families                  # parametric device families
    python3 semiagent.py new pn --Na 1e17 --Nd 1e16 --bias 0.5 -o pn.json
    python3 semiagent.py derive "PN Diode" --set "regs[n-Si cathode].doping=2e17" -o pn2.json
    python3 semiagent.py check pn.json             # physics before a run (no solving)
    python3 semiagent.py run pn.json               # bias point + sweep, results file, CSV, plot
    python3 semiagent.py assess pn_run             # results against theory and typical values
    python3 semiagent.py diagnose device.json      # why a device does not converge, and a fix
    python3 semiagent.py grid pn.json --vary "regs[1].doping=1e15,1e16,1e17" -o cmp.json --run
    python3 semiagent.py transient "PiN reverse recovery" --assess   # time domain: t_rr, Q_rr, I_RM
    python3 semiagent.py transient "PiN rectifier" --freq 1e6 --tau 1e-7  # rectification vs frequency
    python3 semiagent.py transient "PiN rectifier" --C 5e-6 --Rload 200 --stabilize --assess  # smoothing capacitor
    python3 semiagent.py waveform pn.json --terminal Anode --shape sine --amplitude 0.7 --freq 50
    python3 semiagent.py ac NMOS --f0 1e6 --f1 1e12 --sweep Gate:0.8:2.0:4   # small-signal: f_T, f_max vs bias

Every command takes --json (machine-readable output for an agent).  Device
arguments are a device file (.json), a results file (.npz) or a template name
(exact, or a unique part of it).  Files written here open in the program:
devices with File -> Open device, results with File -> Open results,
comparison grids with Analysis -> Compare devices.

`check` and `assess` compare with closed-form theory computed from the same
material parameters as the solver core (they mirror mat_init in
semiconductor_3d.c; tests/test_agent.py checks that they agree).  They are
estimates for a human or an agent to reason with - not a substitute for the
simulation, and the simulation is not a substitute for measurements.
`transient` runs the core's time-domain solver (charge storage, reverse
recovery, displacement current); the older `waveform` command is a
quasi-static sketch (see its help).
"""
import os, sys, math, json, time, copy, argparse, re

os.environ.setdefault("MPLBACKEND", "Agg")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np                     # noqa: E402
_mm = sys.modules.get("__main__")
if _mm is not None and os.path.basename(getattr(_mm, "__file__", "") or "") == "main.py" and hasattr(_mm, "TEMPLATES"):
    M = _mm                            # imported by the running program: use it (a second copy would reset the core)
else:
    import main as M                   # noqa: E402  (bindings, mesh, sweeps; no window is opened)

AGENT_VERSION = "1"
Q = 1.602176634e-19        # C
KB = 1.380649e-23          # J/K
EPS0 = 8.8541878128e-14    # F/cm
KQ = KB / Q                # V/K


# ══════════════════════════════════════════════════════════════════════
#  MATERIALS (cm units) - a mirror of mat_init() in semiconductor_3d.c
# ══════════════════════════════════════════════════════════════════════
# Eg(T) = Eg0 - a T^2/(T + b); Nc, Nv at 300 K with their T exponents;
# low-field mobility: Masetti (Si) or the Arora/Caughey-Thomas form with the
# core's temperature exponents; v_sat (cm/s); SRH lifetimes (s); impact
# ionisation alpha = g a exp(-(g b/F)^m), a (1/cm), b (V/cm) below / above E0.
def _mat(eg, chi, eps, nc, ncx, nv, nvx, mu, vsat, tau, ii=None, tau_nref=0., bgn=None, masetti=None):
    return dict(eg=eg, chi=chi, eps=eps, nc=nc, ncx=ncx, nv=nv, nvx=nvx, mu=mu, vsat=vsat, tau=tau, ii=ii,
                tau_nref=tau_nref, bgn=bgn, masetti=masetti)

_ARORA_T = dict(mt_min=-0.57, mt_max_n=-2.33, mt_max_p=-2.23, mt_Nref=2.4, mt_alpha=-0.146)
def _mu(nmax, pmax, nmin, pmin, nref_n, nref_p, an, ap, **texp):
    d = dict(_ARORA_T); d.update(texp)
    return dict(nmax=nmax, pmax=pmax, nmin=nmin, pmin=pmin, nref_n=nref_n, nref_p=nref_p, an=an, ap=ap, **d)

MATERIALS = {
    "Si": _mat((1.170, 4.73e-4, 636.), 4.05, 11.7, 2.86e19, 1.58, 3.10e19, 1.85,
               _mu(1417., 470.5, 52.2, 44.9, 9.68e16, 2.23e17, 0.680, 0.719, mt_max_n=-2.5, mt_max_p=-2.2),
               ((1.07e7, -0.87), (8.37e6, -0.52)), (1e-5, 1e-5),
               ii=dict(n=((7.03e5, 1.231e6), (7.03e5, 1.231e6), 4e5, 1.), p=((1.582e6, 2.036e6), (6.71e5, 1.693e6), 4e5, 1.),
                       hw=0.063),
               tau_nref=1e16, bgn=(6.92e-3, 1.3e17, 0.5),
               masetti=dict(n=dict(min1=52.2, min2=52.2, mu1=43.4, Pc=0., Cr=9.68e16, Cs=3.43e20, a=0.680, b=2.0),
                            p=dict(min1=44.9, min2=0., mu1=29.0, Pc=9.23e16, Cr=2.23e17, Cs=6.10e20, a=0.719, b=2.0))),
    "Ge": _mat((0.742, 4.77e-4, 235.), 4.00, 16.2, 1.04e19, 1.5, 6.0e18, 1.5,
               _mu(3900., 1900., 400., 200., 1.30e17, 1.00e17, 0.56, 0.43, mt_min=0., mt_max_n=-1.66, mt_max_p=-2.33,
                   mt_Nref=0., mt_alpha=0.),
               ((6e6, 0.), (5.4e6, 0.)), (1e-3, 1e-3)),
    "GaAs": _mat((1.519, 5.405e-4, 204.), 4.07, 12.9, 4.37e17, 1.5, 8.68e18, 1.5,
                 _mu(9400., 400., 500., 20., 6.0e16, 2.75e17, 0.394, 0.394, mt_min=0., mt_max_n=-2.1, mt_max_p=-2.1,
                     mt_Nref=3.0, mt_alpha=0.),
                 ((7.7e6, 0.), (7.7e6, 0.)), (1e-9, 1e-9),
                 ii=dict(n=((2.99e5, 6.848e5), (2.99e5, 6.848e5), 1e30, 1.6), p=((2.215e5, 6.57e5), (2.215e5, 6.57e5), 1e30, 1.75),
                         hw=0.)),
    "InP": _mat((1.4236, 3.63e-4, 162.), 4.38, 12.5, 5.7e17, 1.5, 1.1e19, 1.5,
                _mu(5200., 150., 400., 10., 3.0e17, 4.9e17, 0.47, 0.40, mt_min=0., mt_max_n=-2.0, mt_max_p=-2.0,
                    mt_Nref=3.25, mt_alpha=0.),
                ((1e7, 0.), (5e6, 0.)), (1e-8, 1e-8)),
    "4H-SiC": _mat((3.265, 6.5e-4, 1300.), 3.70, 9.7, 1.73e19, 1.5, 2.64e19, 1.5,
                   _mu(950., 124., 40., 15.9, 1.94e17, 1.76e19, 0.61, 0.34, mt_min=-0.5, mt_max_n=-2.40, mt_max_p=-2.15,
                       mt_Nref=0., mt_alpha=0.),
                   ((2.2e7, 0.), (1.6e7, 0.)), (1e-6, 1e-7),
                   ii=dict(n=((1.76e8, 3.30e7), (1.76e8, 3.30e7), 1e30, 1.), p=((3.41e8, 2.50e7), (3.41e8, 2.50e7), 1e30, 1.),
                           hw=0.)),
    "GaN": _mat((3.507, 9.09e-4, 830.), 4.10, 8.9, 2.3e18, 1.5, 4.6e19, 1.5,
                _mu(1200., 30., 55., 3., 1.0e17, 3.0e17, 1.0, 2.0, mt_min=-1.02, mt_max_n=-3.84, mt_max_p=-3.84,
                    mt_Nref=0., mt_alpha=0.),
                ((2.5e7, 0.), (2e7, 0.)), (1e-8, 1e-8),
                ii=dict(n=((2.11e9, 3.689e7), (2.11e9, 3.689e7), 1e30, 1.), p=((4.39e6, 1.8e7), (4.39e6, 1.8e7), 1e30, 1.),
                        hw=0.)),
    "AlGaAs": _mat((1.882, 5.58e-4, 295.), 3.827, 12.24, 7.2e17, 1.5, 1.05e19, 1.5,
                   _mu(3500., 250., 200., 15., 6.0e16, 1.0e17, 0.394, 0.394, mt_min=0., mt_max_n=-2.1, mt_max_p=-2.1,
                       mt_Nref=3.0, mt_alpha=0.),
                   ((6e6, 0.), (5e6, 0.)), (1e-9, 1e-9)),
    "AlGaN": _mat((3.990, 9.09e-4, 830.), 3.76, 8.8, 3.2e18, 1.5, 4.6e19, 1.5,
                  _mu(300., 10., 30., 2., 1.0e17, 3.0e17, 1.0, 2.0, mt_min=-1.02, mt_max_n=-3.84, mt_max_p=-3.84,
                      mt_Nref=0., mt_alpha=0.),
                  ((1.5e7, 0.), (1e7, 0.)), (1e-9, 1e-9)),
}
INSULATOR_EPS = dict(M.EPS_R)
# thermal-velocity masses (m0) of the deep-level capture rates, c = sigma v_th (mirror of mat_init)
THERMAL_MASS = {"Si": (0.26, 0.39), "Ge": (0.12, 0.28), "GaAs": (0.067, 0.45), "InP": (0.08, 0.60),
                "4H-SiC": (0.33, 0.80), "GaN": (0.22, 0.80), "AlGaAs": (0.092, 0.50), "AlGaN": (0.25, 1.0)}


def trap_emission(level, mat, T=300.):
    """Thermal emission rates (e_n, e_p) in 1/s of a deep level (semidefects
    Level: ref Ec / Ev / Ei, E in eV, sigma in cm^2) in a semiconductor at T:
    e_n = sigma_n v_th N_c exp(-(E_c - E_T)/kT), e_p likewise - the rates the
    core's trap dynamics uses (detailed balance with its capture rates)."""
    m = MATERIALS[mat]; VT = KQ * T
    eg0, a, b = m["eg"]; Eg = eg0 - a * T * T / (T + b)
    Nc = m["nc"] * (T / 300.) ** m["ncx"]; Nv = m["nv"] * (T / 300.) ** m["nvx"]
    ni = math.sqrt(Nc * Nv) * math.exp(-Eg / (2. * VT))
    me, mh = THERMAL_MASS.get(mat, (0.3, 0.5))
    m0 = 9.1093837015e-31
    vn = math.sqrt(3. * KB * T / (me * m0)) * 100.; vp = math.sqrt(3. * KB * T / (mh * m0)) * 100.
    if level.ref == "Ec":
        n1 = Nc * math.exp(-level.E / VT); p1 = ni * ni / n1
    elif level.ref == "Ev":
        p1 = Nv * math.exp(-level.E / VT); n1 = ni * ni / p1
    else:
        n1 = ni * math.exp(level.E / VT); p1 = ni * math.exp(-level.E / VT)
    return level.sn * vn * n1, level.sp * vp * p1
CORE_MATERIAL_SOURCE = "mat_init() in semiconductor_3d.c (see docs/SOURCES.md)"


def is_semi(mat):
    return mat in MATERIALS


def eps_of(mat):
    """Permittivity (F/cm) of a material."""
    if mat in MATERIALS:
        return MATERIALS[mat]["eps"] * EPS0
    return INSULATOR_EPS.get(mat, 3.9) * EPS0


def Eg(mat, T=300.):
    a0, a, b = MATERIALS[mat]["eg"]
    return a0 - a * T * T / (T + b)


def NcNv(mat, T=300.):
    m = MATERIALS[mat]
    return m["nc"] * (T / 300.) ** m["ncx"], m["nv"] * (T / 300.) ** m["nvx"]


def ni(mat, T=300.):
    """Intrinsic density (cm^-3) as the core computes it."""
    nc, nv = NcNv(mat, T)
    return math.sqrt(nc * nv) * math.exp(-Eg(mat, T) / (2. * KQ * T))


def bgn(mat, N):
    """Band-gap narrowing (eV) of the core's Klaassen form (Si only; 0 elsewhere)."""
    p = MATERIALS[mat].get("bgn")
    if not p or N < 1.:
        return 0.
    E, Nr, C = p
    L = math.log(N / Nr)
    return E * (L + math.sqrt(L * L + C))


def mobility(mat, N, carrier="n", T=300.):
    """Low-field bulk mobility (cm^2/Vs) at total doping N (cm^-3) - the core's mob_low()."""
    m = MATERIALS[mat]; N = max(float(N), 1.); tr = T / 300.; mu = m["mu"]
    if m.get("masetti"):
        p = m["masetti"][carrier]
        muL = (mu["nmax"] if carrier == "n" else mu["pmax"]) * tr ** (mu["mt_max_n"] if carrier == "n" else mu["mt_max_p"])
        v = (p["min1"] * math.exp(-p["Pc"] / N) + (muL - p["min2"]) / (1. + (N / p["Cr"]) ** p["a"])
             - p["mu1"] / (1. + (p["Cs"] / N) ** p["b"]))
        return max(v, 1e-2)
    h = carrier == "p"
    mumin = (mu["pmin"] if h else mu["nmin"]) * tr ** mu["mt_min"]
    mumax = (mu["pmax"] if h else mu["nmax"]) * tr ** (mu["mt_max_p"] if h else mu["mt_max_n"])
    nref = (mu["nref_p"] if h else mu["nref_n"]) * tr ** mu["mt_Nref"]
    al = (mu["ap"] if h else mu["an"]) * tr ** mu["mt_alpha"]
    mumax = max(mumax, mumin)
    return mumin + (mumax - mumin) / (1. + (N / nref) ** al)


def vsat(mat, carrier="n", T=300.):
    v0, x = MATERIALS[mat]["vsat"][0 if carrier == "n" else 1]
    return v0 * (T / 300.) ** x


def lifetime(mat, carrier="n", N=0., tau_model=True):
    """SRH lifetime (s) of the core: the material default, divided by
    1 + N/1e16 for Si when the tau(N) model is on."""
    m = MATERIALS[mat]; t0 = m["tau"][0 if carrier == "n" else 1]
    if tau_model and m["tau_nref"] > 0:
        t0 = t0 / (1. + N / m["tau_nref"])
    return t0


def has_ionisation(mat):
    return bool(MATERIALS.get(mat, {}).get("ii"))


DIRECT_GAP = ("GaAs", "InP", "GaN", "AlGaAs", "AlGaN")


def btbt_G(mat, F, T=300.):
    """Band-to-band generation (cm^-3 s^-1) at the field F (V/cm) with full
    occupation (D = 1): the core's btbt_F - Hurkx's A 4e14, B 1.9e7 V/cm,
    P 2.5 for silicon, B scaled with Eg(T)^1.5 and P 2 for a direct gap."""
    F = np.asarray(F, float)
    if mat not in MATERIALS:
        return np.zeros_like(F)
    P = 2.0 if mat in DIRECT_GAP else 2.5
    B = 1.9e7 * (Eg(mat, T) / 1.1245) ** 1.5
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        e = B / np.where(F > 0, F, 1e-300)
        return np.where((F > 1e4) & (e < 700.), 4e14 * np.where(F > 0, F, 0.) ** P * np.exp(-np.minimum(e, 700.)), 0.)


def alpha(mat, F, carrier, T=300.):
    """Impact-ionisation coefficient (1/cm) at field F (V/cm): the core's ii_alpha (vectorised)."""
    ii = MATERIALS[mat].get("ii")
    F = np.asarray(F, float)
    if not ii:
        return np.zeros_like(F)
    lo, hi, E0, m = ii[carrier]
    hw = ii.get("hw", 0.)
    g = math.tanh(hw / (2. * KQ * 300.)) / math.tanh(hw / (2. * KQ * T)) if hw > 0 else 1.
    a = np.where(F >= E0, hi[0], lo[0]); b = np.where(F >= E0, hi[1], lo[1])
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        x = g * b / np.where(F > 0, F, 1e-300)
        if m != 1.:
            x = x ** m
        out = np.where((F > 1e3) & (x < 700.), g * a * np.exp(-np.minimum(x, 700.)), 0.)
    return out


# ══════════════════════════════════════════════════════════════════════
#  1-D JUNCTION PHYSICS on a sampled net-doping profile
# ══════════════════════════════════════════════════════════════════════
class Profile:
    """Net doping along a line: s (cm, uniform steps), N (cm^-3, n > 0,
    p < 0, NaN in an insulator), mats (material name per sample).  The ends
    of the line are contacts or the domain boundary.  Depletion
    approximation around one junction: the depleted charge Q (cm^-2) is
    taken from each side outwards (intrinsic samples hold none) until it
    balances; a side whose layer runs out before that - at the end of the
    line, at the next opposite-type layer or at an insulator - is depleted
    through (reach-through / punch-through), the rest of its charge
    sitting at that boundary."""
    def __init__(self, s, N, mats, T=300.):
        self.s = np.asarray(s, float); self.N = np.asarray(N, float); self.mats = list(mats); self.T = float(T)
        self.ds = float(self.s[1] - self.s[0]) if len(self.s) > 1 else 1e-7
        self.eps = np.array([eps_of(m) for m in self.mats])

    def junctions(self, Nmin=1e12):
        """Indices j: a p-n junction lies between samples j and j+1 (an
        intrinsic layer between p and n: j is its middle)."""
        sg = np.where(np.isfinite(self.N) & (np.abs(self.N) > Nmin), np.sign(self.N), 0.)
        out = []; last = None; lastk = None
        for k, v in enumerate(sg):
            if v == 0:
                continue
            if last is not None and v != last:
                out.append((lastk + k - 1) // 2 if k - lastk > 1 else lastk)
            last, lastk = v, k
        return out

    def _sign_from(self, j, direction):
        rng = range(j, -1, -1) if direction < 0 else range(j + 1, len(self.N))
        for i in rng:
            v = self.N[i]
            if np.isfinite(v) and abs(v) > 1e12:
                return 1. if v > 0 else -1.
        return 1. if direction > 0 else -1.

    def _cum(self, j, direction, ptype):
        """Samples of one side moving away from the junction, the charge
        each can give (cm^-2 / q) and why the side ends there."""
        idx = np.arange(j, -1, -1) if direction < 0 else np.arange(j + 1, len(self.N))
        Ni = self.N[idx]; fin = np.isfinite(Ni)
        stop = len(idx); why = "contact"
        if not fin.all():
            k = int(np.argmin(fin))
            if k < stop:
                stop, why = k, "insulator"
        same = np.where(fin & (Ni * ptype > 0) & (np.abs(Ni) > 1e12))[0]
        opp = np.where(fin & (Ni * ptype < 0) & (np.abs(Ni) > 1e12))[0]
        if len(same) and len(opp):
            later = opp[opp > same[0]]
            if len(later) and later[0] < stop:
                stop, why = int(later[0]), "junction"
        end = int(np.arange(j, -1, -1)[stop]) if (direction < 0 and stop < j + 1) else \
            (int(j + 1 + stop) if (direction > 0 and j + 1 + stop < len(self.N)) else None)
        idx = idx[:stop]; Ni = Ni[:stop]
        q = np.where(Ni * ptype > 0, np.abs(Ni), 0.) * self.ds
        return idx, q, why, end

    def solve(self, j, Vt):
        """Depletion around junction j for a total band bending Vt (V) =
        Vbi + V_R - 2kT/q.  Returns dict(Q cm^-2, Emax V/cm, E per sample,
        xl, xr (cm from the junction plane), stop_l, stop_r (None, 'contact',
        'junction', 'insulator': where a side was depleted through), sj,
        ptype_left)."""
        pl = self._sign_from(j, -1); pr = self._sign_from(j, 1)
        L = self._cum(j, -1, pl); R = self._cum(j, 1, pr)

        def fields(Qd, side):
            idx, q, why, _ = side
            c = np.cumsum(q)
            D = np.clip(Qd - (c - 0.5 * q), 0., None)       # displacement / q (cm^-2) in each sample
            return idx, D, why, (float(c[-1]) if len(c) else 0.)

        def drop(Qd):
            V = 0.
            for side in (L, R):
                idx, D, _, _ = fields(Qd, side)
                if len(idx):
                    V += float(np.sum(D * Q / self.eps[idx]) * self.ds)
            return V
        lo, hi = 1e5, 1e17
        for _ in range(200):
            mid = math.sqrt(lo * hi)
            if drop(mid) < Vt:
                lo = mid
            else:
                hi = mid
            if hi / lo < 1. + 1e-10:
                break
        Qd = math.sqrt(lo * hi)
        E = np.zeros(len(self.N)); edge = {}; stop = {}
        sj = 0.5 * (self.s[j] + self.s[min(j + 1, len(self.s) - 1)])
        for name, side in (("l", L), ("r", R)):
            idx, D, why, tot = fields(Qd, side)
            if len(idx):
                E[idx] = D * Q / self.eps[idx]
                dep = idx[D > 0]
                edge[name] = abs(self.s[dep[-1]] - sj) + 0.5 * self.ds if len(dep) else 0.
                stop[name] = why if tot < Qd else None
            else:
                edge[name] = 0.; stop[name] = why
        return dict(Q=Qd, Emax=float(E.max()) if len(E) else 0., E=E, xl=edge["l"], xr=edge["r"],
                    stop_l=stop["l"], stop_r=stop["r"], end_l=L[3], end_r=R[3], sj=sj, ptype_left=pl)

    def vbi(self, j, T=None):
        """Built-in voltage from the doping at the zero-bias depletion edges."""
        T = T or self.T
        key = (j, T)
        cache = self.__dict__.setdefault("_vbi_cache", {})
        if key not in cache:
            cache[key] = self._vbi(j, T)
        return cache[key]

    def _vbi(self, j, T):
        mat = self.mats[j]
        if mat not in MATERIALS:
            return 0.
        n_i = ni(mat, T); VT = KQ * T
        # first guess: the doping 30 nm (or 3 samples) away
        k = max(3, int(30e-7 / self.ds))
        a = self._dop_at(j, -k); b = self._dop_at(j + 1, k)
        V = VT * math.log(max(a * b / n_i ** 2, 1.0001))
        for _ in range(3):
            r = self.solve(j, max(V - 2 * VT, VT))
            a = self._dop_at(j, -max(1, int(r["xl"] / self.ds))); b = self._dop_at(j + 1, max(1, int(r["xr"] / self.ds)))
            V = VT * math.log(max(a * b / n_i ** 2, 1.0001))
        return V

    def _dop_at(self, i, k):
        i2 = int(np.clip(i + k, 0, len(self.N) - 1))
        v = self.N[i2]
        if not np.isfinite(v) or abs(v) < 1e10:
            # walk back towards the junction to the last doped sample
            rng = range(i2, i, -1 if k > 0 else 1)
            for t in rng:
                if np.isfinite(self.N[t]) and abs(self.N[t]) > 1e10:
                    return abs(self.N[t])
            return 1e10
        return abs(v)

    def ionisation_integral(self, r, T=None):
        """Avalanche condition of a solved junction (r from solve): the
        electron-initiated integral int a_n exp(-int (a_n - a_p)) over the
        depleted layer, from its p edge to its n edge; 1 = breakdown."""
        T = T or self.T
        E = r["E"]; dep = np.where(E > 0)[0]
        if not len(dep):
            return 0.
        i0, i1 = dep[0], dep[-1]
        sl = slice(i0, i1 + 1)
        mats = self.mats[i0:i1 + 1]; F = E[sl]
        an = np.zeros_like(F); ap = np.zeros_like(F)
        for mname in set(mats):
            if mname not in MATERIALS:
                continue
            msk = np.array([m == mname for m in mats])
            an[msk] = alpha(mname, F[msk], "n", T); ap[msk] = alpha(mname, F[msk], "p", T)
        if r["ptype_left"] < 0:                      # p on the left: electrons move to +s
            K = np.cumsum((an - ap) * self.ds) - 0.5 * (an - ap) * self.ds
            return float(np.sum(an * np.exp(-K)) * self.ds)
        an, ap = an[::-1], ap[::-1]
        K = np.cumsum((an - ap) * self.ds) - 0.5 * (an - ap) * self.ds
        return float(np.sum(an * np.exp(-K)) * self.ds)

    def tunnel_J(self, r, T=None):
        """Band-to-band tunnelling current density (A/cm^2) of a junction at a
        reverse bias (r from at_bias): q times the generation of the local
        model integrated over the line, each sample's field factor times the
        occupation of the energy window (Hurkx's factor with flat quasi-Fermi
        levels: the valence band filled to the p side's level, the conduction
        band to the n side's, at the sample's mid-gap)."""
        T = T or self.T; VT = KQ * T
        G = np.zeros(len(self.N))
        for mname in set(self.mats):
            if mname in MATERIALS:
                msk = np.array([m == mname for m in self.mats])
                G[msk] = btbt_G(mname, r["E"][msk], T)
        E = np.asarray(r["E"], float); VR = float(r.get("VR", 0.))
        pl = r.get("ptype_left", True); sj = r.get("sj", 0.)
        u = np.cumsum(E) * self.ds if pl else np.cumsum(E[::-1])[::-1] * self.ds   # bending from the p side (V)
        kp = int(np.argmin(np.abs(self.s - (sj - r.get("xl", 0.) - self.ds if pl else sj + r.get("xr", 0.) + self.ds))))
        NA = max(abs(float(self.N[kp])), 1.)
        m0 = self.mats[kp] if self.mats[kp] in MATERIALS else "Si"
        a = math.log(NA / ni(m0, T))
        fv = 0.5 * (1. - np.tanh(0.5 * (a - u / VT)))                   # 1/(1 + (NA/ni) exp(-u/VT))
        fc = 0.5 * (1. - np.tanh(0.5 * (a + (VR - u) / VT)))            # 1/(1 + (NA/ni) exp((VR - u)/VT))
        return float(Q * np.sum(G * np.clip(fv - fc, 0., 1.)) * self.ds)

    def zener(self, j, J0=1., T=None, Vmax=200.):
        """Reverse voltage (V) at which tunnelling carries J0 (A/cm^2), None
        if not below Vmax."""
        T = T or self.T
        if self.tunnel_J(self.at_bias(j, Vmax, T), T) < J0:
            return None
        lo, hi = 0., Vmax
        if self.tunnel_J(self.at_bias(j, 0., T), T) >= J0:
            return 0.
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if self.tunnel_J(self.at_bias(j, mid, T), T) < J0:
                lo = mid
            else:
                hi = mid
            if hi - lo < max(1e-4 * hi, 1e-3):
                break
        return 0.5 * (lo + hi)

    def at_bias(self, j, VR, T=None):
        """The junction at reverse bias VR (V, forward < 0 is clipped to 0 V)."""
        T = T or self.T; VT = KQ * T
        V0 = self.vbi(j, T)
        r = self.solve(j, max(V0 + max(VR, 0.) - 2 * VT, VT))
        r.update(Vbi=V0, VR=max(VR, 0.))
        return r

    def breakdown(self, j, T=None, Vmax=1e5):
        """Avalanche breakdown voltage (V) of junction j by the ionisation
        integral (None if the materials have no ionisation data), and the
        punch-through / reach-through it meets on the way."""
        T = T or self.T
        mats = set(m for m in self.mats if m in MATERIALS)
        if not any(has_ionisation(m) for m in mats):
            return None
        lo, hi = 0., 10.
        while hi < Vmax and self.ionisation_integral(self.at_bias(j, hi, T), T) < 1.:
            lo, hi = hi, hi * 2.
        if hi >= Vmax:
            return dict(BV=None, note=f"no breakdown below {Vmax:g} V")
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if self.ionisation_integral(self.at_bias(j, mid, T), T) < 1.:
                lo = mid
            else:
                hi = mid
            if hi - lo < max(1e-4 * hi, 1e-3):
                break
        r = self.at_bias(j, 0.5 * (lo + hi), T)
        return dict(BV=0.5 * (lo + hi), Emax=r["Emax"], xl=r["xl"], xr=r["xr"], stop_l=r["stop_l"], stop_r=r["stop_r"])

    def punch_voltage(self, j, side, T=None, Vmax=1e5):
        """Reverse voltage (V) at which the depletion on `side` ('l' or 'r')
        first reaches its stop (contact, next junction, insulator); None if not before Vmax."""
        T = T or self.T
        key = "stop_" + side
        if self.at_bias(j, 0., T)[key]:
            return 0.
        lo, hi = 0., 1.
        while hi < Vmax and not self.at_bias(j, hi, T)[key]:
            lo, hi = hi, hi * 2.
        if hi >= Vmax:
            return None
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if self.at_bias(j, mid, T)[key]:
                hi = mid
            else:
                lo = mid
            if hi - lo < max(1e-3 * hi, 1e-3):
                break
        return 0.5 * (lo + hi)


# ══════════════════════════════════════════════════════════════════════
#  DEVICES: load, describe, sample
# ══════════════════════════════════════════════════════════════════════
class AgentError(Exception):
    """A clear, user-facing error of the toolkit."""


def find_template(name):
    """The template name meant by `name` (exact, case-insensitive, or a unique part of it)."""
    if name in M.TEMPLATES:
        return name
    low = name.lower().strip()
    hits = [n for n in M.TEMPLATES if n.lower() == low]
    if len(hits) == 1:
        return hits[0]
    hits = [n for n in M.TEMPLATES if low in n.lower()]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        words = [w for w in re.split(r"\W+", low) if w]
        hits = [n for n in M.TEMPLATES if all(w in n.lower() for w in words)]
        if len(hits) == 1:
            return hits[0]
    if hits:
        raise AgentError(f"'{name}' matches {len(hits)} templates: " + "; ".join(hits[:12]))
    raise AgentError(f"no template, device file or results file '{name}' (list them: semiagent.py templates)")


def load_device(spec):
    """(device-file dict, source) from a dict, a .json device file, a .npz results file or a template name."""
    if isinstance(spec, dict):
        d = copy.deepcopy(spec); src = d.get("name", "device")
    elif isinstance(spec, str) and os.path.isfile(spec) and spec.lower().endswith(".npz"):
        res = M.read_results(spec); d = res["device"]; src = spec
    elif isinstance(spec, str) and os.path.isfile(spec):
        with open(spec, encoding="utf-8") as f:
            d = json.load(f)
        src = spec
        if isinstance(d, dict) and d.get("format") == M.CMP_FORMAT:
            raise AgentError(f"{spec} is a comparison grid, not a device (use: semiagent.py grid-run {spec})")
    elif isinstance(spec, str) and os.path.isdir(spec) and os.path.isfile(os.path.join(spec, "device.json")):
        with open(os.path.join(spec, "device.json"), encoding="utf-8") as f:
            d = json.load(f)
        src = spec
    else:
        name = find_template(str(spec))
        d = M.template_device_json(name, M.TEMPLATES[name]()); src = f"template '{name}'"
        d["source_template"] = name
    if not isinstance(d, dict) or d.get("format") != "semisim3d-device":
        raise AgentError(f"{src}: not a SemiSim 3D device file")
    try:
        M.check_device_json(d)
    except ValueError as e:
        raise AgentError(f"{src}: {e}")
    return d, src


def save_device(d, path):
    d = M._jsonable(d)
    M.check_device_json(d)
    tmp = path + ".part"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1, ensure_ascii=False)
    os.replace(tmp, path)
    return path


# the steady-state solver of every run of this process (None: each device
# file's solver.method; 'auto', 'newton' or 'gummel' - the --method option)
SOLVER_METHOD = None


def unpack(d):
    """(t, solver, models, T, graded) the solver gets from a device file (main.device_from_json)."""
    t, solver, models, T, graded = M.device_from_json(d)
    if SOLVER_METHOD:
        solver = tuple(solver[:7]) + (M.dc_method((0,) * 7 + (SOLVER_METHOD,)),)
    meta = d.get("meta") or {}
    if meta.get("wl") is not None:
        t["wl"] = meta.get("wl")
    return t, solver, models, T, graded


MODEL_NAMES = [(M.M_BGN, "bgn", "band-gap narrowing"), (M.M_TAU, "tau", "lifetime vs doping"),
               (M.M_VSAT, "vsat", "velocity saturation"), (M.M_QC, "qc", "quantum confinement (MLDA)"),
               (M.M_LB, "lombardi", "surface mobility (Lombardi; SiC channel)"), (M.M_TUN, "tunnel", "gate tunnelling"),
               (M.M_TE, "metal_te", "metal contacts: thermionic emission"),
               (M.M_SBT, "metal_tunnel", "metal contacts: barrier tunnelling"),
               (M.M_II, "avalanche", "impact ionisation (avalanche)"), (M.M_INC, "ionisation", "incomplete ionisation"),
               (M.M_BTB, "btbt", "band-to-band tunnelling"), (M.M_TRD, "trapdyn", "trap dynamics in transients"),
               (M.M_FD, "fermi_dirac", "Fermi-Dirac statistics")]


def models_text(models):
    on = [k for b, k, _ in MODEL_NAMES if models & b]
    return ", ".join(on) if on else "none"


def regions_at(t, P):
    """Material name and net doping (cm^-3, n > 0) at points P (n x 3, nm) as
    the solver sees them: the last region holding a point wins (box cut to its
    outline), points in no region are the first region's material, undoped;
    doping profiles add to semiconductor points."""
    P = np.asarray(P, float).reshape(-1, 3); n = len(P)
    regs = t["regs"]
    mats = np.array([regs[0].mat if regs else "Si"] * n, dtype=object); net = np.zeros(n)
    for r in regs:
        m = ((P[:, 0] >= r.x0) & (P[:, 0] <= r.x1) & (P[:, 1] >= r.y0) & (P[:, 1] <= r.y1) &
             (P[:, 2] >= r.z0) & (P[:, 2] <= r.z1))
        if getattr(r, "shape", None) is not None and m.any():
            m &= M.SM._shape_mask(r.shape, P[:, 0], P[:, 1], P[:, 2], 1e-6)
        if not m.any():
            continue
        mats[m] = r.mat
        val = 0. if (r.mat in M.INSULATORS or r.doping <= 1e11) else (r.doping if r.dtype == "n" else -r.doping)
        net[m] = val
    ims = t.get("implants") or []
    if ims:
        nd, na = M.implant_conc(ims, P, (t["Lx"], t["Ly"], t["Lz"]))
        semi = np.array([is_semi(m) for m in mats])
        net = net + np.where(semi, nd - na, 0.)
    ins = np.array([not is_semi(m) for m in mats])
    net = np.where(ins, np.nan, net)
    return mats, net


def line_profile(t, axis, P0, T=300., n=None):
    """Profile along axis (0 x, 1 y, 2 z) through the point P0 (nm) across the whole domain."""
    Ls = (t["Lx"], t["Ly"], t["Lz"])
    L = Ls[axis]
    if n is None:
        n = int(np.clip(L / 0.5, 2000, 12000))
    s = (np.arange(n) + 0.5) * (L / n)
    P = np.repeat(np.asarray(P0, float)[None, :], n, 0); P[:, axis] = s
    mats, net = regions_at(t, P)
    return Profile(s * 1e-7, net, mats, T)


def _components(cls, exclude):
    """Labels of the 6-connected components of equal class (cls: int array,
    nodes of class `exclude` get -1)."""
    shape = cls.shape; N = cls.size; c = cls.ravel()
    valid = c != exclude
    lab = np.where(valid, np.arange(N), -1)
    idx = np.arange(N).reshape(shape)
    A, B = [], []
    for a, b in ((idx[:, :, :-1], idx[:, :, 1:]), (idx[:, :-1, :], idx[:, 1:, :]), (idx[:-1, :, :], idx[1:, :, :])):
        a = a.ravel(); b = b.ravel(); k = valid[a] & valid[b] & (c[a] == c[b])
        A.append(a[k]); B.append(b[k])
    A = np.concatenate(A); B = np.concatenate(B)
    for _ in range(10000):
        m = np.minimum(lab[A], lab[B])
        new = lab.copy()
        np.minimum.at(new, A, m); np.minimum.at(new, B, m)
        v = new >= 0
        for _ in range(4):
            new[v] = new[new[v]]
        if np.array_equal(new, lab):
            break
        lab = new
    return lab.reshape(shape)


class Structure:
    """What the solver will see: the mesh lines, the region of every node,
    the doping islands (connected n- or p-type semiconductor), the contacts
    touching each island, and the junctions between islands."""
    def __init__(self, d):
        self.d = d
        self.t, self.solver, self.models, self.T, self.graded = unpack(d)
        t = self.t
        xs, ys, zs = M.make_grid(t, self.graded)
        self.lines = tuple(np.asarray(a, float) * 1e9 for a in (xs, ys, zs))      # nm
        self.nodes_tensor = len(xs) * len(ys) * len(zs)
        self.own = M.owner_grid(t["regs"], xs, ys, zs)                            # (Nz, Ny, Nx)
        X, Y, Z = (self.lines[0][None, None, :], self.lines[1][None, :, None], self.lines[2][:, None, None])
        P = np.stack(np.broadcast_arrays(X, Y, Z), -1).reshape(-1, 3)
        regs = t["regs"]
        names = np.array([r.mat for r in regs] + [regs[0].mat if regs else "Si"], dtype=object)
        o = self.own.ravel()
        self.mat = names[np.where(o < 0, len(regs), o)].reshape(self.own.shape)
        dop = np.array([0. if (r.mat in M.INSULATORS or r.doping <= 1e11) else (r.doping if r.dtype == "n" else -r.doping)
                        for r in regs] + [0.])
        net = dop[np.where(o < 0, len(regs), o)]
        if t.get("implants"):
            nd, na = M.implant_conc(t["implants"], P, (t["Lx"], t["Ly"], t["Lz"]))
            net = net + np.where(np.array([is_semi(m) for m in names[np.where(o < 0, len(regs), o)]]), nd - na, 0.)
        self.net = net.reshape(self.own.shape)
        self.semi = np.vectorize(is_semi, otypes=[bool])(self.mat)
        cls = np.where(~self.semi, 9, np.where(self.net > 1e12, 1, np.where(self.net < -1e12, -1, 0))).astype(np.int8)
        self.cls = cls
        self.lab = _components(cls, 9)
        self._islands()
        self._contacts()
        self._junctions()

    # -- islands --------------------------------------------------------
    def _islands(self):
        lab = self.lab.ravel(); cls = self.cls.ravel(); own = self.own.ravel(); net = np.abs(self.net.ravel())
        self.islands = {}
        ids, counts = np.unique(lab[lab >= 0], return_counts=True)
        regs = self.t["regs"]
        for i, cnt in zip(ids, counts):
            m = lab == i
            kind = {1: "n", -1: "p", 0: "i"}[int(cls[i])]
            rset = sorted(set(int(r) for r in np.unique(own[m]) if r >= 0))
            nz, ny, nx = np.unravel_index(np.where(m)[0], self.own.shape)
            if len(nx) > 20000:
                sub = np.linspace(0, len(nx) - 1, 20000).astype(int); nx_, ny_, nz_ = nx[sub], ny[sub], nz[sub]
            else:
                nx_, ny_, nz_ = nx, ny, nz
            bb = [(float(self.lines[0][nx.min()]), float(self.lines[0][nx.max()])),
                  (float(self.lines[1][ny.min()]), float(self.lines[1][ny.max()])),
                  (float(self.lines[2][nz.min()]), float(self.lines[2][nz.max()]))]
            labels = [regs[r].label for r in rset]
            for im in (self.t.get("implants") or []):
                if im.dtype == kind and im.peak > 0:
                    Pm = np.stack([self.lines[0][nx_], self.lines[1][ny_], self.lines[2][nz_]], 1)
                    if float(np.mean(im.conc(Pm, (self.t["Lx"], self.t["Ly"], self.t["Lz"])))) > 0.3 * float(np.median(net[m])):
                        labels.insert(0, im.label + " (profile)")
            self.islands[int(i)] = dict(id=int(i), kind=kind, nodes=int(cnt), regions=labels,
                                        region_idx=rset, Nmax=float(net[m].max()), Nmed=float(np.median(net[m])),
                                        box=bb, contacts=[], gates=[])
        # number them 1, 2, ... in order of size for display
        order = sorted(self.islands, key=lambda k: -self.islands[k]["nodes"])
        for n, k in enumerate(order):
            self.islands[k]["name"] = f"{self.islands[k]['kind']}{n + 1}"

    def island_label(self, k):
        isl = self.islands[k]
        regs = ", ".join(isl["regions"][:3]) + (" …" if len(isl["regions"]) > 3 else "")
        return f"{isl['kind']}-type ({regs})"

    # -- contacts -------------------------------------------------------
    def contact_nodes(self, con):
        """(face-node mask) of a contact on the tensor lines."""
        Nz, Ny, Nx = self.own.shape
        xs, ys, zs = (a * 1e-9 for a in self.lines)
        i0, i1, j0, j1, k0, k1 = con.to_idx6(xs, ys, zs)
        m = np.zeros(self.own.shape, bool)
        if con.face == 6:
            m[k0:k1 + 1, j0:j1 + 1, i0:i1 + 1] = True
            return m
        f = con.face
        if f in (0, 1):
            m[j0:j1 + 1, i0:i1 + 1, 0 if f == 0 else Nx - 1] = True
        elif f in (2, 3):
            m[j0:j1 + 1, 0 if f == 2 else Ny - 1, i0:i1 + 1] = True
        else:
            m[0 if f == 4 else Nz - 1, j0:j1 + 1, i0:i1 + 1] = True
        return m

    def _dilate(self, m, k=1):
        out = m.copy()
        for _ in range(k):
            o = out.copy()
            o[1:, :, :] |= out[:-1, :, :]; o[:-1, :, :] |= out[1:, :, :]
            o[:, 1:, :] |= out[:, :-1, :]; o[:, :-1, :] |= out[:, 1:, :]
            o[:, :, 1:] |= out[:, :, :-1]; o[:, :, :-1] |= out[:, :, 1:]
            out = o
        return out

    def _contacts(self):
        cons = self.t["cons"]; self.con_islands = []; self.con_semi = []
        L3 = (self.t["Lx"], self.t["Ly"], self.t["Lz"])
        for ci, c in enumerate(cons):
            m = self.contact_nodes(c)
            if c.face == 6 and c.bc == 2:
                # a gate electrode inside meshed insulator: the semiconductor within 10 nm of its box
                e = M.con_extent(c, *L3); g = 10.
                ix = (self.lines[0] >= e["x"][0] - g) & (self.lines[0] <= e["x"][1] + g)
                iy = (self.lines[1] >= e["y"][0] - g) & (self.lines[1] <= e["y"][1] + g)
                iz = (self.lines[2] >= e["z"][0] - g) & (self.lines[2] <= e["z"][1] + g)
                m = iz[:, None, None] & iy[None, :, None] & ix[None, None, :]
            elif c.face == 6:
                m = self._dilate(m, 1)
            sm = m & self.semi
            labs = sorted(set(int(v) for v in np.unique(self.lab[sm]) if v >= 0))
            self.con_semi.append(int(sm.sum()))
            self.con_islands.append(labs)
            for k in labs:
                (self.islands[k]["gates"] if c.bc == 2 else self.islands[k]["contacts"]).append(ci)

    # -- junctions -------------------------------------------------------
    @staticmethod
    def _dual(c):
        c = np.asarray(c, float)
        if len(c) < 2:
            return np.ones(len(c))
        m = np.concatenate(([c[0]], 0.5 * (c[1:] + c[:-1]), [c[-1]]))
        return np.diff(m)

    def island_at(self, P):
        """Island label of the mesh node nearest to P (nm), or None (insulator)."""
        ix = int(np.argmin(np.abs(self.lines[0] - P[0]))); iy = int(np.argmin(np.abs(self.lines[1] - P[1])))
        iz = int(np.argmin(np.abs(self.lines[2] - P[2])))
        v = int(self.lab[iz, iy, ix])
        return v if v >= 0 else None

    def contact_at_end(self, axis, end, P):
        """Index of a carrier (non-gate) contact covering the domain face at
        the end (0 start, 1 far end) of the line along `axis` through P, or None."""
        t = self.t; L3 = (t["Lx"], t["Ly"], t["Lz"])
        Q_ = list(P); Q_[axis] = 0. if end == 0 else L3[axis]
        for ci, c in enumerate(t["cons"]):
            if c.bc == 2:
                continue
            e = M.con_extent(c, *L3)
            if c.face == 6:
                if all(e["xyz"[a]][0] - 1e-6 <= Q_[a] <= e["xyz"[a]][1] + 1e-6 for a in range(3)):
                    return ci
                continue
            if c.face != 2 * axis + end:
                continue
            if all(e["xyz"[a]][0] - 1e-6 <= Q_[a] <= e["xyz"[a]][1] + 1e-6 for a in range(3) if a != axis):
                return ci
        return None

    def same_potential(self, a, b, conds):
        """True if islands a and b sit at the same voltage(s) in every condition."""
        if a == b:
            return True
        for _, vs in conds:
            va, vb = self.island_volts(a, vs), self.island_volts(b, vs)
            if va is None or vb is None or abs(va[0] - vb[0]) > 1e-9 or abs(va[1] - vb[1]) > 1e-9:
                return False
        return True

    def _junctions(self):
        """Pairs of touching n and p islands: (a, b) -> dict(area per axis, a representative point per axis)."""
        lab = self.lab; cls = self.cls
        du = [self._dual(c) for c in self.lines]
        found = {}
        for ax, (sa, sb) in enumerate((((slice(None), slice(None), slice(None, -1)), (slice(None), slice(None), slice(1, None))),
                                       ((slice(None), slice(None, -1), slice(None)), (slice(None), slice(1, None), slice(None))),
                                       ((slice(None, -1), slice(None), slice(None)), (slice(1, None), slice(None), slice(None))))):
            la, lb = lab[sa], lab[sb]; ca, cb = cls[sa], cls[sb]
            m = (la >= 0) & (lb >= 0) & (ca * cb == -1)
            if not m.any():
                continue
            kz, ky, kx = np.nonzero(m)
            A = la[m]; B = lb[m]
            for a, b in set(zip(A.tolist(), B.tolist())):
                key = (min(a, b), max(a, b))
                sel = ((A == a) & (B == b))
                pts = np.stack([self.lines[0][kx[sel]], self.lines[1][ky[sel]], self.lines[2][kz[sel]]], 1)
                if ax == 0:
                    pts[:, 0] = 0.5 * (self.lines[0][kx[sel]] + self.lines[0][kx[sel] + 1])
                elif ax == 1:
                    pts[:, 1] = 0.5 * (self.lines[1][ky[sel]] + self.lines[1][ky[sel] + 1])
                else:
                    pts[:, 2] = 0.5 * (self.lines[2][kz[sel]] + self.lines[2][kz[sel] + 1])
                if ax == 0:
                    area = du[1][ky[sel]] * du[2][kz[sel]]
                elif ax == 1:
                    area = du[0][kx[sel]] * du[2][kz[sel]]
                else:
                    area = du[0][kx[sel]] * du[1][ky[sel]]
                rec = found.setdefault(key, dict(count=[0, 0, 0], area=[0., 0., 0.], pts=[None, None, None]))
                rec["count"][ax] += int(sel.sum()); rec["area"][ax] += float(area.sum())
                rec["pts"][ax] = pts if rec["pts"][ax] is None else np.vstack([rec["pts"][ax], pts])
        self.junction_pairs = []
        for (a, b), rec in found.items():
            amax = max(rec["area"])
            axes = [ax for ax in sorted(range(3), key=lambda q: -rec["area"][q]) if rec["area"][ax] >= 0.3 * amax][:2]
            pts_by = {}
            for ax in axes:
                pts = rec["pts"][ax]
                med = np.median(pts, axis=0)
                k = int(np.argmin(np.sum((pts - med) ** 2, axis=1)))
                pts_by[ax] = pts[k].tolist()
            pn = (a, b) if self.islands[a]["kind"] == "p" else (b, a)
            self.junction_pairs.append(dict(p=pn[0], n=pn[1], axis=axes[0], axes=axes, point=pts_by[axes[0]],
                                            points=pts_by, count=rec["count"], area_nm2=rec["area"],
                                            area_nodes=int(sum(rec["count"]))))
        self.junction_pairs.sort(key=lambda r: -sum(r["area_nm2"]))

    # -- voltages ---------------------------------------------------------
    def conditions(self):
        """Bias conditions to check: [(name, volts per contact (None = floating))]."""
        d = self.d; cons = self.t["cons"]; base = [float(c.V) for c in cons]
        sw = d.get("sweep") or {}
        out = [("default bias", list(base))]
        tgt = M.group_of(cons, sw.get("tgt")) if sw.get("tgt") else []
        fk = sw.get("flt")
        flt = M.group_of(cons, fk) if fk not in (None, "", "(none)") else []
        for key in ("Vs", "Ve"):
            if tgt and key in sw:
                v = list(base)
                for c in tgt:
                    v[c] = float(sw[key])
                for c in flt:
                    v[c] = None
                out.append((f"sweep {sw.get('tgt')} = {float(sw[key]):g} V", v))
        return out

    def island_volts(self, k, volts):
        cons = self.t["cons"]
        vs = [volts[c] for c in self.islands[k]["contacts"] if volts[c] is not None and cons[c].bc != 2]
        return (min(vs), max(vs)) if vs else None


# ══════════════════════════════════════════════════════════════════════
#  REPORTS
# ══════════════════════════════════════════════════════════════════════
LEVELS = {"error": "✖", "warn": "⚠", "info": "ℹ", "ok": "✔"}
_RANK = {"error": 0, "warn": 1, "info": 2, "ok": 3}


class Report:
    """Findings (level, code, message, fix) and facts of a check, an
    assessment or a diagnosis; .text() for people, .as_dict() for agents."""
    def __init__(self, title, kind):
        self.title = title; self.kind = kind; self.findings = []; self.facts = {}; self.tables = []

    def add(self, level, code, msg, fix=None, where=None):
        self.findings.append(dict(level=level, code=code, msg=msg, fix=fix, where=where))

    def table(self, title, header, rows):
        self.tables.append(dict(title=title, header=header, rows=rows))

    def counts(self):
        c = {k: 0 for k in LEVELS}
        for f in self.findings:
            c[f["level"]] += 1
        return c

    def as_dict(self):
        return M._jsonable(dict(title=self.title, kind=self.kind, counts=self.counts(), facts=self.facts,
                                findings=sorted(self.findings, key=lambda f: _RANK[f["level"]]), tables=self.tables))

    def text(self, show_ok=True):
        out = [self.title, "=" * min(len(self.title), 78)]
        for k, v in self.facts.items():
            if isinstance(v, (dict, list)):
                continue
            out.append(f"  {k}: {v}")
        for tb in self.tables:
            out.append(""); out.append(tb["title"])
            w = [max(len(str(h)), *(len(_fmt(r[i])) for r in tb["rows"])) if tb["rows"] else len(str(h))
                 for i, h in enumerate(tb["header"])]
            out.append("  " + "  ".join(str(h).ljust(w[i]) for i, h in enumerate(tb["header"])))
            for r in tb["rows"]:
                out.append("  " + "  ".join(_fmt(r[i]).ljust(w[i]) for i in range(len(tb["header"]))))
        out.append("")
        for f in sorted(self.findings, key=lambda f: _RANK[f["level"]]):
            if f["level"] == "ok" and not show_ok:
                continue
            out.append(f"{LEVELS[f['level']]} [{f['code']}] {f['msg']}")
            if f.get("fix"):
                out.append(f"    → {f['fix']}")
        c = self.counts()
        out.append(""); out.append(f"Summary: {c['error']} error(s), {c['warn']} warning(s), {c['info']} note(s), {c['ok']} passed.")
        return "\n".join(out)


def _fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        if v != v:
            return "-"
        a = abs(v)
        if a == 0:
            return "0"
        if a >= 1e5 or a < 1e-3:
            return f"{v:.3g}"
        return f"{v:.4g}"
    return str(v)


def _si(v, unit, digits=3):
    """1.23e-6 A -> '1.23 µA'."""
    if v is None or v != v:
        return "-"
    pre = [(1e12, "T"), (1e9, "G"), (1e6, "M"), (1e3, "k"), (1., ""), (1e-3, "m"), (1e-6, "µ"), (1e-9, "n"),
           (1e-12, "p"), (1e-15, "f"), (1e-18, "a")]
    a = abs(v)
    if a == 0:
        return f"0 {unit}"
    for f, p in pre:
        if a >= f:
            return f"{v / f:.{digits}g} {p}{unit}"
    return f"{v:.{digits}g} {unit}"


# ══════════════════════════════════════════════════════════════════════
#  PHYSICS CHECK (before a run; nothing is solved)
# ══════════════════════════════════════════════════════════════════════
def _metal_wf(con):
    if getattr(con, "metal", "") in M.METALS:
        return M.METALS[con.metal][0], con.metal
    return float(con.pm), f"φm {float(con.pm):.2f} eV"


def mos_estimates(mat, Nbody, btype, eot_nm, phim, T=300., nox=0.):
    """Long-channel MOS numbers: V_FB, V_th, 2 phi_F, max depletion depth (nm),
    C_ox (F/cm^2) - classical (no quantum confinement, no poly depletion)."""
    VT = KQ * T; n_i = ni(mat, T); nc, nv = NcNv(mat, T)
    eps_s = eps_of(mat); Cox = 3.9 * EPS0 / (eot_nm * 1e-7)
    phiF = VT * math.log(max(Nbody / n_i, 1.0001))
    Ei = MATERIALS[mat]["chi"] + 0.5 * Eg(mat, T) + 0.5 * VT * math.log(nc / nv)      # below vacuum
    phis = Ei + phiF if btype == "p" else Ei - phiF
    Vfb = phim - phis - Q * nox / Cox
    Qd = math.sqrt(2. * eps_s * Q * Nbody * 2. * phiF)
    Vth = Vfb + 2. * phiF + Qd / Cox if btype == "p" else Vfb - 2. * phiF - Qd / Cox
    Wmax = math.sqrt(2. * eps_s * 2. * phiF / (Q * Nbody)) * 1e7
    return dict(Vfb=Vfb, Vth=Vth, phiF=phiF, Wmax=Wmax, Cox=Cox, eps_s=eps_s)


def _gate_surface(S, con, depth=1.0, n=7):
    """Material and net doping just under a face gate (a grid of points on its area)."""
    t = S.t; L = (t["Lx"], t["Ly"], t["Lz"])
    e = M.con_extent(con, *L)
    ax = con.face // 2
    pts = []
    oth = [a for a in range(3) if a != ax]
    ua = np.linspace(e["xyz"[oth[0]]][0], e["xyz"[oth[0]]][1], n + 2)[1:-1]
    ub = np.linspace(e["xyz"[oth[1]]][0], e["xyz"[oth[1]]][1], n + 2)[1:-1]
    for a in ua:
        for b in ub:
            P = [0., 0., 0.]; P[oth[0]] = a; P[oth[1]] = b
            P[ax] = depth if con.face % 2 == 0 else L[ax] - depth
            pts.append(P)
    mats, net = regions_at(t, np.array(pts))
    return mats, net, e, ax, oth


def _channel_body(S, con, e, ax, oth, mat):
    """The channel of a face gate: along each in-plane axis, a stretch of one
    doping type under the gate with the opposite type on both sides of it
    (source and drain side) - the p-body of an n-MOSFET, VDMOS or LDMOS even
    where most of the gate lies over the n-type JFET or drift region.
    -> dict(type 'p'|'n', N median |doping| of that stretch under the gate,
    L its length in nm at 1 nm depth, axis) or None."""
    t = S.t; L3 = (t["Lx"], t["Ly"], t["Lz"])
    best = None
    for a in oth:
        b = [q for q in oth if q != a][0]
        g0, g1 = e["xyz"[a]]
        if g1 - g0 <= 0:
            continue
        s = np.linspace(0., L3[a], 2001)
        P = np.zeros((len(s), 3)); P[:, a] = s
        P[:, b] = 0.5 * (e["xyz"[b]][0] + e["xyz"[b]][1])
        P[:, ax] = 1.0 if con.face % 2 == 0 else L3[ax] - 1.0
        mats, net = regions_at(t, P)
        typs = [("p" if v < 0 else "n") if (m == mat and np.isfinite(v) and abs(v) > 1e12) else None
                for m, v in zip(mats, net)]
        segs = []                                             # [island, type, first index, last index]
        for i, typ in enumerate(typs):
            if segs and segs[-1][1] == typ:
                segs[-1][3] = i
            else:
                segs.append([None, typ, i, i])
        segs = [g for g in segs if g[1] is not None]
        for g in segs:          # the island of a stretch: the most common node label in it (mesh nodes lag the edges)
            ks = [S.island_at(P[i]) for i in range(g[2], g[3] + 1, max(1, (g[3] - g[2]) // 40))]
            ks = [k for k in ks if k is not None]
            g[0] = max(set(ks), key=ks.count) if ks else None
        segs = [g for g in segs if g[0] is not None]
        margin = 0.25 * (g1 - g0) + 20.
        for j in range(1, len(segs) - 1):
            k, typ, i0, i1 = segs[j]
            prv, nxt = segs[j - 1], segs[j + 1]
            if prv[1] == typ or nxt[1] == typ:
                continue
            lo, hi = max(s[i0], g0), min(s[i1], g1)
            if hi - lo <= 0 or s[prv[3]] < g0 - margin or s[nxt[2]] > g1 + margin:
                continue
            sel = (s >= lo) & (s <= hi)
            ca, cb = (set(S.islands[q[0]]["contacts"]) for q in (prv, nxt))
            sd = prv[0] != nxt[0] and ca != cb          # source and drain sides on different terminals
            cand = ((sd, hi - lo), dict(type=typ, N=float(np.median(np.abs(net[sel]))) if sel.any() else float(abs(net[i0])),
                                        L=float(s[nxt[2]] - s[prv[3]]), axis="xyz"[a]))
            if best is None or cand[0] > best[0]:
                best = cand
    return best[1] if best else None


def _channel_length(S, con, btype, e, ax, oth):
    """Gate length along the channel: the axis in the gate face along which
    opposite-type (source/drain) layers lie on both sides of the gate, and
    the distance between their inner edges at 1 nm depth.  -> (L nm, axis) or (None, None)."""
    t = S.t; L3 = (t["Lx"], t["Ly"], t["Lz"])
    best = (None, None)
    for a in oth:
        b = [q for q in oth if q != a][0]
        s = np.linspace(0., L3[a], 3001)
        P = np.zeros((len(s), 3)); P[:, a] = s
        P[:, b] = 0.5 * (e["xyz"[b]][0] + e["xyz"[b]][1])
        P[:, ax] = 1.0 if con.face % 2 == 0 else L3[ax] - 1.0
        _, net = regions_at(t, P)
        opp = (net > 1e12) if btype == "p" else (net < -1e12)
        g0, g1 = e["xyz"[a]]
        left = s[(s <= g0 + 0.25 * (g1 - g0)) & opp]
        right = s[(s >= g1 - 0.25 * (g1 - g0)) & opp]
        if len(left) and len(right):
            Lg = float(right.min() - left.max())
            mid = (s > left.max()) & (s < right.min())
            body = ((net < -1e12) if btype == "p" else (net > 1e12))[mid]
            if Lg > 0 and body.size and body.mean() > 0.5 and (best[0] is None or Lg < best[0]):
                best = (Lg, "xyz"[a])
    return best


def _classify_stop(S, jp, ax, prof, r, side, conds):
    """What the depletion of one side ran into: ('contact', ci) reach-through to
    a contact, ('symmetry', None) a domain face without a contact (a mirror
    plane: the layer is depleted from both sides - pinched), ('pinch', k) the
    next layer of the same potential (a JFET neck, a JBS gap), ('punch', k)
    the next layer at another potential (punch-through), ('gated', k) through
    a weakly doped gate-controlled body, ('insulator', None)."""
    stop = r["stop_" + side]
    if not stop:
        return None, None
    P0 = list(jp["points"][ax])
    if stop == "insulator":
        return "insulator", None
    if stop == "contact":
        end = 0 if side == "l" else 1
        ci = S.contact_at_end(ax, end, P0)
        return ("contact", ci) if ci is not None else ("symmetry", None)
    e = r["end_" + side]
    if e is None:
        return "symmetry", None
    near = jp["n"] if (r["ptype_left"] < 0) == (side == "l") else jp["p"]    # the island on the other side of the junction
    crossed = jp["p"] if near == jp["n"] else jp["n"]
    step = 1 if side == "r" else -1
    far = None
    for k in range(0, 400):
        i = e + step * k
        if not (0 <= i < len(prof.s)):
            break
        Q_ = list(P0); Q_[ax] = float(prof.s[i] * 1e7)
        far = S.island_at(Q_)
        if far is None or far != crossed:
            break
    if far is None:
        return "insulator", None
    if far == crossed:
        return "symmetry", None
    if far == near or S.same_potential(far, near, conds):
        return "pinch", far
    # the doping of the crossed layer along this line (an undoped fin inside a doped island is still undoped)
    j0 = int(np.argmin(np.abs(prof.s - r["sj"])))
    seg = prof.N[min(j0, e):max(j0, e) + 1]
    seg = np.abs(seg[np.isfinite(seg)])
    Nline = float(np.median(seg)) if len(seg) else S.islands[crossed]["Nmed"]
    if S.islands[crossed]["gates"] and Nline < 1e17:
        return "gated", far
    return "punch", far


def _junction_axis(S, R, jp, ax, name, VRmax, VRmin, cname, floating, shorted, active, conds, aval, sw, T, common=False,
                   btbt=False):
    t = S.t
    prof = line_profile(t, ax, jp["points"][ax], T)
    js = prof.junctions()
    if not js:
        return None
    pos = jp["points"][ax][ax] * 1e-7
    j = min(js, key=lambda k: abs(0.5 * (prof.s[k] + prof.s[min(k + 1, len(prof.s) - 1)]) - pos))
    axn = "xyz"[ax]
    tag = f"{name} (along {axn})" if len(jp["axes"]) > 1 else name
    try:
        r0 = prof.at_bias(j, 0., T)
        rmax = prof.at_bias(j, VRmax, T) if (VRmax > 0 and not shorted) else r0
    except Exception as ex:
        R.add("info", "junction.skip", f"{tag}: not analysed ({ex}).")
        return None
    lines = S.lines[ax]; sj = r0["sj"] * 1e7
    nodes0 = int(np.sum((lines >= sj - r0["xl"] * 1e7) & (lines <= sj + r0["xr"] * 1e7)))
    W0 = (r0["xl"] + r0["xr"]) * 1e7; Wm = (rmax["xl"] + rmax["xr"]) * 1e7
    rec = dict(junction=name, axis=axn, at_nm=[round(v, 1) for v in jp["points"][ax]], Vbi=r0["Vbi"], W0_nm=W0,
               VRmax=VRmax, VRmax_at=cname, W_nm=Wm, Emax_MVcm=rmax["Emax"] / 1e6, BV=None, nodes_in_W0=nodes0,
               floating=floating, shorted=shorted)
    # what the depletion runs into at the largest reverse bias
    pinched = False
    if VRmax > 0 and not shorted:
        for side in ("l", "r"):
            kind, what = _classify_stop(S, jp, ax, prof, rmax, side, conds)
            if not kind:
                continue
            ptype = "p" if (rmax["ptype_left"] < 0) == (side == "l") else "n"
            Vpt = prof.punch_voltage(j, side, T, Vmax=max(VRmax, 1.) * 1.01)
            vtxt = f" from about {Vpt:.3g} V" if Vpt is not None else ""
            rec.setdefault("depleted_through", []).append(dict(side=ptype, kind=kind, V=Vpt))
            if kind == "punch":
                R.add("warn" if not floating else "info", "junction.punchthrough",
                      f"{tag}: at {VRmax:.3g} V reverse ({cname}) the depletion crosses the whole {ptype}-layer and "
                      f"reaches {S.island_label(what)}{vtxt} - punch-through: the barrier between the two outer layers "
                      "collapses and the current rises steeply.",
                      "Make that layer thicker or more heavily doped, or keep the voltage below the punch-through value.")
            elif kind == "gated":
                R.add("info", "junction.depleted_body", f"{tag}: the weakly doped {ptype}-body is depleted through to "
                      f"{S.island_label(what)}{vtxt} - normal for an undoped fin / wire / SOI film: only the gate holds "
                      "the barrier (short-channel effects show if the gate is weak).")
            elif kind == "pinch":
                pinched = True
                R.add("info", "junction.pinch", f"{tag}: the {ptype}-layer between it and {S.island_label(what)} "
                      f"(same potential) is fully depleted{vtxt} along {axn} - pinched off, as in a JFET neck or "
                      "between JBS stripes; past that the extra voltage is taken elsewhere.")
            elif kind == "symmetry":
                pinched = True
                R.add("info", "junction.pinch", f"{tag}: the {ptype}-layer is depleted to the domain boundary along "
                      f"{axn}{vtxt}, a mirror plane without a contact - pinched off from both sides.")
            elif kind == "contact":
                R.add("warn", "junction.reachthrough",
                      f"{tag}: at {VRmax:.3g} V reverse ({cname}) the depletion reaches contact "
                      f"'{t['cons'][what].label}' through the {ptype}-layer{vtxt}. The field at the contact is not zero: "
                      "the result depends on the contact model; a real device needs a thicker layer or a heavily "
                      "doped stop in front of the contact.",
                      "Make the layer thicker, or add a heavily doped layer of the same type in front of the contact.")
            elif kind == "insulator":
                R.add("info", "junction.insulator", f"{tag}: the depletion reaches an insulator along {axn}{vtxt}.")
    rec["pinched"] = pinched
    # avalanche breakdown
    mats_line = set(m for m in prof.mats if m in MATERIALS)
    if not shorted and any(has_ionisation(m) for m in mats_line):
        try:
            bd = prof.breakdown(j, T)
        except Exception:
            bd = None
        if bd and bd.get("BV"):
            stops = []
            if bd.get("stop_l") or bd.get("stop_r"):
                rb = prof.at_bias(j, bd["BV"], T)
                stops = [_classify_stop(S, jp, ax, prof, rb, sd, conds)[0] for sd in ("l", "r")]
            if any(k in ("pinch", "symmetry") for k in stops):
                rec["BV_note"] = "pinched"
            else:
                rec["BV"] = bd["BV"]
    BV = rec["BV"]
    if BV and not shorted:
        if VRmax > 0.9 * BV:
            if aval:
                step = abs(float(sw.get("Ve", 0.)) - float(sw.get("Vs", 0.))) / max(int(sw.get("N", 2)) - 1, 1)
                R.add("info", "junction.breakdown", f"{tag}: the bias reaches {VRmax:.3g} V, beyond ~0.9 × the "
                      f"estimated breakdown voltage {BV:.3g} V (1-D ionisation integral; a curved junction edge breaks "
                      "down earlier) - expect the current to run away and the sweep to stop after two failed points.")
                if step > max(BV / 25., 0.5):
                    R.add("warn", "sweep.coarse_bv", f"Sweep step {step:.3g} V is coarse for BV ≈ {BV:.3g} V: "
                          "a coarse step can report a false BV or only a stall (wide-gap materials).",
                          f"Use steps of ≤ {max(BV / 40., 0.2):.2g} V near breakdown.")
            else:
                R.add("warn", "junction.no_avalanche", f"{tag}: the bias reaches {VRmax:.3g} V, above ~0.9 × its "
                      f"estimated avalanche breakdown voltage {BV:.3g} V, but impact ionisation is off: the simulated "
                      "current will not break down at all - the result above BV is not physical.",
                      "Switch on 'avalanche' (Solver page / solver.avalanche) to see breakdown.")
        elif VRmax > 0:
            R.add("ok", "junction.below_bv", f"{tag}: {VRmax:.3g} V reverse at most, below the estimated "
                  f"breakdown voltage {BV:.3g} V (peak field {rmax['Emax'] / 1e6:.3g} MV/cm).")
    # band-to-band tunnelling (Zener breakdown): the local model on the 1-D field
    if VRmax > 0 and not shorted and any(m in MATERIALS for m in prof.mats):
        try:
            Jt = prof.tunnel_J(rmax, T)
        except Exception:
            Jt = 0.
        rec["Jt_VRmax"] = Jt
        if Jt > 1e-6:
            try:
                Vz = prof.zener(j, 1., T, Vmax=max(2. * VRmax, 10.))
            except Exception:
                Vz = None
            rec["Vz_1Acm2"] = Vz
            vz = f"; it reaches 1 A/cm² at ≈ {Vz:.3g} V" if Vz is not None else ""
            first = ""
            if Vz is not None and BV:
                first = (" - tunnelling (Zener) breakdown comes first, the voltage falls with temperature"
                         if Vz < 0.85 * BV else
                         " - avalanche comes first, tunnelling adds a soft pre-breakdown current" if Vz > 1.15 * BV else
                         f" - close to the avalanche estimate ({BV:.3g} V): both mechanisms act, and their temperature "
                         "coefficients (tunnelling negative, avalanche positive) partly cancel")
            if btbt:
                R.add("info", "junction.tunnelling", f"{tag}: band-to-band tunnelling carries ≈ {Jt:.2g} A/cm² at "
                      f"{VRmax:.3g} V reverse (peak field {rmax['Emax'] / 1e6:.3g} MV/cm; local model, 1-D "
                      f"estimate){vz}{first}.")
            else:
                R.add("warn", "junction.no_btbt", f"{tag}: the peak field reaches {rmax['Emax'] / 1e6:.3g} MV/cm at "
                      f"{VRmax:.3g} V reverse - band-to-band tunnelling would carry ≈ {Jt:.2g} A/cm² (local model, "
                      f"1-D estimate){vz}, but it is off: the simulated reverse current misses it{first}.",
                      "Switch on 'btbt' (Solver page: Band-to-band tunnelling / solver.btbt).")
    # mesh across the junction
    if W0 > 0 and nodes0 <= 2:
        lvl = "warn" if (nodes0 <= 1 and active) else "info"
        why = ((" (a contact shorts it, so it matters little)" if common else
                " (it is never biased in this setup, so it matters little)") if shorted else "")
        R.add(lvl, "mesh.junction", f"{tag}: {nodes0} mesh line(s) across its zero-bias depletion layer "
              f"({W0:.3g} nm along {axn}){why} - the potential step there is under-resolved.",
              f"Add {sj:.4g} to dense_{axn}, raise N{axn}, or run with adaptive refinement (run --amr).")
    if VRmin < -(Eg(prof.mats[j], T) if prof.mats[j] in MATERIALS else 1.) and not floating and not shorted:
        R.add("info", "junction.forward", f"{tag}: forward-biased by up to {-VRmin:.3g} V - high injection; the "
              "current is set by series resistance there and the Gummel iteration slows down.")
    return rec


def _deep_levels(t, S):
    """[(host material, Level)] of the device's deep-level defects (interface
    trap bands left out): the host is the defect's own filter, else the
    semiconductor at its centre, else the device's main one."""
    out, seen = [], set()
    semis = [m for m in S.mat.ravel() if is_semi(m)]
    main_semi = max(set(semis), key=semis.count) if semis else None
    xs, ys, zs = S.lines
    for df in (t.get("defects") or []):
        try:
            lvs = df.levels() if (df.density or 0.) > 0. else []
        except Exception:
            lvs = []
        if not lvs:
            continue
        host = df.host if is_semi(df.host or "") else None
        if host is None:
            i = int(np.argmin(np.abs(xs - df.x))); j = int(np.argmin(np.abs(ys - df.y))); k = int(np.argmin(np.abs(zs - df.z)))
            m = S.mat[k, j, i]
            host = m if (is_semi(m) and df.shape != "everywhere") else main_semi
        if host is None or host not in MATERIALS:
            continue
        for lv in lvs:
            key = (host,) + lv.key()
            if key not in seen:
                seen.add(key); out.append((host, lv))
    return out


def _check_traps(d, S, R, t, T, models):
    deep = _deep_levels(t, S)
    run = str(d.get("run") or "sweep")
    dyn = bool(models & M.M_TRD)
    if not deep:
        if dyn:
            R.add("info", "traps.dynamics_unused", "Trap dynamics is on, but the device has no deep levels (Defects "
                  "page): it changes nothing.")
        return
    trs = M.tr_settings(d.get("transient"))
    P = M.wave_period(trs["wave"])
    te = float(trs.get("t_end") or 0.) or (float(trs.get("periods") or 0.) * P if P else 0.)
    rows, slow = [], []
    for host, lv in deep:
        en, ep = trap_emission(lv, host, T)
        tau = 1. / max(en + ep, 1e-300)
        rows.append(dict(level=lv.text(), host=host, e_n=en, e_p=ep, tau_s=tau))
        if te > 0 and tau > 0.01 * te:
            slow.append(f"{lv.text()} in {host} (empties in ~{_si(tau, 's')})")
    R.facts["deep_levels"] = rows
    tl = "; ".join(f"{r['level']} in {r['host']}: τ_e ≈ {_si(r['tau_s'], 's')}" for r in rows[:4]) \
        + (f"; +{len(rows) - 4} more" if len(rows) > 4 else "")
    if run != "transient":
        if dyn:
            R.add("info", "traps.dynamics_dc", f"Trap dynamics is on, but this run is a {run}: it acts in transients "
                  "only - here the traps keep their steady-state occupancy.")
        return
    if dyn:
        R.add("info", "traps.dynamics", f"Trap dynamics on: the deep levels fill and empty at their own rates at "
              f"{T:g} K ({tl}); the transient lasts {_si(te, 's') if te else '(open end)'}"
              + (" - the slowest levels barely move in that time." if te and max(r['tau_s'] for r in rows) > 10 * te
                 else "."))
    elif slow:
        R.add("info", "traps.static", f"Trap dynamics is off: in this transient ({_si(te, 's')}) the traps follow the "
              f"carriers at once, but {', '.join(slow[:3])}{' and more' if len(slow) > 3 else ''} would lag in "
              "reality (emission e = σ v_th N exp(−E/kT)).",
              "Switch on 'trapdyn' (Solver page: Trap dynamics / solver.trapdyn) for emission transients, current "
              "collapse or hysteresis.")


def check_device(spec):
    """Physics check of a device before it is run.  Returns a Report."""
    d, src = load_device(spec)
    R = Report(f"Physics check: {d.get('name') or src}", "check")
    S = Structure(d)
    t, T, models = S.t, S.T, S.models
    cons = t["cons"]; regs = t["regs"]
    R.facts.update(device=d.get("name"), source=src, temperature_K=T, models=models_text(models),
                   domain_nm=f"{t['Lx']:g} × {t['Ly']:g} × {t['Lz']:g}", mesh=t.get("mesh", "rect"))
    # ---- mesh and cost ---------------------------------------------------
    nodes = S.nodes_tensor
    if t.get("mesh") == "tri":
        try:
            pm = M.SM.PrismMesh(dict(t, mesh_hints=M.defect_hints(t)), tuple(a * 1e-9 for a in S.lines),
                                M.prism_axis(t, t.get("prism")), M.INSULATORS, thin=t.get("tri_thin", True))
            nodes = int(pm.N)
        except Exception:
            pass
    mem = nodes * M.BYTES_PER_NODE * (1.3 if t.get("mesh") == "tri" else 1.)
    R.facts["nodes"] = nodes
    R.facts["memory"] = _si(mem, "B")
    free = M._ram_bytes()
    if mem > 0.8 * free:
        R.add("error", "mesh.memory", f"{nodes:,} nodes need ~{_si(mem, 'B')}, more than 80 % of the free memory "
              f"({_si(free, 'B')}): the program refuses such a mesh.", "Use fewer nodes (Nx, Ny, Nz) or a 2-D section.")
    elif nodes > 400_000:
        R.add("warn", "mesh.size", f"{nodes:,} nodes: expect minutes per bias point.",
              "Check a coarser mesh first; refine where the solution needs it (adaptive refinement).")
    elif nodes > 80_000:
        R.add("info", "mesh.size", f"{nodes:,} nodes: tens of seconds to minutes per bias point on a laptop.")
    else:
        R.add("ok", "mesh.size", f"{nodes:,} nodes (~{_si(mem, 'B')}): quick.")
    # ---- structure ---------------------------------------------------------
    L3 = (t["Lx"], t["Ly"], t["Lz"])
    for i, r in enumerate(regs):
        out = [a for a, lo, hi, Lm in (("x", r.x0, r.x1, L3[0]), ("y", r.y0, r.y1, L3[1]), ("z", r.z0, r.z1, L3[2]))
               if lo < -1e-6 or hi > Lm + 1e-6]
        if out:
            R.add("info", "struct.outside", f"Region '{r.label}' reaches outside the domain along {', '.join(out)} "
                  "(the part outside is ignored).")
    owned = set(int(v) for v in np.unique(S.own) if v >= 0)
    for i, r in enumerate(regs):
        if i not in owned:
            R.add("warn", "struct.hidden", f"Region '{r.label}' owns no mesh node: later regions cover it, "
                  "or it is thinner than the mesh there.", "Move it after the regions that cover it, or add mesh lines.")
    nmat = len(set(r.mat for r in regs) | {m for c in cons if c.stack for m, _ in c.stack})
    if nmat > M.MAX_MATERIALS:
        R.add("error", "struct.materials", f"{nmat} materials: the core holds at most {M.MAX_MATERIALS}.")
    carriers = [i for i, c in enumerate(cons) if c.bc != 2]
    if not carriers:
        R.add("error", "contacts.none", "No ohmic or Schottky contact: nothing can carry a current.")
    for ci, c in enumerate(cons):
        if c.bc != 2 and S.con_semi[ci] == 0:
            R.add("error", "contacts.insulator", f"Contact '{c.label}' touches no semiconductor.",
                  "Move it onto a semiconductor face or region.")
    masks = {ci: S.contact_nodes(c) for ci, c in enumerate(cons) if c.bc != 2 and c.face != 6}
    keys = list(masks)
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            ca, cb = cons[keys[a]], cons[keys[b]]
            if (masks[keys[a]] & masks[keys[b]]).any() and not (ca.net and ca.net == cb.net):
                R.add("error", "contacts.overlap", f"Contacts '{ca.label}' and '{cb.label}' share mesh nodes "
                      "(a short).", "Leave a gap between them, or give them one net name.")
    # ---- doping islands, floating regions -------------------------------
    R.facts["islands"] = [dict(name=v["name"], kind=v["kind"], regions=v["regions"],
                               contacts=[cons[c].label for c in v["contacts"]],
                               gates=[cons[c].label for c in v["gates"]], Nmax=v["Nmax"]) for v in S.islands.values()]
    big = max([v["nodes"] for v in S.islands.values()] + [1])
    conds0 = S.conditions()
    cv0 = [vs[c] for _, vs in conds0 for c in range(len(cons)) if cons[c].bc != 2 and vs[c] is not None]
    span0 = (max(cv0) - min(cv0)) if cv0 else 0.
    for k, isl in S.islands.items():
        if isl["kind"] == "i" or isl["contacts"]:
            continue
        if isl["nodes"] < 0.002 * big:
            continue
        gated = bool(isl["gates"])
        nj = sum(1 for jp in S.junction_pairs if k in (jp["p"], jp["n"]))
        blocking = span0 > 50. and nj >= 2
        R.add("warn" if blocking else "info", "islands.floating",
              f"{S.island_label(k)} has no contact: it floats{' between junctions' if nj >= 2 else ''}"
              f"{' (a gate is over it)' if gated else ''}. Its potential comes from the current balance - the Gummel "
              "iteration converges slowly there and can stall when the junctions around it block "
              f"{'(here up to ' + format(span0, '.3g') + ' V) ' if blocking else ''}"
              "(the open-base case: IGBT forward blocking, BV_CEO, thyristors).",
              "Normal for IGBT drift regions, open bases and guard rings; if the solver stalls, solve the blocking state "
              "with this region contacted (or a lower lifetime τ0) first, or shorten the voltage steps.")
    # ---- contacts with metals -------------------------------------------
    for ci, c in enumerate(cons):
        if c.bc == 2 or c.face == 6:
            continue
        semi = M.contact_semiconductor(c, regs, L3)
        if not semi:
            continue
        m = S.contact_nodes(c) & S.semi
        Nc_ = float(np.median(np.abs(S.net[m]))) if m.any() else 0.
        metal = getattr(c, "metal", "")
        if c.bc == 0 and metal and (models & M.M_TE):
            if Nc_ < 1e19:
                phi = M.schottky_barrier(metal, semi)[0] if metal in M.METALS else None
                R.add("warn", "contacts.rectifying",
                      f"Ohmic contact '{c.label}' is the metal {metal} on {semi} doped {Nc_:.1e} cm⁻³: with the "
                      f"metal-contact model on it is a Schottky barrier{f' (φB ≈ {phi:.2f} eV)' if phi else ''} - "
                      "tunnelling makes a metal ohmic only on ≳1e19-1e20 cm⁻³.",
                      "Put a heavily doped (≥1e20) layer under it, or make it an ideal ohmic contact (no metal).")
        if c.bc == 1 and Nc_ >= 1e19:
            R.add("info", "contacts.schottky_ohmic", f"Schottky contact '{c.label}' sits on {Nc_:.1e} cm⁻³: the barrier "
                  "is only a few nm thick, tunnelling through it makes it nearly ohmic.")
    # ---- light ------------------------------------------------------------------
    try:
        le = M.light_estimate(t)
    except Exception:
        le = None
    if le:
        R.facts["light"] = M.SO.describe(le["L"])
        if le["photons"] <= 0:
            R.add("warn", "light.shaded", "The light is on but nothing enters: contacts cover the whole lit face "
                  f"({le['L']['face']}).", "Set 'shade' off for a transparent contact (light.shade = false), or "
                  "light another face.")
        elif le["made"] <= 0:
            R.add("warn", "light.dark", "The light is on but no semiconductor on its path absorbs it"
                  + (f" ({', '.join(le['mats'])} have no absorption data: only Si, GaAs and Ge do)" if le["mats"] else
                     " (its photons lie beyond the gap)") + ".", "Check the spectrum, the wavelength and the face.")
        else:
            R.add("info", "light.absorbed", f"Light: {M.SO.describe(le['L'])} - the semiconductor absorbs "
                  f"{le['frac'] * 100:.1f} % of the photons that enter"
                  + (f" ({(1 - le['lit']) * 100:.0f} % of the face shaded)" if le["lit"] < 0.999 else "")
                  + f": at most {le['Jmade'] * 1e3:.4g} mA/cm² of photocurrent (q × the pairs made, per area of the lit "
                  "face)." + (f" No absorption data for {', '.join(le['mats'])}: dark there." if le["mats"] else ""))
    # ---- deep levels: their emission times, trap dynamics ------------------------
    _check_traps(d, S, R, t, T, models)
    # ---- junctions ----------------------------------------------------------
    conds = S.conditions()
    carrier_v = [vs[c] for _, vs in conds for c in range(len(cons)) if cons[c].bc != 2 and vs[c] is not None]
    vspan = (max(carrier_v) - min(carrier_v)) if carrier_v else 0.
    sw = d.get("sweep") or {}
    aval = bool(models & M.M_II)
    jrows = []
    R.facts["junctions"] = []
    seen = {}
    for jp in S.junction_pairs[:12]:
        P, N = jp["p"], jp["n"]
        name = f"{S.island_label(P)} / {S.island_label(N)}"
        sig = (S.islands[P]["kind"], round(math.log10(max(S.islands[P]["Nmax"], 1.)), 2),
               round(math.log10(max(S.islands[N]["Nmax"], 1.)), 2), S.islands[P]["nodes"], S.islands[N]["nodes"],
               tuple(jp["axes"]), tuple(round(a, -1) for a in jp["area_nm2"]))
        if sig in seen:
            seen[sig]["mirrors"] = seen[sig].get("mirrors", 0) + 1
            continue
        VRs = []; floating = False
        for cname, vs in conds:
            vp, vn = S.island_volts(P, vs), S.island_volts(N, vs)
            if vp is None or vn is None:
                floating = True; continue
            VRs.append((vn[1] - vp[0], cname))
        if floating:
            VRs.append((vspan, "a floating region: up to the full voltage span"))
        VRmax, cname = max(VRs) if VRs else (0., "")
        VRmin = min(v for v, _ in VRs) if VRs else 0.
        common = bool(set(S.islands[P]["contacts"]) & set(S.islands[N]["contacts"]))
        shorted = (not floating) and all(abs(v) < 1e-9 for v, _ in VRs) and (common or S.same_potential(P, N, conds))
        active = (VRmax > 0.5 or VRmin < -0.3) and not shorted
        for ax in jp["axes"]:
            rec = _junction_axis(S, R, jp, ax, name, VRmax, VRmin, cname, floating, shorted, active, conds, aval, sw, T,
                                 common, btbt=bool(models & M.M_BTB))
            if rec is None:
                continue
            seen.setdefault(sig, rec)
            R.facts["junctions"].append(rec)
            jrows.append([(name[:54] + ("…" if len(name) > 54 else "")), "xyz"[ax], rec["Vbi"], rec["W0_nm"],
                          rec["VRmax"], rec["W_nm"], rec["Emax_MVcm"], rec["BV"] if rec["BV"] else rec.get("BV_note"),
                          rec["nodes_in_W0"]])
    mirrors = sum(r.get("mirrors", 0) for r in seen.values())
    if mirrors:
        R.add("info", "junction.mirror", f"{mirrors} more junction(s) are mirror images of the ones listed "
              "(the same doping, size and bias): analysed once.")
    if jrows:
        R.table("Junctions (1-D depletion approximation along a line through each junction; BV: ionisation integral)",
                ["junction", "axis", "Vbi V", "W(0) nm", "V_R,max", "W(V_R) nm", "E_max MV/cm", "BV V", "nodes in W(0)"],
                jrows)
    elif not S.junction_pairs:
        R.add("info", "junction.none", "No p-n junction in the doping (a resistor, a unipolar or heterostructure device).")
    # ---- gates ----------------------------------------------------------------
    grows = []
    R.facts["gates"] = []
    gate_nets = {}
    for ci, c in enumerate(cons):
        if c.bc == 2:
            gate_nets.setdefault(c.net or c.label, []).append(ci)
    gseen = {}
    for ci, c in enumerate(cons):
        if c.bc != 2:
            continue
        if c.face == 6 and (c.net or c.label) in gseen:
            continue
        if c.face == 6:
            gseen[c.net or c.label] = ci
            R.add("info", "gate.box", f"Gate '{c.label}' is an electrode inside meshed insulator (trench / wrap-around "
                  "gate): its oxide is part of the mesh, so no analytic threshold estimate here.")
            continue
        mats, net, e, ax, oth = _gate_surface(S, c)
        semi = [(m, v) for m, v in zip(mats, net) if is_semi(m) and np.isfinite(v)]
        if not semi:
            R.add("warn", "gate.nosemi", f"Gate '{c.label}' covers no semiconductor.")
            continue
        mat = max(set(m for m, _ in semi), key=[m for m, _ in semi].count)
        vals = np.array([v for m, v in semi if m == mat])
        btype = "p" if np.median(vals) < 0 else "n"
        Nb = float(np.median(np.abs(vals)))
        chb = _channel_body(S, c, e, ax, oth, mat)        # the channel, where the gate also covers drift / JFET
        if chb:
            btype, Nb = chb["type"], chb["N"]
        if Nb < 1e13:
            R.add("info", "gate.undoped", f"Gate '{c.label}': the semiconductor under it is nearly undoped "
                  f"({Nb:.1e} cm⁻³) - a fully depleted body; no bulk threshold estimate.")
            continue
        eot = c.eot(); phim, mname = _metal_wf(c)
        est = mos_estimates(mat, Nb, btype, eot, phim, T, c.nox)
        Lg, chax = (chb["L"], chb["axis"]) if chb else _channel_length(S, c, btype, e, ax, oth)
        gsig = (mat, btype, round(math.log10(Nb), 2), round(eot, 3), round(phim, 3), round(Lg or 0., 0),
                tuple(round(v if v is not None else 0., 3) for v in [x[ci] for _, x in S.conditions()]))
        if gsig in gseen:
            R.facts.setdefault("gates_same_as", {})[c.label] = cons[gseen[gsig]].label
            continue
        gseen[gsig] = ci
        multi = len(gate_nets.get(c.net or c.label, [])) > 1
        lam = None
        if Lg and not multi:
            lam = math.sqrt(MATERIALS[mat]["eps"] / 3.9 * eot * est["Wmax"])
        # oxide field over the conditions
        Eox = 0.; at = ""
        bisl = [k for k in S.islands if ci in S.islands[k]["gates"] and S.islands[k]["kind"] == btype]
        for cname, vs in conds:
            vg = vs[ci]
            if vg is None:
                continue
            vb = None
            for k in bisl:
                v = S.island_volts(k, vs)
                if v is not None:
                    vb = 0.5 * (v[0] + v[1])
            if vb is None:
                vb = 0.
            vgb = vg - vb
            if btype == "p":
                psi = 0. if vgb <= est["Vfb"] else (2 * est["phiF"] if vgb >= est["Vth"] else 0.)
                vox = vgb - est["Vfb"] - psi if (vgb <= est["Vfb"] or vgb >= est["Vth"]) else 0.
            else:
                psi = 0. if vgb >= est["Vfb"] else (-2 * est["phiF"] if vgb <= est["Vth"] else 0.)
                vox = vgb - est["Vfb"] - psi if (vgb >= est["Vfb"] or vgb <= est["Vth"]) else 0.
            E = abs(vox) / (eot * 1e-7) / 1e6
            if E > Eox:
                Eox, at = E, cname
        # regions of the other type under the gate (the JFET neck or drift of a power MOSFET): reverse-biased
        # towards the gate, their surface is inverted or depleted from the channel body, which shields the oxide
        oisl = [k for k in S.islands if ci in S.islands[k]["gates"] and S.islands[k]["kind"] in ("n", "p")
                and S.islands[k]["kind"] != btype]
        Vsh, shk, shc = 0., None, ""
        for cname, vs in conds:
            vg = vs[ci]
            if vg is None:
                continue
            for k in oisl:
                v = S.island_volts(k, vs)
                if v is None:
                    continue
                dv = (v[1] - vg) if S.islands[k]["kind"] == "n" else (vg - v[0])
                if dv > Vsh:
                    Vsh, shk, shc = dv, k, cname
        okey = sw.get("out")
        demo = bool(okey) and ci in M.group_of(cons, okey)          # the gate current is what is observed
        rec = dict(gate=c.label, semiconductor=mat, body=f"{btype} {Nb:.2g}", EOT_nm=eot, metal=mname, Vfb=est["Vfb"],
                   Vth=est["Vth"], Wmax_nm=est["Wmax"], L_nm=Lg, channel_axis=chax, lambda_nm=lam, Eox_MVcm=Eox,
                   multigate=multi)
        R.facts["gates"].append(rec)
        grows.append([c.label, mat, f"{btype} {Nb:.1e}", eot, est["Vfb"], est["Vth"], Lg, lam,
                      (Lg / lam) if (Lg and lam) else None, Eox])
        Vox = Eox * eot * 0.1
        hard = (Eox > 10. and eot >= 3.) or (eot < 3. and Vox > 2.)
        if hard and not demo:
            R.add("warn", "gate.oxide_field", f"Gate '{c.label}': the oxide field reaches ~{Eox:.3g} MV/cm "
                  f"({Vox:.2g} V across EOT {eot:g} nm, {at}) - beyond what real gate oxides survive "
                  "(SiO2 ~10 MV/cm; thin oxides ~2 V).", "Lower the gate voltage or use a thicker oxide.")
        elif Eox > 7. or hard:
            R.add("info", "gate.oxide_field", f"Gate '{c.label}': oxide field up to ~{Eox:.3g} MV/cm ({at})"
                  + (" - the tunnelling regime this device demonstrates." if demo else " - high for long-term reliability."))
        elif Eox > 5. and not (models & M.M_TUN):
            R.add("info", "gate.fn", f"Gate '{c.label}': oxide field up to ~{Eox:.3g} MV/cm - Fowler-Nordheim "
                  "tunnelling is significant there, and gate tunnelling is off.")
        if shk is not None and Vsh / (eot * 1e-7) / 1e6 > 5.:
            R.add("info", "gate.shielded", f"Gate '{c.label}' also covers {S.island_label(shk)}, up to {Vsh:.3g} V "
                  f"from the gate ({shc}). Its surface is inverted or depleted from the {btype}-type channel body, "
                  "which shields the oxide; what field the oxide still sees there (worst at the edge of the body) is a "
                  "2-D question - the simulation shows it (run summary: oxide MV/cm at the bias point; GUI: Field tab).")
        if eot < 2.0 and not (models & M.M_TUN):
            R.add("info", "gate.tunnel", f"Gate '{c.label}': EOT {eot:g} nm - direct tunnelling through it is large "
                  "(A/cm² at 1 V); gate tunnelling is off, so the gate current is zero.",
                  "Switch on 'tunnel' if the gate leakage matters.")
        if (eot < 3.0 or Nb >= 1e18) and not (models & M.M_QC) and mat == "Si":
            R.add("warn", "gate.qc", f"Gate '{c.label}': EOT {eot:g} nm on {Nb:.1e} cm⁻³ - quantum confinement "
                  "pushes the inversion charge ~1 nm away from the interface (V_th +30-100 mV, lower C_inv); "
                  "it is off.", "Switch on 'qc' (MLDA).")
        mosfet = Lg is not None
        if mosfet and not (models & M.M_LB) and mat in ("Si", "4H-SiC"):
            R.add("warn", "gate.lombardi", f"Gate '{c.label}': a MOSFET channel without surface mobility - "
                  + ("the 4H-SiC channel then runs at its bulk mobility (several times too high: R_on too low)."
                     if mat == "4H-SiC" else "the on-current comes out ~30-50 % too high (no surface scattering)."),
                  "Switch on 'lombardi'.")
        if lam and Lg and not demo:
            ratio = Lg / lam
            if ratio < 3.5 and eot < 20.:
                R.add("warn", "gate.short_channel", f"Gate '{c.label}': L ≈ {Lg:.3g} nm is only {ratio:.1f} natural "
                      f"lengths (λ ≈ {lam:.2g} nm for a planar gate on {Nb:.1e} cm⁻³, EOT {eot:g} nm): expect lost gate "
                      "control - large DIBL and subthreshold swing (the short-channel grid fails at ~3 λ).",
                      "Lengthen the gate, thin the oxide, dope the body more, or wrap the gate (FinFET / GAA).")
            elif ratio < 3.5:
                R.add("info", "gate.short_channel", f"Gate '{c.label}': L ≈ {Lg:.3g} nm is {ratio:.1f} λ by the planar "
                      f"estimate (λ ≈ {lam:.2g} nm with EOT {eot:g} nm) - a thick-oxide power gate: its body is graded "
                      "and the drift region takes the drain voltage, so the real DIBL is smaller; watch V_th at high V_DS.")
            elif ratio < 6:
                R.add("info", "gate.short_channel", f"Gate '{c.label}': L ≈ {Lg:.3g} nm is {ratio:.1f} λ - "
                      "short-channel effects (DIBL, V_th roll-off) will show; ≥ 5-7 λ keeps them small.")
            else:
                R.add("ok", "gate.long_channel", f"Gate '{c.label}': L ≈ {Lg:.3g} nm = {ratio:.0f} λ - long enough for "
                      "good gate control.")
        # the sweep against the threshold
        tkey = sw.get("tgt")
        if tkey and ci in M.group_of(cons, tkey) and not demo:
            Vs_, Ve_ = float(sw.get("Vs", 0.)), float(sw.get("Ve", 0.))
            vgb = []
            for cname, vs in conds0[1:]:
                vb = None
                for k in bisl:
                    v = S.island_volts(k, vs)
                    if v is not None:
                        vb = 0.5 * (v[0] + v[1])
                vgb.append(vs[ci] - (vb if vb is not None else 0.))
            lo, hi = (min(vgb), max(vgb)) if vgb else (min(Vs_, Ve_), max(Vs_, Ve_))
            vth = est["Vth"]
            if not (lo - 0.3 <= vth <= hi + 0.3):
                R.add("warn", "sweep.vth", f"The gate sweep takes V_GB from {lo:g} to {hi:g} V and does not reach the "
                      f"estimated threshold V_th ≈ {vth:.2g} V of '{c.label}' (classical long-channel estimate; quantum "
                      "confinement adds a little, short channels lower it).", "Extend the gate sweep past V_th.")
            n = max(int(sw.get("N", 2)), 2); step = abs(Ve_ - Vs_) / (n - 1)
            if step > 0.1:
                R.add("info", "sweep.gate_step", f"Gate sweep step {step:.3g} V: the subthreshold swing needs ≥ 3 "
                      "points per decade (≤ 0.05 V at 60-80 mV/dec).")
    if grows:
        R.table("Gates (long-channel estimates: no quantum confinement, no short-channel or poly effects)",
                ["gate", "semi", "body cm⁻³", "EOT nm", "V_FB V", "V_th V", "L nm", "λ nm", "L/λ", "E_ox MV/cm"], grows)
    # ---- models, statistics, temperature ------------------------------------
    semis = sorted(set(r.mat for r in regs if is_semi(r.mat)))
    R.facts["semiconductors"] = ", ".join(semis)
    if aval and not any(has_ionisation(m) for m in semis):
        R.add("info", "models.avalanche_nodata", "Impact ionisation is on, but none of the materials here "
              f"({', '.join(semis)}) has ionisation coefficients in the core: it does nothing.")
    for m in semis:
        nc, nv = NcNv(m, T)
        # degenerate layers matter where they are not just contact layers: islands with a gate over them or no contact
        deg = [isl for isl in S.islands.values() if isl["kind"] in ("n", "p") and (isl["gates"] or not isl["contacts"])
               and isl["Nmed"] > (nc if isl["kind"] == "n" else nv)
               and any(regs[r].mat == m for r in isl["region_idx"])]
        Nn = max([isl["Nmed"] for isl in deg if isl["kind"] == "n"] + [0.])
        Np = max([isl["Nmed"] for isl in deg if isl["kind"] == "p"] + [0.])
        if deg and (Nn > nc or Np > nv) and not (models & M.M_FD):
            R.add("info", "stats.degenerate", f"{m}: doping up to {max(Nn, Np):.1e} cm⁻³ is above the effective "
                  f"density of states ({'N_c' if Nn > nc else 'N_v'} {nc if Nn > nc else nv:.1e}): the layer is "
                  "degenerate and Boltzmann statistics overestimate its carriers - fine for contact layers, "
                  "approximate for a gated or floating degenerate layer like this one.",
                  "Switch on 'fermi_dirac' (Fermi-Dirac statistics, 0.3.0).")
    shs = M.selfheat_settings(d.get("solver"))
    if shs and shs["on"]:
        labels = {c.label for c in cons} | {c.net for c in cons if getattr(c, "net", "")}
        bad = [k for k in shs["sinks"] if k not in labels]
        if not shs["sinks"]:
            R.add("error", "selfheat.nosink", "Self-heating is on but no contact is a heat sink: the heat has nowhere to go.",
                  "Name the contact on the heat sink: solver.selfheat.sinks = {\"Drain\": 0} (R_th in K cm^2/W).")
        elif bad:
            R.add("error", "selfheat.sink", f"Heat sink(s) {', '.join(bad)} are not contacts of this device "
                  f"({', '.join(sorted(labels))}).")
        else:
            R.add("info", "selfheat.phase1", "Self-heating (phase 1): the bias point gets a heat map and one device "
                  "temperature (the power-weighted mean rise) for every electrical model; sweeps and transients stay "
                  "isothermal; the cell is a slice of the die, so the package belongs in the sinks' R_th.")
    if (models & M.M_FD) and (models & M.M_BGN):
        R.add("info", "stats.fd_bgn", "Fermi-Dirac statistics and band-gap narrowing are both on: the BGN model "
              "(Slotboom) was fitted with Boltzmann statistics, so part of the degeneracy is counted twice in "
              "heavily doped layers (n_ie a little low there). Fine for comparisons; for absolute emitter "
              "currents prefer one of the two.")
    if any(m in ("4H-SiC",) for m in semis) and not (models & M.M_INC):
        if any(r.mat == "4H-SiC" and r.dtype == "p" and r.doping > 1e16 for r in regs):
            R.add("warn", "models.incomplete", "p-type 4H-SiC with incomplete ionisation off: Al acceptors are only a "
                  "few % ionised at 300 K, so p-layers come out far too conductive.", "Switch on 'ionisation'.")
    if T < 250 or T > 450:
        R.add("info", "models.temperature", f"T = {T:g} K: the models are fitted near 300 K; the SiC and GaN "
              "ionisation coefficients have no temperature dependence in the core.")
    # ---- sweep ---------------------------------------------------------------------
    groups = [k for k, _ in M.con_groups(cons)]
    tkey = sw.get("tgt")
    if tkey and tkey not in groups:
        R.add("error", "sweep.target", f"The sweep's terminal '{tkey}' is not a contact or net of this device "
              f"({', '.join(groups)}).")
    fkey = sw.get("flt")
    if fkey not in (None, "", "(none)") and fkey not in groups:
        R.add("error", "sweep.floating", f"The sweep's floating terminal '{fkey}' does not exist.")
    if tkey and tkey in groups and int(sw.get("N", 2)) >= 2:
        n = int(sw["N"]); step = abs(float(sw["Ve"]) - float(sw["Vs"])) / (n - 1)
        R.facts["sweep"] = f"{tkey}: {float(sw['Vs']):g} → {float(sw['Ve']):g} V, {n} points ({step:.3g} V steps)"
        tidx = M.group_of(cons, tkey)
        forward_diode = False
        for jp in S.junction_pairs:
            for k, sgn in ((jp["p"], 1.), (jp["n"], -1.)):
                if any(c in S.islands[k]["contacts"] for c in tidx):
                    if sgn * max(float(sw["Vs"]), float(sw["Ve"]), key=abs) > 0.3:
                        forward_diode = True
        two_terminal = len([k for k, idx in M.con_groups(cons) if all(cons[c].bc != 2 for c in idx)]) == 2 and \
            not any(c.bc == 2 for c in cons)
        if forward_diode and two_terminal and step > 0.05:
            R.add("info", "sweep.forward_step", f"Forward sweep in {step:.3g} V steps: the ideality factor and J₀ "
                  "need a few points per decade of current (≤ 0.05 V; 60 mV is one decade at n = 1).")
    c = R.counts()
    if not c["error"] and not c["warn"]:
        R.add("ok", "check.clean", "No warnings: the structure, bias and models look consistent.")
    return R


# ══════════════════════════════════════════════════════════════════════
#  DEVICE FAMILIES: complete, runnable devices from a few numbers
# ══════════════════════════════════════════════════════════════════════
FAMILIES = {}
FORWARD_V = {"Si": 0.85, "Ge": 0.45, "GaAs": 1.3, "InP": 1.2, "4H-SiC": 3.0, "GaN": 3.2, "AlGaAs": 1.6, "AlGaN": 3.6}


def family(name, summary, params):
    """Register a family: params = [(key, type, default, help)]; default None = chosen by the design rules."""
    def deco(fn):
        FAMILIES[name] = dict(fn=fn, summary=summary, params=params, doc=(fn.__doc__ or "").strip())
        return fn
    return deco


def _common(extra=()):
    return list(extra) + [("T", float, 300., "temperature (K)"), ("points", int, None, "sweep points (default: design rule)"),
                          ("name", str, None, "device name")]


def _finish(name, t, desc, fam, params, design, T=300., cap=False):
    d = M.template_device_json(name, t)
    d["solver"]["T"] = float(T)
    if cap:
        d["sweep"]["cap"] = True
    d["desc"] = desc
    d["agent"] = M._jsonable(dict(family=fam, params=params, design=design, toolkit=AGENT_VERSION, program=M.VERSION))
    M.check_device_json(d)
    return d


def _abrupt_profile(mat, Na, Nd, Wp, Wn, T, n=6000, Wnp=0., Nnp=0.):
    """p (Wp nm) / n (Wn nm) [/ n+ (Wnp nm)] stack as a Profile (anode side first)."""
    L = Wp + Wn + Wnp
    s = (np.arange(n) + 0.5) * (L / n)
    N = np.where(s < Wp, -Na, np.where(s < Wp + Wn, Nd, Nnp if Wnp > 0 else Nd))
    return Profile(s * 1e-7, N, [mat] * n, T)


def _bv_long(mat, Na, Nd, T=300.):
    """Breakdown voltage and depletion widths (nm) of an abrupt junction with
    long sides (each side made longer until the depletion at breakdown stays
    well inside it)."""
    if not has_ionisation(mat):
        return None
    N = min(Na, Nd)
    Ec = 3e6 if Eg(mat, T) > 2.5 else 4e5                               # a first guess of the critical field
    W = 1e7 * 2. * eps_of(mat) * Ec / (Q * N)                           # ~2 x the depletion at breakdown
    W = min(max(W, 1000.), 5e6)
    b = None
    for _ in range(6):
        P = _abrupt_profile(mat, Na, Nd, W, W, T, n=6000)
        b = P.breakdown(P.junctions()[0], T, Vmax=1e7)
        if not b or not b.get("BV"):
            return None
        if max(b["xl"], b["xr"]) * 1e7 < 0.7 * W and not (b.get("stop_l") or b.get("stop_r")):
            if max(b["xl"], b["xr"]) * 1e7 > 0.15 * W or W <= 1000.:
                break
            W = max(1000., 2.5 * max(b["xl"], b["xr"]) * 1e7)               # too long: resample finer
            continue
        W *= 3.
    return dict(BV=b["BV"], xp=b["xl"] * 1e7, xn=b["xr"] * 1e7, Emax=b["Emax"])


def _depl(mat, Na, Nd, V, T=300.):
    """(xp, xn, Vbi) in nm of an abrupt junction with long sides at reverse bias V."""
    W = 1e7 * math.sqrt(2 * eps_of(mat) * (abs(V) + 5.) / (Q * min(Na, Nd))) * 3 + 500.
    P = _abrupt_profile(mat, Na, Nd, W, W, T, n=6000)
    r = P.at_bias(P.junctions()[0], max(V, 0.), T)
    return r["xl"] * 1e7, r["xr"] * 1e7, r["Vbi"]


def _ny(L_nm, lo=50, hi=260):
    return int(np.clip(60 + 40 * math.log10(max(L_nm, 100.) / 400.), lo, hi))


@family("pn", "abrupt p-n diode, vertical (anode on top); any material; with a bias and a forward, reverse or "
        "breakdown sweep", _common([
            ("mat", str, "Si", "semiconductor: " + ", ".join(MATERIALS)),
            ("Na", float, 1e17, "p-side doping (cm^-3)"), ("Nd", float, 1e17, "n-side doping (cm^-3)"),
            ("Wp", float, None, "p-side thickness (nm; default: room for the depletion at the largest reverse bias)"),
            ("Wn", float, None, "n-side thickness (nm)"),
            ("bias", float, 0., "anode voltage of the bias point (▶ Run), V (forward > 0)"),
            ("sweep", str, "iv", "iv (-1 V ... forward) | forward | reverse | breakdown (to 1.15 BV, avalanche on)"),
            ("Vr", float, None, "largest reverse voltage of a reverse sweep (V, > 0)"),
            ("width", float, 200., "cross-section of the simulated column (nm)")]))
def fam_pn(mat="Si", Na=1e17, Nd=1e17, Wp=None, Wn=None, bias=0., sweep="iv", Vr=None, width=200., T=300.,
           points=None, name=None):
    """An abrupt p-n junction in one material: a 1-D column along y (y = depth),
    the anode contact on the p side at the top, the cathode at the bottom.
    The side thicknesses default to room for the depletion layer at the
    largest reverse voltage the sweep applies (+50 %), so the depletion never
    reaches a contact.  `breakdown` switches impact ionisation on and sweeps
    to 1.15 x the breakdown voltage of the ionisation integral."""
    if mat not in MATERIALS:
        raise AgentError(f"unknown semiconductor {mat!r} ({', '.join(MATERIALS)})")
    if sweep not in ("iv", "forward", "reverse", "breakdown"):
        raise AgentError("sweep must be iv, forward, reverse or breakdown")
    bvl = _bv_long(mat, Na, Nd, T)
    BV = bvl["BV"] if bvl else None
    Vf = FORWARD_V.get(mat, 1.)
    if sweep == "breakdown":
        if not BV:
            raise AgentError(f"{mat} has no impact-ionisation data in the core: no breakdown sweep")
        Vmax = 1.15 * BV
    elif sweep == "reverse":
        Vmax = float(Vr) if Vr else (round(0.5 * BV, 1) if BV else 10.)
    else:
        Vmax = 1.
    Vmax = max(Vmax, max(-bias, 0.))
    xp, xn, Vbi = _depl(mat, Na, Nd, Vmax, T)
    Wp = float(Wp) if Wp else max(200., 1.5 * xp + 100.)
    Wn = float(Wn) if Wn else max(200., 1.5 * xn + 100.)
    Ly = Wp + Wn
    regs = [M.Reg(mat, 0, 0, 0, width, Wp, width, "p", Na, f"p ({Na:.0e})"),
            M.Reg(mat, 0, Wp, 0, width, Ly, width, "n", Nd, f"n ({Nd:.0e})")]
    cons = [M.con_full(2, 0, float(bias), "Anode"), M.con_full(3, 0, 0., "Cathode")]
    if sweep == "iv":
        Vs, Ve = -1., Vf; N = points or int(round((Ve - Vs) / 0.025)) + 1
    elif sweep == "forward":
        Vs, Ve = 0., Vf; N = points or int(round(Vf / 0.02)) + 1
    elif sweep == "reverse":
        Vs, Ve = 0., -Vmax; N = points or 41
    else:
        Vs, Ve = 0., -round(Vmax, 1); N = points or 61
    models = M.M_DEFAULT | (M.M_II if sweep == "breakdown" else 0)
    t = dict(Lx=width, Ly=Ly, Lz=width, Nx=3, Ny=_ny(Ly), Nz=3, regs=regs, cons=cons, ivc=0, ivS=Vs, ivE=Ve, ivN=N,
             dense_x=[], dense_y=[Wp], dense_z=[], models=models)
    nm = name or f"{mat} p-n diode {Na:.0e}/{Nd:.0e}" + (f" at {bias:+g} V" if bias else "")
    BVs = None
    if BV:
        ps = _abrupt_profile(mat, Na, Nd, Wp, Wn, T, n=5000)
        b2 = ps.breakdown(ps.junctions()[0], T)
        BVs = b2["BV"] if b2 and b2.get("BV") else None
    design = dict(Vbi=Vbi, W0_nm=sum(_depl(mat, Na, Nd, 0., T)[:2]), BV_long=BV, BV=BVs or BV, Vmax_reverse=Vmax)
    if BV and BVs and BVs < 0.95 * BV:
        bvtxt = (f", avalanche breakdown ≈ {BVs:.4g} V for these layer thicknesses ({BV:.4g} V for long sides: the "
                 "depletion reaches a contact first - thicken the lightly doped side for the full value)")
    else:
        bvtxt = f", avalanche breakdown ≈ {BV:.4g} V" if BV else ""
    desc = (f"{mat} abrupt p-n diode (made by semiagent 'pn'): p {Na:.1e} cm⁻³ ({Wp:.0f} nm) on top, n {Nd:.1e} cm⁻³ "
            f"({Wn:.0f} nm) below; anode on top, cathode at the bottom; a 1-D column {width:g} nm wide.\n\n"
            f"Design numbers (depletion approximation, ionisation integral): V_bi = {Vbi:.3f} V, depletion width at 0 V "
            f"= {design['W0_nm']:.0f} nm" + bvtxt + ".\n"
            f"▶ Run solves the anode at {bias:+g} V" + (" (forward bias)." if bias > 0 else (" (reverse bias)." if bias < 0 else ".")) +
            f"  ↔ Sweep: anode {Vs:g} → {Ve:g} V in {N} points"
            + (" with impact ionisation on (breakdown)." if sweep == "breakdown" else "."))
    return _finish(nm, t, desc, "pn", dict(mat=mat, Na=Na, Nd=Nd, Wp=Wp, Wn=Wn, bias=bias, sweep=sweep, Vr=Vmax,
                                           width=width, T=T, points=N), design, T)


@family("pin", "power / PIN diode p+ / drift / n+ (vertical); drift doping and thickness, or a target breakdown voltage",
        _common([("mat", str, "Si", "semiconductor"),
                 ("bv", float, None, "target breakdown voltage (V): picks the drift doping and thickness"),
                 ("Ndrift", float, None, "drift doping (cm^-3, n-type)"), ("Wdrift", float, None, "drift thickness (nm)"),
                 ("Np", float, 1e19, "p+ anode doping"), ("Wp", float, None, "p+ anode thickness (nm)"),
                 ("Nn", float, 1e19, "n+ cathode doping"), ("Wn", float, 500., "n+ cathode thickness (nm)"),
                 ("bias", float, 0., "anode voltage of the bias point (V)"),
                 ("sweep", str, "breakdown", "breakdown | forward | iv"), ("width", float, 200., "column width (nm)")]))
def fam_pin(mat="Si", bv=None, Ndrift=None, Wdrift=None, Np=1e19, Wp=None, Nn=1e19, Wn=500., bias=0., sweep="breakdown",
            width=200., T=300., points=None, name=None):
    """A power (PIN) diode: p+ anode / lightly doped n drift / n+ cathode, a
    1-D column along y.  With `bv` the drift is designed for that breakdown
    voltage (non-punch-through: the doping whose ionisation-integral BV is
    bv, the thickness of its depletion layer at breakdown + 10 %); otherwise
    give Ndrift and Wdrift (a drift thinner than the depletion layer makes a
    punch-through design: the n+ stops the field)."""
    if mat not in MATERIALS or not has_ionisation(mat):
        raise AgentError(f"{mat}: a power diode needs a semiconductor with impact-ionisation data "
                         f"({', '.join(m for m in MATERIALS if has_ionisation(m))})")
    if bv and not Ndrift:
        lo, hi = 1e12, 1e19
        for _ in range(24):
            mid = math.sqrt(lo * hi)
            b = _bv_long(mat, Np, mid, T)
            if b and b["BV"] > bv:
                lo = mid
            else:
                hi = mid
        Ndrift = float(f"{math.sqrt(lo * hi):.2e}")
    Ndrift = float(Ndrift or 1e15)
    bvl = _bv_long(mat, Np, Ndrift, T)
    if not Wdrift:
        Wdrift = 1.1 * bvl["xn"] if bvl else 10000.
    Wdrift = float(f"{Wdrift:.4g}")
    Wp = float(Wp) if Wp else (500. if mat in ("4H-SiC", "GaN") else 1000.)
    Ly = Wp + Wdrift + Wn
    prof = _abrupt_profile(mat, Np, Ndrift, Wp, Wdrift, T, n=8000, Wnp=Wn, Nnp=Nn)
    j = prof.junctions()[0]
    b = prof.breakdown(j, T)
    BV = b["BV"] if b else None
    pt = (prof.at_bias(j, BV, T)["xr"] * 1e7 >= Wdrift * 0.98) if BV else False
    regs = [M.Reg(mat, 0, 0, 0, width, Ly, width, "n", Ndrift, f"n- drift ({Ndrift:.1e})"),
            M.Reg(mat, 0, 0, 0, width, Wp, width, "p", Np, "p+ anode"),
            M.Reg(mat, 0, Wp + Wdrift, 0, width, Ly, width, "n", Nn, "n+ cathode")]
    cons = [M.con_full(2, 0, float(bias), "Anode"), M.con_full(3, 0, 0., "Cathode")]
    Vf = FORWARD_V.get(mat, 1.) + 0.3
    if sweep == "breakdown":
        Vs, Ve = 0., -round(1.15 * BV, 1); N = points or 61
    elif sweep == "forward":
        Vs, Ve = 0., Vf; N = points or int(round(Vf / 0.025)) + 1
    else:
        Vs, Ve = -min(0.5 * BV, 100.), Vf; N = points or 81
    t = dict(Lx=width, Ly=Ly, Lz=width, Nx=3, Ny=_ny(Ly, 60, 300), Nz=3, regs=regs, cons=cons, ivc=0, ivS=Vs, ivE=Ve,
             ivN=N, dense_x=[], dense_y=[Wp, Wp + Wdrift], dense_z=[],
             models=M.M_DEFAULT | (M.M_II if sweep == "breakdown" else 0))
    Ron = Wdrift * 1e-7 / (Q * mobility(mat, Ndrift, "n", T) * Ndrift) * 1e3       # mOhm cm^2 of the drift alone
    design = dict(BV=BV, punch_through=bool(pt), Ndrift=Ndrift, Wdrift_nm=Wdrift, Ron_drift_mOhm_cm2=Ron)
    nm = name or f"{mat} power diode {BV:.0f} V" if BV else f"{mat} PIN diode"
    desc = (f"{mat} PIN / power diode (made by semiagent 'pin'): p+ {Np:.0e} ({Wp:.0f} nm) / n- drift {Ndrift:.2e} cm⁻³ "
            f"({Wdrift / 1000:.3g} µm) / n+ {Nn:.0e} ({Wn:.0f} nm), a 1-D column.\n\n"
            f"Design numbers: avalanche breakdown ≈ {BV:.4g} V (ionisation integral, "
            f"{'punch-through: the field reaches the n+' if pt else 'non-punch-through'}); drift resistance "
            f"{Ron:.3g} mΩ·cm² (unipolar, before conductivity modulation).\n"
            f"↔ Sweep: anode {Vs:g} → {Ve:g} V in {N} points" + (" with impact ionisation on." if sweep == "breakdown" else "."))
    return _finish(nm, t, desc, "pin", dict(mat=mat, bv=bv, Ndrift=Ndrift, Wdrift=Wdrift, Np=Np, Wp=Wp, Nn=Nn, Wn=Wn,
                                            bias=bias, sweep=sweep, width=width, T=T, points=N), design, T)


@family("schottky", "metal-semiconductor (Schottky) diode, vertical; any contact metal",
        _common([("metal", str, "W", "contact metal: " + ", ".join(m for m in M.METALS if "poly" not in m)),
                 ("mat", str, "Si", "semiconductor"), ("N", float, 1e16, "doping under the metal (cm^-3)"),
                 ("dtype", str, "n", "n or p"), ("W", float, None, "layer thickness (nm)"),
                 ("bias", float, 0., "metal voltage of the bias point (V)"),
                 ("sweep", str, "iv", "iv | forward | reverse"), ("Vr", float, None, "largest reverse voltage (V)"),
                 ("width", float, 200., "column width (nm)")]))
def fam_schottky(metal="W", mat="Si", N=1e16, dtype="n", W=None, bias=0., sweep="iv", Vr=None, width=200., T=300.,
                 points=None, name=None):
    """A Schottky diode: the metal on top of a uniformly doped layer, a
    heavily doped back layer (1e19, 100 nm) under it with an ideal ohmic
    contact.  The barrier height is the metal's measured value on that
    semiconductor where one is tabulated, else the Cowley-Sze pinning model
    (main.schottky_barrier); the metal-contact models (thermionic emission,
    image force, barrier tunnelling) are on."""
    if metal not in M.METALS:
        raise AgentError(f"unknown metal {metal!r} ({', '.join(M.METALS)})")
    if mat not in MATERIALS:
        raise AgentError(f"unknown semiconductor {mat!r}")
    phiB, how = M.schottky_barrier(metal, mat)
    if dtype == "p":
        phiB = Eg(mat, T) - phiB
    Vmax = float(Vr) if Vr else (5. if sweep == "reverse" else 1.)
    eps = eps_of(mat); Wd = 1e7 * math.sqrt(2 * eps * (phiB + Vmax) / (Q * N))
    W = float(W) if W else max(300., 1.5 * Wd + 200.)
    Ly = W + 100.
    regs = [M.Reg(mat, 0, 0, 0, width, Ly, width, dtype, N, f"{dtype} ({N:.0e})"),
            M.Reg(mat, 0, W, 0, width, Ly, width, dtype, 1e19, f"{dtype}+ back")]
    sg = 1. if dtype == "n" else -1.
    cons = [M.con_full(2, 1, float(bias), f"Schottky ({metal})", M.METALS[metal][0], metal=metal),
            M.con_full(3, 0, 0., "Ohmic back")]
    Vf = 0.6 if mat in ("Si", "Ge", "GaAs", "InP") else 1.6
    if sweep == "iv":
        Vs, Ve = -sg * Vmax, sg * Vf; n = points or int(round((Vmax + Vf) / 0.025)) + 1
    elif sweep == "forward":
        Vs, Ve = 0., sg * Vf; n = points or int(round(Vf / 0.02)) + 1
    else:
        Vs, Ve = 0., -sg * Vmax; n = points or 41
    t = dict(Lx=width, Ly=Ly, Lz=width, Nx=3, Ny=_ny(Ly), Nz=3, regs=regs, cons=cons, ivc=0, ivS=Vs, ivE=Ve, ivN=n,
             dense_x=[], dense_y=[0., W], dense_z=[], models=M.M_DEFAULT)
    nm = name or f"{metal}/{dtype}-{mat} Schottky {N:.0e}"
    design = dict(phiB=phiB, phiB_source=how, W_dep_nm=Wd)
    desc = (f"{metal} / {dtype}-{mat} Schottky diode (made by semiagent 'schottky'): {dtype} {N:.1e} cm⁻³, {W:.0f} nm, "
            f"on a {dtype}+ back layer.\n\nBarrier height φB ≈ {phiB:.3g} eV ({how}); depletion width "
            f"~{Wd:.0f} nm at {Vmax:g} V reverse. Thermionic emission with image-force lowering and barrier tunnelling "
            f"are on (Solver page).\n↔ Sweep: metal {Vs:g} → {Ve:g} V in {n} points.")
    return _finish(nm, t, desc, "schottky", dict(metal=metal, mat=mat, N=N, dtype=dtype, W=W, bias=bias, sweep=sweep,
                                                 Vr=Vmax, width=width, T=T, points=n), design, T)


def _gate_metal(metal, phim, btype):
    """(work function, metal key) of a gate: the metal, a custom phi_m, or the
    classic poly gate (n+ poly on a p body, p+ poly on an n body)."""
    if metal:
        if metal not in M.METALS:
            raise AgentError(f"unknown gate metal {metal!r} ({', '.join(M.METALS)})")
        return M.METALS[metal][0], metal
    if phim:
        return float(phim), ""
    key = "n+ poly-Si" if btype == "p" else "p+ poly-Si"
    return M.METALS[key][0], key


def _stack(tox, stack):
    st = M.Con.parse_stack(stack) if stack else None
    eot = sum(t_ * 3.9 / M.EPS_R.get(m, 3.9) for m, t_ in st) if st else float(tox)
    return st, eot


@family("moscap", "MOS capacitor with a C-V sweep (quasi-static), any gate stack and metal",
        _common([("mat", str, "Si", "semiconductor"), ("body", str, "p", "body type p or n"),
                 ("N", float, 1e17, "body doping (cm^-3)"), ("tox", float, 5., "SiO2 thickness (nm) if no stack"),
                 ("stack", str, "", "gate stack, semiconductor side first, e.g. 'SiO2 0.5, HfO2 2.5'"),
                 ("metal", str, "", "gate metal (default: n+ poly on p, p+ poly on n)"),
                 ("phim", float, None, "custom gate work function (eV)"), ("nox", float, 0., "oxide charge (q/cm^2)")]))
def fam_moscap(mat="Si", body="p", N=1e17, tox=5., stack="", metal="", phim=None, nox=0., T=300., points=None, name=None):
    """A MOS capacitor: a face gate (oxide as a boundary condition, any stack)
    on a uniformly doped body, the body contact at the bottom.  The sweep
    takes the gate from accumulation to strong inversion with the
    quasi-static capacitance on (C-V): it is the low-frequency curve (the
    inversion layer follows the gate)."""
    st, eot = _stack(tox, stack)
    wf, mkey = _gate_metal(metal, phim, body)
    est = mos_estimates(mat, N, body, eot, wf, T, nox)
    Ly = max(3. * est["Wmax"] + 100., 300.)
    regs = [M.Reg(mat, 0, 0, 0, 100., Ly, 100., body, N, f"{body}-body ({N:.0e})")]
    cons = [M.Con(2, 0., 1., 0., 1., 2, est["Vfb"], wf, "Gate", tox=float(tox), nox=float(nox), stack=st, metal=mkey),
            M.con_full(3, 0, 0., "Body")]
    if body == "p":
        Vs, Ve = est["Vfb"] - 1.5, est["Vth"] + 1.5
    else:
        Vs, Ve = est["Vfb"] + 1.5, est["Vth"] - 1.5
    Vs, Ve = round(Vs, 2), round(Ve, 2)
    n = points or 41
    models = M.M_DEFAULT | ((M.M_QC) if (eot < 4. or N >= 5e17) and mat == "Si" else 0)
    t = dict(Lx=100., Ly=Ly, Lz=100., Nx=3, Ny=60, Nz=3, regs=regs, cons=cons, ivc=0, ivS=Vs, ivE=Ve, ivN=n,
             ivnet="Gate", dense_x=[], dense_y=[0.], dense_z=[], models=models)
    Cox = est["Cox"]
    design = dict(EOT_nm=eot, Cox_F_cm2=Cox, Vfb=est["Vfb"], Vth=est["Vth"], Wmax_nm=est["Wmax"],
                  Cmin_HF_over_Cox=1. / (1. + Cox * est["Wmax"] * 1e-7 / est["eps_s"]))
    nm = name or f"{mat} MOS capacitor {body} {N:.0e}, EOT {eot:.3g} nm"
    desc = (f"{mat} MOS capacitor (made by semiagent 'moscap'): {body}-type body {N:.1e} cm⁻³, gate "
            f"{mkey or f'φm {wf:.2f} eV'} on {M.Con.stack_str(st) if st else f'SiO2 {tox:g} nm'} (EOT {eot:.3g} nm).\n\n"
            f"Design numbers (classical): C_ox = {Cox * 1e9:.4g} nF/cm², V_FB = {est['Vfb']:.3f} V, V_th = "
            f"{est['Vth']:.3f} V, maximum depletion {est['Wmax']:.0f} nm (high-frequency C_min/C_ox ≈ "
            f"{design['Cmin_HF_over_Cox']:.3f}; this quasi-static sweep shows the low-frequency curve, back to C_ox in "
            f"inversion).\n↔ Sweep: gate {Vs:g} → {Ve:g} V in {n} points with the capacitance (C-V) on.")
    return _finish(nm, t, desc, "moscap", dict(mat=mat, body=body, N=N, tox=tox, stack=stack, metal=mkey, phim=wf,
                                               nox=nox, T=T, points=n), design, T, cap=True)


def _mosfet(pol, L=250., tox=5., stack="", Nbody=None, vth=None, Nsd=1e20, xj=None, metal="", phim=None, vdd=None,
            sweep="transfer", width=100., T=300., points=None, name=None):
    btype = "p" if pol == "n" else "n"
    st, eot = _stack(tox, stack)
    wf, mkey = _gate_metal(metal, phim, btype)
    if vth is None:
        vth = 0.45 if pol == "n" else -0.45
    if not Nbody:
        lo, hi = 1e14, 3e19
        f = lambda N: mos_estimates("Si", N, btype, eot, wf, T)["Vth"]
        sgn = 1. if pol == "n" else -1.
        if sgn * f(lo) > sgn * vth or sgn * f(hi) < sgn * vth:
            Nbody = 3e17
        else:
            for _ in range(80):
                mid = math.sqrt(lo * hi)
                if sgn * f(mid) < sgn * vth:
                    lo = mid
                else:
                    hi = mid
            Nbody = float(f"{math.sqrt(lo * hi):.2e}")
    Nbody = float(Nbody)
    est = mos_estimates("Si", Nbody, btype, eot, wf, T)
    if vdd is None:
        vdd = 0.8 if eot < 1.5 else (1.2 if eot < 3. else (1.8 if eot < 6. else (3.3 if eot < 12. else 5.)))
    vdd = abs(float(vdd))
    xj = float(xj) if xj else float(np.clip(0.3 * L, 15., 100.))
    Ls = float(np.clip(0.5 * L, 40., 150.))
    Lx = 2 * Ls + L
    Ly = float(np.clip(3. * (xj + est["Wmax"]), 120., 600.))
    sd = "n" if pol == "n" else "p"
    regs = [M.Reg("Si", 0, 0, 0, Lx, Ly, width, btype, Nbody, f"{btype}-body ({Nbody:.1e})"),
            M.Reg("Si", 0, 0, 0, Ls, xj, width, sd, Nsd, f"{sd}+ source"),
            M.Reg("Si", Ls + L, 0, 0, Lx, xj, width, sd, Nsd, f"{sd}+ drain")]
    s = 1. if pol == "n" else -1.
    VDl = 0.05 * s; VDD = vdd * s
    if sweep == "output":
        VG0, VD0 = VDD, VDD
    elif sweep == "transfer-sat":
        VG0, VD0 = VDD, VDD
    else:
        VG0, VD0 = VDD, VDl
    cons = [M.con_part(2, 0., Ls / Lx, 0., 1., 0, 0., "Source"),
            M.con_part(2, (Ls + L) / Lx, 1., 0., 1., 0, VD0, "Drain"),
            M.Con(2, Ls / Lx, (Ls + L) / Lx, 0., 1., 2, VG0, wf, "Gate", tox=float(tox), stack=st, metal=mkey),
            M.con_full(3, 0, 0., "Body")]
    models = M.M_DEFAULT | M.M_LB | (M.M_QC if (eot < 4. or Nbody >= 5e17) else 0) | (M.M_TUN if eot < 2. else 0)
    if sweep == "output":
        tgt, Vs, Ve = "Drain", 0., VDD; n = points or 31
    else:
        tgt, Vs, Ve = "Gate", (-0.2 if pol == "n" else 0.2), VDD; n = points or int(round(abs(Ve - Vs) / 0.025)) + 1
    t = dict(Lx=Lx, Ly=Ly, Lz=width, Nx=int(np.clip(40 + 0.04 * Lx, 44, 90)), Ny=36, Nz=3, regs=regs, cons=cons,
             ivnet=tgt, ivout="Drain", ivS=Vs, ivE=Ve, ivN=n, wl=width / L, models=models,
             dense_x=[Ls, Ls + L], dense_y=[0., xj], dense_z=[])
    lam = math.sqrt(11.7 / 3.9 * eot * est["Wmax"])
    design = dict(EOT_nm=eot, Nbody=Nbody, Vth_long=est["Vth"], Vfb=est["Vfb"], lambda_nm=lam, L_over_lambda=L / lam,
                  Cox_F_cm2=est["Cox"], vdd=vdd)
    kind = "NMOS" if pol == "n" else "PMOS"
    nm = name or f"{kind} L = {L:g} nm, EOT {eot:.3g} nm"
    scetxt = ("" if L / lam >= 5 else (" Short channel: expect DIBL and a larger subthreshold swing." if L / lam >= 3.5
                                       else " Very short channel: expect poor gate control (L < 3.5 λ)."))
    desc = (f"Planar {kind} (made by semiagent '{kind.lower()}'): L = {L:g} nm, gate {mkey or f'φm {wf:.2f} eV'} on "
            f"{M.Con.stack_str(st) if st else f'SiO2 {tox:g} nm'} (EOT {eot:.3g} nm), {btype}-body {Nbody:.2e} cm⁻³, "
            f"{sd}+ source/drain {Nsd:.0e} cm⁻³ {xj:.0f} nm deep, cell width {width:g} nm (currents per cell; ×{1000 / width:g} "
            f"per µm).\n\nDesign numbers (classical long channel): V_th ≈ {est['Vth']:.3f} V, V_FB = {est['Vfb']:.3f} V, "
            f"natural length λ ≈ {lam:.3g} nm (L/λ = {L / lam:.1f}).{scetxt} Quantum confinement adds a few tens of mV "
            f"to V_th when on.\n↔ Sweep: {tgt} {Vs:g} → {Ve:g} V in {n} points"
            + (f" at V_D = {VD0:g} V." if tgt == "Gate" else f" at V_G = {VG0:g} V."))
    return _finish(nm, t, desc, kind.lower(), dict(L=L, tox=tox, stack=stack, Nbody=Nbody, vth=vth, Nsd=Nsd, xj=xj,
                                                   metal=mkey, phim=wf, vdd=vdd, sweep=sweep, width=width, T=T,
                                                   points=n), design, T)


_MOS_PARAMS = [("L", float, 250., "gate (channel) length (nm)"), ("tox", float, 5., "SiO2 thickness (nm) if no stack"),
               ("stack", str, "", "gate stack, semiconductor side first, e.g. 'SiO2 0.5, HfO2 2.5'"),
               ("Nbody", float, None, "body doping (cm^-3; default: chosen for the target vth)"),
               ("vth", float, None, "target long-channel threshold (V) when Nbody is not given (±0.45)"),
               ("Nsd", float, 1e20, "source/drain doping"), ("xj", float, None, "source/drain depth (nm)"),
               ("metal", str, "", "gate metal (default: n+ poly NMOS / p+ poly PMOS)"),
               ("phim", float, None, "custom gate work function (eV)"),
               ("vdd", float, None, "supply voltage (V; default from the oxide thickness)"),
               ("sweep", str, "transfer", "transfer (V_D 50 mV) | transfer-sat (V_D = V_DD) | output"),
               ("width", float, 100., "width of the simulated cell (nm)")]


@family("nmos", "planar n-channel MOSFET; gate length, oxide/stack, body doping or target V_th", _common(_MOS_PARAMS))
def fam_nmos(**kw):
    """A planar bulk n-MOSFET in a 2-D section: n+ source and drain at the
    top, the gate between them, the body contact at the bottom.  The body
    doping is chosen for the target threshold voltage (classical long-channel
    formula) unless given; surface mobility (Lombardi) is on, quantum
    confinement for thin oxides or heavy bodies, gate tunnelling below 2 nm
    EOT.  Short gates are allowed: the description gives L/λ."""
    return _mosfet("n", **kw)


@family("pmos", "planar p-channel MOSFET (as nmos, voltages negative)", _common(_MOS_PARAMS))
def fam_pmos(**kw):
    """The p-channel twin of `nmos`: n-body, p+ source/drain, p+ poly gate by default, negative voltages."""
    return _mosfet("p", **kw)


def _bjt_family(pol, Ne=2e19, We=200., Nb=1e17, Wb=250., Nc=1e16, Wc=850., Nbl=1e19, Wbl=300., vce=2., vbe=0.75,
                sweep="gummel", width=200., T=300., points=None, name=None):
    e, b = ("n", "p") if pol == "npn" else ("p", "n")
    s = 1. if pol == "npn" else -1.
    Lx = 2000.; xe = 900.; xb = 1400.
    ytop_c = We + Wb; Ly = ytop_c + Wc + Wbl
    regs = [M.Reg("Si", 0, 0, 0, Lx, Ly, width, e, Nc, f"{e} collector ({Nc:.0e})"),
            M.Reg("Si", 0, ytop_c + Wc, 0, Lx, Ly, width, e, Nbl, f"{e}+ buried layer"),
            M.Reg("Si", 0, 0, 0, Lx, ytop_c, width, b, Nb, f"{b} base ({Nb:.0e})"),
            M.Reg("Si", 0, 0, 0, xe, We, width, e, Ne, f"{e}+ emitter"),
            M.Reg("Si", xb, 0, 0, Lx, We, width, b, 1e19, f"{b}+ extrinsic base")]
    cons = [M.con_part(2, 0., xe / Lx, 0., 1., 0, 0., "Emitter"),
            M.con_part(2, xb / Lx, 1., 0., 1., 0, vbe * s, "Base"),
            M.con_full(3, 0, vce * s, "Collector")]
    if sweep == "output":
        tgt, Vs, Ve = "Collector", 0., 5. * s; n = points or 41
    else:
        tgt, Vs, Ve = "Base", 0.35 * s, 0.85 * s; n = points or 21
    t = dict(Lx=Lx, Ly=Ly, Lz=width, Nx=52, Ny=int(np.clip(50 + Ly / 40., 60, 120)), Nz=4, regs=regs, cons=cons,
             ivnet=tgt, ivout="Collector", ivS=Vs, ivE=Ve, ivN=n, models=M.M_DEFAULT,
             dense_x=[xe, xb], dense_y=[We, ytop_c, ytop_c + Wc], dense_z=[])
    # design numbers: base Gummel number, punch-through of the base, a beta estimate, the Kirk current
    Dn = KQ * T * mobility("Si", Nb, "n" if pol == "npn" else "p", T)
    Dp = KQ * T * mobility("Si", Ne, "p" if pol == "npn" else "n", T)
    xbc = _depl("Si", Nb, Nc, vce - vbe if vce > vbe else 0., T)[0] if pol == "npn" else _depl("Si", Nc, Nb, vce - vbe, T)[1]
    xbe = _depl("Si", Nb, Ne, 0., T)[0] if pol == "npn" else _depl("Si", Ne, Nb, 0., T)[1]
    WBn = max(Wb - xbc - xbe, 1.)
    ni2e = ni("Si", T) ** 2 * math.exp(bgn("Si", Ne) / (KQ * T)); ni2b = ni("Si", T) ** 2 * math.exp(bgn("Si", Nb) / (KQ * T))
    beta = (Dn / (WBn * 1e-7) * ni2b / Nb) / (Dp / (We * 1e-7) * ni2e / Ne)
    JK = Q * vsat("Si", "n" if pol == "npn" else "p", T) * Nc
    design = dict(base_Gummel_cm2=Nb * WBn * 1e-7, neutral_base_nm=WBn, beta_estimate=beta, J_Kirk_A_cm2=JK)
    nm = name or f"{pol.upper()} BJT, base {Nb:.0e} × {Wb:g} nm"
    desc = (f"Vertical {pol.upper()} BJT (made by semiagent '{pol}'): {e}+ emitter {Ne:.0e} ({We:g} nm), {b} base "
            f"{Nb:.1e} ({Wb:g} nm under the emitter), {e} collector {Nc:.1e} ({Wc:g} nm) on an {e}+ buried layer; "
            f"a p+ / n+ extrinsic base under the base contact, as in a planar process. Currents per cell (2-D section, "
            f"{width:g} nm deep).\n\nDesign numbers (estimates): neutral base ≈ {WBn:.0f} nm at V_CB = {vce - vbe:g} V, "
            f"β ≈ {beta:.0f} (emitter/base Gummel ratio with band-gap narrowing; the simulation includes recombination "
            f"and high injection), Kirk effect from J_C ≈ {JK:.3g} A/cm².\n↔ Sweep: {tgt} {Vs:g} → {Ve:g} V in {n} points"
            + (f" at V_CE = {vce * s:g} V (Gummel plot: β and f_T)." if tgt == "Base" else f" at V_BE = {vbe * s:g} V (output curve: Early voltage)."))
    return _finish(nm, t, desc, pol, dict(Ne=Ne, We=We, Nb=Nb, Wb=Wb, Nc=Nc, Wc=Wc, Nbl=Nbl, Wbl=Wbl, vce=vce, vbe=vbe,
                                          sweep=sweep, width=width, T=T, points=n), design, T)


_BJT_PARAMS = [("Ne", float, 2e19, "emitter doping"), ("We", float, 200., "emitter depth (nm)"),
               ("Nb", float, 1e17, "base doping"), ("Wb", float, 250., "base width under the emitter (nm)"),
               ("Nc", float, 1e16, "collector doping"), ("Wc", float, 850., "collector thickness (nm)"),
               ("Nbl", float, 1e19, "buried-layer doping"), ("Wbl", float, 300., "buried-layer thickness (nm)"),
               ("vce", float, 2., "|V_CE| of the Gummel sweep and the bias point (V)"),
               ("vbe", float, 0.75, "|V_BE| of the bias point and the output sweep (V)"),
               ("sweep", str, "gummel", "gummel (base swept) | output (collector swept)"),
               ("width", float, 200., "depth of the simulated section (nm)")]


@family("npn", "vertical NPN bipolar transistor; emitter/base/collector doping and widths", _common(_BJT_PARAMS))
def fam_npn(**kw):
    """A vertical NPN in a 2-D section (the NPN BJT template, parametrised):
    n+ emitter and p+ extrinsic base side by side at the top, the intrinsic
    base under the emitter, the collector on an n+ buried layer, contacted at
    the bottom.  Gummel sweep by default (β and f_T in the I-V tab)."""
    return _bjt_family("npn", **kw)


@family("pnp", "vertical PNP bipolar transistor (as npn, voltages negative)", _common(_BJT_PARAMS))
def fam_pnp(**kw):
    """The PNP twin of `npn`."""
    return _bjt_family("pnp", **kw)


@family("resistor", "uniformly doped bar with two ohmic contacts (mobility / velocity-saturation checks)",
        _common([("mat", str, "Si", "semiconductor"), ("dtype", str, "n", "n or p"), ("N", float, 1e16, "doping"),
                 ("L", float, 1000., "length (nm)"), ("width", float, 200., "cross-section side (nm)"),
                 ("V", float, 1., "end voltage of the sweep (V)")]))
def fam_resistor(mat="Si", dtype="n", N=1e16, L=1000., width=200., V=1., T=300., points=None, name=None):
    """A uniformly doped bar along x with ohmic contacts on both ends: its
    low-field resistance is L / (q mu N A); at high fields velocity
    saturation bends the curve."""
    if mat not in MATERIALS:
        raise AgentError(f"unknown semiconductor {mat!r}")
    regs = [M.Reg(mat, 0, 0, 0, L, width, width, dtype, N, f"{dtype} ({N:.0e})")]
    cons = [M.con_full(0, 0, 0., "Left"), M.con_full(1, 0, 0., "Right")]
    n = points or 21
    t = dict(Lx=L, Ly=width, Lz=width, Nx=31, Ny=3, Nz=3, regs=regs, cons=cons, ivc=1, ivS=0., ivE=float(V), ivN=n,
             dense_x=[], dense_y=[], dense_z=[], models=M.M_DEFAULT)
    mu = mobility(mat, N, dtype, T)
    R0 = L * 1e-7 / (Q * mu * N * (width * 1e-7) ** 2)
    design = dict(mobility_cm2_Vs=mu, R_ohm=R0, Ecrit_V_cm=vsat(mat, dtype, T) / mu)
    nm = name or f"{mat} {dtype}-bar {N:.0e}, {L:g} nm"
    desc = (f"{mat} resistor (made by semiagent 'resistor'): {dtype}-type {N:.1e} cm⁻³, {L:g} × {width:g} × {width:g} nm.\n\n"
            f"Low-field mobility {mu:.4g} cm²/Vs (the core's model) → R = L/(qµNA) = {R0:.4g} Ω; velocity saturation "
            f"sets in near {design['Ecrit_V_cm'] / 1e3:.3g} kV/cm ({design['Ecrit_V_cm'] * L * 1e-7:.3g} V across the bar).\n"
            f"↔ Sweep: Right 0 → {V:g} V in {n} points.")
    return _finish(nm, t, desc, "resistor", dict(mat=mat, dtype=dtype, N=N, L=L, width=width, V=V, T=T, points=n), design, T)


def new_device(fam, **params):
    if fam not in FAMILIES:
        raise AgentError(f"unknown family {fam!r} (families: {', '.join(FAMILIES)})")
    spec = FAMILIES[fam]
    known = {k for k, *_ in spec["params"]}
    bad = [k for k in params if k not in known]
    if bad:
        raise AgentError(f"{fam}: unknown parameter(s) {', '.join(bad)} (known: {', '.join(sorted(known))})")
    kw = {k: v for k, v in params.items() if v is not None}
    return spec["fn"](**kw)


# ══════════════════════════════════════════════════════════════════════
#  RUN: bias point + sweep without the window
# ══════════════════════════════════════════════════════════════════════
PLOT_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"


def _safe(name):
    s = re.sub(r"[^\w.+-]+", "_", str(name)).strip("_")
    return s[:60] or "device"


def _group_area(cons, idx, A):
    return float(sum(A[c] for c in idx)) * 1e4          # cm^2


def bias_summary(t, s, A, ok, its, dt, vapp, flt, Vx, nwits=0):
    """Terminal table and fields of a solved bias point (pull() s)."""
    cons = t["cons"]; groups = M.con_groups(cons)
    rows = []
    for key, idx in groups:
        I = float(sum(s["I"][c] for c in idx)); F = float(sum(s["Ifl"][c] for c in idx))
        Ar = _group_area(cons, idx, A)
        gate = all(cons[c].bc == 2 for c in idx)
        rows.append(dict(terminal=key, V=float(vapp[idx[0]]) if not (flt and idx[0] in flt) else Vx,
                         V_solved=float(s["Vs"][idx[0]]) if s["Vs"][idx[0]] == s["Vs"][idx[0]] else None,
                         I_A=I, J_A_cm2=(I / Ar if Ar > 0 else None), floor_A=F, resolved=abs(I) >= F, gate=gate,
                         floating=bool(flt and idx[0] in flt)))
    Em, Ep, gm = M.cmp_peaks(s)
    Eins, Epos = s.get("Eins", (float("nan"), None))
    return dict(converged=bool(ok), gummel_iterations=int(its), newton_iterations=int(nwits), seconds=dt,
                terminals=rows, Emax_MVcm=Em,
                Emax_at_nm=Ep, Eins_MVcm=(Eins / 1e8 if Eins == Eins else None), Eins_at_nm=Epos,
                Gii_max_log10=gm, nodes=int(s.get("nodes", 0)))


def _its_text(bp):
    """'12 Newton + 30 Gummel iterations' (what solved a bias point)."""
    g, n = int(bp.get("gummel_iterations", 0) or 0), int(bp.get("newton_iterations", 0) or 0)
    if n and g:
        return f"{n} Newton + {g} Gummel iterations"
    return f"{n} Newton iterations" if n else f"{g} Gummel iterations"


def _forward_ideality(V, J, conv, T, floor=None):
    """Diode n and J0 of the forward branch of a sweep (either polarity)."""
    V = np.asarray(V, float); J = np.asarray(J, float); cv = np.asarray(conv, bool)
    best = None
    for sg in (1., -1.):
        m = cv & (sg * V > 0) & (sg * J > 0)
        if m.sum() < 3:
            continue
        fl = (np.abs(np.asarray(floor, float))[m] if floor is not None else None)
        r = M.diode_ideality(sg * V[m], np.abs(J[m]), T, floor=fl)
        if r and (best is None or r["n"] < best["n"]):
            best = dict(r, polarity=sg)
    return best


def analyse_sweep(t, d, R, info, groups, S=None):
    """The I-V tab's numbers (cmp_metrics) plus diode, BJT, output-curve and C-V extras."""
    cons = t["cons"]; T = float(info.get("T") or 300.)
    m = M.cmp_metrics(R, dict(info, groups=groups))
    V = np.asarray(R["V"], float); I = np.asarray(R["I"], float); F = np.asarray(R["F"], float)
    cv = np.asarray(R["conv"], bool); A = info.get("A") or []
    gd = dict(groups); okey = m.get("okey"); tkey = info.get("tkey")
    ex = {}
    lit = bool((t.get("light") or {}).get("on"))
    if lit and len(V) and I.ndim == 2 and tkey in gd:
        li = dict(M.LIGHT_INFO)
        L = M.SO.light_settings(t["light"])
        ex["light"] = dict(desc=M.SO.describe(L), mono=L["spectrum"] == "mono", wl_nm=float(L["wl"]),
                           P_in_W_m2=float(li.get("P_in", 0.)), area_m2=float(li.get("area", 0.)),
                           made_A_cm2=float(li.get("Jph", float("nan"))),
                           photons_per_s=float(li.get("photons", 0.)), made_per_s=float(li.get("absorbed", 0.)))
        It = I[:, gd[tkey]].sum(axis=1)
        sm = M.solar_metrics(V, It, L, (t["Lx"], t["Ly"], t["Lz"]), conv=cv)
        if sm:
            ex["solar"] = {k: float(v) for k, v in sm.items()}
        rv = cv & (np.sign(V) == np.sign(V[np.argmax(np.abs(V))]))
        if rv.any() and li.get("absorbed"):
            k = np.where(rv)[0][np.argmax(np.abs(V[rv]))]
            P = float(li.get("P_in", 0.)) * float(li.get("area", 0.)) * float(li.get("lit", 1.))
            ex["photo"] = dict(V=float(V[k]), I_A=float(abs(It[k])),
                               collection=float(abs(It[k]) / (M.QE * li["absorbed"])) if li["absorbed"] > 0 else None,
                               responsivity_A_W=float(abs(It[k]) / P) if P > 0 else None)
            if L["spectrum"] == "mono" and P > 0:
                ex["photo"]["EQE"] = float(abs(It[k]) / P * 1239.84198 / L["wl"])
    if len(V) and I.ndim == 2 and okey in gd:
        Io = I[:, gd[okey]].sum(axis=1); Fo = F[:, gd[okey]].sum(axis=1); Ar = _group_area(cons, gd[okey], A)
        carriers = [k for k, idx in groups if not all(cons[c].bc == 2 for c in idx)]
        gates = [k for k, idx in groups if all(cons[c].bc == 2 for c in idx)]
        # diode forward branch: two carrier terminals, no gate, the swept terminal observed
        if len(carriers) == 2 and not gates and tkey == okey and Ar > 0 and not lit:
            r = _forward_ideality(V, Io / Ar, cv, T, floor=Fo / Ar)
            if r:
                ex["diode"] = dict(n=r["n"], J0_A_cm2=r["J0"], fit_V=[r["V0"], r["V1"]])
            rev = cv & (V * (r["polarity"] if r else 1.) < 0)
            if rev.any():
                k = np.where(rev)[0][np.argmax(np.abs(V[rev]))]
                ex["reverse"] = dict(V=float(V[k]), J_A_cm2=float(Io[k] / Ar), resolved=bool(abs(Io[k]) >= Fo[k]))
        # BJT: Gummel plot (a non-gate terminal swept, a third carrier terminal observed) -> beta, f_T
        if len(carriers) >= 3 and tkey in gd and tkey != okey and not gates:
            Ib = I[:, gd[tkey]].sum(axis=1)
            base_isl = None
            if S is not None:
                for k in S.islands:
                    if any(c in S.islands[k]["contacts"] for c in gd[tkey]):
                        base_isl = S.islands[k]["kind"]
            npn = (base_isl == "p") if base_isl else (np.nanmean(V) > 0)
            Qb = np.asarray(R.get("Qp" if npn else "Qn"), float) if R.get("Qp" if npn else "Qn") is not None else None
            g = M.bjt_gain_ft(V, Ib, Io, Qb, cv)
            if g:
                k = int(np.nanargmax(g["beta"]))
                ex["bjt"] = dict(beta_max=float(g["beta"][k]), Ic_at_beta_max=float(g["Ic"][k]), npn=bool(npn))
                if np.isfinite(g["fT"]).any():
                    kf = int(np.nanargmax(g["fT"]))
                    ex["bjt"].update(fT_max_Hz=float(g["fT"][kf]), Ic_at_fT_max=float(g["IcT"][kf]))
                r = _forward_ideality(V, Io, cv, T)
                if r:
                    ex["bjt"]["Ic_ideality"] = r["n"]
        # output curve with something held (gate or base): Early voltage
        if tkey == okey and len(carriers) >= 3 or (tkey == okey and gates):
            e = M.early_voltage(V, Io, cv)
            if e:
                ex["output"] = dict(VA=e["VA"], go_S=e["go"], fit_V=[e["V0"], e["V1"]])
        # transfer: constant-current V_th (100 nA x W/L)
        if m.get("kind") == "transfer" and info.get("wl"):
            ok = cv & np.isfinite(Io)
            vcc = M.vth_constant_current(V[ok], np.abs(Io[ok]), 1e-7 * float(info["wl"]))
            if vcc == vcc:
                ex["Vth_cc"] = vcc
            if m.get("Ion") and m.get("Ioff"):
                ex["Ion_Ioff"] = m["Ion"] / max(m["Ioff"], 1e-300)
            Lz = t["Lz"] * 1e-3
            if m.get("Ion"):
                ex["Ion_A_per_um"] = m["Ion"] / Lz
                ex["Ioff_A_per_um"] = m.get("Ioff", float("nan")) / Lz
        # current density at the end of the sweep
        if Ar > 0 and cv.any():
            j = int(np.where(cv)[0][-1]); ex["J_end_A_cm2"] = float(Io[j] / Ar)
    # current drive / load line: snapback
    if info.get("drive") in ("current", "load line", "arc length") and len(R.get("V", [])):
        cvv = np.asarray(R["conv"], bool); Vv = np.asarray(R["V"], float); grp = M.group_of(t["cons"], info["tkey"])
        It = np.asarray(R["I"], float)[:, grp].sum(axis=1); Ft = np.abs(np.asarray(R["F"], float)[:, grp]).sum(axis=1)
        sb = M.snapback_points(Vv[cvv], It[cvv], floor=Ft[cvv])
        ex["drive"] = info["drive"]
        if sb:
            ex["snapback"] = sb
    # C-V
    capd = info.get("cap")
    if capd and R.get("K") is not None and len(R["K"]):
        curves = M.cv_curves(capd, R["K"])
        Afp = t["Lx"] * t["Lz"] * 1e-14
        ex["cv"] = {k: dict(first=float(np.asarray(v)[0]), last=float(np.asarray(v)[-1]), max=float(np.nanmax(v)),
                            min=float(np.nanmin(v)), per_cm2_max=float(np.nanmax(v)) / Afp if Afp else None)
                    for k, v in curves.items()}
    m["extras"] = ex
    return m


def run_device(spec, out=None, sweep=True, point=True, amr=False, threads=None, cap=None, plot=True, log=None, cap_f=None,
               selfheat=None):
    """Solve a device the way the GUI's Run and Sweep buttons do, without a
    window, and write into `out`: device.json (as run), results.npz (File ->
    Open results), sweep.csv, params.json, iv.png, summary.txt.  Returns the
    params dict."""
    log = log or (lambda *a: None)
    d, src = load_device(spec)
    t, solver, models, T, graded = unpack(d)
    name = d.get("name") or "device"
    out = out or (_safe(name) + "_run")
    os.makedirs(out, exist_ok=True)
    if threads:
        M.api_threads(int(threads))
    cons = t["cons"]; nc = len(cons); groups = M.con_groups(cons)
    sw = d.get("sweep") or {}
    fkey = sw.get("flt"); flt = M.group_of(cons, fkey) if fkey not in (None, "", "(none)") else []
    vapp = [float(c.V) for c in cons]
    S = None
    try:
        S = Structure(d)
    except Exception:
        S = None
    tic = time.time()
    M.api_unstop()
    log(f"setting up {name} ...")
    M.setup_device(t, solver=solver, models=models, T=T, graded=graded)
    A = [M.api_conA(c) for c in range(nc)]
    P = dict(device=name, source=src, family=(d.get("agent") or {}).get("family"), program=M.VERSION,
             toolkit=AGENT_VERSION, models=models_text(models), temperature_K=T, mesh=t.get("mesh", "rect"),
             solver=M.dc_method(solver), created=time.strftime("%Y-%m-%d %H:%M:%S"), out=os.path.abspath(out))
    states = []
    sh = M.selfheat_settings(d.get("solver"))
    if selfheat is not None:                          # --selfheat SINKS on the command line
        sh.update(on=True, sinks=M.parse_sinks(selfheat))
    if sh["on"] and not sh["sinks"]:
        raise AgentError("self-heating is on but no contact is a heat sink: --selfheat 'Drain=0' (contact = R_th K cm^2/W)")
    if sh["on"]:
        _lab = {c.label for c in cons} | {c.net for c in cons if getattr(c, "net", "")}
        _bad = [k for k in sh["sinks"] if k not in _lab]
        if _bad:
            raise AgentError(f"heat sink(s) {', '.join(_bad)} are not contacts of this device ({', '.join(sorted(_lab))})")
    if sh["on"] and (amr or t.get("mesh") == "tri"):
        raise AgentError("self-heating works on the rectangular mesh without adaptive refinement (phase 1)")
    shi = None
    if point:
        t0 = time.time(); M.api3_reset_iters() if hasattr(M, "api3_reset_iters") else None
        it0 = M.api_stat(3); nw0 = M.api_stat(4)
        if amr and t.get("mesh") != "tri":
            ok, Vx, info_a = M.amr_run(t, cons, flt, None, vapp, solver, models, T, graded, passes=3)
            if info_a:
                d.setdefault("mesh", {})["amr"] = {k: [float(x) for x in v] for k, v in (t.get("amr") or {}).items()}
                A = [M.api_conA(c) for c in range(nc)]
            P["amr"] = [dict(lines=a, nodes=b, converged=bool(c)) for a, b, c in info_a]
        elif sh["on"]:
            ok, Vx, shi = M.selfheat_point(t, solver, models, T if sh["Tamb"] is None else sh["Tamb"], graded, cons, flt,
                                           vapp, sh["sinks"], feedback=sh["feedback"], log=log)
        else:
            ok, Vx = M.run_point(cons, flt, None, vapp)
        s = M.pull()
        bp = bias_summary(t, s, A, ok, M.api_stat(3) - it0 if it0 >= 0 else M.api_stat(3), time.time() - t0, vapp, flt, Vx,
                          M.api_stat(4) - nw0 if nw0 >= 0 else 0)
        if shi:
            bp["self_heating"] = {k: (float(v) if isinstance(v, (int, float, np.floating)) and not isinstance(v, bool) else v)
                                  for k, v in shi.items()
                                  if k in ("P_VI", "P_joule", "P_rec", "P_out", "Tmax", "T_dev", "Tamb", "Rth", "its",
                                           "runaway", "runaway_why", "gain", "P_iso", "sink_Rth", "sinks", "feedback",
                                           "ok", "why")}
            for k in ("gain", "P_iso"):                 # (NaN: not estimated - null in params.json)
                v = bp["self_heating"].get(k)
                if isinstance(v, float) and v != v:
                    bp["self_heating"][k] = None
            log(M.selfheat_text(shi))
            if sweep and sw.get("tgt"):                  # sweeps stay isothermal (phase 1): back to the set temperature
                M.setup_device(t, solver=solver, models=models, T=T, graded=graded)
                M.run_point(cons, flt, None, vapp)
        P["bias_point"] = bp
        log(f"bias point: {'converged' if ok else 'NOT converged'} in {bp['seconds']:.1f} s")
        st = M.get_state()
        if st is not None:
            states.append(dict(name="bias point", label="the device's own bias (Run)", Vs=list(s["Vs"]), conv=bool(ok),
                               vapp=vapp, flt=list(flt), Vx=Vx, state=st))
    sweeps = []
    if sweep and sw.get("tgt"):
        tkey = sw["tgt"]; tgt = M.group_of(cons, tkey)
        if not tgt:
            raise AgentError(f"the sweep terminal '{tkey}' is not a contact or net of this device")
        Vs, Ve, Np = float(sw.get("Vs", 0.)), float(sw.get("Ve", 1.)), max(1, min(2000, int(sw.get("N", 11))))
        capd = None
        if (cap if cap is not None else sw.get("cap")) and not flt:
            roles = M.cap_roles(groups, [c.bc for c in cons], tkey)
            if roles:
                capd = dict(groups=roles["groups"], ref=roles["ref"], kind=roles["kind"])
                try:
                    cf = float(cap_f if cap_f is not None else (sw.get("capf") or 0.))
                except (TypeError, ValueError):
                    cf = 0.
                if cf > 0:
                    capd["f"] = cf            # a high-frequency C-V: small-signal AC at cf Hz at every point
        keep = dict(first=None, last=None, peaks=[])
        want = set(np.unique(np.round(np.linspace(0, Np - 1, min(25, Np))).astype(int)).tolist())

        def on_point(k, rec):
            if not rec["conv"]:
                return
            va = list(vapp)
            for c in tgt:
                va[c] = float(rec["V"])
            snap = None
            if keep["first"] is None or k in want or True:
                s_ = M.pull() if (k in want or keep["first"] is None) else None
                if s_ is not None:
                    Em, Ep, gm = M.cmp_peaks(s_)
                    keep["peaks"].append((float(rec["V"]), Em, Ep, gm))
                    snap = dict(Vs=list(s_["Vs"]), conv=True, vapp=va, flt=list(flt), Vx=rec.get("Vf"),
                                state=M.get_state(), V=float(rec["V"]))
            if snap is None:
                snap = dict(Vs=[M.api_Vsol(c) for c in range(nc)], conv=True, vapp=va, flt=list(flt),
                            Vx=rec.get("Vf"), state=M.get_state(), V=float(rec["V"]))
            if keep["first"] is None:
                keep["first"] = snap
            keep["last"] = snap
        t0 = time.time()
        drive = sw.get("drive") or "voltage"
        if drive == "current":
            I0, I1 = float(sw.get("I0", 1e-12)), float(sw.get("I1", 1e-5))
            log(f"sweep {tkey}: current {I0:g} → {I1:g} A per cell, {Np} points ...")
            R = M.run_sweep_circuit(cons, tgt, "I", I0, I1, Np, on_point=on_point, vapp=vapp,
                                    vmax=max(abs(Vs), abs(Ve)) or None, v0=Vs)
        elif drive == "load line":
            Rl = float(sw.get("R", 1e6))
            log(f"sweep {tkey}: load line {Vs:g} → {Ve:g} V behind {Rl:g} Ω per cell, {Np} points ...")
            R = M.run_sweep_circuit(cons, tgt, "R", Vs, Ve, Np, Rload=Rl, on_point=on_point, vapp=vapp, v0=Vs)
        elif drive == "arc length":
            I1 = float(sw.get("I1", 1e-5))
            log(f"sweep {tkey}: arc length {Vs:g} → {Ve:g} V, up to {I1:g} A per cell ...")
            R = M.run_sweep_arclength(cons, tgt, Vs, Ve, I1, Np, on_point=on_point, vapp=vapp)
        else:
            log(f"sweep {tkey}: {Vs:g} → {Ve:g} V, {Np} points"
                f"{(' with C-V' + (' at ' + M.fmt_si(capd['f'], 'Hz') if capd.get('f') else '')) if capd else ''} ...")
            R = M.run_sweep(cons, tgt, Vs, Ve, Np, flt, None, on_point=on_point, vapp=vapp, refine=True,
                            max_fail=2 if models & (M.M_II | M.M_BTB) else 0, cap=capd)
        dt = time.time() - t0
        A = [M.api_conA(c) for c in range(nc)]
        info = dict(tkey=tkey, fkey=fkey if flt else None, okey=sw.get("out") or "auto", bv=float(sw.get("bv", 0.) or 0.),
                    wl=t.get("wl"), models=models, tname=name, labels=[c.label for c in cons], bcs=[c.bc for c in cons],
                    vapp=vapp, Vs=Vs, Ve=Ve, T=T, cap=capd, L=[t["Lx"], t["Ly"], t["Lz"]], power=d.get("power") or {}, A=A,
                    drive=drive, Rload=float(sw.get("R", 1e6)) if drive == "load line" else None)
        met = analyse_sweep(t, d, R, info, groups, S)
        cvf = np.asarray(R["conv"], bool)
        fails = [float(v) for v, c in zip(R["V"], cvf) if not c]
        P["sweep"] = dict(terminal=tkey, drive=drive, Vs=Vs, Ve=Ve, points=int(len(R["V"])), converged=int(cvf.sum()),
                          failed_at_V=fails, stopped_early_at=(None if R.get("stop_fail") != R.get("stop_fail") else
                                                               float(R["stop_fail"])), seconds=dt,
                          peak_field=[dict(V=v, Emax_MVcm=e, at_nm=p, Gii_log10=g) for v, e, p, g in keep["peaks"]])
        P["metrics"] = M._jsonable(met)
        sweeps.append(dict(name=f"{tkey} sweep", R=R, info=info))
        for key, lab in (("first", "first converged point"), ("last", "last converged point")):
            sn = keep[key]
            if sn is not None and sn.get("state") is not None:
                states.append(dict(name=key, label=f"{lab}, {tkey} = {sn['V']:g} V",
                                   **{k: v for k, v in sn.items() if k != "V"}))
        log(f"sweep: {int(cvf.sum())}/{len(R['V'])} converged in {dt:.1f} s")
        _write_csv(os.path.join(out, "sweep.csv"), t, R, groups, A, flt, capd)
        if plot:
            try:
                plot_sweep(os.path.join(out, "iv.png"), t, R, info, groups, met, name)
            except Exception as e:
                P["plot_error"] = str(e)
    P["seconds"] = time.time() - tic
    save_device(d, os.path.join(out, "device.json"))
    if states:
        M.save_results(os.path.join(out, "results.npz"), M._jsonable(d), states, sweeps,
                       extra=dict(tool="semiagent", current=0, params={k: v for k, v in P.items() if k != "sweep"}),
                       note=name)
    files = [f for f in ("device.json", "results.npz", "sweep.csv", "iv.png") if os.path.exists(os.path.join(out, f))]
    P["files"] = files + ["params.json", "summary.txt"]
    with open(os.path.join(out, "params.json"), "w", encoding="utf-8") as f:
        json.dump(M._jsonable(P), f, indent=1, ensure_ascii=False)
    with open(os.path.join(out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(run_text(P))
    return P


def _write_csv(path, t, R, groups, A, flt, capd):
    cons = t["cons"]
    V = np.asarray(R["V"], float); I = np.asarray(R["I"], float); F = np.asarray(R["F"], float)
    cols = [("V_swept (V)", V)]
    for key, idx in groups:
        Ar = _group_area(cons, idx, A)
        Ig = I[:, idx].sum(axis=1) if I.ndim == 2 else np.zeros(len(V))
        cols.append((f"I {key} (A)", Ig))
        if Ar > 0:
            cols.append((f"J {key} (A/cm2)", Ig / Ar))
        cols.append((f"floor {key} (A)", F[:, idx].sum(axis=1) if F.ndim == 2 else np.zeros(len(V))))
    if flt:
        cols.append(("V floating (V)", np.asarray(R.get("Vf"), float)))
    cols.append(("converged", np.asarray(R["conv"], bool).astype(int)))
    for k in ("Qn", "Qp"):
        if R.get(k) is not None and len(R[k]) == len(V):
            cols.append((f"{k} (C)", np.asarray(R[k], float)))
    if capd and R.get("K") is not None and len(R["K"]):
        for k, v in M.cv_curves(capd, R["K"]).items():
            cols.append((f"{k} (F)", np.asarray(v, float)))
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(f'"{c}"' for c, _ in cols) + "\n")
        for i in range(len(V)):
            f.write(",".join(f"{float(a[i]):.9g}" for _, a in cols) + "\n")


def plot_sweep(path, t, R, info, groups, met, title):
    """I-V figure: linear and semi-log panels of the observed terminal (and
    the other carrier terminals in the semi-log one), plus C-V or BJT gain
    when the sweep has them.  One y-axis per panel."""
    gd = dict(groups)
    V = np.asarray(R["V"], float); I = np.asarray(R["I"], float); F = np.asarray(R["F"], float)
    cv = np.asarray(R["conv"], bool)
    okey = met.get("okey") or info["tkey"]
    ex = met.get("extras") or {}
    capd = info.get("cap")
    Io_ = I[:, gd[okey]].sum(axis=1) if (I.ndim == 2 and okey in gd) else np.zeros(len(V))
    Fo_ = F[:, gd[okey]].sum(axis=1) if (F.ndim == 2 and okey in gd) else np.zeros(len(V))
    resolved = bool((cv & (np.abs(Io_) >= Fo_) & (np.abs(Io_) > 0)).any())
    has_cv = bool(capd and R.get("K") is not None and len(R["K"]))
    panels = ["lin", "log"] if (resolved or not has_cv) else []
    if has_cv:
        panels.append("cv")
    if "bjt" in ex:
        panels.append("beta")
    import matplotlib
    with matplotlib.style.context("default"):
        _plot_panels(path, t, R, info, groups, met, title, panels, V, I, F, cv, okey, capd)


def _plot_panels(path, t, R, info, groups, met, title, panels, V, I, F, cv, okey, capd):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    cons = t["cons"]; gd = dict(groups)
    fig = Figure(figsize=(4.3 * len(panels), 3.9), dpi=110)
    FigureCanvasAgg(fig)
    fig.patch.set_facecolor("white")

    def style(ax, xl, yl):
        ax.set_facecolor("white")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=8)
        ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.set_xlabel(xl, color=INK, fontsize=9); ax.set_ylabel(yl, color=INK, fontsize=9)
    xl = f"V({info['tkey']}) (V)"
    Io = I[:, gd[okey]].sum(axis=1) if (I.ndim == 2 and okey in gd) else np.zeros(len(V))
    for k, kind in enumerate(panels):
        ax = fig.add_subplot(1, len(panels), k + 1)
        if kind == "lin":
            style(ax, xl, f"I({okey}) (A per cell)")
            ax.plot(V[cv], Io[cv], color=PLOT_COLORS[0], lw=2, marker="o", ms=3)
            if (~cv).any():                # a failed point has no current: mark its voltage on the axis
                ax.plot(V[~cv], np.full(int((~cv).sum()), 0.03), ls="none", marker="x", color=PLOT_COLORS[7], ms=6,
                        transform=ax.get_xaxis_transform(), clip_on=False, label="not converged")
                ax.legend(fontsize=7, frameon=False, labelcolor=INK)
            ax.set_title(f"{okey} current", color=INK, fontsize=10, loc="left")
        elif kind == "log":
            style(ax, xl, "|I| (A per cell)")
            n = 0; below = []
            for key, idx in groups:
                if all(cons[c].bc == 2 for c in idx) and key != okey:
                    continue
                Ig = np.abs(I[:, idx].sum(axis=1))
                Fg = F[:, idx].sum(axis=1) if F.ndim == 2 else np.zeros(len(V))
                good = cv & (Ig > 0)
                res = good & (Ig >= Fg)            # above the resolution floor
                if not res.any():
                    below.append(key)
                    continue
                col = PLOT_COLORS[n % len(PLOT_COLORS)]
                y = np.where(res, Ig, np.maximum(Fg, 1e-300))     # noise below the floor is drawn on the floor
                ax.semilogy(V[good], y[good], color=col, lw=2 if key == okey else 1.2,
                            ls="-" if key == okey else ("--", ":", "-.")[n % 3], label=key)
                if key == okey and (good & ~res).any():
                    ax.semilogy(V[good & ~res], y[good & ~res], ls="none", marker="o", ms=3.5, mfc="white", mec=col,
                                label="below the floor (noise)")
                n += 1
            Fo = F[:, gd[okey]].sum(axis=1) if okey in gd else None
            if Fo is not None and (Fo > 0).any():
                ax.semilogy(V, np.maximum(Fo, 1e-300), color=INK2, lw=0.8, ls=":", label="resolution floor")
            if below:                      # terminals with no current above the floor: named in the legend
                ax.plot([], [], ls="none", label=f"{', '.join(below)}: below the floor")
            ax.legend(fontsize=7, frameon=False, labelcolor=INK)
            ax.set_title("all terminals (log)", color=INK, fontsize=10, loc="left")
        elif kind == "cv":
            style(ax, xl, "C (F per cell)")
            for n, (key, v) in enumerate(M.cv_curves(capd, R["K"]).items()):
                if key in ("C_gs", "C_ds"):
                    continue
                ax.plot(V[:len(v)], v, color=PLOT_COLORS[n], lw=2, label=key)
            ax.legend(fontsize=7, frameon=False, labelcolor=INK)
            ax.set_title(f"C-V at {M.fmt_si(capd['f'], 'Hz')} (small-signal AC)" if capd.get("f") else "quasi-static C-V",
                         color=INK, fontsize=10, loc="left")
        elif kind == "beta":
            style(ax, "I_C (A per cell)", "β = I_C / I_B")
            Ib = I[:, gd[info["tkey"]]].sum(axis=1)
            ok = cv & (np.abs(Ib) > 0) & (np.abs(Io) > 0)
            ax.semilogx(np.abs(Io[ok]), np.abs(Io[ok] / Ib[ok]), color=PLOT_COLORS[0], lw=2, marker="o", ms=3)
            ax.set_title("current gain", color=INK, fontsize=10, loc="left")
    fig.suptitle(title, color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path, facecolor="white")


def run_text(P):
    out = [f"Run of {P['device']} ({P.get('source')}) - SemiSim 3D {P['program']}, toolkit {P['toolkit']}",
           f"models: {P['models']}, T = {P['temperature_K']:g} K, solver {P.get('solver', 'auto')}, folder {P['out']}"]
    bp = P.get("bias_point")
    if bp:
        out.append(f"\nBias point: {'converged' if bp['converged'] else 'NOT CONVERGED'} in {bp['seconds']:.1f} s "
                   f"({_its_text(bp)}, {bp['nodes']:,} nodes)")
        for r in bp["terminals"]:
            j = f", J = {r['J_A_cm2']:.4g} A/cm²" if r["J_A_cm2"] is not None else ""
            fl = "" if r["resolved"] else "  (below the resolution floor)"
            out.append(f"  {r['terminal']:<22} V = {r['V'] if r['V'] is not None else float('nan'):+.4g} V   "
                       f"I = {r['I_A']:+.4e} A{j}{fl}")
        out.append(f"  peak field {bp['Emax_MVcm']:.3g} MV/cm at {[round(v, 1) for v in bp['Emax_at_nm']]} nm"
                   + (f"; oxide {bp['Eins_MVcm']:.3g} MV/cm" if bp.get("Eins_MVcm") else ""))
        sh = bp.get("self_heating")
        if sh and sh.get("Tmax") is None:
            out.append(f"  self-heating: no heat map ({sh.get('why') or 'no solution'})")
        elif sh:
            g, P0 = sh.get("gain"), sh.get("P_iso")
            out.append(f"  self-heating: P = {sh['P_VI']:.4g} W"
                       + (f" ({(sh['P_VI'] / P0 - 1) * 100:+.1f} % against {P0:.4g} W isothermal)"
                          if P0 and P0 == P0 and sh.get("its", 0) > 1 else "")
                       + f", T_max = {sh['Tmax']:.2f} K, device T = {sh['T_dev']:.2f} K "
                       f"(ambient {sh['Tamb']:.1f} K), R_th = {sh['Rth']:.4g} K/W per cell, sinks {', '.join(sh['sinks'])}"
                       + (f", thermal loop gain {g:+.2f}" if g is not None and g == g else "")
                       + (" - THERMAL RUNAWAY: " + (sh.get("runaway_why") or "") if sh.get("runaway") else "")
                       + ("" if sh.get("ok", True) else f" - NOT CONVERGED ({sh.get('why') or 'the heat equation'})"))
    swp = P.get("sweep")
    if swp:
        out.append(f"\nSweep {swp['terminal']} {swp['Vs']:g} → {swp['Ve']:g} V: {swp['converged']}/{swp['points']} "
                   f"converged in {swp['seconds']:.1f} s" + (f"; failed at {', '.join(f'{v:g}' for v in swp['failed_at_V'][:8])} V"
                                                            if swp['failed_at_V'] else ""))
        m = P.get("metrics") or {}
        keys = [("kind", "", ""), ("okey", "observed", ""), ("Vth", "V_th", "V"), ("SS", "SS", "mV/dec"),
                ("Ion", "I_on", "A"), ("Ioff", "I_off", "A"), ("BV", "BV", "V"), ("BV_how", "BV from", ""),
                ("BV_above", "no breakdown up to", "V"), ("BV_stall", "solver stalls at", "V"),
                ("Ron", "R_on", "Ω/cell"), ("Ronsp", "R_on,sp", "mΩ·cm²"), ("Vlast", "last converged V", "V"),
                ("Jlast", "J there", "A/cm²"), ("Emax", "E_max (last point)", "MV/cm")]
        for k, lab, u in keys:
            if k in m and m[k] is not None:
                v = m[k]
                out.append(f"  {lab or k:<22} {v:.4g} {u}" if isinstance(v, (int, float)) else f"  {lab or k:<22} {v}")
        for k, v in (m.get("extras") or {}).items():
            out.append(f"  {k:<22} {json.dumps(M._jsonable(v), ensure_ascii=False)[:200]}")
    out.append(f"\nFiles: {', '.join(P.get('files', []))}  ({P['seconds']:.1f} s in all)")
    return "\n".join(out) + "\n"


# ══════════════════════════════════════════════════════════════════════
#  ASSESS: results against theory, physical limits and typical values
# ══════════════════════════════════════════════════════════════════════
RICHARDSON = {"Si": (112., 32.), "Ge": (143., 41.), "GaAs": (8.16, 74.4), "InP": (9.6, 72.), "4H-SiC": (146., 96.),
              "GaN": (26.4, 96.), "AlGaAs": (10.8, 66.), "AlGaN": (30., 96.)}       # A/cm^2K^2 (mat_init rich_n/p)


def unipolar_limit(mat, BV, T=300.):
    """Specific on-resistance (mΩ·cm²) of the ideal 1-D drift region (non-punch-through, n-type) that blocks BV:
    the doping whose ionisation-integral BV is BV and its depletion width at breakdown."""
    if not has_ionisation(mat):
        return None
    lo, hi = 1e12, 1e19
    for _ in range(28):
        mid = math.sqrt(lo * hi)
        b = _bv_long(mat, 1e19, mid, T)
        if b and b["BV"] > BV:
            lo = mid
        else:
            hi = mid
    N = math.sqrt(lo * hi); b = _bv_long(mat, 1e19, N, T)
    if not b:
        return None
    W = b["xn"] * 1e-7
    return dict(N=N, W_um=W * 1e4, Ron_mOhm_cm2=W / (Q * mobility(mat, N, "n", T) * N) * 1e3)


def _j0_theory(mat, Na, Nd, Wp_n, Wn_n, T, models):
    """Shockley saturation current density (A/cm^2) of a p-n junction with
    neutral widths Wp_n, Wn_n (nm) and ohmic contacts behind them (short or
    long diode, coth form), with the core's mobility, lifetimes and band-gap
    narrowing."""
    VT = KQ * T; n_i = ni(mat, T); tau_on = bool(models & M.M_TAU); bg = bool(models & M.M_BGN)
    out = 0.
    for N, W, car in ((Na, Wp_n, "n"), (Nd, Wn_n, "p")):           # minority electrons in p, holes in n
        D = VT * mobility(mat, N, car, T)
        tau = lifetime(mat, car, N, tau_on)
        L = math.sqrt(D * tau) * 1e7                                  # nm
        nie2 = n_i ** 2 * (math.exp(bgn(mat, N) / VT) if bg else 1.)
        x = max(W, 1.) / L
        coth = 1. / math.tanh(x) if x < 30 else 1.
        out += Q * nie2 * D / (N * L * 1e-7) * coth
    return out


def _load_run(spec):
    """(params, device dict, results or None) of a run folder, a results file or a params.json."""
    if os.path.isdir(spec):
        pp = os.path.join(spec, "params.json")
        if not os.path.isfile(pp):
            raise AgentError(f"{spec}: no params.json - run it with semiagent.py run first")
        with open(pp, encoding="utf-8") as f:
            P = json.load(f)
        d, _ = load_device(os.path.join(spec, "device.json"))
        return P, d, spec
    if spec.lower().endswith(".npz"):
        res = M.read_results(spec); d = res["device"]
        t, solver, models, T, graded = unpack(d)
        P = dict(device=d.get("name"), source=spec, models=models_text(models), temperature_K=T)
        ex = res.get("extra") or {}
        if ex.get("tool") == "semiagent":
            P.update(ex.get("params") or {})
        if ex.get("tool") == "transient":
            s = M.tr_settings(ex.get("s")); tl = _drift_lifetime(d, t, models)
            P.update(kind="transient", die_cells=ex.get("m", 1.),
                     transient=dict(settings=s, text=M.tr_source_text(s), t_end=ex.get("t_end") or M.tr_end_time(s),
                                    metrics=ex.get("metrics") or {}, stats=ex.get("stats") or {},
                                    path=("coupled Newton" if (ex.get("stats") or {}).get("newton",
                                          bool(M.tr_newton_fits(t["Nx"], t["Ny"], t["Nz"], bool(t.get("prism")),
                                                                M.dc_method(solver))))
                                          else "Gummel loop"),
                                    lifetime=None if tl is None else dict(tau_n=tl[0], tau_p=tl[1], region=tl[2],
                                                                          material=tl[3], doping=tl[4])))
            return P, d, None
        if res["sweeps"]:
            sw = res["sweeps"][0]; info = dict(sw["info"]); cons = t["cons"]
            info.setdefault("A", [0.] * len(cons))
            R = sw["R"]
            met = analyse_sweep(t, d, R, info, M.con_groups(cons), Structure(d))
            cvf = np.asarray(R["conv"], bool)
            P["sweep"] = dict(terminal=info.get("tkey"), Vs=float(np.min(R["V"])) if len(R["V"]) else 0.,
                              Ve=float(np.max(R["V"])) if len(R["V"]) else 0., points=int(len(R["V"])),
                              converged=int(cvf.sum()), failed_at_V=[float(v) for v, c in zip(R["V"], cvf) if not c],
                              stopped_early_at=None)
            P["metrics"] = M._jsonable(met)
        return P, d, None
    raise AgentError(f"{spec}: give a run folder (semiagent.py run) or a results file (.npz)")


def assess(spec):
    """Judge a run: convergence, resolution, the numbers against closed-form
    theory for this very device, physical limits, typical values of real
    devices.  Returns a Report."""
    P, d, folder = _load_run(spec)
    t, solver, models, T, graded = unpack(d)
    R = Report(f"Assessment: {P.get('device')}", "assess")
    R.facts.update(device=P.get("device"), temperature_K=T, models=models_text(models))
    if P.get("transient"):
        _assess_transient(R, P, d, t, models)
        cs = (P["transient"].get("settings") or {}).get("circ") or {}
        R.add("info", "next.reality", "These are simulations checked against textbook theory, not measurements: the "
              "models' parameters are literature values (docs/SOURCES.md); the run is isothermal (no self-heating) "
              + ("and the netlist's other elements are ideal (linear R, L, C; compact diodes; no parasitics that the "
                 "netlist does not list)." if cs.get("kind") == "net" else
                 "and the circuit is one source with a series R and L"
                 + (" and a load capacitor." if float(cs.get("C", 0.) or 0.) > 0 else ".")))
        return R
    VT = KQ * T
    chk = check_device(d)
    jfacts = chk.facts.get("junctions") or []; gfacts = chk.facts.get("gates") or []
    # ---- convergence and resolution -------------------------------------------
    bp = P.get("bias_point")
    if bp:
        if bp["converged"]:
            R.add("ok", "run.bias", f"Bias point converged ({_its_text(bp)}, {bp['seconds']:.1f} s).")
        else:
            R.add("error", "run.bias", "The bias point did NOT converge: its fields and currents are those of the last "
                  "converged state, not of the bias asked for.", "semiagent.py diagnose <device> finds out why.")
    swp = P.get("sweep"); m = P.get("metrics") or {}; ex = m.get("extras") or {}
    if swp:
        n, c = swp["points"], swp["converged"]
        if c == n:
            R.add("ok", "run.sweep", f"All {n} sweep points converged ({swp.get('seconds', 0):.1f} s).")
        elif m.get("BV") and c >= n - 3:
            R.add("info", "run.sweep", f"{n - c} sweep point(s) failed - at breakdown, as expected with impact ionisation "
                  f"({', '.join(f'{v:g}' for v in swp['failed_at_V'][:4])} V).")
        else:
            R.add("warn", "run.sweep", f"{n - c} of {n} sweep points did not converge (at "
                  f"{', '.join(f'{v:g}' for v in swp['failed_at_V'][:8])} V): the curve has gaps there.",
                  "semiagent.py diagnose <device> --sweep, or smaller steps around those voltages.")
    # ---- device-class physics --------------------------------------------------------
    semis = sorted(set(r.mat for r in t["regs"] if is_semi(r.mat)))
    mat = semis[0] if semis else "Si"
    sb = ex.get("snapback")
    if sb:
        R.add("info", "sweep.snapback", f"Snapback ({ex.get('drive', 'current')} drive): the voltage triggers at "
              f"{sb['Vt1']:.4g} V ({sb['It1']:.3g} A per cell) and falls back to a holding voltage of {sb['Vh']:.4g} V "
              f"({sb['Ih']:.3g} A per cell) - avalanche carriers turn on a bipolar path (or a thyristor latches): "
              "a voltage-driven sweep jumps over this branch.")
    elif ex.get("drive") in ("current", "arc length"):
        R.add("info", "sweep.no_snapback", f"{str(ex.get('drive')).capitalize()}: the voltage rises with the current "
              "over the whole traced range (no snapback there).")
    lx = ex.get("light")
    if lx:
        sol = ex.get("solar"); ph = ex.get("photo")
        made = lx.get("made_A_cm2") or 0.
        if ph and lx.get("mono"):
            R.add("info", "light.photo", f"Under {lx['desc']}: {ph['I_A']:.4g} A at {ph['V']:.3g} V"
                  + (f", responsivity {ph['responsivity_A_W']:.3f} A/W" if ph.get("responsivity_A_W") else "")
                  + (f", external quantum efficiency {ph['EQE'] * 100:.1f} % (the ideal: {1239.84 / lx['wl_nm']:.3f} A/W "
                     "at 100 %)" if "EQE" in ph else "") + ".")
        if sol and "Voc" in sol:
            R.add("info", "light.solar", f"{'Under ' + lx['desc'] if not lx.get('mono') else 'Photovoltaic mode'}: "
                  f"J_sc {sol['Jsc'] * 1e3:.4g} mA/cm², V_oc {sol['Voc']:.4f} V, FF {sol['FF'] * 100:.1f} %, efficiency "
                  f"{sol['eta'] * 100:.2f} % (P_max {sol['Pmax'] / sol['area'] / 10:.4g} mW/cm² at {sol['Vmp']:.3f} V).")
            v = sol["Voc"] / VT
            if v > 3:
                ff0 = (v - math.log(v + 0.72)) / (v + 1.)
                lvl = "ok" if sol["FF"] >= 0.95 * ff0 else ("info" if sol["FF"] >= 0.85 * ff0 else "warn")
                R.add(lvl, "light.ff", f"Fill factor {sol['FF'] * 100:.1f} % against {ff0 * 100:.1f} % for an ideal diode "
                      "(n = 1) with this V_oc (Green's closed form)" + ("." if lvl == "ok" else
                      ": series resistance, recombination in the depletion layer (n > 1) or a shunt pull it down."))
        elif sol and not lx.get("mono"):
            R.add("info", "light.solar", f"Under {lx['desc']}: J_sc {sol['Jsc'] * 1e3:.4g} mA/cm²; V_oc lies beyond the "
                  f"sweep (> {sol.get('Voc_above', 0.):.3g} V).", "Extend the sweep for V_oc, FF and the efficiency.")
        cur = (sol["Jsc"] if sol else None) if not (ph and lx.get("mono")) else \
            (ph["I_A"] / (lx["area_m2"] * 1e4) if lx.get("area_m2") else None)
        if cur and made > 0:
            coll = cur / made
            lvl = "ok" if coll >= 0.9 else ("info" if coll >= 0.7 else "warn")
            R.add(lvl, "light.collection", f"The contacts collect {coll * 100:.1f} % of the pairs the light makes "
                  f"(q × pairs made = {made * 1e3:.4g} mA/cm² per lit-face area)" + ("." if coll >= 0.9 else
                  ": the rest recombines - a short lifetime, an ohmic contact on the lit surface or a thick, heavily "
                  "doped layer in front takes them."))
        if sol and "Voc" in sol and not lx.get("mono") and mat == "Si":
            R.add("info", "light.limits", "For scale: a silicon cell's Auger-limited efficiency is 29.4 % (Richter, "
                  "Hermle & Glunz 2013); the best laboratory cells are near 27 %, with light trapping that this "
                  "model leaves out (one pass of Beer-Lambert absorption).")
    dio = ex.get("diode")
    if dio:
        nval = dio["n"]
        if nval < 0.97:
            R.add("error", "physics.ideality", f"Ideality factor n = {nval:.3f} is below 1: not physical for a p-n "
                  "junction or a Schottky barrier (diffusion gives n = 1 exactly) - the fit window sits on numerical "
                  "noise, or the temperature in the analysis is wrong.")
        elif nval <= 1.10:
            R.add("ok", "physics.ideality", f"Ideality factor n = {nval:.3f} over {dio['fit_V'][0]:.3g}-{dio['fit_V'][1]:.3g} V: "
                  "diffusion current (ideal Shockley behaviour; n = 1.0-1.1 is what clean Si diodes show at moderate "
                  "current - Sze & Ng ch. 2).")
        elif nval <= 2.1:
            R.add("info", "physics.ideality", f"Ideality factor n = {nval:.3f}: recombination in the depletion layer "
                  "(n → 2) or high injection contributes over the fitted window - normal for short lifetimes or low "
                  "currents (real Si diodes: 1-2).")
        else:
            R.add("warn", "physics.ideality", f"Ideality factor n = {nval:.3f} > 2: series resistance, high injection or "
                  "tunnelling dominate the fit window, or the junction is not a simple p-n diode.",
                  "Sweep in smaller steps at lower forward voltage.")
        # J0 against Shockley (p-n) or thermionic emission (Schottky)
        sch = [c for c in t["cons"] if c.bc == 1]
        if sch:
            c = sch[0]; metal = getattr(c, "metal", "") or None
            semi = M.contact_semiconductor(c, t["regs"], (t["Lx"], t["Ly"], t["Lz"])) or mat
            S_ = Structure(d)
            mk = S_.contact_nodes(c) & S_.semi
            ntype = float(np.median(S_.net[mk])) > 0 if mk.any() else True
            Ast = RICHARDSON.get(semi, (112., 32.))[0 if ntype else 1]
            phi_eff = VT * math.log(Ast * T * T / dio["J0_A_cm2"])
            if metal in M.METALS:
                phiB = M.schottky_barrier(metal, semi)[0]
                if not ntype:
                    phiB = Eg(semi, T) - phiB
                dphi = phiB - phi_eff
                lvl = "ok" if -0.02 <= dphi <= 0.12 else ("info" if abs(dphi) <= 0.25 else "warn")
                R.add(lvl, "physics.barrier", f"Effective barrier from J₀: φB,eff = kT ln(A**T²/J₀) = {phi_eff:.3f} eV "
                      f"against the metal's {phiB:.3f} eV ({metal} on {'n' if ntype else 'p'}-{semi}): {dphi * 1e3:+.0f} meV "
                      "lower - image-force lowering takes 20-80 meV; much more means tunnelling (heavy doping) or a "
                      "leaky edge.")
        elif jfacts:
            S_ = Structure(d)
            jp = S_.junction_pairs[0]
            prof = line_profile(t, jp["axis"], jp["points"][jp["axis"]], T)
            js = prof.junctions()
            if js:
                pos = jp["points"][jp["axis"]][jp["axis"]] * 1e-7
                j = min(js, key=lambda k: abs(prof.s[k] - pos))
                r0 = prof.at_bias(j, 0., T)
                # neutral widths up to the line ends (contacts) and the dopings next to the junction
                pl = r0["ptype_left"]
                sj = r0["sj"]
                left = prof.s[prof.s < sj]; right = prof.s[prof.s > sj]
                Nl = float(np.median(np.abs(prof.N[(prof.s < sj - r0["xl"]) & np.isfinite(prof.N)]))) if len(left) else 1e16
                Nr = float(np.median(np.abs(prof.N[(prof.s > sj + r0["xr"]) & np.isfinite(prof.N)]))) if len(right) else 1e16
                Wl = max((sj - prof.s[0]) - r0["xl"], 1e-7) * 1e7; Wr = max((prof.s[-1] - sj) - r0["xr"], 1e-7) * 1e7
                Na, Wpn, Nd, Wnn = (Nl, Wl, Nr, Wr) if pl < 0 else (Nr, Wr, Nl, Wl)
                J0t = _j0_theory(prof.mats[j], Na, Nd, Wpn, Wnn, T, models)
                ratio = dio["J0_A_cm2"] / J0t
                lvl = "ok" if 0.5 <= ratio <= 2. else ("info" if 0.2 <= ratio <= 5. else "warn")
                R.add(lvl, "physics.J0", f"Saturation current J₀ = {dio['J0_A_cm2']:.3g} A/cm² against Shockley's "
                      f"{J0t:.3g} A/cm² (p {Na:.2g} / n {Nd:.2g} cm⁻³, neutral widths {Wpn:.0f} / {Wnn:.0f} nm, the core's "
                      f"mobility, lifetimes{' and band-gap narrowing' if models & M.M_BGN else ''}): ratio {ratio:.2f}."
                      + ("" if lvl == "ok" else " Differences come from graded or 2-D/3-D geometry, the fit window, "
                         "recombination in the depletion layer or the mesh."))
                R.facts["J0_theory_A_cm2"] = J0t
    rev = ex.get("reverse")
    if rev and jfacts:
        if not rev.get("resolved"):
            R.add("info", "physics.leakage", f"Reverse current at {rev['V']:g} V is below the current resolution: "
                  "the leakage is too small to read here (long lifetimes, small cell).",
                  "Shorten the background lifetime τ0 (solver.tau0) if you need the leakage itself.")
    BV = m.get("BV")
    est = [jf["BV"] for jf in jfacts if jf.get("BV")]
    if BV:
        bvest = min(est) if est else None
        R.facts["BV_simulated_V"] = BV
        if bvest:
            dv = BV / bvest - 1.
            if abs(dv) <= 0.06:
                R.add("ok", "physics.BV", f"BV = {BV:.4g} V matches the 1-D ionisation-integral estimate {bvest:.4g} V "
                      f"({dv * 100:+.1f} %).")
            elif dv < 0:
                R.add("info", "physics.BV", f"BV = {BV:.4g} V is {-dv * 100:.0f} % below the 1-D estimate {bvest:.4g} V: "
                      "field crowding at curved junction edges, a narrower region than the 1-D line, or the mesh - real "
                      "planar junctions also lose 10-50 % at their edges without termination.")
            else:
                R.add("warn", "physics.BV", f"BV = {BV:.4g} V is {dv * 100:.0f} % above the 1-D estimate {bvest:.4g} V - "
                      "unexpected (a 1-D junction is the upper limit): coarse sweep steps or a solver stall read as "
                      "breakdown.", "Sweep in finer steps near breakdown.")
        how = m.get("BV_how", "")
        if "stops converging" in how:
            R.add("info", "physics.BV_method", "BV was read where the solver stopped converging (the multiplied "
                  "current runs away): standard here; it is accurate to about one sweep step.")
    elif m.get("BV_stall"):
        R.add("info", "physics.BV_stall", f"The sweep stalls at {m['BV_stall']:.4g} V while the leakage is still below "
              "the resolution: in a wide-gap material this is how breakdown shows (almost no carriers to multiply).",
              "Refine the sweep around that voltage to confirm; a shorter τ0 raises the leakage above the floor.")
    elif m.get("BV_above"):
        R.add("info", "physics.BV_none", f"No breakdown up to {m['BV_above']:.4g} V"
              + (f" (1-D estimate {min(est):.4g} V)." if est else "."))
    # power devices: specific on-resistance against the material limit
    if m.get("Ronsp"):
        bvref = BV or (max(est) if est else None)
        if bvref:
            ul = unipolar_limit(mat, bvref, T)
            if ul:
                ratio = m["Ronsp"] / ul["Ron_mOhm_cm2"]
                R.facts["Ron_ideal_mOhm_cm2"] = ul["Ron_mOhm_cm2"]
                if ratio < 0.9:
                    R.add("warn", "physics.Ron_limit", f"R_on,sp = {m['Ronsp']:.3g} mΩ·cm² is below the 1-D unipolar "
                          f"limit of {mat} at {bvref:.4g} V ({ul['Ron_mOhm_cm2']:.3g} mΩ·cm²): only charge compensation "
                          "(superjunction) gets there - otherwise R_on and BV belong to different structures or the "
                          "BV used is too low.")
                else:
                    word = ("close to the material limit" if ratio < 3 else "typical of real devices (channel, JFET "
                            "neck, substrate add to the drift)" if ratio < 20 else "far above the material limit")
                    R.add("info", "physics.Ron_limit", f"R_on,sp = {m['Ronsp']:.3g} mΩ·cm² is {ratio:.1f} × the 1-D "
                          f"unipolar limit of {mat} at {bvref:.4g} V ({ul['Ron_mOhm_cm2']:.3g} mΩ·cm², drift "
                          f"{ul['N']:.2g} cm⁻³ × {ul['W_um']:.3g} µm): {word}.")
    # MOSFETs
    if m.get("kind") == "transfer" and gfacts:
        g = gfacts[0]
        SSmin = math.log(10.) * VT * 1e3
        ss = m.get("SS")
        if ss:
            body = g["body"].split(); btype = body[0]; Nb = float(body[1])
            est_ = mos_estimates(g["semiconductor"], Nb, btype, g["EOT_nm"], 4.05, T)
            Wd = math.sqrt(2 * est_["eps_s"] * 1.5 * est_["phiF"] / (Q * Nb))
            SSth = SSmin * (1. + est_["eps_s"] / Wd / est_["Cox"])
            if ss < 0.97 * SSmin:
                R.add("error", "physics.SS", f"Subthreshold swing {ss:.1f} mV/dec is below the thermionic limit "
                      f"ln10·kT/q = {SSmin:.1f} mV/dec at {T:g} K: not physical for a MOSFET - the fit sits on currents "
                      "near the resolution floor or on too few points.", "Sweep the gate in finer steps (≤ 25 mV).")
            elif ss <= 1.15 * SSth + 3.:
                R.add("ok", "physics.SS", f"Subthreshold swing {ss:.1f} mV/dec against the long-channel "
                      f"{SSth:.1f} mV/dec (ln10·kT/q = {SSmin:.1f} mV/dec × (1 + C_dep/C_ox)): consistent.")
            else:
                Lr = (g["L_nm"] / g["lambda_nm"]) if (g.get("L_nm") and g.get("lambda_nm")) else None
                R.add("info", "physics.SS", f"Subthreshold swing {ss:.1f} mV/dec is above the long-channel "
                      f"{SSth:.1f} mV/dec" + (f": L/λ = {Lr:.1f}, so the drain reaches into the channel (short-channel "
                                              "effect)" if Lr and Lr < 8 else ": interface traps, the mesh at the "
                                              "inversion layer, or a 3-D edge path") + ".")
        vth = m.get("Vth")
        if vth is not None:
            dvt = vth - g["Vth"]
            qc = " quantum confinement adds +30 to +100 mV" if models & M.M_QC else ""
            R.add("ok" if abs(dvt) < 0.15 else "info", "physics.Vth",
                  f"V_th = {vth:.3f} V (linear extrapolation) against the classical long-channel {g['Vth']:.3f} V "
                  f"({dvt * 1e3:+.0f} mV);{qc or ' no quantum confinement in this run'}; short channels lower it.")
        if ex.get("Ion_Ioff"):
            r = ex["Ion_Ioff"]
            R.add("ok" if r > 1e5 else "info", "physics.on_off", f"I_on/I_off = {r:.2g}"
                  + (" - a good logic switch (≥ 1e5-1e6 is the usual requirement)." if r > 1e5 else
                     " - a weak switch for logic (the usual requirement is ≥ 1e5-1e6)."))
        # field-effect mobility in the linear region
        if g.get("L_nm") and ex.get("Ion_A_per_um") is not None:
            cons = t["cons"]; gd = dict(M.con_groups(cons))
            d_keys = [k for k in gd if k == (m.get("okey"))]
            vd = None
            for k in d_keys:
                vd = float(np.mean([cons[c].V for c in gd[k]]))
            src = [k for k, idx in M.con_groups(cons) if k not in d_keys and all(cons[c].bc != 2 for c in idx)]
            if vd is not None and src:
                vs = min(float(np.mean([cons[c].V for c in gd[k]])) for k in src)
                Vds = vd - vs
                if 0 < abs(Vds) <= 0.11 and folder and os.path.isfile(os.path.join(folder, "sweep.csv")):
                    data = np.genfromtxt(os.path.join(folder, "sweep.csv"), delimiter=",", names=True)
                    Vg = data[data.dtype.names[0]]
                    key = [nme for nme in data.dtype.names if nme.startswith("I_" + re.sub(r"\W", "_", m["okey"]))]
                    if key:
                        Id = np.abs(data[key[0]]); gm = np.gradient(Id, Vg)
                        Cox = 3.9 * EPS0 / (g["EOT_nm"] * 1e-7)
                        mu = float(np.nanmax(gm)) * g["L_nm"] * 1e-7 / (t["Lz"] * 1e-7 * Cox * abs(Vds))
                        car = "electrons" if btype == "p" else "holes"
                        lo_, hi_ = (150., 700.) if car == "electrons" else (40., 250.)
                        R.facts["mu_FE_cm2_Vs"] = mu
                        R.add("ok" if lo_ <= mu <= hi_ else "info", "physics.mobility",
                              f"Peak field-effect mobility µ_FE = g_m L/(W C_ox V_DS) ≈ {mu:.0f} cm²/Vs ({car}); "
                              f"Si inversion layers: roughly {lo_:.0f}-{hi_:.0f} cm²/Vs at moderate fields (the "
                              "universal mobility curve; Takagi et al. 1994)"
                              + ("" if models & M.M_LB else " - surface mobility is off, so it reads high") + ".")
    if ex.get("output"):
        o = ex["output"]
        R.add("info", "physics.early", f"Output conductance: Early voltage V_A = {o['VA']:.3g} V (fitted "
              f"{o['fit_V'][0]:.3g}-{o['fit_V'][1]:.3g} V).")
    if ex.get("bjt"):
        b = ex["bjt"]
        design = (d.get("agent") or {}).get("design") or {}
        txt = f"β_max = {b['beta_max']:.1f} at I_C = {b['Ic_at_beta_max']:.3g} A per cell"
        if design.get("beta_estimate"):
            txt += f" (design estimate {design['beta_estimate']:.0f}: emitter/base Gummel numbers only)"
        lvl = "ok" if 5 <= b["beta_max"] <= 2000 else "warn"
        if b["beta_max"] < 50:
            tail = (". That is below the 50-300 of typical small-signal Si BJTs: in a 2-D section part of the base "
                    "current is electrons injected sideways and lost at the base contact, plus emitter injection and "
                    "recombination (power BJTs: 15-100).")
        else:
            tail = ". Typical Si BJTs: 50-300 small-signal, 15-100 power (datasheets of the RW: templates)."
        R.add(lvl, "physics.beta", txt + tail)
        if design.get("J_Kirk_A_cm2") and b.get("Ic_at_fT_max") and bp:
            em = [r for r in bp["terminals"] if r["terminal"].lower().startswith("emit") and r.get("J_A_cm2")]
            if em and em[0]["I_A"]:
                area = abs(em[0]["I_A"] / em[0]["J_A_cm2"])
                Jpk = b["Ic_at_fT_max"] / area
                R.add("info", "physics.kirk", f"f_T peaks at J_C ≈ {Jpk:.3g} A/cm² (over the emitter); the Kirk effect "
                      f"(base push-out) starts near q v_sat N_C ≈ {design['J_Kirk_A_cm2']:.3g} A/cm² - "
                      + ("consistent." if 0.2 <= Jpk / design["J_Kirk_A_cm2"] <= 5 else "a different mechanism limits f_T here."))
        if b.get("Ic_ideality"):
            nI = b["Ic_ideality"]
            R.add("ok" if nI < 1.1 else "info", "physics.Ic_ideality", f"Collector current ideality {nI:.3f} "
                  "(diffusion through the base gives 1.0).")
        if b.get("fT_max_Hz"):
            R.add("info", "physics.fT", f"f_T,max = {b['fT_max_Hz'] / 1e9:.3g} GHz at I_C = {b['Ic_at_fT_max']:.3g} A "
                  "(quasi-static charge-control estimate; it reads a little high against measured f_T).")
    cvx = ex.get("cv")
    if cvx and gfacts:
        g = gfacts[0]
        Cox = 3.9 * EPS0 / (g["EOT_nm"] * 1e-7)
        c = cvx.get("C") or cvx.get("C_iss")
        if c and c.get("per_cm2_max"):
            r = c["per_cm2_max"] / Cox
            R.add("ok" if 0.85 <= r <= 1.02 else "warn", "physics.Cox", f"Largest capacitance {c['per_cm2_max'] * 1e9:.4g} "
                  f"nF/cm² = {r:.3f} × C_ox ({Cox * 1e9:.4g} nF/cm²)"
                  + (" - quantum confinement keeps it below C_ox." if models & M.M_QC else "."))
    # a resistor: low-field resistance against L/(q mu N A)
    fam = (d.get("agent") or {}).get("family")
    if fam == "resistor" and folder and os.path.isfile(os.path.join(folder, "sweep.csv")):
        design = d["agent"]["design"]; data = np.genfromtxt(os.path.join(folder, "sweep.csv"), delimiter=",", names=True)
        V = data[data.dtype.names[0]]; Ikey = [nme for nme in data.dtype.names if nme.startswith("I_Right")]
        if Ikey and len(V) > 2:
            Rs = (V[1] - V[0]) / (data[Ikey[0]][1] - data[Ikey[0]][0])
            dv = Rs / design["R_ohm"] - 1.
            R.add("ok" if abs(dv) < 0.05 else "warn", "physics.resistance", f"Low-field resistance {Rs:.4g} Ω against "
                  f"L/(qµNA) = {design['R_ohm']:.4g} Ω ({dv * 100:+.1f} %; velocity saturation lowers the current above "
                  f"~{design['Ecrit_V_cm'] / 1e3:.3g} kV/cm).")
    # ---- what to do next -----------------------------------------------------------
    R.add("info", "next.mesh", "To confirm the numbers that matter, run the same device on a finer mesh "
          "(semiagent.py derive DEVICE --scale-mesh 1.5) or with adaptive refinement (run --amr) and compare: "
          "a change of more than a few % means the mesh, not the physics, sets them.")
    R.add("info", "next.reality", "These are simulations checked against textbook theory, not measurements: the "
          "models' parameters are literature values (docs/SOURCES.md) and real devices add edges, packaging, "
          "self-heating and process variation.")
    return R


# ══════════════════════════════════════════════════════════════════════
#  DERIVE: a device from a template or a file with a few edits
# ══════════════════════════════════════════════════════════════════════
_LISTS = ("regs", "cons", "sheets", "implants", "defects")
_DICTS = ("sweep", "solver", "mesh", "power", "meta", "transient")
_TOP = ("Lx", "Ly", "Lz", "Nx", "Ny", "Nz", "name", "desc", "graded", "dense_x", "dense_y", "dense_z", "run")


def _parse_value(txt):
    s = txt.strip()
    try:
        return json.loads(s)
    except Exception:
        pass
    low = s.lower()
    if low in ("true", "on", "yes"):
        return True
    if low in ("false", "off", "no"):
        return False
    if low in ("none", "null"):
        return None
    try:
        return float(s)
    except ValueError:
        return s.strip('"').strip("'")


def _pick(items, key, what):
    """Index of the list item meant by key: an integer, a label (exact, case-insensitive, unique part)."""
    if re.fullmatch(r"-?\d+", key.strip()):
        i = int(key)
        if not -len(items) <= i < len(items):
            raise AgentError(f"{what}[{key}]: there are {len(items)}")
        return i % len(items)
    labs = [str(it.get("label", "")) for it in items]
    for test in (lambda l: l == key, lambda l: l.lower() == key.lower().strip(), lambda l: key.lower().strip() in l.lower()):
        hits = [i for i, l in enumerate(labs) if test(l)]
        if len(hits) == 1:
            return hits[0]
        if len(hits) > 1:
            raise AgentError(f"{what}[{key}] matches {len(hits)}: {', '.join(labs[i] for i in hits)} - use an index")
    raise AgentError(f"{what}[{key}]: no such item ({', '.join(f'{i}: {l}' for i, l in enumerate(labs))})")


def set_path(d, assignment):
    """Apply one 'path=value' edit to a device-file dict, e.g. regs[1].doping=1e17,
    cons[Gate].V=1.2, cons[Gate].stack=SiO2 1, HfO2 2, sweep.Ve=-60, solver.avalanche=true, Nx=60.
    Returns a description of the change."""
    if "=" not in assignment:
        raise AgentError(f"'{assignment}': expected path=value")
    path, val = assignment.split("=", 1)
    path = path.strip()
    m = re.fullmatch(r"(\w+)(?:\[(.+)\])?(?:\.(\w+))?", path)
    if not m:
        raise AgentError(f"bad path '{path}' (examples: regs[1].doping, cons[Gate].V, sweep.Ve, Nx)")
    top, key, field = m.group(1), m.group(2), m.group(3)
    v = _parse_value(val)
    if top in _LISTS:
        items = d.setdefault(top, [])
        if key is None or field is None:
            raise AgentError(f"'{path}': give the item and its field, e.g. {top}[0].label")
        if key.strip() == "*":
            # every item; for regions' material and doping only the semiconductors
            hit = [i for i, it in enumerate(items)
                   if not (top == "regs" and field in ("mat", "doping", "dtype") and it.get("mat") in M.INSULATORS)]
            if not hit:
                raise AgentError(f"{path}: nothing to change")
            for i in hit:
                set_path(d, f"{top}[{i}].{field}={val}")
            return f"{top}[*].{field} → {v!r} ({len(hit)} items)"
        i = _pick(items, key, top)
        old = items[i].get(field, None)
        if top == "cons" and field == "stack" and isinstance(v, str):
            st = M.Con.parse_stack(v); v = [list(x) for x in st] if st else None
        if top == "regs" and field == "mat" and v not in M.MATS:
            raise AgentError(f"unknown material {v!r} ({', '.join(M.MATS)})")
        if top == "cons" and field == "metal" and v not in ("", None) and v not in M.METALS:
            raise AgentError(f"unknown metal {v!r} ({', '.join(M.METALS)})")
        if field in ("doping", "V", "pm", "tox", "nox", "x0", "x1", "y0", "y1", "z0", "z1", "peak", "Lv", "Rp", "lat") \
                and not isinstance(v, (int, float)):
            raise AgentError(f"{path}: expected a number, got {val!r}")
        items[i][field] = v
        return f"{top}[{items[i].get('label', i)}].{field}: {old!r} → {v!r}"
    if top in _DICTS:
        if field is not None or key is not None:
            raise AgentError(f"'{path}': write {top}.<field>, e.g. sweep.Ve")
        raise AgentError(f"'{path}': missing field")
    if top in _TOP and key is None and field is None:
        old = d.get(top)
        if top in ("Nx", "Ny", "Nz"):
            v = int(v)
        d[top] = v
        return f"{top}: {old!r} → {v!r}"
    raise AgentError(f"unknown path '{path}' (lists: {', '.join(_LISTS)}; sections: {', '.join(_DICTS)}; "
                     f"top: {', '.join(_TOP)})")


def _set_section(d, assignment):
    """sec.field=value, also nested: transient.wave.f=1e6, transient.circ.R=5."""
    path, val = assignment.split("=", 1)
    sec, field = path.strip().split(".", 1)
    v = _parse_value(val)
    if sec == "transient" and not d.get("transient"):
        d["transient"] = M.tr_settings(None)
    s = d.setdefault(sec, {})
    keys = field.split(".")
    for k in keys[:-1]:
        if not isinstance(s.get(k), dict):
            s[k] = {}
        s = s[k]
    old = s.get(keys[-1])
    if sec == "sweep" and field in ("Vs", "Ve", "bv"):
        v = float(v)
    if sec == "sweep" and field == "N":
        v = int(v)
    if sec == "transient" and keys[-1] == "pts" and isinstance(v, str):
        v = _parse_pwl(v)
    s[keys[-1]] = v
    return f"{sec}.{field}: {old!r} → {v!r}"


def derive(spec, sets=(), scale_mesh=None, material=None, bias=None, sweep=None, name=None, desc=None):
    """A new device file from a template / device / results file with edits.  Returns (device, [changes])."""
    d, src = load_device(spec)
    d = copy.deepcopy(d); changes = []
    for a in sets:
        p = a.split("=", 1)[0].strip()
        if "." in p and p.split(".", 1)[0] in _DICTS and "[" not in p.split(".", 1)[0]:
            changes.append(_set_section(d, a))
        else:
            changes.append(set_path(d, a))
    if material:
        for pair in material.split(","):
            a, b = [x.strip() for x in pair.split("=")]
            if b not in M.MATS:
                raise AgentError(f"unknown material {b!r}")
            n = 0
            for r in d["regs"]:
                if r["mat"] == a:
                    r["mat"] = b; n += 1
            if not n:
                raise AgentError(f"no region of {a}")
            changes.append(f"{n} region(s) {a} → {b}")
    if bias:
        groups = [k for k, _ in M.con_groups([M.Con(**c) for c in d["cons"]])]
        for pair in bias.split(","):
            k, v = [x.strip() for x in pair.split("=")]
            hit = [c for c in d["cons"] if c.get("label") == k or (c.get("net") and c.get("net") == k)]
            if not hit:
                raise AgentError(f"no contact or net '{k}' ({', '.join(groups)})")
            for c in hit:
                c["V"] = float(v)
            changes.append(f"bias {k} = {float(v):g} V")
    if sweep:
        for pair in sweep.split(","):
            k, v = [x.strip() for x in pair.split("=")]
            changes.append(_set_section(d, f"sweep.{k}={v}"))
    if scale_mesh:
        f = float(scale_mesh)
        for k in ("Nx", "Ny", "Nz"):
            if d[k] > 4 or f < 1:
                old = d[k]; d[k] = max(3, int(round(d[k] * f)))
                changes.append(f"{k}: {old} → {d[k]}")
        if (d.get("mesh") or {}).get("amr"):
            d["mesh"]["amr"] = {}; changes.append("adaptive-refinement lines cleared (they belong to the old mesh)")
    if name:
        d["name"] = name
    elif changes:
        d["name"] = (d.get("name") or "device") + " (edited)"
    if desc:
        d["desc"] = desc
    if changes:
        d.setdefault("agent", {})["edits"] = list((d.get("agent") or {}).get("edits") or []) + changes
        d["agent"]["derived_from"] = src
    try:
        M.check_device_json(d)
        unpack(d)
    except Exception as e:
        raise AgentError(f"the edited device is not valid: {e}")
    return d, changes


# ══════════════════════════════════════════════════════════════════════
#  GRID: comparison files for Analysis -> Compare devices (and a batch runner)
# ══════════════════════════════════════════════════════════════════════
def _vary_spec(spec):
    """'path=v1,v2,v3' -> (path, [values as text])."""
    if "=" not in spec:
        raise AgentError(f"'{spec}': expected path=v1,v2,...")
    p, vals = spec.split("=", 1)
    vs = [x.strip() for x in re.split(r"[;,]", vals) if x.strip()]
    if not vs or len(vs) > M.CMP_MAX:
        raise AgentError(f"1 to {M.CMP_MAX} values per direction")
    return p.strip(), vs


def auto_breakdown_sweep(d):
    """Make the device's sweep a breakdown sweep: the swept terminal from 0 V,
    in the direction that reverse-biases a junction, to 1.15 x the lowest
    breakdown estimate among the junctions it reverse-biases (steps of
    ~BV/50), with impact ionisation on.  The direction is found by checking
    the device with a probe sweep each way; the present direction wins a tie.
    Returns (text of the change, None) or (None, why not)."""
    sw = dict(d.get("sweep") or {})
    if not sw.get("tgt"):
        return None, "the device has no sweep terminal"
    t, solver, models, T, graded = unpack(d)
    vb = [abs(float(c.V)) for c in t["cons"] if getattr(c, "V", None) is not None]
    probe = max(10., 2. * max(vb, default=0.) + 10.)
    try:
        cur = 1. if float(sw.get("Ve", 0.)) - float(sw.get("Vs", 0.)) >= 0. else -1.
    except (TypeError, ValueError):
        cur = 1.
    found = []
    for sg in (cur, -cur):
        dd = copy.deepcopy(d)
        dd["sweep"] = dict(sw, Vs=0., Ve=sg * probe, N=11)
        dd.setdefault("solver", {})["avalanche"] = True
        js = [j for j in check_device(dd).facts.get("junctions") or []
              if j.get("BV") and float(j.get("VRmax") or 0.) > 0.75 * probe]
        if js:
            found.append((min(j["BV"] for j in js), sg))
    if not found:
        return None, (f"sweeping '{sw['tgt']}' reverse-biases no junction with a breakdown estimate "
                      "(no impact-ionisation data, or the junction is shorted)")
    BV, sg = found[0]
    Ve = sg * float(f"{1.15 * BV:.3g}")
    N = int(max(41, min(161, round(abs(Ve) / (BV / 50.)) + 1)))
    d["sweep"] = dict(sw, Vs=0., Ve=Ve, N=N)
    txt = f"sweep '{sw['tgt']}': 0 → {Ve:g} V in {N} points (1.15 × estimated BV {BV:.4g} V)"
    if not (models & M.M_II):
        d.setdefault("solver", {})["avalanche"] = True
        txt += ", impact ionisation switched on"
    return txt, None


def make_grid(spec, vary, vary2=None, title=None, out=None, auto_bv=False, notes=None):
    """A comparison (rows x columns of devices) varying one path along the
    columns and optionally another along the rows; saved as the program's
    comparison file.  auto_bv: make every cell's sweep a breakdown sweep to
    its own estimated BV (auto_breakdown_sweep); what it did per cell is
    appended to the list `notes`.  Returns the path."""
    base, src = load_device(spec)
    p1, v1 = _vary_spec(vary)
    p2, v2 = _vary_spec(vary2) if vary2 else (None, [None])
    cmp = M.cmp_new(len(v2), len(v1), title or f"{base.get('name')}: {p1}" + (f" × {p2}" if p2 else ""))
    short = lambda p: p.split(".")[-1] if "." in p else p
    for r, b in enumerate(v2):
        for c, a in enumerate(v1):
            sets = [f"{p1}={a}"] + ([f"{p2}={b}"] if p2 else [])
            d, _ = derive(base, sets=sets, name=f"{base.get('name')} · {short(p1)}={a}" + (f" · {short(p2)}={b}" if p2 else ""))
            if auto_bv:
                txt, why = auto_breakdown_sweep(d)
                if notes is not None:
                    notes.append(f"{d['name']}: {txt or 'sweep unchanged - ' + why}")
            M.cmp_put(cmp, r, c, d, d["name"])
            cmp["cols"][c] = f"{short(p1)} = {a}"
        if p2:
            cmp["rows"][r] = f"{short(p2)} = {b}"
    out = out or (_safe(cmp["title"]) + ".json")
    M.cmp_save(out, cmp)
    return out


def run_grid(path, threads=None, force=False, log=None):
    """Solve the missing (or, with force, every) cell of a comparison file the
    way the GUI does and save each as <name>_results/cell_<id>.npz.  Returns
    a table of the numbers of every cell."""
    log = log or (lambda *a: None)
    cmp = M.cmp_load(path); folder = M.cmp_results_dir(path); os.makedirs(folder, exist_ok=True)
    rows = []
    for key in sorted(cmp["cells"], key=lambda k: M.cmp_rc(k)):
        cell = cmp["cells"][key]; r, c = M.cmp_rc(key)
        p = M.cmp_cell_path(folder, cell); res = None
        if os.path.isfile(p) and not force:
            try:
                res = M.cmp_load_cell(p)
                if res and res.get("dhash") != M.cmp_device_hash(cell["device"]):
                    res = None
            except Exception:
                res = None
        if res is None:
            log(f"cell ({cmp['rows'][r]}, {cmp['cols'][c]}) ...")
            res = M.cmp_run_cell(cell, folder=folder, nthreads=threads)
        mt = res["metrics"]
        if mt.get("kind") == "transient":
            rows.append([cmp["rows"][r], cmp["cols"][c], "transient", mt.get("eta"), mt.get("IRM"), mt.get("trr"),
                         mt.get("Qrr"), mt.get("P"), mt.get("dt"), mt.get("npts")])
        else:
            rows.append([cmp["rows"][r], cmp["cols"][c], mt.get("kind"), mt.get("BV"), mt.get("Vlast"), mt.get("Jlast"),
                         mt.get("Ronsp"), mt.get("Vth"), mt.get("SS"), mt.get("Emax"), mt.get("dt"),
                         f"{mt.get('conv')}/{mt.get('npts')}"])
    if rows and all(rw[2] == "transient" for rw in rows):
        header = ["row", "column", "kind", "η", "I_RM A", "t_rr s", "Q_rr C", "P W", "time s", "steps"]
    else:
        header = ["row", "column", "kind", "BV V", "V reached", "J A/cm²", "R_on,sp mΩcm²", "V_th V", "SS mV/dec",
                  "E_max MV/cm", "time s", "converged"]
        rows = [rw if rw[2] != "transient" else rw[:3] + [None] * 7 + [rw[8], rw[9]] for rw in rows]
    return dict(title=cmp["title"], folder=folder, header=header, rows=rows)


# ══════════════════════════════════════════════════════════════════════
#  DIAGNOSE: why a device does not converge, and what fixes it
# ══════════════════════════════════════════════════════════════════════
def _timed(fn, seconds, threads=None):
    """Run fn() in a worker thread (the solver's OpenMP threads are set there);
    ask the core to stop after `seconds`.  Returns (result, timed_out, wall s)."""
    import threading
    box = {}

    def W():
        if threads:
            M.api_threads(int(threads))
        try:
            box["r"] = fn()
        except Exception as e:
            box["e"] = e
    M.api_unstop()
    th = threading.Thread(target=W, daemon=True); t0 = time.time(); th.start()
    th.join(seconds)
    late = th.is_alive()
    if late:
        M.api_stop(); th.join()
    M.api_unstop()
    if "e" in box:
        raise box["e"]
    return box.get("r"), late, time.time() - t0


def _attempt(d, how, budget, threads):
    """Set the device up and solve its bias point one way.  -> (ok, seconds, Gummel iterations, timed out)."""
    t, solver, models, T, graded = unpack(d)
    cons = t["cons"]; sw = d.get("sweep") or {}
    fk = sw.get("flt"); flt = M.group_of(cons, fk) if fk not in (None, "", "(none)") else []
    vapp = [float(c.V) for c in cons]

    def go():
        M.setup_device(t, solver=solver, models=models, T=T, graded=graded)
        it0 = M.api_stat(3)
        if how == "plain":
            ok, _ = M.run_point(cons, flt, None, vapp)
        elif how == "small steps":
            ok, _ = M.ramp_to(cons, vapp, flt, None, vstep=0.25)
        elif how == "gates first":
            v0 = [c.V if c.bc == 2 else 0. for c in cons]
            ok, _ = M.run_point(cons, flt, None, v0)
            if ok:
                ok, _ = M.ramp_to([M.Con(**dict(M.obj_dict(c), V=v)) for c, v in zip(cons, v0)], vapp, flt, None, vstep=0.25)
        else:
            raise ValueError(how)
        return bool(ok), M.api_stat(3) - it0
    r, late, dt = _timed(go, budget, threads)
    if r is None:
        return False, dt, -1, late
    return r[0] and not late, dt, r[1], late


def diagnose(spec, sweep=False, budget=120., threads=None, log=None):
    """Find out why a device does not converge and what makes it converge:
    the physics check first, then the bias point as it is, then one remedy at
    a time (smaller voltage steps, gates first, one model switched off,
    looser tolerances, a finer mesh, a shorter background lifetime).  With
    sweep=True the sweep is run too and its failed points are classified.
    Returns a Report."""
    log = log or (lambda *a: None)
    d0, src = load_device(spec)
    R = Report(f"Diagnosis: {d0.get('name') or src}", "diagnose")
    chk = check_device(d0)
    for f in chk.findings:
        if f["level"] in ("error", "warn"):
            R.add(f["level"], "check." + f["code"], f["msg"], f.get("fix"))
    if any(f["level"] == "error" for f in chk.findings):
        R.add("error", "diagnose.stop", "Fix the errors of the physics check first: the device cannot be solved as it is.")
        return R
    t, solver, models, T, graded = unpack(d0)
    log("bias point as it is ...")
    ok, dt, its, late = _attempt(d0, "plain", budget, threads)
    R.facts["plain"] = dict(converged=ok, seconds=dt, iterations=its, timed_out=late)
    if ok:
        R.add("ok", "diagnose.bias", f"The bias point converges as it is ({its} Gummel iterations, {dt:.1f} s).")
    else:
        R.add("warn", "diagnose.bias", f"The bias point does not converge as it is ({'stopped after ' + format(budget, 'g') + ' s' if late else 'the solver gave up'}, {dt:.1f} s).")
        tried = []
        remedies = [("small steps", "smaller voltage steps (0.25 V) from equilibrium", None),
                    ("gates first", "the gates first, then the other terminals", None)]
        names = {b: k for b, k, _ in MODEL_NAMES}
        for bit in (M.M_II, M.M_SBT, M.M_TE, M.M_QC, M.M_TUN, M.M_INC, M.M_LB, M.M_VSAT):
            if models & bit:
                remedies.append(("plain", f"without '{names[bit]}'", ("model", bit)))
        remedies += [("plain", "looser tolerances (tol_c 1e-5, tol_p 1e-7) - a diagnostic, not a fix", ("tol", None)),
                     ("plain", "a 1.5 × finer mesh", ("mesh", 1.5)),
                     ("plain", "background lifetime τ0 = 1e-7 s (more leakage: floating regions, avalanche)", ("tau", 1e-7))]
        fixed = None
        for how, label, change in remedies:
            d = copy.deepcopy(d0); cmd = ""
            if change:
                kind, val = change
                if kind == "model":
                    d["solver"][names[val]] = False; cmd = f"--set solver.{names[val]}=false"
                elif kind == "tol":
                    d["solver"]["tol_c"] = 1e-5; d["solver"]["tol_p"] = 1e-7; cmd = "--set solver.tol_c=1e-5 --set solver.tol_p=1e-7"
                elif kind == "mesh":
                    d, _ = derive(d, scale_mesh=val); cmd = f"--scale-mesh {val}"
                elif kind == "tau":
                    d["solver"]["tau0"] = f"{val:g}"; cmd = f"--set solver.tau0={val:g}"
            log(f"trying {label} ...")
            ok2, dt2, its2, late2 = _attempt(d, how, budget, threads)
            tried.append(dict(remedy=label, converged=ok2, seconds=dt2, iterations=its2))
            if ok2:
                fixed = (label, cmd, how)
                break
        R.table("Remedies tried", ["remedy", "converged", "s", "Gummel its"],
                [[x["remedy"], "yes" if x["converged"] else "no", x["seconds"], x["iterations"]] for x in tried])
        if fixed:
            label, cmd, how = fixed
            if how in ("small steps", "gates first"):
                R.add("ok", "diagnose.fix", f"It converges with {label}: the bias is too far from equilibrium for one "
                      "continuation.", "Run it through a sweep or set intermediate biases (the GUI: ▶ Run twice, the "
                      "second time from the first solution); semiagent run does a ramp when it sees this.")
            else:
                R.add("ok", "diagnose.fix", f"It converges with {label}.",
                      f"semiagent.py derive DEVICE {cmd} -o fixed.json" if cmd else None)
        else:
            R.add("error", "diagnose.nofix", "None of the remedies made the bias point converge.",
                  "Lower the voltages, check the structure in the GUI (Structure tab), or report it with the device "
                  "file (GitHub Issues) - it may need solver work (a coupled Newton step).")
    if sweep and (d0.get("sweep") or {}).get("tgt"):
        log("sweep ...")
        P, late, dts = _timed(lambda: run_device(d0, out=os.path.join(os.path.dirname(os.path.abspath(src)) if os.path.isfile(str(src)) else ".",
                                                                     _safe(d0.get("name")) + "_diagnose"), plot=False),
                              budget * 5, threads)
        if P is None:
            R.add("warn", "diagnose.sweep_time", f"The sweep did not finish within {budget * 5:g} s.")
        else:
            swp = P.get("sweep") or {}; met = P.get("metrics") or {}
            fails = swp.get("failed_at_V") or []
            R.facts["sweep"] = dict(points=swp.get("points"), converged=swp.get("converged"), failed_at_V=fails)
            if not fails:
                R.add("ok", "diagnose.sweep", f"All {swp.get('points')} sweep points converge ({swp.get('seconds', 0):.1f} s).")
            elif met.get("BV") or met.get("BV_stall"):
                R.add("info", "diagnose.sweep_bv", f"The sweep stops at breakdown ({met.get('BV') or met.get('BV_stall'):.4g} V): "
                      "past it the Gummel iteration cannot follow the runaway current - expected.")
            else:
                J = abs(met.get("Jlast") or 0.)
                if J > 1e3:
                    R.add("warn", "diagnose.sweep_injection", f"The sweep fails at {', '.join(f'{v:g}' for v in fails[:6])} V "
                          f"with ~{J:.3g} A/cm² flowing: strong high injection, where the Gummel iteration converges "
                          "slowly (a known limit of the solver).", "Stop the sweep before that current, or use smaller steps there.")
                else:
                    R.add("warn", "diagnose.sweep_points", f"Isolated points fail at {', '.join(f'{v:g}' for v in fails[:6])} V.",
                          "More sweep points (smaller steps) usually let the continuation pass them.")
    return R


# ══════════════════════════════════════════════════════════════════════
#  WAVEFORM (experimental): quasi-static response to a voltage V(t)
# ══════════════════════════════════════════════════════════════════════
def wave_values(shape, tt, offset=0., amplitude=0.5, freq=1e3, phase=0., duty=0.5, rise=0.05, pwl=None):
    """V(t) of a source: sine, square (trapezoid with rise/fall = `rise` of the period), triangle, or pwl 't:v,t:v,...'."""
    tt = np.asarray(tt, float)
    if shape == "sine":
        return offset + amplitude * np.sin(2 * np.pi * freq * tt + np.radians(phase))
    if shape == "triangle":
        x = (freq * tt + phase / 360.) % 1.
        return offset + amplitude * np.where(x < 0.5, 4 * x - 1, 3 - 4 * x)
    if shape in ("square", "pulse"):
        x = (freq * tt + phase / 360.) % 1.; r = max(min(rise, 0.25), 1e-6)
        up = np.clip(x / r, 0, 1); down = np.clip((x - duty) / r, 0, 1)
        return offset + amplitude * (2 * (up - down) - 1) if shape == "square" else offset + amplitude * (up - down)
    if shape == "pwl":
        pts = [tuple(float(v) for v in p.split(":")) for p in str(pwl).split(",") if p.strip()]
        if len(pts) < 2:
            raise AgentError("pwl needs at least two 't:v' points")
        ts, vs = zip(*pts)
        return np.interp(tt, ts, vs)
    raise AgentError("shape: sine, square, pulse, triangle or pwl")


def qs_limits(d, terminal=None, vmin=0., vmax=0.):
    """The device's own response times (s) that bound the quasi-static
    picture, with what sets each: dielectric relaxation and transit always;
    the minority-carrier lifetime if a junction is forward-biased somewhere
    in the waveform (stored charge); the generation of an inversion layer
    under a gate with no source of those carriers (a MOS capacitor)."""
    t, solver, models, T, graded = unpack(d)
    out = []
    tau_d = 0.
    for r in t["regs"]:
        if is_semi(r.mat) and r.doping > 1e11:
            tau_d = max(tau_d, eps_of(r.mat) / (Q * mobility(r.mat, r.doping, r.dtype, T) * r.doping))
    out.append(("dielectric relaxation ε/σ of the lightest doped region", tau_d))
    Lmax = max(t["Lx"], t["Ly"], t["Lz"]) * 1e-7
    vs = min((vsat(m, "p", T) for m in set(r.mat for r in t["regs"] if is_semi(r.mat))), default=1e7)
    out.append(("carrier transit across the device (L / v_sat)", Lmax / vs))
    try:
        S = Structure(d)
    except Exception:
        return out
    cons = t["cons"]
    tgt = M.group_of(cons, terminal) if terminal else []
    for v in (vmin, vmax):
        vs_ = [float(c.V) for c in cons]
        for c in tgt:
            vs_[c] = v
        for jp in S.junction_pairs:
            vp, vn = S.island_volts(jp["p"], vs_), S.island_volts(jp["n"], vs_)
            if vp is None or vn is None or vn[0] - vp[1] > -0.3:
                continue
            light = min((jp["p"], jp["n"]), key=lambda k: S.islands[k]["Nmed"])
            isl = S.islands[light]; mat = S.t["regs"][isl["region_idx"][0]].mat if isl["region_idx"] else "Si"
            tau = lifetime(mat, "n" if isl["kind"] == "p" else "p", isl["Nmed"], bool(models & M.M_TAU))
            out.append((f"minority-carrier lifetime in {S.island_label(light)} (forward bias: stored charge)", tau))
    for ci, c in enumerate(cons):
        if c.bc != 2:
            continue
        for k in [k for k in S.islands if ci in S.islands[k]["gates"]]:
            isl = S.islands[k]
            if isl["kind"] not in ("n", "p"):
                continue
            neigh = [jp for jp in S.junction_pairs if k in (jp["p"], jp["n"])
                     and S.islands[jp["n"] if k == jp["p"] else jp["p"]]["contacts"]]
            if not neigh:
                mat = S.t["regs"][isl["region_idx"][0]].mat if isl["region_idx"] else "Si"
                tau = lifetime(mat, "n" if isl["kind"] == "p" else "p", isl["Nmed"], bool(models & M.M_TAU))
                tg = 2. * tau * isl["Nmed"] / max(ni(mat, T), 1.)
                out.append((f"forming the inversion layer under '{c.label}' by thermal generation (no source of "
                            "minority carriers: a MOS capacitor) - ~2τN/nᵢ", tg))
    return out


def waveform(spec, terminal, shape="sine", offset=0., amplitude=0.5, freq=1e3, cycles=1., points=48, phase=0.,
             duty=0.5, rise=0.05, pwl=None, tend=None, out=None, threads=None, log=None):
    """EXPERIMENTAL quasi-static large-signal response to a time-varying
    voltage on one terminal (or net): at every time point the device is
    solved in steady state (continuing from the previous point) and the
    terminal charges are taken by the program's charge partition; the
    terminal current is I(t) = I_DC(V(t)) + dQ/dt.  Valid only when the
    signal is slow against the device's own times (dielectric relaxation,
    transit, minority-carrier lifetime - reported): it has no reverse
    recovery, no non-quasi-static delay and no transit-time phase - for
    those, `transient` (the core's time-domain solver)."""
    log = log or (lambda *a: None)
    d, src = load_device(spec)
    t, solver, models, T, graded = unpack(d)
    cons = t["cons"]; groups = M.con_groups(cons)
    tgt = M.group_of(cons, terminal)
    if not tgt:
        raise AgentError(f"no terminal '{terminal}' ({', '.join(k for k, _ in groups)})")
    T_end = float(tend) if tend else float(cycles) / float(freq)
    n = int(points)
    tt = np.linspace(0., T_end, n + 1)
    V = wave_values(shape, tt, offset, amplitude, freq, phase, duty, rise, pwl)
    out = out or (_safe(d.get("name")) + "_waveform")
    os.makedirs(out, exist_ok=True)
    vapp = [float(c.V) for c in cons]
    nt = len(groups); cterm = M.cap_terminals(cons, groups)
    rec = dict(t=[], V=[], I=[], F=[], Q=[], ok=[])

    def go():
        M.setup_device(t, solver=solver, models=models, T=T, graded=graded)
        v0 = list(vapp)
        for c in tgt:
            v0[c] = float(V[0])
        M.ramp_to(cons, v0, [], None)
        prev = float(V[0])
        for k in range(len(tt)):
            sub = [float(V[k])]
            if k and abs(V[k] - prev) > 0.25:                 # big steps: walk there
                m_ = int(math.ceil(abs(V[k] - prev) / 0.25))
                sub = list(np.linspace(prev, V[k], m_ + 1)[1:])
            ok = True
            for vv in sub:
                for c in tgt:
                    M.api_setV(c, vv)
                ok = bool(M.api_resolve())
            prev = float(V[k])
            meet = M.charge_partition(cterm)
            Qt = M.terminal_charges(nt) if meet >= 0 else None
            rec["t"].append(float(tt[k])); rec["V"].append(float(V[k])); rec["ok"].append(ok)
            rec["I"].append([float(sum(M.api_conI(c) for c in idx)) for _, idx in groups])
            rec["F"].append([float(sum(M.api_conF(c) for c in idx)) for _, idx in groups])   # round-off floor
            rec["Q"].append(list(Qt[:nt]) if Qt is not None else [float("nan")] * nt)
            if k % 8 == 0:
                log(f"t = {tt[k]:.4g} s, V = {V[k]:+.4g} V")
        return True
    if threads:
        M.api_threads(int(threads))
    go()
    tt = np.array(rec["t"]); Vv = np.array(rec["V"]); I = np.array(rec["I"]); Qa = np.array(rec["Q"])
    Fl = np.array(rec["F"])
    periodic = shape in ("sine", "square", "triangle", "pulse") and abs(cycles - round(cycles)) < 1e-9 and not tend
    dQ = np.zeros_like(Qa)
    if len(tt) >= 3:
        if periodic:
            Qp = Qa[:-1]; h = tt[1] - tt[0]
            dQ[:-1] = (np.roll(Qp, -1, 0) - np.roll(Qp, 1, 0)) / (2 * h); dQ[-1] = dQ[0]
        else:
            dQ = np.gradient(Qa, tt, axis=0)
    Itot = I + dQ
    lim = qs_limits(d, terminal, float(np.min(Vv)), float(np.max(Vv)))
    why, tau = max(lim, key=lambda x: x[1])
    f_qs = 1. / (2 * np.pi * 10. * tau) if tau > 0 else float("inf")
    fsig = float(freq) if shape != "pwl" else (1. / T_end if T_end > 0 else 0.)
    res = dict(device=d.get("name"), terminal=terminal, shape=shape, offset=offset, amplitude=amplitude, freq=freq,
               cycles=cycles, points=n, converged=int(np.sum(rec["ok"])), total=len(rec["ok"]),
               times_s=[dict(what=w, seconds=s) for w, s in lim], limited_by=why,
               f_quasi_static_Hz=f_qs, valid=bool(fsig <= f_qs), out=os.path.abspath(out),
               note="quasi-static: I = I_DC(V(t)) + dQ/dt; no reverse recovery, no transit-time phase, no "
                    "non-quasi-static charge redistribution")
    # harmonics of the total current of every carrier terminal over whole periods
    if periodic and len(tt) > 8:
        H = {}
        Xv = np.fft.rfft(Vv[:-1]) / (len(Vv) - 1)
        k1v = int(round(cycles)); ph_v = float(np.degrees(np.angle(Xv[k1v]))) if len(Xv) > k1v else 0.
        for g, (key, idx) in enumerate(groups):
            x = Itot[:-1, g]; X = np.fft.rfft(x) / len(x)
            k1 = int(round(cycles))
            if len(X) > k1:
                fund = 2 * abs(X[k1]); harm = [2 * abs(X[k1 * h]) for h in range(2, 6) if k1 * h < len(X)]
                ph = float(np.degrees(np.angle(X[k1]))) - ph_v
                ph = (ph + 180.) % 360. - 180.
                H[key] = dict(dc_A=float(X[0].real), fundamental_A=fund, phase_vs_V_deg=ph,
                              thd=float(math.sqrt(sum(a * a for a in harm)) / fund) if fund > 0 else None)
        res["harmonics"] = H
        g = [k for k, _ in groups].index(groups[[i for i, (k, idx) in enumerate(groups) if set(idx) == set(tgt)][0]][0])
        res["energy_per_cycle_J"] = float(np.trapezoid(Vv[:-1] * Itot[:-1, g], tt[:-1])) / max(cycles, 1) \
            if hasattr(np, "trapezoid") else float(np.trapz(Vv[:-1] * Itot[:-1, g], tt[:-1])) / max(cycles, 1)
    with open(os.path.join(out, "waveform.csv"), "w", encoding="utf-8") as f:
        cols = ["t (s)", f"V {terminal} (V)"] + [f"I_dc {k} (A)" for k, _ in groups] + [f"Q {k} (C)" for k, _ in groups] \
            + [f"I_total {k} (A)" for k, _ in groups] + [f"I_floor {k} (A)" for k, _ in groups] + ["converged"]
        f.write(",".join(f'"{c}"' for c in cols) + "\n")
        for i in range(len(tt)):
            vals = [tt[i], Vv[i]] + list(I[i]) + list(Qa[i]) + list(Itot[i]) + list(Fl[i]) + [int(rec["ok"][i])]
            f.write(",".join(f"{float(v):.9g}" for v in vals) + "\n")
    try:
        _plot_waveform(os.path.join(out, "waveform.png"), tt, Vv, I, Itot, groups, cons, terminal, d.get("name"))
    except Exception as e:
        res["plot_error"] = str(e)
    with open(os.path.join(out, "waveform.json"), "w", encoding="utf-8") as f:
        json.dump(M._jsonable(res), f, indent=1, ensure_ascii=False)
    return res


def _plot_waveform(path, tt, V, I, Itot, groups, cons, terminal, title):
    import matplotlib
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    with matplotlib.style.context("default"):
        fig = Figure(figsize=(11, 6.2), dpi=110); FigureCanvasAgg(fig)
        gs = fig.add_gridspec(2, 2, width_ratios=[2.2, 1], hspace=0.35, wspace=0.28)
        axv = fig.add_subplot(gs[0, 0]); axi = fig.add_subplot(gs[1, 0], sharex=axv); axl = fig.add_subplot(gs[:, 1])
        sc, unit = (1e3, "ms") if tt[-1] < 1 else (1., "s")
        if tt[-1] < 1e-3:
            sc, unit = (1e6, "µs")
        if tt[-1] < 1e-6:
            sc, unit = (1e9, "ns")
        for ax in (axv, axi, axl):
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.grid(True, color=GRID, lw=0.6); ax.tick_params(labelsize=8, colors=INK2)
        axv.plot(tt * sc, V, color=PLOT_COLORS[0], lw=2)
        axv.set_ylabel(f"V({terminal}) (V)", fontsize=9); axv.set_title("input", loc="left", fontsize=10)
        gi = [i for i, (k, idx) in enumerate(groups) if not all(cons[c].bc == 2 for c in idx)]
        g_main = next((i for i, (k, idx) in enumerate(groups) if k == terminal), gi[0] if gi else 0)
        axi.plot(tt * sc, Itot[:, g_main], color=PLOT_COLORS[1], lw=2, label="total (quasi-static)")
        axi.plot(tt * sc, I[:, g_main], color=PLOT_COLORS[2], lw=1.3, ls="--", label="steady-state (DC) part")
        axi.set_ylabel(f"I({groups[g_main][0]}) (A per cell)", fontsize=9); axi.set_xlabel(f"t ({unit})", fontsize=9)
        axi.legend(fontsize=7, frameon=False); axi.set_title("terminal current", loc="left", fontsize=10)
        axl.plot(V, Itot[:, g_main], color=PLOT_COLORS[1], lw=2, label="total")
        axl.plot(V, I[:, g_main], color=PLOT_COLORS[2], lw=1.3, ls="--", label="DC")
        axl.set_xlabel(f"V({terminal}) (V)", fontsize=9); axl.set_ylabel("I (A per cell)", fontsize=9)
        axl.set_title("I-V loop", loc="left", fontsize=10); axl.legend(fontsize=7, frameon=False)
        fig.suptitle(f"{title} - quasi-static waveform (experimental)", x=0.01, ha="left", fontsize=11)
        fig.savefig(path, facecolor="white", bbox_inches="tight")


# ══════════════════════════════════════════════════════════════════════
#  TRANSIENT: the core's time-domain solver (Sweep page → Transient)
# ══════════════════════════════════════════════════════════════════════
_CIRCUITS = {"rl": "RL", "r": "RL", "series": "RL", "v": "V", "direct": "V", "voltage": "V", "i": "I", "current": "I",
             "net": "net", "netlist": "net"}


def _parse_pwl(txt):
    """'t,v; t,v; ...' (s, V or A) -> [[t, v], ...]."""
    pts = []
    for pair in str(txt).replace("\n", ";").split(";"):
        if pair.strip():
            try:
                a, b = [float(x) for x in pair.split(",")]
            except ValueError:
                raise AgentError(f"--pwl: '{pair.strip()}' is not 't,value'")
            pts.append([a, b])
    return pts


def transient_settings(d, terminal=None, shape=None, low=None, high=None, freq=None, duty=None, rise=None, fall=None,
                       delay=None, width=None, pwl=None, circuit=None, R=None, L=None, periods=None, t_end=None,
                       rtol=None, C=None, Rload=None, stabilize=None, cycle_tol=None, max_cycles=None,
                       record_cycles=None, accel=None, netlist=None, light_pulse=None):
    """The device's transient block (Sweep page → Transient; main.tr_settings
    fills what it lacks) with the given overrides: (settings, [changes])."""
    s = M.tr_settings(d.get("transient")); ch = []

    def put(sec, k, v, label):
        if v is None:
            return
        tgt = s if sec is None else s.setdefault(sec, {})
        old = tgt.get(k); tgt[k] = v
        if old != v:
            ch.append(f"{label}: {old!r} → {v!r}")
    put(None, "tgt", terminal, "driven terminal")
    if pwl is not None:
        put("wave", "pts", _parse_pwl(pwl), "points"); shape = shape or "pwl"
    put("wave", "kind", shape, "waveform")
    put("wave", "v0", None if low is None else float(low), "low / before")
    put("wave", "v1", None if high is None else float(high), "high / after")
    put("wave", "f", None if freq is None else float(freq), "frequency (Hz)")
    if duty is not None:
        duty = float(duty); duty = duty / 100. if duty > 1. else duty
    put("wave", "duty", duty, "duty")
    put("wave", "tr", None if rise is None else float(rise), "rise (s)")
    put("wave", "tf", None if fall is None else float(fall), "fall (s)")
    put("wave", "td", None if delay is None else float(delay), "delay (s)")
    put("wave", "tw", None if width is None else float(width), "width (s)")
    if netlist is not None:                      # a file, or the netlist itself
        txt = str(netlist)
        if "\n" not in txt and os.path.isfile(txt):
            with open(txt, encoding="utf-8") as f:
                txt = f.read()
        try:
            M.parse_netlist(txt)
        except ValueError as e:
            raise AgentError(f"--netlist: {e}")
        if s.get("netlist") != txt:
            s["netlist"] = txt; ch.append(f"netlist: {len([q for q in txt.splitlines() if q.strip()])} lines")
        put("circ", "kind", "net", "circuit")
        if terminal is None and not s.get("tgt"):
            s["tgt"] = next(iter(M.parse_netlist(txt)["device"]))
    if circuit is not None:
        c = _CIRCUITS.get(str(circuit).strip().lower(), str(circuit).strip())
        if c not in ("RL", "V", "I", "net"):
            raise AgentError(f"--circuit {circuit!r}: RL (source + series R, L), V (source, no R), I (current source) "
                             "or net (the device's netlist, --netlist)")
        put("circ", "kind", c, "circuit")
    put("circ", "R", None if R is None else float(R), "R (Ω, die)")
    put("circ", "L", None if L is None else float(L), "L (H, die)")
    put("circ", "C", None if C is None else float(C), "load C (F, die)")
    put("circ", "Rp", None if Rload is None else float(Rload), "R across the load C (Ω, die)")
    if R is not None or L is not None or C is not None:
        put("circ", "kind", "RL" if circuit is None else s["circ"]["kind"], "circuit")
    if stabilize is not None:
        put("steady", "on", bool(stabilize), "stabilized cycles")
    put("steady", "tol", None if cycle_tol is None else float(cycle_tol), "cycle tolerance")
    put("steady", "max", None if max_cycles is None else int(max_cycles), "at most (cycles)")
    put("steady", "out", None if record_cycles is None else int(record_cycles), "recorded stabilized cycles")
    put("steady", "acc", None if accel is None else bool(accel), "extrapolate the load voltage")
    if t_end is not None:
        put(None, "t_end", float(t_end), "end time (s)")
    if periods is not None:
        put(None, "periods", float(periods), "periods")
        if t_end is None:
            put(None, "t_end", 0., "end time (s)")
    put(None, "rtol", None if rtol is None else float(rtol), "accuracy (rtol)")
    if light_pulse is not None:                  # 'delay, rise, width, fall[, frequency]' (s, Hz); 'off'
        txt = str(light_pulse).strip().lower()
        if txt in ("off", "none", "no", ""):
            if s.pop("light", None) is not None:
                ch.append("light pulse: off")
        else:
            try:
                nums = [float(x) for x in txt.replace(";", ",").split(",") if x.strip()]
            except ValueError:
                nums = []
            if len(nums) < 4 or any(not math.isfinite(x) or x < 0 for x in nums):
                raise AgentError("--light-pulse: 'delay, rise, width, fall' in seconds (and a frequency in Hz to "
                                 "repeat it), all >= 0")
            lw = dict(kind="pulse", v0=0., v1=1., td=nums[0], tr=nums[1], tw=nums[2], tf=nums[3],
                      f=nums[4] if len(nums) > 4 else 0., duty=0.5, pts=[])
            if s.get("light") != lw:
                s["light"] = lw; ch.append(f"light pulse: {txt}")
    return s, ch


def _drift_lifetime(d, t, models):
    """(tau_n, tau_p, region label, material, doping) of the lightest-doped
    semiconductor region - where a power diode stores its plasma."""
    semis = [r for r in t["regs"] if is_semi(r.mat)]
    if not semis:
        return None
    r = min(semis, key=lambda r: abs(float(r.doping)) if r.doping else 1e30)
    v = str((d.get("solver") or {}).get("tau0", "") or "").strip().lower()
    if v not in ("", "default", "material", "none", "off", "inf", "∞", "0"):
        tn = tp = float(v)
    else:
        on = bool(models & M.M_TAU)
        tn = lifetime(r.mat, "n", abs(float(r.doping)), on); tp = lifetime(r.mat, "p", abs(float(r.doping)), on)
    return tn, tp, r.label, r.mat, float(r.doping)


def transient(spec, out=None, threads=None, plot=True, log=None, tau=None, area=None, **kw):
    """A time-domain run of the core's transient solver: the device's
    'transient' block (Sweep page → Transient) with the overrides of
    transient_settings, the lifetime tau (solver.tau0, s) and the die area
    (power.area, mm²).  One terminal follows the source through the series
    R and L (or is driven by a current source); the other contacts stay at
    their voltages.  Writes into `out`: results.npz (File → Open results:
    the Transient tab and its time slider), transient.csv, transient.png,
    device.json, params.json.  Returns the params dict: settings, metrics
    (die values: I_RM, t_rr, Q_rr, softness, with a periodic source eta and
    the mean power over the last period), the run's statistics."""
    log = log or (lambda *a: None)
    d, src = load_device(spec)
    d = copy.deepcopy(d); changes = []
    if tau is not None:
        sol = d.setdefault("solver", {}); old = sol.get("tau0"); sol["tau0"] = f"{float(tau):g}"
        changes.append(f"lifetime solver.tau0: {old!r} → {sol['tau0']!r}")
    if area is not None:
        pw = d.setdefault("power", {}); old = pw.get("area"); pw["area"] = float(area)
        changes.append(f"die area power.area: {old!r} → {float(area):g} mm²")
    s, ch = transient_settings(d, **kw); changes += ch
    t, solver, models, T, graded = unpack(d)
    cons = t["cons"]; groups = M.con_groups(cons)
    if not s.get("tgt"):
        raise AgentError("no driven terminal: give --terminal (" + ", ".join(k for k, _ in groups) + ")")
    bad = M.tr_check(s, groups)
    if bad:
        raise AgentError("; ".join(bad))
    d["transient"] = s; d["run"] = "transient"
    if changes:
        d.setdefault("agent", {})["edits"] = list((d.get("agent") or {}).get("edits") or []) + changes
    out = out or (_safe(d.get("name")) + "_transient")
    os.makedirs(out, exist_ok=True)
    if threads:
        M.api_threads(int(threads))
    L = (t["Lx"], t["Ly"], t["Lz"]); te = M.tr_end_time(s)
    fast = M.tr_newton_fits(t["Nx"], t["Ny"], t["Nz"], bool(t.get("prism")), M.dc_method(solver))
    log(f"transient of {d.get('name')}: {M.tr_source_text(s)}, {M.fmt_time(te)}"
        + ("" if fast else " - the Gummel loop, expect minutes"))
    tic = time.time(); last = [tic]

    def on_step(k, rec):
        if time.time() - last[0] > 5.:
            last[0] = time.time(); log(f"  t = {M.fmt_time(rec['t'])} of {M.fmt_time(te)} ({k} steps)")
    M.setup_device(t, solver=solver, models=models, T=T, graded=graded)
    if not M.api_resolve():
        raise AgentError("the start (DC) state does not converge - semiagent.py diagnose DEVICE")
    R = M.run_transient_dev(cons, s, L, d.get("power"), on_step=on_step)
    dt = time.time() - tic
    m = float(R["m"]); tgt = list(R["tgt"]); met = dict(R["metrics"]); st = R.get("stats") or {}
    tt = np.asarray(R["t"], float); I = np.asarray(R["I"], float)[:, tgt].sum(axis=1) * m
    V = np.asarray(R["V"], float)[:, tgt[0]]; Vs = np.asarray(R["Vs"], float)
    Qp = np.asarray(R["Qp"], float) * m; Qn = np.asarray(R["Qn"], float) * m
    tau_d = _drift_lifetime(d, t, models)
    res_path = os.path.join(out, "results.npz")
    note = f"semiagent transient: {M.tr_source_text(s)}"
    try:
        M.tr_results(res_path, d, R, note=note)
    except Exception as e:
        res_path = None; log(f"results file not written: {e}")
    with open(os.path.join(out, "transient.csv"), "w", encoding="utf-8") as f:
        die = "die" if m != 1. else "cell"
        Vo = np.asarray(R.get("Vo", np.zeros(len(tt))), float)
        nodes = R.get("nodes") or {}; brs = R.get("branches") or {}
        cols = ["t (s)", "V_source", f"V {s['tgt']} (V)", f"I {s['tgt']} (A, {die})"] \
            + [f"I {k} (A, {die})" for k, _ in groups] + [f"Q_electrons (C, {die})", f"Q_holes (C, {die})", "V_load (V)",
                                                          "BDF order"] \
            + [f"V({k}) (V)" for k in nodes] + [f"I({k}) (A)" for k in brs]
        f.write(",".join(f'"{c}"' for c in cols) + "\n")
        Ia = np.asarray(R["I"], float) * m
        for i in range(len(tt)):
            row = [tt[i], Vs[i], V[i], I[i]] + [float(sum(Ia[i, c] for c in idx)) for _, idx in groups] \
                + [Qn[i], Qp[i], Vo[i], int(R["order"][i])] + [nodes[k][i] for k in nodes] + [brs[k][i] for k in brs]
            f.write(",".join(f"{float(v):.9g}" for v in row) + "\n")
    P = dict(device=d.get("name"), source=src, out=os.path.abspath(out), kind="transient", temperature_K=T,
             models=models_text(models), changes=changes, seconds=dt, die_cells=m,
             transient=dict(settings=s, text=M.tr_source_text(s), t_end=float(tt[-1]) if len(tt) else te, metrics=met,
                            stats=dict({k: v for k, v in st.items() if isinstance(v, (int, float, bool, str))},
                                       **({"steady": M._jsonable(st["steady"])} if isinstance(st.get("steady"), dict) else {})),
                            path=("coupled Newton" if fast else "Gummel loop"),
                            lifetime=None if tau_d is None else dict(tau_n=tau_d[0], tau_p=tau_d[1], region=tau_d[2],
                                                                     material=tau_d[3], doping=tau_d[4])),
             files=dict(results=res_path and os.path.abspath(res_path),
                        csv=os.path.abspath(os.path.join(out, "transient.csv"))))
    if plot:
        try:
            pp = os.path.join(out, "transient.png")
            _plot_transient(pp, tt, Vs, V, I, Qn, Qp, met, s, d.get("name"), m, Vo=np.asarray(R.get("Vo", []), float),
                            jumps=(st.get("steady") or {}).get("jump_t") if isinstance(st.get("steady"), dict) else None)
            P["files"]["plot"] = os.path.abspath(pp)
        except Exception as e:
            P["plot_error"] = str(e)
    save_device(d, os.path.join(out, "device.json"))
    with open(os.path.join(out, "params.json"), "w", encoding="utf-8") as f:
        json.dump(M._jsonable(P), f, indent=1, ensure_ascii=False)
    return P


def _ac_default_ports(d, cons, groups):
    """The AC ports: the device's 'ac' block, else the gate (or base, or the
    first terminal) in and the drain / collector out (a one-port when there
    is none)."""
    a = d.get("ac") or {}
    keys = [k for k, _ in groups]
    inp = a.get("inp") if a.get("inp") in keys else None
    if inp is None:
        inp = next((k for k, idx in groups if any(cons[c].bc == 2 for c in idx)), None) \
            or next((k for k in keys if k.lower().startswith(("base", "gate", "anode"))), keys[0])
    out = a.get("out")
    if isinstance(out, str) and (out == getattr(M, "AC_ONEPORT", "(none: one-port)")
                                 or out.strip().lower() in ("none", "one", "oneport", "one-port")):
        return inp, None                          # a one-port chosen in the GUI (or by hand)
    if out not in keys:
        out = next((k for k in keys if k != inp and k.lower().startswith(("drain", "collector"))), None)
    return inp, out


def ac(spec, inp=None, outp=None, f0=None, f1=None, ppd=None, bias=None, sweep=None, out=None, threads=None,
       plot=True, log=None):
    """Small-signal AC analysis (the core's linearised drift-diffusion
    equations with the carriers' storage, Laux 1985) at the device's bias -
    or at every point of a bias sweep 'TERMINAL:V0:V1:N' (f_T and f_max
    against bias).  Ports: input, output (None: a one-port) and every other
    terminal as the common one.  Writes ac.csv (Y of every port at every
    frequency), params.json, ac.png; returns the params."""
    log = log or (lambda *a: None)
    d, src = load_device(spec)
    t, solver, models, T, graded = unpack(d)
    if t.get("mesh") == "tri":
        raise AgentError("small-signal AC needs the rectangular mesh (the coupled Newton's)")
    cons = t["cons"]; groups = M.con_groups(cons); keys = [k for k, _ in groups]
    a = d.get("ac") or {}
    i0, o0 = _ac_default_ports(d, cons, groups)
    inp = inp or i0
    outp = None if (outp or "").lower() in ("none", "one", "oneport", "one-port") else (outp or o0)
    if inp not in keys or (outp is not None and outp not in keys):
        raise AgentError(f"terminals: {', '.join(keys)}")
    f = M.ac_freqs(f0 or float(a.get("f0", 1e3)), f1 or float(a.get("f1", 1e12)), ppd or int(float(a.get("ppd", 4))))
    vapp = [float(c.V) for c in cons]
    if bias:
        for pair in str(bias).split(","):
            if not pair.strip():
                continue
            k, v = pair.split("=", 1); k = k.strip()
            idx = M.group_of(cons, k)
            if not idx:
                raise AgentError(f"--bias: no terminal '{k}' ({', '.join(keys)})")
            for c in idx:
                vapp[c] = float(v)
    pts = [None]
    if sweep:
        try:
            k, v0, v1, n = sweep.split(":"); k = k.strip(); n = int(n)
            sidx = M.group_of(cons, k)
            assert sidx and n >= 1
        except Exception:
            raise AgentError("--sweep TERMINAL:V0:V1:N (e.g. Gate:0.5:2.5:5)")
        pts = [(sidx, float(v)) for v in np.linspace(float(v0), float(v1), n)]
    name = d.get("name") or "device"
    out = out or (_safe(name) + "_ac")
    os.makedirs(out, exist_ok=True)
    if threads:
        M.api_threads(int(threads))
    M.api_unstop()
    log(f"setting up {name} ...")
    tic = time.time()
    M.setup_device(t, solver=solver, models=models, T=T, graded=graded)
    rows = []; Rlast = None; csv_parts = []
    for pt in pts:
        va = list(vapp)
        if pt is not None:
            for c in pt[0]:
                va[c] = pt[1]
        ok, _ = M.run_point(cons, [], None, va)
        lab = "bias point" if pt is None else f"{sweep.split(':')[0]} = {pt[1]:g} V"
        if not ok:
            log(f"{lab}: the DC point did not converge - skipped"); rows.append(dict(bias=lab, converged=False)); continue
        t0 = time.time()
        R = M.run_ac(cons, inp, outp, f)
        if R is None:
            raise AgentError("no coupled Newton for this device (too large for a direct solver)")
        m = R["m"]; Rlast = R
        row = dict(bias=lab, V=None if pt is None else pt[1], converged=True, ac_ok=bool(R["ok"]),
                   seconds=round(time.time() - t0, 2), currents_A={c.label: float(M.api_conI(k)) for k, c in enumerate(cons)})
        if m["kind"] == "two":
            row.update(fT_Hz=m["fT"], fT_extrapolated=m["fT_extrap"], fmax_Hz=m["fmax"], fmax_extrapolated=m["fmax_extrap"],
                       gm_S=m["gm"], gout_S=m["gout"], Cin_F=m["Cin0"], Cout_F=m["Cout0"], Crss_F=m["Crss0"])
        else:
            row.update(C_lowf_F=float(m["C"][0]), C_highf_F=float(m["C"][-1]), G_lowf_S=float(m["G"][0]))
        rows.append(row)
        log(f"{lab}: " + M.ac_summary(R) + f" ({row['seconds']:.1f} s)")
        csv_parts.append(f"# {lab}\n" + M.ac_csv_text(R))
    with open(os.path.join(out, "ac.csv"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(csv_parts))
    P = dict(kind="ac", device=name, source=src, program=M.VERSION, toolkit=AGENT_VERSION, models=models_text(models),
             input=inp, output=outp, common=[k for k in keys if k not in (inp, outp)], f_Hz=[float(x) for x in f],
             points=rows, seconds=round(time.time() - tic, 1), out=os.path.abspath(out),
             note="values per simulated cell; Y[j,i] = dI_j/dV_i (total current into the device); the common terminal "
                  "is AC ground. f_T: |h21| = 1, f_max: U = 1 (extrapolated at -20 dB/decade when outside the range)")
    with open(os.path.join(out, "params.json"), "w", encoding="utf-8") as fh:
        json.dump(P, fh, indent=1, default=float)
    if plot and Rlast is not None:
        try:
            import matplotlib
            from matplotlib.figure import Figure
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            m = Rlast["m"]
            with matplotlib.style.context("default"):
                fig = Figure(figsize=(10, 4), dpi=110); FigureCanvasAgg(fig)
            axs = fig.subplots(1, 2)
            if m["kind"] == "two":
                axs[0].loglog(f, m["h21"], label="|h21|"); axs[0].loglog(f, np.sqrt(np.abs(m["U"])), label="√U")
                axs[0].axhline(1, color="0.5", lw=0.8); axs[0].set_title(f"{inp} → {outp}"); axs[0].legend()
                for y, lb in ((m["Cin"], "C_in"), (m["Cout"], "C_out"), (m["Crss"], "C_rss")):
                    axs[1].semilogx(f, y * 1e15, label=lb)
            else:
                axs[0].loglog(f, m["Z"], label="|Z|"); axs[0].set_title(f"{inp} (one-port)"); axs[0].legend()
                axs[1].semilogx(f, m["C"] * 1e15, label="C")
            axs[1].set_ylabel("fF per cell"); axs[1].legend()
            for ax in axs:
                ax.set_xlabel("f (Hz)"); ax.grid(True, which="both", lw=0.3)
            fig.tight_layout(); fig.savefig(os.path.join(out, "ac.png"), dpi=110)
        except Exception as e:  # pragma: no cover
            log(f"plot: {e}")
    return P


def ac_text(P):
    L = [f"small-signal AC of {P['device']}: {P['input']} → {P['output'] or '(one-port)'}, common "
         f"{'+'.join(P['common'])}; {len(P['f_Hz'])} frequencies {_si(P['f_Hz'][0], 'Hz')} … {_si(P['f_Hz'][-1], 'Hz')}"]
    for r in P["points"]:
        if not r.get("converged"):
            L.append(f"  {r['bias']}: DC point not converged"); continue
        if "fT_Hz" in r:
            L.append(f"  {r['bias']}: f_T {_si(r['fT_Hz'], 'Hz')}{' (extrap.)' if r['fT_extrapolated'] else ''}, "
                     f"f_max {_si(r['fmax_Hz'], 'Hz')}{' (extrap.)' if r['fmax_extrapolated'] else ''}, "
                     f"g_m {_si(r['gm_S'], 'S')}, C_in {_si(r['Cin_F'], 'F')}, C_out {_si(r['Cout_F'], 'F')}, "
                     f"C_rss {_si(r['Crss_F'], 'F')}" + ("" if r["ac_ok"] else "  (some frequencies not converged)"))
        else:
            L.append(f"  {r['bias']}: C {_si(r['C_lowf_F'], 'F')} → {_si(r['C_highf_F'], 'F')}, G {_si(r['G_lowf_S'], 'S')}")
    L.append(f"per simulated cell; files in {P['out']} ({P['seconds']:.0f} s)")
    return "\n".join(L)


def transient_text(P):
    tr = P["transient"]; m = tr["metrics"]; st = tr["stats"]
    out = [f"{P['device']}: {tr['text']} for {M.fmt_time(tr['t_end'])}",
           f"  {st.get('steps', '?')} steps ({st.get('rejected', 0)} rejected), {tr['path']}, {P['seconds']:.1f} s"
           + ("" if m.get("done", True) else "  ⚠ stopped before the end"),
           "  " + M.tr_summary(m)]
    gate = M.tr_gate_driven(m)                   # a gate-driven switch: no diode recovery to report
    if m.get("IF") is not None and not gate:
        out.append(f"  forward current before the turn-off {m['IF']:.4g} A" + (f", di/dt {m['didt'] / 1e6:.3g} A/µs"
                                                                               if m.get("didt") else ""))
    if m.get("no_recovery") and not gate:
        out.append("  no reverse recovery to time: the reverse current stays below 0.5 % of the forward peak")
    if m.get("Erec") is not None and not gate:
        out.append(f"  recovery energy in the device E_rec = {m['Erec'] * 1e6:.4g} µJ")
    if m.get("Qg_curve"):                        # a gate-charge run (a current source into the gate)
        q = [f"Q_g {m['Qg'] * 1e9:.4g} nC at V_GS {m.get('VGSmax', 0):.3g} V"]
        if "Vpl" in m:
            q += [f"Miller plateau {m['Vpl']:.4g} V", f"Q_gs {m['Qgs'] * 1e9:.4g} nC", f"Q_gd {m['Qgd'] * 1e9:.4g} nC"]
        out.append("  gate charge: " + ", ".join(q))
    if gate and not m.get("Qg_curve"):           # a gate-driven switch in the netlist: turn-off, turn-on
        for head, I_, V_, keys in (("turn-off", "Ioff", "Voff", (("Eoff", "E_off", "µJ", 1e6), ("tdoff", "t_d(off)", "ns", 1e9),
                                                                  ("tf", "t_f", "ns", 1e9), ("VDSpk", "V_DS peak", "V", 1.),
                                                                  ("dvdt", "dv/dt", "V/ns", 1e-9))),
                                   ("turn-on", "Ion", "Von", (("Eon", "E_on", "µJ", 1e6), ("tdon", "t_d(on)", "ns", 1e9),
                                                              ("tr", "t_r", "ns", 1e9), ("IDpk", "I_D peak", "A", 1.),
                                                              ("didt", "di/dt", "A/ns", 1e-9)))):
            q = [f"{lab} {m[k] * f:.4g} {u}" for k, lab, u, f in keys if m.get(k) is not None]
            if q and any(m.get(k) is not None for k, _, _, _ in keys[:3]):      # (an event: not a 0.2.9 di/dt alone)
                at = (f" of {m[I_]:.4g} A at {m[V_]:.4g} V" if m.get(I_) is not None and m.get(V_) is not None else "")
                out.append(f"  {head}{at}: " + ", ".join(q))
    Es = {k[2:]: v for k, v in m.items() if k.startswith("E_")}
    if Es:                                       # a netlist: the energy of every element
        out.append("  energy absorbed over the run (negative: delivered): "
                   + ", ".join(f"{k} {v * 1e3:.4g} mJ" for k, v in Es.items())
                   + (f"  (balance {m['Ebal']:.1e})" if m.get("Ebal") is not None else ""))
        Ps = {k[2:]: v for k, v in m.items() if k.startswith("P_")}
        if Ps:
            out.append("  mean power over the last period: " + ", ".join(f"{k} {v:.4g} W" for k, v in Ps.items()))
        for k in [k for k in m if k.startswith("Imean_")]:
            nm = k[6:]
            out.append(f"  {nm}: mean current {m[k]:.4g} A, ripple {m.get('ripple_' + nm, float('nan')):.4g} A (last period)")
    if m.get("steady"):
        sd = st.get("steady") or {}
        no = int(sd.get("out", 1) or 1)
        out.append(f"  stabilized after {m.get('cycles')} cycles" + (f" ({sd.get('jumps')} extrapolations of the load voltage)"
                                                                    if sd.get("jumps") else "")
                   + ("; the numbers are of the cycle recorded after it" if no == 1 else
                      f"; the numbers are of the last of {no} cycles recorded after it") if m.get("stable") else
                   f"  ⚠ NOT stabilized after {m.get('cycles')} cycles (change {m.get('dcyc') or 0:.1e} per cycle): the numbers are "
                   "of a cycle still changing - raise --max-cycles")
    for c in P.get("changes") or []:
        out.append(f"  set {c}")
    out.append(f"  files in {P['out']}")
    return "\n".join(out)


def _plot_transient(path, tt, Vs, V, I, Qn, Qp, met, s, title, m, Vo=None, jumps=None):
    import matplotlib
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    sc, unit = 1., "s"
    for f_, u_ in ((1e3, "ms"), (1e6, "µs"), (1e9, "ns")):
        if tt[-1] * f_ < 2000:
            sc, unit = f_, u_
            if tt[-1] * f_ >= 1:
                break
    with matplotlib.style.context("default"):
        fig = Figure(figsize=(10, 7.2), dpi=110); FigureCanvasAgg(fig)
        axv, axi, axq = fig.subplots(3, 1, sharex=True)
        for ax in (axv, axi, axq):
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            ax.grid(True, color=GRID, lw=0.6); ax.tick_params(labelsize=8, colors=INK2)
        die = "die" if m != 1. else "cell"
        lab = "source current (A)" if s["circ"]["kind"] == "I" else "source (V)"
        if s["circ"]["kind"] == "I":
            axv.plot(tt * sc, V, color=PLOT_COLORS[0], lw=1.8, label=f"V({s['tgt']})")
        else:
            axv.plot(tt * sc, Vs, color=PLOT_COLORS[2], lw=1.2, ls="--", label=lab)
            axv.plot(tt * sc, V, color=PLOT_COLORS[0], lw=1.8, label=f"V({s['tgt']})")
            if Vo is not None and len(Vo) == len(tt) and float(s["circ"].get("C", 0.) or 0.) > 0:
                axv.plot(tt * sc, Vo, color=PLOT_COLORS[3], lw=1.6, label="load (across C)")
                if jumps:                                # the search's extrapolations of the load voltage
                    ix = np.minimum(np.searchsorted(tt, jumps, side="right"), len(tt) - 1)
                    axv.plot(np.asarray(jumps) * sc, Vo[ix], ls="none", marker="v", ms=6, color=PLOT_COLORS[3],
                             mec="black", mew=0.6, label="extrapolated (search)")
        if met.get("t_ss") is not None:
            for ax in (axv, axi, axq):
                ax.axvspan(met["t_ss"] * sc, tt[-1] * sc, color=PLOT_COLORS[1], alpha=0.07, lw=0)
        axv.set_ylabel("V (V)", fontsize=9); axv.legend(fontsize=7, frameon=False)
        axv.set_title("voltages", loc="left", fontsize=10)
        axi.plot(tt * sc, I, color=PLOT_COLORS[1], lw=1.8)
        axi.axhline(0, color=INK2, lw=0.6)
        if met.get("IRM") is not None and met.get("t0") is not None:
            t0, ta = met["t0"], met.get("ta", 0.)
            axi.plot([(t0 + ta) * sc], [met["IRM"]], "o", color=PLOT_COLORS[3], ms=5)
            txt = M.tr_summary({k: met[k] for k in ("IRM", "trr", "Qrr", "S") if k in met})
            axi.annotate(txt, ((t0 + ta) * sc, met["IRM"]), xytext=(8, -4), textcoords="offset points", fontsize=8)
            if met.get("trr"):
                axi.axvspan(t0 * sc, (t0 + met["trr"]) * sc, color=PLOT_COLORS[3], alpha=0.08, lw=0)
        axi.set_ylabel(f"I({s['tgt']}) (A, {die})", fontsize=9)
        axi.set_title("current into the driven terminal" + (f" - η = {met['eta']:.3f} over the last period"
                                                             if "eta" in met else ""), loc="left", fontsize=10)
        axq.plot(tt * sc, (Qp - Qp.min()) * 1e6, color=PLOT_COLORS[4 % len(PLOT_COLORS)], lw=1.6, label="holes")
        axq.plot(tt * sc, (Qn - Qn.min()) * 1e6, color=PLOT_COLORS[5 % len(PLOT_COLORS)], lw=1.2, ls="--", label="electrons")
        axq.set_ylabel(f"stored charge (µC, {die})", fontsize=9); axq.set_xlabel(f"t ({unit})", fontsize=9)
        axq.legend(fontsize=7, frameon=False)
        axq.set_title("charge stored in the device (above its lowest value in the run)", loc="left", fontsize=10)
        fig.suptitle(f"{title} - {M.tr_source_text(s)}", x=0.01, ha="left", fontsize=11)
        fig.savefig(path, facecolor="white", bbox_inches="tight")


def _erfinv(y):
    """Inverse error function (Newton on math.erf), |y| < 1."""
    y = min(max(float(y), -1 + 1e-15), 1 - 1e-15)
    x = 0.
    a = 0.147; ln = math.log(1 - y * y); tt = 2 / (math.pi * a) + ln / 2
    x = math.copysign(math.sqrt(math.sqrt(tt * tt - ln / a) - tt), y)
    for _ in range(4):
        x -= (math.erf(x) - y) / (2 / math.sqrt(math.pi) * math.exp(-x * x))
    return x


def kingston_ts(IF, IR, tau):
    """Storage time of a diode switched abruptly from I_F to a reverse
    current I_R (Kingston 1954): erf(sqrt(t_s/tau)) = I_F/(I_F + I_R)."""
    if not (IF > 0 and IR > 0 and tau > 0):
        return None
    return tau * _erfinv(IF / (IF + IR)) ** 2


def _assess_steady(R, m, st, s):
    """assess(): the stabilized cycles of a transient (--stabilize)."""
    if not m.get("steady"):
        return
    sd = st.get("steady") or {}; ss = s.get("steady") or {}
    tol = float(ss.get("tol", 1e-3) or 1e-3); rt = float(s.get("rtol", 1e-3) or 1e-3)
    jumps = int(sd.get("jumps") or 0); d, est = m.get("dcyc") or 0., m.get("est")
    R.facts.update(stabilized_after_cycles=m.get("cycles"), cycle_change=d, cycle_tolerance=tol)
    if m.get("stable"):
        R.add("ok", "run.steady", f"Stabilized after {m.get('cycles')} cycles: the state at the end of the last cycle "
              f"differs from its start by {d:.1e} (relative to the peaks over the cycle)" + (f", and the distance to the periodic state, estimated from how fast the "
                                             f"changes shrink, is {est:.1e}" if est is not None else "")
              + f" - within {tol:g}."
              + (f"  The load capacitor's voltage was extrapolated {jumps} time(s) (Aitken, from its geometric approach "
                 "at the cycle ends); the cycles after each jump confirmed it." if jumps else "")
              + ("  The numbers are of the cycle" if int(sd.get("out", 1) or 1) == 1 else
                 f"  The numbers are of the last of the {sd.get('out')} cycles")
              + f" recorded from t = {M.fmt_time(m.get('t_ss') or 0.)}.")
    else:
        fix = "More cycles (--max-cycles)"
        if tol < rt:
            fix += (f"; the cycle tolerance {tol:g} is below the step accuracy {rt:g} - two cycles never repeat closer "
                    "than the step control's own noise: --cycle-tol at least the --rtol, or a smaller --rtol")
        R.add("warn", "run.steady", f"Not stabilized after {m.get('cycles')} cycles: the state at the end of the last "
              f"cycle differs from its start by {d:.1e} (relative to the peaks)" + (f", the estimated distance to the periodic state {est:.1e}" if est is not None
                                            else "") + f" (tolerance {tol:g}): the numbers are of a cycle still changing.",
              fix + ".")


def _assess_load(R, m, s):
    """assess(): a load capacitor (and its resistor) in the transient's circuit."""
    c = s.get("circ") or {}; w = s.get("wave") or {}
    Cd = float(c.get("C", 0.) or 0.); Rpd = float(c.get("Rp", 0.) or 0.)
    if not (Cd > 0 and m.get("Vo") is not None):
        return
    T = M.wave_period(w); Vo, rip = m["Vo"], m.get("ripple", 0.)
    R.facts.update(load_voltage=Vo, load_ripple=rip)
    vpk = max(abs(float(w.get("v0", 0.))), abs(float(w.get("v1", 0.))))
    if vpk > 0 and c.get("kind") != "I":
        R.add("info", "physics.load_peak", f"The load capacitor charges to {m.get('Vo_max', Vo):.4g} V at its peak (mean "
              f"{Vo:.4g} V) from a source peak of {vpk:.4g} V: the difference is the device's forward drop and the series "
              "R during the short charging pulses.")
    if Rpd > 0 and T and Vo:
        Il = abs(Vo) / Rpd; est = Il * T / Cd; qr = abs(m.get("Qrr") or 0.) / Cd
        r = rip / (est + qr) if est + qr > 0 else float("nan")
        R.add("ok" if 0.4 <= r <= 1.1 else "info", "physics.ripple", f"Ripple {rip:.3g} V peak to peak at a load current "
              f"of {Il:.3g} A against I_load/(f·C) = {est:.3g} V" + (f" + Q_rr/C = {qr:.3g} V (the reverse-recovery "
                                                                     "charge drawn back out of the capacitor)" if qr else "")
              + f" (ratio {r:.2f}): between the charging pulses the capacitor alone feeds the load, for most of each "
              "period - the longer the device conducts, the smaller the ratio."
              + ("" if r <= 1.1 else "  More than the estimate: the capacitor is not charged every period - the device "
                 "does not conduct in each cycle, or the run is not periodic yet."))
        if m.get("Pload") is not None:
            P = m.get("P")
            R.add("info", "physics.load_power", f"Power into the load resistor {m['Pload']:.4g} W"
                  + (f", in the device {P:.4g} W: {m['Pload'] / (m['Pload'] + P) * 100:.1f} % of the two goes to the "
                     "load (the series R not counted)" if P is not None and P > 0 else "") + ".")
    dr = m.get("drift")
    if dr is not None and m.get("steady") and m.get("stable") and abs(dr) > 10 * float((s.get("steady") or {}).get("tol", 1e-3) or 1e-3):
        R.add("warn", "physics.load_drift", f"The load voltage still changes by {dr * 100:.2g} % over the last cycle: "
              "not yet periodic.", "A tighter --cycle-tol.")
    elif dr is not None and not m.get("steady") and T and abs(dr) > 1e-2:
        R.add("info", "physics.load_drift", f"The load voltage changes by {dr * 100:.2g} % over the last period: the "
              "capacitor is still charging - " + (f"it discharges into the load with R_load·C = {M.fmt_time(Rpd * Cd)} = "
                                                  f"{Rpd * Cd / T:.3g} periods" if Rpd > 0 else "with no load resistor it "
                                                  "only charges")
              + "; the waveforms are of the start-up.", "--stabilize: run until the cycles repeat and take the numbers "
              "from those.")


def _blocking_bv(d):
    """The lowest avalanche breakdown estimate (V; 1-D ionisation integral, check_device) of the device's
    junctions that are not shorted by a contact - for a MOSFET or an IGBT the body / drift junction that
    blocks the drain or collector.  None when no junction has one."""
    try:
        js = check_device(d).facts.get("junctions") or []
    except Exception:
        return None
    bvs = [float(r["BV"]) for r in js if r.get("BV") and not r.get("shorted")]
    return min(bvs) if bvs else None


def _assess_switching(R, d, t, models, m):
    """assess(): a gate-driven switch in a netlist - a MOSFET or an IGBT turned off and on through its gate
    resistor (double-pulse test, resistive load) or fed a gate current (gate charge).  Its current goes to
    zero because the channel turns off: the diode's reverse-recovery checks (Q_rr against the stored charge,
    t_a, softness, t_rr classes) do not apply.  Reports the switching numbers and judges the drain's voltage
    peak against the device's breakdown."""
    igbt = any(str(c.label).lower().startswith(("collector", "emitter")) for c in t["cons"])
    VL, IL = ("V_CE", "I_C") if igbt else ("V_DS", "I_D")
    if m.get("Qg_curve"):
        q = [f"Q_g {m['Qg'] * 1e9:.4g} nC at V_GS {m.get('VGSmax', 0.):.3g} V"]
        if "Vpl" in m:
            q += [f"the Miller plateau at {m['Vpl']:.4g} V", f"Q_gs {m['Qgs'] * 1e9:.4g} nC", f"Q_gd {m['Qgd'] * 1e9:.4g} nC"]
        R.add("info", "physics.gate_charge", "Gate charge (a current into the gate, JESD24-2 style): " + ", ".join(q) + ".")
        return

    def num(v, u, f):
        return M.fmt_time(v) if u == "s" else "%.4g %s" % (v * f, u)

    def part(keys):
        return ", ".join(lab + " " + num(m[k], u, f) for k, lab, u, f in keys if m.get(k) is not None)
    off = part((("tdoff", "t_d(off)", "s", 1.), ("tf", "t_f", "s", 1.), ("Eoff", "E_off", "µJ", 1e6),
                ("dvdt", "dv/dt", "V/ns", 1e-9)))
    on = part((("tdon", "t_d(on)", "s", 1.), ("tr", "t_r", "s", 1.), ("Eon", "E_on", "µJ", 1e6),
               ("didt", "di/dt", "A/ns", 1e-9))) \
        if any(m.get(k) is not None for k in ("tdon", "tr", "Eon")) else ""   # (a 0.2.9 run: di/dt of its turn-off)
    txt = []
    if off:
        txt.append("Turn-off" + (f" of {m['Ioff']:.4g} A at {m['Voff']:.4g} V" if m.get("Ioff") is not None and
                                 m.get("Voff") is not None else "") + f": {off}.")
    if on:
        pk = m.get("IDpk"); Ion = m.get("Ion")
        txt.append("Turn-on" + (f" of {Ion:.4g} A" if Ion is not None else "") + f": {on}"
                   + (f"; {IL} peaks at {pk:.4g} A" + (f", {pk - Ion:.3g} A above the load current - the freewheeling "
                                                      "diode's reverse recovery (and the capacitances' discharge) flows "
                                                      "through the switch as it turns on" if Ion and pk > 1.02 * Ion else "")
                      if pk is not None else "") + ".")
    if txt:
        R.add("info", "physics.switching", " ".join(txt) + f"  The datasheet definitions: t_d(off) from 90 % of V_GS to "
              f"90 % of {IL}, t_f from 90 % to 10 % of {IL}, E_off from 10 % of {VL} to 2 % of {IL}; t_d(on) from 10 % "
              f"of V_GS to 10 % of {IL}, t_r from 10 % to 90 %, E_on from 10 % of {IL} to 2 % of {VL}.  The device's "
              "current goes to zero because its channel turns off, not by a diode's reverse recovery: the recovery "
              "checks (Q_rr, t_a, softness, t_rr) do not apply to it.")
    Vpk, Voff = m.get("VDSpk"), m.get("Voff")
    if Vpk is None:
        return
    aval = bool(models & M.M_II); bv = _blocking_bv(d)
    R.facts.update(breakdown_estimate_V=bv, voltage_peak_V=Vpk)
    head = f"{VL} peaks at {Vpk:.4g} V at the turn-off" + (
        f", {Vpk - Voff:.3g} V above its off-state value {Voff:.4g} V (the stray inductance's L·di/dt while the "
        "current moves over to the diode, and the diode's forward recovery)" if Voff is not None and Vpk > Voff else "")
    fix = ("A slower turn-off (a larger R_G, or more gate-drain capacitance), less stray inductance in the loop, or "
           "an RC snubber across the switch")
    if bv is None:
        R.add("info", "physics.overshoot", head + ".")
    elif Vpk >= bv and not aval:
        R.add("warn", "physics.overshoot_bv", head + f" - above the device's breakdown, about {bv:.3g} V (1-D "
              "ionisation integral of its blocking junction).  Impact ionisation is off, so the simulated device "
              "blocks any voltage; a real one would avalanche and clamp the drain near its breakdown, taking the "
              "stray inductance's energy (an unclamped inductive switching event): the overshoot, E_off and the "
              "ringing after the peak are not those of a real device.",
              fix + "; or impact ionisation on (models: avalanche) to see the clamp.")
    elif Vpk >= 0.85 * bv:
        R.add("info" if aval else "warn", "physics.overshoot_bv", head + f" - {Vpk / bv * 100:.0f} % of the device's "
              f"breakdown estimate, about {bv:.3g} V (1-D ionisation integral; a curved junction edge breaks down "
              "earlier)" + (": impact ionisation is on - if the drain gets there, avalanche clamps it."
                            if aval else ": impact ionisation is off, so an avalanche there would not show."),
              None if aval else fix + ".")
    else:
        R.add("ok", "physics.overshoot", head + f" - below the device's breakdown estimate, about {bv:.3g} V "
              f"({(1 - Vpk / bv) * 100:.0f} % margin).")


def _assess_transient(R, P, d, t, models):
    """assess() for a transient run (semiagent.py transient)."""
    tr = P["transient"]; m = tr.get("metrics") or {}; st = tr.get("stats") or {}; s = tr.get("settings") or {}
    w = s.get("wave") or {}; c = s.get("circ") or {}
    R.facts.update(source=tr.get("text"), end_time=M.fmt_time(tr.get("t_end", 0.)), die_cells=P.get("die_cells"))
    if m.get("done", True):
        R.add("ok", "run.transient", f"Ran to {M.fmt_time(tr.get('t_end', 0.))} in {st.get('steps', '?')} steps "
              f"({st.get('rejected', 0)} rejected; {tr.get('path')}), {P.get('seconds', 0):.1f} s; every step within "
              f"the local error {s.get('rtol', 1e-3):g}.")
    else:
        R.add("error", "run.transient", "The run stopped before its end time (step failures or the step limit): the "
              "numbers below cover only the part computed.", "A looser accuracy (--rtol 1e-2) or a finer mesh; "
              "semiagent.py diagnose for the DC start.")
    _assess_steady(R, m, st, s)
    _assess_load(R, m, s)
    if M.tr_gate_driven(m):                     # a MOSFET / IGBT switched through its gate: no diode recovery
        _assess_switching(R, d, t, models, m)
        return
    lt = tr.get("lifetime")
    if not lt:
        return
    tauHL = lt["tau_n"] + lt["tau_p"]                   # high-injection (ambipolar) SRH lifetime
    R.facts.update(lifetime=f"τn {M.fmt_time(lt['tau_n'])}, τp {M.fmt_time(lt['tau_p'])} in {lt['region']} "
                   f"({lt['material']}, {lt['doping']:.3g} cm⁻³); high injection τ_HL = τn + τp = {M.fmt_time(tauHL)}")
    IF = m.get("IF") or m.get("Imax")
    if m.get("IRM") is not None and IF and IF > 0:
        IRM, Qrr = abs(m["IRM"]), m.get("Qrr")
        a = abs(m.get("didt") or 0.)
        QsF, Qs0 = m.get("QsF"), m.get("Qs0")
        ton = m.get("ton")
        if QsF and ton is not None and ton < 3 * tauHL:
            R.add("info", "physics.storage", f"Stored plasma before the turn-off {QsF * 1e6:.3g} µC at I_F = {IF:.3g} A, "
                  f"after {M.fmt_time(ton)} of forward conduction - "
                  + ("shorter than" if ton < 0.8 * tauHL else ("about" if ton < 1.25 * tauHL else
                                                                f"only {ton / tauHL:.1f} ×"))
                  + f" τ_HL = {M.fmt_time(tauHL)}: "
                  "the plasma has no time to reach its steady state (τ_HL·I_F); it is built from the charge that flowed in "
                  "since the switch-on.")
        elif QsF:                                        # the plasma the run itself stored, steady state
            te = QsF / IF
            if te < 0.7 * tauHL:
                R.add("info", "physics.storage", f"Stored plasma before the turn-off {QsF * 1e6:.3g} µC at I_F = {IF:.3g} A: "
                      f"an effective lifetime Q_F/I_F = {M.fmt_time(te)} against τ_HL = {M.fmt_time(tauHL)} in the drift "
                      "region - part of the forward current recombines in the heavily doped end regions (emitter "
                      "recombination; band-gap narrowing and the short lifetime there), which caps the plasma at high "
                      "current density.")
            else:
                R.add("ok", "physics.storage", f"Stored plasma before the turn-off {QsF * 1e6:.3g} µC = I_F·τ_eff with "
                      f"τ_eff = {M.fmt_time(te)} (charge control: τ_HL = {M.fmt_time(tauHL)} in the drift region).")
        if Qrr is not None and Qs0:
            r = Qrr / Qs0
            if r <= 1.05:
                R.add("ok", "physics.qrr_charge", f"Q_rr = {Qrr * 1e6:.3g} µC is {r * 100:.0f} % of the plasma still "
                      f"stored at the zero crossing ({Qs0 * 1e6:.3g} µC): the rest recombines (τ_HL) or is swept out by "
                      "the growing depletion region after the timing window - the slower the reverse voltage builds up, "
                      "the more recombines.")
            else:
                R.add("warn", "physics.qrr_charge", f"Q_rr = {Qrr * 1e6:.3g} µC exceeds the plasma stored at the zero "
                      f"crossing ({Qs0 * 1e6:.3g} µC) by {(r - 1) * 100:.0f} %: more charge comes back than was stored - "
                      "capacitive (displacement) current inside the window (a fast dV/dt across the junction "
                      "capacitance) is counted in Q_rr.")
        if a > 0 and m.get("ta"):
            r = IRM / (a * m["ta"])
            R.add("ok" if 0.7 <= r <= 1.3 else "info", "physics.ta", f"t_a = {M.fmt_time(m['ta'])}: the current keeps "
                  f"falling at the circuit's di/dt until the junction recovers, so I_RM ≈ di/dt · t_a = "
                  f"{a * m['ta']:.3g} A (simulated {IRM:.3g} A, ratio {r:.2f})." + ("" if 0.7 <= r <= 1.3 else
                  "  The circuit (R, L) slows the current before the peak - the recovery is not di/dt-controlled."))
        if Qrr is not None and m.get("trr"):
            tri = 0.5 * IRM * m["trr"]
            R.add("info", "physics.triangle", f"Triangle estimate ½·I_RM·t_rr = {tri * 1e6:.3g} µC against Q_rr = "
                  f"{Qrr * 1e6:.3g} µC (ratio {Qrr / tri:.2f}; a long soft tail gives > 1).")
        rise = float(w.get("tr", 0.) or 0.)
        if w.get("kind") in ("step", "square", "pulse") and c.get("kind") in ("RL", "V") and rise < 0.05 * tauHL \
                and float(c.get("L", 0.) or 0.) == 0. and m.get("ta"):
            ts = kingston_ts(IF, IRM, tauHL)
            r = m["ta"] / ts if ts else float("nan")
            R.add("ok" if 0.5 <= r <= 2. else "info", "physics.kingston", f"Kingston (abrupt switch-off, "
                  f"erf√(t_s/τ) = I_F/(I_F+I_R)): t_s = {M.fmt_time(ts)} with τ = τ_HL, I_F = {IF:.3g} A, I_R = "
                  f"{IRM:.3g} A; simulated storage phase t_a = {M.fmt_time(m['ta'])} (ratio {r:.2f}).  The model "
                  "ignores the junction capacitance, the plasma's shape and Auger recombination - agreement within "
                  "a factor of two is what to expect.")
        sv = m.get("S")
        if sv is not None and sv == sv:
            kind = "snappy (abrupt current stop: voltage overshoot and ringing with stray inductance)" if sv < 0.5 else \
                ("moderate" if sv < 1. else "soft")
            R.add("info", "physics.softness", f"Softness S = t_b/t_a = {sv:.2f}: {kind}.")
        if m.get("trr"):
            R.add("info", "typical.trr", f"t_rr = {M.fmt_time(m['trr'])} (at {IF:.3g} A"
                  + (f", {a / 1e6:.3g} A/µs" if a else "") + ").  Datasheet classes of silicon power diodes: standard "
                  "rectifiers microseconds, fast recovery ~100-500 ns, ultrafast ~25-100 ns (lifetime killed by Pt or Au "
                  "or irradiation); Schottky and SiC Schottky diodes have no stored minority charge.  t_rr depends on the "
                  "test (I_F, di/dt, V_R, temperature): compare like with like.")
    elif m.get("no_recovery"):
        R.add("ok", "physics.recovery", "No reverse recovery worth timing: the reverse current stays below 0.5 % of the "
              "forward peak - the stored charge is gone (recombined) before the reverse voltage comes.")
    T = M.wave_period(w)
    if T and "eta" in m:
        half = T / 2; r = half / tauHL; eta = m["eta"]
        if eta >= 0.98:
            R.add("ok", "physics.rectifier", f"η = {eta:.3f}: rectifies.  Half period {M.fmt_time(half)} = {r:.3g} τ_HL: "
                  "the stored plasma is a small part of each half-wave's charge.")
        else:
            R.add("warn" if eta < 0.9 else "info", "physics.rectifier", f"η = {eta:.3f}: the reverse half-wave carries "
                  f"{(1 - eta) / (1 + eta) * 100:.0f} % of the forward charge back.  Half period {M.fmt_time(half)} = "
                  f"{r:.3g} τ_HL ({M.fmt_time(tauHL)}): the plasma stored in each forward half-wave has no time to "
                  "recombine, so it flows back - the diode conducts backwards for much of the reverse half-wave until "
                  "the plasma is swept out: the frequency is too high for this lifetime.",
                  "A fast-recovery diode: shorter lifetime (--tau / solver.tau0, e.g. 1e-7: platinum, gold or "
                  "electron irradiation - at the cost of a higher forward voltage), or a Schottky / SiC Schottky diode "
                  "(no stored minority charge).")
        if m.get("P") is not None:
            R.add("info", "physics.power", f"Mean power dissipated in the device over the last period: {m['P']:.4g} W "
                  f"({m.get('E', 0) * 1e6:.3g} µJ per period); recovery losses grow with the frequency.")


# ══════════════════════════════════════════════════════════════════════
#  CATALOGUE: templates, families, what a device is made of
# ══════════════════════════════════════════════════════════════════════
# ── tune and calibrate (E1): search a device's parameters ──────────────────
def _metric(P, name):
    """A number from a run's params (run_device): a dotted path ('metrics.BV',
    'metrics.extras.bjt.beta_max', 'bias_point.I.Drain') or a bare key found
    anywhere in P['metrics'] (first match, depth first).  NaN if absent."""
    cur = P
    if "." in name:
        for part in name.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
                cur = cur[int(part)]
            else:
                cur = None; break
        if cur is not None:
            try:
                return float(cur)
            except (TypeError, ValueError):
                return float("nan")

    def find(o):
        if isinstance(o, dict):
            if name in o and isinstance(o[name], (int, float)) and not isinstance(o[name], bool):
                return float(o[name])
            for v in o.values():
                r = find(v)
                if r is not None:
                    return r
        return None
    r = find(P.get("metrics") or {})
    if r is None:
        r = find(P)
    return float("nan") if r is None else r


def _parse_vary(spec):
    """'path=lo:hi[:log]' -> (path, lo, hi, log)."""
    if "=" not in spec:
        raise AgentError(f"--vary {spec!r}: path=lo:hi[:log]")
    p, r = spec.split("=", 1); parts = r.split(":")
    if len(parts) < 2:
        raise AgentError(f"--vary {spec!r}: path=lo:hi[:log]")
    lo, hi = float(parts[0]), float(parts[1]); lg = len(parts) > 2 and parts[2].strip().lower() == "log"
    if not hi > lo or (lg and lo <= 0):
        raise AgentError(f"--vary {spec!r}: need lo < hi (and lo > 0 for log)")
    return p.strip(), lo, hi, lg


def _parse_target(spec):
    """'metric>=v', 'metric<=v' or 'metric=v' -> (metric, op, v)."""
    m = re.fullmatch(r"\s*([^<>=]+?)\s*(>=|<=|=)\s*([-+0-9.eE]+)\s*", spec)
    if not m:
        raise AgentError(f"--target {spec!r}: metric>=value, metric<=value or metric=value")
    return m.group(1), m.group(2), float(m.group(3))


def _to_u(v, lo, hi, lg):
    return (math.log(v / lo) / math.log(hi / lo)) if lg else (v - lo) / (hi - lo)


def _from_u(u, lo, hi, lg):
    u = min(max(u, 0.), 1.)
    return lo * (hi / lo) ** u if lg else lo + u * (hi - lo)


def tune(spec, vary, targets=(), minimize=None, maximize=None, budget=12, out=None, sweep=True, threads=None, log=None,
         tol=0.01, sets=()):
    """Search the parameters `vary` (path=lo:hi[:log]) of a device for the
    targets (metric>=v, <=v, =v) and the objective (minimize / maximize a
    metric): one parameter with one '=' target - bracketing and secant /
    bisection on the metric; otherwise a penalty objective (the targets'
    relative violations squared, x100) - golden section in one parameter,
    Nelder-Mead in the unit cube (log axes where asked) in more.  Every
    evaluation is a full run (run_device) of the derived device, in its own
    folder under `out`; tune.csv lists them; best.json is the best device.
    Returns a dict (best params, its metrics, evaluations, why it stopped)."""
    log = log or (lambda *a: None)
    V = [_parse_vary(v) for v in vary]
    T = [_parse_target(t) for t in (targets or ())]
    if not V:
        raise AgentError("tune: give at least one --vary path=lo:hi[:log]")
    if not T and not minimize and not maximize:
        raise AgentError("tune: give --target(s) and/or --minimize / --maximize")
    d0, src = load_device(spec)
    name = d0.get("name") or "device"
    out = out or (_safe(name) + "_tune")
    os.makedirs(out, exist_ok=True)
    evals = []; cache = {}
    metr = [t[0] for t in T] + [x for x in (minimize, maximize) if x]

    def run(vals):
        key = tuple(round(v, 12) for v in vals)
        if key in cache:
            return cache[key]
        if len(evals) >= budget:
            raise StopIteration
        sets_ = [f"{p}={v:.6g}" for (p, _, _, _), v in zip(V, vals)]
        d, ch = derive(spec, sets=list(sets) + sets_)
        sub = os.path.join(out, f"eval{len(evals) + 1:02d}")
        t0 = time.time()
        try:
            P = run_device(d, out=sub, sweep=sweep, point=True, threads=threads, plot=False)
            mv = {k: _metric(P, k) for k in metr}
            ok = True
        except Exception as e:                   # (a run that fails counts as infeasible)
            mv = {k: float("nan") for k in metr}; ok = False; P = None
            log(f"  eval {len(evals) + 1}: failed: {e}")
        f = objective(mv)
        rec = dict(n=len(evals) + 1, values=list(vals), sets=sets_, metrics=mv, f=f, ok=ok, seconds=time.time() - t0,
                   folder=sub)
        evals.append(rec); cache[key] = rec
        log(f"  eval {rec['n']}: " + ", ".join(sets_) + " -> " + ", ".join(f"{k} {v:.5g}" for k, v in mv.items())
            + f" (f {f:.4g})")
        return rec

    def objective(mv):
        pen = 0.
        for k, op, v in T:
            x = mv.get(k, float("nan"))
            if x != x:
                return 1e12
            sc = max(abs(v), 1e-30)
            if op == ">=" and x < v: pen += ((v - x) / sc) ** 2
            elif op == "<=" and x > v: pen += ((x - v) / sc) ** 2
            elif op == "=": pen += ((x - v) / sc) ** 2
        f = 100. * pen
        if minimize:
            x = mv.get(minimize, float("nan")); f += x if x == x else 1e12
        if maximize:
            x = mv.get(maximize, float("nan")); f -= x if x == x else -1e12
        return f
    how = ""; stop = "budget"
    try:
        if len(V) == 1 and len(T) == 1 and T[0][1] == "=" and not minimize and not maximize:
            # a root: metric(u) = v - bracket on the ends, then secant safeguarded by bisection
            how = "root (bracketing, secant/bisection)"
            p, lo, hi, lg = V[0]; k, _, v = T[0]
            ua, ub = 0., 1.
            fa = run([_from_u(ua, lo, hi, lg)])["metrics"][k] - v
            fb = run([_from_u(ub, lo, hi, lg)])["metrics"][k] - v
            if not (fa == fa and fb == fb) or fa * fb > 0:
                stop = "the target is not bracketed by the range"
            else:
                side = 0; bis = False
                for _ in range(budget):
                    us = ub - fb * (ub - ua) / (fb - fa) if (fb != fa and not bis) else 0.5 * (ua + ub)
                    if not (min(ua, ub) < us < max(ua, ub)) or abs(us - ua) < 0.05 * abs(ub - ua) or \
                            abs(us - ub) < 0.05 * abs(ub - ua):
                        us = 0.5 * (ua + ub)
                    bis = False
                    r = run([_from_u(us, lo, hi, lg)]); fs = r["metrics"][k] - v
                    if fs != fs or not (min(fa, fb) - 1e-12 <= fs <= max(fa, fb) + 1e-12):
                        # (a run that failed, or a value outside the bracket's - a noisy metric: not trusted,
                        #  the next point by bisection)
                        r["trusted"] = False; bis = True
                        log(f"  eval {r['n']}: {k} outside the bracket's values - not used")
                        continue
                    if abs(fs) <= tol * max(abs(v), 1e-30):
                        stop = f"converged (|{k} - {v:g}| <= {tol:g} relative)"; break
                    if fa * fs < 0:
                        ub, fb = us, fs
                        if side == -1: fa *= 0.5            # (Illinois: no end stays stuck)
                        side = -1
                    else:
                        ua, fa = us, fs
                        if side == 1: fb *= 0.5
                        side = 1
        elif len(V) == 1:
            how = "golden section on the penalty objective"
            p, lo, hi, lg = V[0]; g = (math.sqrt(5.) - 1.) / 2.
            a, b = 0., 1.; c = b - g * (b - a); e = a + g * (b - a)
            fc = run([_from_u(c, lo, hi, lg)])["f"]; fe = run([_from_u(e, lo, hi, lg)])["f"]
            while abs(b - a) > 1e-3:
                if fc <= fe:
                    b, e, fe = e, c, fc; c = b - g * (b - a); fc = run([_from_u(c, lo, hi, lg)])["f"]
                else:
                    a, c, fc = c, e, fe; e = a + g * (b - a); fe = run([_from_u(e, lo, hi, lg)])["f"]
            stop = "converged (the bracket below 0.1 % of the range)"
        else:
            how = "Nelder-Mead on the penalty objective (unit cube)"
            n = len(V); x0 = np.full(n, 0.5)
            simplex = [x0] + [x0 + 0.25 * np.eye(n)[i] for i in range(n)]

            def F(u):
                u = np.clip(u, 0., 1.)
                return run([_from_u(u[i], *V[i][1:]) for i in range(n)])["f"]
            fs = [F(u) for u in simplex]
            for _ in range(10 * budget):
                o = np.argsort(fs); simplex = [simplex[i] for i in o]; fs = [fs[i] for i in o]
                if np.max(np.abs(np.array(simplex[1:]) - simplex[0])) < 1e-3:
                    stop = "converged (the simplex below 0.1 % of the ranges)"; break
                cen = np.mean(simplex[:-1], axis=0); xr = np.clip(cen + (cen - simplex[-1]), 0, 1); fr = F(xr)
                if fr < fs[0]:
                    xe = np.clip(cen + 2. * (cen - simplex[-1]), 0, 1); fe = F(xe)
                    simplex[-1], fs[-1] = (xe, fe) if fe < fr else (xr, fr)
                elif fr < fs[-2]:
                    simplex[-1], fs[-1] = xr, fr
                else:
                    xc = np.clip(cen + 0.5 * (simplex[-1] - cen), 0, 1); fc = F(xc)
                    if fc < fs[-1]:
                        simplex[-1], fs[-1] = xc, fc
                    else:
                        simplex = [simplex[0]] + [simplex[0] + 0.5 * (x - simplex[0]) for x in simplex[1:]]
                        fs = [fs[0]] + [F(x) for x in simplex[1:]]
    except StopIteration:
        stop = f"the budget ({budget} runs)"
    if not evals:
        raise AgentError("tune: no run was made")
    best = min(evals, key=lambda r: (r["f"] if r["f"] == r["f"] else 1e300))
    if how.startswith("root"):
        k, _, v = T[0]
        okr = [r for r in evals if r["metrics"][k] == r["metrics"][k] and r.get("trusted", True)]
        if okr:
            best = min(okr, key=lambda r: abs(r["metrics"][k] - v))
    feas = all((op == ">=" and best["metrics"][k] >= v * (1 - tol)) or (op == "<=" and best["metrics"][k] <= v * (1 + tol))
               or (op == "=" and abs(best["metrics"][k] - v) <= tol * max(abs(v), 1e-30)) for k, op, v in T)
    d, _ = derive(spec, sets=best["sets"])
    save_device(d, os.path.join(out, "best.json"))
    with open(os.path.join(out, "tune.csv"), "w", encoding="utf-8") as f:
        f.write(",".join(["run"] + [p for p, *_ in V] + metr + ["objective", "ok"]) + "\n")
        for r in evals:
            f.write(",".join([str(r["n"])] + [f"{v:.6g}" for v in r["values"]] + [f"{r['metrics'][k]:.6g}" for k in metr]
                             + [f"{r['f']:.6g}", str(r["ok"])]) + "\n")
    res = dict(device=name, source=src, method=how, stop=stop, evaluations=len(evals), budget=budget,
               best=dict(sets=best["sets"], metrics=best["metrics"], objective=best["f"], folder=best["folder"]),
               targets=[dict(metric=k, op=op, value=v) for k, op, v in T], feasible=bool(feas),
               minimize=minimize, maximize=maximize, files=["tune.csv", "best.json"], out=out)
    with open(os.path.join(out, "tune.json"), "w", encoding="utf-8") as f:
        json.dump(M._jsonable(res), f, indent=1, default=str)
    return res


def tune_text(r):
    out = [f"tune {r['device']}: {r['method']} - {r['evaluations']} runs, stopped: {r['stop']}"]
    out.append("  best: " + ", ".join(r["best"]["sets"]) + " -> "
               + ", ".join(f"{k} {v:.5g}" for k, v in r["best"]["metrics"].items()))
    if r["targets"]:
        out.append("  targets " + ("met" if r["feasible"] else "NOT met") + ": "
                   + ", ".join(f"{t['metric']} {t['op']} {t['value']:g}" for t in r["targets"]))
    out.append(f"  files in {r['out']}: tune.csv (every run), best.json (the best device), eval*/ (each run)")
    return "\n".join(out)


def _read_xy(path):
    """Two columns (x, y) of a CSV / whitespace file; a header line is skipped."""
    xs, ys = [], []
    with open(path, encoding="utf-8") as f:
        for ln in f:
            p = [q for q in re.split(r"[,;\s]+", ln.strip()) if q]
            if len(p) < 2:
                continue
            try:
                x, y = float(p[0]), float(p[1])
            except ValueError:
                continue
            xs.append(x); ys.append(y)
    if len(xs) < 3:
        raise AgentError(f"{path}: fewer than 3 data points (two columns: V, I)")
    return np.array(xs), np.array(ys)


def calibrate(spec, data, fit, terminal=None, budget=20, out=None, threads=None, log=None, scale="log"):
    """Fit device parameters (fit: path=lo:hi[:log]) to a measured curve
    (data: V, I columns - the device's sweep terminal or `terminal` swept over
    the data's voltages, its current compared): bounded Levenberg-Marquardt
    on log|I| (scale='log', for currents over decades) or on I (scale='lin'),
    the Jacobian by differences in the parameters' unit coordinates.  Refuses
    fewer points than parameters.  Returns the fitted values with their
    standard errors (from J^T J and the residual variance), the residual and
    the files (calibrate.csv, calib.png when matplotlib draws)."""
    log = log or (lambda *a: None)
    F = [_parse_vary(v) for v in fit]
    Vd, Id = _read_xy(data)
    if len(Vd) <= len(F):
        raise AgentError(f"calibrate: {len(Vd)} points for {len(F)} parameters - give more data")
    d0, src = load_device(spec)
    name = d0.get("name") or "device"
    out = out or (_safe(name) + "_calibrate")
    os.makedirs(out, exist_ok=True)
    sw = d0.get("sweep") or {}
    term = terminal or sw.get("tgt") or sw.get("tkey")
    nev = [0]

    def model(u):
        if nev[0] >= budget:
            raise StopIteration
        nev[0] += 1
        sets = [f"{p}={_from_u(ui, lo, hi, lg):.6g}" for (p, lo, hi, lg), ui in zip(F, u)]
        d, _ = derive(spec, sets=sets)
        t, solver, models, T, graded = unpack(d)
        cons = t["cons"]; g = M.group_of(cons, term) if term else []
        if not g:
            raise AgentError(f"calibrate: the device has no terminal {term!r} (--terminal)")
        M.setup_device(t, solver=solver, models=models, T=T, graded=graded); M.api_resolve()
        I = []
        for v in Vd:
            for c in g:
                M.api_setV(c, float(v))
            M.api_resolve()
            I.append(sum(M.api_conI(c) for c in g))
        I = np.array(I) * float(M.tr_cells((t["Lx"], t["Ly"], t["Lz"]), d.get("power")))
        log(f"  run {nev[0]}: " + ", ".join(sets))
        return I

    def resid(I):
        if scale == "log":
            fl = 1e-3 * np.max(np.abs(Id))
            return np.log(np.maximum(np.abs(I), 1e-30) + fl * 1e-6) - np.log(np.maximum(np.abs(Id), 1e-30) + fl * 1e-6)
        return (I - Id) / max(np.max(np.abs(Id)), 1e-30)
    n = len(F); u = np.full(n, 0.5); lam = 1e-2; stop = "budget"
    try:
        r = resid(model(u)); cost = float(r @ r)
        for it in range(50):
            J = np.zeros((len(r), n))
            for j in range(n):
                du = 1e-3 if u[j] < 0.999 else -1e-3
                u2 = u.copy(); u2[j] += du; J[:, j] = (resid(model(u2)) - r) / du
            A = J.T @ J; gr = J.T @ r
            while True:
                step = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), gr)
                un = np.clip(u + step, 0., 1.)
                if np.max(np.abs(un - u)) < 1e-7:           # (no step left: at the minimum, or on a bound)
                    cn = cost; break
                rn = resid(model(un)); cn = float(rn @ rn)
                if cn < cost:
                    lam = max(lam / 3., 1e-6); break
                lam *= 4.
                if lam > 1e8:
                    break
            if cn >= cost:
                stop = "no further decrease"; break
            dec = (cost - cn) / max(cost, 1e-300); u, r, cost = un, rn, cn
            if dec < 1e-4 or np.max(np.abs(step)) < 1e-4:
                stop = "converged"; break
    except StopIteration:
        stop = f"the budget ({budget} runs)"
    # standard errors in the parameters' own units (from the unit coordinates' covariance)
    dof = max(len(r) - n, 1); s2 = cost / dof
    try:
        cov = np.linalg.inv(J.T @ J) * s2
    except Exception:
        cov = np.full((n, n), np.nan)
    vals = [_from_u(ui, lo, hi, lg) for (p, lo, hi, lg), ui in zip(F, u)]
    errs = []
    for j, (p, lo, hi, lg) in enumerate(F):
        su = math.sqrt(max(cov[j, j], 0.)) if cov[j, j] == cov[j, j] else float("nan")
        errs.append(vals[j] * math.log(hi / lo) * su if lg else (hi - lo) * su)
    at_bound = [bool(ui <= 1e-6 or ui >= 1 - 1e-6) for ui in u]
    cond = float(np.linalg.cond(J.T @ J)) if np.all(np.isfinite(J)) else float("inf")
    res = dict(device=name, source=src, data=data, terminal=term, points=int(len(Vd)), scale=scale, stop=stop,
               runs=nev[0], rms=float(math.sqrt(cost / len(r))),
               fit=[dict(path=p, value=v, stderr=e, at_bound=b) for (p, *_), v, e, b in zip(F, vals, errs, at_bound)],
               ill_conditioned=bool(cond > 1e10), out=out)
    with open(os.path.join(out, "calibrate.json"), "w", encoding="utf-8") as f:
        json.dump(M._jsonable(res), f, indent=1, default=str)
    d, _ = derive(spec, sets=[f"{p}={v:.6g}" for (p, *_), v in zip(F, vals)])
    save_device(d, os.path.join(out, "fitted.json"))
    return res


def calibrate_text(r):
    out = [f"calibrate {r['device']} to {r['data']} ({r['points']} points, {r['scale']} current): {r['runs']} runs, "
           f"stopped: {r['stop']}, rms residual {r['rms']:.3g}"]
    for f in r["fit"]:
        out.append(f"  {f['path']} = {f['value']:.5g} ± {f['stderr']:.2g}" + ("  (at the bound of its range!)"
                                                                            if f["at_bound"] else ""))
    if r["ill_conditioned"]:
        out.append("  ill-conditioned: the data do not decide these parameters separately")
    out.append(f"  files in {r['out']}: calibrate.json, fitted.json (the device with the fitted values)")
    return "\n".join(out)


def list_templates(search=None, group=None):
    out = []
    for cat, names in M.template_groups():
        if group and group.lower() not in cat.lower():
            continue
        for n in names:
            doc = M.template_doc(n)
            if search and not all(w in (n + " " + doc).lower() for w in search.lower().split()):
                continue
            try:
                t = M.TEMPLATES[n]()
                desc = t.get("desc", "")
                sweep = dict(Vs=t["ivS"], Ve=t["ivE"], N=t["ivN"])
            except Exception:
                desc, sweep = "", {}
            out.append(dict(name=n, group=cat, desc=desc, sweep=sweep, doc=doc.split("\n")[0][:200]))
    return out


def describe(spec):
    """A readable account of a device: domain, mesh, regions, contacts, profiles, models, sweep."""
    d, src = load_device(spec)
    t, solver, models, T, graded = unpack(d)
    xs, ys, zs = M.make_grid(t, graded)
    L3 = (t["Lx"], t["Ly"], t["Lz"])
    regs = [dict(i=i, label=r.label, mat=r.mat, type=r.dtype, doping=(None if r.mat in M.INSULATORS else r.doping),
                 box_nm=[[r.x0, r.x1], [r.y0, r.y1], [r.z0, r.z1]], shape=(r.shape.to_dict() if r.shape is not None else None))
            for i, r in enumerate(t["regs"])]
    cons = []
    for i, c in enumerate(t["cons"]):
        e = M.con_extent(c, *L3)
        rec = dict(i=i, label=c.label, net=c.net or None, face=M.Con.FNAME[c.face], type=M.Con.BCNAME[c.bc], V=c.V,
                   extent_nm=[list(e["x"]), list(e["y"]), list(e["z"])])
        if c.bc == 2:
            rec.update(EOT_nm=c.eot(), stack=M.Con.stack_str(c.layers()), metal=c.metal or None, phi_m=_metal_wf(c)[0])
        elif c.metal:
            semi = M.contact_semiconductor(c, t["regs"], L3)
            rec.update(metal=c.metal, barrier_eV=(M.schottky_barrier(c.metal, semi)[0] if semi in M.SEMI_CHI else None))
        cons.append(rec)
    out = dict(name=d.get("name"), source=src, desc=d.get("desc") or (M.template_doc(d["source_template"])
                                                                        if d.get("source_template") else ""),
               domain_nm=list(L3), mesh=dict(type=t.get("mesh", "rect"), base=[t["Nx"], t["Ny"], t["Nz"]],
                                             lines=[len(xs), len(ys), len(zs)], tensor_nodes=len(xs) * len(ys) * len(zs)),
               regions=regs, contacts=cons, groups=[k for k, _ in M.con_groups(t["cons"])],
               implants=[M.obj_dict(im) for im in (t.get("implants") or [])], sheets=[M.obj_dict(s) for s in t.get("sheets", [])],
               defects=len(t.get("defects") or []), models=models_text(models), T=T, sweep=d.get("sweep"),
               power=d.get("power"), agent=d.get("agent"))
    return out


def describe_text(D):
    o = [f"{D['name']}  ({D['source']})", ""]
    if D.get("desc"):
        o += [D["desc"], ""]
    o.append(f"domain {D['domain_nm'][0]:g} × {D['domain_nm'][1]:g} × {D['domain_nm'][2]:g} nm (x × y × z; y = depth), "
             f"{D['mesh']['type']} mesh, base {D['mesh']['base']}, lines {D['mesh']['lines']} = {D['mesh']['tensor_nodes']:,} nodes")
    o.append(f"models: {D['models']}; T = {D['T']:g} K")
    o.append("\nregions (later ones override earlier ones):")
    for r in D["regions"]:
        b = r["box_nm"]
        dop = f"{r['type']} {r['doping']:.3g} cm⁻³" if r["doping"] is not None else "insulator"
        o.append(f"  [{r['i']}] {r['label']:<32} {r['mat']:<7} {dop:<22} x {b[0][0]:g}-{b[0][1]:g}, y {b[1][0]:g}-{b[1][1]:g}, "
                 f"z {b[2][0]:g}-{b[2][1]:g}" + ("  (shaped)" if r["shape"] else ""))
    o.append("\ncontacts:")
    for c in D["contacts"]:
        x = f"  [{c['i']}] {c['label']:<22} {c['type']:<8} {c['face']:<6} V = {c['V']:+g}"
        if c.get("net"):
            x += f"  net {c['net']}"
        if c["type"] == "Gate":
            x += f"  EOT {c['EOT_nm']:.3g} nm ({c['stack']}), φm {c['phi_m']:.2f} eV" + (f" ({c['metal']})" if c.get('metal') else "")
        elif c.get("metal"):
            x += f"  metal {c['metal']}" + (f", φB {c['barrier_eV']:.2f} eV" if c.get("barrier_eV") else "")
        o.append(x)
    for im in D["implants"]:
        o.append(f"  profile {im['label']}: {im['dtype']} {im['kind']} peak {im['peak']:.3g}, Lv {im['Lv']:g} nm, face {im['face']}")
    if D["sheets"]:
        o.append(f"  {len(D['sheets'])} interface sheet charge(s)")
    if D["defects"]:
        o.append(f"  {D['defects']} defect(s)")
    sw = D.get("sweep") or {}
    if sw:
        o.append(f"\nsweep: {sw.get('tgt')} {sw.get('Vs')} → {sw.get('Ve')} V, {sw.get('N')} points"
                 + (f", floating {sw.get('flt')}" if sw.get("flt") not in (None, "", "(none)") else "")
                 + (", with C-V" if sw.get("cap") else ""))
    o.append(f"terminals (nets): {', '.join(D['groups'])}")
    return "\n".join(o)


def info():
    import platform
    import matplotlib
    return dict(semisim=M.VERSION, toolkit=AGENT_VERSION, core=M._SO, python=platform.python_version(),
                numpy=np.__version__, matplotlib=matplotlib.__version__,
                omp_threads=os.environ.get("OMP_NUM_THREADS"), cpus=os.cpu_count(), templates=len(M.TEMPLATES),
                families=list(FAMILIES), free_memory=_si(M._ram_bytes(), "B"))


# ══════════════════════════════════════════════════════════════════════
#  COMMAND LINE
# ══════════════════════════════════════════════════════════════════════
def _parse_points(txt):
    """'x,y,z; x,y,z; ...' (nm) -> [[x, y, z], ...]."""
    pts = []
    for q in str(txt).replace("\n", ";").split(";"):
        q = q.strip()
        if not q:
            continue
        v = [float(a) for a in q.replace(" ", ",").split(",") if a.strip()]
        if len(v) != 3:
            raise AgentError(f"a path point needs x, y, z (nm): '{q}'")
        pts.append(v)
    return pts


def hot_device(spec, gate=None, drain=None, bias=None, age=None, monitor=None, K=None, n=None, reverse=True,
               out=None, threads=None, log=None):
    """0.3.1: hot carriers of a planar MOSFET (semihot): the lucky-electron
    gate current and substrate-current estimate at the device's bias (or
    --bias), and with age='t1,t2,...' (s) hot-carrier ageing at that bias as
    the stress: interface traps at the drain end, the monitor transfer curve
    (monitor 'V_D,V_G0,V_G1,N') solved again after each time, dV_th, dg_m
    and the lifetime.  out: a CSV of the degradation (with age)."""
    import semihot as HC
    log = log or (lambda *a: None)
    d, src = load_device(spec)
    t, solver, models, T, graded = unpack(d)
    cons = t["cons"]
    if bias:
        groups = [k for k, _ in M.con_groups(cons)]
        for pair in bias.split(","):
            k, v = [x.strip() for x in pair.split("=")]
            hit = [c for c in cons if c.label == k or (c.net and c.net == k)]
            if not hit:
                raise AgentError(f"no contact or net '{k}' ({', '.join(groups)})")
            for c in hit:
                c.V = float(v)
    groups = M.con_groups(cons)
    if gate is None:
        g = [k for k, idx in groups if all(cons[c].bc == 2 and cons[c].face == 2 for c in idx)]
        if not g:
            raise AgentError("no gate on the top face (y = 0): the hot-carrier model needs a planar MOSFET")
        gate = g[0]
    if drain is None:
        o = [(k, idx) for k, idx in groups if all(cons[c].bc != 2 and cons[c].face != 3 for c in idx)]
        if not o:
            raise AgentError("no drain contact on the device")
        drain = max(o, key=lambda q: abs(np.mean([cons[c].V for c in q[1]])))[0]
    gi = M.group_of(cons, gate); di = M.group_of(cons, drain)
    if not gi or not di:
        raise AgentError(f"gate '{gate}' or drain '{drain}' is not a contact or net ({', '.join(k for k, _ in groups)})")
    if threads:
        M.api_threads(int(threads))
    VG = float(np.mean([cons[c].V for c in gi])); VD = float(np.mean([cons[c].V for c in di]))
    L3 = (t["Lx"], t["Ly"], t["Lz"])
    res = dict(device=d.get("name"), source=src, gate=gate, drain=drain, VG=VG, VD=VD)
    if not age:
        log(f"solving the bias point of {d.get('name') or 'device'} ...")
        M.api_unstop()
        M.setup_device(t, solver=solver, models=models, T=T, graded=graded)
        ok, _ = M.run_point(cons, [], None, [float(c.V) for c in cons])
        s = M.pull(); s["dev"] = dict(regs=t["regs"], cons=cons, L=L3)
        r = HC.lucky(s, cons, drain=drain, gate=gi[0])
        res.update(converged=bool(ok), Ig_A=r["Ig"], ID_A=r["ID"], Isub_est_A=r["Isub"],
                   Isub_bulk_A=None if r["Isub_sim"] != r["Isub_sim"] else r["Isub_sim"], Em_Vcm=r["Em"],
                   x_Em_nm=r["x_Em"], dV_max=r["dVm"], below_barrier=r["below"], carrier=r["carrier"],
                   text=HC.lucky_text(r, t["Lz"]))
        return res
    times = sorted(float(x) for x in re.split(r"[,;\s]+", str(age).strip()) if x)
    if not times or times[0] <= 0:
        raise AgentError("--age: stress times in seconds, e.g. 100,1000,1e4")
    if monitor:
        mv = [float(x) for x in re.split(r"[,;\s]+", monitor.strip()) if x]
        if len(mv) != 4:
            raise AgentError("--monitor: V_D,V_G0,V_G1,N, e.g. 0.05,0,1.2,13")
        mon = (mv[0], mv[1], mv[2], int(mv[3]))
    else:
        sg = -1. if VD < 0 else 1.
        mon = (0.05 * sg, 0., sg * max(abs(VG), 1.), 13)
    A = HC.ageing(t, solver, models, T, graded, gate, drain, (VG, VD), mon, times,
                  K=HC.K_IT if K is None else float(K), n=HC.N_IT if n is None else float(n), reverse=reverse,
                  log=lambda m: log(m.splitlines()[0]))
    r = A["lucky"]
    rows = [dict(t_s=q["t"], Nit_max_cm2=q["Nit_max"], dVth_V=q["dVth"], dgm_rel=q["dgm"]) for q in A["rows"]]
    if out:
        with open(out, "w", encoding="utf-8", newline="") as f:
            f.write(f"# SemiSim 3D hot-carrier ageing: {d.get('name') or 'device'}, stress V_G={VG:g} V V_D={VD:g} V, "
                    f"monitor {mon}, K={A['K']:g} n={A['n']:g}\n")
            f.write("t_s,Nit_max_cm2,dVth_V,dgm_rel\n")
            for q in rows:
                f.write(f"{q['t_s']:.6g},{q['Nit_max_cm2']:.6g},{q['dVth_V']:.6g},{q['dgm_rel']:.6g}\n")
    res.update(converged=bool(r.get("stress_ok", True)), Ig_A=r["Ig"], ID_A=r["ID"], Isub_est_A=r["Isub"],
               Em_Vcm=r["Em"], monitor=list(mon), reverse=bool(reverse), Vth0_V=A["fresh"]["Vth"],
               gm0_S=A["fresh"]["gm"], rows=rows, lifetime_s=None if A["lifetime"] != A["lifetime"] else A["lifetime"],
               lifetime_gm_s=None if A["lifetime_gm"] != A["lifetime_gm"] else A["lifetime_gm"],
               csv=os.path.abspath(out) if out else None, text=HC.ageing_text(A) + "\n\n" + HC.lucky_text(r, t["Lz"]))
    return res


def cut_device(spec, path=None, name=None, straight=False, bias=None, out=None, threads=None, log=None):
    """0.3.1: solve a device's bias point and sample it along a path (a
    polyline or a smooth curve through points, nm) - the Bands tab's Path mode
    without a window.  The path comes from --path or from the device's saved
    paths (the first, or the one named).  Writes a CSV (distance along the
    path, the point, its region, Ec, Ev, Efn, Efp, phi, n, p, net doping,
    |E|, the field along the path, the critical field) and returns a summary
    with the field-line breakdown estimate."""
    log = log or (lambda *a: None)
    d, src = load_device(spec)
    t, solver, models, T, graded = unpack(d)
    cons = t["cons"]
    if bias:
        groups = [k for k, _ in M.con_groups(cons)]
        for pair in bias.split(","):
            k, v = [x.strip() for x in pair.split("=")]
            hit = [c for c in cons if c.label == k or (c.net and c.net == k)]
            if not hit:
                raise AgentError(f"no contact or net '{k}' ({', '.join(groups)})")
            for c in hit:
                c.V = float(v)
    saved = d.get("paths") or []
    if path:
        pts = _parse_points(path); pname = "path"; smooth = not straight
    else:
        if not saved:
            raise AgentError("no path: give --path 'x,y,z; x,y,z; ...' (nm) or save one with the device "
                             "(Bands tab → Path, then File → Save device)")
        q = next((q for q in saved if q.get("name") == name), None) if name else saved[0]
        if q is None:
            raise AgentError(f"no saved path '{name}' ({', '.join(str(x.get('name')) for x in saved)})")
        pts = [list(map(float, pt)) for pt in q.get("pts") or []]; pname = q.get("name") or "path"
        smooth = bool(q.get("smooth", True)) and not straight
    if len(pts) < 2:
        raise AgentError("a path needs 2 points or more")
    L3 = (t["Lx"], t["Ly"], t["Lz"])
    for pt in pts:
        if not all(-1e-6 <= pt[i] <= L3[i] + 1e-6 for i in range(3)):
            raise AgentError(f"path point {pt} lies outside the device (0..{L3[0]:g}, 0..{L3[1]:g}, 0..{L3[2]:g} nm)")
    if threads:
        M.api_threads(int(threads))
    flt = []
    sw = d.get("sweep") or {}
    fkey = sw.get("flt")
    if fkey not in (None, "", "(none)"):
        flt = M.group_of(cons, fkey)
    log(f"solving the bias point of {d.get('name') or 'device'} ...")
    M.api_unstop()
    M.setup_device(t, solver=solver, models=models, T=T, graded=graded)
    ok, Vx = M.run_point(cons, flt, None, [float(c.V) for c in cons])
    s = M.pull(); s["dev"] = dict(regs=t["regs"], cons=cons, L=L3); s["T"] = T
    pc = M.path_cut(s, pts, smooth)
    Ex, Ey, Ez = M.efield(s); Em = np.sqrt(Ex ** 2 + Ey ** 2 + Ez ** 2)
    v = lambda F: M.path_values(s, pc, F)
    exs, eys, ezs = v(Ex), v(Ey), v(Ez); Tn = pc["t"]
    cols = dict(s_nm=pc["s"], x_nm=pc["P"][:, 0], y_nm=pc["P"][:, 1], z_nm=pc["P"][:, 2],
                Ec_eV=v(s["Ec"]), Ev_eV=v(s["Ev"]), Efn_eV=v(s["Efn"]), Efp_eV=v(s["Efp"]), phi_V=v(s["phi"]),
                n_cm3=v(s["n"]), p_cm3=v(s["p"]), Nnet_cm3=v(s["Nnet"]), E_Vcm=v(Em),
                E_along_Vcm=exs * Tn[:, 0] + eys * Tn[:, 1] + ezs * Tn[:, 2], Ecrit_Vcm=v(M.crit_map(s, T)))
    regs = t["regs"]; own = pc["own"]
    reg = [regs[k].label if (own is not None and 0 <= k < len(regs)) else "" for k in (own if own is not None else [-1] * len(pc["s"]))]
    out = out or (_safe(d.get("name") or "device") + "_cut.csv")
    with open(out, "w", encoding="utf-8", newline="") as f:
        f.write("# SemiSim 3D path cut: " + (d.get("name") or "device") + f", path '{pname}' "
                + ("smooth" if smooth else "straight") + ", points (nm) "
                + "; ".join(",".join(f"{c:g}" for c in pt) for pt in pts) + "\n")
        f.write("# bias " + ", ".join(f"{c.label}={c.V:g} V" for c in cons) + f", {'converged' if ok else 'NOT converged'}\n")
        f.write(",".join(list(cols) + ["region"]) + "\n")
        for i in range(len(pc["s"])):
            f.write(",".join(f"{cols[k][i]:.6g}" for k in cols) + "," + reg[i].replace(",", " ") + "\n")
    r = M.field_line_bv(s, T)
    with np.errstate(all="ignore"):
        Ecv = cols["Ec_eV"]; k = int(np.nanargmax(np.nan_to_num(cols["E_Vcm"], nan=-1.)))
        ratio = cols["E_Vcm"] / cols["Ecrit_Vcm"]
    res = dict(device=d.get("name"), source=src, converged=bool(ok), path=pname, smooth=smooth, points=pts,
               length_nm=float(pc["s"][-1]), samples=int(len(pc["s"])), csv=os.path.abspath(out),
               Ec_min_eV=float(np.nanmin(Ecv)) if np.isfinite(Ecv).any() else None,
               Ec_max_eV=float(np.nanmax(Ecv)) if np.isfinite(Ecv).any() else None,
               E_peak_Vcm=float(cols["E_Vcm"][k]), E_peak_at_nm=float(pc["s"][k]),
               E_over_Ecrit_max=float(np.nanmax(ratio)) if np.isfinite(ratio).any() else None,
               regions=[x for i, x in enumerate(reg) if x and (i == 0 or reg[i - 1] != x)],
               field_line=({k2: (float(v2) if isinstance(v2, (float, np.floating)) else v2)
                            for k2, v2 in r.items() if k2 in ("Epk", "Ecrit", "I", "k", "drop", "drop_bd", "mat")}
                           if r else None),
               field_line_text=M.field_bv_text(r))
    return res


def cut_text(R):
    t = [f"{R['device']}: path '{R['path']}' ({'smooth' if R['smooth'] else 'straight'}), {R['length_nm']:.1f} nm, "
         f"{R['samples']} samples, bias point {'converged' if R['converged'] else 'NOT converged'}",
         "  regions along it: " + " → ".join(R["regions"])]
    if R["Ec_min_eV"] is not None:
        t.append(f"  Ec from {R['Ec_min_eV']:.3f} to {R['Ec_max_eV']:.3f} eV")
    t.append(f"  peak |E| {R['E_peak_Vcm']:.3g} V/cm at {R['E_peak_at_nm']:.1f} nm"
             + (f", {100 * R['E_over_Ecrit_max']:.0f} % of the critical field at most" if R["E_over_Ecrit_max"] else ""))
    if R["field_line_text"]:
        t.append("  " + R["field_line_text"])
    t.append(f"  wrote {R['csv']}")
    return "\n".join(t)


def _emit(obj, as_json, text):
    if as_json:
        print(json.dumps(M._jsonable(obj), indent=1, ensure_ascii=False, default=str))
    else:
        print(text)


def _family_args(fam, extra):
    """'--key value' pairs after `new FAMILY` -> typed parameters."""
    spec = {k: (tp, dflt, hlp) for k, tp, dflt, hlp in FAMILIES[fam]["params"]}
    out = {}; i = 0
    while i < len(extra):
        a = extra[i]
        if not a.startswith("--"):
            raise AgentError(f"unexpected '{a}' (parameters are --name value)")
        key = a[2:]
        if "=" in key:
            key, val = key.split("=", 1); i += 1
        else:
            if i + 1 >= len(extra):
                raise AgentError(f"--{key} needs a value")
            val = extra[i + 1]; i += 2
        if key not in spec:
            raise AgentError(f"{fam}: no parameter '{key}' (parameters: {', '.join(spec)})")
        tp = spec[key][0]
        try:
            out[key] = tp(val) if tp is not str else val
        except ValueError:
            raise AgentError(f"--{key}: expected a {tp.__name__}, got {val!r}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="semiagent.py", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("info", help="program, core and environment")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("templates", help="the template library")
    s.add_argument("--search"); s.add_argument("--group"); s.add_argument("--json", action="store_true")
    s = sub.add_parser("show", help="what a device is made of")
    s.add_argument("device"); s.add_argument("--json", action="store_true")
    s = sub.add_parser("families", help="parametric device families for 'new'")
    s.add_argument("family", nargs="?"); s.add_argument("--json", action="store_true")
    s = sub.add_parser("new", help="a device from a family: new FAMILY --param value ... -o file.json")
    s.add_argument("family"); s.add_argument("-o", "--out"); s.add_argument("--json", action="store_true")
    s.add_argument("--check", action="store_true", help="run the physics check on it")
    s = sub.add_parser("derive", help="a device from a template / file with edits")
    s.add_argument("device"); s.add_argument("--set", action="append", default=[], metavar="PATH=VALUE")
    s.add_argument("--material", metavar="A=B[,C=D]"); s.add_argument("--bias", metavar="TERMINAL=V[,...]")
    s.add_argument("--sweep", metavar="tgt=..,Vs=..,Ve=..,N=..")
    s.add_argument("--scale-mesh", type=float); s.add_argument("--name"); s.add_argument("--desc")
    s.add_argument("-o", "--out"); s.add_argument("--json", action="store_true"); s.add_argument("--check", action="store_true")
    s = sub.add_parser("check", help="physics check before a run (nothing is solved)")
    s.add_argument("device"); s.add_argument("--json", action="store_true"); s.add_argument("--quiet", action="store_true")
    s = sub.add_parser("run", help="solve: bias point and sweep; results file, CSV, plot")
    s.add_argument("device"); s.add_argument("--out"); s.add_argument("--no-sweep", action="store_true")
    s.add_argument("--no-point", action="store_true"); s.add_argument("--amr", action="store_true")
    s.add_argument("--cap", action="store_true"); s.add_argument("--threads", type=int)
    s.add_argument("--cap-f", type=float, metavar="HZ",
                   help="with --cap: the capacitances at this frequency (small-signal AC, a high-frequency C-V) "
                        "instead of quasi-static")
    s.add_argument("--no-plot", action="store_true"); s.add_argument("--json", action="store_true")
    s.add_argument("--assess", action="store_true", help="assess the results afterwards")
    s.add_argument("--method", choices=M.DC_METHODS, help="the solver (default: the device's, normally auto)")
    s.add_argument("--selfheat", metavar="SINKS",
                   help="self-heating of the bias point: the heat-sink contacts with their R_th in K cm^2/W, "
                        "e.g. 'Drain=0' or 'Drain=0,Gate=5' (phase 1: heat map + lumped temperature feedback)")
    s = sub.add_parser("cut", help="the bias point sampled along a path (bands, field, densities) -> CSV")
    s.add_argument("device"); s.add_argument("--path", metavar="'x,y,z; x,y,z; ...'",
                                             help="points of the path (nm); default: the device's saved path")
    s.add_argument("--name", help="which saved path (default: the first)")
    s.add_argument("--straight", action="store_true", help="straight segments (default: a smooth curve)")
    s.add_argument("--bias", metavar="TERMINAL=V[,...]"); s.add_argument("--out", metavar="FILE.csv")
    s.add_argument("--threads", type=int); s.add_argument("--json", action="store_true")
    s = sub.add_parser("hot", help="hot carriers of a planar MOSFET: lucky-electron gate current, substrate "
                                   "current; with --age, ageing (interface traps, dV_th, dg_m, lifetime)")
    s.add_argument("device"); s.add_argument("--bias", metavar="TERMINAL=V[,...]",
                                             help="the bias (the stress with --age); default: the device's")
    s.add_argument("--gate"); s.add_argument("--drain")
    s.add_argument("--age", metavar="T1,T2,...", help="stress times in s: run the ageing")
    s.add_argument("--monitor", metavar="VD,VG0,VG1,N", help="the monitor transfer curve (default 0.05,0,V_G,13)")
    s.add_argument("--forward", action="store_true", help="forward monitor (default: source and drain swapped)")
    s.add_argument("--K", type=float, help="damage prefactor (default 4e11)"); s.add_argument("--n", type=float)
    s.add_argument("--out", metavar="FILE.csv"); s.add_argument("--threads", type=int); s.add_argument("--json", action="store_true")
    s = sub.add_parser("assess", help="judge a run against theory and typical values")
    s.add_argument("run"); s.add_argument("--json", action="store_true"); s.add_argument("--quiet", action="store_true")
    s = sub.add_parser("diagnose", help="why a device does not converge, and a fix")
    s.add_argument("device"); s.add_argument("--sweep", action="store_true"); s.add_argument("--budget", type=float, default=120.)
    s.add_argument("--threads", type=int); s.add_argument("--json", action="store_true")
    s.add_argument("--method", choices=M.DC_METHODS, help="the solver (default: the device's, normally auto)")
    s = sub.add_parser("grid", help="a comparison grid (Analysis → Compare devices)")
    s.add_argument("device"); s.add_argument("--vary", required=True, metavar="PATH=v1,v2,..")
    s.add_argument("--vary2", metavar="PATH=v1,v2,.."); s.add_argument("--title"); s.add_argument("-o", "--out")
    s.add_argument("--auto-bv", action="store_true",
                   help="make each cell's sweep a breakdown sweep (reverse, to 1.15 x its estimated BV, avalanche on)")
    s.add_argument("--run", action="store_true"); s.add_argument("--threads", type=int); s.add_argument("--json", action="store_true")
    s = sub.add_parser("grid-run", help="solve the missing cells of a comparison grid")
    s.add_argument("file"); s.add_argument("--force", action="store_true"); s.add_argument("--threads", type=int)
    s.add_argument("--json", action="store_true")
    s.add_argument("--method", choices=M.DC_METHODS, help="the solver (default: each cell's, normally auto)")
    s = sub.add_parser("transient", help="time-domain run (the core's transient solver): reverse recovery, "
                                         "switching, rectification vs frequency")
    s.add_argument("device")
    s.add_argument("--terminal", help="the driven terminal or net (default: the device's transient block)")
    s.add_argument("--shape", choices=[k for k, _ in M.TR_WAVES])
    s.add_argument("--low", type=float, help="low level / value before a step (V; A for a current source)")
    s.add_argument("--high", type=float, help="high level / value after a step")
    s.add_argument("--freq", type=float); s.add_argument("--duty", type=float, help="fraction or %%")
    s.add_argument("--rise", type=float); s.add_argument("--fall", type=float)
    s.add_argument("--delay", type=float); s.add_argument("--width", type=float)
    s.add_argument("--pwl", help="'t,v; t,v; ...' (s, V)")
    s.add_argument("--circuit", help="RL (source + series R, L; default), V (no R), I (current source), net (netlist)")
    s.add_argument("--netlist", help="a circuit netlist file (SPICE-like, die values; Help → Circuit netlist) - the "
                                     "device's terminals on its nodes: several terminals, L, C, diodes, switches, motor")
    s.add_argument("--R", type=float, help="series resistance (Ω, die)"); s.add_argument("--L", type=float, help="series inductance (H, die)")
    s.add_argument("--C", type=float, help="load capacitor in series with the terminal (F, die; starts discharged; "
                                           "0 = none) - a smoothing capacitor")
    s.add_argument("--Rload", type=float, help="resistance across the load capacitor (Ω, die; 0 = none)")
    s.add_argument("--periods", type=float); s.add_argument("--t-end", type=float, dest="t_end")
    s.add_argument("--stabilize", action="store_true", default=None,
                   help="periodic source: run cycle after cycle until each repeats the one before, then record the "
                        "stabilized cycles (the numbers, plot and files are of those)")
    s.add_argument("--cycle-tol", type=float, dest="cycle_tol",
                   help="stabilized: the largest change between two cycles, relative to the peaks (default 1e-3)")
    s.add_argument("--max-cycles", type=int, dest="max_cycles", help="stabilized: at most this many cycles (default 100)")
    s.add_argument("--record-cycles", type=int, dest="record_cycles",
                   help="stabilized: cycles recorded after it is stable (default 1)")
    s.add_argument("--no-accel", action="store_false", dest="accel", default=None,
                   help="stabilized: plain cycling - no extrapolation of the load capacitor's voltage")
    s.add_argument("--rtol", type=float, help="local error per step (default 1e-3)")
    s.add_argument("--light-pulse", dest="light_pulse",
                   help="switch the device's light (its 'light' block, on) during the run: 'delay, rise, width, fall' "
                        "(s; a fifth number, Hz, repeats it) - a photodiode's response; 'off' removes it")
    s.add_argument("--tau", type=float, help="SRH lifetime of every semiconductor (s; solver.tau0)")
    s.add_argument("--area", type=float, help="die area (mm²): currents, R and L are die values")
    s.add_argument("-o", "--out"); s.add_argument("--threads", type=int); s.add_argument("--no-plot", action="store_true")
    s.add_argument("--json", action="store_true"); s.add_argument("--assess", action="store_true")
    s.add_argument("--method", choices=M.DC_METHODS, help="the solver (default: the device's, normally auto)")
    s = sub.add_parser("ac", help="small-signal AC: Y-parameters, f_T, f_max, C(f) at a bias (or along a bias sweep)")
    s.add_argument("device"); s.add_argument("--in", dest="inp", help="input terminal (default: the gate / base)")
    s.add_argument("--out-terminal", dest="outp", help="output terminal (default: drain / collector; 'none': one-port)")
    s.add_argument("--f0", type=float, help="first frequency (Hz, default 1e3)")
    s.add_argument("--f1", type=float, help="last frequency (Hz, default 1e12)")
    s.add_argument("--ppd", type=int, help="points per decade (default 4)")
    s.add_argument("--bias", metavar="TERMINAL=V[,...]", help="contact voltages to use instead of the device's")
    s.add_argument("--sweep", metavar="TERMINAL:V0:V1:N", help="the analysis at every point of a bias sweep (f_T vs bias)")
    s.add_argument("-o", "--out"); s.add_argument("--threads", type=int); s.add_argument("--no-plot", action="store_true")
    s.add_argument("--json", action="store_true")
    s = sub.add_parser("tune", help="search parameters for targets: --vary path=lo:hi[:log] --target 'BV>=600'")
    s.add_argument("device"); s.add_argument("--vary", action="append", default=[], metavar="PATH=LO:HI[:log]")
    s.add_argument("--target", action="append", default=[], metavar="METRIC>=V|<=V|=V")
    s.add_argument("--minimize", metavar="METRIC"); s.add_argument("--maximize", metavar="METRIC")
    s.add_argument("--budget", type=int, default=12, help="the most runs (default 12)")
    s.add_argument("--tol", type=float, default=0.01, help="an '=' target's relative tolerance (default 0.01)")
    s.add_argument("--point", action="store_true", help="bias point only (no sweep) - for bias-point metrics")
    s.add_argument("--set", action="append", default=[], metavar="PATH=VALUE",
                   help="an edit applied to every run (e.g. sweep.N=241: a finer sweep resolves BV better)")
    s.add_argument("-o", "--out"); s.add_argument("--threads", type=int); s.add_argument("--json", action="store_true")
    s = sub.add_parser("calibrate", help="fit parameters to a measured I-V: --data v_i.csv --fit path=lo:hi[:log]")
    s.add_argument("device"); s.add_argument("--data", required=True, help="two columns: V, I (A, die)")
    s.add_argument("--fit", action="append", default=[], metavar="PATH=LO:HI[:log]")
    s.add_argument("--terminal", help="the swept terminal (default: the device's sweep terminal)")
    s.add_argument("--scale", choices=["log", "lin"], default="log", help="compare log|I| (default) or I")
    s.add_argument("--budget", type=int, default=20, help="the most runs (default 20)")
    s.add_argument("-o", "--out"); s.add_argument("--threads", type=int); s.add_argument("--json", action="store_true")
    s = sub.add_parser("waveform", help="EXPERIMENTAL quasi-static response to V(t) on one terminal")
    s.add_argument("device"); s.add_argument("--terminal", required=True)
    s.add_argument("--shape", default="sine", choices=["sine", "square", "pulse", "triangle", "pwl"])
    s.add_argument("--offset", type=float, default=0.); s.add_argument("--amplitude", type=float, default=0.5)
    s.add_argument("--freq", type=float, default=1e3); s.add_argument("--cycles", type=float, default=1.)
    s.add_argument("--points", type=int, default=48); s.add_argument("--phase", type=float, default=0.)
    s.add_argument("--duty", type=float, default=0.5); s.add_argument("--rise", type=float, default=0.05)
    s.add_argument("--pwl", help="'t:v,t:v,...' (s:V)"); s.add_argument("--tend", type=float)
    s.add_argument("--out"); s.add_argument("--threads", type=int); s.add_argument("--json", action="store_true")
    args, extra = ap.parse_known_args(argv)
    if extra and args.cmd != "new":
        ap.error(f"unrecognised arguments: {' '.join(extra)}")
    global SOLVER_METHOD
    if getattr(args, "method", None):
        SOLVER_METHOD = args.method
    say = (lambda *a: print(*a, file=sys.stderr, flush=True))
    try:
        if args.cmd == "info":
            I = info(); _emit(I, args.json, "\n".join(f"{k}: {v}" for k, v in I.items()))
        elif args.cmd == "templates":
            L = list_templates(args.search, args.group)
            txt = []; cat = None
            for r in L:
                if r["group"] != cat:
                    cat = r["group"]; txt.append(f"\n{cat}")
                txt.append(f"  {r['name']:<52} {r['desc'][:90]}")
            _emit(L, args.json, "\n".join(txt).strip() + f"\n\n{len(L)} template(s)")
        elif args.cmd == "show":
            D = describe(args.device); _emit(D, args.json, describe_text(D))
        elif args.cmd == "families":
            if args.family:
                f = FAMILIES.get(args.family)
                if not f:
                    raise AgentError(f"no family '{args.family}' ({', '.join(FAMILIES)})")
                txt = [f"{args.family}: {f['summary']}", "", f["doc"], "", "parameters:"]
                txt += [f"  --{k:<9} {tp.__name__:<5} default {'(design rule)' if d is None else repr(d):<14} {h}"
                        for k, tp, d, h in f["params"]]
                _emit(dict(name=args.family, summary=f["summary"], doc=f["doc"],
                           params=[dict(name=k, type=tp.__name__, default=d, help=h) for k, tp, d, h in f["params"]]),
                      args.json, "\n".join(txt))
            else:
                _emit({k: v["summary"] for k, v in FAMILIES.items()}, args.json,
                      "\n".join(f"  {k:<10} {v['summary']}" for k, v in FAMILIES.items())
                      + "\n\nsemiagent.py families NAME shows its parameters.")
        elif args.cmd == "new":
            if args.family not in FAMILIES:
                raise AgentError(f"no family '{args.family}' ({', '.join(FAMILIES)})")
            d = new_device(args.family, **_family_args(args.family, extra))
            out = args.out or (_safe(d["name"]) + ".json")
            save_device(d, out)
            res = dict(file=os.path.abspath(out), name=d["name"], desc=d["desc"], design=d["agent"]["design"])
            txt = f"wrote {out}\n\n{d['desc']}"
            if args.check:
                Rp = check_device(d); res["check"] = Rp.as_dict(); txt += "\n\n" + Rp.text(show_ok=False)
            _emit(res, args.json, txt)
        elif args.cmd == "derive":
            d, ch = derive(args.device, args.set, args.scale_mesh, args.material, args.bias, args.sweep, args.name, args.desc)
            out = args.out or (_safe(d["name"]) + ".json")
            save_device(d, out)
            res = dict(file=os.path.abspath(out), name=d["name"], changes=ch)
            txt = f"wrote {out}\n" + "\n".join("  " + c for c in ch)
            if args.check:
                Rp = check_device(d); res["check"] = Rp.as_dict(); txt += "\n\n" + Rp.text(show_ok=False)
            _emit(res, args.json, txt)
        elif args.cmd == "check":
            Rp = check_device(args.device)
            _emit(Rp.as_dict(), args.json, Rp.text(show_ok=not args.quiet))
            return 1 if Rp.counts()["error"] else 0
        elif args.cmd == "run":
            P = run_device(args.device, args.out, sweep=not args.no_sweep, point=not args.no_point, amr=args.amr,
                           threads=args.threads, cap=True if args.cap else None, plot=not args.no_plot, log=say,
                           cap_f=args.cap_f, selfheat=args.selfheat)
            txt = run_text(P)
            if args.assess:
                Ra = assess(P["out"]); P["assessment"] = Ra.as_dict(); txt += "\n" + Ra.text(show_ok=True)
            _emit(P, args.json, txt)
        elif args.cmd == "cut":
            R = cut_device(args.device, args.path, args.name, args.straight, args.bias, args.out, args.threads, log=say)
            _emit(R, args.json, cut_text(R))
            return 0 if R["converged"] else 1
        elif args.cmd == "hot":
            R = hot_device(args.device, args.gate, args.drain, args.bias, args.age, args.monitor, args.K, args.n,
                           not args.forward, args.out, args.threads, log=say)
            _emit(R, args.json, R["text"])
            return 0 if R["converged"] else 1
        elif args.cmd == "assess":
            Ra = assess(args.run); _emit(Ra.as_dict(), args.json, Ra.text(show_ok=not args.quiet))
        elif args.cmd == "diagnose":
            Rd = diagnose(args.device, args.sweep, args.budget, args.threads, log=say)
            _emit(Rd.as_dict(), args.json, Rd.text())
        elif args.cmd == "grid":
            notes = []
            p = make_grid(args.device, args.vary, args.vary2, args.title, args.out, auto_bv=args.auto_bv, notes=notes)
            res = dict(file=os.path.abspath(p), auto_bv=notes)
            txt = "\n".join([f"wrote {p} (open it in Analysis → Compare devices)"] + [f"  {n}" for n in notes])
            if args.run:
                tab = run_grid(p, args.threads, log=say); res["table"] = tab
                rr = Report(tab["title"], "grid"); rr.table("cells", tab["header"], tab["rows"])
                txt += "\n\n" + rr.text()
            _emit(res, args.json, txt)
        elif args.cmd == "grid-run":
            tab = run_grid(args.file, args.threads, args.force, log=say)
            rr = Report(tab["title"], "grid"); rr.table("cells", tab["header"], tab["rows"])
            _emit(tab, args.json, rr.text() + f"\nresults in {tab['folder']}")
        elif args.cmd == "transient":
            P = transient(args.device, args.out, args.threads, plot=not args.no_plot, log=say, tau=args.tau, area=args.area,
                          terminal=args.terminal, shape=args.shape, low=args.low, high=args.high, freq=args.freq,
                          duty=args.duty, rise=args.rise, fall=args.fall, delay=args.delay, width=args.width, pwl=args.pwl,
                          circuit=args.circuit, R=args.R, L=args.L, periods=args.periods, t_end=args.t_end, rtol=args.rtol,
                          C=args.C, Rload=args.Rload, stabilize=args.stabilize, cycle_tol=args.cycle_tol,
                          max_cycles=args.max_cycles, record_cycles=args.record_cycles, accel=args.accel,
                          netlist=args.netlist, light_pulse=args.light_pulse)
            txt = transient_text(P)
            if args.assess:
                Ra = assess(P["out"]); P["assessment"] = Ra.as_dict(); txt += "\n\n" + Ra.text(show_ok=True)
            _emit(P, args.json, txt)
        elif args.cmd == "ac":
            P = ac(args.device, args.inp, args.outp, args.f0, args.f1, args.ppd, args.bias, args.sweep, args.out,
                   args.threads, plot=not args.no_plot, log=say)
            _emit(P, args.json, ac_text(P))
        elif args.cmd == "tune":
            r = tune(args.device, args.vary, args.target, args.minimize, args.maximize, args.budget, args.out,
                     sweep=not args.point, threads=args.threads, log=say, tol=args.tol, sets=args.set)
            _emit(r, args.json, tune_text(r))
        elif args.cmd == "calibrate":
            r = calibrate(args.device, args.data, args.fit, args.terminal, args.budget, args.out, args.threads, log=say,
                          scale=args.scale)
            _emit(r, args.json, calibrate_text(r))
        elif args.cmd == "waveform":
            r = waveform(args.device, args.terminal, args.shape, args.offset, args.amplitude, args.freq, args.cycles,
                         args.points, args.phase, args.duty, args.rise, args.pwl, args.tend, args.out, args.threads, log=say)
            txt = [f"quasi-static waveform on {r['terminal']} of {r['device']} (EXPERIMENTAL): "
                   f"{r['converged']}/{r['total']} points converged; files in {r['out']}",
                   f"quasi-static picture valid below ~{_si(r['f_quasi_static_Hz'], 'Hz')} - set by {r['limited_by']}"
                   + ("" if r["valid"] else f"  ⚠ the signal ({_si(args.freq, 'Hz')}) is faster: read the result as a sketch only")]
            for k, h in (r.get("harmonics") or {}).items():
                txt.append(f"  {k}: DC {h['dc_A']:.4g} A, fundamental {h['fundamental_A']:.4g} A at {h['phase_vs_V_deg']:+.1f}° "
                           f"to V, THD {h['thd']:.3g}" if h.get("thd") is not None else f"  {k}: DC {h['dc_A']:.4g} A")
            _emit(r, args.json, "\n".join(txt))
    except AgentError as e:
        print(f"semiagent: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
