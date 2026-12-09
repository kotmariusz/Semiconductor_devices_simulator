#!/usr/bin/env python3
"""
SemiSim 3D - physics validation battery.

Every section builds a device directly on the C core, solves it and compares
the result with closed-form semiconductor theory.  Each check prints PASS or
FAIL with the tolerance used; the script exits non-zero if anything fails.

    python3 validate.py                 # sections 1-8, 10-43 (about 40 minutes on 4 cores)
    python3 validate.py --quick         # the first checks of every section (a few minutes)
    python3 validate.py --only 3,10     # selected sections
    python3 validate.py --templates     # + section 9: every GUI template solves

The references behind every check are listed in docs/SOURCES.md.

Needs main.py, semimesh.py, semidefects.py, semioptics.py and semibuild.py in the same folder
(main.py supplies the ctypes bindings and the mesh helpers and builds the
core if it is missing; no window is opened).
"""
import os, sys, time, math, ctypes, argparse, copy
import numpy as np
if not hasattr(np, "trapezoid"):          # NumPy < 2.0 (e.g. Ubuntu 22.04/24.04 packages)
    np.trapezoid = np.trapz

os.environ.setdefault("MPLBACKEND", "Agg")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import main as M  # noqa: E402
import semidefects as SD  # noqa: E402

L = M._lib
D3 = ctypes.c_double
_I, _D = ctypes.c_int, ctypes.c_double
for fn, res, args in [
    ("api3_solve", _I, []), ("api3_resolve", _I, []),
    ("api3_set_models", None, [_I]), ("api3_set_contact_V", None, [_I, _D]),
    ("api3_get_contact_I", _D, [_I]), ("api3_get_contact_A", _D, [_I]),
    ("api3_get_contact_Iraw", _D, [_I]), ("api3_get_contact_Ifloor", _D, [_I]),
    ("api3_mat_ni", _D, [_I]), ("api3_get_stat", ctypes.c_longlong, [_I]),
    ("api3_add_contact_ex", _I, [_I] * 7 + [_I, _D, _D, _D, _D]),
    ("api3_set_gate_stack", _I, [_I, _I, ctypes.POINTER(_I), ctypes.POINTER(_D)]),
    ("api3_get_ntp", _I, [_I]), ("api3_get_Cref", _D, []),
    ("api3_tun_eval", _D, [_I, _I, ctypes.POINTER(_I), ctypes.POINTER(_D), _D, _D, _D, _D, _D, ctypes.POINTER(_D)]),
    ("api3_mlda_factor", _D, [_I, _D, _D, _I]),
    ("api3_lombardi", _D, [_I, _D, _D, _D, _D, _I]),
    ("api3_set_predictor", None, [_I]),
    ("api3_coulomb_inv", _D, [_I, _D, _D, _D, _D]),
]:
    f = getattr(L, fn); f.restype = res; f.argtypes = args

Q = 1.602176634e-19; KB = 1.380649e-23; EPS0 = 8.8541878128e-12
VT = KB * 300.0 / Q
SOLV = (2000, 1000, 500, 1e-10, 1e-8, 1.0, 1.0)   # tight tolerances for validation

RESULTS = []
QUICK = 0            # --quick: a section stops after this many checks (QUICK_K overrides per section)
QUICK_K = {4: 1}       # section 4: the 100 V point only
_QCOUNT = {}


class _QuickDone(BaseException):
    """Ends a section early in --quick mode (not an Exception: a section's
    'except Exception' must not take it for a failure; its 'finally' runs)."""


def check(sec, name, value, ref, tol, mode="rel", info=""):
    """mode rel: |value/ref-1|<=tol; abs: |value-ref|<=tol; range: ref<=value<=tol."""
    if mode == "rel":
        err = value / ref - 1.0; ok = abs(err) <= tol
        txt = f"{value:.6g} vs {ref:.6g}  ({err*100:+.3f} %, tol {tol*100:g} %)"
    elif mode == "abs":
        err = value - ref; ok = abs(err) <= tol
        txt = f"{value:.6g} vs {ref:.6g}  (diff {err:+.2e}, tol {tol:g})"
    else:
        ok = ref <= value <= tol
        txt = f"{value:.6g} in [{ref:g}, {tol:g}]"
    RESULTS.append((sec, name, ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {txt} {info}")
    if QUICK:
        _QCOUNT[sec] = _QCOUNT.get(sec, 0) + 1
        if _QCOUNT[sec] >= QUICK_K.get(sec, QUICK):
            raise _QuickDone()
    return ok


# ------------------------------------------------------------------ helpers
def stack1d(layers, xs_m, contacts, ny=3, width=50e-9, solver=SOLV, models=0, T=300.0):
    """1-D bar along x. layers: (x0_nm, x1_nm, material, Nd_cm3, Na_cm3);
    contacts: (face, bc, V, phi_m). Returns (xs, ys, zs) in metres."""
    xs = np.asarray(xs_m, float); Nx = len(xs)
    ys = np.linspace(0, width, ny)
    M.api_init()
    assert M.api_gridc(Nx, ny, ny, (D3 * Nx)(*xs), (D3 * ny)(*ys), (D3 * ny)(*ys))
    M.api_solver(*solver)
    mids = {}
    for (_, _, mat, _, _) in layers:
        if mat not in mids:
            mids[mat] = M.api_addmat(M.MATS[mat], T)
    M.api_region(0, 0, 0, Nx - 1, ny - 1, ny - 1, mids[layers[0][2]], 0.0, 0.0)
    for (x0, x1, mat, Nd, Na) in layers:
        i0, i1 = M.span_idx(xs, x0 * 1e-9, x1 * 1e-9)
        M.api_region(i0, 0, 0, i1, ny - 1, ny - 1, mids[mat], Nd * 1e6, Na * 1e6)
    M.api_clrcon()
    for (face, bc, V, pm) in contacts:
        M.api_addcon(face, 0, ny - 1, 0, ny - 1, bc, V, pm)
    L.api3_set_models(models)
    return xs, ys, ys


def field(which, shape):
    Nz, Ny, Nx = shape; N = Nx * Ny * Nz
    buf = (D3 * N)(); M.api_bulk(which, buf)
    return np.frombuffer(buf, dtype=np.float64, count=N).copy().reshape(Nz, Ny, Nx)


def line(which, xs, ys, zs):
    a = field(which, (len(zs), len(ys), len(xs)))
    return a[len(zs) // 2, len(ys) // 2, :]


PHI, NN_, PP, EC, EV, MUN, MUP = 0, 1, 2, 3, 4, 10, 11
JNX, JPX, NIE = 20, 23, 26


def geo_grid(L_m, h0, growth, hmax):
    x = [0.0]; h = h0
    while x[-1] < L_m:
        x.append(x[-1] + h); h = min(h * growth, hmax)
    x = np.array(x); x *= L_m / x[-1]
    return x


# ------------------------------------------------------------------ sections
def s1_equilibrium():
    print("1. Equilibrium p-n junction (Si): built-in potential and mass action")
    for Na, Nd in [(1e17, 1e17), (1e16, 1e18), (1e15, 1e15)]:
        xs = np.linspace(0, 2e-6, 201)
        stack1d([(0, 1000, "Si", 0, Na), (1000, 2000, "Si", Nd, 0)], xs,
                [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)])
        ok = L.api3_solve()
        phi = line(PHI, xs, xs[:3], xs[:3]); n = line(NN_, xs, xs[:3], xs[:3]); p = line(PP, xs, xs[:3], xs[:3])
        ni = L.api3_mat_ni(0)
        Vbi = VT * np.log(Na * Nd * 1e12 / ni ** 2)
        check(1, f"Vbi Na={Na:.0e} Nd={Nd:.0e}", phi[-1] - phi[0], Vbi, 1e-4, "abs",
              "" if ok else "(not converged)")
        check(1, f"max|np/ni^2-1| Na={Na:.0e} Nd={Nd:.0e}", float(np.max(np.abs(n * p / ni ** 2 - 1))), 0., 1e-9, "range")


def s2_reverse():
    print("2. Reverse-biased abrupt junction: depletion width vs depletion approximation")
    EPS = 11.7 * EPS0; Na = Nd = 1e16; Lnm = 12000.
    xs = np.linspace(0, Lnm * 1e-9, 481)
    for VR in [1, 10, 30, 60]:
        stack1d([(0, Lnm / 2, "Si", 0, Na), (Lnm / 2, Lnm, "Si", Nd, 0)], xs,
                [(0, 0, -VR, 0.0), (1, 0, 0.0, 0.0)])
        ok = L.api3_solve(); ni = L.api3_mat_ni(0)
        n = line(NN_, xs, xs[:3], xs[:3]); p = line(PP, xs, xs[:3], xs[:3])
        half = xs <= xs[-1] / 2
        W = np.trapezoid(np.where(half, 1 - p / (Na * 1e6), 0), xs) + np.trapezoid(np.where(~half, 1 - n / (Nd * 1e6), 0), xs)
        Vbi = VT * np.log(Na * Nd * 1e12 / ni ** 2)
        Wth = np.sqrt(2 * EPS * (Vbi + VR - 2 * VT) / Q * (1 / (Na * 1e6) + 1 / (Nd * 1e6)))
        check(2, f"W at VR={VR} V", W, Wth, 2e-3, "rel", "" if ok else "(not converged)")


def s3_forward():
    print("3. Forward long-base p+/n diode: current vs Shockley (coth) theory")
    EPS = 11.7 * EPS0; Na, Nd = 1e20, 1e16; Wp, Wn = 300., 20000.; Lnm = Wp + Wn
    xs = M.graded_grid(Lnm, 700, [Wp])
    stack1d([(0, Wp, "Si", 0, Na), (Wp, Lnm, "Si", Nd, 0)], xs,
            [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)])
    L.api3_solve(); ni = L.api3_mat_ni(0); Vbi = VT * np.log(Na * Nd * 1e12 / ni ** 2)
    tau = 1e-5
    for V in [0.35, 0.40, 0.45, 0.50, 0.55]:
        L.api3_set_contact_V(0, V); ok = L.api3_resolve()
        mp = line(MUP, xs, xs[:3], xs[:3]); mn = line(MUN, xs, xs[:3], xs[:3])
        mup = np.median(mp[(xs > Wp * 1e-9 + 1e-6) & (xs < xs[-1] - 1e-6)])
        mun = np.median(mn[xs < Wp * 1e-9 - 0.05e-6])
        Dp, Dn = mup * VT, mun * VT; Lp = np.sqrt(Dp * tau)
        xn = np.sqrt(2 * EPS * max(Vbi - V - 2 * VT, 1e-3) / (Q * Nd * 1e6)); W = Wn * 1e-9 - xn
        Jth = (Q * ni ** 2 * Dp / (Nd * 1e6 * Lp) / np.tanh(W / Lp) + Q * ni ** 2 * Dn / (Na * 1e6 * Wp * 1e-9)) * np.expm1(V / VT)
        J = L.api3_get_contact_I(1) / L.api3_get_contact_A(1) * -1.0
        if V < 0.44:
            print(f"  [info] V={V:.2f}: J/J_diffusion = {J/Jth:.4f}  (excess = SRH recombination in the depletion region, expected)")
        else:
            check(3, f"J at V={V:.2f} V", J, Jth, 1e-2, "rel", "" if ok else "(not converged)")


def s4_sic_blocking():
    print("4. 4H-SiC p+/n-/n+ blocking junction to 2 kV: peak field vs depletion approximation")
    EPS = 9.7 * EPS0; Na, Nd = 1e19, 5e15; Wp, Wd, Wn = 500., 25000., 500.; Lnm = Wp + Wd + Wn
    xs = M.graded_grid(Lnm, 420, [Wp, Wp + Wd])
    stack1d([(0, Wp, "4H-SiC", 0, Na), (Wp, Wp + Wd, "4H-SiC", Nd, 0), (Wp + Wd, Lnm, "4H-SiC", 1e19, 0)], xs,
            [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)], solver=(2000, 1000, 500, 1e-8, 1e-6, 1.0, 1.0))
    L.api3_solve(); ni = L.api3_mat_ni(0); Vbi = VT * np.log(Na * Nd * 1e12 / ni ** 2)
    for VR in [100., 1000., 2000.]:
        L.api3_set_contact_V(0, -VR); t = time.time(); ok = L.api3_resolve()
        phi = line(PHI, xs, xs[:3], xs[:3])
        m = (xs > Wp * 1e-9) & (xs < (Wp + Wd) * 1e-9)
        Wth = np.sqrt(2 * EPS * (Vbi + VR - 2 * VT) / (Q * Nd * 1e6))
        Emax = np.max(np.abs(np.gradient(phi, xs)[m])); Eth = Q * Nd * 1e6 * Wth / EPS
        check(4, f"Emax at VR={VR:.0f} V", Emax, Eth, 5e-3, "rel",
              f"[{time.time()-t:.1f} s]" + ("" if ok else " (not converged)"))


def s5_hetero():
    print("5. Abrupt heterojunctions (Anderson rule): built-in potential and band offsets")
    tab = {"GaAs": (1.519, 5.405e-4, 204., 4.07, 4.37e23, 8.68e24), "AlGaAs": (1.882, 5.58e-4, 295., 3.827, 7.2e23, 1.05e25),
           "GaN": (3.507, 9.09e-4, 830., 4.1, 2.3e24, 4.6e25), "AlGaN": (3.990, 9.09e-4, 830., 3.76, 3.2e24, 4.6e25)}

    def mat(name):
        E0, a, b, chi, Nc, Nv = tab[name]; return E0 - a * 300. ** 2 / (300. + b), chi, Nc, Nv
    for (mn, Nd, mp, Na) in [("AlGaAs", 1e17, "GaAs", 1e17), ("AlGaN", 1e18, "GaN", 1e17)]:
        xs = np.linspace(0, 2e-6, 401)
        stack1d([(0, 1000, mn, Nd, 0), (1000, 2000, mp, 0, Na)], xs, [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)])
        L.api3_solve()
        phi = line(PHI, xs, xs[:3], xs[:3]); Ec = line(EC, xs, xs[:3], xs[:3])
        Eg_n, chi_n, Nc_n, _ = mat(mn); Eg_p, chi_p, _, Nv_p = mat(mp)
        Wn = chi_n + VT * np.log(Nc_n / (Nd * 1e6)); Wp = chi_p + Eg_p - VT * np.log(Nv_p / (Na * 1e6))
        i = np.searchsorted(xs, 1000e-9)
        check(5, f"Vbi {mn}/{mp}", phi[0] - phi[-1], Wp - Wn, 1e-4, "abs")
        check(5, f"dEc {mn}/{mp} = dchi", Ec[i] - Ec[i - 1] + (phi[i] - phi[i - 1]), chi_n - chi_p, 1e-3, "abs")


MOS = {}


def s6_mos():
    print("6. MOS capacitor (p-Si 1e17, 10 nm SiO2, n+ poly gate): flat band, threshold, inversion charge")
    EPS = 11.7 * EPS0; EOX = 3.9 * EPS0
    Na = 1e17 * 1e6; tox = 10e-9; phim = 4.05
    x = geo_grid(1.5e-6, 0.1e-9, 1.06, 20e-9); Nx = len(x); ys = np.linspace(0, 20e-9, 3)
    M.api_init(); M.api_gridc(Nx, 3, 3, (D3 * Nx)(*x), (D3 * 3)(*ys), (D3 * 3)(*ys)); M.api_solver(*SOLV)
    L.api3_set_models(0)
    si = M.api_addmat(0, 300.0); M.api_region(0, 0, 0, Nx - 1, 2, 2, si, 0.0, Na)
    M.api_clrcon()
    g = L.api3_add_contact_ex(0, 0, 2, 0, 2, 0, 0, 2, 0.0, phim, tox, 0.0)
    L.api3_add_contact_ex(1, 0, 2, 0, 2, 0, 0, 0, 0.0, 0.0, 0.0, 0.0)
    L.api3_solve(); ni = L.api3_mat_ni(0)
    Eg = 1.170 - 4.73e-4 * 300 ** 2 / 936.; chi = 4.05; Nv = 3.10e25
    Ws = chi + Eg - VT * np.log(Nv / Na); phiF = VT * np.log(Na / ni); Cox = EOX / tox
    VFB = phim - Ws
    VTth = VFB + 2 * phiF + np.sqrt(2 * EPS * Q * Na * 2 * phiF) / Cox
    res = {}
    for VG in [VFB, VTth, VTth + 1.0, VTth + 1.5]:
        L.api3_set_contact_V(g, VG); ok = L.api3_resolve()
        phi = line(PHI, x, ys, ys); n = line(NN_, x, ys, ys)
        res[VG] = (phi[0] - phi[-1], Q * np.trapezoid(n, x), ok)
    check(6, "surface potential at V_FB", res[VFB][0], 0.0, 1e-3, "abs")
    check(6, "surface potential at V_T(theory) = 2 phi_F", res[VTth][0], 2 * phiF, 5e-3, "abs")
    slope = (res[VTth + 1.5][1] - res[VTth + 1.0][1]) / 0.5
    check(6, "dQinv/dVG / Cox in strong inversion (<1: inversion-layer capacitance)", slope / Cox, 0.90, 0.99, "range")
    MOS.update(VG=VTth + 1.0, Qinv=res[VTth + 1.0][1])


def s7_nmos():
    print("7. Long-channel NMOS (L = 1 um): linear-region drain current vs mu*Qinv*VDS/L")
    if "Qinv" not in MOS:
        s6_mos()
    Lx, Ly, W = 2000e-9, 1000e-9, 100e-9
    xs = M.graded_grid(2000., 90, [500., 1500.])
    ys = geo_grid(Ly, 0.2e-9, 1.12, 50e-9); zs = np.linspace(0, W, 3)
    Nx, Ny, Nz = len(xs), len(ys), len(zs)
    M.api_init(); M.api_gridc(Nx, Ny, Nz, (D3 * Nx)(*xs), (D3 * Ny)(*ys), (D3 * Nz)(*zs)); M.api_solver(*SOLV)
    L.api3_set_models(0)
    si = M.api_addmat(0, 300.0)
    M.api_region(0, 0, 0, Nx - 1, Ny - 1, Nz - 1, si, 0.0, 1e23)
    for (a, b) in [(0, 500e-9), (1500e-9, Lx)]:
        i0, i1 = M.span_idx(xs, a, b); j0, j1 = M.span_idx(ys, 0, 200e-9)
        M.api_region(i0, j0, 0, i1, j1, Nz - 1, si, 1e26, 0.0)
    M.api_clrcon()
    iS = M.span_idx(xs, 0, 450e-9); iD = M.span_idx(xs, 1550e-9, Lx); iG = M.span_idx(xs, 500e-9, 1500e-9)
    cS = L.api3_add_contact_ex(2, iS[0], iS[1], 0, Nz - 1, 0, 0, 0, 0.0, 0.0, 0.0, 0.0)
    cD = L.api3_add_contact_ex(2, iD[0], iD[1], 0, Nz - 1, 0, 0, 0, 0.05, 0.0, 0.0, 0.0)
    cG = L.api3_add_contact_ex(2, iG[0], iG[1], 0, Nz - 1, 0, 0, 2, MOS["VG"], 4.05, 10e-9, 0.0)
    cB = L.api3_add_contact_ex(3, 0, Nx - 1, 0, Nz - 1, 0, 0, 0, 0.0, 0.0, 0.0, 0.0)
    ok = L.api3_solve()
    ID = L.api3_get_contact_I(cD)
    mu = float(field(MUN, (Nz, Ny, Nx))[1, 0, Nx // 2])     # low-field channel mobility (Arora, 1e17)
    th = mu * MOS["Qinv"] * 0.05 / 1e-6
    check(7, "ID/W (linear, VDS=50 mV)", ID / W, th, 3e-2, "rel",
          "(theory ignores the channel-charge drop along the channel)" + ("" if ok else " (not converged)"))
    raw = sum(L.api3_get_contact_Iraw(c) for c in (cS, cD, cG, cB))
    check(7, "Kirchhoff |sum I_raw|/ID", abs(raw / ID), 0., 1e-6, "range")


def s8_bjt():
    print("8. 2-D n+pn Si BJT (BGN + tau(N)): electron current in the base vs the Gummel-number integral")
    Lx, Ly, Lz = 2000., 2000., 100.
    xs = M.graded_grid(Lx, 110, [200., 500., 1600.]); ys = M.graded_grid(Ly, 56, [1000., 1400.]); zs = M.uniform_grid(Lz, 3)
    Nx, Ny, Nz = len(xs), len(ys), len(zs)
    M.api_init(); assert M.api_gridc(Nx, Ny, Nz, (D3 * Nx)(*xs), (D3 * Ny)(*ys), (D3 * Nz)(*zs))
    M.api_solver(*SOLV); L.api3_set_models(3)
    si = M.api_addmat(0, 300.0)

    def reg(x0, x1, y0, y1, Nd, Na):
        i0, i1 = M.span_idx(xs, x0 * 1e-9, x1 * 1e-9); j0, j1 = M.span_idx(ys, y0 * 1e-9, y1 * 1e-9)
        M.api_region(i0, j0, 0, i1, j1, Nz - 1, si, Nd * 1e6, Na * 1e6)
    reg(0, Lx, 0, Ly, 1e16, 0); reg(1600, Lx, 0, Ly, 1e19, 0); reg(0, 500, 0, Ly, 0, 1e17)
    reg(0, 200, 0, 1000, 2e19, 0); reg(0, 200, 1400, Ly, 0, 1e19)
    M.api_clrcon()
    jE = M.span_idx(ys, 0, 1000e-9); jB = M.span_idx(ys, 1400e-9, Ly * 1e-9)
    M.api_addcon(0, jE[0], jE[1], 0, Nz - 1, 0, 0.0, 0.0)
    M.api_addcon(0, jB[0], jB[1], 0, Nz - 1, 0, 0.0, 0.0)
    M.api_addcon(1, 0, Ny - 1, 0, Nz - 1, 0, 2.0, 0.0)
    L.api3_solve(); ni = L.api3_mat_ni(0)
    jy = np.searchsorted(ys, 250e-9)
    for VBE in [0.45, 0.55, 0.65, 0.70]:
        L.api3_set_contact_V(1, VBE); ok = L.api3_resolve()
        sh = (Nz, Ny, Nx)
        p = field(PP, sh)[1, jy, :]; nie = field(NIE, sh)[1, jy, :]
        Dn = field(MUN, sh)[1, jy, :] * VT; Jnx = field(JNX, sh)[1, jy, :]
        m = (xs >= 200e-9) & (xs <= 500e-9)
        G = np.trapezoid(p[m] / (Dn[m] * (nie[m] / ni) ** 2), xs[m])
        Jth = Q * ni ** 2 * np.expm1(VBE / VT) / G
        Jsim = -Jnx[np.argmin(np.abs(xs - 350e-9))]
        check(8, f"Jn(base)/Gummel at VBE={VBE:.2f}", Jsim, Jth, 1e-2, "rel", "" if ok else "(not converged)")
        IC = L.api3_get_contact_I(2)
        raw = sum(L.api3_get_contact_Iraw(c) for c in range(3))
        check(8, f"Kirchhoff |sum I_raw|/IC at VBE={VBE:.2f}", abs(raw / IC), 0., 1e-4 if VBE < 0.5 else 1e-6, "range")
        if VBE == 0.65:
            IB = L.api3_get_contact_I(1)
            print(f"  [info] beta = IC/IB = {IC/IB:.1f} (with band-gap narrowing in the 2e19 emitter)")


def s9_templates():
    print("9. GUI templates: every built-in device solves at its default bias")
    for name, fn in M.TEMPLATES.items():
        t = fn(); t0 = time.time()
        try:
            M.setup_device(t, models=t.get("models", M.M_DEFAULT))   # as the GUI runs it
            ok = M.api_solve()
        except Exception as e:  # noqa: BLE001
            check(9, name, 0, 1, 0, "range", f"exception {e}"); continue
        dt = time.time() - t0
        car = list(range(len(t["cons"])))            # gates carry the tunnelling current (0 without it)
        raw = sum(L.api3_get_contact_Iraw(k) for k in car)
        Imax = max([abs(L.api3_get_contact_Iraw(k)) for k in car] + [1e-300])
        fl = max([L.api3_get_contact_Ifloor(k) for k in car] + [0.])
        kir = abs(raw) / Imax if Imax > 10 * fl else 0.0
        check(9, f"{name} converged", float(ok), 1.0, 1.0, "range",
              f"[{dt:.1f} s, {L.api3_get_stat(3)} Gummel its, Kirchhoff {kir:.1e}]")


def s10_cmos_finfet():
    """CMOS inverter (floating-output transfer curve) and bulk FinFET."""
    print("10. CMOS inverter and FinFET: thresholds, transfer curve, subthreshold swing, DIBL")
    t = M.TEMPLATES["CMOS Inverter (0.25um)"](); cons = t["cons"]
    M.setup_device(t, models=7)          # classical physics: compared with long-channel theory
    vin, out, vdd = M.group_of(cons, "Vin"), M.group_of(cons, "Out"), M.group_of(cons, "VDD")
    # long-channel theory: V_th = V_FB + 2 phi_F + sqrt(2 q eps Na 2phi_F)/Cox, Na = 5e17, tox 5 nm
    ni = L.api3_mat_ni(0) * 1e-6; phiF = VT * np.log(5e17 / ni)
    Cox = 3.9 * EPS0 / 5e-9; Qd = np.sqrt(2 * Q * 11.7 * EPS0 * 5e23 * 2 * phiF)
    Eg = 1.12
    VtN = 4.05 - (4.05 + Eg / 2 + phiF) + 2 * phiF + Qd / Cox
    VtP = 5.17 - (4.05 + Eg / 2 - phiF) - 2 * phiF - Qd / Cox
    va = [c.V for c in cons]
    for c in out: va[c] = 0.1
    R = M.run_sweep(cons, vin, 0., 1.2, 13, vapp=va)
    I = R["I"][:, out[0]]; V = R["V"]; gm = np.gradient(I, V); j = int(np.argmax(gm))
    check(10, "NMOS V_th (max-g_m, V_DS = 0.1 V) vs long-channel theory", V[j] - I[j] / gm[j] - 0.05, VtN, 0.06, "abs")
    for c in out: va[c] = 2.4
    R = M.run_sweep(cons, vin, 2.5, 1.3, 13, vapp=va)
    I = -R["I"][:, out[1]]; V = R["V"]; gm = -np.gradient(I, V); j = int(np.argmax(gm))
    check(10, "PMOS V_th (max-g_m, V_SD = 0.1 V) vs long-channel theory", V[j] + I[j] / gm[j] - 2.5 + 0.05, VtP, 0.06, "abs")
    va = [c.V for c in cons]
    R = M.run_sweep(cons, vin, 0., 2.5, 11, flt=out, vapp=va, refine=False)
    Vi, Vo = R["V"], R["Vf"]
    Iout = np.abs(R["I"][:, out].sum(axis=1)); Isup = np.abs(R["I"][:, vdd[0]])
    Fl = R["F"][:, out].sum(axis=1)
    check(10, "VTC: every point solved (floating output, I = 0)", float(R["conv"].all()), 1., 1., "range")
    check(10, "VTC: V_OH at V_in = 0 (V)", Vo[0], 2.499, 2.5 + 1e-9, "range")
    check(10, "VTC: V_OL at V_in = VDD (V)", Vo[-1], -1e-9, 1e-3, "range")
    # the floating solve stops at |I_out| <= max(1e-3 I_max, 3 floors) - or once its bracket is below 1e-9 V:
    # where the output's conductance g is large and the floors tiny (the logic levels, the weighted currents'
    # floors since 0.2.9) the current left is what 1e-9 V of output voltage moves.  g by a 1 uV step.
    gout = np.zeros(len(Vi))
    for k in range(len(Vi)):
        if Iout[k] <= 1e-3 * Isup[k] + 3 * Fl[k]:
            continue
        for c in vin: M.api_setV(c, float(Vi[k]))
        Ig = []
        for dv in (0., 1e-6):
            for c in out: M.api_setV(c, float(Vo[k]) + dv)
            M.api_resolve(); Ig.append(sum(M.api_conI(c) for c in out))
        gout[k] = abs(Ig[1] - Ig[0]) / 1e-6
    bal = np.max(Iout / np.maximum(1e-3 * Isup + 3 * Fl + 2e-9 * gout, 1e-300))
    check(10, "VTC: output current balance |I_out| / tolerance (1e-3 of the supply current, 3 floors, or 1e-9 V of "
          "output voltage)", bal, 0., 1.0 + 1e-9, "range")
    d_ = Vo - Vi; k = np.where(np.diff(np.sign(d_)) != 0)[0]
    VM = Vi[k[0]] + (Vi[k[0] + 1] - Vi[k[0]]) * d_[k[0]] / (d_[k[0]] - d_[k[0] + 1]) if len(k) else np.nan
    # square law with the channel mobilities of 5e17 Si (mu_n/mu_p ~ 2.5): V_M ~ 1.07 V
    check(10, "VTC: switching threshold V_M (V), square-law estimate 1.07 V", VM, 0.95, 1.25, "range")
    ok_mono = bool(np.all(np.diff(Vo) <= 1e-6))
    check(10, "VTC: V_out non-increasing in V_in", float(ok_mono), 1., 1., "range")

    t = M.TEMPLATES["FinFET (bulk tri-gate)"](); cons = t["cons"]
    M.setup_device(t, models=t.get("models", 7))     # as the GUI runs it (MLDA, Lombardi, tunnelling)
    gate, dr = M.group_of(cons, "Gate"), M.group_of(cons, "Drain")[0]
    va = [c.V for c in cons]
    Rs = M.run_sweep(cons, gate, 0., 0.8, 17, vapp=va)
    va[dr] = 0.05
    Rl = M.run_sweep(cons, gate, 0.8, 0., 17, vapp=va)
    Is, Vs_ = np.abs(Rs["I"][:, dr]), Rs["V"]
    Il, Vl = np.abs(Rl["I"][:, dr])[::-1], Rl["V"][::-1]
    lg = np.log10(Is); ss = np.diff(Vs_) / np.diff(lg) * 1e3
    SS = float(np.min(ss[Is[1:] < 1e-3 * Is.max()]))
    check(10, "FinFET SS at V_D = 0.8 V (mV/dec): >= thermionic limit 59.6", SS, 59.5, 75., "range")
    Vat = lambda V_, I_, Ic: float(np.interp(np.log10(Ic), np.log10(I_), V_))
    DIBL = (Vat(Vl, Il, 1e-9) - Vat(Vs_, Is, 1e-9)) / 0.75 * 1e3
    check(10, "FinFET DIBL (mV/V) at I_D = 1 nA", DIBL, 0., 60., "range")
    check(10, "FinFET I_on/I_off (V_D = 0.8 V)", Is[-1] / Is[0], 1e5, 1e9, "range")
    Ig = abs(Rs["I"][-1, gate].sum())
    check(10, "FinFET HfO2-stack gate leakage I_G/I_D at V_G = V_D = 0.8 V", Ig / Is[-1], 1e-10, 1e-4, "range")
    print(f"  [info] FinFET: I_on = {Is[-1]:.3e} A/fin, I_off = {Is[0]:.3e} A/fin, SS = {SS:.1f} mV/dec, "
          f"DIBL = {DIBL:.1f} mV/V, I_G(0.8 V) = {Ig:.2e} A")


# ------------------------------------------------------------ nanoscale MOS
def nmos2d(stack, VG, models, Na=1e18, pm=4.15, Lg=100e-9, tail=None):
    """Planar n-MOSFET cross-section with an oxide (Robin) gate of the given
    stack [(material, m)], grounded n+ source/drain. Returns (ok, J_G A/cm^2,
    contact ids, xs, ys)."""
    Lx = Lg + 200e-9; Ly = 150e-9
    xs = M.graded_grid(Lx * 1e9, 44, [100., 100. + Lg * 1e9])
    ys = geo_grid(Ly, 0.1e-9, 1.12, 10e-9); zs = np.linspace(0, 20e-9, 3)
    Nx, Ny, Nz = len(xs), len(ys), len(zs)
    M.api_init(); M.api_gridc(Nx, Ny, Nz, (D3 * Nx)(*xs), (D3 * Ny)(*ys), (D3 * Nz)(*zs)); M.api_solver(*SOLV)
    L.api3_set_models(models)
    si = M.api_addmat(0, 300.0)
    M.api_region(0, 0, 0, Nx - 1, Ny - 1, Nz - 1, si, 0.0, Na * 1e6)
    for (a, b) in [(0, 100e-9), (100e-9 + Lg, Lx)]:
        i0, i1 = M.span_idx(xs, a, b); j0, j1 = M.span_idx(ys, 0, 50e-9)
        M.api_region(i0, j0, 0, i1, j1, Nz - 1, si, 1e26, 0.0)
    ids = [M.api_addmat(M.MATS[m], 300.0) for m, _ in stack]
    eot = sum(t * 3.9 / M.EPS_R[m] for m, t in stack)
    M.api_clrcon()
    iS = M.span_idx(xs, 0, 90e-9); iD = M.span_idx(xs, 110e-9 + Lg, Lx); iG = M.span_idx(xs, 100e-9, 100e-9 + Lg)
    cS = L.api3_add_contact_ex(2, iS[0], iS[1], 0, Nz - 1, 0, 0, 0, 0.0, 0.0, 0.0, 0.0)
    cD = L.api3_add_contact_ex(2, iD[0], iD[1], 0, Nz - 1, 0, 0, 0, 0.0, 0.0, 0.0, 0.0)
    cG = L.api3_add_contact_ex(2, iG[0], iG[1], 0, Nz - 1, 0, 0, 2, 0.0, pm, eot, 0.0)
    cB = L.api3_add_contact_ex(3, 0, Nx - 1, 0, Nz - 1, 0, 0, 0, 0.0, 0.0, 0.0, 0.0)
    n = len(stack)
    L.api3_set_gate_stack(cG, n, (_I * n)(*ids), (D3 * n)(*[t for _, t in stack]))
    L.api3_solve()
    out = []
    for v in (VG if hasattr(VG, "__len__") else [VG]):
        L.api3_set_contact_V(cG, v); ok = L.api3_resolve()
        out.append((ok, L.api3_get_contact_I(cG) / L.api3_get_contact_A(cG) * 1e-4))
        if tail: tail(v, xs, ys)
    return out, (cS, cD, cG, cB), xs, ys


def s11_tunnelling():
    print("11. Gate tunnelling: WKB/Tsu-Esaki kernel, direct tunnelling vs thickness, high-k, Fowler-Nordheim")
    # (a) kernel vs an independent integration: flat 1.2 nm SiO2 barrier (V_ox = 0)
    M.api_init(); si = M.api_addmat(0, 300.0); ox = M.api_addmat(8, 300.0); out = (D3 * 4)()
    L.api3_tun_eval(si, 1, (_I * 1)(ox), (D3 * 1)(1e-9), 0., 0., 0., 0., 4.5, out)   # prepares the gauge
    Cref = L.api3_get_Cref(); chi_s, chi_o, m_ox, m_s = 4.05, 0.95, 0.42, 0.50
    HB, M0_, H = 1.054571817e-34, 9.1093837015e-31, 6.62607015e-34
    def ref(EF, Ec, t_ox, u0, u1):
        """electron flux for a barrier (above E = Ec) linear from u0 at the interface to u1 at
        the metal: WKB exponent by numerical quadrature in x, trapezoid in energy"""
        E = np.linspace(Ec, max(EF, Ec) + 25 * VT, 4001)
        x = np.linspace(0., 1., 4001)
        u = np.maximum((u0 + (u1 - u0) * x)[None, :] - (E - Ec)[:, None], 0.0)
        T = np.exp(-2 * np.trapezoid(np.sqrt(2 * m_ox * M0_ * Q * u), x, axis=1) * t_ox / HB)
        xx = (EF - E) / VT
        sp = np.where(xx > 35, xx + np.log1p(np.exp(-np.abs(xx))), np.log1p(np.exp(np.minimum(xx, 35))))
        return 4 * np.pi * m_s * M0_ * Q * Q * VT / H ** 3 * np.trapezoid(T * sp, E)
    # direct: flat 1.2 nm barrier (V_ox = 0); psi_m = Vg + Cref - pm with pm = Cref
    psi = 0.35; t_ox = 1.2e-9; Vg = psi
    L.api3_tun_eval(si, 1, (_I * 1)(ox), (D3 * 1)(t_ox), psi, 0., 0., Vg, Cref, out)
    Ec = -psi - chi_s; phB = chi_s - chi_o
    check(11, "Tsu-Esaki/WKB kernel, direct (flat barrier): flux s->g vs integration", out[0],
          ref(-Cref, Ec, t_ox, phB, phB), 2e-3, "rel")
    check(11, "Tsu-Esaki/WKB kernel, direct (flat barrier): flux g->s vs integration", out[1],
          ref(-Vg - Cref, Ec, t_ox, phB, phB), 2e-3, "rel")
    # Fowler-Nordheim: 6 nm, 6 V across the oxide - the barrier ends inside the oxide
    t_ox = 6e-9; Vox = 6.0; Vg = psi + Vox
    L.api3_tun_eval(si, 1, (_I * 1)(ox), (D3 * 1)(t_ox), psi, 0., 0., Vg, Cref, out)
    check(11, "Tsu-Esaki/WKB kernel, Fowler-Nordheim (triangular barrier): flux s->g vs integration", out[0],
          ref(-Cref, Ec, t_ox, phB, phB - Vox), 2e-3, "rel")
    # (b) self-consistent n-MOSFET, 1.2 nm SiO2, metal gate 4.15 eV, p 1e18
    res = {}
    for tox in (1.0e-9, 1.2e-9, 1.5e-9):
        r, cid, *_ = nmos2d([("SiO2", tox)], [1.0], 32)
        res[tox] = r[0][1]
        if tox == 1.2e-9:
            raw = sum(L.api3_get_contact_Iraw(c) for c in cid); IG = L.api3_get_contact_I(cid[2])
            flr = sum(L.api3_get_contact_Ifloor(c) for c in cid)
            check(11, "Kirchhoff with gate current: |sum I_raw| / (1e-6 I_G + round-off floors)",
                  abs(raw) / (1e-6 * abs(IG) + flr), 0., 1., "range")
    check(11, "J_G(1 V), 1.2 nm SiO2 (A/cm^2): textbook 1e2-1e3", res[1.2e-9], 30., 3000., "range")
    dec = np.log10(res[1.0e-9] / res[1.5e-9]) / 0.5
    check(11, "direct tunnelling: decades per nm of SiO2 (~5: 10x per 0.2 nm)", dec, 3.5, 6.5, "range")
    r, *_ = nmos2d([("SiO2", 1.2e-9)], [1.0], 40)
    check(11, "MLDA on/off: J_G(1 V) ratio (supply from the wall pressure)", r[0][1] / res[1.2e-9], 0.5, 2.0, "range")
    # (c) high-k stack of the same EOT (1.2 nm): 0.5 nm SiO2 + 3.95 nm HfO2
    r, *_ = nmos2d([("SiO2", 0.5e-9), ("HfO2", 3.95e-9)], [1.0], 32)
    check(11, "SiO2 / (SiO2+HfO2) leakage ratio at equal EOT 1.2 nm, V_G = 1 V", res[1.2e-9] / r[0][1], 1e2, 1e5, "range")
    # (d) Fowler-Nordheim: 8 nm SiO2; oxide field from the solved surface potential
    E, J = [], []
    def tail(v, xs, ys):
        phi = field(PHI, (3, len(ys), len(xs)))
        i = int(np.argmin(np.abs(xs - (xs[0] + xs[-1]) / 2)))
        E.append((v + L.api3_get_Cref() - 4.15 - phi[1, 0, i]) / 8e-9)
    r, *_ = nmos2d([("SiO2", 8e-9)], [6., 7., 8., 9., 10.], 32, Na=5e17, tail=tail)
    J = np.array([x[1] for x in r]); E = np.array(E)
    B = -np.polyfit(1 / E, np.log(J / E ** 2), 1)[0]
    Bth = 4. / 3. * np.sqrt(2 * 0.42 * M0_) * (3.10 * Q) ** 1.5 / (HB * Q)
    # measured Si/SiO2 Fowler-Nordheim plots give B = 2.3-2.5e10 V/m (Lenzlinger & Snow 1969: 2.5e10);
    # the degenerate inversion-layer supply lowers the fitted slope a few % below the barrier value
    check(11, "Fowler-Nordheim plot slope B (V/m), measured Si/SiO2 2.3-2.5e10", B, 2.2e10, 2.6e10, "range",
          f"[barrier value {Bth:.3e}; J = {J[0]:.1e} .. {J[-1]:.1e} A/cm^2 at {E[0]*1e-8:.1f} .. {E[-1]*1e-8:.1f} MV/cm]")


def mosc(tox, Na, VGs, models, pm=4.05):
    """1-D MOS capacitor (Robin gate, SiO2 tox), p-Si Na: per V_G the inversion
    sheet density (cm^-2), its centroid (nm) and the surface potential."""
    x = geo_grid(1.0e-6, 0.05e-9, 1.05, 10e-9); Nx = len(x); ys = np.linspace(0, 20e-9, 3)
    M.api_init(); M.api_gridc(Nx, 3, 3, (D3 * Nx)(*x), (D3 * 3)(*ys), (D3 * 3)(*ys)); M.api_solver(*SOLV)
    L.api3_set_models(models)
    si = M.api_addmat(0, 300.0); M.api_region(0, 0, 0, Nx - 1, 2, 2, si, 0.0, Na * 1e6)
    M.api_clrcon()
    g = L.api3_add_contact_ex(0, 0, 2, 0, 2, 0, 0, 2, 0.0, pm, tox, 0.0)
    L.api3_add_contact_ex(1, 0, 2, 0, 2, 0, 0, 0, 0.0, 0.0, 0.0, 0.0)
    L.api3_solve(); out = []
    for v in VGs:
        L.api3_set_contact_V(g, v); L.api3_resolve()
        n = line(NN_, x, ys, ys); m = x < 50e-9
        Ns = np.trapezoid(n[m], x[m]); zc = np.trapezoid(n[m] * x[m], x[m]) / Ns
        out.append((Ns * 1e-4, zc * 1e9))
    return np.array(out)


def s12_mlda_lombardi():
    print("12. Quantum confinement (MLDA) and Lombardi surface mobility")
    # (a) the cell-averaged wall factor vs direct integration
    M.api_init(); si = M.api_addmat(0, 300.0)
    lam = lambda m: 1.054571817e-34 / np.sqrt(2 * m * 9.1093837015e-31 * 1.380649e-23 * 300.)
    worst = 0.
    for a, b in [(0., 0.05e-9), (0., 0.5e-9), (0.3e-9, 1.1e-9), (2e-9, 3e-9)]:
        z = np.linspace(a, b, 200001)
        f = lambda m: np.trapezoid(1 - np.exp(-(z / lam(m)) ** 2), z) / (b - a)
        ref = f(0.916) / 3. + 2. * f(0.19) / 3.           # Delta-2 (1/3) + Delta-4 (2/3) valleys
        worst = max(worst, abs(L.api3_mlda_factor(si, a, b, 0) / ref - 1))
    check(12, f"MLDA cell average (Delta-2 {lam(0.916)*1e9:.2f} nm, Delta-4 {lam(0.19)*1e9:.2f} nm) vs integration, "
              f"worst rel. error", worst, 0., 1e-5, "range")
    # (b) MOS capacitor, 2 nm SiO2, p 5e17: threshold shift, dark space, capacitance thickness
    VG = np.linspace(-0.2, 2.2, 49)
    cl = mosc(2e-9, 5e17, VG, 0); qm = mosc(2e-9, 5e17, VG, 8)
    Vat = lambda R, Ns: float(np.interp(np.log10(Ns), np.log10(R[:, 0]), VG))
    dVt = Vat(qm, 1e11) - Vat(cl, 1e11)
    check(12, "MLDA threshold shift at N_inv = 1e11 cm^-2, p 5e17 (V): QM 0.04-0.10", dVt, 0.03, 0.12, "range")
    zq = float(np.interp(np.log10(1e13), np.log10(qm[:, 0]), qm[:, 1]))
    zc = float(np.interp(np.log10(1e13), np.log10(cl[:, 0]), cl[:, 1]))
    # Fang-Howard (Delta-2, T = 0): 3/b = 0.55 nm here; Delta-4 and excited subbands at 300 K push it out
    check(12, "inversion-charge centroid at 1e13 cm^-2 (nm): Schroedinger-Poisson 0.6-1.2", zq, 0.6, 1.2, "range",
          f"[classical {zc:.2f} nm]")
    k = (cl[:, 0] > 5e12) & (cl[:, 0] < 1.5e13); kq = (qm[:, 0] > 5e12) & (qm[:, 0] < 1.5e13)
    Ccl = np.polyfit(VG[k], cl[k, 0], 1)[0] * Q * 1e4; Cqm = np.polyfit(VG[kq], qm[kq, 0], 1)[0] * Q * 1e4
    dCET = 3.9 * EPS0 * (1 / Cqm - 1 / Ccl) * 1e9
    # full Schroedinger-Poisson adds ~0.1-0.3 nm at these densities; MLDA (a near-wall correction)
    # captures the lower end - reported, checked only for the right sign and order
    check(12, "capacitance-equivalent thickness added by quantisation (nm)", dCET, 0.03, 0.4, "range")
    # (c) Lombardi vs the universal mobility curve: long-channel NMOS, 5 nm SiO2, p 1e17
    Lch, W = 1e-6, 100e-9
    xs = M.graded_grid(2000., 70, [500., 1500.]); ys = geo_grid(1e-6, 0.1e-9, 1.12, 50e-9); zs = np.linspace(0, W, 3)
    Nx, Ny, Nz = len(xs), len(ys), len(zs)
    M.api_init(); M.api_gridc(Nx, Ny, Nz, (D3 * Nx)(*xs), (D3 * Ny)(*ys), (D3 * Nz)(*zs)); M.api_solver(*SOLV)
    L.api3_set_models(16)
    si = M.api_addmat(0, 300.0); M.api_region(0, 0, 0, Nx - 1, Ny - 1, Nz - 1, si, 0.0, 1e23)
    for (a, b) in [(0, 500e-9), (1500e-9, 2000e-9)]:
        i0, i1 = M.span_idx(xs, a, b); j0, j1 = M.span_idx(ys, 0, 150e-9)
        M.api_region(i0, j0, 0, i1, j1, Nz - 1, si, 1e26, 0.0)
    M.api_clrcon()
    iS = M.span_idx(xs, 0, 450e-9); iD = M.span_idx(xs, 1550e-9, 2000e-9); iG = M.span_idx(xs, 500e-9, 1500e-9)
    L.api3_add_contact_ex(2, iS[0], iS[1], 0, Nz - 1, 0, 0, 0, 0.0, 0.0, 0.0, 0.0)
    cD = L.api3_add_contact_ex(2, iD[0], iD[1], 0, Nz - 1, 0, 0, 0, 0.02, 0.0, 0.0, 0.0)
    cG = L.api3_add_contact_ex(2, iG[0], iG[1], 0, Nz - 1, 0, 0, 2, 1.0, 4.05, 5e-9, 0.0)
    L.api3_add_contact_ex(3, 0, Nx - 1, 0, Nz - 1, 0, 0, 0, 0.0, 0.0, 0.0, 0.0)
    L.api3_solve(); Cref = L.api3_get_Cref(); EPS = 11.7 * EPS0; Cox = 3.9 * EPS0 / 5e-9
    i = int(np.argmin(np.abs(xs - 1000e-9))); worst = 0.; info = []
    for VG in (1.2, 1.6, 2.2, 2.8):
        L.api3_set_contact_V(cG, VG); ok = L.api3_resolve()
        sh = (Nz, Ny, Nx); n = field(NN_, sh)[1, :, i]; phi = field(PHI, sh)[1, :, i]
        m = ys < 30e-9; Qi = Q * np.trapezoid(n[m], ys[m])
        Fs = Cox * (VG + Cref - 4.05 - phi[0]) / EPS            # surface field (Gauss at the oxide)
        Eeff = (Fs - 0.5 * Qi / EPS) * 1e-8                     # MV/cm: (Q_dep + Q_inv/2)/eps
        mu = L.api3_get_contact_I(cD) * Lch / (W * Qi * 0.02) * 1e4
        mu_u = 540. / (1 + (Eeff / 0.9) ** 1.85)                 # universal curve (electrons; Chen et al. 1996 fit to Takagi et al. 1994)
        worst = max(worst, abs(mu / mu_u - 1)); info.append(f"{Eeff:.2f} MV/cm: {mu:.0f} vs {mu_u:.0f}")
    check(12, "Lombardi mu_eff vs universal curve 540/(1+(E/0.9 MV/cm)^1.85), worst rel. dev.", worst, 0., 0.25, "range",
          "[" + "; ".join(info) + "]")


# ------------------------------------------------------------------ 13
def _currents(t, models, mesh, thin=True, volt=None):
    """Solve template dict t at its default bias (volt: {label: V}) on the
    given mesh; returns (terminal currents, node count, seconds)."""
    t = dict(t); t["mesh"] = mesh; t["tri_thin"] = thin
    t0 = time.time()
    M.setup_device(t, solver=SOLV, models=models, volt=volt)
    cons = t["cons"]; vapp = [(volt or {}).get(c.label, c.V) for c in cons]
    ok, _ = M.run_point(cons, [], None, vapp)
    I = [L.api3_get_contact_I(k) for k in range(len(cons))]
    return ok, I, M.api_Nx() * M.api_Ny() * M.api_Nz(), time.time() - t0


def _radial_pb(dV, ni, Na, R, tox, rs, planar=False):
    """Band bending (V) at radii rs (nm) of a p-type Si cylinder (radius R)
    in an SiO2 shell (tox) inside a metal, dV = psi_metal - psi_centre,
    Boltzmann statistics, neutral centre: fine-grid Newton on the radial
    Poisson-Boltzmann equation, the oxide as its exact log-potential."""
    eps_s, eps_o = 11.7 * EPS0, 3.9 * EPS0
    p0 = Na / 2 + np.sqrt((Na / 2) ** 2 + ni ** 2); n0 = ni ** 2 / p0
    Rm = R * 1e-9; n = 3001; r = np.linspace(0, Rm, n); h = r[1] - r[0]
    rf = np.r_[0., 0.5 * (r[1:] + r[:-1]), Rm]
    vol = 0.5 * (rf[1:] ** 2 - rf[:-1] ** 2)
    g = eps_s * rf[1:-1] / h
    Cox = eps_o / (Rm * np.log((R + tox) / R))
    u = np.zeros(n); uB = dV / VT; i = np.arange(n - 1)
    for _ in range(300):
        F = np.zeros(n); d0 = np.zeros(n); dp = np.zeros(n - 1); dm = np.zeros(n - 1)
        F[:-1] += g * (u[1:] - u[:-1]); F[1:] += g * (u[:-1] - u[1:])
        d0[:-1] -= g; d0[1:] -= g; dp += g; dm += g
        F[-1] += Cox * Rm * (uB - u[-1]); d0[-1] -= Cox * Rm
        F += Q / VT * (p0 * np.exp(-u) - n0 * np.exp(u) - Na) * vol
        d0 += Q / VT * (-p0 * np.exp(-u) - n0 * np.exp(u)) * vol
        # tridiagonal solve (Thomas)
        b = d0.copy(); rhs = -F.copy()
        for k in range(1, n):
            w = dm[k - 1] / b[k - 1]; b[k] -= w * dp[k - 1]; rhs[k] -= w * rhs[k - 1]
        du = np.zeros(n); du[-1] = rhs[-1] / b[-1]
        for k in range(n - 2, -1, -1): du[k] = (rhs[k] - dp[k] * du[k + 1]) / b[k]
        du = np.clip(du, -2., 2.); u += du
        if np.max(np.abs(du)) < 1e-11: break
    return np.interp(np.asarray(rs) * 1e-9, r, u) * VT, u[0] * VT


def _cylinder_moscap(mesh, Ny, R=30., tox=2., Na=1e19, VGs=(-1.5, -0.5, 0.5, 1.5, 2.5)):
    """Si cylinder + SiO2 shell + wrapped metal gate, body contact at the axis.
    Returns [(VG, surface band bending sim, ref)] and the node count."""
    c0 = R + tox + 3.; Lw = 2 * c0; Lt = (6., Lw, Lw)
    wire = M.SM.Shape.circle("x", c0, c0, R); ox = wire.offset(tox)
    t = dict(Lx=6., Ly=Lw, Lz=Lw, Nx=3, Ny=Ny, Nz=Ny, dense_x=[], dense_y=[], dense_z=[],
             regs=[M.Reg("SiO2", 0, 0, 0, 6, Lw, Lw, "i", 0., "oxide"),
                   M.Reg("Si", 0, 0, 0, 6, Lw, Lw, "p", Na, "p-Si wire", shape=wire)],
             cons=[M.con_box(0, 0, 0, 6, Lw, Lw, Lt, 2, 0., "Gate", 4.05, shape=ox.outside()),
                   M.con_box(0, c0 - 1, c0 - 1, 6, c0 + 1, c0 + 1, Lt, 0, 0., "Body")],
             mesh=mesh, extrude="x")
    M.setup_device(t, solver=SOLV, models=0)
    ni = L.api3_mat_ni(1)                       # materials: 0 SiO2, 1 Si
    out = []
    for k, VG in enumerate(VGs):
        L.api3_set_contact_V(0, VG)
        (L.api3_solve if k == 0 else L.api3_resolve)()
        s = M.pull()
        if mesh == "tri":
            X = s["prism"].node_xyz(); phi = s["raw"]["phi"]; kind = s["raw"]["kind"]
        else:
            Z3, Y3, X3 = np.meshgrid(s["z"], s["y"], s["x"], indexing="ij")
            X = np.c_[X3.ravel(), Y3.ravel(), Z3.ravel()]; phi = s["phi"].ravel(); kind = s["kind"].ravel()
        mid = np.abs(X[:, 0] - 3.) < 1e-6; r = np.hypot(X[:, 1] - c0, X[:, 2] - c0)
        psi_m = np.median(phi[mid & (kind == 2) & (r > R + tox - 0.01) & (r < R + tox + 2)])
        psi_0 = np.median(phi[mid & (r < 0.8)])
        on = mid & (kind == 0) & (np.abs(X[:, 2] - c0) < 1e-6) & (X[:, 1] > c0)
        j = np.nonzero(on)[0][np.argmax(r[on])]            # outermost Si node on the +y radius
        ref, uc = _radial_pb(psi_m - psi_0, ni, Na * 1e6, R, tox, [r[j]])
        out.append((VG, phi[j] - psi_0, ref[0], uc))
    return out, M.api_Nx() * M.api_Ny() * M.api_Nz()


def s13_prism_mesh():
    """Triangular-prism meshes: the general (graph) box-method path, the
    thinned prism mesh against the tensor mesh, round geometry against the
    radial Poisson-Boltzmann solution, and the GAA nanowire template."""
    print("13. Triangular-prism mesh: graph path = tensor path, thinned mesh, round MOS capacitor, GAA FET")
    # 13a: every tensor point kept -> the prism mesh IS the tensor mesh, triangulated
    for name, models, volt in (("Gate leakage: 1.2nm SiO2 NMOS", 47, {"Drain": 0.5}),
                               ("FinFET (bulk tri-gate)", 7, None)):
        t = M.TEMPLATES[name]()
        _, Ir, Nr, tr = _currents(t, models, "rect", volt=volt)
        _, It, Nt, tt = _currents(t, models, "tri", thin=False, volt=volt)
        k = int(np.argmax(np.abs(Ir)))
        check(13, f"{name}: prism mesh with every tensor node, {t['cons'][k].label} current", It[k], Ir[k], 1e-5,
              info=f"[{Nt} nodes; {tr:.1f} s / {tt:.1f} s]")
    # 13b: the thinned prism mesh against the tensor mesh (same physics)
    for name, tol, volt in (("NMOS", 0.01, None), ("Gate leakage: 1.2nm SiO2 NMOS", 0.01, None),
                            ("GaN HEMT", 0.005, None), ("FinFET (bulk tri-gate)", 0.015, None)):
        t = M.TEMPLATES[name](); mdl = t.get("models", 7)
        _, Ir, Nr, tr = _currents(t, mdl, "rect", volt=volt)
        _, It, Nt, tt = _currents(t, mdl, "tri", volt=volt)
        for k in sorted(range(len(Ir)), key=lambda q: -abs(Ir[q]))[:2]:
            if abs(Ir[k]) < 1e-12: continue
            check(13, f"{name}: thinned prism mesh, {t['cons'][k].label} current", It[k], Ir[k], tol,
                  info=f"[{Nt} vs {Nr} nodes; {tt:.1f} s vs {tr:.1f} s]")
    # 13c: round MOS capacitor, prism mesh vs radial Poisson-Boltzmann; staircase for comparison
    tri, Nt = _cylinder_moscap("tri", 49)
    stc, Ns = _cylinder_moscap("rect", 49)
    for (VG, a, b, uc), (_, a2, b2, _) in zip(tri, stc):
        check(13, f"cylinder MOS (R 30 nm, 2 nm SiO2, 1e19) V_G = {VG:+.1f} V: surface band bending",
              a, b, 5e-3, "abs", f"[round prism mesh, {Nt} nodes; staircase {Ns} nodes: {1e3*(a2-b2):+.1f} mV]")
    etri = max(abs(a - b) for _, a, b, _ in tri); estc = max(abs(a - b) for _, a, b, _ in stc)
    check(13, "round prism mesh at least 5x more accurate than the staircase tensor mesh",
          estc / max(etri, 1e-6), 5., 1e9, "range", f"[max error {1e3*etri:.1f} vs {1e3*estc:.1f} mV]")
    check(13, "cylinder: neutral centre in the reference (depletion < R)", max(abs(uc) for *_, uc in tri), 0., 1e-3, "abs")
    # 13d: GAA nanowire FET template: subthreshold swing of a gate-all-around wire
    t = M.TEMPLATES["GAA nanowire FET (round)"](); cons = t["cons"]
    M.setup_device(t, solver=SOLV, models=t["models"])
    vapp = [c.V for c in cons]; I = {}
    for VG in (0.05, 0.15, 0.7):
        vapp[2] = VG; ok, _ = M.run_point(cons, [], None, vapp); I[VG] = L.api3_get_contact_I(1)
    SS = 100. / np.log10(I[0.15] / I[0.05])
    check(13, "GAA nanowire (L_g 20 nm, D 10 nm): subthreshold swing (mV/dec), ~60-65 for a gate all round",
          SS, 59., 70., "range", f"[I_D {I[0.05]:.2e} / {I[0.15]:.2e} A]")
    IG = L.api3_get_contact_I(2)
    check(13, "GAA nanowire: I_on/I_off (0.7 V / 0.05 V)", I[0.7] / I[0.05], 1e3, 1e9, "range",
          f"[I_on {I[0.7]*1e6:.1f} uA, gate leakage {IG:.2e} A]")


# ------------------------------------------------- 14. metal contacts
# Si parameters of the core used by the references below
_SI_NC = 2.86e25          # m^-3, 300 K
_SI_AR = 1.12e6           # A/m^2K^2, effective Richardson constant (electrons)
_SI_MT = 0.26             # tunnelling mass (m0)
_SI_EPS = 11.7 * EPS0
_SI_CHI = 4.05


def _diode1d(N, phiB, Lnm, Nx, bc_metal, models, metal="", phi_m=None):
    """1-D n-Si slab: metal contact on x = 0, ideal ohmic contact on x = L."""
    pm = _SI_CHI + phiB if phi_m is None else phi_m
    return dict(Lx=Lnm, Ly=50., Lz=50., Nx=Nx, Ny=3, Nz=3,
                regs=[M.Reg("Si", 0, 0, 0, Lnm, 50, 50, "n", N, "n-Si")],
                cons=[M.Con(0, 0., 1., 0., 1., bc_metal, 0., pm, "Metal", metal=metal),
                      M.Con(1, 0., 1., 0., 1., 0, 0., 4.05, "Ohmic")],
                dense_x=[0.], dense_y=[], dense_z=[], sheets=[])


def _ted(s, phiB, V):
    """Crowell-Sze thermionic-emission-diffusion current density (A/m^2) of the
    simulated barrier: J = q Nc vR exp(-(phiB - dphi)/VT)(exp(V/VT)-1)/(1+vR/vD),
    image-force lowering dphi from the interface field, and the diffusion
    velocity vD = [int exp(-(E_top - Ec(x))/kT) / D(x) dx]^-1 over the
    simulated band including the image force (flat top up to x_m, then
    -q/16 pi eps x)."""
    x = s["x"] * 1e-9; phi = s["phi"][1, 1, :]; mu = s["mn"][1, 1, :] * 1e-4
    F = (phi[1] - phi[0]) / (x[1] - x[0])
    dph = np.sqrt(Q * F / (4 * np.pi * _SI_EPS)) if F > 0 else 0.
    xm = dph / (2 * F) if dph > 0 else 0.
    dl = np.zeros_like(x)
    if dph > 0:
        dl = np.where(x < xm, dph - F * x, Q / (16 * np.pi * _SI_EPS * np.maximum(x, 1e-30)))
        dl[x > 60e-9] = 0.
    Ec = -phi - dl
    f = np.exp(-(Ec[0] - Ec) / VT) / (mu * VT)
    vD = 1. / np.sum(0.5 * (f[1:] + f[:-1]) * np.diff(x))
    vR = _SI_AR * 300. ** 2 / (Q * _SI_NC)
    J = Q * _SI_NC * vR * np.exp(-(phiB - dph) / VT) * np.expm1(V / VT) / (1 + vR / vD)
    return J, dph, vR / vD


def _thomas(a, b, c, d):
    n = len(b); b = b.copy(); d = d.copy()
    for i in range(1, n):
        w = a[i] / b[i - 1]; b[i] -= w * c[i - 1]; d[i] -= w * d[i - 1]
    x = np.empty(n); x[-1] = d[-1] / b[-1]
    for i in range(n - 2, -1, -1): x[i] = (d[i] - c[i] * x[i + 1]) / b[i]
    return x


def _rhoc_reference(N, phiB, npts=3001):
    """Independent 1-D zero-bias specific contact resistivity (Ohm m^2) of a
    metal on n-Si, same physical model as the core but its own numerics: Poisson
    (Boltzmann) with the carrier-screened image-force band, Newton on a fine
    geometric grid (first step 2 pm), Tsu-Esaki current with WKB transmission
    integrated to the classical turning point, thermionic emission over the
    lowered barrier."""
    Nd = N * 1e6; eps = _SI_EPS
    W = np.sqrt(2 * eps * phiB / (Q * Nd)); Lr = min(max(8 * W, 20e-9), 2e-6)
    a = np.log(Lr / 2e-12); tt = np.linspace(0, 1, npts); x = Lr * np.expm1(a * tt) / np.expm1(a)
    h = np.diff(x); hb = 0.5 * (h[1:] + h[:-1])
    Vn = -VT * np.log(Nd / _SI_NC)
    u = Vn + (phiB - Vn) * np.maximum(0, 1 - x / W) ** 2          # Ec - EF (eV)
    dl = np.zeros_like(x)
    for outer in range(100):
        for it in range(100):
            n = _SI_NC * np.exp(-(u - dl) / VT)
            lap = ((u[2:] - u[1:-1]) / h[1:] - (u[1:-1] - u[:-2]) / h[:-1]) / hb
            Fr = lap - (Q / eps) * (Nd - n[1:-1])
            A = 1 / (h[:-1] * hb); C = 1 / (h[1:] * hb); B = -A - C - (Q / eps) * n[1:-1] / VT
            du = np.zeros_like(u); du[1:-1] = _thomas(np.r_[0, A[1:]], B, np.r_[C[:-1], 0], -Fr)
            u = u + np.clip(du, -0.1, 0.1)
            if np.max(np.abs(du)) < 1e-13: break
        F = (u[0] - u[1]) / h[0]
        dph = np.sqrt(Q * F / (4 * np.pi * eps)); xm = dph / (2 * F)
        n = _SI_NC * np.exp(-(u - dl) / VT)
        li = np.sqrt(Q * n / (eps * VT)); S = np.r_[0, np.cumsum(0.5 * (li[1:] + li[:-1]) * h)]
        dn = np.where(x < xm, dph - F * x, Q / (16 * np.pi * eps * np.maximum(x, 1e-30))) * np.exp(-2 * np.minimum(S, 50))
        ch = np.max(np.abs(dn - dl)); dl = 0.5 * dl + 0.5 * dn if outer < 40 else dn
        if ch < 1e-9: break
    U = u - dl; top = U.max(); umin = U.min()
    Es = np.linspace(umin, top, 2001); Tr = np.empty_like(Es)
    m0 = 9.1093837015e-31; hbar = 1.054571817e-34
    for i, E in enumerate(Es):
        Dl = U - E; j = int(np.argmax(Dl <= 0)) if np.any(Dl <= 0) else len(Dl)
        if j < 1: Tr[i] = 1.; continue
        k = np.sqrt(2 * _SI_MT * m0 * Q * np.maximum(Dl[:j + 1], 0.)) / hbar
        if j < len(Dl):
            fr = Dl[j - 1] / (Dl[j - 1] - Dl[j]); xs = x[:j + 1].copy(); xs[j] = x[j - 1] + fr * (x[j] - x[j - 1]); k[j] = 0.
        else: xs = x[:j + 1]
        Tr[i] = np.exp(-2 * np.trapezoid(k, xs))
    f = 1 / (1 + np.exp(Es / VT))
    Gt = _SI_AR * 300. / (KB / Q) / VT * np.trapezoid(Tr * f, Es)
    Gte = _SI_AR * 300. ** 2 / VT * np.log1p(np.exp(-top / VT))
    return 1 / (Gt + Gte), 1 / Gte


def _rhoc_sim(N, phiB):
    def R(bc, models):
        t = _diode1d(N, phiB, 200., 80, bc, models)
        M.setup_device(t, solver=SOLV, models=models)
        Js = []
        for V in (-0.001, 0.001):
            M.run_point(t["cons"], [], None, [V, 0.]); Js.append(L.api3_get_contact_I(0) / L.api3_get_contact_A(0))
        return 0.002 / (Js[1] - Js[0])
    return R(1, M.M_TE | M.M_SBT) - R(0, 0)          # minus the bulk (ideal contacts)


def s14_metal_contacts():
    """Metal contacts (models bits 64 and 128): thermionic emission with
    image-force lowering against Crowell-Sze thermionic-emission-diffusion
    theory, tunnelling against an independent contact-resistivity calculation,
    and the contact metal deciding between ohmic and rectifying."""
    print("14. Metal contacts: thermionic emission + image force, tunnelling, ohmic vs Schottky by doping")
    # 14a: Schottky diode (TE only, no BGN/vsat) vs TED theory with the simulated band
    for N, phiB in ((1e16, 0.70), (1e17, 0.72)):
        t = _diode1d(N, phiB, 2000., 120, 1, M.M_TE)
        M.setup_device(t, solver=SOLV, models=M.M_TE)
        for V in (0.1, 0.3, -1.0, -5.0):
            ok, _ = M.run_point(t["cons"], [], None, [V, 0.])
            J = L.api3_get_contact_I(0) / L.api3_get_contact_A(0)
            Jt, dph, rv = _ted(M.pull(), phiB, V)
            check(14, f"Schottky phi_B {phiB} eV on {N:.0e}: J({V:+.1f} V) vs thermionic-emission-diffusion theory",
                  J, Jt, 0.01, info=f"[image force {1e3*dph:.0f} mV, vR/vD {rv:.3f}{'' if ok else ', NOT converged'}]")
    # 14b: specific contact resistivity, 1e18..2e20, against the 1-D Tsu-Esaki reference
    for N, tol in ((1e18, 0.05), (1e19, 0.05), (1e20, 0.08), (2e20, 0.10)):
        rs = _rhoc_sim(N, 0.65); rr, rte = _rhoc_reference(N, 0.65)
        check(14, f"contact resistivity phi_B 0.65 eV on n-Si {N:.0e} (TE + tunnelling) vs 1-D Tsu-Esaki reference",
              rs * 1e4, rr * 1e4, tol, info=f"[Ohm cm2; thermionic emission alone {rte*1e4:.2e}]")
    # 14c: the same metal, ohmic on n+ and rectifying on n-
    t = M.TEMPLATES["Metal contacts: ohmic vs Schottky (Al)"](); cons = t["cons"]
    M.setup_device(t, solver=SOLV, models=M.M_DEFAULT)
    I = {}
    for V in (0.3, -0.3):
        M.run_point(cons, [], None, [0., V]); I[V] = L.api3_get_contact_I(1)
    check(14, "Al on n- Si (2e16): rectification |I(+0.3 V)/I(-0.3 V)|", abs(I[0.3] / I[-0.3]), 1e4, 1e9, "range",
          f"[{I[0.3]:.2e} / {I[-0.3]:.2e} A]")
    t2 = M.TEMPLATES["Metal contacts: ohmic vs Schottky (Al)"](); t2["regs"][1].doping = 1e18
    M.setup_device(t2, solver=SOLV, models=M.M_DEFAULT)
    M.run_point(t2["cons"], [], None, [0., 0.3]); I2 = L.api3_get_contact_I(1)
    check(14, "Al on n+ 1e20 is ohmic: lowering it to 1e18 (a second barrier) cuts I(+0.3 V) by >100x",
          I[0.3] / max(abs(I2), 1e-300), 100., 1e12, "range", f"[{I[0.3]:.2e} -> {I2:.2e} A]")
    # 14d: metal-contact physics off -> exactly the ideal contacts
    M.setup_device(t, solver=SOLV, models=7)
    M.run_point(cons, [], None, [0., 0.3]); Ia = L.api3_get_contact_I(1)
    t3 = M.TEMPLATES["Metal contacts: ohmic vs Schottky (Al)"]()
    for c in t3["cons"]: c.metal = ""
    M.setup_device(t3, solver=SOLV, models=7)
    M.run_point(t3["cons"], [], None, [0., 0.3]); Ib = L.api3_get_contact_I(1)
    check(14, "metal-contact physics off: an Ohmic contact with a metal = ideal ohmic contact", Ia, Ib, 2e-3,
          info="[differs only by the boundary-layer mesh kept under a metal contact]")
    # 14e: the same diode on the triangular-prism mesh
    for V in (0.3, -1.0):
        Ir = _currents(M.TEMPLATES["Schottky"](), M.M_DEFAULT, "rect", volt={"Schottky Metal (W)": V})[1]
        It = _currents(M.TEMPLATES["Schottky"](), M.M_DEFAULT, "tri", volt={"Schottky Metal (W)": V})[1]
        check(14, f"W/n-Si Schottky template, prism mesh vs tensor mesh at {V:+.1f} V", It[0], Ir[0], 0.02)


# ------------------------------------------------------------------ 15. defects
def _bar(defs=None, extra_reg=None, mesh="rect"):
    """n-Si bar (2 x 0.4 x 0.4 um, 1e17) between two ideal ohmic contacts; current at 10 mV."""
    t = dict(Lx=2000., Ly=400., Lz=400., Nx=40, Ny=17, Nz=17,
             regs=[M.Reg("Si", 0, 0, 0, 2000, 400, 400, "n", 1e17, "n")],
             cons=[M.Con(0, 0., 1., 0., 1., 0, 0., 4.05, "A"), M.Con(1, 0., 1., 0., 1., 0, 0., 4.05, "B")],
             dense_x=[], dense_y=[], dense_z=[], sheets=[], mesh=mesh)
    if defs: t["defects"] = defs
    if extra_reg is not None: t["regs"].append(extra_reg)
    M.setup_device(t, solver=SOLV, models=0)
    M.run_point(t["cons"], [], None, [0.01, 0.])
    return L.api3_get_contact_I(0)


def _nmos_iv(defs, VGs):
    t = M.TEMPLATES["NMOS"](); t["defects"] = defs; cons = t["cons"]
    M.setup_device(t, solver=SOLV, models=7)
    I = []
    for VG in VGs:
        M.run_point(cons, [], None, [0., 0.05, VG, 0.]); I.append(L.api3_get_contact_I(1))
    return np.asarray(VGs, float), np.array(I)


def s15_defects():
    """Defects (semidefects.py + the core's deep-level traps): trapped charge,
    trap-controlled lifetime, interface traps and oxide charge in a MOSFET,
    a void as a material override, a metal particle pinning the Fermi level,
    and the exact number of states of line defects on both meshes."""
    import semidefects as SD
    print("15. Defects: deep levels (charge, SRH lifetime), interface traps, oxide charge, voids, metal particles")
    # 15a: compensation of n-Si by a deep acceptor: n + Nt f(n) = Nd (Fermi statistics of the level)
    Nc = 2.86e19; n1 = Nc * np.exp(-0.40 / VT)
    for Nt in (5e15, 2e16):
        t = dict(Lx=1000., Ly=50., Lz=50., Nx=20, Ny=3, Nz=3, regs=[M.Reg("Si", 0, 0, 0, 1000, 50, 50, "n", 1e16, "n")],
                 cons=[M.Con(0, 0., 1., 0., 1., 0, 0., 4.05, "A"), M.Con(1, 0., 1., 0., 1., 0, 0., 4.05, "B")],
                 dense_x=[], dense_y=[], dense_z=[], sheets=[],
                 defects=[SD.Defect("Deep trap (custom)", shape="everywhere", density=Nt, level=("A", "Ec", 0.40, 1e-15, 1e-15))])
        M.setup_device(t, solver=SOLV, models=0)
        M.run_point(t["cons"], [], None, [0., 0.])
        n = M.pull()["n"][1, 1, 10]
        lo, hi = 1e5, 1e17                              # bisection: n + Nt n/(n+n1) = Nd
        for _ in range(200):
            mid = np.sqrt(lo * hi)
            if mid + Nt * mid / (mid + n1) > 1e16: hi = mid
            else: lo = mid
        check(15, f"n-Si 1e16 + {Nt:.0e} cm^-3 acceptors at Ec - 0.40 eV: electron density vs charge neutrality",
              n, np.sqrt(lo * hi), 1e-4)
    # 15b: trap-controlled lifetime: long-base p+/n diode vs Shockley with tau = SRH of the level
    EPS = 11.7 * EPS0; Na, Nd = 1e20, 1e16; Wp, Wn = 300., 20000.; Lnm = Wp + Wn
    sn = sp = 1e-14; Nt = 1e14
    t = dict(Lx=Lnm, Ly=50., Lz=50., Nx=700, Ny=3, Nz=3,
             regs=[M.Reg("Si", 0, 0, 0, Wp, 50, 50, "p", Na, "p+"), M.Reg("Si", Wp, 0, 0, Lnm, 50, 50, "n", Nd, "n")],
             cons=[M.Con(0, 0., 1., 0., 1., 0, 0., 4.05, "A"), M.Con(1, 0., 1., 0., 1., 0, 0., 4.05, "K")],
             dense_x=[Wp], dense_y=[], dense_z=[], sheets=[],
             defects=[SD.Defect("Deep trap (custom)", shape="box", x=(Wp + Lnm) / 2, y=25, z=25, a=Wn, b=50, c=50,
                                density=Nt, level=("N", "Ec", 0.25, sn, sp))])
    M.setup_device(t, solver=SOLV, models=0)
    ni = L.api3_mat_ni(0); m0 = 9.1093837015e-31
    vth_p = np.sqrt(3 * KB * 300 / (0.39 * m0)); vth_n = np.sqrt(3 * KB * 300 / (0.26 * m0))
    cp = sp * 1e-4 * vth_p * Nt * 1e6; cn = sn * 1e-4 * vth_n * Nt * 1e6     # 1/s
    n1 = 2.86e25 * np.exp(-0.25 / VT); p1 = ni ** 2 / n1; n0 = Nd * 1e6
    tau = 1. / (1. / 1e-5 + 1. / ((1 + n1 / n0) / cp + (p1 / n0) / cn))    # with the intrinsic tau = 1e-5 s
    Vbi = VT * np.log(Na * Nd * 1e12 / ni ** 2)
    for Vv in (0.45, 0.50, 0.55):
        M.run_point(t["cons"], [], None, [Vv, 0.])
        s = M.pull(); x = s["x"] * 1e-9; mp = s["mp"][1, 1, :] * 1e-4; mn = s["mn"][1, 1, :] * 1e-4
        mup = np.median(mp[(x > Wp * 1e-9 + 1e-6) & (x < x[-1] - 1e-6)]); mun = np.median(mn[x < Wp * 1e-9 - 0.05e-6])
        Dp, Dn = mup * VT, mun * VT; Lp = np.sqrt(Dp * tau)
        xn = np.sqrt(2 * EPS * max(Vbi - Vv - 2 * VT, 1e-3) / (Q * Nd * 1e6)); W = Wn * 1e-9 - xn
        Jth = (Q * ni ** 2 * Dp / (Nd * 1e6 * Lp) / np.tanh(W / Lp) + Q * ni ** 2 * Dn / (Na * 1e6 * Wp * 1e-9)) * np.expm1(Vv / VT)
        J = -L.api3_get_contact_I(1) / L.api3_get_contact_A(1)
        n = s["n"][1, 1, :] * 1e6; p = s["p"][1, 1, :] * 1e6
        U = (n * p - ni ** 2) * (1. / ((n + n1) / cp + (p + p1) / cn) + 1. / (1e-5 * (n + p + 2 * ni)))
        dep = (x > Wp * 1e-9 - 0.1e-6) & (x < Wp * 1e-9 + xn)
        Jdep = Q * np.trapezoid(U * dep, x)              # SRH in the depletion region (textbook formula)
        check(15, f"p+/n diode, lifetime from 1e14 cm^-3 traps (Ec-0.25, 1e-14 cm^2): J({Vv:.2f} V) - depletion SRH vs Shockley",
              J - Jdep, Jth, 0.015, info=f"[tau {tau*1e9:.1f} ns, L_p {Lp*1e6:.1f} um; depletion SRH {Jdep/J*100:.1f} % of J]")
    # the same with no background SRH (tau0 'none'): the traps alone set the lifetime
    t["tau0"] = 0.
    M.setup_device(t, solver=SOLV, models=0)
    tau = (1 + n1 / n0) / cp + (p1 / n0) / cn; Vv = 0.50
    M.run_point(t["cons"], [], None, [Vv, 0.])
    s = M.pull(); x = s["x"] * 1e-9; mp = s["mp"][1, 1, :] * 1e-4; mn = s["mn"][1, 1, :] * 1e-4
    mup = np.median(mp[(x > Wp * 1e-9 + 1e-6) & (x < x[-1] - 1e-6)]); mun = np.median(mn[x < Wp * 1e-9 - 0.05e-6])
    Dp, Dn = mup * VT, mun * VT; Lp = np.sqrt(Dp * tau)
    xn = np.sqrt(2 * EPS * max(Vbi - Vv - 2 * VT, 1e-3) / (Q * Nd * 1e6)); W = Wn * 1e-9 - xn
    Jth = (Q * ni ** 2 * Dp / (Nd * 1e6 * Lp) / np.tanh(W / Lp) + Q * ni ** 2 * Dn / (Na * 1e6 * Wp * 1e-9)) * np.expm1(Vv / VT)
    J = -L.api3_get_contact_I(1) / L.api3_get_contact_A(1)
    n = s["n"][1, 1, :] * 1e6; p = s["p"][1, 1, :] * 1e6
    U = (n * p - ni ** 2) / ((n + n1) / cp + (p + p1) / cn)
    dep = (x > Wp * 1e-9 - 0.1e-6) & (x < Wp * 1e-9 + xn)
    Jdep = Q * np.trapezoid(U * dep, x)
    check(15, f"the same with no background SRH (tau0 'none'): J({Vv:.2f} V) - depletion SRH vs Shockley with the trap lifetime",
          J - Jdep, Jth, 0.015, info=f"[tau {tau*1e9:.1f} ns, L_p {Lp*1e6:.1f} um]")
    # 15c: interface traps and oxide charge on the NMOS template (classical models)
    Cox = 3.9 * EPS0 / 7e-9
    V0, I0 = _nmos_iv([], np.arange(0.10, 0.56, 0.025))
    Ic = np.interp(0.30, V0, I0)
    def swing(V, I):
        lg = np.log10(I); return (np.interp(np.log10(Ic) + 0.5, lg, V) - np.interp(np.log10(Ic) - 0.5, lg, V)) * 1e3
    ss0 = swing(V0, I0)
    for dit in (3e11, 1e12):
        V1, I1 = _nmos_iv([SD.Defect("Interface traps Si/SiO2 (D_it)", dit=dit)], np.arange(0.10, 0.56, 0.025))
        dss = swing(V1, I1) - ss0; th = VT * np.log(10) * Q * dit * 1e4 / Cox * 1e3
        check(15, f"NMOS (7 nm SiO2) with D_it {dit:.0e} cm^-2eV^-1: swing increase vs kT/q ln10 C_it/C_ox (mV/dec)",
              dss, th, 0.03, info=f"[SS {ss0:.1f} -> {ss0+dss:.1f} mV/dec at equal I_D]")
    for Qf in (5e11, -5e11):
        V2, I2 = _nmos_iv([SD.Defect("Oxide fixed charge (Qf)", charge=Qf)], np.arange(0., 0.66, 0.05))
        dv = (np.interp(np.log(Ic), np.log(I2), V2) - 0.30) * 1e3
        check(15, f"NMOS with oxide charge {Qf:+.0e} q/cm^2: threshold shift vs -qQ/C_ox (mV)", dv, -Q * Qf * 1e4 / Cox * 1e3, 0.005)
    # 15d: a void (no surface states) = the same box as an insulator region; the geometric fraction
    for mesh in ("rect", "tri"):
        I0b = _bar(mesh=mesh)
        Iv = _bar([SD.Defect("Void", shape="box", x=1000, y=200, z=200, a=2000., b=200., c=200., dit=0.)], mesh=mesh)
        Ir = _bar(extra_reg=M.Reg("Void", 0, 100, 100, 2000, 300, 300, "n", 0, "void region"), mesh=mesh)
        check(15, f"void defect (1/4 of the cross-section, {mesh} mesh) = void region", Iv, Ir, 2e-3,
              info=f"[conductance ratio {Iv/I0b:.4f}, geometric 0.75]")
    # 15e: a metal particle pins the Fermi level at its Schottky barrier (NiSi/Si 0.65 eV)
    for dt in ("n", "p"):
        t = dict(Lx=1000., Ly=1000., Lz=1000., Nx=31, Ny=31, Nz=31, regs=[M.Reg("Si", 0, 0, 0, 1000, 1000, 1000, dt, 1e17, "Si")],
                 cons=[M.Con(0, 0., 1., 0., 1., 0, 0., 4.05, "A"), M.Con(1, 0., 1., 0., 1., 0, 0., 4.05, "B")],
                 dense_x=[], dense_y=[], dense_z=[], sheets=[],
                 defects=[SD.Defect("Metal particle (silicide)", x=500, y=500, z=500, a=200., metal="NiSi")])
        M.setup_device(t, solver=SOLV, models=0); M.run_point(t["cons"], [], None, [0., 0.])
        s = M.pull(); j = int(np.argmin(np.abs(s["y"] - 500))); l = int(np.argmin(np.abs(s["z"] - 500)))
        kind = s["kind"][l, j, :]; i = int(np.argmax(kind != 0)) - 1
        check(15, f"NiSi particle in {dt}-Si 1e17: Ec - EF next to it vs the NiSi/Si barrier 0.65 eV",
              s["Ec"][l, j, i] - s["Efn"][l, j, i], M.schottky_barrier("NiSi", "Si")[0], 0.01, "abs")
    # 15f: exact numbers of states on both meshes: a dislocation (1e6 cm^-1 x 200 nm) + a
    # 20 nm trap sphere; a void's interface states = D_it x Eg x its true surface (a meshed
    # sphere's staircase of faces is ~1.5x larger), resolved and smaller than the mesh
    def states(s):
        if s.get("mesh") == "tri":
            vol = M._PRISM.graph()[6]
            return float(np.nansum(s["raw"]["Ntrap"] * np.asarray(vol) * 1e6))
        fv = lambda c: SD.MeshView._fv(np.asarray(c) * 1e-7)
        Vc = fv(s["z"])[:, None, None] * fv(s["y"])[None, :, None] * fv(s["x"])[None, None, :]
        return float((np.nan_to_num(s["Ntrap"]) * Vc).sum())
    exp = 1e6 * 200e-7 + 1e17 * np.pi / 6 * (20e-7) ** 3
    for mesh in ("rect", "tri"):
        t = M.TEMPLATES["PN Diode"](); t["mesh"] = mesh
        t["defects"] = [SD.Defect("Dislocation (Si)", x=137., z=63., axis="y", density=1e6),
                        SD.Defect("Deep trap (custom)", shape="sphere", x=300, y=100, z=100, a=20., density=1e17)]
        M.setup_device(t, solver=SOLV, models=0); M.run_point(t["cons"], [], None, [0., 0.])
        check(15, f"states of a 200 nm dislocation (1e6 /cm) + a 20 nm trap sphere ({mesh} mesh)", states(M.pull()), exp, 1e-6)
        for a in (100., 12.):
            t = M.TEMPLATES["PN Diode"](); t["mesh"] = mesh
            t["defects"] = [SD.Defect("Void", x=287., y=93., z=101., a=a)]
            M.setup_device(t, solver=SOLV, models=0); M.run_point(t["cons"], [], None, [0., 0.])
            check(15, f"interface states of a {a:g} nm void (D_it 1e12, {mesh} mesh{', below the mesh size' if a < 50 else ''})"
                      " vs D_it Eg pi d^2", states(M.pull()), 1e12 * 1.124 * np.pi * (a * 1e-7) ** 2, 1e-6)


# ------------------------------------------------------------------ 16. adaptive mesh, sweep predictor
def _amr_diode(Nx):
    regs = [M.Reg("Si", 0, 0, 0, 10000, 10000, 10000, "n", 1e16, "n"), M.Reg("Si", 0, 0, 0, 1000, 10000, 10000, "p", 1e19, "p+")]
    cons = [M.con_full(0, 0, 0., "A"), M.con_full(1, 0, 0., "K")]
    return dict(Lx=10000., Ly=10000., Lz=10000., Nx=Nx, Ny=3, Nz=3, regs=regs, cons=cons,
                dense_x=[], dense_y=[], dense_z=[], sheets=[])


def s16_amr_predictor():
    """Adaptive mesh refinement (main.amr_run: split where the solution bends
    within a cell by more than kT/q, solve again from the interpolated
    solution) against meshes refined everywhere; and the sweep predictor
    (secant extrapolation from the previous points) against plain continuation."""
    print("16. Adaptive mesh refinement and the sweep predictor")
    # 16a: a coarse uniform 1-D p+/n diode (15 nodes over 10 um), forward current
    for V in (0.5, 0.7):
        t = _amr_diode(3000); M.setup_device(t, solver=SOLV, models=M.M_DEFAULT, graded=False)
        M.run_point(t["cons"], [], None, [V, 0.]); Iref = L.api3_get_contact_I(0)
        t = _amr_diode(15); M.setup_device(t, solver=SOLV, models=M.M_DEFAULT, graded=False)
        M.run_point(t["cons"], [], None, [V, 0.]); I0 = L.api3_get_contact_I(0)
        t = _amr_diode(15); M.setup_device(t, solver=SOLV, models=M.M_DEFAULT, graded=False)
        ok, _, info = M.amr_run(t, t["cons"], None, None, [V, 0.], solver=SOLV, models=M.M_DEFAULT, graded=False,
                                passes=4, max_nodes=9 * 400)
        check(16, f"coarse p+/n diode (15 nodes over 10 um) after adaptive refinement: I({V} V) vs a 3000-node mesh",
              L.api3_get_contact_I(0), Iref, 0.003,
              info=f"[unrefined {I0/Iref-1:+.2%}; {M.api_Nx()} lines after {len(info)} passes]")
    # 16b: n-JFET template at its default bias: default mesh, refined, and 2.5x finer everywhere
    def jfet(f=1., amr=False):
        t = M.TEMPLATES["n-JFET"](); t["Nx"] = int(t["Nx"] * f); t["Ny"] = int(t["Ny"] * f)
        M.setup_device(t, solver=SOLV, models=t.get("models", M.M_DEFAULT))
        if amr: M.amr_run(t, t["cons"], None, None, None, solver=SOLV, models=t.get("models", M.M_DEFAULT), passes=3)
        else: M.run_point(t["cons"], [], None, None)
        k = next(i for i, c in enumerate(t["cons"]) if c.label.startswith("Drain"))
        return L.api3_get_contact_I(k), M.api_Nx() * M.api_Ny() * M.api_Nz()
    (Ir, Nr), (I0, N0), (Ia, Na) = jfet(2.5), jfet(), jfet(amr=True)
    check(16, "n-JFET template after adaptive refinement: drain current vs a 2.5x finer mesh", Ia, Ir, 0.02,
          info=f"[default mesh {I0/Ir-1:+.1%}; nodes {N0} -> {Na} (finer mesh {Nr})]")
    # 16c: a mesh that resolves the solution gets no new lines
    t = M.TEMPLATES["PN Diode"](); M.setup_device(t, solver=SOLV, models=M.M_DEFAULT)
    _, _, info = M.amr_run(t, t["cons"], None, None, [0.6, 0.], solver=SOLV, models=M.M_DEFAULT, passes=3)
    check(16, "PN Diode template at 0.6 V (resolved): mesh lines added by adaptive refinement",
          float(sum(a for a, _, _ in info)), 0., 0., "abs")
    # 16d: sweep predictor - the same currents with fewer Gummel iterations
    res = {}
    for on in (0, 1):
        L.api3_set_predictor(on)
        t = M.TEMPLATES["NMOS"](); M.setup_device(t, solver=SOLV, models=t["models"])
        g0 = L.api3_get_stat(3)
        R = M.run_sweep(t["cons"], [1], 0., 3., 31, [], None, vapp=[c.V for c in t["cons"]])
        res[on] = (R["I"][:, 1], L.api3_get_stat(3) - g0)
    L.api3_set_predictor(1)
    err = float(np.max(np.abs(res[1][0] / res[0][0] - 1.)))
    check(16, "NMOS output sweep (31 points): drain currents with the sweep predictor vs without (max rel. diff)",
          err, 0., 2e-5, "range", info=f"[Gummel iterations {res[0][1]} -> {res[1][1]}]")


def _alpha_vodm(E, T=300.0):
    """van Overstraeten - de Man ionisation coefficients of Si (1/m), E in V/m,
    with the optical-phonon temperature factor (hbar w = 0.063 eV)."""
    E = np.maximum(np.abs(E), 1.0)
    g = np.tanh(0.063 / (2 * KB * 300.0 / Q)) / np.tanh(0.063 / (2 * KB * T / Q))
    an = g * 7.03e7 * np.exp(-g * 1.231e8 / E)
    ap = g * np.where(E < 4e7, 1.582e8 * np.exp(-g * 2.036e8 / E), 6.71e7 * np.exp(-g * 1.693e8 / E))
    return an, ap


def _ion_integral(x, E, T=300.0):
    """Ionisation integral of a 1-D field: breakdown when it reaches 1."""
    an, ap = _alpha_vodm(E, T)
    c = np.concatenate([[0.], np.cumsum(0.5 * ((an - ap)[1:] + (an - ap)[:-1]) * np.diff(x))])
    return float(np.trapezoid(an * np.exp(-c), x))


def _bv_diode(Nd, Vmax, ii=True, T=300.0, step=1.0, tau=None):
    """Abrupt Si p+(1e19)/n(Nd) diode swept in reverse in `step` V steps with impact
    ionisation: returns (BV from the sweep, BV where the ionisation integral of
    the simulated field reaches 1, converged points, sweep).  tau: an SRH
    lifetime (s) - the multiplied leakage must lie above the current
    resolution for the runaway to show where it should; a shorter lifetime
    raises the leakage without changing the breakdown field."""
    Wp = 1000.
    W = np.sqrt(2 * 11.7 * EPS0 * Vmax / (Q * Nd * 1e6)) * 1e9 * 1.4 + 500.
    Lnm = Wp + W
    xs = M.graded_grid(Lnm, 500, [Wp])
    stack1d([(0, Wp, "Si", 0, 1e19), (Wp, Lnm, "Si", Nd, 0)], xs, [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)],
            models=(M.M_II if ii else 0), solver=(2000, 1000, 500, 1e-9, 1e-7, 1.0, 1.0), T=T)
    if tau: M.api_settau(0, tau, tau)                 # material 0: the Si of the stack
    L.api3_solve()
    cons = [M.Con(0, 0, 1, 0, 1, 0, 0., label="A"), M.Con(1, 0, 1, 0, 1, 0, 0., label="K")]
    Vv, Ii, br = [], [], [False]
    def on_point(k, rec):              # the pre-breakdown branch: up to the first failed point
        if not rec["conv"]: br[0] = True
        if rec["conv"] and not br[0]:
            phi = line(PHI, xs, xs[:3], xs[:3]); Vv.append(rec["V"]); Ii.append(_ion_integral(xs, -np.gradient(phi, xs), T))
    R = M.run_sweep(cons, [0], 0., -Vmax, int(round(Vmax / step)) + 1, on_point=on_point, max_fail=2 if ii else 0)
    A = L.api3_get_contact_A(0) * 1e4
    J = np.abs(R["I"][:, 0]) / A; F = R["F"][:, 0] / A
    bv, how = M.avalanche_bv(R["V"], J, R["conv"], floor=F)
    # where the integral reaches 1 on the pre-breakdown branch: between two of
    # its points, or extrapolated from its last two (past breakdown the solver
    # finds the space-charge-limited avalanche branch, integral ~ 1 + 5e-4)
    vv, ii_ = np.abs(np.array(Vv)), np.array(Ii); bv_int = float("nan")
    if len(ii_) >= 2:
        k = int(np.argmax(ii_ >= 1.0)) if ii_.max() >= 1.0 else len(ii_) - 1
        k = max(k, 1)
        bv_int = float(vv[k - 1] + (vv[k] - vv[k - 1]) * (1.0 - ii_[k - 1]) / (ii_[k] - ii_[k - 1]))
    return (abs(bv) if bv is not None else float("nan")), bv_int, int(np.sum(R["conv"])), R


def s17_avalanche_bjt():
    """Impact ionisation (avalanche breakdown) and the sweep analysis behind
    the I-V tab: the breakdown voltage of abrupt Si junctions against the
    ionisation integral of the simulated field and Baliga's closed form, the
    temperature coefficient, the stored-charge sums, the transit time of a
    short-base diode (the charge-control basis of the quasi-static f_T), and
    the Early-voltage and f_T extraction on exact curves."""
    print("17. Avalanche breakdown (impact ionisation) and BJT analysis (f_T, Early voltage)")
    bv300 = {}
    for Nd, Vmax, tol_b, st, tau in ((1e16, 60., 0.06, 1.0, None), (1e17, 18., None, 0.25, 1e-8)):
        bv, bvi, nc, _ = _bv_diode(Nd, Vmax, step=st, tau=tau); bv300[Nd] = bv
        check(17, f"Si p+/n {Nd:.0e}: avalanche BV from the sweep vs ionisation integral = 1 on the simulated field",
              bv, bvi, 0.03, info=f"[{nc} converged points]")
        if tol_b:
            check(17, f"Si p+/n {Nd:.0e}: BV vs Baliga 5.34e13 N^-3/4", bv, 5.34e13 * Nd ** -0.75, tol_b)
    bv0, _, nc0, R0 = _bv_diode(1e16, 60., ii=False)
    check(17, "Si p+/n 1e16 with impact ionisation off: no breakdown to 60 V (all points converge)",
          float(nc0), float(len(R0["V"])), 0., "abs")
    bv4, bvi4, nc4, _ = _bv_diode(1e16, 70., T=400.)
    bv3 = bv300[1e16]
    check(17, "Si p+/n 1e16 at 400 K: BV from the sweep vs ionisation integral = 1 (temperature factor)",
          bv4, bvi4, 0.03, info=f"[{nc4} converged points]")
    check(17, "Si p+/n 1e16: BV(400 K) / BV(300 K) - avalanche breakdown has a positive temperature coefficient",
          bv4 / bv3, 1.05, 1.30, "range", info=f"[{bv3:.1f} V -> {bv4:.1f} V]")
    # stored charge: api3_carrier_sums vs the node densities times the box volumes
    # (a thick p+ side: electrons injected into it carry under 1 % of the current)
    Wp, Wn = 2000., 2000.; Lnm = Wp + Wn
    xs = M.graded_grid(Lnm, 500, [Wp])
    ys = np.linspace(0, 50e-9, 3)
    stack1d([(0, Wp, "Si", 0, 1e20), (Wp, Lnm, "Si", 1e18, 0)], xs, [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)])
    L.api3_solve(); L.api3_set_contact_V(0, 0.8); L.api3_resolve()
    sh = (3, 3, len(xs)); n = field(NN_, sh); p = field(PP, sh)
    def dual(c):
        m = np.concatenate(([c[0]], 0.5 * (c[1:] + c[:-1]), [c[-1]])); return np.diff(m)
    vol = dual(ys)[:, None, None] * dual(ys)[None, :, None] * dual(xs)[None, None, :]
    Qn, Qp = M.carrier_charge()
    check(17, "stored hole charge: api3_carrier_sums vs sum(p dV) of the node densities", Qp,
          Q * float((p * vol).sum()), 1e-10)
    check(17, "stored electron charge: api3_carrier_sums vs sum(n dV)", Qn, Q * float((n * vol).sum()), 1e-10)
    # short-base diode: excess holes Q = I W^2 / (2 D) -> tau = dQ/dI, the holes
    # counted from the n-side edge of the depletion region (abrupt one-sided junction)
    ni = L.api3_mat_ni(0); Vbi = VT * np.log(1e20 * 1e18 * 1e12 / ni ** 2)
    xd = Wp * 1e-9 + np.sqrt(2 * 11.7 * EPS0 * (Vbi - 0.81 - 2 * VT) / (Q * 1e18 * 1e6))
    nreg = xs >= xd
    def state(V):
        L.api3_set_contact_V(0, V); L.api3_resolve()
        pp = line(PP, xs, xs[:3], xs[:3]); mp = line(MUP, xs, xs[:3], xs[:3])
        return Q * np.trapezoid(np.where(nreg, pp, 0.), xs), L.api3_get_contact_I(0) / (L.api3_get_contact_A(0)), mp
    (Q1, J1, mp), (Q2, J2, _) = state(0.80), state(0.82)
    Dp = float(np.median(mp[nreg])) * VT
    Wb = xs[-1] - xd
    check(17, "short-base p+/n diode (2 um, 1e18): stored-hole transit time dQ/dJ vs W^2/(2 D_p)",
          (Q2 - Q1) / (J2 - J1), Wb ** 2 / (2 * Dp), 0.05, info="[the charge-control basis of the quasi-static f_T]")
    # extraction formulas on exact curves
    Vc = np.linspace(0, 5, 26); VA = 37.5; I0 = 2e-3
    Ic = I0 * (1 + Vc / VA) * (1 - np.exp(-Vc / 0.02))
    ev = M.early_voltage(Vc, Ic, np.ones_like(Vc, bool))
    check(17, "Early voltage extracted from an exact output curve I0 (1 + V/V_A)(1 - e^(-V/20 mV))",
          ev["VA"] if ev else float("nan"), VA, 1e-3)
    Vb = np.linspace(0.6, 0.8, 201); Is = 1e-16; Cj = 2e-13; tf = 5e-12
    Icb = Is * np.exp(Vb / VT); Ib = Icb / 80.; Qb = Cj * Vb + tf * Icb
    g = M.bjt_gain_ft(Vb, Ib, Icb, Qb, np.ones_like(Vb, bool))
    fth = lambda I: (I / VT) / (2 * np.pi * (Cj + tf * I / VT))
    check(17, "quasi-static f_T = dI_C / (2 pi dQ) on an exact charge-control model (max rel. error)",
          float(np.max(np.abs(g["fT"] / fth(g["IcT"]) - 1))), 0., 2e-3, "range")
    Vb2 = np.arange(0.60, 0.9001, 0.025); Ic2 = Is * np.exp(Vb2 / VT)
    g2 = M.bjt_gain_ft(Vb2, Ic2 / 80., Ic2, Cj * Vb2 + tf * Ic2, np.ones_like(Vb2, bool))
    check(17, "f_T on a coarse Gummel sweep (25 mV steps), placed at the interval's log-mean I_C (max rel. error)",
          float(np.max(np.abs(g2["fT"] / fth(g2["IcT"]) - 1))), 0., 0.05, "range")
    check(17, "current gain I_C / I_B on the same model", float(np.median(g["beta"])), 80., 1e-12)


def _mob_core(mat, N, typ, T=300.0):
    """Low-field mobility (cm^2/Vs) the core uses in a uniform bar of `mat`
    doped N (cm^-3) of type n or p, read back at the middle node."""
    xs = np.linspace(0, 1e-6, 21)
    stack1d([(0, 1000, mat, N if typ == "n" else 0, N if typ == "p" else 0)], xs,
            [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)], T=T)
    L.api3_solve()
    return float(line(MUN if typ == "n" else MUP, xs, xs[:3], xs[:3])[10]) * 1e4


def s18_parameters_analysis():
    print("18. Material parameters (mobility tables, temperature), core limits and the I-V extraction functions")
    # Masetti 1983 (Si, As set for electrons, B set for holes), independent of the core
    def masetti(N, hole, T=300.):
        if hole: m1, m2, mu1, Pc, Cr, Cs, a, b, mL = 44.9, 0., 29.0, 9.23e16, 2.23e17, 6.10e20, 0.719, 2., 470.5 * (T / 300) ** -2.2
        else: m1, m2, mu1, Pc, Cr, Cs, a, b, mL = 52.2, 52.2, 43.4, 0., 9.68e16, 3.43e20, 0.680, 2., 1417. * (T / 300) ** -2.5
        return m1 * np.exp(-Pc / N) + (mL - m2) / (1 + (N / Cr) ** a) - mu1 / (1 + (Cs / N) ** b)
    for N in (1e15, 1e17, 1e19, 1e20):
        check(18, f"Si electron mobility at {N:.0e} cm^-3 vs Masetti 1983", _mob_core("Si", N, "n"), masetti(N, False), 2e-3)
        check(18, f"Si hole mobility at {N:.0e} cm^-3 vs Masetti 1983", _mob_core("Si", N, "p"), masetti(N, True), 2e-3)
    check(18, "Si electron mobility at 1e15 cm^-3, 400 K (lattice term (T/300)^-2.5)",
          _mob_core("Si", 1e15, "n", 400.), masetti(1e15, False, 400.), 2e-3)
    mu_sic = 15.9 + (124. - 15.9) / (1 + (1e18 / 1.76e19) ** 0.34)
    check(18, "4H-SiC hole mobility at 1e18 cm^-3 vs Schaffer et al. 1994 (124, 15.9, 1.76e19, 0.34)",
          _mob_core("4H-SiC", 1e18, "p"), mu_sic, 2e-3)
    # temperature: built-in voltage and n_i of a Si junction at 250 and 400 K
    for T in (250., 400.):
        VTT = KB * T / Q; xs = np.linspace(0, 2e-6, 201)
        stack1d([(0, 1000, "Si", 0, 1e17), (1000, 2000, "Si", 1e17, 0)], xs, [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)], T=T)
        L.api3_solve(); ni = L.api3_mat_ni(0); phi = line(PHI, xs, xs[:3], xs[:3])
        Eg = 1.170 - 4.73e-4 * T * T / (T + 636.)
        ni_th = np.sqrt(2.86e25 * (T / 300) ** 1.58 * 3.10e25 * (T / 300) ** 1.85) * np.exp(-Eg / (2 * VTT))
        check(18, f"Si n_i at {T:.0f} K vs Green's N_c, N_v and E_g(T)", ni, ni_th, 1e-6)
        check(18, f"Si p-n built-in voltage at {T:.0f} K", phi[-1] - phi[0], VTT * np.log(1e46 / ni ** 2), 1e-4)
    # core limits and getters
    t = M.TEMPLATES["PN Diode"]()
    base = t["cons"][0]
    t["cons"] = t["cons"] + [copy.deepcopy(base) for _ in range(33 - len(t["cons"]))]
    try: M.setup_device(t); err = ""
    except ValueError as e: err = str(e)
    check(18, "33 contacts: a clear error instead of a silently dropped contact", float("too many contacts" in err), 1., 1., "range")
    M.api_init(); gphi = M._f("api3_get_phi", M.D, M.I)
    check(18, "core getters return NaN for a bad index / before a grid exists",
          float(all(np.isnan(v) for v in (M.api_xs(-1), M.api_ys(10**6), gphi(10**9)))), 1., 1., "range")
    # extraction functions on exact curves
    for T in (250., 300., 400.):
        VTT = KB * T / Q
        for n_true in (1.0, 1.7):
            V = np.linspace(0.05, 0.9, 86); J0, Rs = 1e-12, 2e-3; J = np.zeros_like(V)
            for k, v in enumerate(V):                    # J = J0 (exp((V - J Rs)/(n kT/q)) - 1), by bisection in log J
                lo, hi = -60., 10.
                for _ in range(200):
                    mid = 0.5 * (lo + hi); f = np.exp(mid) - J0 * np.expm1((v - np.exp(mid) * Rs) / (n_true * VTT))
                    lo, hi = (mid, hi) if f < 0 else (lo, mid)
                J[k] = np.exp(0.5 * (lo + hi))
            r = M.diode_ideality(V, J, T=T)
            check(18, f"ideality factor from J0(exp((V-J Rs)/(n kT/q))-1), n={n_true}, {T:.0f} K, series resistance",
                  r["n"] if r else float("nan"), n_true, 0.02)
    Vt, k_, Vds = 0.45, 2e-4, 0.05
    Vg = np.linspace(0, 1.5, 61)
    Ilin = np.where(Vg >= Vt + Vds / 2, k_ * (Vg - Vt - Vds / 2) * Vds, 1e-12 * np.exp((Vg - Vt) / 0.03))
    th = M.threshold_voltage(Vg, Ilin, Vds)
    check(18, "V_th, linear region (V_DS = 50 mV): tangent at max g_m minus V_DS/2 on an exact curve",
          th["Vth"] if th else float("nan"), Vt, 1e-6, "abs")
    Isat = np.where(Vg >= Vt, 0.5 * k_ * (Vg - Vt) ** 2, 0.)
    th = M.threshold_voltage(Vg, Isat, 1.5)
    check(18, "V_th, saturation (V_DS = 1.5 V): sqrt(I_D) extrapolation on an exact square-law curve",
          th["Vth"] if th else float("nan"), Vt, 1e-6, "abs")
    rng = np.random.default_rng(1)
    Iss = 1e-15 * 10 ** (Vg / 0.075); Iss = np.minimum(Iss, 1e-6) + 1e-14 * rng.random(len(Vg))
    sw = M.subthreshold_swing(Vg, Iss, floor=np.full_like(Vg, 1e-14))
    check(18, "subthreshold swing 75 mV/dec with a noisy resolution floor", sw["SS"] if sw else float("nan"), 75., 0.01)


def _mos_cap(Na_cm3=1e17, tox=10e-9, phim=4.05):
    """1-D MOS capacitor (p-Si, face gate) as in section 6: (x, ys, gate id, Cox, ni)."""
    x = geo_grid(1.5e-6, 0.1e-9, 1.06, 20e-9); Nx = len(x); ys = np.linspace(0, 20e-9, 3)
    M.api_init(); M.api_gridc(Nx, 3, 3, (D3 * Nx)(*x), (D3 * 3)(*ys), (D3 * 3)(*ys)); M.api_solver(*SOLV)
    L.api3_set_models(0)
    si = M.api_addmat(0, 300.0); M.api_region(0, 0, 0, Nx - 1, 2, 2, si, 0.0, Na_cm3 * 1e6)
    M.api_clrcon()
    g = L.api3_add_contact_ex(0, 0, 2, 0, 2, 0, 0, 2, 0.0, phim, tox, 0.0)
    L.api3_add_contact_ex(1, 0, 2, 0, 2, 0, 0, 0, 0.0, 0.0, 0.0, 0.0)
    L.api3_solve()
    return x, ys, g, 3.9 * EPS0 / tox, L.api3_mat_ni(0)


def s19_mosfet_analysis():
    print("19. Capacitance (quasi-static C-V), on-resistance, Joule breakdown, current flowlines")
    EPS = 11.7 * EPS0
    # abrupt symmetric junction: C = sqrt(q eps N_eff / 2 (Vbi + VR - 2kT/q)) per area
    Na = Nd = 1e16; Lnm = 12000.; xs = np.linspace(0, Lnm * 1e-9, 961)
    cons = [M.Con(0, 0, 1, 0, 1, 0, label="anode"), M.Con(1, 0, 1, 0, 1, 0, label="cathode")]
    for VR in (0.0, 1.0, 10.0):
        stack1d([(0, Lnm / 2, "Si", 0, Na), (Lnm / 2, Lnm, "Si", Nd, 0)], xs, [(0, 0, -VR, 0.0), (1, 0, 0.0, 0.0)])
        L.api3_solve(); ni = L.api3_mat_ni(0)
        r = M.cap_matrix(cons, M.con_groups(cons), vapp=[-VR, 0.], dV=5e-3)
        Vbi = VT * np.log(Na * Nd * 1e12 / ni ** 2); Neff = 0.5 * Na * 1e6
        Cth = np.sqrt(Q * EPS * Neff / (2 * (Vbi + VR - 2 * VT)))
        check(19, f"junction capacitance at VR = {VR:g} V vs depletion formula", r["K"][0, 0] / M.api_conA(0), Cth, 1e-3)
        if VR == 10.0:
            check(19, "junction: charge conservation (column sums of dQ/dV)", r["neutral"], 0., 1e-9, "range")
            check(19, "junction: reciprocity C_ac = C_ca", abs(r["K"][0, 1] / r["K"][1, 0] - 1), 0., 1e-6, "range")
    # MOS capacitor: low-frequency C-V against the exact Poisson-Boltzmann surface charge
    Nam = 1e17 * 1e6; tox = 10e-9
    x, ys, g, Cox, ni = _mos_cap()
    Eg = 1.170 - 4.73e-4 * 300 ** 2 / 936.; Ws = 4.05 + Eg - VT * np.log(3.10e25 / Nam)
    VFB = 4.05 - Ws; phiF = VT * np.log(Nam / ni); VTth = VFB + 2 * phiF + np.sqrt(4 * EPS * Q * Nam * phiF) / Cox
    def Qs(psi):
        u = psi / VT; F = np.sqrt(max((np.exp(-u) + u - 1) + (ni / Nam) ** 2 * (np.exp(u) - u - 1), 0.))
        return -np.sign(psi) * np.sqrt(2 * EPS * VT * Q * Nam) * F
    def Cs(psi, h=1e-5):
        return EPS / np.sqrt(EPS * VT / (Q * Nam)) if abs(psi) < 1e-4 else -(Qs(psi + h) - Qs(psi - h)) / (2 * h)
    mos = [M.Con(0, 0, 1, 0, 1, 2, label="gate"), M.Con(1, 0, 1, 0, 1, 0, label="bulk")]
    for VG, what in ((VFB - 1.0, "accumulation"), (VFB, "flat band"), (VFB + 0.5, "depletion"), (VTth + 1.0, "inversion")):
        L.api3_set_contact_V(g, VG); L.api3_resolve()
        phi = line(PHI, x, ys, ys); psis = phi[0] - phi[-1]
        r = M.cap_matrix(mos, M.con_groups(mos), vapp=[VG, 0.], dV=5e-3)
        check(19, f"MOS C/Cox in {what} vs exact low-frequency curve", r["K"][0, 0] / M.api_conA(0) / Cox,
              1 / (1 + Cox / Cs(psis)), 1e-3)
        if what == "depletion":
            Eox = M.api_insE((D3 * 3)())
            check(19, "largest oxide field = |Q_s| / eps_ox in depletion (Gauss)", Eox, abs(Qs(psis)) / (3.9 * EPS0), 1e-3)
        if what == "inversion":
            check(19, "MOS inversion layer belongs to the bulk (charge conservation)", r["neutral"], 0., 1e-9, "range")
    # output-charge quantities of an analytic C(V) = C0 / sqrt(1 + V/Vb)
    C0, Vb = 1e-12, 0.7; Vv = np.linspace(0, 400, 4001); Cv = C0 / np.sqrt(1 + Vv / Vb); U = 1 + 400 / Vb
    m = M.oss_metrics(Vv, Cv, V0=0.)
    Qth = 2 * C0 * Vb * (np.sqrt(U) - 1); Eth = C0 * Vb ** 2 * ((2 / 3) * (U ** 1.5 - 1) - 2 * (np.sqrt(U) - 1))
    check(19, "C_o(tr) = Q_oss / V of an analytic C(V)", m["Ctr"][-1], Qth / 400, 1e-4)
    check(19, "C_o(er) = 2 E_oss / V^2 of an analytic C(V)", m["Cer"][-1], 2 * Eth / 400 ** 2, 1e-4)
    # resistor bar: on-resistance from the slope of I(V), and the Joule share of two regions
    L1 = 10000.; xs = np.linspace(0, L1 * 1e-9, 401)
    bar = [M.Con(0, 0, 1, 0, 1, 0, label="a"), M.Con(1, 0, 1, 0, 1, 0, label="b")]
    stack1d([(0, L1, "Si", 1e16, 0)], xs, [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)]); L.api3_solve()
    Rw = M.run_sweep(bar, [0], 0.0, 0.05, 3, vapp=[0., 0.])
    R1 = M.rdson_lin(Rw["V"], -Rw["I"][:, 1], Rw["conv"])[0]
    mu = _mob_core("Si", 1e16, "n") * 1e-4
    stack1d([(0, L1, "Si", 1e16, 0)], xs, [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)]); L.api3_solve()
    A = M.api_conA(0)
    check(19, "R_DS(on)-style slope of a resistor bar = L / (q mu N A)", abs(R1), L1 * 1e-9 / (Q * mu * 1e22 * A), 1e-3)
    stack1d([(0, L1 / 2, "Si", 1e16, 0), (L1 / 2, L1, "Si", 1e17, 0)], xs, [(0, 0, 0.05, 0.0), (1, 0, 0.0, 0.0)])
    L.api3_solve(); s = M.pull(); I0 = abs(s["I"][0])
    regs = [M.Reg("Si", 0, 0, 0, L1 / 2, 1e9, 1e9, "n", 1e16), M.Reg("Si", L1 / 2, 0, 0, L1, 1e9, 1e9, "n", 1e17)]
    own = M.owner_grid(regs, s["x"] * 1e-9, s["y"] * 1e-9, s["z"] * 1e-9)
    b = M.joule_breakdown(s, own, 2)
    mu2 = _mob_core("Si", 1e17, "n") * 1e-4
    stack1d([(0, L1 / 2, "Si", 1e16, 0), (L1 / 2, L1, "Si", 1e17, 0)], xs, [(0, 0, 0.05, 0.0), (1, 0, 0.0, 0.0)])
    L.api3_solve()
    for k, (N, mk) in enumerate(((1e16, mu), (1e17, mu2))):
        check(19, f"Joule share P/I^2 of the {N:.0e} half vs L / (q mu N A)", b["P"][k] / I0 ** 2,
              L1 / 2 * 1e-9 / (Q * mk * N * 1e6 * A), 0.02)
    check(19, "Joule power in the bar / terminal power V.I", b["Ptot"] / (0.05 * I0), 1.0, 2e-3)
    # VDMOS (IRLZ44N-like): off-state capacitances, flowlines from the face currents
    t = M.TEMPLATES["RW: Si MOSFET 55V (IRLZ44N)"](); cons = t["cons"]
    G = [k for k, c in enumerate(cons) if c.bc == 2]; Dn = [k for k, c in enumerate(cons) if c.label == "Drain"]
    S = [k for k in range(len(cons)) if k not in G + Dn]
    M.setup_device(t, models=t.get("models", M.M_DEFAULT)); ok = M.api_solve(); s = M.pull()
    psi, ch, cvv, err = M.stream_function_faces(s["Fx"][1, :, :-1], s["Fy"][1, :-1, :], s["x"], s["y"])
    check(19, "VDMOS flowlines: stream function range x width = drain current", np.ptp(psi) * t["Lz"] * 1e-7,
          abs(s["I"][Dn[0]]), 1e-4)
    check(19, "VDMOS flowlines: path independence of the stream function", err, 0., 1e-5, "range")
    vapp = [c.V for c in cons]
    for c in G: vapp[c] = 0.; M.api_setV(c, 0.)
    Cg = []
    for VD in (1.0, 10.0):
        for c in Dn: vapp[c] = VD; M.api_setV(c, VD)
        M.api_resolve()
        r = M.cap_matrix(cons, [("G", G), ("D", Dn), ("S", S)], vapp=vapp, ref=2); Cg.append(r)
    r = Cg[1]
    check(19, "VDMOS off state: every domain belongs to one terminal (exact C)", float(r["meet"]), 0., 0., "range")
    check(19, "VDMOS off state: reciprocity C_gd = C_dg", r["recip"], 0., 1e-3, "range")
    check(19, "VDMOS off state: charge conservation", r["neutral"], 0., 1e-8, "range")
    check(19, "VDMOS C_oss falls from 1 V to 10 V (drain depletion widens)", Cg[1]["K"][1, 1] / Cg[0]["K"][1, 1], 0., 0.5, "range")
    # particles follow the field: solid-body rotation keeps their radius
    gg = np.linspace(-1, 1, 101); X, Y = np.meshgrid(gg, gg)
    fp = M.FlowParticles(-Y, X, gg, gg, thr=1e-3, n=200, G=200, seed=3); fp.life[:] = 1e9
    P0 = fp.to_data(fp.P); r0 = np.hypot(*P0.T)
    for _ in range(100): fp.step(0.02, 1.0)
    r1 = np.hypot(*fp.to_data(fp.P).T); kk = (r0 < 0.9) & (r1 < 0.95)
    check(19, "animation particles stay on their current line (rotation, radius change)",
          float(np.max(np.abs(r1 - r0)[kk] / r0[kk])), 0., 2e-3, "range")
    # 3-D particles (the shipped grid, a flattened view box): a helix - rotation
    # about z plus a drift along +z - keeps their distance from the axis
    g3 = np.linspace(-1, 1, 101); gz = np.linspace(0., 1., 5)
    Zg, Yg, Xg = np.meshgrid(gz, g3, g3, indexing="ij")              # arrays (Nz, Ny, Nx)
    fp3 = M.FlowParticles3D(-Yg, Xg, 0.3 * np.ones_like(Xg), g3, g3, gz, thr=1e-3, n=300,
                            box=(1., 0.5, 0.3), seed=4)
    fp3.life[:] = 1e9; a0 = fp3.age.copy()
    P0 = fp3.to_phys(fp3.P); r0 = np.hypot(P0[:, 0], P0[:, 1]); z0 = P0[:, 2].copy()
    for _ in range(100): fp3.step(0.02, 1.0)
    P1 = fp3.to_phys(fp3.P); r1 = np.hypot(P1[:, 0], P1[:, 1])
    kk = (fp3.age > a0 + 1.99) & (r0 > 0.1) & (r0 < 0.9) & (r1 < 0.95)     # never reborn
    check(19, "3-D animation particles stay on their current line (helix, radius change)",
          float(np.max(np.abs(r1 - r0)[kk] / r0[kk])) if kk.any() else 1., 0., 2e-3, "range")
    check(19, "3-D animation particles move with the current (helix drift along +z)",
          float(np.mean(P1[kk, 2] > z0[kk])) if kk.any() else 0., 1., 1., "range")
    # band-tail D_it (4H-SiC/SiO2): the levels hold D_edge * E_t of acceptor states
    lv = M.SD.dit_levels(5.7e13, 1e-15, 3.23, tail=0.067)
    check(19, "D_it band tail: total acceptor states = D_edge E_t (1 - e^-8)", sum(n for _, n in lv),
          5.7e13 * 0.067 * (1 - np.exp(-8.)), 2e-2)


# ------------------------------------------------------------------ v0.2.5
def _sic_bar(axis, typ, N=1e16, caxis="y", mesh="rect", Lnm=2000., thin=True):
    """4H-SiC bar Lnm long along `axis` (x or y), 400 x 400 nm, doped N (cm^-3)
    of type typ, ideal ohmic contacts on its two end faces, set up through
    main.setup_device with the device's c-axis.  Returns (R in ohm at 10 mV,
    displayed electron and hole mobility mid-bar in cm^2/Vs)."""
    L3 = {"x": 400., "y": 400., "z": 400.}; L3[axis] = Lnm
    n3 = {"x": 9, "y": 9, "z": 9}; n3[axis] = 41
    f0 = {"x": 0, "y": 2}[axis]
    t = dict(Lx=L3["x"], Ly=L3["y"], Lz=L3["z"], Nx=n3["x"], Ny=n3["y"], Nz=n3["z"],
             regs=[M.Reg("4H-SiC", 0, 0, 0, L3["x"], L3["y"], L3["z"], typ, N, typ)],
             cons=[M.Con(f0, 0., 1., 0., 1., 0, 0., 4.05, "A"), M.Con(f0 + 1, 0., 1., 0., 1., 0, 0., 4.05, "B")],
             dense_x=[], dense_y=[], dense_z=[], sheets=[], mesh=mesh, caxis=caxis, tri_thin=thin)
    xs, ys, zs = M.setup_device(t, solver=SOLV, models=0)
    M.run_point(t["cons"], [], None, [0.01, 0.])
    sh = (len(zs), len(ys), len(xs))
    mid = tuple(k // 2 for k in sh)
    return (0.01 / abs(L.api3_get_contact_I(0)), float(field(MUN, sh)[mid]) * 1e4, float(field(MUP, sh)[mid]) * 1e4)


def s20_sic_anisotropy():
    print("20. 4H-SiC c-axis mobility anisotropy: bars along and across the c-axis, drift-layer resistance")
    ref = {"n": 0.83, "p": 1.15}                 # mu_perp/mu_par, Burin et al. (arXiv:2410.06798)
    for typ, N in (("n", 1e16), ("p", 1e17)):
        Rx, mnx, mpx = _sic_bar("x", typ, N)
        Ry, mny, mpy = _sic_bar("y", typ, N)
        check(20, f"{typ}-SiC {N:.0e}: R along c / R across c = mu_perp/mu_par", Ry / Rx, ref[typ], 1e-6)
        mu, muy = (mnx, mny) if typ == "n" else (mpx, mpy)
        check(20, f"{typ}-SiC: the mobility map shows the in-plane value in both bars", muy, mu, 1e-9,
              info=f"[{mu:.1f} cm2/Vs]")
    Rx, _, _ = _sic_bar("x", "n", caxis="x"); Ry, _, _ = _sic_bar("y", "n", caxis="x")
    check(20, "c-axis = x: the x bar conducts better (R_x/R_y = 0.83)", Rx / Ry, 0.83, 1e-6)
    Rx, _, _ = _sic_bar("x", "n", caxis="off"); Ry, _, _ = _sic_bar("y", "n", caxis="off")
    check(20, "c-axis off: isotropic, as before v0.2.5", Ry / Rx, 1.0, 1e-9)
    Ry, _, _ = _sic_bar("y", "n")
    Rt, _, _ = _sic_bar("y", "n", mesh="tri", thin=False)
    check(20, "prism mesh with every node = tensor mesh (bar along c)", Rt, Ry, 1e-6)
    Rt, _, _ = _sic_bar("y", "n", mesh="tri", thin=True)
    check(20, "thinned prism mesh (edge-projected tensor), bar along c", Rt, Ry, 1e-2)
    # drift layer of a vertical device: 10 um, 8e15 cm^-3, conducting along c
    W, Nd = 10e-6, 8e15
    R, mu_perp, _ = _sic_bar("y", "n", N=Nd, Lnm=W * 1e9)
    A = (400e-9) ** 2
    rsp = R * A * 1e4 * 1e3                     # mOhm cm^2
    rsp_perp = W / (Q * mu_perp * 1e-4 * Nd * 1e6) * 1e4 * 1e3
    check(20, "drift layer 10 um, 8e15: R_on,sp = W/(q mu_par N)", rsp, rsp_perp * 0.83, 1e-4,
          info=f"[{rsp_perp:.3f} -> {rsp:.3f} mOhm cm2, mu_perp {mu_perp:.0f} cm2/Vs]")


def _sic_mos(NA=1e17, dit=1.5e13, nox=0., Lch=2000., oxide=False, qf=0.):
    """4H-SiC n-MOSFET cross-section (x along the channel, y depth): p-body
    NA, n+ source/drain 1e19, n+ poly gate (4.1 eV) over 50 nm SiO2 - a face
    gate with oxide charge nox (q/cm^2), or with oxide=True a meshed oxide
    under a metal gate (no source/drain: a MOS capacitor) with the defect
    'Oxide fixed charge' qf - band-tail interface traps of D_edge dit
    (cm^-2 eV^-1; 0: none).  Contacts: source, drain, gate, body."""
    if oxide:
        Lx, Ly, Lz, tox = 200., 1050., 100., 50.
        regs = [M.Reg("4H-SiC", 0, tox, 0, Lx, Ly, Lz, "p", NA, "p-body"),
                M.Reg("SiO2", 0, 0, 0, Lx, tox, Lz, "i", 0., "gate oxide")]
        cons = [M.con_full(2, 2, 0., "Gate", 4.1), M.con_full(3, 0, 0., "Body")]
        t = dict(Lx=Lx, Ly=Ly, Lz=Lz, Nx=5, Ny=60, Nz=3, regs=regs, cons=cons,
                 dense_x=[], dense_y=[0., tox], dense_z=[], sheets=[])
    else:
        Lx, Ly, Lz = Lch + 1000., 1500., 100.
        regs = [M.Reg("4H-SiC", 0, 0, 0, Lx, Ly, Lz, "p", NA, "p-body"),
                M.Reg("4H-SiC", 0, 0, 0, 500., 200., Lz, "n", 1e19, "n+ source"),
                M.Reg("4H-SiC", Lx - 500., 0, 0, Lx, 200., Lz, "n", 1e19, "n+ drain")]
        cons = [M.con_part(2, 0., 450. / Lx, 0., 1., 0, 0., "Source"),
                M.con_part(2, (Lx - 450.) / Lx, 1., 0., 1., 0, 0.05, "Drain"),
                M.con_part(2, 450. / Lx, (Lx - 450.) / Lx, 0., 1., 2, 0., "Gate", 4.1, tox=50., nox=nox),
                M.con_full(3, 0, 0., "Body")]
        t = dict(Lx=Lx, Ly=Ly, Lz=Lz, Nx=60, Ny=60, Nz=3, regs=regs, cons=cons,
                 dense_x=[500., Lx - 500.], dense_y=[0., 200.], dense_z=[], sheets=[])
    t["defects"] = ([SD.Defect("Interface traps 4H-SiC/SiO2: band tail", dit=dit)] if dit > 0 else []) \
        + ([SD.Defect("Oxide fixed charge (Qf)", charge=qf)] if qf else [])
    return t


def _col(which, t, xs, ys, zs):
    """Field `which` down the middle of the device (x and z centre)."""
    return field(which, (len(zs), len(ys), len(xs)))[len(zs) // 2, :, len(xs) // 2]


def _mu_fe(t, VG, T=300., models=None):
    """Transfer curve at V_DS = 50 mV: (I_D, mu_FE cm^2/Vs, E_eff V/cm).
    mu_FE = g_m L / (W C_ox V_DS); E_eff = E(10 nm) + q N_inv / (2 eps) at
    the channel centre (Gauss: the field below the inversion layer plus half
    of its charge)."""
    xs, ys, zs = M.setup_device(t, solver=SOLV, models=M.M_DEFAULT | M.M_LB if models is None else models, T=T)
    ys = np.asarray(ys); j = int(np.searchsorted(ys, 10e-9))
    I, E = [], []
    for vg in VG:
        M.run_point(t["cons"], [], None, [0., 0.05, vg, 0.])
        I.append(L.api3_get_contact_I(1))
        phi = _col(PHI, t, xs, ys, zs); n = _col(NN_, t, xs, ys, zs)
        Ninv = float(np.sum(0.5 * (n[1:j + 1] + n[:j]) * np.diff(ys[:j + 1])))
        E.append(abs(phi[j + 1] - phi[j - 1]) / (ys[j + 1] - ys[j - 1]) + Q * Ninv / (2 * 9.7 * EPS0))
    I = np.array(I)
    W, Lch, Cox = t["Lz"] * 1e-9, (t["Lx"] - 1000.) * 1e-9, 3.9 * EPS0 / 50e-9
    return I, np.gradient(I, VG) * Lch / (W * Cox * 0.05) * 1e4, np.array(E) * 1e-2


def s21_sic_channel():
    print("21. 4H-SiC channel mobility: Coulomb term, interface charge, field-effect mobility, temperature")
    # the Coulomb term against Uhnevionak's Eq. 26 (independent implementation, cm units)
    a, tr = np.log([1e15, 1e16, 5e16, 5e17]), np.log([2.8e16, 8e16, 2.5e17, 1.55e18])
    def inv_mu_c(F, n, NC, NA, T):
        r = NC / 1e11; f = 1. - np.exp(-(F / 2e5) ** 2)
        ntr = np.exp(np.interp(np.log(NA), a, tr))
        return r ** 0.5 * f / (40. * (T / 300.) * (1. + (n / (ntr * r)) ** 1.5))
    err = 0.
    for T in (300., 450.):
        M.api_init(); mi = M.api_addmat(M.MATS["4H-SiC"], T)
        for F, n, NC, NA in ((1e5, 1e17, 1e12, 1e17), (5e5, 3e18, 4e12, 3e15), (1e6, 1e19, 2e11, 8e17),
                             (3e5, 1e16, 1e13, 2e16)):
            c = L.api3_coulomb_inv(mi, F * 1e2, n * 1e6, NC * 1e4, NA * 1e6)
            err = max(err, abs(c / inv_mu_c(F, n, NC, NA, T) - 1.))
    check(21, "Coulomb mobility = Uhnevionak Eq. 26 (8 points, 300/450 K, n_trans of Table 5)", err, 0., 1e-12, "range")
    # the interface charge N_C the term sees: oxide charge, fixed charge on oxide nodes, trapped charge
    t = _sic_mos(dit=0., nox=2e12)
    xs, ys, zs = M.setup_device(t, solver=SOLV, models=M.M_DEFAULT | M.M_LB)
    M.run_point(t["cons"], [], None, [0., 0., 10., 0.])
    nc = _col(34, t, xs, ys, zs) * 1e-4
    check(21, "N_C under a face gate = its oxide charge (2e12 cm^-2), at the surface and 5 nm deep",
          max(abs(nc[0] / 2e12 - 1), abs(nc[int(np.searchsorted(ys, 5e-9))] / 2e12 - 1)), 0., 1e-12, "range")
    t = _sic_mos(dit=0., oxide=True, qf=1e12)
    xs, ys, zs = M.setup_device(t, solver=SOLV, models=M.M_DEFAULT | M.M_LB)
    M.run_point(t["cons"], [], None, [5., 0.])
    ys = np.asarray(ys); js = int(np.searchsorted(ys, 50e-9 - 1e-12))
    check(21, "N_C under a meshed oxide = the 'Oxide fixed charge' on its nodes (1e12 cm^-2)",
          _col(34, t, xs, ys, zs)[js] * 1e-4, 1e12, 1e-9)
    t = _sic_mos(dit=1.5e13)
    xs, ys, zs = M.setup_device(t, solver=SOLV, models=M.M_DEFAULT | M.M_LB)
    M.run_point(t["cons"], [], None, [0., 0.05, 10., 0.])
    tr0 = abs(_col(31, t, xs, ys, zs)[0]) * 0.5 * ys[1]          # trapped charge of the surface node per area
    check(21, "N_C of the band-tail traps = their trapped charge per interface area (V_G 10 V)",
          _col(34, t, xs, ys, zs)[0], tr0, 1e-9, info=f"[{tr0*1e-4:.3g} cm^-2]")
    # field-effect mobility of a long-channel NMOS (L 2 um, 50 nm oxide, N_A 1e17, NO-annealed band tail)
    VG = np.arange(0., 30.01, 1.)
    I, mu, E = _mu_fe(_sic_mos(), VG)
    k = int(np.argmax(mu)); k1 = int(np.argmin(np.abs(E - 1e6)))
    check(21, "peak field-effect mobility (measured 30-40 cm^2/Vs, NO-annealed Si face)", mu[k], 25., 40., "range",
          f"[at V_G {VG[k]:.0f} V, E_eff {E[k]*1e-6:.2f} MV/cm]")
    check(21, "field-effect mobility at E_eff = 1 MV/cm (measured 10-20)", mu[k1], 10., 20., "range",
          f"[V_G {VG[k1]:.0f} V, E_eff {E[k1]*1e-6:.2f} MV/cm]")
    _, mu0, _ = _mu_fe(_sic_mos(), VG, models=M.M_DEFAULT)
    check(21, "the same device at bulk mobility (no surface model): peak mu_FE several times higher",
          mu0.max() / mu[k], 3., 1e3, "range", f"[{mu0.max():.0f} cm^2/Vs]")
    # temperature: N_A 5e17 - the current rises with temperature above threshold (Uhnevionak)
    VG = np.arange(0., 12.01, 1.)
    I3, _, _ = _mu_fe(_sic_mos(NA=5e17), VG, T=300.)
    I4, _, _ = _mu_fe(_sic_mos(NA=5e17), VG, T=400.)
    check(21, "N_A 5e17, V_G 12 V: I_D(400 K) / I_D(300 K) > 1.2", I4[-1] / I3[-1], 1.2, 1e3, "range")
    # the 900 V template as a die (its active area, substrate outside the cell): R_DS(on) 25 -> 150 C
    t = M.TEMPLATES["RW: SiC MOSFET 900V (C3M)"]()
    pw = t["power"]; Acell = t["Lx"] * t["Lz"] * 1e-14; Adie = pw["area"] * 1e-2         # cm^2
    R = {}
    for T in (298., 423.):
        M.setup_device(t, solver=SOLV, models=t["models"], T=T)
        M.run_point(t["cons"], [], None, [0., 0., 15., 15., 0.])
        M.run_point(t["cons"], [], None, [0., 0., 15., 15., 0.25])
        Rc = 0.25 / L.api3_get_contact_I(4)
        R[T] = (Rc * Acell * 1e3 + pw["rsp"]) / Adie + pw["rpkg"]                       # mOhm
    check(21, "SiC 900 V template: die R_DS(on) at 25 C, V_GS 15 V (datasheet 65 mOhm)", R[298.], 65., 0.1)
    check(21, "... R_DS(on)(150 C) / R_DS(on)(25 C) (datasheet 90/65 = 1.38)", R[423.] / R[298.], 1.2, 1.6, "range",
          f"[{R[423.]:.0f} mOhm at 150 C]")


def _ionised(N, T, levels, g, Nband):
    """Closed-form neutrality of one dopant species with its majority
    carriers (Boltzmann): c = N sum_s w_s / (1 + g c / (Nband e^(-dE_s/kT))),
    levels [(w, dE0 eV, alpha eV cm)]; bisection to 1e-15."""
    vt = KB * T / Q
    c1 = [Nband / g * np.exp(-max(E0 - a * N ** (1. / 3.), 0.) / vt) for _, E0, a in levels]
    f = lambda c: c - N * sum(w / (1. + c / x) for (w, _, _), x in zip(levels, c1))
    lo, hi = 0., N
    for _ in range(200):
        m = 0.5 * (lo + hi)
        if f(m) > 0: hi = m
        else: lo = m
    return 0.5 * (lo + hi)


SIC_N = [(0.5, 0.0709, 3.38e-8), (0.5, 0.1237, 4.65e-8)]      # N: hexagonal, cubic sites
SIC_AL = [(1.0, 0.225, 3.2e-8)]


def s22_incomplete_ionisation():
    print("22. Incomplete ionisation (4H-SiC: N on two sites, Al): neutral densities, contacts, blocking junction")
    MI = M.M_INC
    for T in (300., 450.):
        tr = T / 300.
        xs = np.linspace(0, 1e-6, 21)
        stack1d([(0, 1000, "4H-SiC", 0, 1e18)], xs, [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)], T=T, models=MI)
        L.api3_solve()
        p = line(PP, xs, xs[:3], xs[:3])[10] * 1e-6
        pth = _ionised(1e18, T, SIC_AL, 4., 2.64e19 * tr ** 1.5)
        check(22, f"p-SiC 1e18 Al, {T:.0f} K: hole density vs neutrality (closed form)", p, pth, 1e-6,
              info=f"[{100*pth/1e18:.1f} % ionised]")
        stack1d([(0, 1000, "4H-SiC", 1e16, 0)], xs, [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)], T=T, models=MI)
        L.api3_solve()
        n = line(NN_, xs, xs[:3], xs[:3])[10] * 1e-6
        nth = _ionised(1e16, T, SIC_N, 2., 1.73e19 * tr ** 1.5)
        check(22, f"n-SiC 1e16 N (hexagonal + cubic site), {T:.0f} K: electron density vs neutrality", n, nth, 1e-6,
              info=f"[{100*nth/1e16:.1f} % ionised]")
    # a p-SiC resistor between ohmic contacts: the contacts and the bulk carry the ionised density
    xs = np.linspace(0, 2e-6, 41); A = (50e-9) ** 2
    stack1d([(0, 2000, "4H-SiC", 0, 1e18)], xs, [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)], models=MI)
    L.api3_solve(); L.api3_set_contact_V(0, 0.01); L.api3_resolve()
    mu = line(MUP, xs, xs[:3], xs[:3])[20]
    R = 0.01 / L.api3_get_contact_I(0)
    pth = _ionised(1e18, 300., SIC_AL, 4., 2.64e19)
    check(22, "p-SiC 1e18 bar, ohmic contacts: R = L / (q mu p_ionised A)", R, 2e-6 / (Q * mu * pth * 1e6 * A), 1e-6,
          info=f"[{R:.4g} ohm; {R*Q*mu*1e18*1e6*A/2e-6:.1f}x the fully ionised value]")
    # blocking junction (section 4) with the dopants' levels: depletion ionises them, the field stays
    EPS = 9.7 * EPS0; Na, Nd = 1e19, 5e15; Wp, Wd = 500., 25000.; Lnm = Wp + Wd + 500.
    xs = M.graded_grid(Lnm, 420, [Wp, Wp + Wd])
    stack1d([(0, Wp, "4H-SiC", 0, Na), (Wp, Wp + Wd, "4H-SiC", Nd, 0), (Wp + Wd, Lnm, "4H-SiC", 1e19, 0)], xs,
            [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)], solver=(2000, 1000, 500, 1e-8, 1e-6, 1.0, 1.0), models=MI)
    L.api3_solve(); ni = L.api3_mat_ni(0); Vbi = VT * np.log(Na * Nd * 1e12 / ni ** 2)
    L.api3_set_contact_V(0, -1000.); ok = L.api3_resolve()
    phi = line(PHI, xs, xs[:3], xs[:3]); m = (xs > Wp * 1e-9) & (xs < (Wp + Wd) * 1e-9)
    Wth = np.sqrt(2 * EPS * (Vbi + 1000. - 2 * VT) / (Q * Nd * 1e6))
    check(22, "4H-SiC p+/n-/n+ at 1 kV with incomplete ionisation: peak field vs depletion approximation",
          np.max(np.abs(np.gradient(phi, xs)[m])), Q * Nd * 1e6 * Wth / EPS, 5e-3, "rel", "" if ok else "(not converged)")
    # silicon has no level data: the switch changes nothing (bit for bit)
    out = []
    for mdl in (M.M_BGN | M.M_TAU, M.M_BGN | M.M_TAU | MI):
        xs = M.graded_grid(5300., 200, [300.])
        stack1d([(0, 300, "Si", 0, 1e19), (300, 5300, "Si", 1e16, 0)], xs, [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)],
                models=mdl)
        L.api3_solve(); L.api3_set_contact_V(0, 0.5); L.api3_resolve()
        out.append(L.api3_get_contact_I(1))
    check(22, "Si p+/n diode at 0.5 V: the incomplete-ionisation switch changes nothing", out[1], out[0], 0., "abs")


def _erfinv(y):
    lo, hi = -10., 10.
    for _ in range(200):
        m = 0.5 * (lo + hi)
        if math.erf(m) < y: lo = m
        else: hi = m
    return 0.5 * (lo + hi)


def _imp_dev(imps, Lx=200., Ly=2000., Lz=100., NB=1e16, btype="n", Nx=5, Ny=60, Nz=3, mesh="rect", cons=None,
             nodes=None):
    """A Si block with a uniform background (type btype, NB cm^-3) and the
    doping profiles imps; ohmic contacts top and bottom unless given."""
    t = dict(Lx=Lx, Ly=Ly, Lz=Lz, Nx=Nx, Ny=Ny, Nz=Nz,
             regs=[M.Reg("Si", 0, 0, 0, Lx, Ly, Lz, btype, NB, "background")],
             cons=cons or [M.con_full(2, 0, 0., "Top"), M.con_full(3, 0, 0., "Bottom")],
             dense_x=[], dense_y=[], dense_z=[], sheets=[], implants=imps, mesh=mesh)
    if nodes: t["nodes"] = nodes
    return t


def _dual(c):
    c = np.asarray(c, float); d = np.zeros(len(c))
    d[1:] += 0.5 * np.diff(c); d[:-1] += 0.5 * np.diff(c)
    return d


def s23_doping_profiles():
    print("23. Doping profiles (implants, diffusions): node values, junctions, dose, mask edge, sheet resistance")
    # 1-D Gaussian into a uniform background
    pk, Lv, NB = 1e19, 200., 1e16
    t = _imp_dev([M.Implant("p", pk, "y0", 0., 1e9, 0., 1e9, "gauss", Lv, 0., 0.8)], NB=NB)
    xs, ys, zs = M.setup_device(t, solver=SOLV, models=0); L.api3_solve()
    ys = np.asarray(ys); net = _col(14, t, xs, ys, zs) * 1e-6
    th = NB - pk * np.exp(-(ys * 1e9 / Lv) ** 2)
    check(23, "Gaussian profile: node values = N_B - peak exp(-(y/Lv)^2) (tensor mesh)",
          float(np.max(np.abs(net - th) / (NB + pk * np.exp(-(ys * 1e9 / Lv) ** 2)))), 0., 1e-12, "range")
    k = int(np.nonzero(np.diff(np.sign(net)))[0][0])
    yj = ys[k] - net[k] * (ys[k + 1] - ys[k]) / (net[k + 1] - net[k])
    yth = Lv * np.sqrt(np.log(pk / NB)) * 1e-9
    check(23, "junction depth = Lv sqrt(ln(peak/N_B)) within one mesh step", abs(yj - yth),
          0., ys[k + 1] - ys[k], "range", f"[{yj*1e9:.2f} vs {yth*1e9:.2f} nm, step {(ys[k+1]-ys[k])*1e9:.2f} nm]")
    dose = float(np.sum((NB - net) * _dual(ys))) * 1e2              # cm^-2 (net in cm^-3, ys in m)
    check(23, "dose = sqrt(pi)/2 peak Lv (node sums with the box-method volumes)", dose, 0.5 * np.sqrt(np.pi) * pk * Lv * 1e-7,
          1e-2)
    # the same on the triangular-prism mesh (node values at the prism nodes)
    t = _imp_dev([M.Implant("p", pk, "y0", 0., 1e9, 0., 1e9, "gauss", Lv, 0., 0.8)], NB=NB, mesh="tri")
    M.setup_device(t, solver=SOLV, models=0); L.api3_solve()
    pos = M._PRISM.graph()[7].reshape(-1, 3) * 1e9; N = len(pos)
    buf = (D3 * N)(); M.api_bulk(14, buf); netp = np.frombuffer(buf, np.float64, count=N) * 1e-6
    thp = NB - pk * np.exp(-(pos[:, 1] / Lv) ** 2)
    check(23, "... prism mesh: node values = the profile at the node positions",
          float(np.max(np.abs(netp - thp) / (NB + pk * np.exp(-(pos[:, 1] / Lv) ** 2)))), 0., 1e-12, "range")
    # a mask edge: half the peak under the edge, the lateral junction where the profile says
    pk, Lv, r, NB, xe = 1e18, 300., 0.8, 1e16, 1000.
    t = _imp_dev([M.Implant("p", pk, "y0", 0., xe, 0., 1e9, "gauss", Lv, 0., r)], Lx=2000., Ly=1500., NB=NB,
                 Nx=60, Ny=40, nodes={"x": [xe]})
    xs, ys, zs = M.setup_device(t, solver=SOLV, models=0); L.api3_solve()
    xs = np.asarray(xs); s0 = field(14, (len(zs), len(ys), len(xs)))[len(zs) // 2, 0, :] * 1e-6
    ie = int(np.argmin(np.abs(xs - xe * 1e-9)))
    check(23, "under the mask edge the surface concentration is peak/2", NB - s0[ie], pk / 2, 1e-9)
    k = int(np.nonzero(np.diff(np.sign(s0)))[0][0])
    xj = xs[k] - s0[k] * (xs[k + 1] - xs[k]) / (s0[k + 1] - s0[k])
    xth = (xe + r * Lv * _erfinv(1. - 2. * NB / pk)) * 1e-9
    check(23, "lateral junction at the surface = edge + r Lv erfinv(1 - 2 N_B/peak), within one mesh step",
          abs(xj - xth), 0., xs[k + 1] - xs[k], "range", f"[{xj*1e9:.1f} vs {xth*1e9:.1f} nm]")
    # sheet resistance of an n layer in p-Si between contacts on its ends (the layer only)
    pk, Lv, NB, Lx = 1e19, 100., 1e15, 10000.
    cons = [M.con_part(0, 0., 0.25, 0., 1., 0, 0.01, "A"), M.con_part(1, 0., 0.25, 0., 1., 0, 0., "B"),
            M.con_full(3, 0, 0., "Substrate")]
    t = _imp_dev([M.Implant("n", pk, "y0", 0., 1e9, 0., 1e9, "gauss", Lv, 0., 0.8)], Lx=Lx, Ly=2000., NB=NB,
                 btype="p", Nx=40, Ny=80, cons=cons)
    xs, ys, zs = M.setup_device(t, solver=SOLV, models=0)
    M.run_point(t["cons"], [], None, [0.01, 0., 0.])
    R = 0.01 / L.api3_get_contact_I(0)
    ys = np.asarray(ys); mu = _col(MUN, t, xs, ys, zs) * 1e4
    Nn = pk * np.exp(-(ys * 1e9 / Lv) ** 2) - NB
    m = Nn > 0
    G = float(np.sum(np.where(m, Q * mu * Nn, 0.) * _dual(ys) * 1e2))    # sheet conductance (S)
    check(23, "sheet resistance of an implanted layer = 1 / integral q mu(N) N dy (ends contacted)",
          R * (t["Lz"] / Lx), 1. / G, 3e-2, info=f"[{1./G:.1f} ohm/sq]")
    # profiles of zero peak take the node-array path: it must equal the region path exactly
    out = []
    for imps in ([], [M.Implant("p", 0., "y0", 0., 1e9, 0., 1e9, "gauss", 100., 0., 0.8)]):
        t = M.TEMPLATES["RW: Si MOSFET 55V (IRLZ44N)"](); t["implants"] = imps
        xs, ys, zs = M.setup_device(t, solver=SOLV, models=0); L.api3_solve()
        out.append((len(xs), len(ys), len(zs), field(14, (len(zs), len(ys), len(xs))).copy(),
                    field(13, (len(zs), len(ys), len(xs))).copy()))
    same = out[0][:3] == out[1][:3] and np.array_equal(out[0][3], out[1][3]) and np.array_equal(out[0][4], out[1][4])
    check(23, "a device without profiles: node arrays as before (box path = node path, bit for bit)",
          float(same), 1., 1., "range")
    # the diffused IRLZ44N-like cell: R_on,sp at V_GS 10 V sets the die area (22 mOhm), then V_GS(th) at
    # 250 uA per die with V_DS = V_GS (datasheet 1.0-2.0 V)
    Ron = {}
    for name in ("RW: Si MOSFET 55V (IRLZ44N)", "RW: Si MOSFET 55V (IRLZ44N), diffused"):
        t = M.TEMPLATES[name](); A = t["Lx"] * t["Lz"] * 1e-14
        M.setup_device(t, solver=SOLV, models=t.get("models", M.M_DEFAULT))
        M.run_point(t["cons"], [], None, [0., 0., 10., 10., 0.])
        M.run_point(t["cons"], [], None, [0., 0., 10., 10., 0.1])
        Ron[name] = 0.1 / L.api3_get_contact_I(4) * A * 1e3                 # mOhm cm^2
    Ith = 250e-6 * A / (Ron[name] / 22.)                                    # per cell
    M.setup_device(t, solver=SOLV, models=t.get("models", M.M_DEFAULT))
    VG = np.arange(0.75, 2.01, 0.125); Id = []
    for vg in VG:
        M.run_point(t["cons"], [], None, [0., 0., vg, vg, vg]); Id.append(L.api3_get_contact_I(4))
    vth = float(np.interp(np.log(Ith), np.log(np.maximum(Id, 1e-300)), VG))
    rb, rd = Ron["RW: Si MOSFET 55V (IRLZ44N)"], Ron[name]
    check(23, "diffused IRLZ44N cell: V_GS(th) at 250 uA per die, V_DS = V_GS (datasheet 1.0-2.0 V)", vth, 1.0, 2.0,
          "range", f"[R_on,sp at 10 V: {rd:.3f} mOhm cm2 diffused, {rb:.3f} box]")


def s24_results_short_channel():
    print("24. Results files and the short-channel grid: save/open round trip, mesh check, planar vs FinFET vs GAA")
    import tempfile, shutil
    tmp = tempfile.mkdtemp(prefix="semisim_v24_")
    try:
        # a device file written from a template opens to the same mesh (the GUI's path) - tensor and prism mesh
        for arch, Lg in (("finfet", 12.), ("gaa", 12.)):
            t0 = dict(finfet=M._sce_finfet, gaa=M._sce_gaa)[arch](Lg)
            M.setup_device(t0, models=t0["models"]); fa = M.mesh_fingerprint()
            t, solver, models, T, graded = M.device_from_json(M.template_device_json("x", t0))
            M.setup_device(t, solver=solver, models=models, T=T, graded=graded); fb = M.mesh_fingerprint()
            check(24, f"{arch}: the device file of a template builds the same mesh ({fa['kind']}, {fa['nodes']:,} nodes)",
                  float(fa == fb and models == t0["models"]), 1., 0., "abs")
        # one cell: solved, saved, read back and put onto a freshly built mesh
        cells = {}
        cells[("planar", 100.)] = c = M.sce_run_cell("planar", 100., folder=tmp)
        res = M.read_results(c["path"])
        t, solver, models, T, graded = M.device_from_json(res["device"])
        M.setup_device(t, solver=solver, models=models, T=T, graded=graded)
        s = M.restore_state(res, 1)
        I0 = s["I"][1]; phi0 = np.asarray(s["phi"])
        L.api3_resolve(); s2 = M.pull()
        check(24, "opened results = the solution: a resolve moves the potential by < 1 uV",
              float(np.nanmax(np.abs(np.asarray(s2["phi"]) - phi0))), 0., 1e-6, "range")
        check(24, "... and the drain current shown on opening is the solved one", I0, s2["I"][1], 1e-3)
        check(24, "... in a few Gummel iterations", float(M.api_stat(3)), 0., 5., "range")
        sw = [x for x in res["sweeps"] if "pin" not in x["info"]][0]
        check(24, "the stored transfer curve is the computed one (bit for bit)",
              float(np.array_equal(np.abs(np.asarray(sw["R"]["I"])[:, 1]), c["curves"]["hi"][1])), 1., 0., "abs")
        bad = dict(res, device=dict(res["device"], Nx=res["device"]["Nx"] + 1))
        t, solver, models, T, graded = M.device_from_json(bad["device"])
        M.setup_device(t, solver=solver, models=models, T=T, graded=graded)
        try: M.restore_state(bad, 1); refused = 0.
        except ValueError: refused = 1.
        check(24, "a state is refused on a mesh that differs from the file's", refused, 1., 0., "abs")
        # the grid's diagonal: planar fails at 30 nm, the FinFET at 12 nm, gate-all-around still works at 12 nm
        for arch, Lg in (("planar", 30.), ("finfet", 30.), ("finfet", 12.), ("gaa", 12.)):
            cells[(arch, Lg)] = M.sce_run_cell(arch, Lg)
        want = {("planar", 100.): "works", ("planar", 30.): "short-channel effects", ("finfet", 30.): "works",
                ("finfet", 12.): "short-channel effects", ("gaa", 12.): "works"}
        for k, v in want.items():
            m = cells[k]["metrics"]
            check(24, f"{k[0]} L = {k[1]:g} nm: {v} (SS {m['SS']:.0f} mV/dec, DIBL {m['DIBL']:.0f} mV/V)",
                  float(m["verdict"] == v), 1., 0., "abs")
        d = {k: cells[k]["metrics"]["DIBL"] for k in cells}
        check(24, "L = 30 nm: planar DIBL > 5x FinFET DIBL", d[("planar", 30.)] / d[("finfet", 30.)], 5., 1e9, "range")
        check(24, "L = 12 nm: FinFET DIBL > 2x gate-all-around DIBL", d[("finfet", 12.)] / d[("gaa", 12.)], 2., 1e9, "range")
        check(24, "long channel (100 nm planar): SS close to the 60 mV/dec limit",
              cells[("planar", 100.)]["metrics"]["SS"], 60., 75., "range")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def s25_comparison_grid():
    print("25. Comparison grid and the bundled results: cells, variants, breakdown in Si vs GaN, light copies")
    import tempfile, shutil, copy, glob
    tmp = tempfile.mkdtemp(prefix="semisim_v25_")
    try:
        # the short-channel grid that comes with the program: 18 light copies, the same verdicts on both meshes
        files = sorted(glob.glob(os.path.join(M.SCE_BUNDLED, "sce_*.npz")))
        check(25, "the short-channel grid comes with the program (9 cells x 2 meshes)", float(len(files)), 18., 0., "abs")
        want = {("planar", 100.): "works", ("planar", 30.): "short-channel effects", ("planar", 12.): "no gate control",
                ("finfet", 100.): "works", ("finfet", 30.): "works", ("finfet", 12.): "short-channel effects",
                ("gaa", 100.): "works", ("gaa", 30.): "works", ("gaa", 12.): "works"}
        good = 0; light = 0; ss = {}
        for fine in (False, True):
            for (a, Lg), v in want.items():
                c = M.sce_load_cell(M.sce_cell_path(M.SCE_BUNDLED, a, Lg, fine))
                good += c["metrics"]["verdict"] == v; light += bool(c["light"]); ss[(a, Lg, fine)] = c["metrics"]["SS"]
        check(25, "... every bundled cell has the expected verdict (normal and fine mesh)", float(good), 18., 0., "abs")
        check(25, "... and is a light copy (curves and maps, no solver state)", float(light), 18., 0., "abs")
        check(25, "... mesh convergence: SS of the 100 nm planar FET on the fine vs the normal mesh",
              ss[("planar", 100., True)], ss[("planar", 100., False)], 0.01)
        # a comparison built by hand: the avalanche diode, its drift doping varied along a row, then in GaN
        name = "Avalanche: Si p+n diode breakdown"
        dev = M.template_device_json(name, M.TEMPLATES[name]())
        cmp = M.cmp_new(1, 1, "validate")
        M.cmp_put(cmp, 0, 0, dev, "p+n diode")
        vals, labs = M.cmp_parse_values("doping", "1e16, 1e17")
        M.cmp_fill(cmp, 0, 0, "row", "doping", 0, vals, labs)
        ok = (len(cmp["cols"]) == 2 and cmp["cells"]["0,1"]["device"]["regs"][0]["doping"] == 1e17
              and cmp["cells"]["0,0"]["device"]["regs"][0]["doping"] == 1e16 and cmp["cols"][1].startswith("N = 1.0e17"))
        check(25, "Fill: the row grows, every cell gets its doping, the headers name it", float(ok), 1., 0., "abs")
        M.cmp_resize(cmp, 2, 2)
        gan = M.cmp_vary(cmp["cells"]["0,0"]["device"], "allmat", "Si", "GaN")
        M.cmp_put(cmp, 1, 0, gan, "p+n diode in GaN")
        cmp["cells"]["1,0"]["device"]["sweep"].update(Ve=-1400., N=141)
        ok = all(r["mat"] == "GaN" for r in gan["regs"]) and dev["regs"][0]["mat"] == "Si"
        try: M.cmp_vary(dev, "allmat", "Si", "SiO2"); ok = False
        except ValueError: pass
        check(25, "material variant: every Si region becomes GaN (and a semiconductor cannot become an oxide)",
              float(ok), 1., 0., "abs")
        p = os.path.join(tmp, "cmp.json"); M.cmp_save(p, cmp); back = M.cmp_load(p)
        check(25, "a comparison file reads back the same (cells, headers)",
              float(back["cells"].keys() == cmp["cells"].keys() and back["cols"] == cmp["cols"]
                    and all(M.cmp_device_hash(back["cells"][k]["device"]) == M.cmp_device_hash(cmp["cells"][k]["device"])
                            for k in cmp["cells"])), 1., 0., "abs")
        folder = M.cmp_results_dir(p)
        si = M.cmp_run_cell(cmp["cells"]["0,0"], folder)
        bv = lambda m: m.get("BV", m.get("BV_stall", float("nan")))     # BV, or where the solver stalls at it
        # GaN: a bound is enough for "blocks more" - no avalanche current to see (BV), the solver's stall at it,
        # or at least the last voltage the sweep solved (a stall that could not be told apart)
        bv_low = lambda m: m.get("BV", m.get("BV_stall", m.get("BV_above", float("nan"))))
        bv_th = 5.34e13 * 1e16 ** -0.75                          # Baliga: Si one-sided abrupt junction (V)
        check(25, f"Si p+n diode, 1e16: BV vs the textbook {bv_th:.1f} V (read at the sweep's 1 V steps; the "
                  f"closed form is ~3 % above the ionisation integral, section 17)", bv(si["metrics"]), bv_th, 0.08)
        check(25, "... peak field at breakdown (MV/cm, Si: about 0.4)", si["metrics"]["Emax"], 0.35, 0.45, "range")
        cut = si["cuts"][-1]; Ec = float(np.nanmax(cut["E"]))
        check(25, "... the map's field peak is the reported E_max", Ec, si["metrics"]["Emax"], 0.01)
        g = M.cmp_run_cell(cmp["cells"]["1,0"], folder)
        check(25, "the same diode in GaN blocks > 10x more (wide gap)", bv_low(g["metrics"]) / bv(si["metrics"]),
              10., 1e9, "range")
        d = M.cmp_load_cell(si["path"])
        ok = (d["metrics"].get("BV") == si["metrics"].get("BV") and d["metrics"].get("BV_stall") == si["metrics"].get("BV_stall")
              and len(d["cuts"]) == len(si["cuts"]) and np.array_equal(d["cuts"][-1]["E"], si["cuts"][-1]["E"]))
        check(25, "the saved cell reads back (numbers and maps)", float(ok), 1., 0., "abs")
        changed = copy.deepcopy(cmp["cells"]["0,0"]["device"]); changed["regs"][0]["doping"] = 2e16
        check(25, "a cell changed after its run is recognised (stale results)",
              float(M.cmp_device_hash(changed) != d["dhash"] and M.cmp_device_hash(cmp["cells"]["0,0"]["device"]) == d["dhash"]),
              1., 0., "abs")
        # light copies: a tenth of the size, curves and maps kept, no state to restore
        lp = os.path.join(tmp, "light.npz"); M.results_light_copy(si["path"], lp); lr = M.read_results(lp)
        dl = M.cmp_load_cell(lp)
        ok = (lr["light"] and all(st["state"] is None for st in lr["states"])
              and dl["metrics"].get("BV") == si["metrics"].get("BV") and dl["metrics"].get("Emax") == si["metrics"].get("Emax"))
        try: M.restore_state(lr, 1); ok = False
        except ValueError: pass
        check(25, "light copy: curves and numbers kept, no state (opening it solves)", float(ok), 1., 0., "abs")
        # themes: every chrome colour distinct within a theme (the live switch maps old -> new by value)
        ok = all(len({M.THEMES[t][k].lower() for k in M.CHROME_KEYS}) == len(M.CHROME_KEYS) for t in M.THEMES)
        check(25, "themes: the window colours of each theme are distinct (live switching)", float(ok), 1., 0., "abs")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def s26_transient():
    print("26. Transient (time domain): steady state, Kirchhoff, charge, BDF order, Kingston storage time, rectifier, "
          "stabilized cycles with a load capacitor")
    from math import erf

    def erfinv(y):
        a = 0.147; ln = math.log(1 - y * y); tt = 2 / (math.pi * a) + ln / 2
        x = math.copysign(math.sqrt(math.sqrt(tt * tt - ln / a) - tt), y)
        for _ in range(5):
            x -= (erf(x) - y) / (2 / math.sqrt(math.pi) * math.exp(-x * x))
        return x

    def pn_long(Wn, tau, Ny, Nd=1e16):
        """1-D Si p+ (2 um, 1e19) n (Wn nm) diode, 1 mm^2 die."""
        Lx = Lz = 1000.; Ly = 2000. + Wn
        regs = [M.Reg("Si", 0, 0, 0, Lx, Ly, Lz, "n", Nd, "n base"), M.Reg("Si", 0, 0, 0, Lx, 2000., Lz, "p", 1e19, "p+")]
        cons = [M.con_full(2, 0, 0., "Anode"), M.con_full(3, 0, 0., "Cathode")]
        return dict(Lx=Lx, Ly=Ly, Lz=Lz, Nx=2, Ny=Ny, Nz=2, regs=regs, cons=cons, cut="Y", dense_x=[], dense_y=[2000.],
                    dense_z=[], tau0=tau, power=dict(area=1.))
    plain = M.M_DEFAULT & ~(M.M_BGN | M.M_TAU)          # textbook diode: no band-gap narrowing, one lifetime
    # 1. a constant source: the time terms vanish, the DC state stays
    t = pn_long(600000., 1e-5, 200); M.setup_device(t, models=plain)
    M.api_setV(0, 0.6); M.api_resolve(); Idc = M.api_conI(0)
    R = M.run_transient(t["cons"], [0], dict(kind="dc", v1=0.6), dict(kind="V"), 1e-5, rtol=1e-3, nsnap=0)
    dev = float(np.max(np.abs(np.asarray(R["I"])[:, 0] / Idc - 1.)))
    check(26, "a constant source keeps the DC current (the storage terms vanish in steady state)", dev, 0., 1e-6, "abs",
          f"({R['stats']['steps']} steps)")
    # 2. the reverse-recovery template: Kirchhoff on each contact's own flux (+ displacement current), its numbers
    nm = "Transient: Si PiN reverse recovery (t_rr)"
    dv = M.template_device_json(nm, M.TEMPLATES[nm]())
    tt_, solver, mdl, T, graded = M.device_from_json(dv); s = M.tr_settings(dv["transient"])
    M.setup_device(tt_, solver=solver, models=mdl, T=T, graded=graded); M.api_resolve()
    ks = []

    def on_step(k, r):
        ks.append((abs(M.api_conIraw(0) + M.api_conIraw(1)), max(abs(M.api_conIraw(0)), abs(M.api_conIraw(1)))))
    R = M.run_transient_dev(tt_["cons"], s, (tt_["Lx"], tt_["Ly"], tt_["Lz"]), dv.get("power"), on_step=on_step)
    ks = np.asarray(ks); kr = ks[:, 0] / ks[:, 1].max()
    check(26, "Kirchhoff: anode + cathode, each its own flux with dQ/dt (no substitution), worst step", float(kr.max()),
          0., 1e-5, "abs", f"(median {np.median(kr):.1e} of the peak current; the worst is the Newton tolerance)")
    mt = R["metrics"]
    check(26, "reverse-recovery template: I_RM (A, die)", mt.get("IRM", 0.), -13., -8.5, "range")
    check(26, "reverse-recovery template: t_rr (ns)", mt.get("trr", 0.) * 1e9, 450., 800., "range")
    check(26, "reverse-recovery template: Q_rr within the plasma stored at the zero crossing",
          mt.get("Qrr", 1.) / mt.get("Qs0", 1e-30), 0.2, 1.0, "range")
    # the time slider: a moment put back into the core after the run keeps its plasma - also where its quasi-Fermi
    # levels lie outside the terminals' span (the anode already negative, the stored holes still forward-biased)
    tt = np.asarray(R["t"]); Qp = np.asarray(R["Qp"]); VV = np.asarray(R["V"])
    kk = [k for k, (ts, st) in enumerate(R["snaps"]) if st is not None and np.interp(ts, tt, VV[:, 0]) < -1.]
    worst = 0.
    for k in kk[:6]:
        ts, st = R["snaps"][k]; i = int(np.argmin(np.abs(tt - ts)))
        for c, V in enumerate(VV[i]):
            M.api_setV(c, float(V))
        M.set_state(st); worst = max(worst, abs(M.carrier_charge()[1] / Qp[i] - 1.))
    check(26, "time slider: a moment of the recovery put back keeps its stored hole charge (worst of 6)", worst, 0.,
          1e-9, "abs", f"({len(kk)} moments with the anode below -1 V)")
    # 3. a reverse ramp charges the junction capacitance: the charge through the anode (integrated as the
    #    steps are: BDF1 / variable-step BDF2) is the hole charge the depletion edge gives up
    t = M._tr_pin(1e-6); M.setup_device(t); M.api_resolve()
    R = M.run_transient_dev(t["cons"], M.tr_settings(dict(tgt="Anode", wave=dict(kind="step", v0=0., v1=-50., td=1e-8, tr=2e-7),
                                                         circ=dict(kind="RL", R=100., L=0.), t_end=2e-6, rtol=1e-4)),
                            (t["Lx"], t["Ly"], t["Lz"]), t.get("power"), nsnap=0)
    tt = np.asarray(R["t"]); I = np.asarray(R["I"])[:, 0]; Qp = np.asarray(R["Qp"]); od = np.asarray(R["order"]).astype(int)
    Qi = [0.]
    for k in range(1, len(tt)):
        h = tt[k] - tt[k - 1]
        if od[k] >= 2 and k >= 2:
            w = h / (tt[k - 1] - tt[k - 2]); a0, a1, a2 = (1 + 2 * w) / (1 + w), -(1 + w), w * w / (1 + w)
            Qi.append((h * I[k] - a1 * Qi[k - 1] - a2 * Qi[k - 2]) / a0)
        else:
            Qi.append(Qi[k - 1] + h * I[k])
    dQ = Qp[-1] - Qp[0]
    check(26, "reverse ramp: the charge through the anode is the hole charge the junction gives up (per cell)", Qi[-1], dQ,
          1e-3, "rel")
    m = float(R["m"])
    check(26, "reverse ramp: the RC transient ends at the source voltage", float(R["V"][-1][0]), -50., 1e-3, "abs",
          f"(C_j charge {abs(dQ) * m * 1e9:.3g} nC on the die)")
    # 4. order of accuracy: fixed steps on a sine (current away from the backward-Euler start)
    t = pn_long(600000., 1e-5, 200); Tp = 1e-5; w = dict(kind="sine", v0=0.45, v1=0.6, f=1. / Tp, td=0.)

    def run(n, order):
        M.setup_device(t, models=plain); M.api_resolve()
        R = M.run_transient(t["cons"], [0], w, dict(kind="V"), Tp, rtol=1e6, dt_max=Tp / n, dt_first=Tp / n, nsnap=0,
                            order=order)
        return np.asarray(R["t"]), np.asarray(R["I"])[:, 0]
    tr, Ir = run(1600, 2)
    for order in (1, 2):
        e = []
        for n in (50, 100, 200):
            tt, I = run(n, order); mk = tt > 0.1 * Tp
            e.append(float(np.max(np.abs(I - np.interp(tt, tr, Ir))[mk]) / np.max(np.abs(Ir))))
        p = math.log2(e[1] / e[2])
        check(26, f"{'BDF2' if order == 2 else 'backward Euler'}: observed order of accuracy", p, float(order), 0.25, "abs",
              f"(errors {e[0]:.2e}, {e[1]:.2e}, {e[2]:.2e} at 50, 100, 200 steps a period)")
    # 5. Kingston's storage time: a long-base p+n diode (tau 100 us, base 2 mm ~ 6 L_p), low injection, abrupt switch
    t = pn_long(2000000., 1e-4, 400)
    for ratio in (0.3, 1., 3.):
        M.setup_device(t, models=plain); M.api_resolve()
        IF = 3e-4; IR = ratio * IF; VF = 0.55; VR = 20.; Rs = (VR + VF) / IR; td = 2e-6
        s = M.tr_settings(dict(tgt="Anode", wave=dict(kind="step", v0=VF + IF * Rs, v1=-VR, td=td, tr=1e-10),
                               circ=dict(kind="RL", R=Rs, L=0.), t_end=td + 1.2e-4, rtol=1e-4))
        R = M.run_transient_dev(t["cons"], s, (t["Lx"], t["Ly"], t["Lz"]), t.get("power"), nsnap=0)
        tt = np.asarray(R["t"]); I = np.asarray(R["I"])[:, 0] * R["m"]; V = np.asarray(R["V"])[:, 0]
        tc = M.tr_cross(tt, V, 0., after=td); k0 = int(np.searchsorted(tt, td))
        IF_ = I[k0 - 1]; IR_ = -float(np.mean(I[(tt > 1.01 * td) & (tt < tc)]))
        tk = 1e-4 * erfinv(IF_ / (IF_ + IR_)) ** 2
        check(26, f"Kingston storage time, I_R/I_F = {IR_ / IF_:.2f} (erf√(t_s/τ) = I_F/(I_F+I_R))", tc - td, tk, 0.05,
              "rel", f"(t_s {(tc - td) * 1e6:.2f} µs)")
    # 6. the PiN rectifier (tau 1 us): rectifies at 1 kHz, loses it as the half period nears the lifetime
    nm = "Transient: Si PiN rectifier vs frequency"
    dv = M.template_device_json(nm, M.TEMPLATES[nm]())
    tt_, solver, mdl, T, graded = M.device_from_json(dv); eta = []
    for f in (1e3, 1e5, 1e6):
        s = M.tr_settings(dv["transient"]); s["wave"]["f"] = f; s["periods"] = 2.
        M.setup_device(tt_, solver=solver, models=mdl, T=T, graded=graded); M.api_resolve()
        R = M.run_transient_dev(tt_["cons"], s, (tt_["Lx"], tt_["Ly"], tt_["Lz"]), dv.get("power"), nsnap=0)
        eta.append(R["metrics"].get("eta", float("nan")))
    check(26, "PiN rectifier at 1 kHz: η", eta[0], 0.995, 1.0, "range")
    check(26, "η falls with frequency: 1 kHz > 100 kHz > 1 MHz", float(eta[0] > eta[1] > eta[2]), 1., 0., "abs",
          f"(η = {eta[0]:.3f}, {eta[1]:.3f}, {eta[2]:.3f})")
    check(26, "at 1 MHz (half period 0.25 τ_HL: the plasma cannot recombine) η", eta[2], 0., 0.5, "range")
    # 7. stabilized cycles (the periodic steady state) with a load capacitor.  A linear resistor - a uniform n-Si
    #    bar, velocity saturation off - in series with R_s and C ∥ R_p on a sine: the exact periodic state is the
    #    phasor solution.  The run starts with C discharged and stops when a cycle end repeats the one before.
    Lx = Lz = 1000.; Ly = 5000.
    bar = dict(Lx=Lx, Ly=Ly, Lz=Lz, Nx=2, Ny=30, Nz=2, regs=[M.Reg("Si", 0, 0, 0, Lx, Ly, Lz, "n", 1e17, "bar")],
               cons=[M.con_full(2, 0, 0., "A"), M.con_full(3, 0, 0., "B")], cut="Y", dense_x=[], dense_y=[], dense_z=[])
    lin = M.M_DEFAULT & ~M.M_VSAT
    M.setup_device(bar, models=lin)
    M.api_setV(0, 0.01); M.api_resolve(); Ia = M.api_conI(0); M.api_setV(0, -0.01); M.api_resolve()
    Rd = 0.02 / (Ia - M.api_conI(0))                     # the bar's resistance (per cell)
    f = 1e4; Tp = 1. / f; w = 2 * math.pi * f

    def fit(tt, y, t0):                                   # mean and phasor of the fundamental: a sin + b cos -> a + jb
        mk = tt >= t0 - 1e-15; x = tt[mk]
        c = np.linalg.lstsq(np.c_[np.ones_like(x), np.sin(w * x), np.cos(w * x)], y[mk], rcond=None)[0]
        return c[0], complex(c[1], c[2])

    def rc(v0, v1, Rs, Rp, C, steady, dtn=None, method=0, t_end=2 * Tp):
        M.setup_device(bar, models=lin); M.api_resolve(); M.api_trmethod(method, M.TR_NEWTON_FLOPS)
        try:
            return M.run_transient(bar["cons"], [0], dict(kind="sine", v0=v0, v1=v1, f=f, td=0.),
                                   dict(kind="RL", R=Rs, L=0., C=C, Rp=Rp), t_end, rtol=1e-4, nsnap=0, steady=steady,
                                   dt_max=Tp / dtn if dtn else None)
        finally:
            M.api_trmethod(0, M.TR_NEWTON_FLOPS)
    # 7a. ω R_p C = 1, R_p = R_s + R_bar: the capacitor's and the resistors' parts alike; 400 steps a period
    Rs = Rd; Rt = Rd + Rs; Rp = Rt; C = 1. / (w * Rp)
    R = rc(-0.1, 0.1, Rs, Rp, C, dict(tol=1e-4, max=40, out=1), dtn=400)
    tt = np.asarray(R["t"]); sd = R["stats"]["steady"]
    ZL = Rp / (1 + 1j * w * Rp * C); Iph = 0.1 / (Rt + ZL); Vph = Iph * ZL
    _, Ip = fit(tt, np.asarray(R["I"])[:, 0], sd["t_ss"]); _, Vp = fit(tt, np.asarray(R["Vo"]), sd["t_ss"])
    check(26, "stabilized cycles, R_s + C ∥ R_p on a resistor: current amplitude = the phasor solution", abs(Ip),
          abs(Iph), 2e-4, "rel", f"(stable after {sd['cycles']} cycles)")
    check(26, "… its phase (°)", math.degrees(np.angle(Ip)), math.degrees(np.angle(Iph)), 0.01, "abs")
    check(26, "… the capacitor's voltage amplitude", abs(Vp), abs(Vph), 2e-4, "rel")
    # 7b. a slow mode: an offset sine charges C through R_s + R_bar and R_p discharges it, τ = C (R ∥ R_p) = 5
    #     periods.  The search extrapolates the capacitor's voltage (Aitken) - against plain cycling and the exact
    #     mean V_C = V_mean R_p/(R + R_p)
    Rp = 4 * Rt; C = 6.25 * Tp / Rt; exact = 0.1 * Rp / (Rt + Rp)
    Ra = rc(0., 0.2, Rs, Rp, C, dict(tol=1e-4, max=200, out=1))
    Rb = rc(0., 0.2, Rs, Rp, C, dict(tol=1e-4, max=200, out=1, acc=False))
    sa, sb = Ra["stats"]["steady"], Rb["stats"]["steady"]
    ma, _ = fit(np.asarray(Ra["t"]), np.asarray(Ra["Vo"]), sa["t_ss"])
    mb, _ = fit(np.asarray(Rb["t"]), np.asarray(Rb["Vo"]), sb["t_ss"])
    sc = exact + abs(0.1 / (Rt + Rp / (1 + 1j * w * Rp * C)) * Rp / (1 + 1j * w * Rp * C))
    check(26, "slow mode (τ = 5 periods): the extrapolated search's mean V_C = V_mean R_p/(R + R_p)", ma, exact, 1e-4, "rel",
          f"(stable after {sa['cycles']} cycles, {sa['jumps']} jump(s))")
    check(26, "… plain cycling ends within its tolerance of it (the distance estimate is honest; of the peak V_C)",
          abs(mb - exact) / sc, 0., 1.5e-4, "abs", f"(stable after {sb['cycles']} cycles)")
    check(26, "… the search needs at most a third of plain cycling's cycles", sa["cycles"] / sb["cycles"], 0., 1. / 3, "range")
    # 7c. the Gummel path (the circuit and the load solved outside the core) = the coupled Newton path
    Rp = Rt; C = 1. / (w * Rp)
    A_, B_ = rc(-0.1, 0.1, Rs, Rp, C, None, method=0), rc(-0.1, 0.1, Rs, Rp, C, None, method=1)
    ta, tb = np.asarray(A_["t"]), np.asarray(B_["t"])
    dv = max(float(np.max(np.abs(np.interp(tb, ta, A_["Vo"]) - B_["Vo"]))) / float(np.max(np.abs(A_["Vo"]))),
             float(np.max(np.abs(np.interp(tb, ta, np.asarray(A_["I"])[:, 0]) - np.asarray(B_["I"])[:, 0])))
             / float(np.max(np.abs(np.asarray(A_["I"])[:, 0]))))
    check(26, "the load on the Gummel path (circuit outside the core) = the coupled Newton path, 2 periods", dv, 0., 1e-5,
          "abs", f"({B_['stats']['steps']} steps)")
    # 8. a nonlinear case: the PiN half-wave rectifier into 1 µF ∥ 200 Ω (R_load C = 20 periods): the extrapolated
    #    search and plain cycling reach the same periodic state; the ripple is the capacitor's charge balance
    nm = "Transient: Si PiN half-wave rectifier with capacitor"
    dv_ = M.template_device_json(nm, M.TEMPLATES[nm]())
    tt_, solver, mdl, T, graded = M.device_from_json(dv_); out = []
    for acc in (True, False):
        s = M.tr_settings(dv_["transient"]); s["circ"]["C"] = 1e-6; s["steady"].update(tol=1e-4, max=150, acc=acc)
        M.setup_device(tt_, solver=solver, models=mdl, T=T, graded=graded); M.api_resolve()
        R = M.run_transient_dev(tt_["cons"], s, (tt_["Lx"], tt_["Ly"], tt_["Lz"]), dv_.get("power"), nsnap=0)
        out.append((R["metrics"], R["stats"]["steady"]))
    (ma, sa), (mb, sb) = out
    check(26, "PiN rectifier into 1 µF ∥ 200 Ω: V_load, extrapolated search vs plain cycling", ma["Vo"], mb["Vo"], 3e-4, "rel",
          f"({ma['Vo']:.3f} V after {sa['cycles']} cycles, {sa['jumps']} jump(s); {mb['Vo']:.3f} V after {sb['cycles']})")
    check(26, "… the ripple", ma["ripple"], mb["ripple"], 3e-3, "rel", f"({ma['ripple']:.3f} V)")
    est = (ma["Iload"] * 1e-5 + abs(ma.get("Qrr", 0.))) / 1e-6
    check(26, "… the ripple within the charge the capacitor gives between pulses: (I_load T + Q_rr)/C", ma["ripple"] / est,
          0.4, 1.0, "range", f"({est:.3g} V)")


def s27_newton():
    print("27. Coupled Newton (psi, n, p) with the own sparse direct solver: the solver paths agree, "
          "Newton vs the Gummel loop, 2-D devices, floating regions, a 2-D transient")
    info = (D3 * 10)()

    def path():
        M.api_nwinfo(info); return int(info[0])
    tight = (2000, 1000, 2000, 1e-11, 1e-10, 1.0, 1.0)
    try:
        # a) a quasi-1-D p+n diode at 0.6 V: the banded LU, the sparse LU of the whole mesh (the band
        #    forbidden) and the Gummel loop at tight tolerances give the same current
        xs = M.graded_grid(2000., 60, [1000.])
        lay = [(0, 1000, "Si", 0, 1e18), (1000, 2000, "Si", 1e16, 0)]

        def diode(method, flops=None, solver=SOLV):
            stack1d(lay, xs, [(0, 0, 0.6, 0.), (1, 0, 0., 0.)], solver=solver, models=M.M_BGN | M.M_TAU)
            M.api_method(method)
            if flops:                                     # the band forbidden, and the one-layer reduction
                M.api_trmethod(0, flops); M.api_nwset(6, 0.)
            ok = L.api3_solve()
            return bool(ok), M.api_conI(0), path()
        okb, Ib, pb = diode(1)
        oks, Is, ps = diode(1, flops=1.)
        M.api_trmethod(0, M.TR_NEWTON_FLOPS); M.api_nwset(6, 1.)
        okg, Ig, _ = diode(2, solver=tight)
        check(27, "p+n diode at 0.6 V: the banded LU (path 1) and the sparse LU (path 2) solve it", float(okb and oks
              and pb == 1 and ps == 2), 1., 0., "abs", f"(paths {pb}, {ps})")
        check(27, "... the same current from both", Is, Ib, 1e-9, "rel")
        check(27, "... Newton = the Gummel loop at tight tolerances", Ib, Ig, 1e-6, "rel")
        # b) the NMOS template in saturation (velocity saturation on): one z-layer (path 3) = the whole
        #    mesh (path 2) = the Gummel loop at tight tolerances; Newton converges in few iterations
        nm = "NMOS"; dv = M.template_device_json(nm, M.TEMPLATES[nm]())
        t, solver, mdl, T, graded = M.device_from_json(dv)
        cons = t["cons"]
        vapp = [1.5 if c.bc == 2 else (1.0 if c.label.startswith("Drain") else 0.) for c in cons]
        iD = [k for k, c in enumerate(cons) if c.label.startswith("Drain")][0]

        def nmos(method, zred=1., sol=solver):
            M.api_nwset(6, zred)
            M.setup_device(t, solver=tuple(sol[:7]) + (M.DC_METHODS[method],), models=mdl, T=T, graded=graded)
            n0 = M.api_stat(4); ok, _ = M.run_point(cons, None, None, vapp)
            return bool(ok), M.api_conI(iD), path(), M.api_stat(4) - n0
        ok3, I3, p3, n3 = nmos(1)
        ok2, I2, p2, _ = nmos(1, 0.)
        M.api_nwset(6, 1.)
        okg, IG, _, _ = nmos(2, sol=tight)
        check(27, "NMOS at V_GS 1.5 V, V_DS 1 V: one z-layer (path 3) and the whole mesh (path 2)", float(ok3 and ok2
              and p3 == 3 and p2 == 2), 1., 0., "abs", f"(paths {p3}, {p2}; {n3} Newton iterations in all)")
        check(27, "... the same drain current", I2, I3, 1e-8, "rel")
        check(27, "... Newton = the Gummel loop at tight tolerances", I3, IG, 1e-6, "rel")
        # c) the Jacobian holds the velocity-saturation mobility's dependence on the state: a random
        #    perturbation changes the residual as J predicts (with the mobility recomputed)
        nmos(1)
        out = (D3 * 9)(); M.api_nwset(0, 1.); M.api_nwmob(1e-6, out)
        e_on = max(out[1], out[2])
        old = M.api_nwset(0, 0.); M.api_nwmob(1e-6, out); M.api_nwset(0, old)
        e_off = max(out[1], out[2])
        check(27, "Jacobian vs residual change, mobility recomputed (max over rows, in units of the scaled "
              "step): with its derivative", e_on, 0., 0.05, "range", f"(lagged: {e_off:.2e})")
        check(27, "... far better than with the mobility lagged", float(e_on < 0.1 * e_off), 1., 0., "abs")
        # d) a floating region: an open-base p+np+ (no contact on the n region) at equilibrium - the
        #    nearly singular Jacobian turns round-off into large updates; Newton stops at the round-off
        #    residual instead of stirring
        lay3 = [(0, 400, "Si", 0, 1e19), (400, 1600, "Si", 1e15, 0), (1600, 2000, "Si", 0, 1e19)]
        stack1d(lay3, M.graded_grid(2000., 70, [400., 1600.]), [(0, 0, 0., 0.), (1, 0, 0., 0.)],
                models=M.M_BGN | M.M_TAU)
        M.api_method(1); ok = L.api3_solve()
        check(27, "open-base p+np+ at equilibrium: Newton converges", float(bool(ok) and M.api_dcused() == 1), 1., 0.,
              "abs", f"(solved by {'Newton' if M.api_dcused() == 1 else 'the Gummel loop'})")
        # e) a 2-D transient by Newton on one z-layer settles where the DC solve is: the NMOS gate stepped
        #    0 -> 1.5 V in 20 ps through 200 ohm, drain at 1 V
        M.api_method(0)
        vg0 = [0. if c.bc == 2 else v for c, v in zip(cons, vapp)]
        M.setup_device(t, solver=solver, models=mdl, T=T, graded=graded); M.run_point(cons, None, None, vg0)
        gate = [k for k, c in enumerate(cons) if c.bc == 2]
        R = M.run_transient(cons, gate, dict(kind="step", v0=0., v1=1.5, td=0., tr=20e-12),
                            dict(kind="RL", R=200., L=0.), 300e-12, rtol=1e-4, nsnap=0, vapp=vg0)
        Itr = float(np.asarray(R["I"])[-1, iD])
        check(27, "NMOS gate step (2-D transient on one z-layer): the coupled Newton solves it",
              float(bool(R["stats"].get("newton"))), 1., 0., "abs", f"({R['stats'].get('steps')} steps)")
        check(27, "... the drain current at 300 ps = the DC current at the end bias", Itr, I3, 1e-4, "rel")
    finally:
        M.api_trmethod(0, M.TR_NEWTON_FLOPS); M.api_nwset(6, 1.); M.api_nwset(0, 1.); M.api_method(0)


def s28_bjt_design():
    print("28. BJT design grid: each fix fights its effect, the numbers follow the theory's trends, "
          "the bundled results are reproduced")
    import tempfile
    d = tempfile.mkdtemp(prefix="semisim_bjt_")
    got = {}
    rows = (("crowd", (0, 1, 2)),) if QUICK else (("crowd", (0, 1, 2)), ("kirk", (0, 1, 2)), ("early", (0, 1, 2)), ("bv", (0,)))
    for row, cols in rows:                       # (--quick: the crowding row only - its two checks come first)
        for c in cols:
            got[(row, c)] = M.bjt_run_cell(row, c, folder=d)["metrics"]
    ce = [got[("crowd", c)]["ce"] for c in range(3)]
    check(28, "emitter crowding: J(centre)/J(edge) one wide emitter < fingers < fingers + ballast",
          float(ce[0] < ce[1] < ce[2]), 1., 0., "abs", f"({ce[0]:.3f}, {ce[1]:.3f}, {ce[2]:.3f})")
    check(28, "... the wide emitter is crowded (its centre carries < 5 % of the edge current density)", ce[0], 0., 0.05,
          "range")
    fT = [got[("kirk", c)]["fT"] / 1e9 for c in range(3)]
    JK = [got[("kirk", c)]["JK"] for c in range(3)]
    check(28, "Kirk effect: a heavier collector holds f_T to a higher current (J at the f_T peak rises with N_C)",
          float(JK[0] < JK[1] < JK[2]), 1., 0., "abs", f"({JK[0]:.0f}, {JK[1]:.0f}, {JK[2]:.0f} A/cm2)")
    check(28, "... and the peak f_T rises with it (1e16 < 1e17 < SIC 3e17)", float(fT[0] < fT[1] < fT[2]), 1., 0., "abs",
          f"({fT[0]:.1f}, {fT[1]:.1f}, {fT[2]:.1f} GHz)")
    # Kirk onset q v_sat N_C (1e16 cm-3: 16 kA/cm2) - the f_T peak comes at the same order of magnitude, below it
    jk0 = 1.602e-19 * 1.0e7 * 1e16
    check(28, "... the light collector's f_T peaks below its Kirk current q v_sat N_C (16 kA/cm2), within 4x",
          JK[0] / jk0, 0.25, 1.0, "range")
    va = [got[("early", c)]["VA"] for c in range(3)]
    be = [got[("early", c)]["beta"] for c in range(3)]
    check(28, "Early effect: V_A grows with the base charge at least as fast as the doping (2e17 vs 5e16: x4)",
          va[1] / va[0], 4., 1e3, "range", f"({va[0]:.1f} -> {va[1]:.1f} V)")
    check(28, "... the price: beta falls (Gummel number up)", float(be[1] < be[0]), 1., 0., "abs",
          f"({be[0]:.0f} -> {be[1]:.0f})")
    check(28, "... a light collector takes the depletion instead of the base: the best V_A x beta of the row",
          float(va[2] * be[2] > max(va[0] * be[0], va[1] * be[1])), 1., 0., "abs")
    b = got[("bv", 0)]
    # Johnson limit of silicon: E_c v_sat / 2 pi ~ 3e5 V/cm x 1e7 cm/s / 2 pi ~ 480 GHz V
    check(28, "breakdown vs speed: f_T x BV_CEO of the thin heavy collector below silicon's Johnson limit (~480 GHz V)",
          b["fT"] * b["BV"] / 1e9, 5., 480., "range", f"(BV_CEO {b['BV']:.2g} V, f_T {b['fT']/1e9:.1f} GHz)")
    bund = {k: M.bjt_load_cell(M.bjt_cell_path(M.BJT_BUNDLED, *k)) for k in got}
    worst = max(abs(got[k]["fom"] / bund[k]["metrics"]["fom"] - 1.) for k in got if bund[k])
    check(28, "the results that come with the program are reproduced (figure of merit of 10 cells)", worst, 0., 0.02,
          "range")
    fb = {c: bund_c["metrics"] for c, bund_c in ((c, M.bjt_load_cell(M.bjt_cell_path(M.BJT_BUNDLED, "bv", c)))
                                                  for c in range(3)) if bund_c}
    if len(fb) == 3:
        check(28, "... bundled breakdown row: the thick light and the stepped collector beat the thin heavy one on "
              "f_T x BV_CEO", float(min(fb[1]["fom"], fb[2]["fom"]) > 2 * fb[0]["fom"]), 1., 0., "abs",
              f"({fb[0]['fom']/1e9:.0f}, {fb[1]['fom']/1e9:.0f}, {fb[2]['fom']/1e9:.0f} GHz V)")
        check(28, "... and every one stays below the Johnson limit",
              max(m["fom"] for m in fb.values()) / 1e9, 5., 480., "range")


def s29_circuits():
    print("29. Circuit netlists: the device as a multi-port in a circuit (Norton reduction, ports solved in the "
          "coupled Newton) - equivalences, energy balance, motor drive and double pulse against circuit theory")
    import copy as _c
    import semiagent as A

    def dev(name):
        d, _ = A.load_device(name); d = _c.deepcopy(d)
        t, solver, models, T, graded = A.unpack(d)
        M.setup_device(t, solver=solver, models=models, T=T, graded=graded); M.api_resolve()
        return d, t, t["cons"], (t["Lx"], t["Ly"], t["Lz"])
    pin = "Transient: Si PiN reverse recovery (t_rr)"
    d, t, cons, L = dev(pin); m = M.tr_cells(L, d.get("power")); s = d["transient"]; w = s["wave"]; Rs = s["circ"]["R"]
    ia = M.group_of(cons, "Anode")[0]
    R0 = M.run_transient_dev(cons, s, L, d.get("power"))
    tt = np.linspace(0, R0["t"][-1], 600); I0 = np.interp(tt, R0["t"], R0["I"][:, ia] * m); pk = np.max(np.abs(I0))
    src = f"V1 in 0 step({w['v0']} {w['v1']} {w['td']} {w['tr']})\n"

    def run(txt, t_end=None, **kw):
        dev(pin)
        return M.run_netlist(cons, M.parse_netlist(txt), t_end or M.tr_end_time(s), m=m, rtol=kw.get("rtol", s["rtol"]))
    R1 = run(src + f"R1 in a {Rs}\ndevice Anode=a")
    check(29, "PiN recovery through a series R: the netlist = the built-in circuit (max |dI| / I_peak)",
          np.max(np.abs(np.interp(tt, R1["t"], R1["I"][:, ia] * m) - I0)) / pk, 0., 1e-6, "range")
    R2 = run(src + f"R1 in a {Rs / 2}\nR2 k 0 {Rs / 2}\ndevice Anode=a Cathode=k")
    # two ports take their own Newton path (the ports coupled, a Norton reduction): the runs agree to the
    # solver's tolerance, not to round-off - 1.8e-7 on one CPU, 1.1e-4 on another (-march=native, fast
    # math). The limit is half the transient's step tolerance (rtol 1e-3); a wrong coupling is ~1e-2.
    tol2 = 0.5 * s["rtol"]
    check(29, "... R split between anode and cathode: two ports, the same current",
          np.max(np.abs(np.interp(tt, R2["t"], R2["I"][:, ia] * m) - I0)) / pk, 0., tol2, "range")
    # a resistor across the device couples the two ports (off-diagonal Norton terms): its Thevenin equivalent
    Rp = 50.; Ra, Rb = 1.0, 0.9
    R3 = run(src + f"R1 in a {Ra}\nR2 k 0 {Rb}\nRp a k {Rp}\ndevice Anode=a Cathode=k")
    f = Rp / (Ra + Rb + Rp); Rth = (Ra + Rb) * Rp / (Ra + Rb + Rp)
    R4 = run(f"V1 in 0 step({w['v0'] * f} {w['v1'] * f} {w['td']} {w['tr']})\nR1 in a {Rth}\ndevice Anode=a")
    I3 = np.interp(tt, R3["t"], R3["I"][:, ia] * m); I4 = np.interp(tt, R4["t"], R4["I"][:, ia] * m)
    check(29, "... a resistor across it (ports coupled) = its one-port Thevenin equivalent",
          np.max(np.abs(I3 - I4)) / np.max(np.abs(I4)), 0., tol2, "range")
    check(29, "... energy balance of that run (Tellegen: sum of absorbed energies / sum of their sizes)",
          abs(M.nl_metrics(R3, M.parse_netlist(src + f"R1 in a {Ra}\nR2 k 0 {Rb}\nRp a k {Rp}\ndevice Anode=a Cathode=k"))
              ["Ebal"]), 0., 1e-9, "range")
    # an inductor: the built-in series R-L against the netlist's L (both step-controlled to rtol 1e-4)
    s5 = dict(_c.deepcopy(s), rtol=1e-4); s5["circ"]["L"] = 1e-6
    dev(pin); R5 = M.run_transient_dev(cons, s5, L, d.get("power"))
    R6 = run(src + f"R1 in b {Rs}\nL1 b a 1u\ndevice Anode=a", rtol=1e-4)
    m5 = R5["metrics"]; R6.update(tgt=[ia], s=s5); m6 = M.tr_metrics(R6)
    check(29, "... with 1 µH in series: the netlist's inductor = the built-in one - I_RM (both at rtol 1e-4)",
          m6["IRM"], m5["IRM"], 1e-3, "rel")
    check(29, "... and Q_rr", m6["Qrr"], m5["Qrr"], 2e-3, "rel")
    # PWM motor drive: ripple and mean current against the buck-converter formulas
    f_, D_, Vdc, E_, Ra_, La = 20e3, 0.5, 48., 20., 0.5, 200e-6
    net = M.parse_netlist(M.NL_MOTOR)
    dev(pin); R7 = M.run_netlist(cons, net, 20 / f_, m=m, rtol=1e-3); R7["T"] = M.nl_period(net)
    mt = M.nl_metrics(R7, net); Im, dI = mt["Imean_M1.L"], mt["ripple_M1.L"]
    tq = R7["t"]; k0 = tq >= tq[-1] - 1 / f_
    trap = getattr(np, "trapezoid", None) or np.trapz
    tl, Vd = tq[k0], R7["nodes"]["m"][k0]; on = Vd > Vdc / 2                    # the switch conducts
    Dn = float(trap(on.astype(float), tl)) * f_                                 # (the effective duty: its ramps)
    tp = tq[-1] - 1 / f_                                                        # the plateaus: mid-on, mid-off
    Vsw = Vdc - float(np.interp(tp + 0.25 / f_, tq, R7["nodes"]["m"])); VF = -float(np.interp(tp + 0.75 / f_, tq, R7["nodes"]["m"]))
    Ith = (Dn * (Vdc - Vsw) - (1 - Dn) * VF - E_) / Ra_
    check(29, "PWM motor drive (48 V, 20 kHz, 50 %), last of 20 periods: mean current = (D (V_DC - V_sw) - (1 - D) V_F - E) / R_a",
          Im / Ith - 1., -0.03, 0.03, "range", f"({Im:.3f} A vs {Ith:.3f} A; D {Dn:.4f} at half voltage - "
                                               "1 % of D is 5 % of I here; V_F {VF:.2f} V)")
    dth = (Vdc - Vsw - E_ - Ra_ * Im) * Dn / (f_ * La)
    check(29, "... ripple = (V_DC - V_sw - E - R_a I) D / (f L_a)", dI / dth - 1., -0.03, 0.03, "range",
          f"({dI:.3f} A vs {dth:.3f} A)")
    check(29, "... energy balance over 20 periods (Tellegen)", abs(mt["Ebal"]), 0., 1e-6, "range")
    # the mechanical model: the steady speed of a motor fed through the (forward) PiN
    k_, J_, B_, TL, Rm, Lm, V0 = 0.1, 2e-6, 1e-5, 0.05, 1.0, 1e-4, 12.
    txt = (f"Vs dc 0 {V0}\nM1 m 0 r={Rm} l={Lm} k={k_} j={J_} b={B_} tl={TL}\ndevice Anode=dc Cathode=m")
    net8 = M.parse_netlist(txt); dev(pin); R8 = M.run_netlist(cons, net8, 20e-3, m=m, rtol=1e-4)
    w8 = R8["nodes"]["M1.w"][-1]; i8 = R8["branches"]["M1.L"][-1]; VF8 = V0 - R8["nodes"]["m"][-1]
    wth = (V0 - VF8 - Rm * TL / k_) / (k_ + Rm * B_ / k_)
    check(29, "DC motor with its mechanics (J dw/dt = k i - B w - T_L) through the forward PiN: the steady speed",
          w8 / wth - 1., -1e-3, 1e-3, "range", f"({w8:.3f} rad/s vs {wth:.3f}; i {i8:.4f} A)")
    # double pulse: di/dt of pulse 1 (V/L_load) and of the commutation (V/L_s)
    net9 = M.parse_netlist(M.NL_DPT); dev(pin); R9 = M.run_netlist(cons, net9, 8e-6, m=m, rtol=1e-3)
    tq = R9["t"]; iL = R9["branches"]["Lload"]; mk = (tq > 1.2e-6) & (tq < 2.5e-6)
    sl = np.polyfit(tq[mk], iL[mk], 1)[0]                                       # (a fit: the loop's ringing averages out)
    Vl = float(np.mean((R9["nodes"]["dc"] - R9["nodes"]["sw"])[mk]))
    check(29, "double-pulse test: di/dt of the first pulse = V_L / L_load (V_L = V_DC less the switch's and L_s' drops)",
          sl, Vl / 100e-6, 2e-3, "rel", f"({sl / 1e6:.4f} A/µs, V_L {Vl:.2f} V)")
    R9.update(tgt=[ia], s=dict(circ=dict(kind="net"))); m9 = M.tr_metrics(R9)
    check(29, "... the diode's recovered charge is part of the plasma stored at the zero crossing (Q_rr / Q_s)",
          m9["Qrr"] / m9["Qs0"], 0.2, 1.0, "range", f"(Q_rr {m9['Qrr'] * 1e6:.2f} µC, Q_s {m9['Qs0'] * 1e6:.2f} µC, "
                                                  f"I_RM {m9['IRM']:.1f} A at {-m9['didt'] / 1e6:.0f} A/µs)")
    check(29, "... energy balance of the double-pulse run", abs(M.nl_metrics(R9, net9)["Ebal"]), 0., 1e-4, "range")


def s30_switching():
    print("30. Switching with a gate driver (the device as a two-port: gate and drain in the circuit) - gate charge "
          "and a double pulse of a MOSFET against its DC characteristics")
    t = M.TEMPLATES["NMOS"](); cons = t["cons"]
    M.setup_device(t); M.api_resolve()
    g = dict(M.con_groups(cons)); iD, iG = g["Drain"][0], g["Gate"][0]
    Il, Vdd = 1e-5, 1.0

    def dc_id(vgs, vds):                         # the drain current of a DC point (per cell)
        M.api_setV(iG, vgs); M.api_setV(iD, vds); M.api_resolve()
        return M.api_conI(iD)
    # the plateau voltage of the DC characteristics: I_D(V_GS, V_DS = V_DD / 2) = I_load (bisection)
    lo, hi = 0.2, 1.5
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if dc_id(mid, 0.5 * Vdd) < Il: lo = mid
        else: hi = mid
    Vpl_dc = 0.5 * (lo + hi)
    # the gate charge below the threshold from two DC states (the charge partition is exact in the off state)
    gr = M.con_groups(cons); cterm = M.cap_terminals(cons, gr); kG = [k for k, _ in gr].index("Gate")

    def qg(vgs, vds):
        M.api_setV(iG, vgs); M.api_setV(iD, vds); M.api_resolve()
        M.charge_partition(cterm); return M.terminal_charges(len(gr))[kG]
    # a slow gate current (I_G = 20 pA: quasi-static) into the gate, 10 µA clamped at 1 V
    M.api_setV(iG, 0.); M.api_setV(iD, Vdd); M.api_resolve()
    net = M.parse_netlist(f"Vdd dd 0 {Vdd}\nIld dd d {Il}\nDcl d dd is=1e-12 n=1\n"
                          "Ig 0 g pwl(0 0 1p 2e-11)\ndevice Gate=g Drain=d Source=0 Bulk=0")
    R = M.run_netlist(cons, net, 2.0e-5, m=1., rtol=1e-4, vapp=[0., Vdd, 0., 0.])
    q = M.nl_gate_charge(R, net, cons)
    tq = R["t"]; V = R["V"]; vgs = V[:, iG]; vds = V[:, iD]
    Qg = np.concatenate([[0.], np.cumsum(0.5 * (R["I"][1:, iG] + R["I"][:-1, iG]) * np.diff(tq))])
    k3 = int(np.argmax(vgs >= 0.3)); vd3 = float(vds[k3])
    dQ_dc = qg(float(vgs[k3]), vd3) - qg(float(vgs[0]), float(vds[0]))
    check(30, "gate charge (NMOS, 20 pA into the gate, a 10 µA load clamped at 1 V): Q_G to V_GS = 0.3 V = the DC states' "
          "difference (off state)", Qg[k3] - Qg[0], dQ_dc, 0.01, "rel")
    check(30, "... the Miller plateau (V_GS as V_DS passes V_DD/2) at the DC characteristics' V_GS: I_D(V_GS, V_DD/2) = 10 µA",
          q.get("Vpl", float("nan")), Vpl_dc, 0.03, "rel", f"(Q_gs {q.get('Qgs', 0) * 1e18:.3g} aC, "
                                                           f"Q_gd {q.get('Qgd', 0) * 1e18:.3g} aC)")
    check(30, "... the drain falls during the plateau only: Q_gd > 0 and the gate rises on after it",
          float(q.get("Qgd", 0) > 0 and q.get("VGSmax", 0) > q.get("Vpl", 9) + 0.1), 1., 0., "abs",
          f"(V_GS reaches {q.get('VGSmax', 0):.3g} V)")
    check(30, "... energy balance (Tellegen)", abs(M.nl_metrics(R, net)["Ebal"]), 0., 1e-6, "range")
    # a double pulse: 0 / 1.5 V through R_G, turn-off then turn-on of 10 µA at 1 V
    M.api_setV(iG, 1.5); M.api_setV(iD, 0.2); M.api_resolve()
    net2 = M.parse_netlist(f"Vdc dc 0 {Vdd}\nLload dc sw 1 ic={Il}\nDfw sw dc is=1e-12 n=1 cj=1e-17\n"
                           "Vg gd 0 pwl(0 1.5 0.2n 1.5 0.3n 0 3n 0 3.1n 1.5)\nRg gd g 2meg\n"
                           "device Gate=g Drain=sw Source=0 Bulk=0")
    R2 = M.run_netlist(cons, net2, 6e-9, m=1., rtol=1e-4, vapp=[0., 0.2, 1.5, 0.])
    R2["m"] = 1.; sw = M.nl_switching(R2, net2, cons)
    ev = [e for e in sw.get("events", []) if e["kind"] == "off"]
    tq = R2["t"]; vg2 = R2["V"][:, iG]; vd2 = R2["V"][:, iD]
    # the plateau of the turn-off: V_GS while V_DS passes half of V_DC
    tm = M._cross(tq, vd2, 0.5 * Vdd, 1, len(tq), True)
    vpl2 = float(np.interp(tm, tq, vg2)) if tm is not None else float("nan")
    check(30, "double pulse (NMOS, R_G 2 MOhm): the turn-off's Miller plateau at the DC characteristics' V_GS",
          vpl2, Vpl_dc, 0.05, "rel")
    ig_dev = R2["I"][:, iG]; ig_ckt = (R2["nodes"]["gd"] - R2["nodes"]["g"]) / 2e6
    check(30, "... the gate port: the device's gate current = the circuit's (through R_G), every step",
          float(np.max(np.abs(ig_dev - ig_ckt)) / np.max(np.abs(ig_ckt))), 0., 1e-5, "range")
    check(30, "... E_off and E_on found and positive, t_f and t_r > 0",
          float(sw.get("Eoff", 0) > 0 and sw.get("Eon", 0) > 0 and sw.get("tf", 0) > 0 and sw.get("tr", 0) > 0), 1., 0.,
          "abs", f"(E_off {sw.get('Eoff', 0):.3g} J, E_on {sw.get('Eon', 0):.3g} J)")
    check(30, "... energy balance of the double pulse (Tellegen)", abs(M.nl_metrics(R2, net2)["Ebal"]), 0., 1e-6, "range")


def s31_netlist_cycles():
    print("31. Stabilized cycles of a netlist: the cycles of a PWM motor drive compared end to end, the slow states "
          "(inductor currents, capacitor voltages) extrapolated - against plain cycling")
    import copy as _c
    import semiagent as A
    d, _ = A.load_device("Circuit: PWM motor drive, PiN freewheeling"); d = _c.deepcopy(d)
    t, solver, models, T, graded = A.unpack(d); cons = t["cons"]; L = (t["Lx"], t["Ly"], t["Lz"])
    out = {}
    for acc, tol in ((True, 1e-5), (False, 2e-6)):
        M.setup_device(t, solver=solver, models=models, T=T, graded=graded); M.api_resolve()
        s2 = dict(_c.deepcopy(d["transient"]), steady=dict(on=True, tol=tol, max=200, out=1, acc=acc))
        R = M.run_transient_dev(cons, s2, L, d.get("power"))
        out[acc] = (R["metrics"], R["stats"].get("steady") or {})
    ma, sa = out[True]; mp, sp = out[False]
    check(31, "motor drive: the mean motor current of the stabilized cycles (extrapolated) = plain cycling's to 2e-6",
          ma["Imean_M1.L"], mp["Imean_M1.L"], 3e-4, "rel", f"({ma['Imean_M1.L']:.6g} A in {ma['cycles']} cycles, "
                                                        f"{sa.get('jumps')} jump(s); plain {mp['cycles']} cycles)")
    check(31, "... the ripple too", ma["ripple_M1.L"], mp["ripple_M1.L"], 3e-4, "rel")
    check(31, "... the diode's mean power too", ma["P_device"], mp["P_device"], 1e-3, "rel")
    check(31, "... in a third of the cycles or fewer", float(ma["cycles"] * 3 <= mp["cycles"]), 1., 0., "abs",
          f"({ma['cycles']} vs {mp['cycles']})")
    check(31, "... both found stable", float(bool(ma.get("stable")) and bool(mp.get("stable"))), 1., 0., "abs")


def s32_tune_calibrate():
    print("32. The agent's tune and calibrate: a PiN's drift doping for a breakdown voltage against the ionisation "
          "integral, a diode's lifetime recovered from its own I-V")
    import tempfile
    import semiagent as A
    tmp = tempfile.mkdtemp(prefix="semisim_tune_")
    d = A.new_device("pin", bv=300.)
    p = os.path.join(tmp, "pin.json"); A.save_device(d, p)
    r = A.tune(p, ["regs[0].doping=8e14:4e15:log"], ["BV=200"], budget=10, out=os.path.join(tmp, "tune"),
               sets=["sweep.N=241"])
    N = float(r["best"]["sets"][0].split("=")[1]); bv = r["best"]["metrics"]["BV"]
    th = A._bv_long("Si", 1e19, N)["BV"]
    check(32, "tune: a 300 V PiN's drift doping for BV = 200 V (root search, 1 % of the target)", bv, 200., 0.01, "rel",
          f"(N_D {N:.4g} cm-3 in {r['evaluations']} runs)")
    check(32, "... the doping found against the ionisation integral's BV at that doping (non-punch-through)", bv, th,
          0.03, "rel")
    # calibrate: the forward I-V of the PN diode with tau0 = 1 us, fitted from a range of five decades
    dd, _ = A.derive("PN Diode", sets=["solver.tau0=1e-6"])
    tt, solver, models, T, graded = A.unpack(dd); cons = tt["cons"]; g = M.group_of(cons, "Anode")
    M.setup_device(tt, solver=solver, models=models, T=T, graded=graded); M.api_resolve()
    Vs = np.linspace(0.30, 0.60, 9); I = []
    for v in Vs:
        for c in g:
            M.api_setV(c, float(v))
        M.api_resolve(); I.append(sum(M.api_conI(c) for c in g))
    dp = os.path.join(tmp, "iv.csv")
    with open(dp, "w") as f:
        f.write("V,I\n")
        for v, i in zip(Vs, I):
            f.write(f"{v:.4f},{i:.8e}\n")
    c = A.calibrate("PN Diode", dp, ["solver.tau0=1e-8:1e-3:log"], terminal="Anode", budget=30, out=os.path.join(tmp, "cal"))
    check(32, "calibrate: the lifetime of a PN diode from its forward I-V (0.3-0.6 V), start 3 us", c["fit"][0]["value"],
          1e-6, 0.01, "rel", f"({c['runs']} runs, rms {c['rms']:.2g})")


def _G0_si(Fcm, T=300.0):
    """The local band-to-band field factor of silicon (cm^-3 s^-1), F in V/cm:
    Hurkx, Klaassen & Knuvers 1992, A 4e14, B 1.9e7 V/cm x (Eg(T)/Eg(300))^1.5, P 2.5."""
    Eg = 1.170 - 4.73e-4 * T * T / (T + 636.)
    B = 1.9e7 * (Eg / 1.1245) ** 1.5
    F = np.maximum(np.abs(np.asarray(Fcm, float)), 1.0)
    return np.where(F > 1e4, 4e14 * F ** 2.5 * np.exp(-np.minimum(B / F, 700.)), 0.0)


def _zener_vz(Nd, T, J0, models, Vmax, step=0.1):
    """p+ (1e20) / n (Nd) Si diode swept in reverse: the voltage where |J|
    reaches J0 (A/cm^2) - or, past an avalanche runaway, its BV."""
    Wp = 300.; Wn = 400.; Lnm = Wp + Wn
    xs = M.graded_grid(Lnm, 600, [Wp], ratio=12.0)
    stack1d([(0, Wp, "Si", 0, 1e20), (Wp, Lnm, "Si", Nd, 0)], xs, [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)],
            models=models, solver=(2000, 1000, 500, 1e-9, 1e-7, 1.0, 1.0), T=T)
    L.api3_solve()
    cons = [M.Con(0, 0, 1, 0, 1, 0, 0., label="A"), M.Con(1, 0, 1, 0, 1, 0, 0., label="K")]
    R = M.run_sweep(cons, [0], 0., -Vmax, int(round(Vmax / step)) + 1, max_fail=2)
    A = L.api3_get_contact_A(0) * 1e4
    J = np.abs(R["I"][:, 0]) / A; F = R["F"][:, 0] / A
    bv, how = M.avalanche_bv(R["V"], J, R["conv"], thr=J0, vmin=0.5, floor=F)
    return (abs(bv) if bv is not None else float("nan")), how


def s33_btbt():
    print("33. Band-to-band tunnelling (local Hurkx model): nothing in equilibrium, a uniform field against the "
          "closed form, a large reverse current, the Zener voltage's temperature coefficient")
    # 1. equilibrium: a p+/n+ junction (1e19 on both sides, a built-in peak field of ~1.3 MV/cm) carries no
    #    current and generates nothing, although the field factor alone would give ~0.03 A/cm2
    xs = M.graded_grid(200., 400, [100.], ratio=10.0)
    stack1d([(0, 100, "Si", 0, 1e19), (100, 200, "Si", 1e19, 0)], xs, [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)],
            models=M.M_BTB)
    L.api3_solve()
    phi = line(PHI, xs, xs[:3], xs[:3]); Fcm = np.abs(np.gradient(phi, xs)) * 1e-2
    G = line(33, xs, xs[:3], xs[:3]) * 1e-6
    Jfull = Q * np.trapezoid(_G0_si(Fcm), xs * 1e2)
    A = L.api3_get_contact_A(0) * 1e4
    J0 = abs(M.api_conI(0)) / A
    check(33, "equilibrium: the generation of a 1e19/1e19 junction (peak field "
          f"{Fcm.max() / 1e6:.2f} MV/cm), relative to its field factor", float(np.max(G) / _G0_si(Fcm).max()), 0., 1e-12,
          "range", f"(the field factor alone: {Jfull:.2g} A/cm2; terminal current {J0:.1e} A/cm2)")
    # 2. a uniform field: p+ / 30 nm intrinsic / n+ (1e19), velocity saturation on.  The current is the field
    #    factor integrated over the field the simulation solves, times the occupation of the energy window between
    #    the contacts' quasi-Fermi levels at each node's mid-gap, f(phi_p - psi) - f(phi_n - psi) - up to a hundred
    #    A/cm2, where the drifting carriers push n p far above ni^2 in the layer (Hurkx's factor at the node is -1
    #    there, a recombination: the current would stop near q ni v_sat ~ 0.03 A/cm2)
    Wi = 30.; xs = np.linspace(0, 110e-9, 441)
    worst = 0.; rows = []
    for VR in (2., 4., 6., 8.):
        stack1d([(0, 40, "Si", 0, 1e19), (40, 40 + Wi, "Si", 1e10, 0), (40 + Wi, 110, "Si", 1e19, 0)], xs,
                [(0, 0, -VR, 0.0), (1, 0, 0.0, 0.0)], models=M.M_BTB | M.M_VSAT)
        ok = L.api3_solve()
        phi = line(PHI, xs, xs[:3], xs[:3]); Fcm = np.abs(np.gradient(phi, xs)) * 1e-2
        fermi = lambda e: 0.5 * (1.0 - np.tanh(0.5 * e))                       # 1/(1 + exp(e))
        win = np.clip(fermi((-VR - phi) / VT) - fermi((0.0 - phi) / VT), 0.0, 1.0)
        Jref = Q * np.trapezoid(_G0_si(Fcm) * win, xs * 1e2)
        J = abs(M.api_conI(0)) / (L.api3_get_contact_A(0) * 1e4)
        n = line(NN_, xs, xs[:3], xs[:3]); p = line(PP, xs, xs[:3], xs[:3]); ni = line(NIE, xs, xs[:3], xs[:3])
        k = int(np.argmax(Fcm)); Dh = (ni[k] ** 2 - n[k] * p[k]) / ((n[k] + ni[k]) * (p[k] + ni[k]))
        mid = (xs > 45e-9) & (xs < 65e-9)
        rows.append((VR, J, Jref, float(np.mean(Fcm[mid])), Dh, ok))
        worst = max(worst, abs(J / Jref - 1.0))
    for VR, J, Jref, Fm, Dh, ok in rows:                  # (2 V: the window's edges carry much of it - 5 %)
        check(33, f"uniform field: {VR:g} V across 30 nm i-Si (F = {Fm / 1e6:.2f} MV/cm): J against q int G(F) window dx",
              J, Jref, 0.05 if VR < 3 else 0.01, "rel", f"(Hurkx's node factor at the peak: {Dh:+.2f}){'' if ok else ' (not converged)'}")
    # 3. the Zener voltage's temperature coefficient: tunnelling breakdown (p+/n 3e18: the gap shrinks with
    #    temperature, the voltage falls) against avalanche (p+/n 3e17: phonon scattering rises, the voltage rises);
    #    both mechanisms on in both diodes; V at 1 A/cm2 from 300 to 350 K
    mdl = M.M_DEFAULT | M.M_II | M.M_BTB
    for Nd, Vmax, sgn, what in ((3e18, 5.0, -1, "tunnelling"), (3e17, 12.0, +1, "avalanche")):
        v3, h3 = _zener_vz(Nd, 300., 1.0, mdl, Vmax)
        v5, h5 = _zener_vz(Nd, 350., 1.0, mdl, Vmax)
        tc = (v5 - v3) / 50.
        check(33, f"{what} breakdown (n {Nd:.0e}): V at 1 A/cm2 {v3:.3f} V at 300 K, temperature coefficient "
              f"({'negative' if sgn < 0 else 'positive'})", sgn * tc * 1e3, 0.3, 30.0, "range",
              f"({tc * 1e3:+.2f} mV/K, {tc / v3 * 100:+.3f} %/K; {h3})")


def _lit_t(layers, Ly, Ny, dense, light, tau0=None):
    """A quasi-1-D vertical device (along y, 1 um x 1 um cell) for the light
    checks: layers (y0, y1 nm, type, doping cm^-3), contacts on the y faces."""
    regs = [M.Reg("Si", 0, y0, 0, 1000., y1, 1000., ty, N, f"layer {k}") for k, (y0, y1, ty, N) in enumerate(layers)]
    cons = [M.con_full(2, 0, 0., "Front"), M.con_full(3, 0, 0., "Back")]
    return dict(Lx=1000., Ly=Ly, Lz=1000., Nx=2, Ny=Ny, Nz=2, regs=regs, cons=cons, dense_x=[], dense_y=dense,
                dense_z=[], light=light, tau0=tau0)


def _collected(xs, G, layers_front, layers_back, L):
    """q x the pairs a short-layer cell collects (A/cm^2): G (cm^-3 s^-1) at the
    nodes xs (m) along the light; a front layer of width Wf (m, behind an
    ohmic contact) collects a pair made at depth x with probability x/Wf, a
    back layer of width Wb with (L - x)/Wb (minority carriers whose
    diffusion length is long against the layer), the rest all of them."""
    x = np.asarray(xs, float)
    b = np.concatenate([[x[0]], 0.5 * (x[1:] + x[:-1]), [x[-1]]]); dl = np.diff(b) * 1e2      # cm
    f = np.ones_like(x)
    f = np.where(x < layers_front, x / layers_front, f)
    f = np.where(x > L - layers_back, (L - x) / layers_back, f)
    f[0] = f[-1] = 0.0
    return Q * float(np.sum(G * f * dl))


def s34_light():
    print("34. Light: the generation adds up to the photons absorbed (Beer-Lambert), a photodiode collects them, "
          "a light pulse's charge, a solar cell's J_sc, V_oc and fill factor against their closed forms")
    import semioptics as SO
    # 1. a p+/i/n+ photodiode (100 nm p+, 10 um i, 100 nm n+) at -5 V under 600 nm light, 10 W/m^2: the pairs made
    #    in the semiconductor against Beer-Lambert, the photocurrent against the pairs the layers collect (all in the
    #    depleted i-layer; in the thin p+ and n+ layers a minority carrier made at distance d from the contact,
    #    w from the junction, reaches the junction with probability d/(d + w) - the contact takes the rest)
    Lt = dict(on=True, spectrum="mono", wl=600., P=10., face="y-", R=0.0, shade=False)
    t = _lit_t([(0, 10200, "n", 1e13), (0, 100, "p", 1e19), (10100, 10200, "n", 1e19)], 10200., 260,
               [0., 100., 10100., 10200.], Lt)
    t["cons"][0].V = -5.0
    xs, ys, zs = M.setup_device(t, solver=SOLV, models=M.M_DEFAULT)
    ok = M.api_resolve()
    info = dict(M.LIGHT_INFO)
    a = float(SO.alpha("Si", 600.)[0]) * 100.
    phi = Lt["P"] * 600e-9 / (6.62607015e-34 * 2.99792458e8)
    h0 = 0.5 * (ys[1] - ys[0]); h1 = 0.5 * (ys[-1] - ys[-2])
    ref = phi * info["area"] * (np.exp(-a * h0) - np.exp(-a * (ys[-1] - h1)))   # off the contacts' half cells
    check(34, "photodiode: the pairs the light makes in the semiconductor against Beer-Lambert (600 nm, "
          f"1/alpha {1e6 / a:.2f} um)", info["absorbed"], ref, 1e-6, "rel")
    G = field(36, (len(zs), len(ys), len(xs)))[len(zs) // 2, :, len(xs) // 2] * 1e-6
    Jc = _collected(ys, G, 100e-9, 100e-9, ys[-1])
    Il = M.api_conI(0); M.api_setlight(0.); M.api_resolve(); Id = M.api_conI(0); M.api_setlight(1.); M.api_resolve()
    A = info["area"] * 1e4
    check(34, "... its photocurrent at -5 V against what the layers collect", abs(Il - Id) / A, Jc, 0.005, "rel",
          f"(J_ph {abs(Il - Id) / A * 1e3:.4g} mA/cm2, q x pairs made {Q * info['absorbed'] / A * 1e3:.4g}; dark "
          f"{abs(Id):.2e} A)" + ("" if ok else " (not converged)"))
    # 2. a light pulse: 1 ns of light (20 ps edges) on the same diode: the charge collected against the steady
    #    photocurrent times the pulse (the transient's charge balance), the rise against the holes' transit time
    s = M.tr_settings(dict(tgt="Front", wave=dict(kind="dc", v1=-5.0), circ=dict(kind="V"), t_end=3e-9, rtol=1e-3,
                           light=dict(kind="pulse", v0=0., v1=1., td=2e-10, tr=2e-11, tw=1e-9, tf=2e-11)))
    M.api_setlight(0.); M.api_resolve()
    R = M.run_transient_dev(t["cons"], s, (t["Lx"], t["Ly"], t["Lz"]))
    mt = R["metrics"]
    trap = getattr(np, "trapezoid", None) or np.trapz
    Qdc = abs(Il - Id) * float(trap(np.asarray(R["light"]), np.asarray(R["t"])))
    check(34, "light pulse: the photo-charge collected against the steady photocurrent x the pulse (1 ns, -5 V)",
          mt.get("Qph", 0.), Qdc, 0.01, "rel",
          f"(rise {mt.get('tr_ph', float('nan')) * 1e12:.0f} ps, fall {mt.get('tf_ph', float('nan')) * 1e12:.0f} ps; "
          f"10 um / v_sat,holes = {10e-4 / 8.37e6 * 1e12:.0f} ps)")
    # 3. a silicon solar cell, 200 um, n+ emitter 300 nm / p base 1e16 / p+ BSF 1 um, long lifetime, AM1.5G with a
    #    transparent front contact: J_sc against what the layers collect, V_oc against n kT/q ln(J_sc/J0 + 1) with
    #    J0 and n from the same cell in the dark, the fill factor against Green's closed form
    Lt = dict(on=True, spectrum="AM1.5G", suns=1.0, face="y-", R=0.0, shade=False)
    t = _lit_t([(0, 200000, "p", 1e16), (0, 300, "n", 1e19), (199000, 200000, "p", 1e19)], 200000., 320,
               [0., 300., 199000., 200000.], Lt, tau0=1e-3)
    xs, ys, zs = M.setup_device(t, solver=SOLV, models=M.M_DEFAULT & ~M.M_TAU)
    M.api_resolve(); info = dict(M.LIGHT_INFO)
    G = field(36, (len(zs), len(ys), len(xs)))[len(zs) // 2, :, len(xs) // 2] * 1e-6
    Jc = _collected(ys, G, 300e-9, 1000e-9, ys[-1])
    cons = t["cons"]
    Rl = M.run_sweep(cons, [1], 0., 0.70, 71)
    sm = M.solar_metrics(Rl["V"], Rl["I"][:, 1], Lt, (t["Lx"], t["Ly"], t["Lz"]), conv=Rl["conv"])
    check(34, "solar cell: J_sc against what the layers collect", sm["Jsc"], Jc, 0.01, "rel",
          f"({sm['Jsc'] * 1e3:.3f} mA/cm2; the pairs AM1.5G makes in it: {info['Jph'] * 1e3:.3f})")
    M.api_setlight(0.); M.api_setV(1, 0.); M.api_resolve()
    Rd = M.run_sweep(cons, [1], 0., 0.70, 71)
    V = np.asarray(Rd["V"]); Jd = np.asarray(Rd["I"])[:, 1] / (info["area"] * 1e4)
    near = (V > sm["Voc"] - 0.06) & (V < sm["Voc"] + 0.03) & (Jd > 0)
    nk = np.polyfit(V[near], np.log(Jd[near]), 1); n = 1.0 / (nk[0] * VT); J0 = float(np.exp(nk[1]))
    voc = n * VT * np.log(sm["Jsc"] / J0 + 1.0)
    check(34, f"... V_oc against n kT/q ln(J_sc/J0 + 1) (dark: n {n:.3f}, J0 {J0:.3g} A/cm2)", sm["Voc"], voc, 0.003,
          "abs", "(V)")
    v = sm["Voc"] / (n * VT); ff0 = (v - np.log(v + 0.72)) / (v + 1.0)
    check(34, f"... fill factor against Green's (voc - ln(voc + 0.72))/(voc + 1) = {ff0:.4f}", sm["FF"], ff0, 0.01,
          "abs", f"(efficiency {sm['eta'] * 100:.2f} %)")

def s35_weighted_currents():
    print("35. Terminal currents by weight functions: one current whatever path led to the bias point, the "
          "current through the depletion region, and under light")
    import ctypes
    L.api3_get_contact_Iraw.restype = ctypes.c_double; L.api3_get_contact_Iraw.argtypes = [ctypes.c_int]
    # a forward p+/n diode (section 3's) at 0.45 V reached by six paths: the reported current against the raw flux
    # through the contact faces (the evaluation before 0.2.9)
    Wp = 300.; Wn = 20000.; Lnm = Wp + Wn
    xs = M.graded_grid(Lnm, 700, [Wp])

    def build(sol=SOLV):
        stack1d([(0, Wp, "Si", 0, 1e20), (Wp, Lnm, "Si", 1e16, 0)], xs, [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)],
                models=0, solver=sol)
        L.api3_solve()

    def at(v):
        M.api_setV(0, v); M.api_resolve()
        return M.api_conI(0), L.api3_get_contact_Iraw(0)
    runs = []
    build(); runs.append(at(0.45))
    build(); at(0.35); at(0.40); runs.append(at(0.45))
    build(); at(0.55); runs.append(at(0.45))
    build(); [at(v) for v in np.linspace(0.1, 0.40, 7)]; runs.append(at(0.45))
    build((2000, 1000, 500, 1e-8, 1e-6, 1.0, 1.0)); runs.append(at(0.45))
    build((2000, 1000, 500, 1e-12, 1e-10, 1.0, 1.0)); runs.append(at(0.45))
    I = np.array([r[0] for r in runs]); R = np.array([r[1] for r in runs])
    sp = (I.max() - I.min()) / abs(I.mean()); spr = (R.max() - R.min()) / abs(R.mean())
    check(35, "a diode at 0.45 V reached by six paths (directly, in steps, from above, three tolerances): the "
          "spread of its current", sp, 0.0, 1e-6, "range", f"(the contact faces' flux: {spr:.1e})")
    # the same current inside the depletion region: J_n + J_p at the node 100 nm into the n side, times the area
    Jx = line(JNX, xs, xs[:3], xs[:3]) + line(JPX, xs, xs[:3], xs[:3])
    k = int(np.argmin(np.abs(xs - (Wp + 100.) * 1e-9)))
    A = L.api3_get_contact_A(0)
    check(35, "... against the current density inside the depletion region x the area", I[-1], Jx[k] * A, 1e-5, "rel")
    # a reverse-biased p+/n junction (1e19 / 1e16), 10 V: the leakage (1e-19 A per cell) - both terminals agree,
    # the floor is a small fraction of it (the contact flux's was a quarter)
    Wp = 1000.; Lnm = 4000.
    xs = M.graded_grid(Lnm, 500, [Wp])
    stack1d([(0, Wp, "Si", 0, 1e19), (Wp, Lnm, "Si", 1e16, 0)], xs, [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)], models=0,
            solver=(2000, 1000, 500, 1e-9, 1e-7, 1.0, 1.0))
    L.api3_solve(); M.api_setV(0, -10.0); M.api_resolve()
    Ia, Ic, Fa = M.api_conI(0), M.api_conI(1), M.api_conF(0)
    check(35, f"reverse leakage at -10 V ({abs(Ia):.3g} A per cell): its resolution floor relative to it", Fa / abs(Ia),
          0.0, 1e-3, "range", f"(raw contact fluxes {L.api3_get_contact_Iraw(0):+.3g} / {L.api3_get_contact_Iraw(1):+.3g} A)")


def s36_trap_dynamics():
    print("36. Trap dynamics: emission after a filling pulse (DLTS), Arrhenius plot, the slow limit, both solver paths")
    import ctypes
    m0 = 9.1093837015e-31
    E, sig, Nt, Nd = 0.40, 1e-15, 1e13, 1e16            # electron trap Ec - 0.40 eV, cm^2, cm^-3 (Nt/Nd 1e-3)
    Wp, Wn = 300., 3000.; Ly = Wp + Wn
    plain = (M.M_DEFAULT & ~(M.M_BGN | M.M_TAU))       # one Si, no band-gap narrowing, no lifetime(N)

    def dev():
        """1-D p+ (300 nm, 1e19) / n (3 um, 1e16) Si diode along y, an acceptor-like electron trap everywhere,
        no background SRH (the trap alone recombines)."""
        regs = [M.Reg("Si", 0, 0, 0, 1000., Ly, 1000., "n", Nd, "n"), M.Reg("Si", 0, 0, 0, 1000., Wp, 1000., "p", 1e19, "p+")]
        cons = [M.con_full(2, 0, 0., "Anode"), M.con_full(3, 0, 0., "Cathode")]
        return dict(Lx=1000., Ly=Ly, Lz=1000., Nx=2, Ny=260, Nz=2, regs=regs, cons=cons, dense_x=[], dense_y=[Wp],
                    dense_z=[], sheets=[], tau0=0.,
                    defects=[SD.Defect("Deep trap (custom)", shape="everywhere", density=Nt, level=("A", "Ec", E, sig, sig))])

    def vth(T, mt): return math.sqrt(3 * KB * T / (mt * m0)) * 100.

    def e_n(T):                                          # sigma_n v_th N_c exp(-E/kT): the textbook emission rate
        return sig * vth(T, 0.26) * 2.86e19 * (T / 300.) ** 1.58 * math.exp(-E * Q / (KB * T))

    def e_np(T, ni):                                     # e_n + e_p (p_1 = n_i^2 / n_1): where n, p ~ 0
        n1 = 2.86e19 * (T / 300.) ** 1.58 * math.exp(-E * Q / (KB * T))
        return e_n(T) + sig * vth(T, 0.39) * (ni * 1e-6) ** 2 / n1

    def dlts(T, models, gummel=False, keep=None):
        """Filled at 0 V (the DC state), the anode stepped to -5 V in 10 ns.  Returns the decay rate (1/s) of
        the occupancy of the trap in the middle of the depletion layer (700 nm: n ~ 0 there, so e_n + e_p),
        fitted over 1-4 time constants; that of the reverse current's tail (1-5 time constants); the steps;
        the current's tail one time constant after the step.  keep: the occupancy and n, p at the end."""
        t = dev(); M.setup_device(t, models=models, T=T); M.api_resolve()
        en = e_n(T); t0 = 2e-8; te = t0 + 22. / en
        s0 = M.pull(); jm = int(np.argmin(np.abs(s0["y"] - 700.))); nf = ctypes.c_int(0)
        qm = M.api_trapent(0, jm, 0, ctypes.byref(nf))
        if gummel:
            M.api_trmethod(1, M.TR_NEWTON_FLOPS)
        rec = {}; tf = []; ff = []

        def on_step(k, r):
            if models & M.M_TRD:
                tf.append(r["t"]); ff.append(M.api_trapf(qm))
            if keep is not None and r["t"] >= te * (1 - 1e-9):
                st = M.pull(); fs = []
                for j in range(st["Ny"]):
                    q0 = M.api_trapent(0, j, 0, ctypes.byref(nf))
                    fs.append(M.api_trapf(q0) if q0 >= 0 and nf.value > 0 else float("nan"))
                rec["f"] = np.array(fs); rec["s"] = st; rec["ni"] = L.api3_mat_ni(0)
        try:
            R = M.run_transient(t["cons"], [0], dict(kind="step", v0=0., v1=-5., td=1e-8, tr=1e-8), dict(kind="V"),
                                te, rtol=1e-4, nsnap=0, on_step=on_step)
        finally:
            if gummel:
                M.api_trmethod(0, M.TR_NEWTON_FLOPS)
        tt = np.asarray(R["t"]); I = -np.asarray(R["I"])[:, 0]    # the reverse current, positive
        dI = I - I[-1]
        sel = (tt >= t0 + 1. / en) & (tt <= t0 + 5. / en) & (np.abs(dI) > 0)
        rI = -np.polyfit(tt[sel], np.log(np.abs(dI[sel])), 1)[0] if sel.sum() >= 3 else 0.
        rf = 0.
        if ff:
            tf_ = np.asarray(tf); f_ = np.asarray(ff) - ff[-1]
            sel = (tf_ >= t0 + 1. / en) & (tf_ <= t0 + 4. / en) & (f_ > 0)
            rf = -np.polyfit(tf_[sel], np.log(f_[sel]), 1)[0] if sel.sum() >= 3 else 0.
        if keep is not None:
            keep.update(rec, I=I, t=tt)
        return rf, rI, R["stats"]["steps"], np.interp(t0 + 1. / en, tt, I) - I[-1], L.api3_mat_ni(0)
    mdl = plain | M.M_TRD
    Ts = (280., 300., 320.); rates = []
    for T in Ts:
        kp = {} if T == 300. else None
        rf, rI, n, a1, ni = dlts(T, mdl, keep=kp)
        rates.append(rf)
        check(36, f"{T:g} K: a trap in the middle of the depletion layer empties at e_n + e_p, e_n = sigma_n v_th N_c "
              f"exp(-E/kT) (Ec - {E} eV, {sig:g} cm^2)", rf, e_np(T, ni), 0.005, "rel",
              f"({n} steps; tau_e {1e6 / e_n(T):.3g} us)")
        if T == 300.:
            k300, a300, rI300, rf300 = kp, a1, rI, rf
    # Arrhenius (Lang 1974): ln(e_n / (v_th N_c)) against q/kT - the slope is -E_a, the intercept ln sigma_n
    x = np.array([Q / (KB * T) for T in Ts])
    y = np.array([math.log(r / (vth(T, 0.26) * 2.86e19 * (T / 300.) ** 1.58)) for r, T in zip(rates, Ts)])
    sl, ic = np.polyfit(x, y, 1)
    yl = np.log(np.array(rates) / np.array(Ts) ** 2)
    Ea_T2 = -np.polyfit(x, yl, 1)[0]
    check(36, "Arrhenius plot of the three rates: the activation energy (eV)", -sl, E, 0.001, "abs",
          f"(the classic ln(e/T^2) plot gives {Ea_T2:.4f} eV: Si's N_c v_th goes as T^2.08)")
    check(36, "... and the capture cross-section (cm^2)", math.exp(ic), sig, 0.03, "rel")
    check(36, "DLTS: the reverse current's tail (1-5 time constants) decays at e_n", rI300, e_n(300.), 0.02, "rel",
          "(the traps near the depletion edge, still capturing electrons, empty faster)")
    # the slow limit: long after the step the occupancy is the steady state of the final n and p (1e-8)
    s = k300["s"]; n = s["n"][0, :, 0] * 1e6; p = s["p"][0, :, 0] * 1e6
    T = 300.; VTt = KB * T / Q; ni = k300["ni"]
    n1 = 2.86e25 * math.exp(-E / VTt); p1 = ni * ni / n1
    cn = sig * 1e-4 * vth(T, 0.26) * 1e-2; cp = sig * 1e-4 * vth(T, 0.39) * 1e-2
    fss = (cn * n + cp * p1) / (cn * (n + n1) + cp * (p + p1))
    f = k300["f"]; ok = np.isfinite(f)
    check(36, "the slow limit: 22 emission times after the step the occupancy is the steady state of the final n, p "
          "(worst node)", float(np.max(np.abs(f[ok] - fss[ok]))), 0., 1e-8, "abs", f"({ok.sum()} nodes)")
    # the Gummel loop (prism meshes, large 3-D meshes) integrates the occupancy the same way
    rf, rI, n, _, _ = dlts(300., mdl, gummel=True)
    check(36, "... the Gummel path: the same rates (the occupancy's; the current tail's)", max(abs(rf / rf300 - 1),
          abs(rI / rI300 - 1)), 0., 2e-3, "range", f"({n} steps)")
    # off: the traps follow the carriers at once - no emission tail
    _, _, _, a0, _ = dlts(300., plain)
    check(36, "trap dynamics off: no emission tail (the current one time constant after the step, relative to the "
          "dynamic run's)", abs(a0) / abs(a300), 0., 1e-3, "range")
    # steady state unchanged by the switch
    Idc = []
    for mm in (plain, mdl):
        t = dev(); M.setup_device(t, models=mm, T=300.); M.api_resolve(); M.api_setV(0, -5.); M.api_resolve()
        Idc.append(M.api_conI(0))
    check(36, "steady state: the switch changes nothing (the reverse current at -5 V)", Idc[1], Idc[0], 1e-12, "rel")


def s37_current_drive():
    print("37. DC current drive and load lines (the terminal's voltage solved with the device): the same points as "
          "a voltage-driven solve, and snapback traced through")
    # a forward p+/n diode: the voltage-driven point at 0.60 V reproduced by its current and by a load line
    Wp = 300.; Wn = 20000.; Lnm = Wp + Wn
    xs = M.graded_grid(Lnm, 700, [Wp])
    stack1d([(0, Wp, "Si", 0, 1e20), (Wp, Lnm, "Si", 1e16, 0)], xs, [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)], models=0)
    L.api3_solve(); M.api_setV(0, 0.60); M.api_resolve(); Iv = M.api_conI(0)
    out = (M.D * 4)()
    M.api_setV(0, 0.45); M.api_resolve()
    r = M.api_dccirc(1, 0., Iv, out)
    check(37, f"a current source of {Iv:.4g} A (what 0.60 V drives) on the anode, from 0.45 V: its voltage", out[0] if r == 1 else
          float("nan"), 0.60, 1e-6, "abs", f"({int(out[2])} Newton iterations)")
    Rl = 0.40 / Iv
    M.api_setV(0, 0.0); M.api_resolve()
    Rs = M.run_sweep_circuit([None, None], [0], "R", 0., 1.0, 11, Rload=Rl, vapp=[0., 0.])
    vend = Rs["V"][-1] if len(Rs["V"]) and abs(Rs["Vs"][-1] - 1.0) < 1e-12 else float("nan")
    check(37, f"a load line: a source swept to 1.0 V behind {Rl:.4g} ohm (what drops 0.40 V at the 0.60 V current) "
          "ends at 0.60 V", vend, 0.60, 1e-6, "abs", f"({len(Rs['V'])} points)")
    check(37, "... every point on it: V + R I = V_source (worst)", float(np.max(np.abs(np.asarray(Rs["V"]) + Rl *
          np.asarray(Rs["I"])[:, 0] - np.asarray(Rs["Vs"])))), 0., 1e-6, "abs", "(to the voltage the current's floor resolves)")
    # snapback: the NPN with its base shorted to the emitter (the BV_CES template) driven by a collector current
    t = M._bv_bjt("ces"); M.setup_device(t, models=t["models"]); M.api_solve()
    C = [k for k, c in enumerate(t["cons"]) if c.label == "Collector"]
    Rv = M.run_sweep(t["cons"], C, 0., 40., 41, None, None, max_fail=2)
    cvv = np.asarray(Rv["conv"], bool); BV = float(np.max(np.asarray(Rv["V"])[cvv]))
    M.setup_device(t, models=t["models"]); M.api_solve()
    I0, I1, N = 1e-12, 3e-5, 43
    Ru = M.run_sweep_circuit(t["cons"], C, "I", I0, I1, N, vmax=60.)
    Vu = np.asarray(Ru["V"]); Iu = np.asarray(Ru["I"])[:, C[0]]
    sb = M.snapback_points(Vu, Iu)
    ok = len(Vu) and np.all(Ru["conv"]) and abs(Iu[-1]) >= 0.99 * I1
    check(37, f"a collector current from {I0:g} to {I1:g} A per cell: every point converged, the end reached",
          float(ok), 1., 0., "abs", f"({len(Vu)} points)")
    check(37, f"snapback: the trigger voltage against the voltage sweep's breakdown ({BV:.3g} V, its last converged point)",
          sb["Vt1"] if sb else float("nan"), BV, 0.05, "rel", f"(I_t1 {sb['It1']:.3g} A)" if sb else "(no snapback found)")
    check(37, "... the holding voltage: below the trigger, above BV_CEO (the open-base template's ~21 V)",
          sb["Vh"] if sb else float("nan"), 21., 0.97 * (sb["Vt1"] if sb else 0.), "range",
          f"(I_h {sb['Ih']:.3g} A)" if sb else "")
    # the same curve back down: no hysteresis (one branch, no jumps between branches)
    Rd = M.run_sweep_circuit(t["cons"], C, "I", I1, I0, N, vmax=60.)
    Vd = np.asarray(Rd["V"]); Id = np.asarray(Rd["I"])[:, C[0]]
    ou = np.argsort(np.log(np.abs(Iu))); lu = np.log(np.abs(Iu))[ou]; vu = Vu[ou]
    sel = (np.abs(Id) >= np.abs(Iu).min()) & (np.abs(Id) <= np.abs(Iu).max())
    dev = float(np.max(np.abs(np.interp(np.log(np.abs(Id[sel])), lu, vu) - Vd[sel])) / max(abs(sb["Vt1"]) if sb else 1., 1.))
    check(37, "... traced back down from the top: the same curve (worst difference relative to V_t1)", dev, 0., 2e-3, "range")
    # arc length: the same S-curve, followed from 0 V along the curve itself (voltage steps where it is flat,
    # load lines perpendicular to it where it is steep)
    M.setup_device(t, models=t["models"]); M.api_solve()
    Ra = M.run_sweep_arclength(t["cons"], C, 0., 40., I1, 40)
    Va = np.asarray(Ra["V"]); Ia = np.asarray(Ra["I"])[:, C[0]]; Fa = np.abs(np.asarray(Ra["F"])[:, C[0]])
    sa = M.snapback_points(Va, Ia, floor=Fa)
    # the current sweep's points from 1e-12 A to 1e-5 A (through the snapback; above it the curve turns steep and
    # its 43 log steps are too coarse to interpolate) against the denser arc-length curve, interpolated in log I
    ga = (np.abs(Ia) > 100. * Fa); oa = np.argsort(np.log(np.abs(Ia[ga])))
    la, va = np.log(np.abs(Ia[ga]))[oa], Va[ga][oa]
    sel = (np.abs(Iu) >= I0) & (np.abs(Iu) <= 1e-5)
    dev = float(np.max(np.abs(np.interp(np.log(np.abs(Iu[sel])), la, va) - Vu[sel]))) / max(abs(sb["Vt1"]) if sb else 1., 1.)
    check(37, f"arc length from 0 V: the same S-curve as the current sweep, {I0:g} to 1e-5 A (worst difference "
          "relative to V_t1)", dev, 0., 2e-3, "range", f"({len(Va)} points; ended: {Ra['why']})")
    check(37, "... its trigger and holding voltages against the current sweep's (worst, relative)",
          max(abs(sa["Vt1"] / sb["Vt1"] - 1), abs(sa["Vh"] / sb["Vh"] - 1)) if (sa and sb) else float("nan"), 0., 5e-3,
          "range", f"(V_t1 {sa['Vt1']:.4g} V, V_h {sa['Vh']:.4g} V)" if sa else "(no snapback found)")


def s38_small_signal_ac():
    print("38. Small-signal AC: a long diode's diffusion admittance, the DC limit, Kirchhoff, high-frequency MOS C-V, "
          "a MOSFET's conductances, capacitances and f_T")
    # a p+/n diode (lifetime 10 us everywhere: the n side, 20 um, is a long diode up to f ~ 1 MHz)
    EPS = 11.7 * EPS0; Na, Nd = 1e20, 1e16; Wp, Wn = 300., 20000.; Lnm = Wp + Wn; Vf = 0.5; tau = 1e-5
    xs = M.graded_grid(Lnm, 700, [Wp])
    stack1d([(0, Wp, "Si", 0, Na), (Wp, Lnm, "Si", Nd, 0)], xs, [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)])
    L.api3_solve(); ni = L.api3_mat_ni(0); Vbi = VT * np.log(Na * Nd * 1e12 / ni ** 2)
    M.api_setV(0, Vf); M.api_resolve()
    A = L.api3_get_contact_A(0); xx = np.asarray(xs)
    mp = line(MUP, xs, xs[:3], xs[:3]); mn = line(MUN, xs, xs[:3], xs[:3])
    Dp = np.median(mp[(xx > Wp * 1e-9 + 1e-6) & (xx < xx[-1] - 1e-6)]) * VT; Dn = np.median(mn[xx < Wp * 1e-9 - 0.05e-6]) * VT
    xn = np.sqrt(2 * EPS * (Vbi - Vf - 2 * VT) / (Q * Nd * 1e6)); W = Wn * 1e-9 - xn
    cons = [M.Con(0, 0, 1, 0, 1, 0, label="a"), M.Con(1, 0, 1, 0, 1, 0, label="b")]
    f = np.array([1e2, 1e3, 1e4, 1e5, 3e5, 1e6])
    r = M.ac_matrix(M.con_groups(cons), f)
    Y = r["Y"][:, 0, 0]; w = 2 * np.pi * f

    def yth(w):                                        # the diffusion admittance of both neutral sides (Sze, ch. 2)
        Ls = np.sqrt(Dp * tau / (1 + 1j * w * tau)); Ln = np.sqrt(Dn * tau / (1 + 1j * w * tau))
        return (Q * ni ** 2 * Dp / (Nd * 1e6) / Ls / np.tanh(W / Ls) + Q * ni ** 2 * Dn / (Na * 1e6) / Ln / np.tanh(Wp * 1e-9 / Ln)) \
            * np.exp(Vf / VT) / VT * A
    I1 = []
    for dv in (1e-4, -1e-4):
        M.api_setV(0, Vf + dv); M.api_resolve(); I1.append(L.api3_get_contact_I(0))
    M.api_setV(0, Vf); M.api_resolve()
    Gfd = (I1[0] - I1[1]) / 2e-4
    check(38, f"p+/n diode at {Vf} V: Y(100 Hz) against the DC conductance (central difference)", float(Y[0].real), Gfd, 1e-4,
          "rel", f"(GMRES iterations {r['its'].astype(int).tolist()})")
    rr = Y.real / yth(w).real
    check(38, "... Re Y against the long-diode admittance G0 sqrt(1 + j w tau) coth(W/L*) up to w tau = 63 (worst)",
          float(np.max(np.abs(rr - 1))), 0., 0.01, "range", f"(ratios {np.round(rr, 4).tolist()})")
    ks = np.abs(r["Y"].sum(axis=1)).max(axis=1) / np.abs(r["Y"]).max(axis=(1, 2))
    check(38, "... Kirchhoff: the currents of both terminals add to zero (worst column sum / |Y|)", float(ks.max()), 0., 1e-4, "range",
          "(each terminal's current is a difference of fluxes ~1e6 times larger at this bias)")
    Vr = -2.0
    M.api_setV(0, Vr); M.api_resolve()
    r = M.ac_matrix(M.con_groups(cons), [1e3])
    xd = np.sqrt(2 * EPS * (Vbi - Vr - 2 * VT) / (Q * Nd * 1e6)); Cac = float(r["Y"][0, 0, 0].imag / (2 * np.pi * 1e3))
    K = M.cap_matrix(cons, M.con_groups(cons), vapp=[Vr, 0.])
    check(38, f"... at {Vr:g} V: C = Im Y / w at 1 kHz against the quasi-static dQ/dV (charge partition, central differences)",
          Cac, float(K["K"][0, 0]), 2e-3)
    check(38, "... and against the depletion approximation eps A / x_d", Cac, EPS * A / xd, 0.03, "rel", "(x_d from V_bi - V - 2 kT/q)")
    # high-frequency C-V of a MOS capacitor (p-Si 1e17, 10 nm oxide, 1 MHz): the inversion layer cannot follow
    Nam = 1e23; x, ys, gid, Cox, ni = _mos_cap()
    Eg = 1.170 - 4.73e-4 * 300 ** 2 / 936.; VFB = 4.05 - (4.05 + Eg - VT * np.log(3.10e25 / Nam))
    phiF = VT * np.log(Nam / ni); VTth = VFB + 2 * phiF + np.sqrt(4 * EPS * Q * Nam * phiF) / Cox
    mos = [M.Con(0, 0, 1, 0, 1, 2, label="gate"), M.Con(1, 0, 1, 0, 1, 0, label="bulk")]; gm = M.con_groups(mos)
    Am = M.api_conA(0)
    L.api3_set_contact_V(gid, VFB + 0.5); L.api3_resolve()
    Ch = M.cap_matrix_ac(gm, 1e6)["K"][0, 0]; Cq = M.cap_matrix(mos, gm, vapp=[VFB + 0.5, 0.], dV=5e-3)["K"][0, 0]
    check(38, "MOS capacitor in depletion (V_FB + 0.5 V): C at 1 MHz = the quasi-static C (majority carriers follow)",
          float(Ch), float(Cq), 1e-3)
    Cs_ = []; errs = []; neus = []
    for VG in (VTth + 0.5, VTth + 1.0, VTth + 2.0):
        L.api3_set_contact_V(gid, VG); L.api3_resolve()
        p = line(PP, x, ys, ys); W = np.trapezoid(np.clip(1 - p / Nam, 0, 1), np.asarray(x))
        r = M.cap_matrix_ac(gm, 1e6); C = r["K"][0, 0] / Am
        Cs_.append(C); errs.append(C * (1 / Cox + W / EPS) - 1); neus.append(r["neutral"])
    Wm = np.sqrt(4 * EPS * phiF / (Q * Nam)); Cmin = 1 / (1 / Cox + Wm / EPS)
    check(38, "... in inversion (V_T + 0.5, 1, 2 V) at 1 MHz: C against C_ox in series with eps/W, W the depletion "
          "charge / q N_A (worst)", float(np.max(np.abs(errs))), 0., 0.02, "range", f"(C/C_ox {np.round(np.array(Cs_) / Cox, 4).tolist()})")
    check(38, "... flat: the depletion minimum (largest / smallest - 1)", float(max(Cs_) / min(Cs_) - 1), 0., 5e-3, "range")
    check(38, "... C_min against the textbook C_ox in series with eps/W_max, W_max = sqrt(4 eps phi_F / q N_A)",
          float(np.mean(Cs_)), Cmin, 0.03)
    check(38, "... charge conservation at 1 MHz (worst column sum / |K|)", float(max(neus)), 0., 1e-6, "range")
    L.api3_set_contact_V(gid, VTth + 1.0); L.api3_resolve()
    Clf = M.cap_matrix(mos, gm, vapp=[VTth + 1.0, 0.], dV=5e-3)["K"][0, 0] / Am
    check(38, "... while the quasi-static (low-frequency) C is back near C_ox", float(Clf / Cox), 0.9, 1.0, "range")
    # the NMOS template (3-D, every default model): conductances, capacitances, f_T
    dv = M.template_device_json("NMOS", M.TEMPLATES["NMOS"]())
    t, solver, mdl, T, graded = M.device_from_json(dv)
    M.setup_device(t, solver=solver, models=mdl, T=T, graded=graded); M.api_resolve()
    cons = t["cons"]; vapp = [c.V for c in cons]; g = M.con_groups(cons)
    keys = [k for k, _ in g]; ig = keys.index("Gate"); idr = keys.index("Drain")
    ports = M.ac_ports(g, "Gate", "Drain")
    fq = np.array([1e3, 1e8, 1e9, 1e10, 1e11])
    r = M.ac_matrix(ports, fq)
    Yp = r["Y"]
    ks = np.abs(Yp.sum(axis=1)).max(axis=1) / np.abs(Yp).max(axis=(1, 2))
    check(38, f"NMOS template (Vg {vapp[cons.index(next(c for c in cons if c.label == 'Gate'))]:g} V, Vd "
          f"{vapp[cons.index(next(c for c in cons if c.label == 'Drain'))]:g} V): Kirchhoff, 1 kHz to 100 GHz (worst column sum / |Y|)",
          float(ks.max()), 0., 1e-4, "range", f"(GMRES iterations {r['its'].astype(int).tolist()})")
    dI = {}
    for name in ("Gate", "Drain"):
        idx = dict(g)[name]; Is = []
        for sg in (1, -1):
            for c in idx: M.api_setV(c, vapp[c] + sg * 1e-3)
            M.api_resolve(); Is.append(sum(M.api_conI(c) for c in dict(g)["Drain"]))
        for c in idx: M.api_setV(c, vapp[c])
        dI[name] = (Is[0] - Is[1]) / 2e-3
    M.api_resolve()
    check(38, "... g_m = Re Y(drain, gate) at 1 kHz against the DC central difference", float(Yp[0, 1, 0].real), dI["Gate"], 0.01)
    check(38, "... g_ds = Re Y(drain, drain) at 1 kHz against the DC central difference", float(Yp[0, 1, 1].real), dI["Drain"], 0.01)
    m = M.ac_metrics(fq, Yp[:, :2, :2])
    Cgg = Yp[0, 0, 0].imag / (2 * np.pi * fq[0])
    fqs = Yp[0, 1, 0].real / (2 * np.pi * Cgg)
    check(38, "... |h21| f at 1 GHz (the -20 dB/decade line) against the quasi-static g_m / (2 pi C_gg) of 1 kHz",
          float(m["h21"][2] * fq[2]), fqs, 0.02, "rel")
    check(38, "... f_T where |h21| crosses 1, within 25 % of it (non-quasi-static: the channel's transit time)",
          float(m["fT"] / fqs - 1), -0.25, 0.25, "range", f"(f_T {m['fT']/1e9:.3g} GHz, g_m / 2 pi C_gg {fqs/1e9:.3g} GHz)")
    # off state: the low-frequency capacitances against the quasi-static charge partition (exact there)
    gi = next(i for i, c in enumerate(cons) if c.label == "Gate")
    va = list(vapp); va[gi] = 0.0
    for c in dict(g)["Gate"]: M.api_setV(c, 0.0)
    M.api_resolve()
    K = M.cap_matrix(cons, g, vapp=va)
    r = M.ac_matrix(ports, [1e3])
    C = r["Y"][0].imag / (2 * np.pi * 1e3)
    check(38, "off state (Vg 0): C_gg from Im Y / w at 1 kHz against the quasi-static capacitance matrix", float(C[0, 0]),
          float(K["K"][ig, ig]), 0.01)
    check(38, "... C_gd (Miller): -Im Y(gate, drain) / w against -K[gate, drain]", float(-C[0, 1]), float(-K["K"][ig, idr]), 0.03)
    _s38_traps()


def _s38_traps():
    """Admittance spectroscopy of a deep level (trap dynamics in AC): a reverse-biased p+/n Si diode with an
    acceptor-like electron trap Ec - 0.40 eV (sigma 1e-15 cm^2, 1e15 cm^-3 in 1e16)."""
    E, sig, Nt, Nd = 0.40, 1e-15, 1e15, 1e16
    Wp, Wn = 300., 3000.; Ly = Wp + Wn
    models = (M.M_DEFAULT & ~(M.M_BGN | M.M_TAU)) | M.M_TRD
    regs = [M.Reg("Si", 0, 0, 0, 1000., Ly, 1000., "n", Nd, "n"), M.Reg("Si", 0, 0, 0, 1000., Wp, 1000., "p", 1e19, "p+")]
    cons = [M.con_full(2, 0, -2., "Anode"), M.con_full(3, 0, 0., "Cathode")]
    t = dict(Lx=1000., Ly=Ly, Lz=1000., Nx=2, Ny=260, Nz=2, regs=regs, cons=cons, dense_x=[], dense_y=[Wp], dense_z=[],
             sheets=[], tau0=0., defects=[SD.Defect("Deep trap (custom)", shape="everywhere", density=Nt,
                                                    level=("A", "Ec", E, sig, sig))])
    M.setup_device(t, models=models, T=300.); M.api_resolve()
    en = sig * math.sqrt(3 * KB * 300. / (0.26 * 9.1093837015e-31)) * 100. * 2.86e19 * math.exp(-E * Q / (KB * 300.))
    f = np.logspace(1, 7, 61); w = 2 * np.pi * f
    r = M.ac_matrix(M.con_groups(cons), f); Y = r["Y"][:, 0, 0]
    C = Y.imag / w; Gp = np.where(f >= 1e3, Y.real / w, -np.inf)   # (below 1 kHz Re Y is at the solver's noise, ~1e-3 w C)
    K = M.cap_matrix(cons, M.con_groups(cons), vapp=[-2., 0.], dV=5e-3)["K"][0, 0]
    check(38, "deep level in a p+/n diode at -2 V (trap dynamics): C(10 Hz) = the quasi-static C (traps follow)",
          float(C[0]), float(K), 2e-3)
    check(38, "... C falls above the emission rate (traps cannot follow): C(10 MHz) / C(10 Hz)", float(C[-1] / C[0]),
          0.95, 0.9995, "range", f"(e_n = {en:.3g} 1/s)")
    k = int(np.argmax(Gp)); wp = w[k] / en
    check(38, "... the conductance peak G_p/w at w = 2 e_n (admittance spectroscopy of a junction: Losee 1975)", wp, 1.8, 2.2,
          "range", f"(peak at {f[k]:.3g} Hz, w/e_n = {wp:.2f})")


def s39_fermi_dirac():
    print("39. Fermi-Dirac statistics: F_1/2 against quadrature and Joyce-Dixon, the non-degenerate limit, "
          "a degenerate n++/n junction's built-in potential, a degenerate bar's current")
    fde = L.api3_fd_eval; fde.restype = _D; fde.argtypes = [_D, ctypes.POINTER(_D)]
    L.api3_mat_Nc.restype = _D; L.api3_mat_Nc.argtypes = [_I, _I]
    o = (D3 * 3)()

    def quad(eta):                                       # x = t^2: F_1/2 = 4/sqrt(pi) int t^2 f dt, F_-1/2 = 2/sqrt(pi) int f dt
        t = np.linspace(0., np.sqrt(max(eta, 0.) + 60.), 40001)
        f = 1. / (1. + np.exp(np.clip(t * t - eta, -700, 700))); h = t[1] - t[0]
        w = np.ones_like(t); w[1:-1:2] = 4; w[2:-1:2] = 2; w *= h / 3
        return 4 / np.sqrt(np.pi) * np.sum(w * t * t * f), 2 / np.sqrt(np.pi) * np.sum(w * f)
    etas = np.linspace(-10., 20., 61); eF = eD = eI = 0.
    for e in etas:
        fde(float(e), o); F, Dq = quad(e)
        eF = max(eF, abs(o[0] / F - 1)); eD = max(eD, abs(o[1] / Dq - 1)); eI = max(eI, abs(o[2] - e))
    check(39, "F_1/2(eta) (normalised) against Simpson quadrature, eta = -10 ... 20 (worst relative error)", eF, 0., 1e-9, "range")
    check(39, "... its derivative F_-1/2 (the Newton Jacobian's) (worst relative error)", eD, 0., 1e-7, "range")
    check(39, "... the inverse eta(F_1/2) back to eta (worst, in kT)", eI, 0., 1e-9, "range")
    A = (3.53553e-1, -4.95009e-3, 1.48386e-4, -4.42563e-6); eJ = 0.
    for u in (0.01, 0.1, 0.5, 1., 2., 4.):
        fde(0., o); eta_jd = np.log(u) + sum(a * u ** (m + 1) for m, a in enumerate(A))
        lg = fde(eta_jd, o); eJ = max(eJ, abs(o[0] / u - 1))
    check(39, "... against the Joyce-Dixon approximation, n/N_c = 0.01 ... 4 (worst relative error of n)", eJ, 0., 1e-4, "range",
          "(the four-term series' own error: 4e-5 at n/N_c = 4, 9e-4 at 8)")
    # p-n junctions: the built-in potential from the neutral sides' Fermi levels
    xs = np.linspace(0, 2e-6, 401)
    res = {}
    for name, Nl, Nr, typ in (("p/n 1e16/1e16", 1e16, 1e16, "pn"), ("n++/n 1e20/1e16", 1e20, 1e16, "nn")):
        for fd in (0, 4096):
            lay = ([(0, 1000, "Si", 0, Nl), (1000, 2000, "Si", Nr, 0)] if typ == "pn"
                   else [(0, 1000, "Si", Nl, 0), (1000, 2000, "Si", Nr, 0)])
            stack1d(lay, xs, [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)], models=fd)
            ok = L.api3_solve(); phi = line(PHI, xs, xs[:3], xs[:3])
            res[(name, fd)] = (abs(phi[-1] - phi[0]), ok)
    Nc, Nv, ni = L.api3_mat_Nc(0, 0), L.api3_mat_Nc(0, 1), L.api3_mat_ni(0)

    def eta(u):
        fde(0., o); lo, hi = -50., 60.                    # bisection on F_1/2 (independent of the inverse checked above)
        for _ in range(200):
            m = 0.5 * (lo + hi); fde(m, o)
            lo, hi = (m, hi) if o[0] < u else (lo, m)
        return 0.5 * (lo + hi)
    v0, ok0 = res[("p/n 1e16/1e16", 0)]; v1, ok1 = res[("p/n 1e16/1e16", 4096)]
    check(39, "non-degenerate p/n 1e16/1e16: V_bi with Fermi-Dirac = V_bi with Boltzmann", v1, v0, 2e-5, "abs",
          f"(the degeneracy of 1e16 is ~1e-4 kT){'' if ok0 and ok1 else ' (not converged)'}")
    v0, ok0 = res[("n++/n 1e20/1e16", 0)]; v1, ok1 = res[("n++/n 1e20/1e16", 4096)]
    th = VT * (eta(1e26 / Nc) - eta(1e22 / Nc))
    check(39, "degenerate n++/n 1e20/1e16: V_bi = kT/q [eta(N1/N_c) - eta(N2/N_c)] (exact Fermi-Dirac)", v1, th, 1e-4, "abs",
          f"(Boltzmann: {v0:.4f} V, kT/q ln(N1/N2) = {VT * np.log(1e4):.4f} V){'' if ok1 else ' (not converged)'}")
    # a degenerate bar: uniform, so drift only - its current is that of Boltzmann statistics
    xb = np.linspace(0, 1e-6, 101); Ib = []
    for fd in (0, 4096):
        stack1d([(0, 1000, "Si", 1e20, 0)], xb, [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)], models=fd)
        L.api3_solve(); L.api3_set_contact_V(0, 0.01); L.api3_resolve(); Ib.append(L.api3_get_contact_I(0))
    check(39, "a uniform n++ bar (1e20, 1 um) at 10 mV: the current with Fermi-Dirac = with Boltzmann (drift only)", Ib[1], Ib[0], 1e-6)


def s40_self_heating():
    print("40. Self-heating: the lattice heat equation against exact solutions (uniform heating, kappa(T) by the "
          "Kirchhoff transform), the energy balance, the temperature feedback")
    hs = L.api3_heat_solve; hs.restype = _I; hs.argtypes = [ctypes.POINTER(D3), D3, ctypes.POINTER(D3)]
    L.api3_heat_kappa.restype = _I; L.api3_heat_kappa.argtypes = [_I, D3, D3]
    L.api3_heat_T.restype = _I; L.api3_heat_T.argtypes = [ctypes.POINTER(D3), ctypes.POINTER(D3)]
    o = (D3 * 9)(); T0 = 300.
    Lb = 10e-6; xs = np.linspace(0, Lb, 201); Wd = 50e-9; A = Wd * Wd

    def bar(Vb, sinks, k300, alpha):
        stack1d([(0, 10000, "Si", 1e17, 0)], xs, [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)])
        L.api3_heat_kappa(0, k300, alpha)
        L.api3_solve(); L.api3_set_contact_V(0, Vb); L.api3_resolve()
        rc = hs((D3 * 2)(*sinks), T0, o)
        N = len(xs) * 9; T = (D3 * N)(); L.api3_heat_T(T, None)
        Tl = np.frombuffer(T, dtype=np.float64).copy().reshape(3, 3, len(xs))[1, 1, :]
        return rc, Tl, o[4]
    try:
        k = 148.
        rc, Tl, P = bar(1.0, (0., 0.), k, 0.)
        H = P / (A * Lb); th = T0 + H * xs * (Lb - xs) / (2 * k)
        check(40, "uniform Joule heating of a bar, both ends at T_0 (constant kappa): T(x) = T_0 + H x (L - x) / 2 kappa "
              "(worst error / the rise)", float(np.max(np.abs(Tl - th)) / (th.max() - T0)), 0., 2e-3, "range",
              f"(rise {th.max() - T0:.3f} K at {P * 1e6:.3f} uW)")
        check(40, "... the heat into the sinks = the power sum V I", o[5], P, 1e-9)
        rc, Tl, P = bar(1.0, (0., -1.), k, 0.)
        check(40, "one end adiabatic: T(L) = T_0 + H L^2 / 2 kappa (the thermal resistance of the slab)",
              float(Tl[-1] - T0), P / (A * Lb) * Lb ** 2 / (2 * k), 2e-3)
        Rs = 1e-8                                          # K m^2/W (1e-4 K cm^2/W)
        rc, Tl2, P = bar(1.0, (Rs, -1.), k, 0.)
        check(40, "... the sink behind R_th = 1e-4 K cm^2/W: T(0) = T_0 + P R_th / A, the profile shifted by it",
              float(Tl2[0] - T0), P * Rs / A, 1e-6, "rel", f"(T(L) - T(0) {Tl2[-1] - Tl2[0]:.4f} K = {Tl[-1] - T0:.4f} K)")
        k0, al = 5., 1.3
        rc, Tl, P = bar(1.0, (0., 0.), k0, al)
        th_ = P / (A * Lb) * Lb ** 2 / (8 * k0)            # Kirchhoff: theta = int kappa/kappa0 dT obeys the linear equation
        Tk = T0 * (1 + (1 - al) * th_ / T0) ** (1 / (1 - al))
        check(40, f"kappa = {k0:g} (T/300)^-{al:g} W/m/K: T_max against the Kirchhoff-transform solution",
              float(Tl.max() - T0), Tk - T0, 2e-3, "rel", f"(constant kappa would give {th_:.2f} K; Picard its {int(o[7])})")
        rc, Tl, P = bar(1.0, (0., 0.), 1e9, 0.)
        check(40, "kappa -> infinity: isothermal (T_max - T_0)", float(Tl.max() - T0), 0., 1e-6, "range")
    finally:
        L.api3_heat_kappa(0, 0., -100.)
    # the energy balance with recombination heat: a forward p+/n diode, an NMOS
    xd = M.graded_grid(20300, 300, [300])
    stack1d([(0, 300, "Si", 0, 1e19), (300, 20300, "Si", 1e16, 0)], xd, [(0, 0, 0.0, 0.0), (1, 0, 0.0, 0.0)])
    L.api3_solve(); L.api3_set_contact_V(0, 0.7); L.api3_resolve()
    hs((D3 * 2)(-1., 0.), T0, o)
    check(40, "p+/n diode at 0.7 V: Joule + recombination heat = sum V I", o[2] + o[3], o[4], 1e-6, "rel",
          f"(recombination share {o[3] / o[4] * 100:.1f} %)")
    nm = "NMOS"; dv = M.template_device_json(nm, M.TEMPLATES[nm]())
    t, solver, mdl, T, graded = M.device_from_json(dv)
    cons = t["cons"]; vapp = [float(c.V) for c in cons]
    ok, Vx, info = M.selfheat_point(t, solver, mdl, T, graded, cons, [], vapp, {"Bulk": 0.})
    check(40, "NMOS (V_G = V_D = 1.5 V, bulk on an ideal heat sink): heat = sum V I (velocity saturation, all its models)",
          info["P_joule"] + info["P_rec"], info["P_VI"], 1e-6)
    I_sh = M.api_conI(1)
    M.setup_device(t, solver=solver, models=mdl, T=info["T_dev"], graded=graded); M.run_point(cons, [], None, vapp)
    check(40, f"... the feedback: the self-heated I_D = the isothermal I_D at T_dev = {info['T_dev']:.3f} K",
          I_sh, M.api_conI(1), 1e-6, "rel", f"({info['its']} electrical solves; T_max {info['Tmax']:.2f} K)")
    M.setup_device(t, solver=solver, models=mdl, T=T, graded=graded); M.run_point(cons, [], None, vapp)
    I0 = M.api_conI(1)
    check(40, "... and below the isothermal I_D at 300 K (the mobility falls with T)", I_sh / I0, 0.9, 1.0, "range")


def s41_final_round():
    print("41. Regressions of the 0.3.0 final round: a 4H-SiC PiN swept from blocking into forward bias (no false "
          "convergence), the 1N4148 sweep below its breakdown knee, the self-heating templates' numbers, steps back from "
          "breakdown")
    import tempfile, csv, io, contextlib
    import semiagent as A
    tmp = tempfile.mkdtemp(prefix="semisim_final_")

    def run(name, sweep=True):
        out = os.path.join(tmp, "".join(ch if ch.isalnum() else "_" for ch in name))
        with contextlib.redirect_stdout(io.StringIO()):
            P = A.run_device(name, out=out, sweep=sweep, plot=False)
        return P, out

    def curve(out, col):
        with open(os.path.join(out, "sweep.csv"), newline="") as f:
            r = list(csv.reader(f))
        h = r[0]; i = h.index(col); k = h.index("converged")
        return [(float(x[0]), float(x[i]), int(float(x[k]))) for x in r[1:]]
    t = time.time(); P, out = run("4H-SiC PiN"); c = curve(out, "J Anode (A/cm2)")
    check(41, "4H-SiC PiN template, -1200 V to +4 V: every point converged", sum(x[2] for x in c), len(c), 0, "abs",
          f"[{time.time() - t:.0f} s]")
    check(41, "... J at +4 V (the return into forward bias: high injection, not a false state)", c[-1][1], 2.708e5, 0.05)
    fw = [x[1] for x in c if x[0] >= 2.5]
    check(41, "... the forward current rises with every step from 2.5 V", float(all(b > a for a, b in zip(fw, fw[1:]))),
          1, 0, "abs")
    check(41, "... the blocking current at -1200 V stays below 1 uA/cm2", abs(c[0][1]), 0., 1e-6, "range")
    t = time.time(); P, out = run("RW: Si diode 100V (1N4148)"); c = curve(out, "J Anode (A/cm2)")
    check(41, "1N4148 template, +1 V to -113 V with impact ionisation: every point converged", sum(x[2] for x in c),
          len(c), 0, "abs", f"[{time.time() - t:.0f} s]")
    for name, lo, hi in [("Self-heating: Si power MOSFET on-state (IRLZ44N)", 380., 388.),
                         ("Self-heating: Si PiN diode at high forward current", 317., 321.),
                         ("Self-heating: NPN at fixed V_BE, good heat sink", 302.7, 303.7),
                         ("Self-heating: SOI LDMOS hot spot (buried oxide)", 386., 391.)]:
        t = time.time(); P, out = run(name, sweep=False)
        sh = P["bias_point"].get("self_heating") or {}
        check(41, f"{name}: the device temperature (K) its description gives", float(sh.get("T_dev") or 0.), lo, hi,
              "range", f"(ok {sh.get('ok')}, T_max {float(sh.get('Tmax') or 0.):.1f} K) [{time.time() - t:.0f} s]")
    t = time.time(); P, out = run("Self-heating: NPN at fixed V_BE, thermal runaway", sweep=False)
    sh = P["bias_point"].get("self_heating") or {}
    check(41, "Self-heating: the NPN on a poor heat sink is reported as thermal runaway", float(bool(sh.get("runaway"))),
          1, 0, "abs", f"[{time.time() - t:.0f} s]")
    # back from breakdown: a step towards 0 V solves its sub-steps loosely and may cross a fold, where a step
    # towards breakdown solves every one fully (solved fully, the steps back below had stalled where they started)
    t = time.time(); tp = M.TEMPLATES["PN Diode"](); mo = M.M_DEFAULT | M.M_II
    M.setup_device(tp, models=mo); M.run_point(tp["cons"], [], None, [0., 0.])
    okf, _ = M.run_point(tp["cons"], [], None, [-25., 0.]); vk = float(M.api_Vsol(0))
    okb, _ = M.run_point(tp["cons"], [], None, [-5., 0.]); vb = float(M.api_Vsol(0))
    check(41, "PN Diode with impact ionisation: -25 V (past its 20.8 V breakdown) fails and keeps a state below it, "
          "then -5 V is reached", float((not okf) and -21. < vk < -19. and bool(okb) and abs(vb + 5.) < 1e-9), 1, 0,
          "abs", f"(-25 V: kept {vk:.3f} V; then {vb:.3f} V) [{time.time() - t:.0f} s]")
    t = time.time(); ts = M.T_fx_snap_bjt(); M.setup_device(ts, models=ts["models"])
    C = [k for k, c in enumerate(ts["cons"]) if c.label == "Collector"]; va = [c.V for c in ts["cons"]]
    Ru = M.run_sweep_circuit(ts["cons"], C, "I", 1e-12, 3e-5, 43, vapp=va, vmax=60., v0=0.)
    vt = float(M.api_Vsol(C[0]))
    okz, _ = M.run_point(ts["cons"], [], None, [0. if k in C else va[k] for k in range(len(va))])
    vz = float(M.api_Vsol(C[0]))
    check(41, "Snapback template: from the top of its current sweep (30 uA, on the branch that ends at the holding "
          "point) back to 0 V", float(bool(okz) and abs(vz) < 1e-9), 1, 0, "abs",
          f"(from {vt:.2f} V to {vz:.3g} V) [{time.time() - t:.0f} s]")


def s42_fields_implants():
    print("42. 0.3.1 fields, paths and process implants: the field of a p-n junction against the depletion "
          "approximation, the field-line breakdown estimate, a path cut against the line cut, implant dose "
          "conservation (tilt, rotations, anneal), the gate's shadow, the active limit, an open mask edge")
    t = time.time()
    # (1) PN Diode template at -5 V: peak field and the breakdown estimate (simulated BV 20.8 V, section 41)
    d = M.TEMPLATES["PN Diode"](); cons = d["cons"]
    M.setup_device(d, models=d.get("models", M.M_DEFAULT))
    v = [0.] * len(cons); kn = [k for k, c in enumerate(cons) if c.V != 0.] or [0]
    ok, _ = M.run_point(cons, [], None, v); s = M.pull()
    s["dev"] = dict(regs=d["regs"], cons=cons, L=(d["Lx"], d["Ly"], d["Lz"])); s["T"] = 300.
    Ex, Ey, Ez = M.efield(s); Em = float(np.nanmax(np.sqrt(Ex ** 2 + Ey ** 2 + Ez ** 2)))
    N = [abs(r.doping) for r in d["regs"] if r.mat == "Si"]
    Na, Nd = max(N), min(N) if len(N) > 1 else max(N)
    Na, Nd = sorted(N)[-1], sorted(N)[0]
    ni = 1e10; Vbi = 0.02585 * math.log(Na * Nd / ni ** 2)
    eps = 11.7 * 8.854e-14
    Ed = math.sqrt(2 * 1.602e-19 * Vbi / eps * Na * Nd / (Na + Nd))
    check(42, "p-n junction at 0 V: the peak field against the depletion approximation", Em, Ed, 0.25, "rel",
          f"(N_A {Na:.1e}, N_D {Nd:.1e}, V_bi {Vbi:.3f} V)")
    for k in range(len(cons)):
        v[k] = cons[k].V
    ok, _ = M.run_point(cons, [], None, [-5. if c.V < 0 else (5. if c.V > 0 else 0.) for c in cons])
    s = M.pull(); s["dev"] = dict(regs=d["regs"], cons=cons, L=(d["Lx"], d["Ly"], d["Lz"])); s["T"] = 300.
    r = M.field_line_bv(s, 300.)
    bv = (r["drop_bd"] - r["drop"] + 5.) if r and r.get("drop_bd") else float("nan")
    check(42, "PN Diode: the breakdown estimate from one solution at 5 V reverse (simulated 20.8 V)", bv, 16., 26.,
          "range", f"(ionisation integral {r['I'] if r else float('nan'):.3g} at 5 V)")
    # (2) a straight path along x through the device's middle against the nodal values on that line
    x, y, z = s["x"], s["y"], s["z"]; j = len(y) // 2; l = len(z) // 2
    pc = M.path_cut(s, [[x[0], y[j], z[l]], [x[-1], y[j], z[l]]], False)
    Ec = M.path_values(s, pc, s["Ec"]); ref = np.interp(pc["P"][:, 0], x, s["Ec"][l, j, :])
    check(42, "a straight path cut reproduces the nodal Ec along that line", float(np.nanmax(np.abs(Ec - ref))), 0.,
          2e-3, "abs", "(eV)")
    # (3) implants: dose, shadow, active limit, open mask edge
    L3 = (2000., 1000., 400.)
    z_ = np.linspace(0., 1000., 20001)
    def dose(im, xx=1000., zz=200.):
        P = np.c_[np.full_like(z_, xx), z_, np.full_like(z_, zz)]
        return float(np.trapezoid(im.conc(P, L3), z_ * 1e-7))
    for kw, nm in ((dict(), "straight in"), (dict(tilt=30., nrot=4), "tilted 30° in four rotations"),
                   (dict(tilt=7., ann_T=1050., ann_t=10.), "tilted 7° and annealed 1050 °C 10 s")):
        im = M.Implant(species="As", energy=20., dose=2e14, **kw)
        check(42, f"implant As 20 keV 2e14, {nm}: the dose under a wide window", dose(im), 2e14, 0.02, "rel")
    h = 100.; im = M.Implant(species="B", energy=5., dose=1e14, tilt=30., nrot=1, masks=[(900., 1000., 0., 1e9, h)])
    sh = h * math.tan(math.radians(30.))
    c_in = dose(im, 1000. + 0.5 * sh); c_out = dose(im, 1000. + sh + 60.)
    check(42, "a 30° beam behind a 100 nm gate: the shadow (57.7 nm) holds under 5 % of the dose", c_in / 1e14, 0., 0.05,
          "range", f"(beyond it {c_out / 1e14:.3f} of the dose)")
    check(42, "... beyond the shadow the full dose", c_out, 1e14, 0.03, "rel")
    im = M.Implant(species="As", energy=20., dose=3e15)
    nd, na = M.implant_conc([im], np.array([[1000., im.Rp, 200.]]), L3)
    check(42, "As 3e15: capped at its active limit 3e20 cm-3", float(nd[0]), 3e20, 1e-9, "rel",
          f"(chemical peak {im.peak:.2e})")
    im = M.Implant(species="As", energy=20., dose=3e15, masks=[(900., 1100., 0., 1e9, 100.)])
    P = np.array([[1000., im.Rp, 0.], [1000., im.Rp, 200.]])
    c = im.conc(P, L3)
    check(42, "a mask from z = 0 to beyond the cell blocks at the z = 0 face too (open edge)", float(c[0] / im.peak),
          0., 1e-6, "abs")
    print(f"   [{time.time() - t:.0f} s]")


def s43_strain_hot_65nm():
    print("43. 0.3.1 strain, hot carriers and the 65 nm templates: a SiGe film against the biaxial stress, "
          "piezoresistance at small stress, the hot-carrier damage law and V_th extraction, the substrate current, "
          "the 65 nm NMOS / PMOS numbers, halo, liner and eSiGe")
    import semistrain as ST, semihot as HC
    t = time.time()
    # (1) a pseudomorphic Si0.75Ge0.25 film on Si held at the side faces: sxx = szz = -M eps0, syy = 0
    xg = 0.25
    d = dict(Lx=200., Ly=200., Lz=100., Nx=21, Ny=41, Nz=2, dense_x=[], dense_y=[0., 20.], dense_z=[],
             regs=[M.Reg("Si", 0, 0, 0, 200, 200, 100, "p", 1e16, "substrate"),
                   M.Reg("Si", 0, 0, 0, 200, 20, 100, "p", 1e16, "SiGe", xge=xg)],
             cons=[M.con_full(2, 0, 0., "top"), M.con_full(3, 0, 0., "bottom")], strain=dict(on=True, typed=None))
    M.setup_device(d, models=M.M_DEFAULT); M.run_point(d["cons"], [], None, [0., 0.]); s = M.pull()
    c11, c12, _ = ST.sige_C(xg); Mb = c11 + c12 - 2 * c12 ** 2 / c11; e0 = ST.sige_mismatch(xg)
    j = int(np.argmin(np.abs(s["y"] - 10.))); i = len(s["x"]) // 2
    check(43, "SiGe 25 % film on Si: sxx against -M eps0 (biaxial modulus of the alloy)", float(s["sxx"][0, j, i]),
          -Mb * e0, 0.05, "rel", f"(M {Mb:.1f} GPa, eps0 {e0:.4f})")
    check(43, "... and no vertical stress at the free surface side (syy)", float(s["syy"][0, j, i]), 0., 0.05, "abs", "(GPa)")
    # (2) piezoresistance at 100 MPa along [110] (Smith 1954)
    sig = np.zeros((1, 6)); sig[0, 0] = -0.1
    fp = float(ST.mobility_factors(sig)[3, 0]); pl = 0.5 * sum(ST.PI_P) * 1e-11 * 1e8
    check(43, "hole mobility under -100 MPa along [110]: 1 + pi_l |sigma|", fp, 1. + pl, 0.002, "rel")
    sig[0, 0] = 0.1
    fn = float(ST.mobility_factors(sig)[0, 0]); pln = 0.5 * sum(ST.PI_N) * 1e-11 * 1e8
    check(43, "electron mobility under +100 MPa along [110]: 1 - pi_l sigma", fn, 1. - pln, 0.002, "rel")
    # (3) hot-carrier damage law, V_th extraction
    r = dict(ID=1e-4, Epar=np.array([2e5, 4e5]), x=np.array([0., 1.]))
    a, b = HC.dnit_profile(r, 1.), HC.dnit_profile(r, 4.)
    check(43, "interface traps grow as t^0.5", float(b[1] / a[1]), 2., 1e-9, "rel")
    V = np.linspace(0., 1.2, 61); Vt, Vd = 0.35, 0.05
    I = np.where(V > Vt + Vd / 2, 1e-4 * (V - Vt - Vd / 2) * Vd, 0.) + 1e-12
    check(43, "V_th by max-g_m extrapolation on an ideal linear curve", HC.vth_gm(V, I, Vd)[0], Vt, 1e-3, "abs")
    # (4) the 65 nm NMOS: numbers, the halo, the hot-carrier substrate current against the solver's avalanche
    def fom(t_, sg=1.):
        cons = t_["cons"]; M.setup_device(t_, models=t_.get("models", 255))
        def tr(VD):
            v = [0., VD, 0., 0.]; M.run_point(cons, [], None, v)
            R = M.run_sweep(cons, [2], 0., sg * 1.2, 13, vapp=v, refine=False)
            return np.abs(np.asarray(R["V"])), np.abs(np.asarray(R["I"])[:, 1]) / (t_["Lz"] * 1e-3)
        V, Il = tr(sg * 0.05); vt = HC.vth_gm(V, Il, 0.05)[0]; V2, Is = tr(sg * 1.2)
        return vt, Is[-1] * 1e6, Is[0]
    vt, ion, ioff = fom(M._mos65("n"))
    check(43, "65nm NMOS: V_th (V_D = 0.05 V, max g_m)", vt, 0.30, 0.43, "range")
    check(43, "65nm NMOS: on-current at 1.2 V (uA/um)", ion, 400., 650., "range")
    check(43, "65nm NMOS: off-current at 1.2 V (A/um)", ioff, 1e-11, 1e-8, "range")
    vt0, ion0, ioff0 = fom(M._mos65("n", halo=False))
    check(43, "65nm NMOS without the halo: V_th lower by more than 0.2 V", vt - vt0, 0.2, 1., "range")
    vtL, _, _ = fom(M._mos65("n", liner=1.5))
    _, ionL, _ = fom(M._mos65("n", liner=1.5))
    check(43, "65nm NMOS: a tensile liner raises the on-current", ionL / ion, 1.02, 1.3, "range")
    vtp, ionp, ioffp = fom(M._mos65("p"), -1.)
    check(43, "65nm PMOS: |V_th|", vtp, 0.18, 0.35, "range")
    check(43, "65nm PMOS: on-current below the NMOS's", ionp / ion, 0.4, 0.9, "range")
    _, ions, _ = fom(M._mos65("p", sige=0.25), -1.)
    check(43, "65nm PMOS: eSiGe raises the on-current by 10-30 %", ions / ionp, 1.10, 1.30, "range")
    t_ = M._mos65("n"); cons = t_["cons"]
    M.setup_device(t_, models=255 | M.M_II); M.run_point(cons, [], None, [0., 1.5, 1.5, 0.]); s = M.pull()
    s["dev"] = dict(regs=t_["regs"], cons=cons, L=(t_["Lx"], t_["Ly"], t_["Lz"]))
    h = HC.lucky(s, cons, drain="Drain")
    # (the solver's local-field avalanche gives I_sub / I_D ~ 0.2 here: a local ionisation rate overrates a
    # 45 nm channel, whose carriers cannot hold the peak field's energy - the lucky-electron estimate caps it)
    check(43, "65nm NMOS at 1.5 V: the lucky-electron I_sub / I_D (energy-capped) in 1e-7 ... 1e-2",
          h["Isub"] / h["ID"], 1e-7, 1e-2, "range", f"(the local avalanche model: {h['Isub_sim'] / h['ID']:.2g})")
    check(43, "... and the gate current far below it (I_g / I_sub < 1e-4)", h["Ig"] / h["Isub"], 0., 1e-4, "range")
    print(f"   [{time.time() - t:.0f} s]")

SECTIONS = {1: s1_equilibrium, 2: s2_reverse, 3: s3_forward, 4: s4_sic_blocking, 5: s5_hetero,
            6: s6_mos, 7: s7_nmos, 8: s8_bjt, 9: s9_templates, 10: s10_cmos_finfet,
            11: s11_tunnelling, 12: s12_mlda_lombardi, 13: s13_prism_mesh, 14: s14_metal_contacts,
            15: s15_defects, 16: s16_amr_predictor, 17: s17_avalanche_bjt,
            18: s18_parameters_analysis, 19: s19_mosfet_analysis, 20: s20_sic_anisotropy,
            21: s21_sic_channel, 22: s22_incomplete_ionisation, 23: s23_doping_profiles,
            24: s24_results_short_channel, 25: s25_comparison_grid, 26: s26_transient,
            27: s27_newton, 28: s28_bjt_design, 29: s29_circuits, 30: s30_switching, 31: s31_netlist_cycles,
            32: s32_tune_calibrate, 33: s33_btbt, 34: s34_light, 35: s35_weighted_currents,
            36: s36_trap_dynamics, 37: s37_current_drive, 38: s38_small_signal_ac, 39: s39_fermi_dirac, 40: s40_self_heating,
            41: s41_final_round, 42: s42_fields_implants, 43: s43_strain_hot_65nm}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", default="", help="comma-separated section numbers")
    ap.add_argument("--templates", action="store_true", help="also run section 9 (all GUI templates)")
    ap.add_argument("--quick", action="store_true",
                    help="only the first checks of every section (a smoke test of the physics, a few minutes)")
    a = ap.parse_args()
    QUICK = 2 if a.quick else 0
    sel = [int(s) for s in a.only.split(",") if s.strip()] or [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43] + ([9] if a.templates else [])
    T0 = time.time(); times = []
    for s in sel:
        t = time.time()
        try:
            SECTIONS[s]()
        except _QuickDone:
            L.api3_set_predictor(1)                      # what a section may have switched off
        times.append((s, time.time() - t)); print(f"   ({times[-1][1]:.1f} s)\n")
    nf = sum(1 for r in RESULTS if not r[2])
    if len(times) > 1:
        print("time per section: " + ", ".join(f"{s}: {dt:.0f} s" for s, dt in times))
    print(f"{len(RESULTS)-nf}/{len(RESULTS)} checks passed in {time.time()-T0:.0f} s"
          + (" (--quick: the first checks of each section)" if QUICK else "")
          + ("" if nf == 0 else "  -- FAILED: " + "; ".join(f"{r[0]}:{r[1]}" for r in RESULTS if not r[2])))
    sys.exit(1 if nf else 0)
