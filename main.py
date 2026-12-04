#!/usr/bin/env python3
"""SemiSim 3D — 3-D drift-diffusion semiconductor device simulator.
Rectangular (graded tensor) or triangular-prism meshes (semimesh.py);
dense nodes at junctions, interfaces and gates, coarse elsewhere."""

import sys,os,ctypes,threading,time,traceback,platform,subprocess,math
IS_MAC=sys.platform=="darwin"
IS_WIN=sys.platform=="win32"
def _user_dir():
    """SemiSim's own folder for logs (and the core cache): %LOCALAPPDATA%\\SemiSim3D
    on Windows, ~/.cache/semisim3d elsewhere."""
    if IS_WIN:
        return os.path.join(os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"),"AppData","Local"),
                            "SemiSim3D")
    return os.path.join(os.path.expanduser("~"),".cache","semisim3d")
LOG_FILE=os.path.join(_user_dir(),"semisim.log")
def _setup_streams():
    """Console text never fails (a Windows console may use cp1250/cp1252 and
    the program prints →, Ω, ⁻); a start without a console (pythonw, the
    Start-menu shortcut) writes what would be printed to LOG_FILE, so a
    crash leaves a trace."""
    if sys.stdout is None or sys.stderr is None:
        try:
            os.makedirs(os.path.dirname(LOG_FILE),exist_ok=True)
            if os.path.isfile(LOG_FILE) and os.path.getsize(LOG_FILE)>1_000_000:
                os.replace(LOG_FILE,LOG_FILE+".old")
            f=open(LOG_FILE,"a",encoding="utf-8",errors="replace",buffering=1)
            f.write(f"\n--- SemiSim 3D started {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n")
            if sys.stdout is None: sys.stdout=f
            if sys.stderr is None: sys.stderr=f
        except Exception: pass
    for st in (sys.stdout,sys.stderr):
        try: st.reconfigure(encoding="utf-8",errors="replace")
        except Exception: pass
_setup_streams()
if IS_WIN:
    # before any window: crisp text on high-DPI screens, and the taskbar shows
    # SemiSim's own icon instead of Python's
    try: ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception: pass
    try: ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("SemiSim3D.App")
    except Exception: pass
def _is_wsl():
    """Windows Subsystem for Linux (its WSLg window system has quirks)."""
    if not sys.platform.startswith("linux"): return False
    if os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"): return True
    try: return "microsoft" in platform.release().lower()
    except Exception: return False
IS_WSL=_is_wsl()
def _mac_perf_cores():
    """Performance cores of an Apple-silicon Mac (0 if unknown).  The solver's
    parallel loops wait for the slowest thread at every barrier, so the
    efficiency cores slow it down rather than help."""
    try:
        r=subprocess.run(["sysctl","-n","hw.perflevel0.physicalcpu"],capture_output=True,text=True,timeout=5)
        return int(r.stdout.strip() or 0)
    except Exception: return 0
# Use all available CPU cores for OpenMP-parallel C solver, unless user
# already set OMP_NUM_THREADS in their environment.
if "OMP_NUM_THREADS" not in os.environ:
    try:
        n_cpu = len(os.sched_getaffinity(0))   # respects taskset/cpusets
    except (AttributeError, OSError):
        n_cpu = os.cpu_count() or 1
    if IS_MAC: n_cpu = _mac_perf_cores() or n_cpu
    os.environ["OMP_NUM_THREADS"] = str(max(1, n_cpu))
# Short OpenMP spin-wait before sleeping: ~3% slower on an idle machine, but
# 2-3x faster when other programs compete for the cores (long spinning
# threads then wait on descheduled ones at every barrier).
os.environ.setdefault("GOMP_SPINCOUNT", "30000")

_APP_NAP_TOKEN=None
def _mac_no_app_nap():
    """macOS: opt out of App Nap, which would throttle the solver (and move
    it to the efficiency cores) while the window is hidden behind others.
    [[NSProcessInfo processInfo] beginActivityWithOptions:reason:] through
    the Objective-C runtime, as the 'appnope' package does."""
    global _APP_NAP_TOKEN
    if not IS_MAC or _APP_NAP_TOKEN is not None: return
    try:
        import ctypes.util
        objc=ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
        cf=ctypes.cdll.LoadLibrary(ctypes.util.find_library("CoreFoundation"))
        ctypes.cdll.LoadLibrary(ctypes.util.find_library("Foundation"))
        vp=ctypes.c_void_p
        objc.objc_getClass.restype=vp; objc.objc_getClass.argtypes=[ctypes.c_char_p]
        objc.sel_registerName.restype=vp; objc.sel_registerName.argtypes=[ctypes.c_char_p]
        msg0=ctypes.CFUNCTYPE(vp,vp,vp)(("objc_msgSend",objc))
        msg2=ctypes.CFUNCTYPE(vp,vp,vp,ctypes.c_uint64,vp)(("objc_msgSend",objc))
        cfstr=cf.CFStringCreateWithCString; cfstr.restype=vp; cfstr.argtypes=[vp,ctypes.c_char_p,ctypes.c_uint32]
        pinfo=msg0(objc.objc_getClass(b"NSProcessInfo"),objc.sel_registerName(b"processInfo"))
        opts=0x00FFFFFF & ~(1<<20)            # NSActivityUserInitiatedAllowingIdleSystemSleep
        _APP_NAP_TOKEN=msg2(pinfo,objc.sel_registerName(b"beginActivityWithOptions:reason:"),opts,
                            cfstr(None,b"SemiSim 3D device simulation",0x08000100))
    except Exception:
        _APP_NAP_TOKEN=0

def _fatal(msg):
    """Report a start-up problem in the terminal and, when possible, in a window."""
    print("\nSemiSim 3D cannot start:\n"+msg+"\n",file=sys.stderr)
    try:
        import tkinter as _tk; from tkinter import messagebox as _mb
        r=_tk.Tk(); r.withdraw(); _mb.showerror("SemiSim 3D cannot start",msg); r.destroy()
    except Exception: pass
    sys.exit(1)

try:
    import tkinter as tk
    from tkinter import ttk,messagebox,filedialog
except ImportError:
    _fatal("Python's Tk interface (tkinter) is missing.\n"
           +("Install Python from python.org (it includes Tk), or:  brew install python-tk"
             if IS_MAC else
             "Install Python from python.org with 'tcl/tk and IDLE' ticked (or: Settings → Apps →\n"
             "Python → Modify, and tick it)." if IS_WIN else
             "Ubuntu / Debian / WSL:  sudo apt install python3-tk"))
try:
    import numpy as np
    import matplotlib
except ImportError as e:
    _fatal(f"A Python package is missing ({e}).\n"
           +("Install everything: double-click install.bat in the SemiSim folder,\n"
             "or:  py -m pip install -r requirements.txt" if IS_WIN else
             "Install everything with:  bash install.sh\nor:  python3 -m pip install -r requirements.txt"))
if tk.TkVersion<8.6:
    _fatal(f"This Python uses Tcl/Tk {tk.TkVersion}, which is too old (macOS's built-in Python).\n"
           "Install Python 3 from python.org (or Homebrew) and run install.sh again.")
def _ver(s):
    out=[]
    for p in s.split(".")[:2]:
        d="".join(ch for ch in p if ch.isdigit()); out.append(int(d or 0))
    return tuple(out)
if tk.TkVersion>=9.0 and _ver(matplotlib.__version__)<(3,10):
    _fatal(f"Tcl/Tk {tk.TkVersion} needs matplotlib 3.10 or newer (found {matplotlib.__version__}).\n"
           "Update it:  python3 -m pip install -U matplotlib")
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg,NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
import matplotlib.tri as mtri
from mpl_toolkits.mplot3d import Axes3D   # noqa
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import warnings; warnings.filterwarnings("ignore")
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
try:
    import semimesh as SM                  # triangular-prism mesher (same folder)
    import semidefects as SD               # defects: library, shapes, mapping onto a mesh
except ImportError as e:
    _fatal(f"semimesh.py and semidefects.py must be in the same folder as main.py ({e})")

# ══════════════════════════════════════════════════════════════
#  C LIBRARY
# ══════════════════════════════════════════════════════════════
import semibuild                          # builds the core on the first start (same folder)
_BUILD_NOTE=[]
def _build_note(msg):
    """A small window while the core is built on the first start - a start
    without a console would otherwise look like nothing happens for a minute."""
    try:
        r=tk.Tk(); r.title("SemiSim 3D"); r.resizable(False,False)
        tk.Label(r,text=msg,padx=26,pady=20,justify="left").pack()
        r.update(); _BUILD_NOTE.append(r)
    except Exception: pass
try: _lib,_SO=semibuild.load_core(progress=_build_note)
except semibuild.CoreError as e: _fatal(str(e))
finally:
    for _w in _BUILD_NOTE:
        try: _w.destroy()
        except Exception: pass

def _f(fn,res,*args):
    f=getattr(_lib,fn); f.restype=res; f.argtypes=list(args); return f
D=ctypes.c_double; I=ctypes.c_int; V=None; DP=ctypes.POINTER(D)

api_init    = _f("api3_init",V)
api_addmat  = _f("api3_add_material",I,I,D)
api_grid    = _f("api3_set_grid",V,I,I,I,D,D,D)          # uniform fallback
api_gridc   = _f("api3_set_grid_coords",I,I,I,I,DP,DP,DP) # → 1=success, 0=alloc fail
api_solver  = _f("api3_set_solver",V,I,I,I,D,D,D,D)
api_region  = _f("api3_set_region",V,I,I,I,I,I,I,I,D,D)
api_addcon  = _f("api3_add_contact",V,I,I,I,I,I,I,D,D)
# face,i0,i1,j0,j1,k0,k1,bc,V,phi_m,tox(m),Nox(q/m^2) -> contact id
api_addconx = _f("api3_add_contact_ex",I,I,I,I,I,I,I,I,I,D,D,D,D)
api_clrcon  = _f("api3_clear_contacts",V)
api_sheet   = _f("api3_add_sheet_charge",V,I,I,I,I,I,I,D)  # axis,idx,a0,a1,b0,b1,sigma(q/m^2)
api_models  = _f("api3_set_models",V,I)                    # bit0 BGN, bit1 tau(N), bit2 v-sat
api_caxis   = _f("api3_set_caxis",V,I)                     # c-axis of hexagonal crystals: 0 x, 1 y, 2 z, -1 off
api_solve   = _f("api3_solve",I)
api_resolve = _f("api3_resolve",I)
api_setV    = _f("api3_set_contact_V",V,I,D)
api_conI    = _f("api3_get_contact_I",D,I)      # terminal current (A, into device)
api_conA    = _f("api3_get_contact_A",D,I)      # contact area (m^2)
api_conIn   = _f("api3_get_contact_In",D,I)     # electron component (A)
api_conF    = _f("api3_get_contact_Ifloor",D,I) # round-off resolution floor (A)
api_conIraw = _f("api3_get_contact_Iraw",D,I)   # the contact's own flux (A), before the Kirchhoff choice
api_stat    = _f("api3_get_stat",ctypes.c_longlong,I)
api_Nx=_f("api3_get_Nx",I); api_Ny=_f("api3_get_Ny",I); api_Nz=_f("api3_get_Nz",I)
api_conv=_f("api3_get_conv",I); api_iter=_f("api3_get_iter",I); api_res=_f("api3_get_res",D)
api_xs=_f("api3_get_xs",D,I); api_ys=_f("api3_get_ys",D,I); api_zs=_f("api3_get_zs",D,I)
api_mat_ni=_f("api3_mat_ni",D,I); api_mat_Eg=_f("api3_mat_Eg",D,I)
api_bulk=_f("api3_bulk_copy",V,I,DP)  # which, out
IP=ctypes.POINTER(I)
api_Emax=_f("api3_get_Emax",D)        # max E-field (V/m) for breakdown
# terminal charges (quasi-static capacitance): partition the nodes into
# terminals (cterm per contact -> meeting edges, -1 error), then the Gauss
# charge of each terminal (nt + 1 values: the last is the flux into no terminal)
api_qpart=_f("api3_charge_partition",I,IP)
api_qterm=_f("api3_terminal_charges",I,I,DP)
api_qown=_f("api3_charge_owner",I,IP)
api_insE=_f("api3_ins_field_max",D,DP)   # largest field in insulators (V/m), position (m)
api_faceJ=_f("api3_face_J",I,I,I,DP)     # face current density along an axis (A/m2; total / electrons), tensor mesh
_IV_N=400
_V_arr=(D*_IV_N)(); _J_arr=(D*_IV_N)(); _C_arr=(I*_IV_N)()
api_iv=_f("api3_iv_sweep",V,I,D,D,I,DP,DP,ctypes.POINTER(I))
# sweep returning every terminal current + its resolution floor (Npts x ncon)
api_iv2=_f("api3_iv_sweep2",V,I,D,D,I,DP,DP,DP,ctypes.POINTER(I))
api_init()
BYTES_PER_NODE=760   # the core incl. multigrid hierarchy and depth-12 Anderson history (depth drops if RAM is short)

# ══════════════════════════════════════════════════════════════
#  NON-UNIFORM GRID GENERATOR
# ══════════════════════════════════════════════════════════════
def detect_junctions(regs, Lx, Ly, Lz, doping_ratio_thresh=10.0):
    """Auto-detect junction planes (positions where doping or material
    changes abruptly) from a list of Reg objects.

    Returns (dense_x, dense_y, dense_z) — sorted lists of nm positions
    along each axis where mesh refinement is physically warranted.

    Logic:
      For each pair of regions (A, B) that overlap or touch in 2D
      (i.e. share a face plane along one axis) AND have either
      (a) different material, (b) different doping type (n vs p),
      or (c) doping ratio > thresh — record the shared boundary
      coordinate as a junction point.

    This excludes single-region domain centers (like y=100 in a
    bulk-uniform diode) from the dense list, fixing the spurious
    middle-of-bulk refinement seen in the old fallback.
    """
    if not regs: return [], [], []

    def signed_doping(r):
        """Net doping with sign: + for n, − for p, 0 for intrinsic."""
        if r.doping <= 1e11: return 0.0
        return r.doping if r.dtype == "n" else -r.doping

    def regions_overlap_2d(rA, rB, axis):
        """Do regions A and B overlap on the two axes OTHER than `axis`?"""
        if axis == "x":
            return (rA.y0 < rB.y1 and rB.y0 < rA.y1 and
                    rA.z0 < rB.z1 and rB.z0 < rA.z1)
        if axis == "y":
            return (rA.x0 < rB.x1 and rB.x0 < rA.x1 and
                    rA.z0 < rB.z1 and rB.z0 < rA.z1)
        return (rA.x0 < rB.x1 and rB.x0 < rA.x1 and
                rA.y0 < rB.y1 and rB.y0 < rA.y1)

    def physically_different(rA, rB):
        """Decide if a junction at the shared plane is physically meaningful."""
        if rA.mat != rB.mat:
            return True   # heterojunction (e.g. AlGaAs/GaAs)
        dA = signed_doping(rA); dB = signed_doping(rB)
        if (dA > 0 and dB < 0) or (dA < 0 and dB > 0):
            return True   # pn junction
        # high-low junction (e.g. n+/n-): same sign but ratio >= thresh
        if dA != 0 and dB != 0:
            r = max(abs(dA), abs(dB)) / min(abs(dA), abs(dB))
            if r >= doping_ratio_thresh:
                return True
        # intrinsic-to-doped boundary
        if (dA == 0) != (dB == 0):
            return True
        return False

    junx, juny, junz = set(), set(), set()
    n = len(regs)
    for i in range(n):
        for j in range(i+1, n):
            A, B = regs[i], regs[j]
            if not physically_different(A, B):
                continue
            # For each axis, find boundary planes where A and B meet AND
            # they overlap on the OTHER two axes. We need to check edges of
            # BOTH regions because an inner small region's edges (e.g. a
            # source island inside a body) are only on that small region's
            # x0/x1 — not on the surrounding region.
            for x_val in [A.x0, A.x1, B.x0, B.x1]:
                if 0 < x_val < Lx and regions_overlap_2d(A, B, "x"):
                    # x_val is a junction if it lies inside the *other*
                    # region's x extent (so the two regions touch/overlap
                    # there along x).
                    other_lo, other_hi = (B.x0, B.x1) if x_val in (A.x0, A.x1) else (A.x0, A.x1)
                    if other_lo <= x_val <= other_hi:
                        junx.add(round(x_val, 1))
            for y_val in [A.y0, A.y1, B.y0, B.y1]:
                if 0 < y_val < Ly and regions_overlap_2d(A, B, "y"):
                    other_lo, other_hi = (B.y0, B.y1) if y_val in (A.y0, A.y1) else (A.y0, A.y1)
                    if other_lo <= y_val <= other_hi:
                        juny.add(round(y_val, 1))
            for z_val in [A.z0, A.z1, B.z0, B.z1]:
                if 0 < z_val < Lz and regions_overlap_2d(A, B, "z"):
                    other_lo, other_hi = (B.z0, B.z1) if z_val in (A.z0, A.z1) else (A.z0, A.z1)
                    if other_lo <= z_val <= other_hi:
                        junz.add(round(z_val, 1))

    # Drop the domain-edge points (refinement at boundary just shifts nodes
    # without resolving anything new — boundary already has nodes).
    junx = sorted(p for p in junx if 0 < p < Lx)
    juny = sorted(p for p in juny if 0 < p < Ly)
    junz = sorted(p for p in junz if 0 < p < Lz)
    return junx, juny, junz


def graded_grid(L_nm, N, dense_nm, ratio=8.0, sigma_nm=None):
    """
    Generate N non-uniform nodes in [0, L_nm] nm.
    Nodes are ~ratio× denser near positions in dense_nm than far away.
    Uses CDF inversion of a Gaussian density function.

    sigma_nm: width (nm) of refinement region around each dense point.
              If None, auto-chosen as min(half-distance to nearest dense pt, L/20).
              Smaller sigma → tighter refinement, more uniform spacing in bulk.

    Returns coordinate array in SI metres.
    """
    L = L_nm * 1e-9
    if not dense_nm or N < 3:
        return np.linspace(0, L, N)
    # Auto-pick sigma per dense point if not given.
    # Each peak gets sigma = min(half-distance to nearest other peak, L/20).
    # This guarantees the refinement region stays LOCAL — no leak into middle.
    pts = sorted(set(dense_nm))
    if sigma_nm is None:
        sigmas = []
        for p in pts:
            others = [q for q in pts if q != p]
            if not others:
                d_min = L_nm * 0.10   # standalone peak: sigma = 10% of domain
            else:
                d_min = min(abs(p - q) for q in others) * 0.5   # half-distance
            sigmas.append(min(d_min, L_nm * 0.05) * 1e-9)        # cap at 5% of L
    else:
        sigmas = [sigma_nm * 1e-9] * len(pts)
    # Floor sigma at ~1.5x the uniform spacing so we don't get duplicate nodes
    sigmas = [max(s, L / N * 1.5) for s in sigmas]

    x_test = np.linspace(0, L, 20000)
    density = np.ones(20000)
    for d, sig in zip(pts, sigmas):
        density += (ratio - 1.0) * np.exp(-0.5 * ((x_test - d*1e-9) / sig)**2)
    cdf = np.cumsum(density); cdf -= cdf[0]; cdf /= cdf[-1]
    xs = np.interp(np.linspace(0, 1, N), cdf, x_test)
    xs[0] = 0.; xs[-1] = L
    for i in range(1, N):       # guarantee strict monotone
        if xs[i] <= xs[i-1]: xs[i] = xs[i-1] + 1e-13
    return xs

def uniform_grid(L_nm, N):
    return np.linspace(0., L_nm*1e-9, N)

def span_idx(coords_m, a_m, b_m):
    """Inclusive node-index range (i0,i1) for the physical HALF-OPEN interval
    [a, b) on a (possibly graded) monotonic grid.

    Using the same half-open rule for regions and contacts guarantees that
      * two regions or contacts sharing a boundary never share a node,
      * a contact drawn over a region only ever touches that region's nodes
        (the old inclusive/nearest-node rules let a BJT base contact reach one
        node into the collector - a base-collector short),
      * placement is by physical coordinate, so graded meshes are handled
        correctly (the old contact rule assumed a uniform mesh).
    An interval that reaches the far domain edge includes the last node; an
    interval too thin to contain any node gets the node nearest its centre."""
    c=np.asarray(coords_m); N=len(c); L=c[-1]-c[0]; tol=1e-9*max(L,1e-30)
    if a_m<=c[0]+tol: i0=0
    else: i0=int(np.searchsorted(c, a_m-tol, side="left"))
    if b_m>=c[-1]-tol: i1=N-1
    else: i1=int(np.searchsorted(c, b_m-tol, side="left"))-1
    i0=max(0,min(i0,N-1)); i1=max(-1,min(i1,N-1))
    if i1<i0:
        k=int(np.argmin(np.abs(c-0.5*(a_m+b_m)))); i0=i1=k
    return i0,i1

def coord_to_idx(xs, x_nm):
    """Return index closest to x_nm (nm) in xs (m) array."""
    x = x_nm * 1e-9
    return int(np.argmin(np.abs(xs - x)))

# ══════════════════════════════════════════════════════════════
#  THEME
# ══════════════════════════════════════════════════════════════
MATS  = {"Si":0,"Ge":1,"GaAs":2,"InP":3,"4H-SiC":4,"GaN":5,"AlGaAs":6,"AlGaN":7,
         "SiO2":8,"Al2O3":9,"HfO2":10,"Si3N4":11,"Void":12,"Metal (incl.)":13}
INSULATORS = {"SiO2","Al2O3","HfO2","Si3N4","Void","Metal (incl.)"}
EPS_R = {"SiO2":3.9,"Al2O3":9.0,"HfO2":22.0,"Si3N4":7.5,"Void":1.0,"Metal (incl.)":1000.}   # insulators: EOT of gate stacks

# ── contact metals ─────────────────────────────────────────────
# Work function (eV, polycrystalline films; Michaelson 1977) and the measured
# Schottky barrier heights on n-type semiconductors that are well established
# (eV; Si, GaAs and silicides: Sze & Ng, Physics of Semiconductor Devices;
# 4H-SiC and GaN: typical values of the contact literature).  Any other pair
# uses the Cowley-Sze pinning model below.  Real barriers depend on surface
# preparation and anneal (+-0.1 eV): pick "(custom phi_m)" and type phi_m to
# override.  Gates use the work function (poly-Si: its band edge).
METALS = {
    "Al":   (4.28, {"Si":0.72, "GaAs":0.80, "4H-SiC":1.00, "GaN":0.60}),
    "Ti":   (4.33, {"Si":0.50, "GaAs":0.83, "4H-SiC":1.10, "GaN":0.58}),
    "Ag":   (4.26, {"Si":0.78, "GaAs":0.88}),
    "Cr":   (4.50, {"Si":0.61}),
    "W":    (4.55, {"Si":0.67, "GaAs":0.80, "4H-SiC":1.15}),
    "Mo":   (4.60, {"Si":0.68, "4H-SiC":1.20}),
    "Cu":   (4.65, {"Si":0.58, "GaAs":0.82}),
    "Au":   (5.10, {"Si":0.80, "GaAs":0.90, "4H-SiC":1.60, "GaN":0.95}),
    "Pd":   (5.12, {"Si":0.81, "GaN":0.95}),
    "Ni":   (5.15, {"Si":0.61, "GaAs":0.83, "4H-SiC":1.50, "GaN":1.00}),
    "Pt":   (5.65, {"Si":0.90, "GaAs":0.86, "4H-SiC":1.60, "GaN":1.10}),
    "TiN":  (4.60, {}),
    "TaN":  (4.50, {}),
    "TiSi2":(4.60, {"Si":0.60}),
    "CoSi2":(4.70, {"Si":0.64}),
    "NiSi": (4.80, {"Si":0.65}),
    "PtSi": (4.95, {"Si":0.84}),
    "ErSi2":(3.90, {"Si":0.28}),
    "n+ poly-Si":(4.05, {}),
    "p+ poly-Si":(5.17, {}),
}
METAL_NONE="(ideal / custom φm)"
# semiconductor electron affinity and gap (eV, 300 K) as in the core
SEMI_CHI = {"Si":4.05,"Ge":4.00,"GaAs":4.07,"InP":4.38,"4H-SiC":3.70,"GaN":4.10,"AlGaAs":3.827,"AlGaN":3.76}
SEMI_EG  = {"Si":1.124,"Ge":0.66,"GaAs":1.424,"InP":1.353,"4H-SiC":3.23,"GaN":3.43,"AlGaAs":1.80,"AlGaN":3.90}
# Cowley-Sze: phi_Bn = S (phi_m - chi) + (1 - S) phi_pin  (slope S, pinned barrier phi_pin)
SB_PIN   = {"Si":(0.27,0.80),"Ge":(0.05,0.58),"GaAs":(0.07,0.85),"InP":(0.10,0.48),
            "4H-SiC":(0.40,1.25),"GaN":(0.40,0.90),"AlGaAs":(0.07,1.00),"AlGaN":(0.40,1.20)}

def schottky_barrier(metal, semi):
    """(phi_Bn in eV, source) of a metal on the n-type semiconductor `semi`;
    the hole barrier is Eg - phi_Bn."""
    wf,meas=METALS[metal]
    if semi in meas: return meas[semi],"measured"
    S,pin=SB_PIN.get(semi,(1.,0.))
    phi=S*(wf-SEMI_CHI.get(semi,4.05))+(1.-S)*pin
    return float(min(max(phi,0.),SEMI_EG.get(semi,1.12))),"pinning model"

def contact_semiconductor(con, regs, L):
    """Material of the region under a contact (the middle of its face, just
    inside the device; a box: its centre); None if an insulator or no region."""
    if not regs: return None
    e=con_extent(con,*L); P={a:0.5*(e[a][0]+e[a][1]) for a in "xyz"}
    if con.face<=5:
        ai=con.face//2; P["xyz"[ai]] = 1e-4*L[ai] if con.face%2==0 else L[ai]*(1.-1e-4)
    idx=int(np.asarray(SM.region_index(regs,np.array([P["x"]]),np.array([P["y"]]),np.array([P["z"]]),L)).ravel()[0])
    if idx<0: return None
    m=regs[idx].mat
    return None if m in INSULATORS else m

def contact_core(con, regs, L, models=None):
    """(bc, phi_m) the core gets for a contact, and a description.  A contact
    with a metal: a gate takes the metal's work function; on a semiconductor
    (Ohmic or Schottky) it becomes a physical metal contact (core bc 1) whose
    phi_m puts the Schottky barrier of that metal at the interface - thermionic
    emission and barrier tunnelling then decide whether it behaves ohmic.
    With the metal-contact model off (models without bit 64) an Ohmic contact
    stays ideal and a Schottky contact is the classic Dirichlet barrier."""
    metal=getattr(con,"metal","") or ""
    if metal not in METALS: return con.bc, con.pm, ""
    wf=METALS[metal][0]
    if con.bc==2: return 2, wf, f"{metal}: φm {wf:.2f} eV"
    semi=contact_semiconductor(con,regs,L)
    if semi is None or semi not in SEMI_CHI: return con.bc, wf, f"{metal}: φm {wf:.2f} eV (not on a semiconductor)"
    pb,src=schottky_barrier(metal,semi)
    txt=f"{metal} on {semi}: φBn {pb:.2f} eV, φBp {SEMI_EG[semi]-pb:.2f} eV ({src})"
    if con.face>5:
        # buried (box) contact: no emission/tunnelling model - an Ohmic box
        # stays ideal, a Schottky box is the fixed-density barrier of the metal
        if con.bc==0: return 0, con.pm, txt+" - box contact: ideal ohmic"
        return 1, SEMI_CHI[semi]+pb, txt+" - box contact: fixed-density barrier"
    if con.bc==0 and models is not None and not (int(models)&64):
        return 0, con.pm, txt+" - ideal ohmic while the metal-contact model is off"
    return 1, SEMI_CHI[semi]+pb, txt
MCOLS = {"Si":("#3b9de8","#e85050"),"Ge":("#2ec08a","#f07030"),
         "GaAs":("#a855f7","#e8305a"),"InP":("#06b6d4","#e05090"),
         "4H-SiC":("#22c55e","#eab308"),"GaN":("#38bdf8","#f97316"),
         "AlGaAs":("#8b5cf6","#f43f5e"),"AlGaN":("#67e8f9","#fb923c"),
         "SiO2":("#cbd5e1","#cbd5e1"),"Al2O3":("#e2e8f0","#e2e8f0"),
         "HfO2":("#fcd34d","#fcd34d"),"Si3N4":("#d6d3d1","#d6d3d1"),
         "Void":("#111827","#111827"),"Metal (incl.)":("#d4a017","#d4a017")}
MCOLS_DEFAULT={k:tuple(v) for k,v in MCOLS.items()}
# ── themes (Options → Theme).  C is the palette everything is drawn with;
# switching the theme updates it in place (and recolours the open windows).
# The "chrome" colours of each theme must be distinct from each other: the
# switch maps every widget colour from the old value to the new one.
THEMES={
    "Dark":dict(bg="#05090f",panel="#0b1422",border="#182436",
                accent="#00a8f0",green="#00cc80",yellow="#f0c020",
                red="#ff3050",purple="#b060ff",orange="#ff7820",
                text="#dae8fb",sub="#5a8aaa",
                field="#07111e",select="#123a5c",selfg="#ffffff",status="#020508",deep="#020609",
                dimtext="#9fb3c8",btnfg="#c9d8ec",tipbg="#16263b",tipfg="#e6f0ff",disabled="#6b7c90",
                disfg2="#46566b",oddrow="#0e1a2b",pink="#f0abfc",light="#e2e8f0",
                code="#86efac",pre="#cbd5e1",hitbg="#6b5a00",hitfg="#ffffff",
                Ec="#38bdf8",Ev="#f87171",Efn="#86efac",Efp="#fbbf24",
                sce_lo="#38bdf8",sce_hi="#f87171",ins="#334155",metal="#94a3b8",outline="#ffffff"),
    "Light":dict(bg="#fcfdfe",panel="#eef2f6",border="#c4cfdb",
                 accent="#0a74c2",green="#0a9a5c",yellow="#a06e00",
                 red="#cf2340",purple="#7a3fd0",orange="#c9580c",
                 text="#132235",sub="#4d627a",
                 field="#ffffff",select="#cde3fa",selfg="#0b1a2b",status="#e3e9f0",deep="#e8edf3",
                 dimtext="#3b4b5e",btnfg="#1d2b3c",tipbg="#fff8db",tipfg="#1a2838",disabled="#9aa6b3",
                 disfg2="#97a3b0",oddrow="#f3f6f9",pink="#9d2496",light="#33445a",
                 code="#13703a",pre="#2d3b4e",hitbg="#ffe37a",hitfg="#000000",
                 Ec="#0369a1",Ev="#c0262d",Efn="#15803d",Efp="#b45309",
                 sce_lo="#0284c7",sce_hi="#dc2626",ins="#94a3b8",metal="#cbd5e1",outline="#ffffff"),
}
CHROME_KEYS=("bg","panel","border","accent","green","yellow","red","purple","orange","text","sub","field",
             "select","status","deep","dimtext","btnfg","tipbg","tipfg","disabled","disfg2","oddrow","pink","light")
THEME_NOW=["Dark"]
C=dict(THEMES["Dark"])
TCOLS=["#00a8f0","#00cc80","#b060ff","#f0c020","#ff7820","#ff3050",
       "#06b6d4","#8b5cf6","#10b981","#ec4899","#14b8a6","#f59e0b","#ef4444","#6366f1"]
def _mpl_theme():
    plt.rcParams.update({
        "figure.facecolor":C["bg"],"axes.facecolor":C["bg"],"axes.edgecolor":C["border"],
        "axes.labelcolor":C["sub"],"xtick.color":C["sub"],"ytick.color":C["sub"],
        "text.color":C["text"],"grid.color":C["border"],"grid.alpha":0.45,
        "legend.facecolor":C["panel"],"legend.edgecolor":C["border"],
        "legend.labelcolor":C["text"],"legend.fontsize":7,"savefig.facecolor":C["bg"]})
def apply_theme(name):
    """Make theme `name` the palette (C, in place) and matplotlib's defaults;
    the plot colours that follow the theme are put back too.  Returns the
    previous palette."""
    old=dict(C); name=name if name in THEMES else "Dark"
    C.update(THEMES[name]); THEME_NOW[0]=name; _mpl_theme(); apply_plot_colors()
    return old
def _lum(col):
    """Relative luminance (0 black ... 1 white) of a colour."""
    from matplotlib.colors import to_rgb
    try: r,g,b=to_rgb(col)
    except Exception: return 0.
    f=lambda c: c/12.92 if c<=0.04045 else ((c+0.055)/1.055)**2.4
    return 0.2126*f(r)+0.7152*f(g)+0.0722*f(b)
def text_on(bg):
    """White or near-black text, whichever reads better on `bg`."""
    return "#ffffff" if _lum(bg)<0.45 else "#0b1422"

# ── plot colours (Options → Plot colours…; saved in the settings file):
# colour maps per kind of map, the curve palette, band edges, the
# short-channel grid's two V_D curves and the materials of the structure.
CMAP_KEYS=[("phi","Potential φ","RdBu_r"),("n","Electron density (slices)","Blues"),
           ("p","Hole density (slices)","Reds"),("Ec","Conduction band E_c","plasma"),
           ("Ev","Valence band E_v","viridis"),("Efn","Electron quasi-Fermi level","Greens"),
           ("Efp","Hole quasi-Fermi level","Oranges"),("J","Current density |J| (slices)","hot"),
           ("mob","Mobility","YlOrRd"),("dop","Doping and charge (± maps)","RdBu_r"),
           ("gen","Avalanche and tunnelling","inferno"),("trap","Traps, quantum potential","magma"),
           ("R","Recombination","PuOr"),("flow","Current tab maps","viridis"),
           ("E","Electric field |E| (comparison grid)","inferno"),
           ("sce","Carrier density (grid maps)","inferno")]
CMAP_DEFAULT={k:d for k,_,d in CMAP_KEYS}
CMAPS=dict(CMAP_DEFAULT)
CMAP_CHOICES=["viridis","plasma","inferno","magma","cividis","turbo","coolwarm","RdBu_r","RdBu","bwr","seismic",
              "Spectral_r","PuOr","BrBG","PiYG","RdYlBu_r","Blues","Reds","Greens","Oranges","Purples","Greys",
              "YlOrRd","YlGnBu","hot","afmhot","gist_heat","copper","bone","jet"]
def cmap_for(key):
    """Name of the colour map chosen for a kind of map (falls back to the default)."""
    import matplotlib
    name=CMAPS.get(key) or CMAP_DEFAULT.get(key,"viridis")
    try: matplotlib.colormaps[name]; return name
    except Exception: return CMAP_DEFAULT.get(key,"viridis")
LINE_PALETTES={
    "SemiSim bright":list(TCOLS),
    "Colour-blind safe (Okabe-Ito)":["#56B4E9","#E69F00","#009E73","#F0E442","#0072B2","#D55E00","#CC79A7","#999999"],
    "Tableau 10":["#4E79A7","#F28E2B","#E15759","#76B7B2","#59A14F","#EDC948","#B07AA1","#FF9DA7","#9C755F","#BAB0AC"],
    "Classic (matplotlib)":["#1f77b4","#ff7f0e","#2ca02c","#d62728","#9467bd","#8c564b","#e377c2","#7f7f7f",
                            "#bcbd22","#17becf"],
}
THEME_LINES={"Dark":"SemiSim bright","Light":"Classic (matplotlib)"}
SCE_LINE={"lo":"#38bdf8","hi":"#f87171"}           # the short-channel grid's V_D = 0.05 V / 0.7 V curves
PLOT_USER={}                                        # the user's choices (settings key 'plot_colors')
def apply_plot_colors(user=None):
    """Put the plot colours - the user's choices over the theme's defaults -
    into what the plots read: CMAPS, TCOLS, C['Ec'...], SCE_LINE, MCOLS.
    user: the settings dict (None: keep the last one)."""
    if user is not None:
        PLOT_USER.clear(); PLOT_USER.update(copy.deepcopy(user) if isinstance(user,dict) else {})
    u=PLOT_USER; th=THEMES[THEME_NOW[0]]
    CMAPS.clear(); CMAPS.update(CMAP_DEFAULT)
    CMAPS.update({k:str(v) for k,v in (u.get("cmaps") or {}).items() if k in CMAP_DEFAULT and v})
    ln=u.get("lines")
    cols=[str(c) for c in ln] if isinstance(ln,list) and ln else LINE_PALETTES.get(ln if isinstance(ln,str) else "")
    TCOLS[:]=list(cols or LINE_PALETTES[THEME_LINES.get(THEME_NOW[0],"SemiSim bright")])
    bd=u.get("bands") or {}
    for k in ("Ec","Ev","Efn","Efp"): C[k]=str(bd.get(k) or th[k])
    sc=u.get("sce") or {}
    SCE_LINE.update(lo=str(sc.get("lo") or th["sce_lo"]),hi=str(sc.get("hi") or th["sce_hi"]))
    MCOLS.clear(); MCOLS.update(MCOLS_DEFAULT)
    for m,v in (u.get("materials") or {}).items():
        if m in MCOLS and isinstance(v,(list,tuple)) and len(v)==2: MCOLS[m]=(str(v[0]),str(v[1]))
_mpl_theme()

def _cur_unit(m):
    """(scale, unit) that puts a current of magnitude m (A) between 1 and 1000."""
    for sc,un in ((1.,"A"),(1e-3,"mA"),(1e-6,"µA"),(1e-9,"nA"),(1e-12,"pA"),(1e-15,"fA")):
        if m>=sc: return sc,un
    return (1e-15,"fA") if m>0 else (1.,"A")
def grid_axes(fig,items,hspace=0.55,wspace=0.42):
    """Axes for the visible panels of a tab: items = [(key, projection or
    None)] in display order -> {key: axes}.  Up to 3 panels share one row,
    4 make a 2 x 2 grid, 5-6 a 2 x 3 grid."""
    n=len(items)
    if n==0: return {}
    nr,nc=(1,n) if n<=3 else ((2,2) if n==4 else (2,3))
    gs=GridSpec(nr,nc,figure=fig,hspace=hspace,wspace=wspace)
    out={}
    for k,(key,proj) in enumerate(items):
        r,c=divmod(k,nc)
        out[key]=fig.add_subplot(gs[r,c],projection=proj) if proj else fig.add_subplot(gs[r,c])
    return out

def row_axes(fig,items,wspace=0.35):
    """One row of panels: items = [(key, width ratio, projection or None)]."""
    if not items: return {}
    gs=GridSpec(1,len(items),figure=fig,wspace=wspace,width_ratios=[w for _,w,_ in items])
    return {key:(fig.add_subplot(gs[k],projection=proj) if proj else fig.add_subplot(gs[k]))
            for k,(key,_,proj) in enumerate(items)}

def sax(ax,xl="",yl="",t="",log=False):
    ax.set_xlabel(xl,fontsize=8); ax.set_ylabel(yl,fontsize=8)
    ax.set_title(t,fontsize=9,fontweight="bold",pad=4); ax.grid(True,lw=0.35,ls="--")
    if log: ax.set_yscale("log")
def sax3(ax,xl="",yl="",zl="",t=""):
    try: ax.locator_params(nbins=4)
    except Exception: pass
    try:                       # a short (thin) box edge gets two ticks, not a pile of them
        from matplotlib.ticker import MaxNLocator
        asp=np.asarray(ax.get_box_aspect(),float); asp=asp/asp.max()
        for k,axis in enumerate((ax.xaxis,ax.yaxis,ax.zaxis)):
            if asp[k]<0.35: axis.set_major_locator(MaxNLocator(2))
    except Exception: pass
    ax.set_xlabel(xl,fontsize=7,color=C["sub"]); ax.set_ylabel(yl,fontsize=7,color=C["sub"])
    ax.set_zlabel(zl,fontsize=7,color=C["sub"]); ax.set_title(t,fontsize=9,fontweight="bold",color=C["text"])
    ax.tick_params(labelsize=6,colors=C["sub"]); ax.set_facecolor(C["bg"])
    ax.xaxis.pane.fill=ax.yaxis.pane.fill=ax.zaxis.pane.fill=False
def mfig(p,fs=(11,5.5)):
    """Figure + canvas + matplotlib toolbar.  The toolbar is packed FIRST at
    the bottom so a short window squeezes the plot, never the toolbar; the
    small initial size lets the layout, not the figure, decide the size."""
    fig=Figure(figsize=(5,3.5),facecolor=C["bg"])
    cv=FigureCanvasTkAgg(fig,p)
    tf=tk.Frame(p,bg=C["deep"]); tf.pack(side=tk.BOTTOM,fill=tk.X)
    try:
        tb=NavigationToolbar2Tk(cv,tf,pack_toolbar=False); tb.pack(side=tk.LEFT,fill=tk.X)
    except TypeError:
        tb=NavigationToolbar2Tk(cv,tf)
    tb.config(bg=C["deep"]); tb.update()
    cv.get_tk_widget().pack(side=tk.TOP,fill=tk.BOTH,expand=True)
    _TOOLBARS.append(tb)
    return fig,cv
_TOOLBARS=[]                   # every matplotlib toolbar (a theme switch redraws their icons)

# ══════════════════════════════════════════════════════════════
#  DATA CLASSES
# ══════════════════════════════════════════════════════════════
DEVICE_FILE_VERSION=2          # 2: doping profiles ('implants'); written only when a device has them
def check_device_json(d):
    """Check a device-file dict before anything of it is applied; raises
    ValueError naming the first bad field (a bad file must leave the editor
    untouched).  Returns a list of warnings (e.g. a newer file version)."""
    def num(v,what,lo=None,hi=None,integer=False,strict_lo=False):
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v):
            raise ValueError(f"{what}: expected a number, got {v!r}")
        if integer and int(v)!=v: raise ValueError(f"{what}: expected a whole number, got {v!r}")
        if lo is not None and (v<=lo if strict_lo else v<lo): raise ValueError(f"{what} = {v!r} is too small")
        if hi is not None and v>hi: raise ValueError(f"{what} = {v!r} is too large")
        return v
    if not isinstance(d,dict): raise ValueError("not a SemiSim 3D device file")
    warn=[]
    ver=d.get("version",1)
    if isinstance(ver,(int,float)) and ver>DEVICE_FILE_VERSION:
        warn.append(f"file version {ver} is newer than this program's {DEVICE_FILE_VERSION}: unknown fields are ignored")
    for k in ("Lx","Ly","Lz","Nx","Ny","Nz","regs","cons"):
        if k not in d: raise ValueError(f"missing field '{k}'")
    for k in ("Lx","Ly","Lz"): num(d[k],k,0.,None,strict_lo=True)
    for k in ("Nx","Ny","Nz"): num(d[k],k,2,100000,integer=True)
    for nm in ("regs","cons"):
        if not isinstance(d[nm],list): raise ValueError(f"'{nm}' must be a list")
    for i,r in enumerate(d["regs"]):
        if not isinstance(r,dict): raise ValueError(f"region {i+1}: not an object")
        w=f"region {i+1} ({r.get('label','')})"
        if r.get("mat") not in MATS: raise ValueError(f"{w}: unknown material {r.get('mat')!r}")
        for a in ("x","y","z"):
            v0=num(r.get(a+"0"),f"{w} {a}0"); v1=num(r.get(a+"1"),f"{w} {a}1")
            if not v1>v0: raise ValueError(f"{w}: {a}1 = {v1} must be larger than {a}0 = {v0}")
        if r.get("dtype") not in ("n","p","i",None,""): raise ValueError(f"{w}: doping type must be n, p or i")
        num(r.get("doping",0.),f"{w} doping",0.,1e22)
    for i,c in enumerate(d["cons"]):
        if not isinstance(c,dict): raise ValueError(f"contact {i+1}: not an object")
        w=f"contact {i+1} ({c.get('label','')})"
        num(c.get("face"),f"{w} face",0,len(Con.FNAME)-1,integer=True)
        num(c.get("bc"),f"{w} type (bc)",0,len(Con.BCNAME)-1,integer=True)
        num(c.get("V",0.),f"{w} voltage",-1e5,1e5)
    if len(d["cons"])>32: raise ValueError(f"{len(d['cons'])} contacts: the solver holds at most 32")
    if "desc" in d and not isinstance(d["desc"],str): raise ValueError("'desc' (the device's description) must be text")
    ims=d.get("implants") or []
    if not isinstance(ims,list): raise ValueError("'implants' must be a list")
    for i,im in enumerate(ims):
        if not isinstance(im,dict): raise ValueError(f"doping profile {i+1}: not an object")
        w=f"doping profile {i+1} ({im.get('label','')})"
        if im.get("dtype") not in ("n","p"): raise ValueError(f"{w}: type must be n or p")
        if im.get("face") not in Implant.FACES: raise ValueError(f"{w}: face must be one of {', '.join(Implant.FACES)}")
        if im.get("kind","gauss") not in Implant.KINDS: raise ValueError(f"{w}: kind must be gauss or erfc")
        num(im.get("peak"),f"{w} peak",0.,1e22)
        num(im.get("Lv"),f"{w} Lv",0.,1e7,strict_lo=True)
        num(im.get("Rp",0.),f"{w} Rp",0.,1e7); num(im.get("lat",0.),f"{w} lateral ratio",0.,10.)
        for a,b in (("a0","a1"),("b0","b1")):
            v0=num(im.get(a,0.),f"{w} {a}"); v1=num(im.get(b,0.),f"{w} {b}")
            if not v1>v0: raise ValueError(f"{w}: {b} = {v1} must be larger than {a} = {v0}")
    so=d.get("solver") or {}
    if "T" in so: num(so["T"],"temperature (solver T)",20.,2000.)
    if "caxis" in so and str(so["caxis"]).lower() not in CAXIS_ID:
        raise ValueError(f"solver caxis = {so['caxis']!r}: expected one of x, y, z, off")
    pw=d.get("power")
    if pw is not None:                       # power-device settings (v0.2.2)
        if not isinstance(pw,dict): raise ValueError("'power' must be an object")
        for k,what,hi in (("area","active area (mm²)",1e5),("rsp","series resistance outside (mΩ·cm²)",1e6),
                          ("rpkg","package resistance (mΩ)",1e6)):
            if k in pw: num(pw[k],what,0.,hi)
    tr=d.get("transient")
    if tr is not None:                       # time-domain settings (v0.2.7)
        if not isinstance(tr,dict): raise ValueError("'transient' must be an object")
        w=tr.get("wave") or {}; c=tr.get("circ") or {}
        if not isinstance(w,dict) or not isinstance(c,dict): raise ValueError("transient: 'wave' and 'circ' must be objects")
        if w.get("kind","sine") not in [a for a,_ in TR_WAVES]: raise ValueError(f"transient: unknown waveform {w.get('kind')!r}")
        if c.get("kind","RL") not in [a for a,_ in TR_CIRCUITS]: raise ValueError(f"transient: unknown circuit {c.get('kind')!r}")
        for k in ("v0","v1"):
            if k in w: num(w[k],f"transient {k}",-1e6,1e6)
        for k in ("f","duty","tr","tf","td","tw"):
            if k in w: num(w[k],f"transient {k}",0.,1e12)
        for k in ("R","L","C","Rp"):
            if k in c: num(c[k],f"transient {k}",0.,1e12)
        st=tr.get("steady")
        if st is not None:
            if not isinstance(st,dict): raise ValueError("transient: 'steady' must be an object")
            if "tol" in st: num(st["tol"],"transient steady tol",1e-7,0.5)
            if "max" in st: num(st["max"],"transient steady max (cycles)",3,1e5)
            if "out" in st: num(st["out"],"transient steady out (cycles)",1,1000)
        for k in ("periods","t_end","dtmax"):
            if k in tr: num(tr[k],f"transient {k}",0.,1e6)
        if "rtol" in tr: num(tr["rtol"],"transient rtol",1e-7,0.5)
        for pt in (w.get("pts") or []):
            if not (isinstance(pt,(list,tuple)) and len(pt)==2): raise ValueError("transient pts: [t, value] pairs")
            num(pt[0],"transient pts t",0.,1e6); num(pt[1],"transient pts value",-1e6,1e6)
    if d.get("run","sweep") not in ("sweep","transient"): raise ValueError(f"run = {d.get('run')!r}: sweep or transient")
    ms=(d.get("mesh") or {}).get("type","rect")
    if ms not in ("rect","tri"): raise ValueError(f"unknown mesh type {ms!r} (rect or tri)")
    return warn

class Reg:
    """Region: a box (nm), optionally cut to a cross-section outline (shape,
    semimesh.Shape: the region is its box intersected with the outline, or
    its box minus the outline for a hole shape).  Later regions override."""
    def __init__(self,mat,x0,y0,z0,x1,y1,z1,dtype,doping,label="",shape=None):
        self.mat=mat; self.x0=x0;self.y0=y0;self.z0=z0
        self.x1=x1;self.y1=y1;self.z1=z1; self.dtype=dtype
        self.doping=doping; self.label=label or f"{mat} {dtype} {doping:.0e}"
        self.shape=SM.Shape.from_dict(shape) if shape is not None else None
class Con:
    FNAME=["X-Min","X-Max","Y-Min","Y-Max","Z-Min","Z-Max","Box"]
    BCNAME=["Ohmic","Schottky","Gate"]
    # Axis labels: for each face, what do i% and j% correspond to? (Box: i→X j→Y k→Z)
    FAXES={0:("Y","Z"),1:("Y","Z"),2:("X","Z"),3:("X","Z"),4:("X","Y"),5:("X","Y"),6:("X","Y")}
    def __init__(self,face,i0p,i1p,j0p,j1p,bc,V=0.,pm=4.05,label="",
                 tox=10.,nox=0.,k0p=0.,k1p=1.,net="",stack=None,shape=None,metal=""):
        self.face=face; self.i0p=i0p;self.i1p=i1p;self.j0p=j0p;self.j1p=j1p
        # contact metal (METALS key; "" = ideal ohmic / Schottky with phi_m = pm)
        self.metal=metal if metal in METALS else ""
        self.k0p=k0p; self.k1p=k1p
        # Box contacts only: cross-section outline (semimesh.Shape) cutting the
        # box - e.g. a gate electrode = box minus the outline of its gate stack
        self.shape=SM.Shape.from_dict(shape) if (shape is not None and face==6) else None
        self.bc=bc; self.V=V; self.pm=pm
        self.tox=tox      # gate oxide thickness, nm (EOT, SiO2 permittivity)
        self.nox=nox      # fixed oxide charge at the interface, q/cm^2
        # gate stack of a face gate, semiconductor side first: [(material, nm)];
        # None/empty = a single SiO2 layer of thickness tox.  With a stack the
        # gate capacitance uses its EOT and tunnelling sees every layer.
        self.stack=[(str(m),float(t)) for m,t in stack] if stack else None
        self.label=label or f"{Con.FNAME[face]} {Con.BCNAME[bc]} {V:.1f}V"
        # net: contacts sharing a net name are one electrical node (wired
        # together outside the simulated cell) - they always carry the same
        # voltage, are swept together and their currents add up
        self.net=net or ""
    def to_idx(self,Nx,Ny,Nz,xs=None,ys=None,zs=None):
        """Fraction coords (0..1) -> inclusive node ranges (i0,i1,j0,j1).
        Pass the actual node coordinates (xs,ys,zs) whenever a grid exists:
        the contact is then placed by PHYSICAL position with the same half-open
        rule as regions (see span_idx). Without coordinates a uniform mesh is
        assumed - only acceptable for display before meshing."""
        if xs is not None and ys is not None and zs is not None:
            ax={0:(ys,zs),1:(ys,zs),2:(xs,zs),3:(xs,zs),4:(xs,ys),5:(xs,ys),6:(xs,ys)}[self.face]
            c1=np.asarray(ax[0]); c2=np.asarray(ax[1])
            i0,i1=span_idx(c1, c1[0]+self.i0p*(c1[-1]-c1[0]), c1[0]+self.i1p*(c1[-1]-c1[0]))
            j0,j1=span_idx(c2, c2[0]+self.j0p*(c2[-1]-c2[0]), c2[0]+self.j1p*(c2[-1]-c2[0]))
            return i0,i1,j0,j1
        if self.face in(0,1):   fs1=max(Ny-1,1); fs2=max(Nz-1,1)
        elif self.face in(2,3): fs1=max(Nx-1,1); fs2=max(Nz-1,1)
        else:                   fs1=max(Nx-1,1); fs2=max(Ny-1,1)
        i0=int(round(self.i0p*fs1)); i1=int(round(self.i1p*fs1))
        j0=int(round(self.j0p*fs2)); j1=int(round(self.j1p*fs2))
        i0=max(0,min(i0,fs1)); i1=max(i0,min(i1,fs1))
        j0=max(0,min(j0,fs2)); j1=max(j0,min(j1,fs2))
        return i0,i1,j0,j1
    def to_idx6(self,xs,ys,zs):
        """(i0,i1,j0,j1,k0,k1) for the C core; k-range only used by Box."""
        i0,i1,j0,j1=self.to_idx(len(xs),len(ys),len(zs),xs,ys,zs)
        if self.face!=6: return i0,i1,j0,j1,0,0
        c=np.asarray(zs)
        k0,k1=span_idx(c, c[0]+self.k0p*(c[-1]-c[0]), c[0]+self.k1p*(c[-1]-c[0]))
        return i0,i1,j0,j1,k0,k1
    def layers(self):
        """Gate stack actually used: [(material, nm)], semiconductor side first."""
        return list(self.stack) if self.stack else [("SiO2",float(self.tox))]
    def eot(self):
        """Equivalent oxide thickness (nm) of the gate stack."""
        if not self.stack: return float(self.tox)
        return sum(t*3.9/EPS_R.get(m,3.9) for m,t in self.stack)
    @staticmethod
    def stack_str(stack):
        return ", ".join(f"{m} {t:g}" for m,t in stack) if stack else ""
    @staticmethod
    def parse_stack(txt):
        """'SiO2 0.5, HfO2 2.8' (nm, semiconductor side first) -> [(mat, nm)] or None."""
        txt=(txt or "").strip()
        if not txt: return None
        out=[]
        for part in txt.replace(";",",").split(","):
            w=part.replace(":"," ").replace("="," ").split()
            if not w: continue
            if len(w)!=2 or w[0] not in INSULATORS: raise ValueError(f"bad layer '{part.strip()}'")
            t=float(w[1])
            if not t>0: raise ValueError(f"thickness must be > 0 in '{part.strip()}'")
            out.append((w[0],t))
        if len(out)>6: raise ValueError("at most 6 layers")
        return out or None
    def axes_hint(self):
        """Return string showing what i%/j% axes mean for this face."""
        a=Con.FAXES[self.face]
        return f"i→{a[0]} j→{a[1]}" + (" k→Z" if self.face==6 else "")

def con_full(face,bc,V,lbl="",pm=4.05,tox=10.,nox=0.,net="",stack=None,metal=""):
    return Con(face,0.,1.,0.,1.,bc,V,pm,lbl,tox,nox,net=net,stack=stack,metal=metal)
def con_part(face,i0p,i1p,j0p,j1p,bc,V,lbl="",pm=4.05,tox=10.,nox=0.,net="",stack=None,metal=""):
    return Con(face,i0p,i1p,j0p,j1p,bc,V,pm,lbl,tox,nox,net=net,stack=stack,metal=metal)
def con_box(x0,y0,z0,x1,y1,z1,L,bc,V,lbl="",pm=4.05,net="",shape=None,metal=""):
    """Buried electrode occupying the box (nm) in a domain of size L=(Lx,Ly,Lz).
    A Gate box is a metal/poly electrode (e.g. inside an oxide-lined trench);
    an Ohmic box on semiconductor is a buried contact.  shape: optional
    cross-section outline cutting the box (see Reg)."""
    Lx,Ly,Lz=L
    return Con(6,x0/Lx,x1/Lx,y0/Ly,y1/Ly,bc,V,pm,lbl,10.,0.,z0/Lz,z1/Lz,net=net,shape=shape,metal=metal)

def obj_dict(o):
    """vars() of a Reg/Con/Sheet, JSON-ready (shapes as dicts)."""
    d=dict(vars(o))
    if d.get("shape") is not None: d["shape"]=d["shape"].to_dict()
    return d

class Sheet:
    """Fixed interface sheet charge sigma (q/cm^2, signed) on the plane
    <axis> = pos (nm), limited to the ranges a0..a1, b0..b1 (nm) of the two
    other axes taken in x,y,z order. Represents e.g. the AlGaN/GaN
    polarisation charge that induces the 2DEG."""
    def __init__(self,axis,pos,a0,a1,b0,b1,sigma,label=""):
        self.axis=axis; self.pos=pos; self.a0=a0; self.a1=a1; self.b0=b0; self.b1=b1
        self.sigma=sigma; self.label=label or f"sheet {sigma:+.2e} q/cm2 @{axis}={pos:.0f}nm"

class Implant:
    """Graded doping profile ADDED to the regions' doping - an implant or a
    diffusion through a mask window on one face of the domain (semiconductor
    nodes only; it does not own nodes or change their material).
      dtype   'n' (donors) or 'p' (acceptors)
      peak    peak concentration (cm^-3)
      face    the face it enters through: y0 (the top, y = 0), y1, x0, x1, z0, z1
      a0..a1, b0..b1   the mask window on that face (nm): ranges along the
              face's two in-plane axes in x,y,z order (y0/y1: x, then z); a
              window edge on or beyond the domain boundary is no edge
      kind    'gauss': N = peak exp(-((d - Rp)/Lv)^2)  (implant: projected range
                       Rp, straggle Lv; d = depth below the face)
              'erfc':  N = peak erfc(d/Lv)            (diffusion from the surface)
      Lv      vertical length (nm); Rp depth of the Gaussian's peak (nm)
      lat     lateral spread under a mask edge as a fraction r of Lv: the
              profile is multiplied by 1/2 [erf((s-a)/(r Lv)) + erf((b-s)/(r Lv))]
              across a window [a, b] (the exact lateral diffusion through a
              slit); 0 = a sharp mask (SiC implants: no diffusion)"""
    FACES=("y0","y1","x0","x1","z0","z1")
    KINDS=("gauss","erfc")
    def __init__(self,dtype="p",peak=1e17,face="y0",a0=0.,a1=1e9,b0=0.,b1=1e9,kind="gauss",
                 Lv=100.,Rp=0.,lat=0.8,label=""):
        self.dtype="n" if dtype=="n" else "p"; self.peak=float(peak)
        self.face=face if face in Implant.FACES else "y0"
        self.a0=float(a0); self.a1=float(a1); self.b0=float(b0); self.b1=float(b1)
        self.kind=kind if kind in Implant.KINDS else "gauss"
        self.Lv=float(Lv); self.Rp=float(Rp); self.lat=float(lat)
        self.label=label or f"{self.dtype} {self.kind} {self.peak:.0e} @{self.face}"
    def axes(self):
        """(normal axis, first in-plane axis, second in-plane axis) as 0..2."""
        q="xyz".index(self.face[0]); o=[a for a in range(3) if a!=q]
        return q,o[0],o[1]
    def depth(self,P,L3):
        q=self.axes()[0]
        return P[:,q] if self.face[1]=="0" else L3[q]-P[:,q]
    def conc(self,P,L3):
        """Concentration (cm^-3) at the points P (n x 3, nm) of a domain L3 (nm)."""
        P=np.asarray(P,float).reshape(-1,3); q,ia,ib=self.axes()
        d=self.depth(P,L3); Lv=max(self.Lv,1e-6)
        if self.kind=="erfc": v=self.peak*_ufunc(math.erfc,np.maximum(d,0.)/Lv)
        else: v=self.peak*np.exp(-((d-self.Rp)/Lv)**2)
        w=max(self.lat*Lv,1e-9)
        for ax,lo,hi in ((ia,self.a0,self.a1),(ib,self.b0,self.b1)):
            if lo<=0. and hi>=L3[ax]: continue                   # no edge in the domain
            s_=P[:,ax]
            fl=_ufunc(math.erf,(s_-lo)/w) if lo>0. else 1.
            fh=_ufunc(math.erf,(hi-s_)/w) if hi<L3[ax] else 1.
            v=v*0.5*(fl+fh)
        return v
    def window(self,L3):
        """The mask window clipped to the domain: ((a0, a1), (b0, b1)) nm."""
        q,ia,ib=self.axes()
        return ((max(self.a0,0.),min(self.a1,L3[ia])),(max(self.b0,0.),min(self.b1,L3[ib])))
    def dose(self):
        """Implanted dose per area (cm^-2) of the vertical profile (wide window)."""
        Lc=self.Lv*1e-7
        if self.kind=="erfc": return self.peak*Lc/math.sqrt(math.pi)
        return self.peak*Lc*0.5*math.sqrt(math.pi)*(1.+math.erf(self.Rp/max(self.Lv,1e-6)))

def _ufunc(f,x):
    """A scalar math function over an array, evaluated once per distinct value
    (mesh coordinates repeat: a tensor mesh has only Nx distinct x values)."""
    x=np.asarray(x,float)
    u,inv=np.unique(x,return_inverse=True)
    return np.array([f(v) for v in u])[inv].reshape(x.shape)

def implant_conc(implants, P, L3):
    """(donors, acceptors) of the implants at points P (n x 3, nm), cm^-3."""
    P=np.asarray(P,float).reshape(-1,3); nd=np.zeros(len(P)); na=np.zeros(len(P))
    for im in implants or []:
        if not (im.peak>0.): continue
        if im.dtype=="n": nd+=im.conc(P,L3)
        else: na+=im.conc(P,L3)
    return nd,na

def _region_net(regs, P):
    """Net doping (cm^-3, n > 0) of the regions at points P (n x 3, nm) - the
    last region holding a point wins (boxes and outlines) - and a mask of the
    points in a semiconductor."""
    P=np.asarray(P,float).reshape(-1,3); net=np.zeros(len(P)); semi=np.zeros(len(P),bool)
    for r in regs:
        m=((P[:,0]>=r.x0)&(P[:,0]<=r.x1)&(P[:,1]>=r.y0)&(P[:,1]<=r.y1)&(P[:,2]>=r.z0)&(P[:,2]<=r.z1))
        if getattr(r,"shape",None) is not None and m.any():
            m&=SM._shape_mask(r.shape,P[:,0],P[:,1],P[:,2],1e-6)
        if not m.any(): continue
        ins=r.mat in INSULATORS
        val=0. if (ins or r.doping<=1e11) else (r.doping if r.dtype=="n" else -r.doping)
        net[m]=val; semi[m]=not ins
    return net,semi

def implant_lines(t):
    """Mesh lines (nm, per axis x, y, z) where the implants' net doping changes
    sign against the regions: along each profile's normal through the middle
    of its window, and across each mask edge just under the face (where a
    DMOS channel runs) and at the Gaussian's peak depth - so the graded mesh
    resolves the junctions the profiles make."""
    out=([],[],[])
    ims=[im for im in (t.get("implants") or []) if im.peak>0.]
    if not ims: return out
    L3=(t["Lx"],t["Ly"],t["Lz"]); regs=t["regs"]
    def net(P):
        P=np.asarray(P,float).reshape(-1,3)
        n0,semi=_region_net(regs,P); nd,na=implant_conc(ims,P,L3)
        v=n0+nd-na; v[~semi]=np.nan
        return v
    def roots(axis, P0, n=1601):
        """Sign changes of the net doping along the line through P0 parallel to axis."""
        s_=np.linspace(0.,L3[axis],n); P=np.repeat(np.asarray(P0,float)[None,:],n,0); P[:,axis]=s_
        v=net(P); found=[]
        for k in range(n-1):
            a,b=v[k],v[k+1]
            if not (np.isfinite(a) and np.isfinite(b)) or a==0. or b==0. or (a>0.)==(b>0.): continue
            lo,hi,fa=s_[k],s_[k+1],a
            for _ in range(48):
                mid=0.5*(lo+hi); Q=np.asarray(P0,float).copy(); Q[axis]=mid; fm=net(Q)[0]
                if not np.isfinite(fm): break
                if (fm>0.)==(fa>0.): lo,fa=mid,fm
                else: hi=mid
            found.append(0.5*(lo+hi))
        return found
    for im in ims:
        q,ia,ib=im.axes(); (a0,a1),(b0,b1)=im.window(L3)
        c=[0.,0.,0.]; c[ia]=0.5*(a0+a1); c[ib]=0.5*(b0+b1)
        out[q].extend(roots(q,c))
        for depth in {0.5,im.Rp} if im.kind=="gauss" and im.Rp>1. else {0.5}:
            dpos=depth if im.face[1]=="0" else L3[q]-depth
            for ax,(lo,hi) in ((ia,(im.a0,im.a1)),(ib,(im.b0,im.b1))):
                if lo<=0. and hi>=L3[ax]: continue
                P0=list(c); P0[q]=dpos
                out[ax].extend(roots(ax,P0))
    return tuple(sorted(set(round(v,6) for v in o)) for o in out)

# Each template returns a dict with:
#   Lx,Ly,Lz, Nx,Ny,Nz, regs, cons, ivc, ivS, ivE, ivN, desc
#   dense_x, dense_y, dense_z: lists of nm positions for grid refinement

def T_pn():
    Lx,Ly,Lz=400.,200.,200.; Nx,Ny,Nz=36,20,6
    # junction at x=200nm, contacts at x=0 and x=400
    regs=[Reg("Si",0,0,0,200,200,200,"p",1e17,"p-Si anode"),
          Reg("Si",200,0,0,400,200,200,"n",1e17,"n-Si cathode")]
    cons=[con_full(0,0,0.6,"Anode"),con_full(1,0,0.,"Cathode")]       # forward biased: current flows
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=0,ivS=-0.8,ivE=0.8,ivN=33,
                dense_x=[200.],dense_y=[],dense_z=[],
                desc="Si p-n diode at 0.6 V forward — junction dense at x=200nm")

def T_pin():
    Lx,Ly,Lz=600.,200.,200.; Nx,Ny,Nz=42,20,6
    regs=[Reg("Si",0,0,0,100,200,200,"p",2e18,"p+ emitter"),
          Reg("Si",100,0,0,500,200,200,"n",1e14,"i-region"),
          Reg("Si",500,0,0,600,200,200,"n",2e18,"n+ collector")]
    cons=[con_full(0,0,0.,"Anode"),con_full(1,0,0.,"Cathode")]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=0,ivS=-1.,ivE=1.,ivN=41,
                dense_x=[100.,500.],dense_y=[],dense_z=[],
                desc="Si PIN diode — dense at both p+/i and i/n+ junctions")

def T_schottky():
    Lx,Ly,Lz=500.,200.,200.; Nx,Ny,Nz=38,20,6
    regs=[Reg("Si",0,0,0,500,200,200,"n",1e16,"n-Si"),
          Reg("Si",450,0,0,500,200,200,"n",1e18,"n+ ohmic back")]
    cons=[con_full(0,1,0.,"Schottky Metal (W)",4.72,metal="W"),con_full(1,0,0.,"Ohmic Back")]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=0,ivS=-1.5,ivE=0.7,ivN=45,
                dense_x=[0.,450.],dense_y=[],dense_z=[],
                desc="W/n-Si Schottky diode (phi_B 0.67 eV) — dense near metal interface")

def _bjt(pol):
    """Vertical bipolar transistor cross-section (y = depth, top surface y=0):
       n+ emitter (top-left) | p+ extrinsic base under the base contact
       (top-right) | p base | n collector | n+ buried layer, collector contact
       at the bottom. The base contact sits on a p+ region beside the emitter,
       as in a planar process, so injected electrons cross the INTRINSIC base
       vertically instead of recombining at the base metal."""
    Lx,Ly,Lz=2000.,1600.,200.; Nx,Ny,Nz=52,70,4
    e,b = ("n","p") if pol=="npn" else ("p","n")
    s_=1. if pol=="npn" else -1.
    regs=[Reg("Si",0,0,0,Lx,Ly,Lz,        e,1e16,f"{e} collector"),
          Reg("Si",0,1300,0,Lx,Ly,Lz,     e,1e19,f"{e}+ buried layer"),
          Reg("Si",0,0,0,Lx,450,Lz,       b,1e17,f"{b} base (0.25um)"),
          Reg("Si",0,0,0,900,200,Lz,      e,2e19,f"{e}+ emitter"),
          Reg("Si",1400,0,0,Lx,200,Lz,    b,1e19,f"{b}+ extrinsic base")]
    cons=[con_part(2,0.,900/Lx,0.,1.,0,0.0,"Emitter"),
          con_part(2,1400/Lx,1.,0.,1.,0,0.7*s_,"Base"),
          con_full(3,0,2.0*s_,"Collector")]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=1,ivS=0.35*s_,ivE=0.80*s_,ivN=19,ivout="Collector",
                dense_x=[900.,1400.],dense_y=[200.,450.,1300.],dense_z=[],
                desc=f"{pol.upper()} BJT - vertical, p+ extrinsic base; sweep V_BE (Gummel plot of all terminals)")
def T_npn(): return _bjt("npn")
def T_pnp(): return _bjt("pnp")

def T_nmos():
    """Planar n-MOSFET (y = depth, top surface y = 0 like every template).
       n+ source/drain 100 nm deep at the surface, n+ poly gate (phi_m 4.1 eV)
       over 7 nm SiO2 between them (L = 320 nm), p-body 3e17 with the bulk
       contact at the bottom.  V_th ~ 0.6 V (0.57 V classical + ~25 mV from
       quantum confinement).  Surface (Lombardi) mobility lowers the on-current
       by ~30 % against bulk mobility; gate tunnelling through 7 nm is
       negligible.  Default V_G = V_D = 1.5 V; the sweep is the output curve
       I_D(V_D) (set sweep = Gate for I_D(V_G))."""
    Lx,Ly,Lz=500.,300.,200.; Nx,Ny,Nz=42,30,6
    regs=[Reg("Si",0,0,0,500,300,200,"p",3e17,"p-body bulk"),
          Reg("Si",0,0,0,90,100,200,"n",1e20,"n+ source"),     # top-left
          Reg("Si",410,0,0,500,100,200,"n",1e20,"n+ drain")]   # top-right
    # Source, gate and drain on the top face (face 2 = Y-Min):
    cons=[con_part(2,0.,0.18,0.,1.,0,0.,"Source"),       # over n+ source
          con_part(2,0.82,1.,0.,1.,0,1.5,"Drain"),       # over n+ drain
          con_part(2,0.18,0.82,0.,1.,2,1.5,"Gate",4.1,tox=7.),  # n+ poly, 7 nm oxide
          con_full(3,0,0.,"Bulk")]                        # bottom
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=1,ivS=0.,ivE=3.,ivN=31,wl=200./320.,models=255,
                dense_x=[90.,410.],dense_y=[0.,100.],dense_z=[],
                desc="N-MOSFET - 7nm oxide gate, Vth~0.5V; source/gate/drain on top, bulk at bottom")

def T_pmos():
    """Planar p-MOSFET: complementary to the NMOS template (p+ poly gate,
    phi_m 5.2 eV, n-well 3e17, V_th ~ -0.52 V).  Holes lose about half of
    their bulk mobility to the surface (Lombardi), so the PMOS delivers
    ~45 % of the NMOS current at the same |V|."""
    Lx,Ly,Lz=500.,300.,200.; Nx,Ny,Nz=42,30,6
    regs=[Reg("Si",0,0,0,500,300,200,"n",3e17,"n-well bulk"),
          Reg("Si",0,0,0,90,100,200,"p",1e20,"p+ source"),
          Reg("Si",410,0,0,500,100,200,"p",1e20,"p+ drain")]
    cons=[con_part(2,0.,0.18,0.,1.,0,0.,"Source"),
          con_part(2,0.82,1.,0.,1.,0,-1.5,"Drain"),
          con_part(2,0.18,0.82,0.,1.,2,-1.5,"Gate",5.2,tox=7.),  # p+ poly
          con_full(3,0,0.,"N-well")]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=1,ivS=-3.,ivE=0.,ivN=31,wl=200./320.,models=255,
                dense_x=[90.,410.],dense_y=[0.,100.],dense_z=[],
                desc="P-MOSFET - 7nm oxide, p+ poly gate; source/gate/drain on top, n-well at bottom")

def T_vdmos():
    """Vertical Double-diffused MOSFET (VDMOS) — power switch
    Truly VERTICAL device with proper JFET window between p-body cells.

    Block stacking — KEY: p-body has a GAP in the middle so n- drift
    extends up to the surface there (the "JFET window"). Current path:
    n+ source → lateral channel under gate → JFET window → drift → drain.

      Layer 1: n- drift everywhere (background)
      Layer 2,3: p-body LEFT and RIGHT cells (with JFET gap in middle)
      Layer 4: n+ substrate at bottom (drain)
      Layer 5,6: n+ source islands at top (carve into p-body)
      Layer 7,8: p+ body tap (carve into p-body, next to source)

    Cross-section (X horizontal, Y is depth, top at y=0):

       y=0  ┌[n+src]─[p+tap]─┤ JFET ├─[p+tap]─[n+src]┐  ← top
            │  p-body     ←gate→     ←gate→  p-body  │
            │             │ DRIFT │              │   │
            │~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~│
            │       n- drift bulk (long for high BV) │
            ├────────────────────────────────────────┤
       y=Ly │      n+ substrate                      │  ← bottom (drain)
            └────────────────────────────────────────┘
    """
    Lx,Ly,Lz=4000.,12000.,400.; Nx,Ny,Nz=44,72,4
    body_dep = 1000.   # p-body cell depth
    src_dep  = 200.    # n+ source / p+ tap depth
    sub_top  = 11000.
    src_w    = 800.    # n+ source island width (from outer edge inward)
    tap_w    = 300.    # p+ body tap width (next to source)
    body_w   = src_w + tap_w + 200.   # p-body cell extends slightly past tap
    # JFET window centered: x in [Lx/2 - jw/2, Lx/2 + jw/2]
    jfet_hw  = 600.    # JFET window half-width

    bx0_L = 0.;        bx1_L = Lx/2. - jfet_hw   # left p-body block
    bx0_R = Lx/2. + jfet_hw; bx1_R = Lx          # right p-body block

    regs=[
        # Layer 1: background — n- drift
        Reg("Si",0,0,0,Lx,Ly,Lz, "n",5e15, "n- drift"),
        # Layer 2: p-body LEFT (with JFET gap on right side)
        Reg("Si",bx0_L,0,0,bx1_L,body_dep,Lz, "p",2e17, "p-body L"),
        # Layer 3: p-body RIGHT
        Reg("Si",bx0_R,0,0,bx1_R,body_dep,Lz, "p",2e17, "p-body R"),
        # Layer 4: n+ substrate at bottom
        Reg("Si",0,sub_top,0,Lx,Ly,Lz, "n",5e19, "n+ substrate"),
        # Layer 5,6: p+ body tap at the outer edge of each cell (shorted to source)
        Reg("Si",0,0,0,tap_w,src_dep,Lz, "p",1e19, "p+ tap L"),
        Reg("Si",Lx-tap_w,0,0,Lx,src_dep,Lz, "p",1e19, "p+ tap R"),
        # Layer 7,8: n+ source next to the channel (tap | source | channel)
        Reg("Si",tap_w,0,0,tap_w+src_w,src_dep,Lz, "n",1e20, "n+ source L"),
        Reg("Si",Lx-tap_w-src_w,0,0,Lx-tap_w,src_dep,Lz, "n",1e20, "n+ source R"),
    ]
    # Source contact spans p+ tap + n+ source on each side
    src_frac = (src_w + tap_w) / Lx
    # Gate: overlaps the source edge by 200 nm, covers the channel (source edge
    # to p-body edge) and extends 200 nm over the JFET window (accumulation)
    gate_L_x0 = tap_w + src_w - 200.
    gate_L_x1 = Lx/2. - jfet_hw + 200.
    gate_R_x0 = Lx/2. + jfet_hw - 200.
    gate_R_x1 = Lx - tap_w - src_w + 200.
    cons=[
        con_part(2, 0., src_frac,                       0.,1., 0, 0., "Source-L"),
        con_part(2, 1.-src_frac, 1.,                    0.,1., 0, 0., "Source-R"),
        con_part(2, gate_L_x0/Lx, gate_L_x1/Lx,         0.,1., 2, 10., "Gate-L", 4.1, tox=50.),
        con_part(2, gate_R_x0/Lx, gate_R_x1/Lx,         0.,1., 2, 10., "Gate-R", 4.1, tox=50.),
        con_full(3, 0, 5., "Drain"),
    ]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=4,ivS=0.,ivE=20.,ivN=21,
                dense_x=[tap_w, tap_w+src_w, bx1_L, bx0_R, Lx-tap_w-src_w, Lx-tap_w],
                dense_y=[0., src_dep, body_dep, sub_top],
                dense_z=[],
                desc="VDMOS - vertical; tap|source|channel, 50nm gate oxide, JFET window")

def T_ldmos():
    """Lateral Double-diffused MOSFET (LDMOS) — RF & audio power amplifier
    LATERAL device: source/gate/drain all on top, but with extended n- drift
    region between gate and drain to support high V_DS.

    Block stacking:
      Layer 1: p- substrate (background)
      Layer 2: n- drift extended drain region (CARVES top half)
      Layer 3: p-body (CARVES at source side, must overlap drift edge)
      Layer 4: n+ source island
      Layer 5: n+ drain
      Layer 6: p+ body tap (under source, shorted to source metal)

    Cross-section:
       y=0   ┌──[src][bodytap]─[gate]──[ n- drift ]──[drain]┐ ← top
             │  n+    p+      |gateox|                  n+   │
             │       p-body                                  │ ← p-body wraps source
             │       p- substrate (long bulk)                │
             └───────────────────────────────────────────────┘ ← bottom (substrate tap)
    """
    Lx,Ly,Lz=2400.,800.,300.; Nx,Ny,Nz=44,30,4
    src_w   = 250.   # source island width
    tap_w0,tap_w1 = 250., 500.  # body tap x range
    body_w  = 800.   # p-body extent in x (covers source/tap/channel)
    drift_x = 700.   # n-drift starts here (must overlap p-body for proper junction)
    drain_w = 200.   # n+ drain width
    surf_d  = 200.   # depth of surface S/D regions
    drift_d = 250.   # drift depth
    body_d  = 350.   # p-body depth

    regs=[
        # Layer 1: p- substrate (background)
        Reg("Si",0,0,0,Lx,Ly,Lz, "p",1e16, "p- substrate"),
        # Layer 2: n- drift in top region from drift_x to drain
        Reg("Si",drift_x,0,0,Lx,drift_d,Lz, "n",2e16, "n- drift (ext drain)"),
        # Layer 3: p-body (CARVES drift in source-side overlap region)
        Reg("Si",0,0,0,body_w,body_d,Lz, "p",5e17, "p-body"),
        # Layer 4: p+ body tap at the outer edge
        Reg("Si",0,0,0,src_w,surf_d,Lz, "p",1e19, "p+ body tap"),
        # Layer 5: n+ source next to the channel (tap | source | channel)
        Reg("Si",tap_w0,0,0,tap_w1,surf_d,Lz, "n",5e19, "n+ source"),
        # Layer 6: n+ drain at far right
        Reg("Si",Lx-drain_w,0,0,Lx,surf_d,Lz, "n",5e19, "n+ drain"),
    ]
    cons=[
        # Source metal shorts n+ source and p+ body tap (one wide contact)
        con_part(2, 0., tap_w1/Lx,                  0.,1.,0,0.,    "Source"),
        # Gate: overlaps the source edge, covers the channel, extends over the drift
        con_part(2, (tap_w1-100.)/Lx, (body_w+100.)/Lx, 0.,1.,2,5.,  "Gate", 4.1, tox=25.),
        # Drain: top, far right
        con_part(2, (Lx-drain_w)/Lx, 1.,            0.,1.,0,15.,   "Drain"),
        # Substrate body contact at bottom (often grounded for RF LDMOS)
        con_full(3, 0, 0., "Substrate"),
    ]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=2,ivS=0.,ivE=20.,ivN=21,bv_thr=0.05,
                dense_x=[src_w,tap_w1,body_w,Lx-drain_w],
                dense_y=[surf_d,body_d,drift_d],
                dense_z=[],
                desc="LDMOS — lateral power FET with extended n- drift, ~20V class")

def T_igbt():
    """Planar field-stop IGBT, 600 V class (one 6 um cell: two half gates).
    MOS gate over a p-body/n- drift/n field-stop/p+ collector stack: channel
    electrons flow down the n- drift and forward-bias the p+ collector
    junction, which injects holes -> the drift is flooded with an e-h plasma
    (conductivity modulation), which is why an IGBT beats a MOSFET of the same
    rating in on-state voltage.
      n- drift 1e14 cm^-3 x 30 um + 2 um n field stop (1e16): trapezoidal
      field, BV_ideal ~ E_c W - qNW^2/2eps ~ 680 V.
      JFET window 2 um with an n JFET implant (1e16): without it the lightly
      doped drift between the p-bodies is pinched off by their built-in
      depletion and the channel current has nowhere to go.
    Default bias is the on-state (V_GE = 15 V, V_CE = 2 V); the sweep is the
    on-state output curve with the ~0.7 V collector-junction knee.  For the
    blocking state set Gate = 0 V and sweep the Collector up to ~600 V."""
    Lx,Ly,Lz=6000.,34000.,400.; Nx,Ny,Nz=48,90,4
    body_dep, src_dep, jfet_dep = 1500., 250., 2000.
    fs_top, coll_top = 31000., 33000.
    src_w, tap_w, jfet_hw = 800., 300., 1000.
    bx1_L = Lx/2. - jfet_hw; bx0_R = Lx/2. + jfet_hw
    regs=[
        Reg("Si",0,0,0,Lx,Ly,Lz, "n",1e14, "n- drift (600V)"),
        Reg("Si",bx1_L-500,0,0,bx0_R+500,jfet_dep,Lz, "n",1e16, "n JFET implant"),
        Reg("Si",0,0,0,bx1_L,body_dep,Lz, "p",2e17, "p-body L"),
        Reg("Si",bx0_R,0,0,Lx,body_dep,Lz, "p",2e17, "p-body R"),
        Reg("Si",0,fs_top,0,Lx,coll_top,Lz, "n",1e16, "n field stop"),
        Reg("Si",0,coll_top,0,Lx,Ly,Lz, "p",1e18, "p+ collector"),
        Reg("Si",0,0,0,tap_w,src_dep,Lz, "p",1e19, "p+ tap L"),
        Reg("Si",Lx-tap_w,0,0,Lx,src_dep,Lz, "p",1e19, "p+ tap R"),
        Reg("Si",tap_w,0,0,tap_w+src_w,src_dep,Lz, "n",1e20, "n+ emitter L"),
        Reg("Si",Lx-tap_w-src_w,0,0,Lx-tap_w,src_dep,Lz, "n",1e20, "n+ emitter R"),
    ]
    sf=(src_w+tap_w)/Lx
    cons=[
        con_part(2, 0., sf,                                  0.,1., 0, 0., "Emitter-L"),
        con_part(2, 1.-sf, 1.,                               0.,1., 0, 0., "Emitter-R"),
        con_part(2, (tap_w+src_w-100)/Lx, (bx1_L+200)/Lx,     0.,1., 2, 15., "Gate-L", 4.1, tox=100.),
        con_part(2, (bx0_R-200)/Lx, (Lx-tap_w-src_w+100)/Lx, 0.,1., 2, 15., "Gate-R", 4.1, tox=100.),
        con_full(3, 0, 2., "Collector"),
    ]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=4,ivS=0.,ivE=5.,ivN=26,
                dense_x=[tap_w, tap_w+src_w, bx1_L, bx0_R, Lx-tap_w-src_w, Lx-tap_w],
                dense_y=[0., src_dep, body_dep, jfet_dep, fs_top, coll_top],
                dense_z=[],
                desc="Planar field-stop IGBT 600V - JFET implant, conductivity modulation; on-state sweep")

def T_solar():
    """Si Solar Cell — vertical PV with light entering from top
    n+/p/p+ stack with front grid contact and full-area back contact.

    Block stacking:
      Layer 1: p-base absorber (background)
      Layer 2: n+ emitter (top thin layer)
      Layer 3: p+ BSF (back-surface field, bottom thin layer)
    """
    Lx,Ly,Lz=300.,3000.,300.; Nx,Ny,Nz=18,42,4
    em_dep   = 80.    # n+ emitter depth (~80nm typical)
    bsf_top  = 2900.  # p+ BSF at the back

    regs=[
        Reg("Si",0,0,0,Lx,Ly,Lz, "p",1e16, "p-base absorber"),
        Reg("Si",0,0,0,Lx,em_dep,Lz, "n",5e18, "n+ front emitter"),
        Reg("Si",0,bsf_top,0,Lx,Ly,Lz, "p",1e18, "p+ BSF"),
    ]
    cons=[
        # Front contact: small finger on top (real cells have grid contacts)
        con_part(2, 0.30, 0.70,  0.,1., 0, 0., "Front (n+)"),
        # Back contact: full back face (Al BSF contact)
        con_full(3, 0, 0., "Back (p+)"),
    ]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=1,ivS=-0.1,ivE=0.7,ivN=33,
                dense_x=[Lx/2.],dense_y=[0.,em_dep,bsf_top,Ly],dense_z=[],
                desc="Si solar cell — vertical, light enters top, n+/p/p+ stack")

def T_sic_pn():
    """4H-SiC PiN power diode — high voltage rectifier
    Layered p+/i (n-)/n+ structure for high BV."""
    Lx,Ly,Lz=400.,8000.,400.; Nx,Ny,Nz=20,42,4
    pp_dep   = 500.    # p+ anode top region
    drift_to = 7000.   # n- drift bottom edge
    regs=[
        Reg("4H-SiC",0,0,0,Lx,Ly,Lz, "n",5e15, "n- drift"),
        Reg("4H-SiC",0,0,0,Lx,pp_dep,Lz, "p",1e18, "p+ anode"),
        Reg("4H-SiC",0,drift_to,0,Lx,Ly,Lz, "n",1e19, "n+ substrate"),
    ]
    cons=[
        con_full(2, 0, 0., "Anode"),
        con_full(3, 0, 0., "Cathode"),
    ]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=0,ivS=-1200.,ivE=4.,ivN=41,bv_thr=0.05,
                dense_x=[Lx/2.],dense_y=[0.,pp_dep,drift_to,Ly],dense_z=[],
                desc="4H-SiC PiN power diode — vertical, ~1.2kV class")

def T_gan_hemt():
    """AlGaN/GaN HEMT (depletion mode) - high-frequency RF power FET.
    The 2DEG is induced by the POLARISATION sheet charge at the AlGaN/GaN
    interface (+1.2e13 q/cm^2 for Al0.25Ga0.75N; surface donors are assumed to
    compensate the top-surface polarisation charge), with an UNDOPED 25 nm
    AlGaN barrier - no artificial channel doping, so the 2DEG keeps the
    undoped-GaN mobility.  Ni/Au Schottky gate (phi_m 5.1 eV -> phi_B ~1.3 eV)."""
    Lx,Ly,Lz=1200.,400.,200.; Nx,Ny,Nz=44,44,4
    bar=25.; s_w=200.; d_x=Lx-200.; cdep=60.
    regs=[
        Reg("GaN",0,0,0,Lx,Ly,Lz, "p",1e15, "GaN buffer (SI)"),
        Reg("AlGaN",0,0,0,Lx,bar,Lz, "n",1e10, "AlGaN barrier (undoped)"),
        Reg("GaN",0,0,0,s_w,cdep,Lz, "n",5e19, "n+ source ohmic"),
        Reg("GaN",d_x,0,0,Lx,cdep,Lz, "n",5e19, "n+ drain ohmic"),
    ]
    cons=[
        con_part(2, 0., s_w/Lx,                0.,1., 0, 0., "Source"),
        con_part(2, d_x/Lx, 1.,                0.,1., 0, 5., "Drain"),
        con_part(2, 0.35, 0.50,                0.,1., 1, 0., "Gate (Ni)", 5.1),
    ]
    sheets=[Sheet("y",bar,0.,Lx,0.,Lz,1.2e13,"AlGaN/GaN polarisation")]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,sheets=sheets,
                ivc=1,ivS=0.,ivE=10.,ivN=21,
                dense_x=[s_w,d_x,0.35*Lx,0.50*Lx],
                dense_y=[0.,bar,cdep],dense_z=[],
                desc="AlGaN/GaN HEMT - polarisation 2DEG (1.2e13 q/cm2), undoped barrier, Schottky gate")
def T_trench_sic_mos():
    """4H-SiC trench MOSFET, 1.2 kV class.
    SiO2-lined trench (60 nm) with a buried poly gate; vertical channel along
    the sidewall; p+ shield under the trench bottom protects the gate oxide
    from the drift-region field (modern SiC trench feature).
    The shield sits only under the trench bottom, and an n current-spreading
    layer (8e16) keeps the gap between p-body and shield open - without it
    the body/shield built-in depletion (~3 V in SiC) pinches the channel exit.
    Default: on-state (V_GS = 15 V, V_DS = 2 V); sweep = output curve.
    The channel runs along the trench sidewall with the surface model of the
    Solver page (Lombardi with Coulomb scattering on the trapped charge of
    NO-annealed band-tail interface traps, D_edge 1.5e13): ~30 cm^2/Vs, as on
    the Si face - real (11-20) sidewalls conduct ~2x better, not modelled.
    The output sweep takes a few minutes: towards saturation (V_DS ~4-5 V)
    the trapped interface charge and the field-dependent channel mobility
    make the solver take small steps."""
    Lx,Ly,Lz=4000.,12000.,400.; Nx,Ny,Nz=60,90,4
    tw=400.; tx0,tx1=Lx/2-tw,Lx/2+tw; td=1500.; tox=60.
    body_d=1200.; src_d=250.; sub_top=11000.; src_w=800.; tap_w=600.
    regs=[
        Reg("4H-SiC",0,0,0,Lx,Ly,Lz, "n",8e15, "n- drift"),
        Reg("4H-SiC",0,sub_top,0,Lx,Ly,Lz, "n",1e19, "n+ substrate"),
        Reg("4H-SiC",0,body_d,0,Lx,td+700,Lz, "n",8e16, "n current-spreading layer"),
        Reg("4H-SiC",0,0,0,Lx,body_d,Lz, "p",2e17, "p-body"),
        Reg("4H-SiC",tx0,td,0,tx1,td+300,Lz, "p",5e18, "p+ trench-bottom shield"),
        Reg("4H-SiC",tx0-src_w,0,0,tx0,src_d,Lz, "n",1e20, "n+ source L"),
        Reg("4H-SiC",tx1,0,0,tx1+src_w,src_d,Lz, "n",1e20, "n+ source R"),
        Reg("4H-SiC",0,0,0,tap_w,src_d,Lz, "p",5e19, "p+ body tap L"),
        Reg("4H-SiC",Lx-tap_w,0,0,Lx,src_d,Lz, "p",5e19, "p+ body tap R"),
        Reg("SiO2",tx0,0,0,tx1,td,Lz, "i",0., "trench oxide"),
    ]
    L=(Lx,Ly,Lz)
    cons=[
        con_part(2, 0., tx0/Lx,           0.,1., 0, 0., "Source-L"),
        con_part(2, tx1/Lx, 1.,           0.,1., 0, 0., "Source-R"),
        con_box(tx0+tox,0.,0.,tx1-tox,td-tox,Lz, L, 2, 15., "Trench gate (n+ poly)", 4.1),
        con_full(3, 0, 2., "Drain"),
        # the shield is tied to the source at the stripe ends in a real die;
        # in this cross-section that tie is a buried contact inside it
        con_box(tx0+100.,td+80.,0.,tx1-100.,td+220.,Lz, L, 0, 0., "Shield (to source)"),
    ]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=3,ivS=0.,ivE=5.,ivN=21,
                dense_x=[tap_w,tx0-src_w,tx0,tx0+tox,tx1-tox,tx1,tx1+src_w,Lx-tap_w],
                dense_y=[0.,src_d,body_d,td-tox,td,td+300,td+700,sub_top],
                dense_z=[],
                models=M_DEFAULT|M_LB,
                defects=[SD.Defect("Interface traps 4H-SiC/SiO2: band tail",dit=1.5e13,
                                   label="NO-annealed interface (band tail)")],
                desc="4H-SiC trench MOSFET 1.2kV - oxide-lined trench, buried gate, p+ shield")
def T_trench_si_mos():
    """Si trench MOSFET, 30 V class (DC-DC converter switch).
    The trench is SiO2-lined (50 nm) and filled with an n+ poly gate electrode
    (buried Gate contact); the channel forms VERTICALLY along the trench
    sidewall in the p-body, between the n+ source and the n- drift."""
    Lx,Ly,Lz=2400.,3500.,300.; Nx,Ny,Nz=60,64,4
    tw=250.; tx0,tx1=Lx/2-tw,Lx/2+tw; td=900.; tox=50.
    body_d=700.; src_d=200.; sub_top=3000.; src_w=500.; tap_w=350.
    regs=[
        Reg("Si",0,0,0,Lx,Ly,Lz, "n",5e15, "n- epi"),
        Reg("Si",0,sub_top,0,Lx,Ly,Lz, "n",5e19, "n+ substrate"),
        Reg("Si",0,0,0,Lx,body_d,Lz, "p",1.5e17, "p-body"),
        Reg("Si",tx0-src_w,0,0,tx0,src_d,Lz, "n",5e19, "n+ source L"),
        Reg("Si",tx1,0,0,tx1+src_w,src_d,Lz, "n",5e19, "n+ source R"),
        Reg("Si",0,0,0,tap_w,src_d,Lz, "p",1e19, "p+ body tap L"),
        Reg("Si",Lx-tap_w,0,0,Lx,src_d,Lz, "p",1e19, "p+ body tap R"),
        Reg("SiO2",tx0,0,0,tx1,td,Lz, "i",0., "trench oxide"),
    ]
    L=(Lx,Ly,Lz)
    cons=[
        con_part(2, 0., tx0/Lx,           0.,1., 0, 0., "Source-L"),
        con_part(2, tx1/Lx, 1.,           0.,1., 0, 0., "Source-R"),
        con_box(tx0+tox,0.,0.,tx1-tox,td-tox,Lz, L, 2, 10., "Trench gate (n+ poly)", 4.1),
        con_full(3, 0, 1., "Drain"),
    ]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=3,ivS=0.,ivE=3.,ivN=16,
                dense_x=[tap_w,tx0-src_w,tx0,tx0+tox,tx1-tox,tx1,tx1+src_w,Lx-tap_w],
                dense_y=[0.,src_d,body_d,td-tox,td,sub_top],
                dense_z=[],
                desc="Si trench MOSFET 30V - SiO2-lined trench, buried poly gate, vertical channel")
def T_sic_jbs():
    """4H-SiC Junction Barrier Schottky (JBS) Diode — 1.2kV class
    Titanium Schottky anode on the n- drift (Ti/4H-SiC: phi_B 1.10 eV,
    measured) between p+ stripes that pinch off the Schottky regions under
    reverse bias (lower leakage than a plain Schottky diode).  The p+ stripes
    have their own ohmic contacts (in a real part a separate p-ohmic metal
    under the anode); all anode contacts are one net, 'Anode'.  A Schottky
    metal directly on p+ SiC would be a 2.1 eV hole barrier and leave the
    grid floating.

    Block stacking:
      Layer 1: n- drift (background)
      Layer 2: n+ substrate at bottom
      Layer 3: p+ stripes at top (carve into drift to form JBS structure)
    """
    Lx,Ly,Lz=4000.,8000.,500.; Nx,Ny,Nz=36,48,4
    sub_top = 7200.
    pp_d = 400.    # p+ stripe depth
    pp_w = 400.    # p+ stripe width
    pp_x_centers = [600., 2000., 3400.]  # 3 p+ stripes evenly spaced

    regs=[
        Reg("4H-SiC",0,0,0,Lx,Ly,Lz, "n",5e15, "n- drift"),
        Reg("4H-SiC",0,sub_top,0,Lx,Ly,Lz, "n",5e18, "n+ substrate"),
    ]
    # p+ JBS stripes — each carved into drift at top
    for cx in pp_x_centers:
        regs.append(Reg("4H-SiC", cx-pp_w/2, 0, 0, cx+pp_w/2, pp_d, Lz,
                        "p", 1e18, f"p+ JBS stripe @{cx:.0f}nm"))

    # anode: Ti Schottky segments on the n- surface, ohmic segments on the p+
    edges=[0.]+[e for cx in pp_x_centers for e in (cx-pp_w/2,cx+pp_w/2)]+[Lx]
    cons=[]
    for k in range(0,len(edges),2):
        cons.append(con_part(2,edges[k]/Lx,edges[k+1]/Lx,0.,1.,1,0.,f"Schottky (Ti) {k//2+1}",
                             4.5,net="Anode",metal="Ti"))
    for k,cx in enumerate(pp_x_centers):
        cons.append(con_part(2,(cx-pp_w/2)/Lx,(cx+pp_w/2)/Lx,0.,1.,0,0.,f"p+ ohmic {k+1}",net="Anode"))
    cons.append(con_full(3, 0, 0., "Cathode"))
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=0,ivS=-1200.,ivE=2.,ivN=31,bv_thr=0.05,
                dense_x=[c for c in pp_x_centers] + [c-pp_w/2 for c in pp_x_centers]
                       + [c+pp_w/2 for c in pp_x_centers],
                dense_y=[0.,pp_d,sub_top],
                dense_z=[],
                desc="4H-SiC JBS diode — 1.2kV, Ti Schottky (1.1 eV) + ohmic p+ JBS stripes")

def T_led_gaas():
    Lx,Ly,Lz=500.,200.,200.; Nx,Ny,Nz=40,20,6
    regs=[Reg("GaAs",0,0,0,150,200,200,"p",3e18,"p+-GaAs"),
          Reg("GaAs",150,0,0,350,200,200,"n",2e16,"active i-region"),
          Reg("GaAs",350,0,0,500,200,200,"n",3e18,"n+-GaAs")]
    cons=[con_full(0,0,0.,"Anode"),con_full(1,0,0.,"Cathode")]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=0,ivS=-1.,ivE=1.5,ivN=51,
                dense_x=[150.,350.],dense_y=[],dense_z=[],
                desc="GaAs p+/i/n+ LED — Eg=1.42eV  λ≈870nm")

def T_hbt():
    """AlGaAs/GaAs HBT - vertical npn with a wide-bandgap AlGaAs emitter.
       The emitter/base valence-band step blocks hole back-injection, so the
       base can be doped far ABOVE the emitter (4e19 vs 5e17): a thin,
       low-resistance base with high gain - the defining HBT trade.
       Layout (y down): AlGaAs emitter mesa on the left, 80 nm p+ GaAs base,
       n- collector, n+ sub-collector (collector contact at the bottom); the
       base contact sits on a p+ extrinsic-base ledge 200 nm beside the mesa
       (a contact on top of the intrinsic base would swallow the injected
       electrons).  V_BE = 1.35 V (GaAs turn-on ~1.2-1.3 V) -> J_C of order
       1e3 A/cm^2; the sweep is the output curve I_C(V_CE).
       The E-B junction is ABRUPT: its 0.24 eV conduction-band spike throttles
       electron injection (drift-diffusion has no thermionic-emission model),
       so only dEv ~ 0.12 eV of the gap step helps and beta ~ 10.  Production
       HBTs grade the E-B composition over ~30 nm to remove the spike."""
    Lx,Ly,Lz=1200.,1000.,200.; Nx,Ny,Nz=40,60,4
    regs=[Reg("GaAs",0,0,0,Lx,Ly,Lz,"n",5e15,"GaAs collector"),
          Reg("GaAs",0,700,0,Lx,Ly,Lz,"n",1e19,"n+ sub-collector"),
          Reg("GaAs",0,100,0,Lx,180,Lz,"p",4e19,"p+ GaAs base (C-doped)"),
          Reg("AlGaAs",0,0,0,600,100,Lz,"n",5e17,"AlGaAs emitter mesa"),
          Reg("GaAs",600,0,0,Lx,100,Lz,"p",4e19,"p+ extrinsic base")]
    cons=[con_part(2,0.,500/Lx,0.,1.,0,0.0,"Emitter"),
          con_part(2,800/Lx,1.,0.,1.,0,1.35,"Base"),
          con_full(3,0,2.0,"Collector")]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=2,ivS=0.,ivE=3.,ivN=31,
                dense_x=[500.,600.,800.],dense_y=[0.,100.,180.,700.],dense_z=[],
                desc="AlGaAs/GaAs HBT - vertical, 5e17 wide-gap emitter over a 4e19 base (abrupt E-B)")

def T_jfet():
    """n-channel JFET, dual gate (top + bottom p+ gates tied together).
    Channel 2e16 cm^-3, 800 nm thick between the gate junctions: pinch-off
    voltage V_p = qN a^2/2eps ~ 2.5 V, so V_GS(off) ~ -(V_p - V_bi) ~ -1.6 V.
    Default V_GS = -0.5 V (channel partly depleted), V_DS = 3 V (saturated:
    the channel pinches at the drain end); sweep = output curve."""
    Lx,Ly,Lz=3000.,1100.,200.; Nx,Ny,Nz=60,44,4
    g0,g1=500.,2500.; gb,gt=150.,950.
    regs=[
        Reg("Si",0,0,0,Lx,Ly,Lz,"n",2e16,"n-channel"),
        Reg("Si",g0,gt,0,g1,Ly,Lz,"p",5e18,"p+ gate top"),
        Reg("Si",g0,0,0,g1,gb,Lz,"p",5e18,"p+ gate bot"),
    ]
    cons=[con_full(0,0,0.,"Source"),
          con_full(1,0,3.,"Drain"),
          con_part(3,g0/Lx,g1/Lx,0.,1.,0,-0.5,"Gate-Top"),
          con_part(2,g0/Lx,g1/Lx,0.,1.,0,-0.5,"Gate-Bot")]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=1,ivS=0.,ivE=5.,ivN=26,
                dense_x=[g0,g1],dense_y=[gb,gt],dense_z=[],
                desc="n-JFET - 0.8 um channel between tied p+ gates, V_GS(off) ~ -1.6 V")

# ══════════════════════════════════════════════════════════════
#  REAL-WORLD DEVICE LIBRARY
#
#  These templates are modelled on recognisable commercial parts. Layer
#  thicknesses and dopings are DERIVED, not guessed: for every blocking
#  layer the drift doping and thickness come from the one-sided abrupt
#  junction relations
#         BV = eps*Ec^2 / (2*q*Nd)        Wdrift = 2*BV / Ec
#  with Ec = 3.0e5 V/cm (Si), 2.5e6 V/cm (4H-SiC), 3.3e6 V/cm (GaN),
#  so each structure is self-consistent with its voltage class.
#
#  IMPORTANT / HONEST CAVEATS
#   * Real manufacturers do not publish internal doping profiles. These are
#     physically-consistent representative structures for the device CLASS,
#     not reverse-engineered copies of a specific die.
#   * A simulated unit cell (a few um wide) stands in for a die containing
#     millions of such cells in parallel, so absolute currents are per-cm^2,
#     not per-part amperes.
#   * Impact ionisation (avalanche) is OFF in these templates: switch it on
#     in the Solver page to get a breakdown voltage (a local-field model;
#     with it off the GUI's breakdown marker is a heuristic knee detector).
#     Blocking-state fields and depletion widths are computed either way and
#     can be compared with Ec.
#   * Real Zener/tunnel behaviour needs band-to-band tunnelling, also absent.
# ══════════════════════════════════════════════════════════════

def T_rw_diode_1n4148():
    """Si small-signal switching diode, 100 V class (1N4148-like).
    Vertical p+/n/n+ mesa. Drift: Nd=4.3e15 cm^-3, 6 um -> BV_ideal ~ 100 V."""
    Lx,Ly,Lz = 1000., 8000., 1000.; Nx,Ny,Nz = 8, 150, 6
    regs=[
        Reg("Si",0,0,0,Lx,Ly,Lz,        "n",4.3e15,"n drift (100V)"),
        Reg("Si",0,0,0,Lx,400,Lz,       "p",1e19, "p+ anode"),
        Reg("Si",0,6400,0,Lx,Ly,Lz,     "n",1e19, "n+ cathode"),
    ]
    cons=[con_full(2,0,0.,"Anode"), con_full(3,0,0.,"Cathode")]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=0,ivS=-120.,ivE=1.0,ivN=41,bv_thr=0.05,
                dense_x=[],dense_y=[],dense_z=[],
                desc="Si switching diode, 100V class (1N4148-like) - p+/n/n+ vertical")

def T_rw_schottky_1n5819():
    """Si Schottky power rectifier, 40 V / 1 A class (1N5819-like).
    Molybdenum barrier: phi_B 0.68 eV on n-Si (measured), the range of
    40 V rectifier barriers.  Epi: Nd=1.2e16 cm^-3, 3 um -> BV_ideal ~ 46 V.
    The cell is 1 um x 1 um; a 1N5819 die is ~1.5 mm x 1.5 mm (x 2.25e6)."""
    Lx,Ly,Lz = 1000., 4500., 1000.; Nx,Ny,Nz = 8, 120, 6
    regs=[
        Reg("Si",0,0,0,Lx,Ly,Lz,        "n",1.2e16,"n epi (40V)"),
        Reg("Si",0,3000,0,Lx,Ly,Lz,     "n",1e19,  "n+ substrate"),
    ]
    cons=[con_full(2,1,0.,"Schottky Anode (Mo)",4.73,metal="Mo"), con_full(3,0,0.,"Cathode")]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=0,ivS=-50.,ivE=0.6,ivN=41,bv_thr=0.05,
                dense_x=[],dense_y=[],dense_z=[],
                desc="Si Schottky rectifier 40V/1A (1N5819-like) - Mo barrier, phi_B 0.68 eV")

def T_rw_zener_5v1():
    """Si Zener voltage reference, 5.1 V class (1N4733A-like).
    Both sides degenerate (p+ 5e19 / n+ 2e19) so the junction is only ~10 nm
    wide and the field reaches >5 MV/cm at 5 V - the tunnelling regime.
    NOTE: no band-to-band tunnelling model, so the 5.1 V knee is NOT
    reproduced. What IS correct and instructive is the ultra-thin, ultra-high
    field depletion layer that makes Zener action possible.  Leave impact
    ionisation off here: the local avalanche model ignores the dead space of
    a 10 nm junction (carriers cannot gain the ionisation energy in so short
    a distance) and would show an avalanche that a real junction this thin
    does not have."""
    Lx,Ly,Lz = 400., 300., 400.; Nx,Ny,Nz = 6, 200, 6
    regs=[
        Reg("Si",0,0,0,Lx,Ly,Lz,      "n",2e19,"n+ cathode side"),
        Reg("Si",0,0,0,Lx,150,Lz,     "p",5e19,"p+ anode side"),
    ]
    cons=[con_full(2,0,0.,"Anode"), con_full(3,0,0.,"Cathode")]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=0,ivS=-8.,ivE=0.9,ivN=41,
                dense_x=[],dense_y=[],dense_z=[],
                desc="Si 5.1V Zener (1N4733A-like) - 10nm junction, >5 MV/cm")

def T_rw_pin_photodiode():
    """Si PIN photodiode, visible/NIR (BPW34-like).
    Thick 30 um near-intrinsic absorber gives a wide depletion at low reverse
    bias -> low capacitance, fast response. Run at -5 V (fully depleted)."""
    Lx,Ly,Lz = 2000., 32000., 2000.; Nx,Ny,Nz = 8, 180, 6
    regs=[
        Reg("Si",0,0,0,Lx,Ly,Lz,        "n",5e12, "i (nu) absorber"),
        Reg("Si",0,0,0,Lx,300,Lz,       "p",1e19, "p+ window"),
        Reg("Si",0,30500,0,Lx,Ly,Lz,    "n",1e19, "n+ cathode"),
    ]
    cons=[con_full(2,0,-5.,"Anode (p+)"), con_full(3,0,0.,"Cathode (n+)")]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=0,ivS=-20.,ivE=0.5,ivN=41,
                dense_x=[],dense_y=[],dense_z=[],
                desc="Si PIN photodiode (BPW34-like) - 30um depleted absorber")

def T_rw_ge_photodiode():
    """Ge PIN photodiode for 1310/1550 nm fibre optics.
    Ge Eg=0.66 eV -> cutoff ~1.88 um, so it covers both telecom windows.
    Thin 5 um absorber because Ge absorbs strongly."""
    Lx,Ly,Lz = 1000., 6200., 1000.; Nx,Ny,Nz = 8, 130, 6
    regs=[
        Reg("Ge",0,0,0,Lx,Ly,Lz,        "n",1e13, "i-Ge absorber"),
        Reg("Ge",0,0,0,Lx,200,Lz,       "p",1e19, "p+ contact"),
        Reg("Ge",0,5200,0,Lx,Ly,Lz,     "n",1e19, "n+ contact"),
    ]
    cons=[con_full(2,0,-2.,"Anode (p+)"), con_full(3,0,0.,"Cathode (n+)")]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=0,ivS=-10.,ivE=0.4,ivN=41,
                dense_x=[],dense_y=[],dense_z=[],
                desc="Ge PIN photodiode 1310/1550nm telecom - Eg=0.66 eV")

def T_metal_contacts():
    """Metal contacts: ohmic or rectifying - aluminium on silicon.
    Two aluminium contacts on an n-type layer (2e16 cm^-3, 1.5 um): the left
    one on a shallow n+ implant (1e20, 120 nm), the right one directly on the
    n- layer.  Both are plain 'Ohmic' contacts with Metal = Al: the metal puts
    the measured Al/n-Si Schottky barrier (0.72 eV) at BOTH interfaces, and
    the physics of the interface decides what each contact does (Solver page:
    metal contacts = thermionic emission over the image-force-lowered barrier
    + tunnelling through it):

    - on 1e20 the depletion barrier is only ~3 nm thick: electrons tunnel
      straight through it (field emission) - specific contact resistivity
      ~1e-6 Ohm cm2, an ohmic contact;
    - on 2e16 it is ~0.2 um thick, tunnelling is negligible and only
      thermionic emission over the barrier remains - a Schottky diode.

    Sweep: the right contact from -2 V to +0.5 V, the left one grounded.
    Simulated: forward 4 nA at 0.3 V with an ideality of 1.04 (the
    image-force lowering shrinks with forward bias) until the n- path's
    resistance bends the curve above 0.4 V; reverse -0.06 pA at -0.3 V
    rising to -0.13 pA at -2 V - the 'soft' reverse characteristic of real
    Schottky diodes (image-force lowering and thermionic-field emission grow
    with the field; the ideal-diode model saturates flat).  Rectification
    6e4 at 0.3 V.

    Try:
    - lower the n+ doping to 1e18 (Regions page): the left contact turns
      into a second barrier (back-to-back diodes) and I(+0.3 V) falls ~2000x;
    - Metal = ErSi2 (0.28 eV) for both: a leaky, almost ohmic contact even on
      the n- layer (uA in reverse instead of pA);
    - Metal = Pt (0.90 eV) on the n- contact: 1000x less reverse current;
    - untick the metal-contact physics (Solver page): both contacts become
      ideal ohmic and the device a resistor.
    Currents are for a 200 nm deep slice (Lz)."""
    Lx,Ly,Lz=3000.,1500.,200.; Nx,Ny,Nz=60,36,3
    regs=[Reg("Si",0,0,0,Lx,Ly,Lz,      "n",2e16,"n- Si layer"),
          Reg("Si",0,0,0,900,120,Lz,    "n",1e20,"n+ contact implant")]
    cons=[con_part(2,100/Lx,800/Lx,0.,1.,0,0.,"Al on n+",metal="Al"),
          con_part(2,2000/Lx,2900/Lx,0.,1.,0,0.,"Al on n-",metal="Al")]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=1,ivS=-2.,ivE=0.5,ivN=26,
                dense_x=[100.,800.,900.,2000.,2900.],dense_y=[0.,120.],dense_z=[],
                desc="Al contacts on n+ (ohmic, tunnelling) and n- Si (Schottky) - same metal")

def T_defect_diode():
    """Defects: leaky p-n junction - a silicide particle, a void and a dislocation.
    A small 3-D silicon p+/n diode (2 x 2 x 1 um: p+ 1e19 on top, n- 1e16,
    n+ substrate; anode on top, cathode underneath) made from float-zone
    quality silicon (Solver page: background SRH lifetime 1 ms) with three
    common process defects in the plane z = 500 nm (Defects page):

    - a NiSi precipitate (80 nm) in the depletion region - nickel
      contamination; its surface states pin the Fermi level at the NiSi/Si
      barrier (0.65 eV) and recombine like a floating Schottky contact;
    - a void (150 nm) with an unpassivated inner surface (D_it 1e12);
    - a decorated dislocation running through the whole device along y
      (1e6 deep states per cm, Ec - 0.45 eV).

    Sweep: anode -2 V to +0.6 V.  The precipitate dominates everything:
    reverse leakage about -1.4e-14 A, nearly flat with bias (its surface
    generates carriers wherever the depletion region surrounds it), and the
    recombination current at low forward bias: I(0.3 V) 1.4e-11 A against
    8e-15 A for the clean diode, an ideality of ~1.7 instead of 1.0.
    Separately (delete the other rows on the Defects page): at +0.3 V the
    dislocation raises the current 7x, the void 12x, the particle 1900x; at
    +0.5 V 2x, 5x and 94x.  Without the particle the reverse current of this
    small diode is below the solver's resolution (~3e-16 A here; the Results
    table flags it).

    Try:
    - Slicer: quantity 'trap density' (where the states sit) or 'log10|R|'
      (recombination at +0.4 V, generation at -2 V);
    - move the particle into the neutral n-region (y = 1500): its reverse
      leakage disappears (no depletion region around it), while it still
      recombines injected holes in forward bias (3.8e-13 A at 0.3 V);
    - Defects page, Random scatter: copper precipitates (Cu3Si) with a density
      of 1e12 cm^-3 in the n- layer - a contaminated wafer."""
    Lx,Ly,Lz=2000.,2000.,1000.; Nx,Ny,Nz=34,46,16
    regs=[Reg("Si",0,0,0,Lx,Ly,Lz,"n",1e16,"n- Si (1e16)"),
          Reg("Si",0,0,0,Lx,300,Lz,"p",1e19,"p+ anode (1e19)"),
          Reg("Si",0,1800,0,Lx,Ly,Lz,"n",1e19,"n+ substrate")]
    cons=[con_full(2,0,0.,"Anode"),con_full(3,0,0.,"Cathode")]
    defects=[SD.Defect("Metal particle (silicide)",x=600,y=550,z=500,a=80.,metal="NiSi",label="NiSi precipitate"),
             SD.Defect("Void",x=1150,y=900,z=500,a=150.,label="void"),
             SD.Defect("Dislocation (Si)",x=1600,z=500,axis="y",density=1e6,label="dislocation")]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,defects=defects,tau0=1e-3,
                ivc=0,ivS=-2.,ivE=0.6,ivN=27,view=("XY",500.),cut="Y",
                dense_x=[],dense_y=[300.,1800.],dense_z=[],
                desc="Si p+/n diode (FZ quality) with a NiSi precipitate, a void and a dislocation - leakage and recombination")

def T_defect_tid():
    """Defects: NMOS after irradiation - total ionizing dose (oxide charge + D_it).
    The NMOS template after a dose of ionizing radiation (Defects page,
    'Ionizing dose'): holes trapped in the gate oxide near the interface
    (+5e11 q/cm2) and radiation-generated interface traps (D_it 5e11
    cm^-2 eV^-1, acceptor-like above midgap, donor-like below).

    Sweep: gate 0 to 1.5 V at V_D = 50 mV (transfer curve; Drain current).
    Pristine (delete the defect): V_th 0.574 V at constant current
    (1e-7 A x W/L; the I-V tab also gives the max-g_m extrapolation, 0.618 V),
    swing 83.9 mV/dec, I_off 1.9e-14 A.  Irradiated: V_th 0.501 V (0.547 V),
    swing 92.9 mV/dec, I_off 3.4e-13 A (18x).  The swing grows by
    kT/q ln10 C_it/C_ox = 9.7 mV/dec, and the threshold shift is a
    difference: the oxide charge alone moves it by -qQ/C_ox = -162 mV, but at
    threshold the acceptor-like traps between midgap and the Fermi level are
    filled (negative) and give back about +90 mV - the classic 'rebound' of
    irradiated NMOS (in a PMOS both act in the same direction).

    Try: twice the dose (D_it 1e12, charge 1e12): V_th 0.430 V, 99.5 mV/dec,
    I_off 220x; only the interface traps (charge 0): V_th 0.664 V (+90 mV),
    the same 92.9 mV/dec; only the oxide charge (D_it 0): -163 mV."""
    t=T_nmos()
    t["cons"][1].V=0.05                  # Drain: linear region
    t["defects"]=[SD.Defect("Ionizing dose (MOS: oxide charge + D_it)",label="ionizing dose")]
    t.update(ivc=2,ivS=0.,ivE=1.5,ivN=31,ivnet="Gate",ivout="Drain",
             desc="NMOS after total ionizing dose: +5e11 q/cm2 oxide charge and D_it 5e11 - V_th shift and swing")
    return t

def T_lateral_pnp():
    """Lateral PNP of a junction-isolated bipolar IC (the classic
    uA741 / LM-series level-shifter device), 2-D cross-section.

    The base is the n-epitaxial layer (5e15, 8 um) of the NPN process; the
    emitter and a collector RING are two p+ base-diffusions (1e19, 2 um deep)
    side by side at the surface, 2 um apart - that gap is the LATERAL base
    width.  The section cuts the ring on both sides of the emitter (contacts
    'Collector L/R' on the net 'Collector').  An n+ buried layer (NBL, 1e19)
    under the device reflects holes injected downwards from the emitter
    bottom (retarding field) back towards the collector and suppresses the
    parasitic VERTICAL PNP emitter -> epi -> p-substrate; p+ isolation walls
    tie to the substrate, which sits at the lowest potential (-5 V).
    n+ base contact (emitter diffusion) outside the ring.

    Bias: base 0 V, collector -2 V, substrate -5 V; the sweep is the emitter
    (V_EB 0.3 -> 0.8 V): a Gummel plot of all terminals.  Simulated, as for
    the textbook device: beta 40-50 at low current, falling to ~30 by
    40 uA (the lightly doped base goes into high injection early), and a
    substrate current of ~2 % of I_C.  Delete the NBL region to watch the
    vertical PNP: the substrate current rises to ~14 % of I_C (beta goes
    UP to 60-75, because holes that recombined in the NBL now escape to the
    substrate instead).  Currents are per 1 um of ring perimeter (Lz)."""
    Lx,Ly,Lz = 24000., 12000., 1000.; Nx,Ny,Nz = 64, 52, 3
    epi, nbl0, nbl1 = 8000., 6500., 9000.
    regs=[
        Reg("Si",0,0,0,Lx,Ly,Lz,            "p",1e15,"p substrate"),
        Reg("Si",0,0,0,Lx,epi,Lz,           "n",5e15,"n-epi (base)"),
        Reg("Si",2000,nbl0,0,22000,nbl1,Lz, "n",1e19,"n+ buried layer"),
        Reg("Si",0,0,0,2000,epi,Lz,         "p",1e18,"p+ isolation"),
        Reg("Si",22000,0,0,Lx,epi,Lz,       "p",1e18,"p+ isolation"),
        Reg("Si",2500,0,0,4000,1000,Lz,     "n",1e20,"n+ base contact"),
        Reg("Si",5000,0,0,8500,2000,Lz,     "p",1e19,"p+ collector (ring)"),
        Reg("Si",10500,0,0,13500,2000,Lz,   "p",1e19,"p+ emitter"),
        Reg("Si",15500,0,0,19000,2000,Lz,   "p",1e19,"p+ collector (ring)"),
    ]
    fx=lambda a,b:(a/Lx,b/Lx)
    cons=[
        con_part(2,*fx(10500,13500),0.,1.,0,0.7,"Emitter"),
        con_part(2,*fx(2500,4000),0.,1.,0,0.,"Base"),
        con_part(2,*fx(5000,8500),0.,1.,0,-2.,"Collector L",net="Collector"),
        con_part(2,*fx(15500,19000),0.,1.,0,-2.,"Collector R",net="Collector"),
        con_full(3,0,-5.,"Substrate"),
    ]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=0,ivS=0.3,ivE=0.8,ivN=26,ivnet="Emitter",ivout="Collector",cut="X",
                dense_x=[5000.,8500.,10500.,13500.,15500.,19000.],dense_y=[2000.,epi],dense_z=[],
                desc="Lateral PNP (junction-isolated bipolar IC) - p+ emitter + collector ring in n-epi, NBL; Gummel plot")

def T_soi_lateral_npn():
    """SOI lateral NPN - the symmetric lateral bipolar transistor on thin SOI
    (T. H. Ning et al., IBM: CMOS-compatible bipolar in a 60-100 nm film).

    Emitter, base and collector lie side by side in a 60 nm Si film on
    150 nm buried oxide: n+ emitter (1e20) | p base (2e18, W_B = 100 nm) |
    n+ collector (1e20) - symmetric, no buried layer, no vertical parasitic.
    The base is contacted from the top through a p+ polysilicon extrinsic
    base (30 nm thick, 40 nm wide, 1e20, oxide spacers on both sides): its
    p+/p high-low junction keeps the electrons crossing the base away from
    the base metal - an ohmic contact straight on a 100 nm base would
    swallow them (beta < 1).  Emitter and collector contacts on the film
    ends; the p handle wafer under the BOX is grounded.  V_CE = 1 V; the
    sweep is V_BE 0.5 -> 1.0 V (Gummel plot).

    Simulated: an ideal collector current (60 mV/dec) over six decades and
    beta = 16-17 up to ~1 uA, falling at high injection.  About 60 % of
    the base current is electrons that still reach the extrinsic base, the
    rest is hole back-injection into the emitter (band-gap narrowing on):
    the width of the p+ link trades base resistance against gain
    (60 nm -> beta 11, 20 nm -> beta 23 - edit the region to try).
    Currents are per 100 nm of device width (Lz)."""
    Lx,Ly,Lz = 600., 340., 100.; Nx,Ny,Nz = 64, 44, 3
    tpoly, tsi, tbox = 30., 60., 150.
    ys, yb = tpoly, tpoly+tsi                 # film top / bottom
    regs=[
        Reg("SiO2",0,0,0,Lx,ys,Lz,         "i",0.,  "oxide spacers / passivation"),
        Reg("Si",280,0,0,320,ys,Lz,        "p",1e20,"p+ poly extrinsic base"),
        Reg("Si",0,yb+tbox,0,Lx,Ly,Lz,     "p",1e15,"p handle wafer"),
        Reg("SiO2",0,yb,0,Lx,yb+tbox,Lz,   "i",0.,  "buried oxide"),
        Reg("Si",0,ys,0,250,yb,Lz,         "n",1e20,"n+ emitter"),
        Reg("Si",250,ys,0,350,yb,Lz,       "p",2e18,"p base (100 nm)"),
        Reg("Si",350,ys,0,Lx,yb,Lz,        "n",1e20,"n+ collector"),
    ]
    cons=[
        Con(0,ys/Ly,yb/Ly,0.,1.,0,0.,  4.05,"Emitter"),
        Con(1,ys/Ly,yb/Ly,0.,1.,0,1.0, 4.05,"Collector"),
        con_part(2,282./Lx,318./Lx,0.,1.,0,0.8,"Base"),
        con_full(3,0,0.,"Handle"),
    ]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=2,ivS=0.5,ivE=1.0,ivN=26,ivnet="Base",ivout="Collector",cut="X",
                dense_x=[250.,280.,320.,350.],dense_y=[ys,yb],dense_z=[],
                desc="SOI lateral NPN (IBM-type symmetric lateral bipolar) - 60nm film, 100nm base, p+ poly extrinsic base; Gummel plot")

def T_rw_bjt_bc547():
    """Si NPN small-signal BJT, 45 V / beta 200-450 (BC547-like).
    Vertical npn with a laterally-offset p+ base contact, as in a real planar
    process. Base width 0.6 um sets the gain; collector 1e16/4 um sets BV_CEO."""
    Lx,Ly,Lz = 8000., 6400., 1000.; Nx,Ny,Nz = 44, 120, 4
    regs=[
        Reg("Si",0,0,0,Lx,Ly,Lz,          "n",1e16, "n collector"),
        Reg("Si",0,4900,0,Lx,Ly,Lz,       "n",1e19, "n+ subcollector"),
        Reg("Si",0,0,0,Lx,900,Lz,         "p",2e17, "p base (0.6um under emitter)"),
        Reg("Si",0,0,0,3000,300,Lz,       "n",1e20, "n+ emitter"),
        Reg("Si",5000,0,0,Lx,900,Lz,      "p",1e19, "p+ base contact"),
    ]
    cons=[
        con_part(2, 0.,      3000/Lx, 0.,1., 0, 0.0,  "Emitter"),
        con_part(2, 5000/Lx, 1.,      0.,1., 0, 0.7,  "Base"),
        con_full(3, 0, 3.0, "Collector"),
    ]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=1,ivS=0.,ivE=0.85,ivN=35,ivout="Collector",
                dense_x=[],dense_y=[],dense_z=[],
                desc="Si NPN small-signal BJT 45V (BC547-like) - 0.6um base")

def _comb_bjt(pol):
    """Vertical power BJT section with an interdigitated ('comb') emitter, full
    3-D: x across the fingers, y = depth (top surface y = 0), z along them.
    In x the section runs from the middle of one emitter finger to the
    middle of the next-but-one (half fingers on the mirror planes x = 0 and
    x = Lx, a whole one in the centre, two base-contact fingers between);
    in z from the base bus (z = 0) to the emitter bus (z = Lz), so the
    emitter and the base contact are two combs whose fingers interleave."""
    Lx,Ly,Lz = 280000., 50000., 200000.; Nx,Ny,Nz = 44, 46, 22
    e,b = ("p","n") if pol=="pnp" else ("n","p")    # emitter & collector type, base type
    s = -1. if pol=="pnp" else 1.
    wE,wB,g,bus = 80000., 30000., 15000., 20000.    # emitter / base-contact finger width, gap, bus width
    yBC,yE,yB1,yB2,ySub = 2500., 5000., 8000., 12000., 42000.
    NB1 = 2e16 if pol=="pnp" else 6e16              # active base (NPN: higher - electrons are faster)
    efin=[(0.,wE/2),(Lx/2-wE/2,Lx/2+wE/2),(Lx-wE/2,Lx)]
    bfin=[(wE/2+g,wE/2+g+wB),(Lx/2+wE/2+g,Lx/2+wE/2+g+wB)]
    ze0,zb1 = bus+g, Lz-bus-g                       # emitter fingers start / base fingers end
    regs=[
        Reg("Si",0,0,0,Lx,Ly,Lz,        e,5e14,f"{e}- collector drift (30um)"),
        Reg("Si",0,ySub,0,Lx,Ly,Lz,     e,1e19,f"{e}+ substrate (collector)"),
        Reg("Si",0,0,0,Lx,yB2,Lz,       b,1e16,f"{b} base"),
        Reg("Si",0,0,0,Lx,yB1,Lz,       b,NB1, f"{b} base (active)"),
        Reg("Si",0,0,Lz-bus,Lx,yE,Lz,   e,1e19,f"{e}+ emitter bus"),
    ]
    for k,(x0,x1) in enumerate(efin):
        regs.append(Reg("Si",x0,0,ze0,x1,yE,Lz-bus,e,1e19,f"{e}+ emitter finger {k+1}"))
    regs.append(Reg("Si",0,0,0,Lx,yBC,bus,b,1e19,f"{b}+ base bus"))
    for k,(x0,x1) in enumerate(bfin):
        regs.append(Reg("Si",x0,0,bus,x1,yBC,zb1,b,1e19,f"{b}+ base finger {k+1}"))
    ins=5000.                                       # contact windows 5 um inside the diffusions
    fx=lambda a: a/Lx
    fz=lambda a: a/Lz
    cons=[con_part(2,0.,1.,fz(Lz-bus+ins),1.,0,0.,"Emitter bus",net="Emitter")]
    for k,(x0,x1) in enumerate(efin):
        cons.append(con_part(2,fx(x0+ins if x0>0 else 0.),fx(x1-ins if x1<Lx else Lx),fz(ze0+ins),fz(Lz-bus),
                             0,0.,f"Emitter finger {k+1}",net="Emitter"))
    cons.append(con_part(2,0.,1.,0.,fz(bus-ins),0,0.75*s,"Base bus",net="Base"))
    for k,(x0,x1) in enumerate(bfin):
        cons.append(con_part(2,fx(x0+ins),fx(x1-ins),fz(bus),fz(zb1-ins),0,0.75*s,f"Base finger {k+1}",net="Base"))
    cons.append(con_full(3,0,5.*s,"Collector"))
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=len(cons)-2,ivS=0.45*s,ivE=(0.85 if pol=="pnp" else 0.80)*s,ivN=9 if pol=="pnp" else 8,
                ivnet="Base",ivout="Collector",
                cut="Y",view=("XZ",1000.),
                dense_x=sorted({v for xx in efin+bfin for v in xx if 0<v<Lx}),
                dense_y=[yBC,yE,yB1,yB2,ySub],dense_z=[bus,ze0,zb1,Lz-bus],
                desc=f"Si {pol.upper()} power BJT 250V/16A (MJ2119{3 if pol=='pnp' else 4}-like) - comb (interdigitated) emitter, 3-D section; Gummel plot (heavy: ~30 s per point)")

def T_rw_bjt_mj21193():
    """Si PNP power BJT, 250 V / 16 A / 250 W (MJ21193-like), comb structure.

    An audio-amplifier output transistor: a vertical PNP whose emitter is a
    comb.  The section (0.28 x 0.20 mm, full 3-D) holds one whole p+ emitter
    finger (80 um wide) and two halves, joined by an emitter bus at the far
    end, interleaved with two n+ base-contact fingers (30 um, 15 um gaps)
    that hang from a base bus at the near end.  Every part of the emitter is
    within 55 um of a base contact: the base current flows sideways under the
    emitter, and its voltage drop would otherwise turn off the middle of a
    wide emitter (current crowding at the edges).  onsemi builds the real
    part with a 'Perforated Emitter' instead - one large emitter with an array
    of holes for the base contact - which serves the same purpose.

    Vertical structure: p+ emitter (1e19, 5 um), n base (2e16 to 8 um, 1e16 to
    12 um: ~7 um of base under the emitter, for an f_T of a few MHz), p-
    collector drift 5e14 x 30 um (a punch-through design: the depletion
    reaches the substrate near 370 V, and at V_CB = 400 V the peak field is
    2.4e5 V/cm, just under the avalanche field of such silicon - an ideal
    BV_CBO a little above the 400 V rating), p+ substrate = collector
    contact at the bottom.  Open the Structure tab: the section
    plane starts as a top view (XZ, 1 um deep) that shows the two combs.

    Bias: V_CE = -5 V, V_BE = -0.75 V; the sweep is the base, -0.45 to
    -0.85 V (Gummel plot).  Simulated: hFE 44 and flat from nanoamps to
    about a milliamp per section, 42 at 3.8 mA, 35 at 17 mA and 17 at 39 mA,
    where the lightly doped collector goes into quasi-saturation (its ohmic
    drop forward-biases the collector junction: see the hole density in the
    drift region in the 3D Slicer).  Currents are per section: a 5 x 5 mm
    die - the area the datasheet's C_ob <= 500 pF at V_CB = 10 V allows - is
    ~450 sections, so 17 mA here is ~8 A and 39 mA ~17 A; the datasheet asks
    hFE 25-75 at 8 A (V_CE = 5 V) and >= 8 at 16 A.  Not modelled:
    second breakdown and self-heating (the SOA), AC; impact ionisation
    (V_CEO(sus)) is off - the Solver page switches it on - and f_T is the
    I-V tab's quasi-static estimate.  Heavy: ~20-30 s per bias point on two
    cores (a mesh 3x finer moves the currents by ~6 %, hFE by ~2 %)."""
    return _comb_bjt("pnp")

def T_rw_bjt_mj21194():
    """Si NPN power BJT, 250 V / 16 A / 250 W (MJ21194-like), comb structure.

    The complement of the MJ21193 template - the same comb section, layers
    and contacts with every doping type swapped: n+ emitter comb, p base,
    n- collector drift (5e14 x 30 um), n+ substrate.  The active base is
    doped higher (6e16 instead of 2e16): electrons cross a p base about
    2.5x faster than holes cross an n base, so the same base would give the
    NPN twice the gain - complementary pairs are matched by design like this.

    Bias: V_CE = 5 V, V_BE = 0.75 V; the sweep is the base, 0.45 to 0.80 V
    (Gummel plot).  Simulated: hFE 56 and flat up to ~20 mA per section
    (~10 A for the 5 x 5 mm die, ~450 sections), still 46 at 74 mA (~33 A):
    the n- drift conducts electrons ~3x better than the PNP's p- drift
    conducts holes, so quasi-saturation sets in at higher currents than in
    the PNP.
    Datasheet: hFE 25-75 at 8 A, V_CE = 5 V.  Not modelled: second
    breakdown, self-heating, AC (impact ionisation is off: Solver page).
    Heavy: ~30 s per bias point."""
    return _comb_bjt("npn")

def T_rw_ldo_lateral_pnp():
    """Lateral PNP pass transistor of a 1 A bipolar LDO regulator (LM2940-class), one emitter cell.

    Bipolar low-dropout regulators of the LM2940 class pass the load current
    through a PNP transistor, and in a junction-isolated bipolar process
    that is a large LATERAL PNP: many small round p emitters (0.5 mil =
    12.7 um across), each ringed by a p collector a few um away, in the
    n-epi, with an n+ buried layer under the array.  National
    Semiconductor's patents for such regulators describe 350 emitters, ~3 mA
    each, for 1 A with 0.5 V dropout - the LM2940's ratings.  The template
    is one emitter cell, simulated as its quarter (mirror planes x = 0 and
    z = 0 through the emitter centre), on the triangular-prism mesh - the
    outlines are true circles.  The section plane starts as a top view (XZ,
    1 um deep).

    Layers: p substrate (1e15); n-epi 3e15 x 10 um = the base; n+ buried layer
    (1e19, 8-11 um) - it lowers the base resistance and turns back the holes
    the emitter injects downwards, so few reach the substrate; p emitter
    (radius 6.35 um) and p collector ring (radius 11.35-21 um), 6e18 x 3 um
    (the NPN base diffusion), i.e. a 5 um lateral base; the base is
    contacted at the cell corner through an n+ sinker that reaches the
    buried layer (the NPN's collector reach-through) - with a shallow n+
    contact instead, the lightly doped epi between contact and buried layer
    debiases the emitter by tens of mV.

    Bias - an LDO at full load: base 0 V, emitter +0.85 V (V_in), collector
    2 V below the emitter (V_out), substrate (ground) at -5 V.  Run gives
    0.69 mA per quarter cell = 2.8 mA per emitter at beta 25: 1 A from 350
    emitters takes ~40 mA of base drive, the range of the LM2940's ground
    current at 1 A (30 mA typical, 45 mA maximum).  Beta falls steeply with
    current - 200 at 0.15 mA, 56 at 1.25 mA, 17 at 4.1 mA per emitter: high
    injection in the 3e15 base - which is why these regulators draw tens of
    mA at full load.  The sweep is the dropout: the collector from 2 V to
    0.05 V below the emitter at fixed base drive.  The current holds to
    within 6 % down to V_EC = 0.2 V, then the transistor saturates: the
    collector junction forward-biases, I_C falls by 23 % at 0.1 V and 60 %
    at 0.05 V, while the base current rises x4 and the substrate current
    x10 - the extra ground current every PNP LDO draws in dropout.  The
    datasheet's 0.5 V dropout at 1 A adds the metal, bond-wire and pin
    resistances to the ~0.15 V of the transistor itself.  Currents are per
    quarter cell (x4 per emitter, x1400 for 350 emitters).  The in-plane
    mesh is what matters here (currents within ~1 % and beta within ~4 % of
    a mesh with 2.6x the nodes); Run takes ~40 s on two cores, the sweep
    ~2 min."""
    Lx,Ly,Lz = 30000., 20000., 30000.; Nx,Ny,Nz = 80, 24, 80   # in-plane resolution matters, depth hardly
    Re,WB,Rc2,Rbc = 6350., 5000., 21000., 5000.
    yP,yEpi,yB0,yB1 = 3000., 10000., 8000., 11000.
    VE,VC = 0.85, 0.85-2.0
    emi=SM.Shape.circle("y",0.,0.,Re)
    regs=[
        Reg("Si",0,0,0,Lx,Ly,Lz,      "p",1e15,"p substrate"),
        Reg("Si",0,0,0,Lx,yEpi,Lz,    "n",3e15,"n-epi (base)"),
        Reg("Si",0,yB0,0,Lx,yB1,Lz,   "n",1e19,"n+ buried layer"),
        Reg("Si",0,0,0,Lx,yP,Lz,      "p",6e18,"p collector ring",shape=SM.Shape.circle("y",0.,0.,Rc2)),
        Reg("Si",0,0,0,Lx,yP,Lz,      "n",3e15,"n-epi (lateral base)",shape=SM.Shape.circle("y",0.,0.,Re+WB)),
        Reg("Si",0,0,0,Lx,yP,Lz,      "p",6e18,"p emitter",shape=emi),
        Reg("Si",0,0,0,Lx,yB0,Lz,     "n",1e19,"n+ sinker (base contact)",shape=SM.Shape.circle("y",Lx,Lz,Rbc)),
    ]
    w=0.6*Re                                      # emitter contact window (quarter)
    r0,r1=Re+WB+1500.,Rc2-1500.                   # collector windows: over the ring
    d0,d1=r0/np.sqrt(2)+200.,r1/np.sqrt(2)-200.
    fx=lambda a: a/Lx
    fz=lambda a: a/Lz
    cons=[
        con_part(2,0.,fx(w),0.,fz(w),0,VE,"Emitter"),
        con_part(2,fx(r0),fx(r1),0.,fz(2500.),0,VC,"Collector x",net="Collector"),
        con_part(2,fx(d0),fx(d1),fz(d0),fz(d1),0,VC,"Collector diagonal",net="Collector"),
        con_part(2,0.,fx(2500.),fz(r0),fz(r1),0,VC,"Collector z",net="Collector"),
        con_part(2,fx(Lx-0.6*Rbc),1.,fz(Lz-0.6*Rbc),1.,0,0.,"Base"),
        con_full(3,0,-5.,"Substrate"),
    ]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=1,ivS=VE-2.0,ivE=VE-0.05,ivN=21,ivnet="Collector",ivout="Collector",
                mesh="tri",extrude="y",cut="X",view=("XZ",1000.),
                dense_x=[Re,Re+WB,Rc2],dense_y=[yP,yB0,yB1,yEpi],dense_z=[Re,Re+WB,Rc2],
                desc="Lateral PNP pass transistor of a 1A bipolar LDO (LM2940-class) - round emitter cell, quarter; dropout sweep (heavy: ~40 s)")

# ── BJT effects: small 2-D sections that each show one non-ideal effect, with
#    variants for the A/B compare (I-V tab ▸ A/B compare… ▸ Variants) ──────
def _fx_bjt(NC=1e16,NB=1e17,tC=850.,Vbe=0.6,Vce=2.,emitter=True,base=True,ii=False):
    """The planar NPN of the 'NPN BJT' template (x across, y = depth): n+
    emitter at the top left, p+ extrinsic base at the top right, p base
    (0.25 um below the emitter), n collector tC thick on an n+ buried layer
    contacted at the bottom.  emitter = False leaves the emitter out (no
    region, no contact: the collector-base diode); base = False leaves the
    base contact out (the base region floats)."""
    Lx,Lz=2000.,200.; yB=450.; yBL=yB+tC; Ly=yBL+300.
    Ny=70 if tC<=1000 else 90
    regs=[Reg("Si",0,0,0,Lx,Ly,Lz,      "n",NC,  f"n collector ({NC:.0e})"),
          Reg("Si",0,yBL,0,Lx,Ly,Lz,    "n",1e19,"n+ buried layer"),
          Reg("Si",0,0,0,Lx,yB,Lz,      "p",NB,  f"p base ({NB:.0e})")]
    if emitter: regs.append(Reg("Si",0,0,0,900,200,Lz,"n",2e19,"n+ emitter"))
    regs.append(Reg("Si",1400,0,0,Lx,200,Lz,"p",1e19,"p+ extrinsic base"))
    cons=[]
    if emitter: cons.append(con_part(2,0.,900/Lx,0.,1.,0,0.0,"Emitter"))
    if base: cons.append(con_part(2,1400/Lx,1.,0.,1.,0,Vbe,"Base"))
    cons.append(con_full(3,0,Vce,"Collector"))
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=52,Ny=Ny,Nz=4,regs=regs,cons=cons,
                dense_x=[900.,1400.],dense_y=[200.,yB,yBL],dense_z=[],
                models=M_DEFAULT|(M_II if ii else 0),cut="Y")

def _kirk_bjt(NC):
    t=_fx_bjt(NC=NC,Vbe=0.6,Vce=2.)
    t.update(ivS=0.6,ivE=1.1,ivN=26,ivnet="Base",ivout="Collector",
             desc=f"Kirk effect: NPN Gummel plot, collector {NC:.0e} cm^-3 - f_T and beta vs I_C (I-V tab, BJT panel)")
    return t
def T_fx_kirk():
    """BJT effects: Kirk effect - f_T and gain against collector current.

    The planar NPN of the 'NPN BJT' template with a 0.85 um n collector
    (1e16 cm^-3) on its n+ buried layer; V_CE = 2 V, the sweep is the base
    from 0.6 to 1.1 V (a Gummel plot).  The I-V tab's third panel shows the
    current gain beta = I_C/I_B and the quasi-static transit frequency
    f_T = g_m / (2 pi C_in) against I_C (C_in = dQ/dV_BE: the change of the
    holes stored in the device).  At low current f_T rises with I_C (the
    junction capacitances charge faster); it peaks at 6.3 GHz near I_C =
    1.2e-5 A per cell (~6.7e3 A/cm2 over the emitter contact) and then falls:
    the injected electrons outnumber the collector doping, the field at the
    base-collector junction collapses and the base widens into the collector
    (Kirk effect: base push-out at J_K ~ q v_sat N_C = 1.6e4 A/cm2 for 1e16),
    together with high injection in the base.  Beta falls from 36 to 2 over
    the same range.  See the holes spread into the collector in the 3D
    Slicer (log10(p)) at the last sweep point.

    Variants (A/B compare): the same transistor with a 1e17 collector - its
    f_T peaks at 11.5 GHz near 1.6e-5 A (9e3 A/cm2): a heavier collector
    pushes the Kirk effect to higher current (at the price of a lower
    breakdown voltage and a larger collector capacitance).  Capture the two
    with 'Variants → A / → B', then Run A and B.  ~25-40 s per sweep."""
    return _kirk_bjt(1e16)

def _crowd_bjt(nf):
    """Emitter-crowding section (x across, y depth, 2-D): total emitter
    width 20 um as one stripe (nf = 1) or nf narrow fingers, with p+ base
    contacts beside every stripe; same width, layers and doping."""
    Lx,Ly,Lz=43000.,2000.,1000.
    yE,yB,yX,yC=150.,350.,300.,1500.
    if nf==1:
        bases=[(0.,10500.),(32500.,Lx)]; ems=[(11500.,31500.)]
    else:
        w=20000./nf; bases=[]; ems=[]; x=0.
        bw=(Lx-20000.-2*nf*1000.)/(nf+1)
        for k in range(nf):
            bases.append((x,x+bw)); x+=bw+1000.; ems.append((x,x+w)); x+=w+1000.
        bases.append((x,Lx))
    regs=[Reg("Si",0,0,0,Lx,Ly,Lz,"n",3e16,"n collector (3e16)"),
          Reg("Si",0,yC,0,Lx,Ly,Lz,"n",1e19,"n+ substrate"),
          Reg("Si",0,0,0,Lx,yB,Lz,"p",1e17,"p base (1e17, ~10 kOhm/sq under the emitter)")]
    for k,(a,b) in enumerate(ems): regs.append(Reg("Si",a,0,0,b,yE,Lz,"n",2e19,f"n+ emitter {k+1}"))
    for k,(a,b) in enumerate(bases): regs.append(Reg("Si",a,0,0,b,yX,Lz,"p",1e19,f"p+ base {k+1}"))
    cons=[con_part(2,a/Lx,b/Lx,0.,1.,0,0.0,f"Emitter {k+1}",net="Emitter") for k,(a,b) in enumerate(ems)]
    cons+=[con_part(2,(a+500.)/Lx if a>0 else 0.,(b-500.)/Lx if b<Lx else 1.,0.,1.,0,0.6,f"Base {k+1}",net="Base")
           for k,(a,b) in enumerate(bases)]
    cons.append(con_full(3,0,2.0,"Collector"))
    edges=sorted({v for ab in ems+bases for v in ab if 0<v<Lx})
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=150,Ny=48,Nz=2,regs=regs,cons=cons,
                ivS=0.6,ivE=0.98,ivN=20,ivnet="Base",ivout="Collector",prof="Emitter",
                dense_x=edges,dense_y=[yE,yX,yB,yC],dense_z=[],cut="X",models=M_DEFAULT,
                desc=("Emitter current crowding: one 20 um emitter" if nf==1 else
                      f"Emitter current crowding: {nf} x {20/nf:g} um emitter fingers")+
                     " - Gummel plot; Current tab ▸ Contact = Emitter")
def T_fx_crowding():
    """BJT effects: emitter current crowding - one wide emitter vs narrow fingers.

    A 2-D NPN section 43 um wide with 20 um of emitter, as ONE stripe with a
    p+ base contact on each side.  The base current reaches the middle of
    the emitter sideways through the thin p base under it (0.2 um, 1e17:
    ~10 kOhm/sq, a 'pinched' base); its voltage drop lowers V_BE in the
    middle, so at high current the emitter injects mainly at its edges -
    emitter current crowding.  The sweep is the base (0.6 to 0.98 V,
    V_CE = 2 V).  Open the Current tab with 'Contact' = Emitter (set by the
    template): the 'Current under a contact' panel shows the current
    density across the emitter - flat at low current, rising towards the
    edges once the lateral base drop reaches a few kT/q (J_B ~ 5 A/cm2).
    At the last point (0.98 V) the middle of the stripe carries 1.4 % of the
    current density at its edges (J max / mean 12).

    Variants (A/B compare): the same 20 um of emitter as four 5 um fingers
    with a base contact between every two (the base drop falls with the
    square of the width).  Run both: the Gummel plots part at high current -
    at 0.98 V the fingers deliver 3.5x the collector current of the single
    stripe (1.3x at 0.70 V, the same at 0.6 V), because the middle of the
    wide emitter is turned off; each finger crowds far less (centre / edge
    0.17 at 0.98 V, J max / mean 3.5).  This is why power and RF transistors
    use comb (interdigitated) or perforated emitters (see the MJ21193 /
    MJ21194 templates).  ~1 min per sweep."""
    return _crowd_bjt(1)

def _early_bjt(NB):
    t=_fx_bjt(NC=1e16,NB=NB,Vbe=0.75,Vce=0.)
    t.update(ivS=0.,ivE=5.,ivN=26,ivnet="Collector",ivout="Collector",
             desc=f"Early effect: NPN output curve I_C(V_CE) at V_BE = 0.75 V, base {NB:.0e} cm^-3")
    return t
def T_fx_early():
    """BJT effects: Early effect - output curve and Early voltage.

    The planar NPN with a light p base (5e16 cm^-3, 0.25 um below the
    emitter) at a fixed V_BE = 0.75 V; the sweep is the collector, 0 to 5 V
    (output characteristic).  Past saturation (V_CE < ~0.3 V) the collector
    current keeps rising: the base-collector depletion region widens with
    V_CB and eats into the neutral base, so the electrons cross a thinner
    base (base-width modulation).  The I-V tab fits the flat part of the
    curve and reports the Early voltage V_A = I_C / g_o - V_CE (the dotted
    line meets I = 0 at V = -V_A): about 6 V here, with beta ~ 90 at
    V_CE = 2 V - I_C grows by 85 % from 0.2 to 5 V.

    Variants (A/B compare): base 5e16 vs 2e17 cm^-3 - the heavier base is
    barely depleted, so its V_A is ~42 V (I_C +13 % over the same range), but
    its beta falls to ~17 and its I_C to a sixth: fewer electrons get across
    the heavier base.  Every BJT design trades gain against Early voltage
    this way; the HBT template shows the way out.  ~25 s per sweep."""
    return _early_bjt(5e16)

def _aval_diode(ii):
    Lx,Lz=200.,200.; Wp,Wn,Wnp=1000.,4000.,500.; Ly=Wp+Wn+Wnp
    regs=[Reg("Si",0,0,0,Lx,Ly,Lz,"n",1e16,"n (1e16)"),
          Reg("Si",0,0,0,Lx,Wp,Lz,"p",1e19,"p+ anode"),
          Reg("Si",0,Wp+Wn,0,Lx,Ly,Lz,"n",1e19,"n+ cathode")]
    cons=[con_full(2,0,0.,"Anode"),con_full(3,0,0.,"Cathode")]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=3,Ny=260,Nz=3,regs=regs,cons=cons,
                ivc=0,ivS=0.,ivE=-56.,ivN=57,bv_thr=0.,cut="Y",
                dense_x=[],dense_y=[Wp,Wp+Wn],dense_z=[],models=M_DEFAULT|(M_II if ii else 0),
                desc="Avalanche breakdown: Si p+/n (1e16) diode, reverse sweep to -56 V"+
                     ("" if ii else " - impact ionisation OFF"))
def T_fx_avalanche_diode():
    """Avalanche breakdown: Si p+/n junction (BV ~ 52 V).

    An abrupt p+ (1e19) / n (1e16, 4 um) / n+ diode, 1-D, swept in reverse
    to -56 V with impact ionisation on (Solver page: Chynoweth law with the
    van Overstraeten - de Man coefficients).  The leakage current is flat
    (below the current resolution, grey) until the multiplication takes off
    a few volts below breakdown; there the solver stops converging, and the
    I-V tab reports BV where 1/I, extrapolated from the last converged
    points, reaches zero: ~52 V.  Past breakdown the current jumps to a
    branch held back only by the series resistance and the space charge of
    the avalanche carriers.  Theory: the
    ionisation integral of the simulated field reaches 1 at 51.9 V, and
    Baliga's closed form for silicon gives 5.34e13 N^-3/4 = 53.4 V.  The
    3D Slicer quantity 'log10 G avalanche' shows where the pairs are made
    (the high-field part of the depletion region).

    Variants (A/B compare): the same diode with impact ionisation off - its
    current never runs away (no breakdown at any voltage): the avalanche is
    the model, not the field.  See validate.py section 17 for the checks
    behind these numbers."""
    return _aval_diode(True)

def _tr_pin(tau=1e-6):
    """Si PiN power rectifier, ~600 V class, quasi-1-D (vertical along y): p+
    anode 5 um (1e19), n- drift 60 um (1e14), n+ cathode 5 um (1e19); the cell
    is 1 um x 1 um, the die 10 mm^2 (Sweep page: Power device), SRH lifetime
    tau (Solver page: background tau0)."""
    Lx,Lz=1000.,1000.; Ly=70000.
    regs=[Reg("Si",0,0,0,Lx,Ly,Lz,"n",1e14,"n- drift"),
          Reg("Si",0,0,0,Lx,5000.,Lz,"p",1e19,"p+ anode"),
          Reg("Si",0,65000.,0,Lx,Ly,Lz,"n",1e19,"n+ cathode")]
    cons=[con_full(2,0,0.,"Anode"),con_full(3,0,0.,"Cathode")]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=2,Ny=120,Nz=2,regs=regs,cons=cons,
                ivc=0,ivS=-100.,ivE=1.2,ivN=41,bv_thr=0.,cut="Y",
                dense_x=[],dense_y=[5000.,65000.],dense_z=[],tau0=tau,power=dict(area=10.))
def T_tr_pin_rectifier():
    """Time domain: a Si PiN rectifier on a sine source - reverse recovery
    against frequency.

    A 600 V PiN diode (10 mm^2, lifetime 1 us) in series with 10 ohm across
    a +-100 V sine (Sweep page: Transient).  While it conducts (~10 A) the
    n- drift region fills with an electron-hole plasma - about tau x I_F of
    stored charge.  When the source reverses, that charge must be swept out
    (and recombine) before the junction can block: the current runs negative
    - the reverse-recovery spike.  At 1 kHz it is invisible (a clean
    half-wave), at 100 kHz a spike of a few amperes at every turn-off, at
    1 MHz the half period (0.5 us) is shorter than the lifetime and the diode
    conducts through most of the negative half-wave: it no longer rectifies
    (eta, the Transient tab's rectification ratio, drops from 1 to ~0.3).
    Try the frequency on the Sweep page, or the lifetime (Solver page,
    background tau0: 1e-7 = a fast-recovery diode).  The time slider puts any
    moment of the run into the other tabs: watch the plasma in Bands / 3D
    Slicer (log n, log p) being extracted.  Compare devices → Examples ▾ →
    'PiN rectifier: frequency × lifetime' has the 3 x 3 grid."""
    t=_tr_pin(1e-6)
    t.update(run="transient",tran=dict(tgt="Anode",wave=dict(kind="sine",v0=-100.,v1=100.,f=1e5,td=0.),
                                       circ=dict(kind="RL",R=10.,L=0.),periods=3.,rtol=1e-3),
             desc="Time domain: Si PiN rectifier (600 V, 10 mm², τ = 1 µs) on a ±100 V sine through 10 Ω - "
                  "reverse recovery against frequency")
    return t
def T_tr_pin_switching():
    """Time domain: reverse recovery of a Si PiN diode - t_rr, Q_rr, I_RM.

    The same 600 V PiN diode (10 mm^2, lifetime 1 us) carries ~10 A forward
    (20 V through 1.9 ohm), then the source ramps to -300 V in 3.2 us: the
    current falls at di/dt ~ -50 A/us (dV/dt over R).  It falls linearly
    through zero, the stored plasma keeps the diode conducting backwards
    (t_a, to the peak reverse current I_RM), then the junction recovers and
    the current decays (t_b) while the voltage swings to the supply.  The
    Transient tab reports t_rr (IEC 60747-2: through 90 % and 25 % of I_RM),
    Q_rr, I_RM and the softness t_b/t_a.  Shorter lifetime (Solver page,
    tau0 1e-7): a faster and smaller recovery but a higher forward voltage -
    the trade-off of every fast-recovery diode.  A series inductance (L on
    the Sweep page) gives the inductive turn-off of a double-pulse test: a
    snappy recovery then kicks the voltage far beyond the supply (L di/dt;
    with impact ionisation off nothing clamps it)."""
    t=_tr_pin(1e-6)
    t.update(run="transient",tran=dict(tgt="Anode",wave=dict(kind="step",v0=20.,v1=-300.,td=2e-7,tr=3.2e-6),
                                       circ=dict(kind="RL",R=1.9,L=0.),t_end=6e-6,rtol=1e-3),
             desc="Time domain: reverse recovery of a Si PiN diode (600 V, 10 mm², τ = 1 µs): 10 A, then the "
                  "source ramps to −300 V (−50 A/µs) - t_rr, Q_rr, I_RM")
    return t
def T_tr_pin_smoothing():
    """Time domain: a half-wave rectifier with a smoothing capacitor -
    stabilized cycles.

    The same 600 V PiN diode (10 mm^2, lifetime 1 us) on a +-100 V, 100 kHz
    sine through 5 ohm charges a 5 uF capacitor with 200 ohm across it (the
    load; Sweep page: Transient, C and R_load).  The capacitor starts
    discharged, and it discharges into the load with R_load C = 1 ms = 100
    periods: the first cycles are a start-up - the diode carries large
    charging currents and the load voltage creeps up cycle after cycle.
    'Stabilized cycles' (on here) runs until a cycle repeats the one before
    to 1e-3 and reports the numbers, plot and maps of that periodic state:
    the capacitor's slow approach is extrapolated (Aitken, from its voltage
    at the cycle ends), so it takes ~15 cycles where plain cycling needs
    ~85.  In the periodic state the diode conducts only in short pulses near
    the source's peaks (the load voltage, ~79 V, plus the forward drop and
    the 5 ohm), and every turn-off is a reverse recovery that pulls Q_rr back
    out of the capacitor - part of the ~0.9 V ripple.  The Transient tab
    shades the stabilized cycles; 'only the stabilized cycles' hides the
    start-up.  Switch Stabilized cycles off (and set the periods) to watch
    the start-up itself."""
    t=_tr_pin(1e-6)
    t.update(run="transient",tran=dict(tgt="Anode",wave=dict(kind="sine",v0=-100.,v1=100.,f=1e5,td=0.),
                                       circ=dict(kind="RL",R=5.,L=0.,C=5e-6,Rp=200.),periods=10.,rtol=1e-3,
                                       steady=dict(on=True,tol=1e-3,max=100,out=1)),
             desc="Time domain: half-wave rectifier with a smoothing capacitor - the Si PiN (600 V, 10 mm², τ = 1 µs) "
                  "on a ±100 V, 100 kHz sine through 5 Ω into 5 µF ∥ 200 Ω: stabilized cycles (V_load, ripple)")
    return t

def _bv_bjt(mode):
    t=_fx_bjt(NC=1e16,NB=1e17,tC=3000.,Vbe=0.,Vce=0.,ii=True,emitter=(mode!="cbo"))
    t.update(Nx=40,Nz=3,ivS=0.,ivE=60.,ivN=31,ivnet="Collector",ivout="Collector",bv_thr=0.,
             ivfloat="Base" if mode=="ceo" else None,
             desc={"cbo":"BV_CBO: the collector-base junction alone (emitter left out)",
                   "ces":"BV_CES: NPN collector sweep, base shorted to the emitter",
                   "ceo":"BV_CEO: NPN collector sweep, base open (floating, I = 0)"}[mode]+" - impact ionisation on")
    return t
def T_fx_bv_bjt():
    """Avalanche breakdown: NPN BV_CBO, BV_CES and BV_CEO.

    The planar NPN with a thick (3 um, 1e16 cm^-3) collector, impact
    ionisation on, the collector swept from 0 to 60 V in 2 V steps.  Three
    variants (A/B compare: pick two) differ only in what the base and
    emitter do:
    - BV_CES (this one): the base shorted to the emitter, both at 0 V.  The
      holes the avalanche makes flow out to the base contact - sideways
      under the emitter, through the thin base - and the voltage they drop
      there turns the emitter edge on: the transistor amplifies the
      multiplication, and the current runs away at ~34 V.
    - BV_CEO: the base open (a floating terminal, I = 0 - the Sweep page's
      'Floating terminal').  All the holes go into the base, forward-bias
      the emitter and return multiplied by the transistor's gain: the
      current runs away once M = 1 + 1/beta, at ~21 V (between 20 and 22 V,
      the base floating up to 0.9 V) - close to Miller's estimate
      BV_CBO / beta^(1/n) with beta ~ 40, n ~ 4.
    - BV_CBO: the collector-base junction on its own (the emitter left out,
      as an open emitter carries no current): ~56 V - a little above the
      52 V of the p+/n diode template, as the 1e17 base takes a share of
      the voltage.
    BV_CBO > BV_CES > BV_CEO: the order of every bipolar transistor's
    voltage ratings.  Below breakdown the leakage of this small section is
    under the current resolution (grey points); the open base's voltage is
    drawn on the semi-log panel's right axis.  ~0.5-2 min per variant, most
    of it in the failed points at breakdown."""
    return _bv_bjt("ces")

def T_rw_mosfet_irlz44n():
    """Si logic-level power MOSFET, 55 V / 47 A class (IRLZ44N-like).
    One planar VDMOS half-cell with a JFET window. Epi Nd=8e15 cm^-3, 4.5 um
    -> BV_ideal ~ 63 V (margin over the 55 V rating, as in real parts).
    Gate work function 4.1 eV (n+ poly) gives a logic-level Vth."""
    Lx,Ly,Lz = 4000., 8000., 400.; Nx,Ny,Nz = 44, 150, 4
    body_d, src_d, sub_top = 1200., 300., 6000.
    src_w, tap_w, jfet_hw  = 800., 300., 600.
    bx1_L = Lx/2. - jfet_hw; bx0_R = Lx/2. + jfet_hw
    regs=[
        Reg("Si",0,0,0,Lx,Ly,Lz,                    "n",8e15, "n epi (55V)"),
        Reg("Si",0,0,0,bx1_L,body_d,Lz,             "p",2e17, "p-body L"),
        Reg("Si",bx0_R,0,0,Lx,body_d,Lz,            "p",2e17, "p-body R"),
        Reg("Si",0,sub_top,0,Lx,Ly,Lz,              "n",5e19, "n+ substrate"),
        Reg("Si",0,0,0,tap_w,src_d,Lz,              "p",1e19, "p+ tap L"),
        Reg("Si",Lx-tap_w,0,0,Lx,src_d,Lz,          "p",1e19, "p+ tap R"),
        Reg("Si",tap_w,0,0,tap_w+src_w,src_d,Lz,    "n",1e20, "n+ source L"),
        Reg("Si",Lx-tap_w-src_w,0,0,Lx-tap_w,src_d,Lz,"n",1e20,"n+ source R"),
    ]
    sf=(src_w+tap_w)/Lx
    cons=[
        con_part(2, 0., sf,                        0.,1., 0, 0.,  "Source-L"),
        con_part(2, 1.-sf, 1.,                     0.,1., 0, 0.,  "Source-R"),
        con_part(2, (tap_w+src_w-200)/Lx, (bx1_L+200)/Lx, 0.,1., 2, 5., "Gate-L", 4.1, tox=40.),
        con_part(2, (bx0_R-200)/Lx, (Lx-tap_w-src_w+200)/Lx, 0.,1., 2, 5., "Gate-R", 4.1, tox=40.),
        con_full(3, 0, 2., "Drain"),
    ]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=4,ivS=0.,ivE=10.,ivN=21,
                dense_x=[],dense_y=[],dense_z=[],
                desc="Si logic-level power MOSFET 55V (IRLZ44N-like) planar VDMOS cell")

def T_rw_mosfet_irlz44n_diffused():
    """The IRLZ44N-like VDMOS cell with diffused, self-aligned p-body and n+
    source (Regions page: doping profiles) instead of boxes.  Both are
    implanted through the same mask edge - the gate poly edge - and driven
    in: the p-body (Gaussian, 8e17 at the surface, Lv 570 nm: junction
    ~1.22 um deep) spreads 0.8 Lv sideways, the shallow n+ source (1e20,
    Lv 120 nm: ~0.3 um) much less, and the channel is the difference of the
    two lateral diffusions at the surface (~0.55 um).  Its doping falls from
    ~2e17 at the source to the epi's level at the JFET window: the threshold
    is set by the source end, V_GS(th) ~1.3 V at 250 uA per die (datasheet
    1.0-2.0 V; the box version's uniform 2e17 gives ~2 V), and R_on,sp at
    V_GS 10 V is ~0.85 mOhm cm2 against the box version's 1.16 - its channel
    is lightly doped where it meets the drift region, as in real DMOS.  The
    epi, substrate, p+ taps, JFET window (1.2 um at the surface) and gate
    oxide are those of the box version, which stays as its A/B twin."""
    Lx,Ly,Lz = 4000., 8000., 400.; Nx,Ny,Nz = 44, 150, 4
    sub_top, tap_w, tap_d = 6000., 300., 300.
    xm = 650.                     # mask (poly) edge: the p-body reaches 0.8*570*erfinv(0.98) = 750 nm further
    regs=[
        Reg("Si",0,0,0,Lx,Ly,Lz,                    "n",8e15, "n epi (55V)"),
        Reg("Si",0,sub_top,0,Lx,Ly,Lz,              "n",5e19, "n+ substrate"),
        Reg("Si",0,0,0,tap_w,tap_d,Lz,              "p",1e19, "p+ tap L"),
        Reg("Si",Lx-tap_w,0,0,Lx,tap_d,Lz,          "p",1e19, "p+ tap R"),
    ]
    imps=[
        Implant("p",8e17,"y0",0.,xm,0.,1e9,"gauss",570.,0.,0.8,"p-body L (diffused)"),
        Implant("p",8e17,"y0",Lx-xm,Lx,0.,1e9,"gauss",570.,0.,0.8,"p-body R (diffused)"),
        Implant("n",1e20,"y0",tap_w,xm,0.,1e9,"gauss",120.,0.,0.8,"n+ source L"),
        Implant("n",1e20,"y0",Lx-xm,Lx-tap_w,0.,1e9,"gauss",120.,0.,0.8,"n+ source R"),
    ]
    cons=[
        con_part(2, 0., 800./Lx,                 0.,1., 0, 0.,  "Source-L"),
        con_part(2, 1.-800./Lx, 1.,              0.,1., 0, 0.,  "Source-R"),
        con_part(2, 800./Lx, 1600./Lx,           0.,1., 2, 5., "Gate-L", 4.1, tox=40.),
        con_part(2, 2400./Lx, 3200./Lx,          0.,1., 2, 5., "Gate-R", 4.1, tox=40.),
        con_full(3, 0, 2., "Drain"),
    ]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,implants=imps,
                ivc=4,ivS=0.,ivE=10.,ivN=21,
                dense_x=[],dense_y=[],dense_z=[],
                desc="Si power MOSFET 55V (IRLZ44N-like), diffused p-body and n+ source (doping profiles)")

def T_rw_superjunction_600v():
    """Si superjunction MOSFET, 600 V class (CoolMOS-like), half cell.
    x=0 is the centre of an n pillar, x=Lx the centre of a p pillar. The
    drift is charge-balanced n and p pillars (Nd*Wn = Na*Wp, 3e15 x 3 um
    each): they deplete laterally, so the vertical field is nearly uniform and
    a 40 um drift holds 600 V with ~1/5 the on-resistance of a conventional
    design. The p-body sits on the p pillar; the n pillar reaches the surface
    (JFET region) where the gate-induced channel ends."""
    Lx,Ly,Lz = 6000., 44000., 400.; Nx,Ny,Nz = 44, 170, 4
    pill_d, body_d, src_d, sub_top = 41500., 1500., 300., 42000.
    body_x0, src_x0, src_x1 = 2000., 2400., 3400.
    regs=[
        Reg("Si",0,0,0,Lx,Ly,Lz,               "n",3e15, "n pillar"),
        Reg("Si",3000,0,0,Lx,pill_d,Lz,        "p",3e15, "p pillar (charge bal.)"),
        Reg("Si",body_x0,0,0,Lx,body_d,Lz,     "p",2e17, "p-body"),
        Reg("Si",0,sub_top,0,Lx,Ly,Lz,         "n",5e19, "n+ substrate"),
        Reg("Si",src_x0,0,0,src_x1,src_d,Lz,   "n",1e20, "n+ source"),
        Reg("Si",src_x1,0,0,Lx,src_d,Lz,       "p",1e19, "p+ body tap"),
    ]
    cons=[
        con_part(2, src_x0/Lx, 1.,          0.,1., 0, 0.,  "Source"),
        con_part(2, 0., (src_x0+200)/Lx,    0.,1., 2, 10., "Gate", 4.1, tox=80.),
        con_full(3, 0, 1., "Drain"),
    ]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=2,ivS=0.,ivE=4.,ivN=17,
                dense_x=[body_x0,src_x0,src_x1,3000.],dense_y=[0.,src_d,body_d,sub_top],dense_z=[],
                desc="Si superjunction MOSFET 600V (CoolMOS-like) - charge-balanced pillars, half cell")

def T_rw_igbt_1200v():
    """Si field-stop trench IGBT, 1200 V / 40 A class (IKW40N120-like).
    n- base 1.5e14 cm^-3 x 105 um -> BV_ideal ~ 1245 V. The thin n buffer
    (field stop) lets the field terminate before reaching the collector,
    which is how modern 1200 V IGBTs stay much thinner than a non-punch-
    through design would need.  The collector is a lightly doped
    'transparent' p layer (3e17), as in field-stop IGBTs: it limits the hole
    injection efficiency, trading V_CE(sat) for switching loss.
    On-state current is several times a real part's (no inversion-layer
    mobility degradation, long lifetime); the plasma-dominated solve is the
    slowest in the library and stops converging near V_CE ~ 2 V."""
    Lx,Ly,Lz = 6000., 115000., 400.; Nx,Ny,Nz = 36, 200, 3
    body_d, src_d = 3000., 400.
    buf_top, coll_top = 111000., 114000.
    tw = 700.; tx0, tx1 = Lx/2.-tw, Lx/2.+tw; td = 5000.
    regs=[
        Reg("Si",0,0,0,Lx,Ly,Lz,            "n",1.5e14,"n- base (1200V)"),
        Reg("Si",0,buf_top,0,Lx,coll_top,Lz,"n",1e16,  "n buffer (field stop)"),
        Reg("Si",0,coll_top,0,Lx,Ly,Lz,     "p",3e17,  "p collector (transparent)"),
        Reg("Si",0,0,0,Lx,body_d,Lz,        "p",2e17,  "p-body"),
        Reg("Si",0,0,0,tx0,src_d,Lz,        "n",1e20,  "n+ emitter L"),
        Reg("Si",tx1,0,0,Lx,src_d,Lz,       "n",1e20,  "n+ emitter R"),
        Reg("Si",0,0,0,700,src_d,Lz,        "p",1e19,  "p+ tap L"),
        Reg("Si",Lx-700,0,0,Lx,src_d,Lz,    "p",1e19,  "p+ tap R"),
        Reg("SiO2",tx0,0,0,tx1,td,Lz,       "i",0.,    "trench oxide"),
    ]
    tox=100.
    cons=[
        con_part(2, 0., tx0/Lx,      0.,1., 0, 0.,  "Emitter-L"),
        con_part(2, tx1/Lx, 1.,      0.,1., 0, 0.,  "Emitter-R"),
        con_box(tx0+tox,0.,0.,tx1-tox,td-tox,Lz,(Lx,Ly,Lz), 2, 15., "Trench gate (n+ poly)", 4.1),
        con_full(3, 0, 1.5, "Collector"),
    ]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=3,ivS=0.,ivE=1.8,ivN=19,
                dense_x=[tx0,tx0+100.,tx1-100.,tx1],dense_y=[src_d,body_d,td-100.,td],dense_z=[],
                desc="Si field-stop trench IGBT 1200V (IKW40N120-like) - oxide trench, buried gate (heavy: ~20 s with the auto solver, minutes with the Gummel loop)")

def T_rw_sic_mosfet_900v():
    """4H-SiC planar power MOSFET, 900 V / 65 mOhm class (C3M0065090D-like).
    Drift 1.8e16 cm^-3 x 8.5 um -> BV_ideal ~ 930 V. Note how much thinner
    and more heavily doped the drift is than a Si device of the same rating:
    that is the 10x critical-field advantage of SiC.
    Needs V_GS ~ 15-18 V because the SiC/oxide channel mobility is low: the
    surface model (Solver page: Lombardi, with Coulomb scattering on the
    trapped interface charge) and NO-annealed band-tail interface traps
    (D_edge 1.5e13) bring the channel to ~30 cm^2/Vs.  Die: the active area
    (3.3 mm^2) puts R_DS(on) at the datasheet's 65 mOhm at 25 C and V_GS 15 V
    with the 350 um substrate (0.70 mOhm cm^2) outside the cell; at 150 C it
    comes out ~1.5x (datasheet 90 mOhm, x1.38) - the drift region's mobility
    falls as T^-2.4, the channel's hardly changes.  The output sweep takes a
    few minutes: towards saturation the trapped interface charge and the
    field-dependent channel mobility make the solver take small steps."""
    Lx,Ly,Lz = 4000., 11500., 400.; Nx,Ny,Nz = 44, 130, 4
    body_d, src_d, sub_top = 800., 300., 9500.
    src_w, tap_w, jfet_hw  = 700., 300., 600.
    bx1_L = Lx/2.-jfet_hw; bx0_R = Lx/2.+jfet_hw
    regs=[
        Reg("4H-SiC",0,0,0,Lx,Ly,Lz,                     "n",1.8e16,"n drift (900V)"),
        Reg("4H-SiC",0,0,0,bx1_L,body_d,Lz,              "p",1e17,  "p-body L"),
        Reg("4H-SiC",bx0_R,0,0,Lx,body_d,Lz,             "p",1e17,  "p-body R"),
        Reg("4H-SiC",0,sub_top,0,Lx,Ly,Lz,               "n",1e19,  "n+ substrate"),
        Reg("4H-SiC",0,0,0,tap_w,src_d,Lz,               "p",1e19,  "p+ tap L"),
        Reg("4H-SiC",Lx-tap_w,0,0,Lx,src_d,Lz,           "p",1e19,  "p+ tap R"),
        Reg("4H-SiC",tap_w,0,0,tap_w+src_w,src_d,Lz,     "n",1e20,  "n+ source L"),
        Reg("4H-SiC",Lx-tap_w-src_w,0,0,Lx-tap_w,src_d,Lz,"n",1e20, "n+ source R"),
    ]
    sf=(src_w+tap_w)/Lx
    cons=[
        con_part(2, 0., sf,                              0.,1., 0, 0.,  "Source-L"),
        con_part(2, 1.-sf, 1.,                           0.,1., 0, 0.,  "Source-R"),
        con_part(2, (tap_w+src_w-200)/Lx, (bx1_L+200)/Lx,    0.,1., 2, 18., "Gate-L", 4.1, tox=50.),
        con_part(2, (bx0_R-200)/Lx, (Lx-tap_w-src_w+200)/Lx, 0.,1., 2, 18., "Gate-R", 4.1, tox=50.),
        con_full(3, 0, 2., "Drain"),
    ]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=4,ivS=0.,ivE=10.,ivN=21,
                dense_x=[],dense_y=[],dense_z=[],
                models=M_DEFAULT|M_LB,
                defects=[SD.Defect("Interface traps 4H-SiC/SiO2: band tail",dit=1.5e13,
                                   label="NO-annealed interface (band tail)")],
                power=dict(area=3.3,rsp=0.70,rpkg=0.),
                desc="4H-SiC planar MOSFET 900V/65mOhm (C3M0065090D-like)")

def T_rw_sic_jbs_1200v():
    """4H-SiC Junction Barrier Schottky rectifier, 1200 V (C4D-class).
    Drift 1.2e16 cm^-3 x 12 um -> BV_ideal ~ 1400 V. The p+ grid pinches off
    the Schottky region under reverse bias, so leakage is far below a plain
    Schottky while forward drop stays Schottky-like (no minority injection,
    hence essentially zero reverse-recovery charge).  The anode is one net:
    Schottky metal (phi_m 5.0 eV, phi_B 1.2 eV) on the n- surface between the
    grid stripes, ohmic contacts on the p+ stripes."""
    Lx,Ly,Lz = 4000., 14500., 500.; Nx,Ny,Nz = 40, 130, 4
    sub_top, pp_d, pp_w = 12000., 500., 500.
    regs=[Reg("4H-SiC",0,0,0,Lx,Ly,Lz,          "n",1.2e16,"n drift (1200V)"),
          Reg("4H-SiC",0,sub_top,0,Lx,Ly,Lz,    "n",5e18,  "n+ substrate")]
    cxs=(700., 2000., 3300.)
    for cx in cxs:
        regs.append(Reg("4H-SiC",cx-pp_w/2,0,0,cx+pp_w/2,pp_d,Lz,
                        "p",1e18,f"p+ JBS grid @{cx:.0f}nm"))
    # anode net: Schottky metal (phi_m 5.0 eV -> phi_B 1.2 eV) on the n-
    # surface, ohmic contacts on the p+ grid
    edges=[0.]+[e for cx in cxs for e in (cx-pp_w/2,cx+pp_w/2)]+[Lx]
    cons=[con_part(2,edges[k]/Lx,edges[k+1]/Lx,0.,1.,1,0.,f"Schottky Anode {k//2+1}",5.00,net="Anode")
          for k in range(0,len(edges),2)]
    cons+=[con_part(2,(cx-pp_w/2)/Lx,(cx+pp_w/2)/Lx,0.,1.,0,0.,f"p+ ohmic {k+1}",net="Anode")
           for k,cx in enumerate(cxs)]
    cons.append(con_full(3,0,0.,"Cathode"))
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=0,ivS=-1400.,ivE=2.,ivN=33,bv_thr=0.05,
                dense_x=[],dense_y=[],dense_z=[],
                desc="4H-SiC JBS rectifier 1200V (C4D-class) - phi_B~1.2 eV")

def T_rw_gan_hemt_rf():
    """GaN RF power HEMT, 28 V / 10 W class (CGH40010-like), depletion mode.
    Lg=0.25 um, Lgd=1.55 um. 20 nm undoped Al0.25GaN barrier on GaN with the
    polarisation sheet charge (+1.2e13 q/cm^2) inducing the 2DEG.
    Ni Schottky gate, phi_m = 5.1 eV; pinch-off near -3...-4 V.
    No field plate here: at V_D = 28 V the peak field at the drain-side gate
    edge (~7 MV/cm) exceeds GaN's ~3.3 MV/cm critical field - real parts
    spread it with gate/source field plates (impact ionisation is off here;
    the Solver page switches it on)."""
    Lx,Ly,Lz = 3500., 600., 400.; Nx,Ny,Nz = 56, 54, 4
    bar=20.; src_w, drn_x = 500., 3000.
    regs=[
        Reg("GaN",0,0,0,Lx,Ly,Lz,              "p",1e15, "GaN buffer (SI)"),
        Reg("AlGaN",0,0,0,Lx,bar,Lz,           "n",1e10, "Al0.25GaN barrier"),
        Reg("GaN",0,0,0,src_w,80,Lz,           "n",5e19, "n+ source ohmic"),
        Reg("GaN",drn_x,0,0,Lx,80,Lz,          "n",5e19, "n+ drain ohmic"),
    ]
    cons=[
        con_part(2, 0., src_w/Lx,        0.,1., 0, 0.,  "Source"),
        con_part(2, drn_x/Lx, 1.,        0.,1., 0, 28., "Drain"),
        con_part(2, 1200/Lx, 1450/Lx,    0.,1., 1, -2., "Gate (Ni)", 5.1),
    ]
    sheets=[Sheet("y",bar,0.,Lx,0.,Lz,1.2e13,"AlGaN/GaN polarisation")]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,sheets=sheets,
                ivc=1,ivS=0.,ivE=40.,ivN=21,
                dense_x=[src_w,1200.,1450.,drn_x],dense_y=[0.,bar,80.],dense_z=[],
                desc="GaN RF HEMT 28V/10W (CGH40010-like) - Lg=0.25um, polarisation 2DEG")
def T_rw_gan_hemt_650v():
    """GaN-on-Si e-mode power HEMT, 650 V class (GS66508-like).
    Enhancement mode by a p-GaN gate: 70 nm Mg-doped GaN (active Na ~1e18)
    plus the -sigma of the p-GaN/AlGaN interface lift the conduction band and
    deplete the 2DEG at V_G=0; elsewhere the surface is passivated (Al2O3
    stands in for SiN).  The gate contact to the p-GaN is modelled as OHMIC
    (GIT-like): with a Schottky metal the p-GaN floats between two back-to-back
    diodes and its DC potential is set by gate leakage, which is not modelled.
    Expect V_th ~ 1.5-2 V and a rising gate (pin-diode) current above ~3 V.
    12 nm AlGaN barrier with a net polarisation charge of 8e12 q/cm^2 (typical
    of the Al~0.2 barriers used under p-GaN gates; a thicker/higher-Al barrier
    makes the dipole across it so strong that the channel stays on at V_G=0).
    Blocking voltage is set laterally by Lgd = 15 um (no field plates here,
    and no impact-ionisation model - fields can be read, BV cannot)."""
    Lx,Ly,Lz = 20000., 1200., 500.; Nx,Ny,Nz = 70, 60, 4
    cap=70.; bar=12.; src_w, drn_x = 1500., 18000.; g0,g1=2500.,3000.
    regs=[
        Reg("GaN",0,0,0,Lx,Ly,Lz,               "p",1e15, "GaN buffer (SI)"),
        Reg("Al2O3",0,0,0,Lx,cap,Lz,            "i",0.,   "passivation (SiN stand-in)"),
        Reg("GaN",g0,0,0,g1,cap,Lz,             "p",1e18, "p-GaN gate (Mg, active)"),
        Reg("AlGaN",0,cap,0,Lx,cap+bar,Lz,      "n",1e10, "Al0.25GaN barrier"),
        Reg("GaN",0,0,0,src_w,cap+100,Lz,       "n",5e19, "n+ source ohmic"),
        Reg("GaN",drn_x,0,0,Lx,cap+100,Lz,      "n",5e19, "n+ drain ohmic"),
    ]
    cons=[
        con_part(2, 0., src_w/Lx,          0.,1., 0, 0.,   "Source"),
        con_part(2, drn_x/Lx, 1.,          0.,1., 0, 1., "Drain"),
        con_part(2, g0/Lx, g1/Lx,          0.,1., 0, 0.,   "Gate (p-GaN)"),
    ]
    # +sigma at AlGaN/GaN everywhere; under the gate also the -sigma of the
    # epitaxial p-GaN/AlGaN interface (in the access regions the AlGaN surface
    # -sigma is compensated by surface donors, the usual Ibbetson picture).
    # Together with the ionised Mg this lifts the channel above E_F: e-mode.
    sheets=[Sheet("y",cap+bar,0.,Lx,0.,Lz,8e12,"AlGaN/GaN polarisation"),
            Sheet("y",cap,g0,g1,0.,Lz,-8e12,"p-GaN/AlGaN polarisation")]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,sheets=sheets,
                ivc=2,ivS=0.,ivE=3.,ivN=16,ivout="Drain",
                dense_x=[src_w,g0,g1,drn_x],dense_y=[cap,cap+bar,cap+100],dense_z=[],
                desc="GaN e-mode HEMT 650V (GS66508-like) - p-GaN gate (ohmic), polarisation 2DEG; sweep V_G")
def T_rw_ir_led_870():
    """AlGaAs/GaAs double-heterostructure IR emitter, ~870 nm (TSAL6200-like).
    GaAs active layer (Eg=1.42 eV -> 873 nm) confined between wider-gap
    Al(0.3)GaAs claddings, which is what gives a DH LED its high internal
    efficiency: carriers are trapped in the active layer instead of diffusing
    away. Used in every IR remote control and optocoupler."""
    Lx,Ly,Lz = 1000., 2300., 1000.; Nx,Ny,Nz = 8, 120, 6
    regs=[
        Reg("GaAs",  0,0,0,Lx,Ly,Lz,        "n",2e18,"n+ GaAs substrate"),
        Reg("AlGaAs",0,0,0,Lx,500,Lz,       "p",1e18,"p-AlGaAs cladding"),
        Reg("GaAs",  0,500,0,Lx,800,Lz,     "n",1e15,"GaAs active (873nm)"),
        Reg("AlGaAs",0,800,0,Lx,1300,Lz,    "n",1e18,"n-AlGaAs cladding"),
    ]
    cons=[con_full(2,0,0.,"Anode (p)"), con_full(3,0,0.,"Cathode (n)")]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=0,ivS=-3.,ivE=1.8,ivN=41,
                dense_x=[],dense_y=[],dense_z=[],
                desc="AlGaAs/GaAs DH IR LED ~870nm (TSAL6200-like)")

def T_rw_solar_perc():
    """Si PERC solar cell (thin-wafer variant).
    n+ emitter / p base / p+ rear BSF, with a front finger contact and a full
    rear contact. Base thinned to 60 um (real PERC wafers are 160-180 um) to
    keep the vertical aspect ratio tractable; the emitter and BSF fields,
    which set Voc, are unaffected.
    NOTE: there is no optical generation model, so this shows the dark
    electrostatics and dark I-V, not a photo I-V curve."""
    Lx,Ly,Lz = 3000., 61500., 500.; Nx,Ny,Nz = 20, 170, 4
    regs=[
        Reg("Si",0,0,0,Lx,Ly,Lz,           "p",1.5e16,"p base absorber"),
        Reg("Si",0,0,0,Lx,400,Lz,          "n",1e19,  "n+ front emitter"),
        Reg("Si",0,60500,0,Lx,Ly,Lz,       "p",5e18,  "p+ rear BSF"),
    ]
    cons=[con_part(2,0.35,0.65,0.,1.,0,0.,"Front finger (n+)"),
          con_full(3,0,0.,"Rear contact (p+)")]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=1,ivS=-0.2,ivE=0.75,ivN=39,
                dense_x=[],dense_y=[],dense_z=[],
                desc="Si PERC solar cell (thin wafer) - dark electrostatics only")

def T_rw_thyristor_800v():
    """Si thyristor / SCR, 800 V class (BT151-like).
    Four-layer p+ n- p n+ structure: two of the three junctions block in
    either polarity until a gate pulse turns on the regenerative npn/pnp pair.
    n- base 3e14 cm^-3 x 60 um -> BV_ideal ~ 740 V.
    Default: forward biased at V_AK = 2 V, gate at 0 V (blocking: J2 holds the
    voltage, the n- base floats).  The sweep raises the gate voltage: J3
    injects, the npn and pnp gains add up and the device LATCHES near
    V_G ~ 0.65 V (the anode current jumps by ~3 decades; with a voltage-
    forced gate the latched p-base then sinks current through the gate).
    For the 400 V blocking state set Anode = 400 V (slower: the floating
    n- base is resolved by a separate balance step)."""
    Lx,Ly,Lz = 10000., 72000., 500.; Nx,Ny,Nz = 40, 170, 4
    regs=[
        Reg("Si",0,0,0,Lx,Ly,Lz,           "n",3e14,"n- base (800V)"),
        Reg("Si",0,0,0,Lx,10000,Lz,        "p",1e16,"p base (to surface around cathode)"),
        Reg("Si",0,0,0,6000,2000,Lz,       "n",1e19,"n+ cathode"),
        Reg("Si",8000,0,0,Lx,2000,Lz,      "p",1e19,"p+ gate contact"),
        Reg("Si",0,70000,0,Lx,Ly,Lz,       "p",1e19,"p+ anode"),
    ]
    cons=[
        con_part(2, 0., 6000/Lx,     0.,1., 0, 0.,   "Cathode"),
        con_part(2, 8000/Lx, 1.,     0.,1., 0, 0.,   "Gate"),
        con_full(3, 0, 2., "Anode"),
    ]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=1,ivS=0.,ivE=1.0,ivN=21,ivout="Anode",
                dense_x=[],dense_y=[],dense_z=[],
                desc="Si thyristor/SCR 800V (BT151-like) - 4-layer pnpn; gate sweep shows latching")

# ══════════════════════════════════════════════════════════════
#  CMOS LOGIC
# ══════════════════════════════════════════════════════════════
def T_cmos_inverter():
    """CMOS inverter, 0.25 um class (VDD = 2.5 V), 2-D cross-section.

    Twin wells (p-well | n-well, 5e17, 800 nm deep) in a 5e16 p-substrate,
    separated by a 350 nm shallow-trench isolation (STI).  NMOS: n+ poly gate
    (phi_m 4.05 eV); PMOS: p+ poly gate (5.17 eV); both on 5 nm SiO2, L = 250 nm,
    abrupt 150 nm deep n+/p+ source/drain.  Long-channel estimate
    V_th = V_FB + 2 phi_F + Q_dep/C_ox = +0.47 V (NMOS) / -0.47 V (PMOS);
    the simulated values are +0.54 V / -0.54 V (+0.48 / -0.49 V with the
    classical models only: quantum confinement and surface mobility shift the
    max-g_m threshold).

    Wiring (nets): both gates = "Vin", both drains = "Out", the NMOS source +
    p+ well tap and the substrate contact = "GND", the PMOS source + n+ well
    tap = "VDD".

    The sweep is the VOLTAGE TRANSFER CURVE: Vin 0 -> 2.5 V with the Out net
    FLOATING - at every point Out is solved for zero current (an unloaded
    output) and the steep part is refined automatically.  The I-V tab shows
    Vout(Vin), the gain (~21), the switching threshold V_M (~1.06 V), the
    noise margins and the short-circuit supply-current peak (~15 uA per cell).

    Both transistors have the same width (one cross-section, 200 nm deep in
    z), so the pull-up is weaker (surface mobility mu_p ~ mu_n/2.5) and V_M
    sits below VDD/2; real cells make W_p ~ 2-3 W_n to centre it.  Channel
    mobility includes surface (Lombardi) degradation and the inversion
    layers are quantum-corrected (MLDA).  A sweep takes 1-3 minutes (each
    point solves the output node iteratively)."""
    Lx,Ly,Lz = 3000., 1300., 200.; Nx,Ny,Nz = 96, 44, 3
    sd, sti_d, well, xw = 150., 350., 800., 1500.
    tapN,srcN,gN,drnN = (0.,200.),(200.,450.),(450.,700.),(700.,1300.)
    sti = (1300.,1700.)
    drnP,gP,srcP,tapP = (1700.,2300.),(2300.,2550.),(2550.,2800.),(2800.,3000.)
    regs=[
        Reg("Si",0,0,0,Lx,Ly,Lz,              "p",5e16,"p substrate"),
        Reg("Si",0,0,0,xw,well,Lz,            "p",5e17,"p-well"),
        Reg("Si",xw,0,0,Lx,well,Lz,           "n",5e17,"n-well"),
        Reg("Si",tapN[0],0,0,tapN[1],sd,Lz,   "p",1e20,"p+ well tap"),
        Reg("Si",srcN[0],0,0,srcN[1],sd,Lz,   "n",1e20,"n+ source (NMOS)"),
        Reg("Si",drnN[0],0,0,drnN[1],sd,Lz,   "n",1e20,"n+ drain (NMOS)"),
        Reg("Si",drnP[0],0,0,drnP[1],sd,Lz,   "p",1e20,"p+ drain (PMOS)"),
        Reg("Si",srcP[0],0,0,srcP[1],sd,Lz,   "p",1e20,"p+ source (PMOS)"),
        Reg("Si",tapP[0],0,0,tapP[1],sd,Lz,   "n",1e20,"n+ well tap"),
        Reg("SiO2",sti[0],0,0,sti[1],sti_d,Lz,"i",0.,  "shallow trench isolation"),
    ]
    fx=lambda a,b:(a/Lx,b/Lx)
    VDD=2.5
    cons=[
        con_part(2,*fx(tapN[0],srcN[1]),0.,1.,0,0.,  "GND",                    net="GND"),
        con_part(2,*fx(*gN),0.,1.,2,0.,  "Gate N (n+ poly)",4.05,tox=5.,       net="Vin"),
        con_part(2,*fx(*drnN),0.,1.,0,VDD,"Out N",                             net="Out"),
        con_part(2,*fx(*drnP),0.,1.,0,VDD,"Out P",                             net="Out"),
        con_part(2,*fx(*gP),0.,1.,2,0.,  "Gate P (p+ poly)",5.17,tox=5.,       net="Vin"),
        con_part(2,*fx(srcP[0],tapP[1]),0.,1.,0,VDD,"VDD"),
        con_full(3,0,0.,"Substrate",                                            net="GND"),
    ]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=1,ivS=0.,ivE=VDD,ivN=26,ivnet="Vin",ivfloat="Out",ivout="VDD",models=255,
                dense_x=[tapN[1],srcN[1],gN[1],drnN[1],xw,drnP[1],gP[1],srcP[1]],
                dense_y=[0.,sd,sti_d,well],dense_z=[],
                desc="CMOS inverter 0.25um (VDD 2.5V) - twin well + STI; transfer curve with floating output")

def T_finfet():
    """Bulk n-FinFET, 22 nm node class (tri-gate), full 3-D, high-k/metal gate.

    x = source -> drain along the fin, y = depth (fin top at y = 5 nm),
    z = across the fin.  Fin 10 nm wide and 35 nm tall above the STI,
    L_g = 30 nm.  Gate stack on the top and both sidewalls: 0.5 nm SiO2
    interfacial layer + 2.5 nm HfO2 (k = 22), EOT = 0.94 nm, and a TiN-like
    metal gate (phi_m 4.50 eV) - three box electrodes on the net "Gate",
    swept as one terminal.  The stack is meshed node by node (the template's
    "nodes"/"clear" keys), so its layers have exactly these thicknesses.

    Physics on (Solver page): quantum confinement (MLDA - the inversion layer
    sits ~1 nm off the oxide, which raises V_th and thins the effective
    fin), Lombardi surface mobility and gate tunnelling through the stack.

    The fin is nearly undoped (1e16) - the gate, not the channel doping, sets
    V_th - and a 3e18 punch-through stopper in the sub-fin (below the gate's
    reach, 2 nm under the S/D) blocks the leakage path under the fin.  n+
    (1e20) source/drain fins with contacts on their end faces; 1e18
    p-substrate, body contact at the bottom.

    Default V_D = 0.8 V; the sweep is the transfer curve I_D(V_G), 0 -> 0.8 V.
    Simulated: SS = 67 mV/dec, V_th = 0.29 V (constant current 100 nA x W/L,
    W_eff = 80 nm), I_on ~ 48 uA per fin, I_on/I_off ~ 3e6, DIBL ~ 31 mV/V
    (set Drain = 0.05 V and sweep again).  Gate leakage through the HfO2
    stack ~3e-12 A per fin at V_G = V_D = 0.8 V (~0.1 A/cm^2); a SiO2 gate of
    the same EOT would leak ~1000x more (see the gate-leakage templates).
    The Structure tab opens on the YZ section through the gate.

    Not modelled: ballistic/quasi-ballistic transport and strain, so I_on is
    a drift-diffusion (velocity-saturated) estimate."""
    Lx,Ly,Lz = 90., 110., 40.; Nx,Ny,Nz = 30, 30, 16
    g0,g1 = 30., 60.                 # gate: x in [30,60) -> L_g = 30 nm
    zf0,zf1 = 15., 25.05             # fin: Si nodes z = 15.0 ... 25.0
    ytop, ysti, ypts, ybase = 5., 40., 42., 70.
    pm = 4.50
    # stack interfaces (node-pair midpoints): Si|IL at 4.95 / 14.95 / 25.05,
    # IL|HfO2 at 4.45 / 14.45 / 25.55, metal surface (metal node) at 1.95 /
    # 11.95 / 28.05  ->  IL 0.5 nm, HfO2 2.5 nm on all three sides
    yi, ym = 4.45, 1.95
    zl_i, zl_m = 14.45, 11.95
    zr_i, zr_m = 25.55, 28.05
    regs=[
        Reg("SiO2",0,0,0,Lx,Ly,Lz,           "i",0.,  "oxide: spacer, STI"),
        Reg("Si",0,ybase,0,Lx,Ly,Lz,         "p",1e18,"p substrate"),
        Reg("Si",0,ytop,zf0,Lx,ybase,zf1,    "p",1e16,"fin (undoped)"),
        Reg("Si",0,ypts,zf0,Lx,ybase,zf1,    "p",3e18,"punch-through stopper"),
        Reg("Si",0,ytop,zf0,g0,ysti,zf1,     "n",1e20,"n+ source fin"),
        Reg("Si",g1,ytop,zf0,Lx,ysti,zf1,    "n",1e20,"n+ drain fin"),
        # gate stack under the gate: HfO2 wrapping the fin, SiO2 interfacial layer
        # (the metal-surface nodes belong to the HfO2 regions: that edge is HfO2)
        Reg("HfO2",g0,ym,zl_m,g1,yi,zr_m+0.01,            "i",0.,"HfO2 (top)"),
        Reg("HfO2",g0,ym,zl_m,g1,ysti,zl_i,               "i",0.,"HfO2 (left)"),
        Reg("HfO2",g0,ym,zr_i,g1,ysti,zr_m+0.01,          "i",0.,"HfO2 (right)"),
        Reg("SiO2",g0,yi,zl_i,g1,ytop,zr_i,               "i",0.,"interfacial SiO2 (top)"),
        Reg("SiO2",g0,yi,zl_i,g1,ysti,zf0,                "i",0.,"interfacial SiO2 (left)"),
        Reg("SiO2",g0,yi,zf1,g1,ysti,zr_i,                "i",0.,"interfacial SiO2 (right)"),
    ]
    L=(Lx,Ly,Lz)
    # X-faces: i -> Y, j -> Z (fractions): contacts on the S/D fin end faces
    cons=[
        Con(0, ytop/Ly, ysti/Ly, zf0/Lz, zf1/Lz, 0, 0.,  4.05, "Source"),
        Con(1, ytop/Ly, ysti/Ly, zf0/Lz, zf1/Lz, 0, 0.8, 4.05, "Drain"),
        con_box(g0,0.,0.,   g1,ym+0.01,Lz,   L, 2, 0.8, "Gate top",   pm, net="Gate"),
        con_box(g0,0.,0.,   g1,ysti,zl_m+0.01,L, 2, 0.8, "Gate left",  pm, net="Gate"),
        con_box(g0,0.,zr_m-0.01,g1,ysti,Lz,  L, 2, 0.8, "Gate right", pm, net="Gate"),
        con_full(3,0,0.,"Body"),
    ]
    nodes=dict(y=[ym,3.2,4.4,4.5,4.9,5.0],
               z=[zl_m,13.2,14.4,14.5,14.9,15.0,25.0,25.1,25.5,25.6,26.8,zr_m])
    clear=dict(y=[(ym,5.0)], z=[(zl_m,15.0),(25.0,zr_m)])
    refine=[("y",ytop,+1),("z",15.,+1),("z",25.,-1)]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=2,ivS=0.,ivE=0.8,ivN=17,ivnet="Gate",ivout="Drain",models=255,
                nodes=nodes,clear=clear,refine=refine,view=("YZ",45.),wl=80./30.,cut="X",extrude="x",
                dense_x=[g0,g1],dense_y=[ytop,ysti,ypts,ybase],dense_z=[15.,25.],
                desc="Bulk n-FinFET 22nm class - tri-gate, 10nm fin, Lg 30nm, SiO2/HfO2 stack EOT 0.94nm; I_D(V_G) at V_D=0.8V")

# ══════════════════════════════════════════════════════════════
#  GATE DIELECTRICS: tunnelling leakage
# ══════════════════════════════════════════════════════════════
def _nmos_leak(stack, pm, Na, ivS, ivE, ivN, desc, tox_note=""):
    """Planar n-MOSFET cross-section for gate-current studies: n+ source and
    drain (grounded) supply the inversion layer, the p-body contact is at the
    bottom and the gate is an oxide (Robin) gate on the top face with the
    given layer stack."""
    Lx,Ly,Lz = 300., 150., 20.; Nx,Ny,Nz = 36, 30, 3
    regs=[Reg("Si",0,0,0,Lx,Ly,Lz,       "p",Na,  "p-body"),
          Reg("Si",0,0,0,100,50,Lz,      "n",1e20,"n+ source"),
          Reg("Si",200,0,0,Lx,50,Lz,     "n",1e20,"n+ drain")]
    cons=[con_part(2,0.,0.30,0.,1.,0,0.,"Source"),
          con_part(2,0.70,1.,0.,1.,0,0.,"Drain"),
          con_part(2,100./Lx,200./Lx,0.,1.,2,1.0,"Gate",pm,stack=stack),   # no S/D overlap
          con_full(3,0,0.,"Body")]
    c=cons[2]; c.tox=round(c.eot(),4)
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=2,ivS=ivS,ivE=ivE,ivN=ivN,ivnet="Gate",ivout="Gate",models=255,
                dense_x=[100.,200.],dense_y=[0.,50.],dense_z=[],desc=desc)

def T_finfet_rounded():
    """Bulk n-FinFET with a REALISTIC fin profile: tapered sidewalls and
    rounded top corners (22/14 nm node class), full 3-D, high-k/metal gate.

    Same device as "FinFET (bulk tri-gate)" except the fin shape: 8 nm wide
    at the top, 12 nm at the STI surface (sidewall angle 86.7 deg, as etched
    fins are), top corners rounded with r = 3 nm.  The 0.5 nm SiO2 + 2.5 nm
    HfO2 stack is conformal (constant thickness all round, corners rounded
    r + t) and the metal gate (phi_m 4.50 eV) fills everything outside it.
    L_g = 30 nm, n+ source/drain, 3e18 punch-through stopper, body contact
    at the bottom; V_D = 0.8 V, sweep I_D(V_G) 0 -> 0.8 V.

    The shapes need the TRIANGULAR (prism) mesh (the template opens with
    it): sloped and rounded interfaces are meshed as they are, with node
    pairs straddling each interface and the stack layers aligned along the
    normals.  Rounded corners weaken the corner effect of a sharp fin (field
    crowding that turns the corners on first) and the taper widens the fin
    towards its base, so compare V_th, SS and I_on with the sharp template.
    On the rectangular mesh the same outlines become staircases."""
    Lx,Ly,Lz = 90., 110., 40.; Nx,Ny,Nz = 30, 40, 26
    g0,g1 = 30., 60.
    ytop, ysti, ypts, ybase = 5., 40., 42., 70.
    zc, wtop, wsti, rc = 20., 8., 12., 3.
    slope = 0.5*(wsti-wtop)/(ysti-ytop)
    hb = 0.5*wsti+slope*(ybase-ysti)
    fin = SM.Shape("x", [(ytop,zc-0.5*wtop),(ytop,zc+0.5*wtop),(ybase,zc+hb),(ybase,zc-hb)], [rc,rc,0.,0.])
    il, hk = fin.offset(0.5), fin.offset(3.0)
    regs=[
        Reg("SiO2",0,0,0,Lx,Ly,Lz,           "i",0.,  "oxide: spacer, STI"),
        Reg("Si",0,ybase,0,Lx,Ly,Lz,         "p",1e18,"p substrate"),
        Reg("HfO2",g0,0,0,g1,ysti,Lz,        "i",0.,  "HfO2",            shape=hk),
        Reg("SiO2",g0,0,0,g1,ysti,Lz,        "i",0.,  "interfacial SiO2",shape=il),
        Reg("Si",0,ytop,0,Lx,ybase,Lz,       "p",1e16,"fin (undoped)",   shape=fin),
        Reg("Si",0,ypts,0,Lx,ybase,Lz,       "p",3e18,"punch-through stopper",shape=fin),
        Reg("Si",0,ytop,0,g0,ysti,Lz,        "n",1e20,"n+ source fin",   shape=fin),
        Reg("Si",g1,ytop,0,Lx,ysti,Lz,       "n",1e20,"n+ drain fin",    shape=fin),
    ]
    L=(Lx,Ly,Lz)
    zs0,zs1 = zc-0.5*wsti, zc+0.5*wsti
    cons=[
        Con(0, ytop/Ly, ysti/Ly, zs0/Lz, zs1/Lz, 0, 0.,  4.05, "Source"),
        Con(1, ytop/Ly, ysti/Ly, zs0/Lz, zs1/Lz, 0, 0.8, 4.05, "Drain"),
        con_box(g0,0.,0., g1,ysti,Lz, L, 2, 0.8, "Gate", 4.50, shape=hk.outside()),
        con_full(3,0,0.,"Body"),
    ]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=2,ivS=0.,ivE=0.8,ivN=17,ivnet="Gate",ivout="Drain",models=255,
                mesh="tri",extrude="x",view=("YZ",45.),wl=80./30.,cut="X",
                dense_x=[g0,g1],dense_y=[ytop,ysti,ypts,ybase],dense_z=[zs0,zc,zs1],
                desc="Bulk n-FinFET with tapered, rounded fin (8/12nm, r 3nm), conformal SiO2/HfO2 stack; I_D(V_G) at V_D=0.8V")

def T_gaa_nanowire():
    """Gate-all-around Si nanowire n-FET (nanosheet-era class), full 3-D.

    x = source -> drain along the wire; y, z = its cross-section.  A round Si
    wire 10 nm in diameter, L_g = 20 nm, wrapped completely by 0.6 nm SiO2
    + 1.9 nm HfO2 (EOT 0.94 nm) and a TiN-like metal gate (phi_m 4.55 eV).
    n+ (1e20) source/drain wire sections abrupt at the gate edges, 1e15 p
    channel, SiO2 spacers around the wire outside the gate, contacts on the
    wire end faces.  V_D = 0.7 V; the sweep is I_D(V_G) 0 -> 0.7 V.

    This is the geometry the TRIANGULAR (prism) mesh is for (the template
    opens with it): the wire, both stack layers and the gate surface are
    meshed as true circles - a node pair straddles every interface and the
    stack's nodes line up along each radius, so the tunnelling paths run
    straight through it.  Switch the Device page to the rectangular mesh to
    see the staircase version of the same wire.

    With a gate all around, the channel electrostatics are better than in a
    tri-gate fin of similar size: SS close to 60 mV/dec and a small DIBL
    (set Drain = 0.05 V and sweep again).  Quantum confinement (MLDA) moves
    the electrons ~1 nm off the whole oxide ring; Lombardi surface mobility
    and gate tunnelling are on.  Not modelled: ballistic transport, strain
    and the wire's 1-D subband quantisation beyond the MLDA density
    correction."""
    Lx,Ly,Lz = 80., 22., 22.; Nx,Ny,Nz = 30, 34, 34
    g0,g1 = 30., 50.
    uc = vc = 11.; R = 5.
    wire = SM.Shape.circle("x", uc, vc, R)
    il, hk = wire.offset(0.6), wire.offset(2.5)
    regs=[
        Reg("SiO2",0,0,0,Lx,Ly,Lz,       "i",0.,  "spacer oxide"),
        Reg("HfO2",g0,0,0,g1,Ly,Lz,      "i",0.,  "HfO2",            shape=hk),
        Reg("SiO2",g0,0,0,g1,Ly,Lz,      "i",0.,  "interfacial SiO2",shape=il),
        Reg("Si",0,0,0,Lx,Ly,Lz,         "p",1e15,"channel (wire)",  shape=wire),
        Reg("Si",0,0,0,g0,Ly,Lz,         "n",1e20,"n+ source",       shape=wire),
        Reg("Si",g1,0,0,Lx,Ly,Lz,        "n",1e20,"n+ drain",        shape=wire),
    ]
    L=(Lx,Ly,Lz)
    f0,f1 = (uc-R)/Ly, (uc+R)/Ly
    cons=[
        Con(0, f0, f1, f0, f1, 0, 0.,  4.05, "Source"),
        Con(1, f0, f1, f0, f1, 0, 0.7, 4.05, "Drain"),
        con_box(g0,0.,0., g1,Ly,Lz, L, 2, 0.7, "Gate", 4.55, shape=hk.outside()),
    ]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=2,ivS=0.,ivE=0.7,ivN=15,ivnet="Gate",ivout="Drain",models=255,
                mesh="tri",extrude="x",view=("YZ",40.),wl=np.pi*2*R/Lg if (Lg:=g1-g0) else 1.,cut="X",
                dense_x=[g0,g1],dense_y=[],dense_z=[],
                desc="GAA Si nanowire n-FET - 10nm round wire, Lg 20nm, SiO2/HfO2 stack wrapped all around; I_D(V_G) at V_D=0.7V")

def T_leak_sio2():
    """Gate leakage of a 1.2 nm SiO2 gate (planar n-MOSFET, 90 nm node class).

    Metal gate (phi_m 4.15 eV) on 1.2 nm SiO2 over a 1e18 p-body, n+ source
    and drain grounded; the sweep is V_G from -1.5 to +1.5 V and the plotted
    output is the GATE current (I-V tab: linear and semi-log, J_G at +-0.5 and
    +-1 V in the parameter list).

    At this thickness electrons tunnel directly through the oxide: at
    V_G = +1 V (inversion) J_G ~ 80 A/cm^2 (textbook range 1e2-1e3 A/cm^2 for
    1.2 nm SiO2), rising ~10x for every 0.2 nm less oxide.  The electron
    current comes from the inversion layer (source and drain feed it - see
    their currents); at negative V_G (accumulation, V_FB = -0.94 V) electrons
    tunnel from the gate into the substrate conduction band and holes from
    the accumulation layer into the gate (~30 A/cm^2 at -1 V).  The gate does
    not overlap source and drain (an overlap adds edge tunnelling, which
    dominates at negative V_G).  Compare the high-k template of the same EOT.

    Tunnelling model: Tsu-Esaki with WKB transmission through the stack
    (SiO2 barrier 3.1 eV, tunnelling mass 0.42 m0), supply from the
    inversion/accumulation layer's pressure on the interface; direct and
    Fowler-Nordheim tunnelling in one formula.  MLDA and Lombardi are on."""
    return _nmos_leak([("SiO2",1.2)],4.15,1e18,-1.5,1.5,31,
                      "NMOS gate leakage - 1.2nm SiO2 (direct tunnelling), sweep V_G, plot I_G")

def T_leak_hfo2():
    """Gate leakage of a high-k stack of the SAME EOT (1.2 nm): 0.5 nm SiO2
    interfacial layer + 3.95 nm HfO2 (k = 22), metal gate (phi_m 4.15 eV).

    Identical transistor to "Gate leakage: 1.2nm SiO2 NMOS" - same gate
    capacitance, same V_th and inversion charge - but the physical dielectric
    is 4.45 nm thick.  HfO2's conduction-band offset to Si is only 1.5 eV
    (SiO2: 3.1 eV) and its tunnelling mass is lower (0.18 m0), yet the
    extra thickness wins: J_G(+1 V) ~ 1.5e-2 A/cm^2, ~5000x below the SiO2
    gate; the 0.5 nm interfacial SiO2 now carries most of the tunnelling
    resistance.  This is direct tunnelling only: real stacks also leak through
    traps in the HfO2 (not modelled) and measured reductions are 1e2-1e4x.
    This is why the 45 nm node and all later ones moved to high-k/metal gates.

    Change the stack on the Contacts page (e.g. 'SiO2 0.8, HfO2 2.2') to see
    how the interfacial layer dominates the leakage."""
    return _nmos_leak([("SiO2",0.5),("HfO2",3.95)],4.15,1e18,-1.5,1.5,31,
                      "NMOS gate leakage - SiO2/HfO2 high-k stack, EOT 1.2nm; sweep V_G, plot I_G")

def T_fowler_nordheim():
    """Fowler-Nordheim tunnelling through 8 nm SiO2 (thick-oxide MOSFET).

    Direct tunnelling through 8 nm is negligible; once the oxide drop exceeds
    the 3.1 eV barrier the barrier turns triangular and electrons from the
    inversion layer tunnel into the oxide conduction band (Fowler-Nordheim):
    J = A E^2 exp(-B/E) with B ~ 240 MV/cm for SiO2 (m_ox = 0.42 m0).  The
    sweep takes V_G from 4 to 10 V (oxide field up to ~12 MV/cm, around the
    breakdown field of real SiO2): the gate current rises over ~8 decades,
    ~1e-9 A/cm^2 at 5 V to ~0.4 A/cm^2 at 10 V - the regime used to program
    flash memory cells, and the reason oxide fields above ~5 MV/cm degrade
    MOS gates in operation.  Plot ln(J/E^2) against 1/E (export the sweep)
    for the straight Fowler-Nordheim line."""
    return _nmos_leak([("SiO2",8.0)],4.15,5e17,4.,10.,25,
                      "Fowler-Nordheim tunnelling through 8nm SiO2 - sweep V_G 4-10V, plot I_G")

# ══════════════════════════════════════════════════════════════
#  SHORT-CHANNEL EFFECTS: planar vs FinFET vs GAA at three gate lengths
#  (the Analysis → Short-channel effects grid runs and compares these nine)
# ══════════════════════════════════════════════════════════════
SCE_L=(100.,30.,12.)                       # gate lengths of the grid's rows (nm)
SCE_ARCH=("planar","finfet","gaa")         # its columns
SCE_VDD,SCE_VDL=0.7,0.05                   # high / low drain voltage (V)
SCE_STACK=[("SiO2",0.5),("HfO2",2.5)]      # every gate: EOT 0.94 nm
SCE_TOX_EOT=0.5+2.5*3.9/22.
SCE_TSI=8.                                 # fin width = wire diameter (nm)
SCE_NAMES={(a,L):f"SCE {dict(planar='planar',finfet='FinFET',gaa='GAA')[a]}, L = {L:g} nm"
           for a in SCE_ARCH for L in SCE_L}
_SCE_MODELS=lambda: M_DEFAULT|M_QC|M_LB     # quantum confinement + surface mobility; no gate tunnelling

def sce_lambda(arch):
    """Natural length (nm) of a column: how far the source and drain reach
    into the channel.  Double gate (the tall fin): t_eff/pi, gate all around:
    d_eff/4.81 (evanescent mode; Oh, Monroe, Hergenrother 2000), with
    t_eff = t_Si + 2 (eps_Si/eps_ox) EOT; bulk planar: the single-gate
    sqrt(eps_Si/eps_ox t_Si EOT) of Yan, Ourmazd, Lee (1992) with the gate's
    depletion depth W_dep as t_Si - an estimate."""
    r=11.7/3.9
    if arch=="finfet": return (SCE_TSI+2*r*SCE_TOX_EOT)/np.pi
    if arch=="gaa": return (SCE_TSI+2*r*SCE_TOX_EOT)/4.810
    Na=1e18; ni=1e10; phiF=0.02585*np.log(Na/ni)
    W=np.sqrt(2*11.7*8.854e-14*2*phiF/(1.602e-19*Na))*1e7
    return float(np.sqrt(r*SCE_TOX_EOT*W))

_SCE_DOC_COMMON="""
    One of the nine devices of the short-channel grid (Analysis →
    Short-channel effects): planar, FinFET and gate-all-around n-FETs with
    the same gate stack (0.5 nm SiO2 + 2.5 nm HfO2, EOT 0.94 nm), abrupt n+
    (1e20) source/drain at the gate edges, V_DD = 0.7 V, at L = 100, 30 and
    12 nm.  The default sweep is I_D(V_G) 0 -> 0.7 V at V_D = 0.7 V (set
    Drain = 0.05 V and sweep again for DIBL).  Quantum confinement (MLDA) and
    surface mobility are on, gate tunnelling off (clean off-currents).

    Why the short channel hurts: the source and drain are n+ regions whose
    potential reaches into the channel over a natural length lambda set by
    how the gate surrounds the silicon.  While L is many lambda the gate
    alone sets the barrier that keeps electrons in the source; once L is a
    few lambda the drain's field reaches the source end and lowers that
    barrier (DIBL), V_th rolls off and the subthreshold swing degrades."""

def _sce_planar(L,fine=False):
    s0=40.; s1=s0+L; xj=20.
    Lx,Ly,Lz=s1+40.,120.,20.
    f=1.6 if fine else 1.
    Nx,Ny,Nz=int(f*min(90,34+0.35*L)),int(f*40),3
    regs=[Reg("Si",0,0,0,Lx,Ly,Lz,"p",1e18,"p-body"),
          Reg("Si",0,0,0,s0,xj,Lz,"n",1e20,"n+ source"),
          Reg("Si",s1,0,0,Lx,xj,Lz,"n",1e20,"n+ drain")]
    cons=[Con(0,0.,xj/Ly,0.,1.,0,0.,4.05,"Source"),
          Con(1,0.,xj/Ly,0.,1.,0,SCE_VDD,4.05,"Drain"),
          con_part(2,s0/Lx,s1/Lx,0.,1.,2,SCE_VDD,"Gate",4.30,stack=SCE_STACK),
          con_full(3,0,0.,"Body")]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=2,ivS=0.,ivE=SCE_VDD,ivN=15,ivnet="Gate",ivout="Drain",models=_SCE_MODELS(),
                dense_x=[s0,s1],dense_y=[0.,xj],dense_z=[],wl=Lz/L,view=("XY",Lz/2),
                sce=dict(arch="planar",L=L,g0=s0,g1=s1,zc=Lz/2,ylim=(-5.,70.),W=Lz,
                         gate_bar=(-4.,0.),side_gate=None,si=(0.,Ly)),
                desc=f"Short-channel grid: bulk planar n-FET, L = {L:g} nm, p-body 1e18, x_j 20 nm, EOT 0.94 nm")

def _sce_finfet(L,fine=False):
    g0=30.; g1=g0+L; Lx=g1+30.; W=SCE_TSI
    zf0=15.; zf1=zf0+W+0.05
    zl_i,zl_m=zf0-0.55,zf0-3.05
    zr_i,zr_m=zf1+0.5,zf1+3.0
    Lz=zr_m+zl_m; Ly=110.
    ytop,ysti,ypts,ybase=5.,40.,42.,70.
    yi,ym=4.45,1.95
    f=1.6 if fine else 1.
    Nx,Ny,Nz=int(f*min(70,24+0.3*L)),int(f*30),int(f*16)
    regs=[
        Reg("SiO2",0,0,0,Lx,Ly,Lz,           "i",0.,  "oxide: spacer, STI"),
        Reg("Si",0,ybase,0,Lx,Ly,Lz,         "p",1e18,"p substrate"),
        Reg("Si",0,ytop,zf0,Lx,ybase,zf1,    "p",1e15,"fin (undoped)"),
        Reg("Si",0,ypts,zf0,Lx,ybase,zf1,    "p",3e18,"punch-through stopper"),
        Reg("Si",0,ytop,zf0,g0,ysti,zf1,     "n",1e20,"n+ source fin"),
        Reg("Si",g1,ytop,zf0,Lx,ysti,zf1,    "n",1e20,"n+ drain fin"),
        Reg("HfO2",g0,ym,zl_m,g1,yi,zr_m+0.01,   "i",0.,"HfO2 (top)"),
        Reg("HfO2",g0,ym,zl_m,g1,ysti,zl_i,      "i",0.,"HfO2 (left)"),
        Reg("HfO2",g0,ym,zr_i,g1,ysti,zr_m+0.01, "i",0.,"HfO2 (right)"),
        Reg("SiO2",g0,yi,zl_i,g1,ytop,zr_i,      "i",0.,"interfacial SiO2 (top)"),
        Reg("SiO2",g0,yi,zl_i,g1,ysti,zf0,       "i",0.,"interfacial SiO2 (left)"),
        Reg("SiO2",g0,yi,zf1,g1,ysti,zr_i,       "i",0.,"interfacial SiO2 (right)"),
    ]
    Lv=(Lx,Ly,Lz)
    cons=[
        Con(0,ytop/Ly,ysti/Ly,zf0/Lz,zf1/Lz,0,0.,4.05,"Source"),
        Con(1,ytop/Ly,ysti/Ly,zf0/Lz,zf1/Lz,0,SCE_VDD,4.05,"Drain"),
        con_box(g0,0.,0.,g1,ym+0.01,Lz,Lv,2,SCE_VDD,"Gate top",4.50,net="Gate"),
        con_box(g0,0.,0.,g1,ysti,zl_m+0.01,Lv,2,SCE_VDD,"Gate left",4.50,net="Gate"),
        con_box(g0,0.,zr_m-0.01,g1,ysti,Lz,Lv,2,SCE_VDD,"Gate right",4.50,net="Gate"),
        con_full(3,0,0.,"Body"),
    ]
    nodes=dict(y=[ym,3.2,4.4,4.5,4.9,5.0],
               z=[zl_m,zl_m+1.25,zl_i-0.05,zl_i+0.05,zf0-0.1,zf0,
                  zf1-0.05,zf1+0.05,zr_i,zr_i+0.1,zr_i+1.25,zr_m])
    clear=dict(y=[(ym,5.0)],z=[(zl_m,zf0),(zf1-0.05,zr_m)])
    refine=[("y",ytop,+1),("z",zf0,+1),("z",zf1-0.05,-1)]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=2,ivS=0.,ivE=SCE_VDD,ivN=15,ivnet="Gate",ivout="Drain",models=_SCE_MODELS(),
                nodes=nodes,clear=clear,refine=refine,view=("XY",(zf0+zf1)/2),wl=(2*(ysti-ytop)+W)/L,
                cut="X",extrude="x",dense_x=[g0,g1],dense_y=[ytop,ysti,ypts,ybase],dense_z=[zf0,zf1-0.05],
                sce=dict(arch="finfet",L=L,g0=g0,g1=g1,zc=(zf0+zf1)/2,ylim=(0.,62.),W=2*(ysti-ytop)+W,
                         gate_bar=None,side_gate=(ytop,ysti),si=(ytop,Ly)),
                desc=f"Short-channel grid: bulk tri-gate n-FinFET, L = {L:g} nm, fin 8 nm x 35 nm, EOT 0.94 nm")

def _sce_gaa(L,fine=False):
    g0=30.; g1=g0+L; Lx=g1+30.
    R=SCE_TSI/2.; uc=vc=R+6.; Ly=Lz=2*uc
    f=1.6 if fine else 1.
    Nx,Ny,Nz=int(f*min(70,24+0.3*L)),int(f*30),int(f*30)
    wire=SM.Shape.circle("x",uc,vc,R)
    il,hk=wire.offset(0.6),wire.offset(2.5)
    regs=[
        Reg("SiO2",0,0,0,Lx,Ly,Lz,       "i",0.,  "spacer oxide"),
        Reg("HfO2",g0,0,0,g1,Ly,Lz,      "i",0.,  "HfO2",            shape=hk),
        Reg("SiO2",g0,0,0,g1,Ly,Lz,      "i",0.,  "interfacial SiO2",shape=il),
        Reg("Si",0,0,0,Lx,Ly,Lz,         "p",1e15,"channel (wire)",  shape=wire),
        Reg("Si",0,0,0,g0,Ly,Lz,         "n",1e20,"n+ source",       shape=wire),
        Reg("Si",g1,0,0,Lx,Ly,Lz,        "n",1e20,"n+ drain",        shape=wire),
    ]
    Lv=(Lx,Ly,Lz)
    f0,f1=(uc-R)/Ly,(uc+R)/Ly
    cons=[
        Con(0,f0,f1,f0,f1,0,0.,4.05,"Source"),
        Con(1,f0,f1,f0,f1,0,SCE_VDD,4.05,"Drain"),
        con_box(g0,0.,0.,g1,Ly,Lz,Lv,2,SCE_VDD,"Gate",4.50,shape=hk.outside()),
    ]
    return dict(Lx=Lx,Ly=Ly,Lz=Lz,Nx=Nx,Ny=Ny,Nz=Nz,regs=regs,cons=cons,
                ivc=2,ivS=0.,ivE=SCE_VDD,ivN=15,ivnet="Gate",ivout="Drain",models=_SCE_MODELS(),
                mesh="tri",extrude="x",view=("XY",vc),wl=np.pi*SCE_TSI/L,cut="X",
                dense_x=[g0,g1],dense_y=[],dense_z=[],
                sce=dict(arch="gaa",L=L,g0=g0,g1=g1,zc=vc,ylim=(0.,Ly),W=np.pi*SCE_TSI,
                         gate_bar=None,side_gate=None,si=(uc-R,uc+R)),
                desc=f"Short-channel grid: gate-all-around Si nanowire n-FET, L = {L:g} nm, 8 nm wire, EOT 0.94 nm")

_SCE_DOC_ARCH=dict(
    planar="""Bulk planar n-FET: one gate on top of a p-body (1e18, needed to
    keep the source and drain apart), n+ source/drain 20 nm deep with
    contacts on their end faces, body contact at the bottom.  The source and
    drain junctions' depletion regions reach under the gate; with a high
    drain voltage the drain's depletion region spreads towards the source.
    At L = 30 nm the two meet below the surface, where the gate has least
    control, and electrons leak through the body (punch-through).""",
    finfet="""Bulk tri-gate n-FinFET: an 8 nm wide, 35 nm tall undoped fin with
    the gate on top and on both sidewalls, a 3e18 punch-through stopper in
    the sub-fin below the gate's reach, n+ source/drain fins.  The fin is so
    thin that it is fully depleted: the sidewall gates hold its potential
    from both sides, and the drain reaches only lambda ~ t_eff/pi ~ 4 nm
    into it.  Fine at L = 30 nm; at 12 nm (L ~ 3 lambda) the drain lowers the
    barrier in the middle of the fin, furthest from the gates.""",
    gaa="""Gate-all-around Si nanowire n-FET: an 8 nm round wire wrapped
    completely by the gate stack and the gate (triangular prism mesh), n+
    source/drain wire sections.  With the gate on every side the drain's
    reach shrinks to lambda ~ d_eff/4.81 ~ 3 nm - the same silicon thickness
    as the fin, a third less than its lambda - so even L = 12 nm keeps a
    gate-controlled barrier.""")

def _sce_template(arch,L):
    build=dict(planar=_sce_planar,finfet=_sce_finfet,gaa=_sce_gaa)[arch]
    def T(): return build(L)
    T.__doc__=(f"{SCE_NAMES[(arch,L)]}.\n\n    "+_SCE_DOC_ARCH[arch]+"\n"+_SCE_DOC_COMMON)
    T.__name__=f"T_sce_{arch}_{int(L)}"
    return T
SCE_TEMPLATES={SCE_NAMES[(a,L)]:_sce_template(a,L) for L in SCE_L for a in SCE_ARCH}

TEMPLATES = {
    # ── textbook / idealised structures ──────────────────────────
    "PN Diode":T_pn,"PIN Diode":T_pin,"Schottky":T_schottky,
    "Metal contacts: ohmic vs Schottky (Al)":T_metal_contacts,
    "Defects: leaky p-n junction (particle, void, dislocation)":T_defect_diode,
    "Defects: NMOS after irradiation (oxide charge + D_it)":T_defect_tid,
    "NPN BJT":T_npn,"PNP BJT":T_pnp,"NMOS":T_nmos,"PMOS":T_pmos,
    "Lateral PNP (bipolar IC)":T_lateral_pnp,"SOI lateral NPN":T_soi_lateral_npn,
    "VDMOS":T_vdmos,"LDMOS":T_ldmos,"IGBT":T_igbt,
    "GaAs LED":T_led_gaas,
    "GaAs HBT":T_hbt,"Si Solar":T_solar,"4H-SiC PiN":T_sic_pn,
    "GaN HEMT":T_gan_hemt,"n-JFET":T_jfet,
    "SiC Trench MOS":T_trench_sic_mos,"Si Trench MOS":T_trench_si_mos,
    "SiC JBS Diode":T_sic_jbs,
    # ── real-world parts: diodes & rectifiers ───────────────────
    "RW: Si diode 100V (1N4148)":      T_rw_diode_1n4148,
    "RW: Si Schottky 40V (1N5819)":    T_rw_schottky_1n5819,
    "RW: Si Zener 5.1V (1N4733A)":     T_rw_zener_5v1,
    "RW: SiC JBS 1200V (C4D)":         T_rw_sic_jbs_1200v,
    # ── real-world parts: optoelectronics ───────────────────────
    "RW: Si PIN photodiode (BPW34)":   T_rw_pin_photodiode,
    "RW: Ge photodiode 1550nm":        T_rw_ge_photodiode,
    "RW: AlGaAs IR LED 870nm":         T_rw_ir_led_870,
    "RW: Si PERC solar cell":          T_rw_solar_perc,
    # ── real-world parts: transistors & switches ────────────────
    "RW: Si NPN BJT 45V (BC547)":      T_rw_bjt_bc547,
    "RW: Si PNP power BJT 250V (MJ21193)": T_rw_bjt_mj21193,
    "RW: Si NPN power BJT 250V (MJ21194)": T_rw_bjt_mj21194,
    "RW: Si lateral PNP LDO 1A (LM2940)":  T_rw_ldo_lateral_pnp,
    "RW: Si MOSFET 55V (IRLZ44N)":     T_rw_mosfet_irlz44n,
    "RW: Si MOSFET 55V (IRLZ44N), diffused": T_rw_mosfet_irlz44n_diffused,
    "RW: Si superjunction 600V":       T_rw_superjunction_600v,
    "RW: Si IGBT 1200V (IKW40N120)":   T_rw_igbt_1200v,
    "RW: SiC MOSFET 900V (C3M)":       T_rw_sic_mosfet_900v,
    "RW: GaN RF HEMT 28V (CGH40010)":  T_rw_gan_hemt_rf,
    "RW: GaN HEMT 650V (GS66508)":     T_rw_gan_hemt_650v,
    "RW: Si thyristor 800V (BT151)":   T_rw_thyristor_800v,
    # ── CMOS logic ───────────────────────────────────────────────
    "CMOS Inverter (0.25um)":          T_cmos_inverter,
    "FinFET (bulk tri-gate)":          T_finfet,
    "FinFET (tapered, rounded fin)":   T_finfet_rounded,
    "GAA nanowire FET (round)":        T_gaa_nanowire,
    # ── gate dielectrics ─────────────────────────────────────────
    "Gate leakage: 1.2nm SiO2 NMOS":   T_leak_sio2,
    "Gate leakage: HfO2 high-k NMOS":  T_leak_hfo2,
    "Fowler-Nordheim: 8nm SiO2 MOS":   T_fowler_nordheim,
    # ── BJT effects & breakdown (each with A/B variants) ────────
    "BJT effects: Kirk effect (f_T vs I_C)":       T_fx_kirk,
    "BJT effects: emitter current crowding":       T_fx_crowding,
    "BJT effects: Early effect (output curve)":    T_fx_early,
    "Avalanche: Si p+n diode breakdown":           T_fx_avalanche_diode,
    "Avalanche: NPN BV_CBO, BV_CES, BV_CEO":       T_fx_bv_bjt,
    # ── time domain (Sweep page: Transient) ──────────────────────
    "Transient: Si PiN rectifier vs frequency":    T_tr_pin_rectifier,
    "Transient: Si PiN reverse recovery (t_rr)":   T_tr_pin_switching,
    "Transient: Si PiN half-wave rectifier with capacitor": T_tr_pin_smoothing,
    # ── short-channel effects grid (planar / FinFET / GAA x 3 gate lengths) ──
    **SCE_TEMPLATES,
}
# Template variants for the A/B compare (I-V tab): label -> template dict
TEMPLATE_VARIANTS = {
    "RW: Si MOSFET 55V (IRLZ44N)": [
        ("box p-body and n+ source (as drawn)",lambda:T_rw_mosfet_irlz44n()),
        ("diffused p-body and n+ source",      lambda:T_rw_mosfet_irlz44n_diffused())],
    "RW: Si MOSFET 55V (IRLZ44N), diffused": [
        ("diffused p-body and n+ source",      lambda:T_rw_mosfet_irlz44n_diffused()),
        ("box p-body and n+ source (as drawn)",lambda:T_rw_mosfet_irlz44n())],
    "BJT effects: Kirk effect (f_T vs I_C)": [
        ("collector 1e16 (early Kirk)",lambda:_kirk_bjt(1e16)),
        ("collector 1e17 (late Kirk)", lambda:_kirk_bjt(1e17))],
    "BJT effects: emitter current crowding": [
        ("one 20 um emitter (crowding)",lambda:_crowd_bjt(1)),
        ("four 5 um fingers",          lambda:_crowd_bjt(4))],
    "BJT effects: Early effect (output curve)": [
        ("base 5e16 (low V_A)", lambda:_early_bjt(5e16)),
        ("base 2e17 (high V_A)",lambda:_early_bjt(2e17))],
    "Avalanche: Si p+n diode breakdown": [
        ("impact ionisation on", lambda:_aval_diode(True)),
        ("impact ionisation off",lambda:_aval_diode(False))],
    "Avalanche: NPN BV_CBO, BV_CES, BV_CEO": [
        ("BV_CES (base shorted to the emitter)",lambda:_bv_bjt("ces")),
        ("BV_CEO (base open)",lambda:_bv_bjt("ceo")),
        ("BV_CBO (emitter left out)",lambda:_bv_bjt("cbo"))],
}
# Menu categories (every template appears once; anything not listed here
# lands in "Other")
TEMPLATE_GROUPS = [
    ("Diodes & rectifiers", ["PN Diode","PIN Diode","Schottky","4H-SiC PiN","SiC JBS Diode",
        "RW: Si diode 100V (1N4148)","RW: Si Schottky 40V (1N5819)",
        "RW: Si Zener 5.1V (1N4733A)","RW: SiC JBS 1200V (C4D)"]),
    ("MOSFETs, CMOS & FinFET", ["NMOS","PMOS","CMOS Inverter (0.25um)","FinFET (bulk tri-gate)",
        "FinFET (tapered, rounded fin)","GAA nanowire FET (round)",
        "n-JFET"]),
    ("Short-channel effects (planar / FinFET / GAA)", list(SCE_TEMPLATES)),
    ("Gate dielectrics & tunnelling", ["Gate leakage: 1.2nm SiO2 NMOS","Gate leakage: HfO2 high-k NMOS",
        "Fowler-Nordheim: 8nm SiO2 MOS"]),
    ("Power switches", ["VDMOS","LDMOS","Si Trench MOS","SiC Trench MOS","IGBT",
        "RW: Si MOSFET 55V (IRLZ44N)","RW: Si MOSFET 55V (IRLZ44N), diffused","RW: Si superjunction 600V",
        "RW: Si IGBT 1200V (IKW40N120)","RW: SiC MOSFET 900V (C3M)"]),
    ("Bipolar & thyristors", ["NPN BJT","PNP BJT","Lateral PNP (bipolar IC)","SOI lateral NPN",
        "GaAs HBT","RW: Si NPN BJT 45V (BC547)",
        "RW: Si PNP power BJT 250V (MJ21193)","RW: Si NPN power BJT 250V (MJ21194)",
        "RW: Si lateral PNP LDO 1A (LM2940)",
        "RW: Si thyristor 800V (BT151)"]),
    ("GaN HEMTs", ["GaN HEMT","RW: GaN RF HEMT 28V (CGH40010)","RW: GaN HEMT 650V (GS66508)"]),
    ("Contacts & defects", ["Metal contacts: ohmic vs Schottky (Al)",
        "Defects: leaky p-n junction (particle, void, dislocation)",
        "Defects: NMOS after irradiation (oxide charge + D_it)"]),
    ("Optoelectronics & solar", ["GaAs LED","Si Solar","RW: Si PIN photodiode (BPW34)",
        "RW: Ge photodiode 1550nm","RW: AlGaAs IR LED 870nm","RW: Si PERC solar cell"]),
    ("BJT effects & breakdown (A/B variants)", ["BJT effects: Kirk effect (f_T vs I_C)",
        "BJT effects: emitter current crowding","BJT effects: Early effect (output curve)",
        "Avalanche: Si p+n diode breakdown","Avalanche: NPN BV_CBO, BV_CES, BV_CEO"]),
    ("Time domain (transient)", ["Transient: Si PiN rectifier vs frequency",
        "Transient: Si PiN reverse recovery (t_rr)", "Transient: Si PiN half-wave rectifier with capacitor"]),
]
def template_groups():
    """[(category, [names])] covering every template exactly once."""
    seen=set(); out=[]
    for cat,names in TEMPLATE_GROUPS:
        ns=[n for n in names if n in TEMPLATES and n not in seen]; seen.update(ns)
        if ns: out.append((cat,ns))
    rest=[n for n in TEMPLATES if n not in seen]
    if rest: out.append(("Other",rest))
    return out
def template_doc(name):
    """Long description of a template: its function's docstring (or desc)."""
    fn=TEMPLATES.get(name)
    doc=(fn.__doc__ or "").strip() if fn else ""
    if not doc:
        try: doc=fn()["desc"]
        except Exception: doc=""
    import textwrap
    lines=doc.splitlines()
    if len(lines)>1:
        doc=lines[0].strip()+"\n"+textwrap.dedent("\n".join(lines[1:]))
    # reflow: join wrapped lines of a paragraph; keep blank lines, indented
    # lines and list items on their own line
    out=[]; prev_ind=False
    for ln in doc.split("\n"):
        st=ln.strip(); ind=ln.startswith((" ","\t"))
        if not st: out.append(""); prev_ind=False; continue
        item=st[:2] in ("- ","* ")
        if out and out[-1] and not item and ((not ind and not prev_ind) or
                (ind and prev_ind and not out[-1].rstrip().endswith((".",":")))):
            out[-1]+=" "+st
        else: out.append(("   " if ind else "")+st)
        prev_ind=ind
    return "\n".join(out)

# ══════════════════════════════════════════════════════════════
#  DEVICE BUILDER (shared by the GUI and the validation scripts)
# ══════════════════════════════════════════════════════════════
def insert_layer(xs, pos_m, h0=0.5e-9, growth=1.3, side=0):
    """Insert a geometric boundary layer of nodes at pos (m): spacings h0,
    h0*g, h0*g^2 ... away from pos (side=+1 towards larger x, -1 towards
    smaller, 0 both) until the existing grid is at least as fine. Resolves
    inversion layers / 2DEGs (a few nm) that the 8x graded grid cannot."""
    arr=np.asarray(xs,dtype=float); L0,L1=arr[0],arr[-1]
    pts=set(arr.tolist())
    if L0<pos_m<L1: pts.add(pos_m)
    for sg in ([1,-1] if side==0 else [side]):
        x=pos_m; dd=h0
        while True:
            x=x+sg*dd
            if not (L0<x<L1): break
            near=np.min(np.abs(arr-x))
            if near<0.7*dd: break           # existing grid already this fine
            pts.add(x); dd*=growth
    out=np.array(sorted(pts))
    keep=np.concatenate(([True],np.diff(out)>1e-13))
    return out[keep]

def make_grid(t, graded=True):
    """Node coordinates (m) for a template/device dict."""
    Lx,Ly,Lz=t["Lx"],t["Ly"],t["Lz"]; Nx,Ny,Nz=t["Nx"],t["Ny"],t["Nz"]
    if graded:
        # Auto-detected junction/material planes merged with manual dense lists.
        # An axis without junctions stays uniform (no spurious centre refinement).
        ax,ay,az=detect_junctions(t["regs"],Lx,Ly,Lz)
        fx,fy,fz=SD.refine_planes(t.get("defects") or [],(Lx,Ly,Lz))
        ix,iy,iz=implant_lines(t)                 # junctions of graded doping profiles
        dx=sorted(set(list(t.get("dense_x",[]))+ax+fx+list(ix)))
        dy=sorted(set(list(t.get("dense_y",[]))+ay+fy+list(iy)))
        dz=sorted(set(list(t.get("dense_z",[]))+az+fz+list(iz)))
        xs=graded_grid(Lx,Nx,dx) if dx else uniform_grid(Lx,Nx)
        ys=graded_grid(Ly,Ny,dy) if dy else uniform_grid(Ly,Ny)
        zs=graded_grid(Lz,Nz,dz) if dz else uniform_grid(Lz,Nz)
    else:
        xs=uniform_grid(Lx,Nx); ys=uniform_grid(Ly,Ny); zs=uniform_grid(Lz,Nz)
    if graded:
        g=[xs,ys,zs]; Ls=[Lx,Ly,Lz]
        # oxide-gated faces: inversion/accumulation layer at the surface
        for c in t.get("cons",[]):
            if c.bc==2 and c.face<=5:
                ax=c.face//2; pos=0. if c.face%2==0 else Ls[ax]*1e-9
                g[ax]=insert_layer(g[ax],pos,0.5e-9,1.3,+1 if c.face%2==0 else -1)
        # metal-semiconductor faces (Schottky or metal contacts): the barrier
        # is only a few nm thick on a heavily doped contact, and tunnelling
        # through it needs the band profile there - 0.25 nm first step
        for c in t.get("cons",[]):
            if c.face<=5 and c.bc!=2 and (c.bc==1 or getattr(c,"metal","")):
                ax=c.face//2; pos=0. if c.face%2==0 else Ls[ax]*1e-9
                g[ax]=insert_layer(g[ax],pos,0.25e-9,1.3,+1 if c.face%2==0 else -1)
        # oxide/semiconductor interfaces (trench sidewalls, buried oxides):
        # refine on the semiconductor side of every insulator face
        for r in t.get("regs",[]):
            if r.mat not in INSULATORS: continue
            for ax,(a,b) in enumerate([(r.x0,r.x1),(r.y0,r.y1),(r.z0,r.z1)]):
                if 0.<a<Ls[ax]: g[ax]=insert_layer(g[ax],a*1e-9,0.5e-9,1.3,-1)
                if 0.<b<Ls[ax]: g[ax]=insert_layer(g[ax],b*1e-9,0.5e-9,1.3,+1)
        # interface sheet charges (2DEG): refine on both sides
        for sh in t.get("sheets",[]):
            ax={"x":0,"y":1,"z":2}[sh.axis]
            g[ax]=insert_layer(g[ax],sh.pos*1e-9,0.5e-9,1.3,0)
        # Pin every insulator-region and buried-electrode face with a node on
        # each side (0.5 nm apart).  The half-open ownership rule gives the node
        # ON a plane to the region above it, so without a node just below the
        # far face that face snaps back to the previous grid line: on a coarse
        # grid a 100 nm trench oxide became ~165 nm on one sidewall and 100 nm
        # on the other, and a symmetric IGBT cell conducted 70 % more on one side.
        pinned=[set(),set(),set()]
        def _pin(ax,pos_m):
            arr=np.asarray(g[ax],dtype=float); a_lo,a_hi=arr[0],arr[-1]
            for q in (pos_m-0.5e-9,pos_m):
                # (domain ends taken once: arr is unsorted after the first append,
                # which used to drop the second node of every pin)
                if not (a_lo<q<a_hi): continue
                # a pinned node replaces generated nodes closer than 0.05 nm
                # (a graded node 0.01 nm from a pin only degrades conditioning)
                near=(np.abs(arr-q)<0.05e-9)&(np.abs(arr-q)>1e-13)
                near&=~np.isin(arr,list(pinned[ax]))&(arr>a_lo)&(arr<a_hi)
                arr=np.append(arr[~near],q); pinned[ax].add(q)
            out=np.array(sorted(set(arr.tolist()))); g[ax]=out[np.concatenate(([True],np.diff(out)>1e-13))]
        for r in t.get("regs",[]):
            if r.mat not in INSULATORS: continue
            for ax,(a,b) in enumerate([(r.x0,r.x1),(r.y0,r.y1),(r.z0,r.z1)]):
                for v in (a,b):
                    if 0.<v<Ls[ax]: _pin(ax,v*1e-9)
        for c in t.get("cons",[]):
            if c.face!=6: continue
            for ax,(fa,fb) in enumerate([(c.i0p,c.i1p),(c.j0p,c.j1p),(c.k0p,c.k1p)]):
                for f in (fa,fb):
                    v=f*Ls[ax]
                    if 0.<v<Ls[ax]: _pin(ax,v*1e-9)
        # box-shaped inclusion defects (voids, particles): pinned faces like
        # insulator regions, so the box is exactly its size (half-open rule)
        for ax,vals in enumerate(SD.pin_planes(t.get("defects") or [],tuple(Ls))):
            for v in vals:
                if 0.<v<Ls[ax]: _pin(ax,v*1e-9)
        # template-requested boundary layers: (axis, position nm, side)
        for axn,pos,side in (t.get("refine") or []):
            ax={"x":0,"y":1,"z":2}[axn]
            g[ax]=insert_layer(g[ax],pos*1e-9,0.5e-9,1.3,side)
        # no generated node within 0.05 nm of a pinned one
        for ax in range(3):
            if not pinned[ax]: continue
            arr=np.asarray(g[ax],dtype=float); pv=np.array(sorted(pinned[ax]))
            d=np.min(np.abs(arr[:,None]-pv[None,:]),axis=1)
            keep=(d>=0.05e-9)|(d<1e-13)|(arr==arr[0])|(arr==arr[-1])
            g[ax]=arr[keep]
        xs,ys,zs=g
    # Explicit node positions (nm): geometry-critical nodes such as both faces
    # of a 1 nm gate oxide.  Applied on every mesh type; any other node closer
    # than 0.04 nm to one of them is dropped (no near-zero spacings), and so is
    # every generated node inside a "clear" range (a thin gate stack must
    # contain exactly the template's nodes, or its layer thicknesses move).
    if t.get("clear"):
        g=[np.asarray(xs,dtype=float),np.asarray(ys,dtype=float),np.asarray(zs,dtype=float)]
        for axn,rngs in t["clear"].items():
            ax={"x":0,"y":1,"z":2}[axn]; arr=g[ax]
            for a,b in rngs:
                arr=arr[~((arr>a*1e-9+1e-13)&(arr<b*1e-9-1e-13))]
            g[ax]=arr
        xs,ys,zs=g
    if t.get("nodes"):
        g=[np.asarray(xs,dtype=float),np.asarray(ys,dtype=float),np.asarray(zs,dtype=float)]
        for axn,vals in t["nodes"].items():
            ax={"x":0,"y":1,"z":2}[axn]; arr=g[ax]
            keep=[q*1e-9 for q in vals if arr[0]<q*1e-9<arr[-1]]
            if not keep: continue
            kp=np.array(sorted(keep))
            other=[v for v in arr.tolist() if np.min(np.abs(kp-v))>0.04e-9 or v in (arr[0],arr[-1])]
            out=np.array(sorted(set(other)|set(keep)))
            g[ax]=out[np.concatenate(([True],np.diff(out)>1e-13))]
        xs,ys,zs=g
    # lines added by adaptive mesh refinement (amr_run): nm per axis
    if t.get("amr"):
        g=[np.asarray(xs,dtype=float),np.asarray(ys,dtype=float),np.asarray(zs,dtype=float)]
        for axn,vals in t["amr"].items():
            ax={"x":0,"y":1,"z":2}[axn]; arr=g[ax]
            add=np.array([q*1e-9 for q in vals if arr[0]<q*1e-9<arr[-1]])
            if not len(add): continue
            d=np.min(np.abs(arr[:,None]-add[None,:]),axis=0)
            out=np.sort(np.concatenate([arr,add[d>0.02e-9]]))
            g[ax]=out[np.concatenate(([True],np.diff(out)>1e-13))]
        xs,ys,zs=g
    return xs,ys,zs

def prism_axis(t, axis=None):
    """Prism (extrusion) axis of the triangular mesh: the explicit choice, the
    template's 'extrude' key, the axis of its shapes, else the axis with the
    fewest base nodes (z for a 2-D cross-section)."""
    if axis in ("x","y","z"): return axis
    if t.get("extrude") in ("x","y","z"): return t["extrude"]
    for obj in list(t["regs"])+list(t["cons"]):
        sh=getattr(obj,"shape",None)
        if sh is not None: return sh.axis
    return "xyz"[int(np.argmin([t["Nx"],t["Ny"],t["Nz"]]))]

def owner_grid(regs, xs, ys, zs):
    """Index of the region owning every node of a tensor grid (xs,ys,zs in
    metres), shape (Nz,Ny,Nx): the last region containing it (half-open
    boxes, span_idx, as the core's region fill) cut to its shape; -1 = none."""
    own=np.full((len(zs),len(ys),len(xs)),-1,dtype=np.int32)
    P=None
    for idx,r in enumerate(regs):
        i0,i1=span_idx(xs,r.x0*1e-9,r.x1*1e-9); j0,j1=span_idx(ys,r.y0*1e-9,r.y1*1e-9)
        l0,l1=span_idx(zs,r.z0*1e-9,r.z1*1e-9)
        sub=np.zeros(own.shape,dtype=bool); sub[l0:l1+1,j0:j1+1,i0:i1+1]=True
        if getattr(r,"shape",None) is not None:
            if P is None: P=np.meshgrid(np.asarray(zs)*1e9,np.asarray(ys)*1e9,np.asarray(xs)*1e9,indexing="ij")
            sub&=SM._shape_mask(r.shape,P[2],P[1],P[0],1e-6)
        own[sub]=idx
    return own

def _node_arrays(regs, own, mids):
    """Per-node material index, Nd, Na (m^-3) from the owner indices."""
    own=np.asarray(own).ravel()
    m0=mids[MATS[regs[0].mat]] if regs else 0
    mat=np.full(own.size,m0,dtype=np.int32); Nd=np.zeros(own.size); Na=np.zeros(own.size)
    for idx,r in enumerate(regs):
        sel=own==idx
        if not sel.any(): continue
        mat[sel]=mids[MATS[r.mat]]
        if r.doping>1e11 and r.mat not in INSULATORS:
            if r.dtype=="n": Nd[sel]=r.doping*1e6
            elif r.dtype=="p": Na[sel]=r.doping*1e6
    return mat,Nd,Na

def _add_implants(t, P, names, Nd, Na):
    """Add the doping profiles t['implants'] at the node positions P (n x 3,
    nm) to Nd, Na (m^-3, in place) - semiconductor nodes only."""
    nd,na=implant_conc(t["implants"],P,(t["Lx"],t["Ly"],t["Lz"]))
    semi=~np.isin(np.asarray(names,dtype=object),np.array(sorted(INSULATORS),dtype=object))
    Nd+=np.where(semi,nd*1e6,0.); Na+=np.where(semi,na*1e6,0.)

def _ip(a): return np.ascontiguousarray(a,dtype=np.int32).ctypes.data_as(IP)
def _dp(a): return np.ascontiguousarray(a,dtype=np.float64).ctypes.data_as(DP)

MAX_MATERIALS, MAX_CONTACTS = 16, 32        # NM_MAX, NC_MAX of the C core
def _addmat(mi,T):
    """Register a material with the core; a clear error past its limit
    (the core would return -1 and every region of it would stay unpainted)."""
    if not (np.isfinite(T) and T>0): raise ValueError(f"temperature must be above 0 K (got {T})")
    r=api_addmat(mi,T)
    if r<0: raise ValueError(f"too many different materials: the solver core holds at most {MAX_MATERIALS} "
                             "(gate-stack and defect materials count too)")
    return r
def _addcon(*a):
    """Register a contact; a clear error past the core's limit (it would drop
    the contact and shift every later contact index)."""
    r=api_addconx(*a)
    if r<0: raise ValueError(f"too many contacts: the solver core holds at most {MAX_CONTACTS}")
    return r

def _gate_stack(cid, con, mids, T):
    """Layer stack of a Robin gate for tunnelling (ignored unless tunnelling is on)."""
    lay=con.layers(); ids=[]
    for m,_ in lay:
        mi=MATS.get(m,8)
        if mi not in mids: mids[mi]=_addmat(mi,T)
        ids.append(mids[mi])
    if ids and min(ids)>=0:
        api_gstack(cid,len(lay),(I*len(lay))(*ids),(D*len(lay))(*[tt*1e-9 for _,tt in lay]))

_PRISM=None          # the prism mesh of the device in the core (None: tensor mesh)

SEMIS = set(m for m in MATS if m not in INSULATORS)
def _eg_of(name): return SEMI_EG.get(name,1.12)
def _barrier_of(metal,semi):
    if metal in METALS and semi in SEMI_CHI: return schottky_barrier(metal,semi)[0]
    return 0.5*_eg_of(semi)

def _node_names(regs, own):
    """Material name of every node from its owner region index (-1: the first region)."""
    names=np.array([r.mat for r in regs]+[regs[0].mat if regs else "Si"],dtype=object)
    o=np.asarray(own).ravel(); return names[np.where(o<0,len(regs),o)]

def _face_gates_tensor(t, xs, ys, zs):
    """[(nodes, areas m^2)] of the semiconductor face nodes under every face
    (oxide) gate on a tensor mesh - interfaces for interface traps/charge."""
    out=[]; n=(len(xs),len(ys),len(zs)); c=(np.asarray(xs),np.asarray(ys),np.asarray(zs))
    fv=[SD.MeshView._fv(a) for a in c]; L=(t["Lx"],t["Ly"],t["Lz"])
    for con in t["cons"]:
        if con.bc!=2 or con.face>5: continue
        ax=con.face//2; e=con_extent(con,*L); idx=[None,None,None]; idx[ax]=np.array([0 if con.face%2==0 else n[ax]-1])
        for q in range(3):
            if q==ax: continue
            a0,a1=span_idx(c[q],e["xyz"[q]][0]*1e-9,e["xyz"[q]][1]*1e-9); idx[q]=np.arange(a0,a1+1)
        I,J,K=np.meshgrid(idx[0],idx[1],idx[2],indexing="ij")
        o=[q for q in range(3) if q!=ax]; G=(I,J,K)
        area=fv[o[0]][G[o[0]]]*fv[o[1]][G[o[1]]]
        out.append(((I+n[0]*(J+n[1]*K)).ravel(),area.ravel()))
    return out

def defect_hints(t):
    """Bounding boxes (nm) of the defects the prism mesher should refine around."""
    L=(t["Lx"],t["Ly"],t["Lz"]); out=[]
    for d in (t.get("defects") or [])[:SD.REFINE_MAX]:
        if d.preset()["geom"] in ("inclusion","line","plane") and d.shape!="everywhere":
            lo,hi=d.extent(L); out.append((tuple(lo),tuple(hi)))
    return out

def _apply_defects(t, view, mat, Nd, Na, mids, T, gate_faces):
    """Map t['defects'] onto the node arrays (material overrides in place)
    and return the SD.DefectData to load after the contacts."""
    L=(t["Lx"],t["Ly"],t["Lz"])
    dd=SD.apply(t["defects"],view,L,SEMIS,INSULATORS,_eg_of,_barrier_of,gate_faces)
    for k,mn in dd.mat.items():
        mi=MATS[mn]
        if mi not in mids: mids[mi]=_addmat(mi,T)
        mat[k]=mids[mi]; Nd[k]=0.; Na[k]=0.
    return dd

def _load_defects(dd):
    """Deep levels and fixed charge of a mapped defect set into the core."""
    if dd is None: return
    TY={"A":-1,"D":1,"N":0}; RF={"Ec":0,"Ev":1,"Ei":2}
    for key,nodes,dens in dd.traps:
        ty,rf,E,sn,sp=key
        sid=api_trapsp(TY[ty],RF[rf],float(E),float(sn),float(sp))
        if sid is None or sid<0: continue
        api_trapadd(sid,len(nodes),_ip(nodes.astype(np.int32)),_dp(dens))
    qn,qv=dd.charge()
    if len(qn): api_qadd(len(qn),_ip(qn.astype(np.int32)),_dp(qv))
    global _DEFECT_NOTES
    _DEFECT_NOTES=list(dd.notes)
_DEFECT_NOTES=[]

def _apply_tau0(t, mids):
    """Background SRH lifetime t['tau0'] (s) for every semiconductor: None =
    the material defaults, 0 = none (only defects' deep levels recombine)."""
    tau0=t.get("tau0")
    if tau0 is None: return
    names={v:k for k,v in MATS.items()}
    for mid,ci in mids.items():
        if names.get(mid) in SEMIS: api_settau(ci,float(tau0),float(tau0))

# The steady-state (DC) solver: 'auto' - the coupled Newton (psi, n, p) where a
# direct solver fits the mesh (a quasi-1-D band, one z-layer of a device that
# is the same along z, or a whole mesh within the size limits), the Gummel
# loop where it fails at a short step and elsewhere; 'newton' - Newton alone
# (a failure is reported); 'gummel' - the Gummel loop alone (as up to 0.2.7).
# Transients follow: Newton unless 'gummel'.  The 8th element of a solver
# tuple (a 7-tuple means 'auto').
DC_METHODS=("auto","newton","gummel")
def dc_method(solver):
    m=str(solver[7]).lower() if len(solver)>7 else "auto"
    return m if m in DC_METHODS else "auto"
def _set_solver(solver):
    api_solver(*[float(x) if i>2 else int(x) for i,x in enumerate(solver[:7])])
    api_method(DC_METHODS.index(dc_method(solver)))

def setup_device(t, solver=(2000,1000,500,1e-8,1e-6,1.,1.), models=7, T=300., graded=True,
                 volt=None):
    """Load a device (template dict) into the C core. volt: {label: V} overrides.
    t["mesh"] = "tri" builds the triangular-prism mesh (axis t["prism"] or
    automatic), anything else the tensor mesh.  Returns the tensor lines
    (xs,ys,zs) in metres - on a prism mesh, the grid results are shown on."""
    global _PRISM
    if t.get("mesh")=="tri":
        return _setup_tri(t,solver,models,T,volt)
    _PRISM=None
    api_init()
    mids={}
    for r in t["regs"]:
        m=MATS[r.mat]
        if m not in mids: mids[m]=_addmat(m,T)
    xs,ys,zs=make_grid(t,graded)
    Nx,Ny,Nz=len(xs),len(ys),len(zs)
    _set_solver(solver)
    ok=api_gridc(Nx,Ny,Nz,(D*Nx)(*xs),(D*Ny)(*ys),(D*Nz)(*zs))
    if not ok:
        N_total=Nx*Ny*Nz
        raise MemoryError(
            f"Could not allocate {Nx}x{Ny}x{Nz} = {N_total:,} nodes "
            f"(~{N_total*BYTES_PER_NODE/1024**3:.1f} GB).\nTry a coarser grid.")
    api_models(models); api_caxis(CAXIS_ID[caxis_of(t)])
    dd=None
    if any(getattr(r,"shape",None) is not None for r in t["regs"]) or t.get("defects") or t.get("implants"):
        # shaped regions, defects or doping profiles: node by node
        own=owner_grid(t["regs"],xs,ys,zs)
        mat,Nd,Na=_node_arrays(t["regs"],own,mids)
        if t.get("implants"):
            Z,Y,X=np.meshgrid(np.asarray(zs)*1e9,np.asarray(ys)*1e9,np.asarray(xs)*1e9,indexing="ij")
            _add_implants(t,np.c_[X.ravel(),Y.ravel(),Z.ravel()],_node_names(t["regs"],own),Nd,Na)
        if t.get("defects"):
            view=SD.MeshView(_node_names(t["regs"],own),tensor=(xs,ys,zs))
            dd=_apply_defects(t,view,mat,Nd,Na,mids,T,_face_gates_tensor(t,xs,ys,zs))
        api_ndata(_ip(mat),_dp(Nd),_dp(Na),_dp(np.zeros(len(mat))))
    else:
        if t["regs"]:
            m0=MATS[t["regs"][0].mat]; api_region(0,0,0,Nx-1,Ny-1,Nz-1,mids[m0],0.,0.)
        for r in t["regs"]:
            mx=mids[MATS[r.mat]]
            Nd=r.doping*1e6 if r.dtype=="n" else 0.
            Na=r.doping*1e6 if r.dtype=="p" else 0.
            if r.doping<=1e11 or r.mat in INSULATORS: Nd=Na=0.   # intrinsic / oxide
            # Half-open physical mapping, identical rule to contacts (span_idx)
            ix0,ix1=span_idx(xs,r.x0*1e-9,r.x1*1e-9)
            iy0,iy1=span_idx(ys,r.y0*1e-9,r.y1*1e-9)
            iz0,iz1=span_idx(zs,r.z0*1e-9,r.z1*1e-9)
            api_region(ix0,iy0,iz0,ix1,iy1,iz1,mx,Nd,Na)
    coords={"x":xs,"y":ys,"z":zs}; other={"x":("y","z"),"y":("x","z"),"z":("x","y")}
    for sh in t.get("sheets",[]):
        c=np.asarray(coords[sh.axis]); idx=int(np.argmin(np.abs(c-sh.pos*1e-9)))
        oa,ob=other[sh.axis]
        a0,a1=span_idx(coords[oa],sh.a0*1e-9,sh.a1*1e-9)
        b0,b1=span_idx(coords[ob],sh.b0*1e-9,sh.b1*1e-9)
        api_sheet({"x":0,"y":1,"z":2}[sh.axis],idx,a0,a1,b0,b1,sh.sigma*1e4)
    api_clrcon()
    P3=None; L3=(t["Lx"],t["Ly"],t["Lz"])
    for con in t["cons"]:
        i0,i1,j0,j1,k0,k1=con.to_idx6(xs,ys,zs)
        V=volt.get(con.label,con.V) if volt else con.V
        robin=con.bc==2 and con.face<=5           # oxide (Robin) gate on a face
        tox=con.eot() if robin else con.tox
        bc_c,pm_c,_=contact_core(con,t["regs"],L3,models)
        cid=_addcon(con.face,i0,i1,j0,j1,k0,k1,bc_c,V,pm_c,tox*1e-9,con.nox*1e4)
        if robin and cid>=0: _gate_stack(cid,con,mids,T)
        if cid>=0 and getattr(con,"shape",None) is not None:
            # shaped box contact: its nodes as a list (staircase of the outline)
            if P3 is None: P3=np.meshgrid(np.asarray(zs)*1e9,np.asarray(ys)*1e9,np.asarray(xs)*1e9,indexing="ij")
            m=SM.box_contact_mask(con,P3[2],P3[1],P3[0],L3).ravel()
            nodes=np.nonzero(m)[0]
            if len(nodes): api_cnodes(cid,len(nodes),_ip(nodes),_dp(np.zeros(len(nodes))))
    _load_defects(dd); _apply_tau0(t,mids)
    return xs,ys,zs

def _setup_tri(t, solver, models, T, volt):
    """setup_device on the triangular-prism mesh."""
    global _PRISM
    _PRISM=None
    api_init()
    mids={}
    for r in t["regs"]:
        m=MATS[r.mat]
        if m not in mids: mids[m]=_addmat(m,T)
    xs,ys,zs=make_grid(t,True)
    tm=dict(t); tm["mesh_hints"]=defect_hints(t)
    pm=SM.PrismMesh(tm,(xs,ys,zs),prism_axis(t,t.get("prism")),INSULATORS,thin=t.get("tri_thin",True))
    _set_solver(solver)
    N,E,rp,cj,h,ar,vol,pos=pm.graph()
    if not api_graph(N,E,_ip(rp),_ip(cj),_dp(h),_dp(ar),_dp(vol),_dp(pos)):
        raise MemoryError(f"Could not set up the prism mesh ({N:,} nodes, {E:,} edges).")
    api_models(models); api_caxis(CAXIS_ID[caxis_of(t)])
    own=pm.node_regions()
    mat,Nd,Na=_node_arrays(t["regs"],own,mids)
    if t.get("implants"): _add_implants(t,np.asarray(pos).reshape(-1,3)*1e9,_node_names(t["regs"],own),Nd,Na)
    dd=None
    if t.get("defects"):
        gf=[pm.contact_nodes(c) for c in t["cons"] if c.bc==2 and c.face<=5]
        view=SD.MeshView(_node_names(t["regs"],own),graph=(N,rp,cj,ar,vol,pos))
        dd=_apply_defects(t,view,mat,Nd,Na,mids,T,gf)
    api_ndata(_ip(mat),_dp(Nd),_dp(Na),_dp(pm.sheet_charge()))
    ins_id={mids[MATS[m]] for m in INSULATORS if MATS[m] in mids}
    kind=np.where(np.isin(mat,list(ins_id)),1,0).astype(np.int8)
    api_clrcon(); robin=[]; L3=(t["Lx"],t["Ly"],t["Lz"])
    for con in t["cons"]:
        V=volt.get(con.label,con.V) if volt else con.V
        rob=con.bc==2 and con.face<=5
        tox=con.eot() if rob else con.tox
        bc_c,pm_c,_=contact_core(con,t["regs"],L3,models)
        cid=_addcon(con.face,0,0,0,0,0,0,bc_c,V,pm_c,tox*1e-9,con.nox*1e4)
        nodes,areas=pm.contact_nodes(con)
        api_cnodes(cid,len(nodes),_ip(nodes),_dp(areas))
        if rob:
            _gate_stack(cid,con,mids,T)
            sn=nodes[kind[nodes]==0]
            if len(sn): robin.append((sn,con.face//2,con.face%2))
            kind[nodes[kind[nodes]!=0]]=2
        else:
            kind[nodes[(kind[nodes]!=0)|(con.bc==2)]]=2
    api_walls(_dp(pm.walls(kind,robin)))
    pm.kind_setup=kind; pm.mat_setup=mat
    _load_defects(dd); _apply_tau0(t,mids)
    _PRISM=pm
    return xs,ys,zs

# ══════════════════════════════════════════════════════════════
#  PULL SOLUTION
# ══════════════════════════════════════════════════════════════
_PULL_Q=[("phi",0,1.),("n",1,1e-6),("p",2,1e-6),("Ec",3,1.),("Ev",4,1.),
         ("Efn",5,1.),("Efp",6,1.),("Jx",7,1e-4),("Jy",8,1e-4),("Jz",9,1e-4),
         ("Jnx",20,1e-4),("Jny",21,1e-4),("Jnz",22,1e-4),       # electron current (holes: J - Jn)
         ("mn",10,1e4),("mp",11,1e4),("R",12,1e-6),("kind",13,1.),("Nnet",14,1e-6),
         ("Jg",27,1e-4),("Lqn",28,1.),("Lqp",29,1.),
         ("Qtrap",31,1e-6),("Ntrap",32,1e-6),
         ("Gii",33,1e-6),("Nion",35,1e-6)]  # J in A/cm2, quantum potentials in eV, traps in cm^-3, avalanche generation in cm^-3 s^-1
def pull():
    if _PRISM is not None and api_isgraph():
        d=_pull_prism(_PRISM)
    else:
        Nx,Ny,Nz=api_Nx(),api_Ny(),api_Nz(); N=Nx*Ny*Nz
        if N<=0: return None
        sh=(Nz,Ny,Nx)
        x=np.array([api_xs(i)*1e9 for i in range(Nx)])
        y=np.array([api_ys(j)*1e9 for j in range(Ny)])
        z=np.array([api_zs(l)*1e9 for l in range(Nz)])
        buf=(D*N)()                        # bulk memcpy: one C call per quantity
        d=dict(Nx=Nx,Ny=Ny,Nz=Nz,x=x,y=y,z=z,mesh="rect",nodes=N)
        for key,idx,sc in _PULL_Q:
            api_bulk(idx,buf)
            d[key]=np.frombuffer(buf,dtype=np.float64,count=N).copy().reshape(sh)*sc
        # the finite-volume face currents (A/cm2, float32): exact flowlines (stream function)
        for key,ax,cr in (("Fx",0,0),("Fy",1,0),("Fz",2,0),("Fnx",0,1),("Fny",1,1),("Fnz",2,1)):
            if api_faceJ(ax,cr,buf):
                d[key]=(np.frombuffer(buf,dtype=np.float64,count=N)*1e-4).astype(np.float32).reshape(sh)
    # oxide / metal nodes carry no carriers: blank them (NaN) in carrier plots
    semi = d["kind"]==0
    for key in ("n","p","mn","mp","R","Efn","Efp"):
        d[key]=np.where(semi,d[key],np.nan)
    for key in ("n","p"):
        d[key]=np.where(semi,np.maximum(d[key],1e-30),np.nan)
    d["semi"]=semi
    # terminal currents
    nc=_lib.api3_get_ncon() if hasattr(_lib,"api3_get_ncon") else 0
    d["I"]=[api_conI(c) for c in range(nc)]; d["A"]=[api_conA(c) for c in range(nc)]
    d["Ifl"]=[api_conF(c) for c in range(nc)]
    d["Vs"]=[api_Vsol(c) for c in range(nc)]
    d["Iraw"]=[api_conIraw(c) for c in range(nc)]     # each contact's own flux (no Kirchhoff substitution)
    d["conv"]=bool(api_conv())                         # convergence of THIS solution
    pos=(D*3)(); E=api_insE(pos)                       # largest field in the insulators (gate oxide)
    d["Eins"]=(float(E),[pos[0]*1e9,pos[1]*1e9,pos[2]*1e9]) if E==E and E>0 else (float("nan"),None)
    return d

def _pull_prism(pm):
    """Solution of a prism mesh resampled onto its tensor lines (every node of
    the prism mesh is one of them; the thinned-out ones are interpolated
    inside their triangle - from semiconductor nodes only for carrier
    quantities, from the dominant node's material for band edges)."""
    N=pm.N; buf=(D*N)()
    def get(idx,sc):
        api_bulk(idx,buf); return np.frombuffer(buf,dtype=np.float64,count=N).copy()*sc
    kind=get(13,1.); semi=kind==0
    mat=getattr(pm,"mat_setup",None)
    x,y,z=(c*1.0 for c in pm.lines)
    d=dict(Nx=len(x),Ny=len(y),Nz=len(z),x=x,y=y,z=z,mesh="tri",nodes=N,prism=pm)
    raw={"kind":kind,"semi":semi}
    for key,idx,sc in _PULL_Q:
        if key=="kind": d[key]=pm.to_display(kind,"dom"); continue
        v=get(idx,sc); raw[key]=v
        if key in ("n","p"): d[key]=pm.to_display(np.maximum(v,1e-300),"log",mask=semi)
        elif key in ("Nnet","Nion"): d[key]=pm.to_display(v,"dom")
        elif key in ("Ec","Ev"): d[key]=pm.to_display(v,"lin",mat=mat)
        elif key=="phi": d[key]=pm.to_display(v,"lin")
        else: d[key]=pm.to_display(v,"lin",mask=semi)
    # the node values themselves (cross-section plots on the triangulation)
    for key in ("n","p","mn","mp","R","Efn","Efp"): raw[key]=np.where(semi,raw[key],np.nan)
    for key in ("n","p"): raw[key]=np.where(semi,np.maximum(raw[key],1e-30),np.nan)
    d["raw"]=raw
    return d
_lib.api3_get_ncon.restype=I; _lib.api3_get_ncon.argtypes=[]

# ══════════════════════════════════════════════════════════════
#  EXPERIMENT ENGINE  (GUI-independent: nets, sweeps, floating nodes)
# ══════════════════════════════════════════════════════════════
def _opt(fn,res,*args,default=None):
    """Optional binding: a no-op returning `default` if the .so predates it."""
    try: return _f(fn,res,*args)
    except AttributeError: return (lambda *a: default)
api_stop    = _opt("api3_request_stop",V)          # cooperative stop (any thread)
api_unstop  = _opt("api3_clear_stop",V)
api_prog    = _opt("api3_get_progress",V,DP)       # 8 doubles, see core
api_Vsol    = _opt("api3_get_contact_Vsolved",D,I,default=float("nan"))
api_threads = _opt("api3_set_threads",V,I)
api_aa      = _opt("api3_get_aa_depth",I,default=0)
api_gstack  = _opt("api3_set_gate_stack",I,I,I,IP,DP,default=0)   # cid,nl,mat idx,t(m)
api_ntp     = _opt("api3_get_ntp",I,I,default=0)                   # tunnelling paths (-1: all)
# general box-method meshes (triangular prisms) and node-wise device data
api_graph   = _opt("api3_set_mesh_graph",I,I,I,IP,IP,DP,DP,DP,DP,default=0)  # N,E,rp,cj,h,ar,vol,pos
api_isgraph = _opt("api3_is_graph",I,default=0)
api_ndata   = _opt("api3_set_node_data",V,IP,DP,DP,DP)                     # mat,Nd,Na,Nf per node
api_cnodes  = _opt("api3_set_con_nodes",I,I,I,IP,DP,default=0)            # cid,n,nodes,areas
api_walls   = _opt("api3_set_walls",V,DP)                                  # 6 per node
# defects: deep-level species, per-node trap densities, fixed charge
api_trapsp  = _opt("api3_trap_species",I,I,I,D,D,D,default=-1)             # type,ref,E(eV),sn,sp(m^2)
api_trapadd = _opt("api3_trap_add",I,I,I,IP,DP,default=0)                  # sid,n,nodes,dens(m^-3)
api_qadd    = _opt("api3_charge_add",I,I,IP,DP,default=0)                  # n,nodes,rho(q/m^3)
api_settau  = _opt("api3_set_mat_tau",I,I,D,D,default=0)                    # mat idx, tau_n0, tau_p0 (s)
api_csums   = _opt("api3_carrier_sums",V,DP)                                # out[2]: sum n dV, sum p dV
# transient (time domain, see run_transient): BDF1/BDF2 storage terms in the core
api_trbegin = _opt("api3_tr_begin",I,default=0)                             # present state = level at t = 0
api_trrest  = _opt("api3_tr_restart",V)                                     # input corner: BDF1 from the newest level
api_trstep  = _opt("api3_tr_step",I,D,I,I,D,DP,default=0)                   # dt, order, guess, vscale, out[8]
api_trstep2 = _opt("api3_tr_step2",I,D,I,I,D,I,I,D,D,D,DP,default=0)       # ... + driven mask, mode, p1, p2, p3 (see core)
api_trnewton= _opt("api3_tr_newton_ok",I,default=0)                         # 1: coupled Newton fits this mesh
api_trmethod= _opt("api3_tr_method",V,I,D)                                  # 0 Newton where it fits, 1 Gummel; max flops
# steady state: the coupled Newton (2-D devices too, own sparse direct solver) or the Gummel loop
api_method  = _opt("api3_set_method",V,I)                                    # 0 auto (Newton, Gummel where it fails), 1 Newton, 2 Gummel
api_getmeth = _opt("api3_get_method",I,default=2)
api_dcused  = _opt("api3_get_dc_used",I,default=2)                           # last step: 1 Newton, 2 Gummel, 4 Gummel after Newton failed
api_nwinfo  = _opt("api3_nw_info",I,DP,default=0)                            # out[10]: path, z-invariant, flops, bytes, tiny pivots, 4 timers, factorisations
api_nwset   = _opt("api3_nw_set",D,I,D,default=0.)                           # tuning knob (see core), returns the old value
api_nwmob   = _opt("api3_nw_mobcheck",I,D,DP,default=0)                      # Jacobian check incl. the mobility (out[9])
api_tracc   = _opt("api3_tr_accept",I,D,default=0)                          # keep the level just solved (t)
api_trback  = _opt("api3_tr_restore",I,default=0)                           # back to the newest held level
api_trend   = _opt("api3_tr_end",V)
api_trload  = _opt("api3_tr_load",V,D,D)                                    # load in series: C (F), Rp across it (ohm)
api_trvout  = _opt("api3_tr_vout",D,default=0.)                             # the load's voltage at the last level
api_trsetvo = _opt("api3_tr_setvo",V,D)                                     # set it at every held level (a jump)
api_trget   = _opt("api3_tr_get",I,DP,DP,DP,default=0)                      # Q, I_cond, I_disp per contact
api_trinfo  = _opt("api3_tr_info",D,DP,DP,default=0.)                       # t of the newest level; QF range
QE=1.602176634e-19                                                          # elementary charge (C)

def carrier_charge():
    """Electron and hole charge stored in the semiconductor, (q sum n dV,
    q sum p dV) in C per simulated cell - NaN with a core that predates it."""
    b=(D*2)(float("nan"),float("nan")); api_csums(b)
    return b[0]*QE,b[1]*QE
# model switches (api3_set_models): bit 0..9
M_BGN,M_TAU,M_VSAT,M_QC,M_LB,M_TUN = 1,2,4,8,16,32
M_TE,M_SBT = 64,128        # metal contacts: thermionic emission + image force; barrier tunnelling
M_II = 256                 # impact ionisation (avalanche generation, Chynoweth law)
M_INC = 512                # incomplete ionisation of dopants (materials with level data: 4H-SiC)
M_DEFAULT = M_BGN|M_TAU|M_VSAT|M_TE|M_SBT|M_INC
# the c-axis of hexagonal crystals (4H-SiC: anisotropic mobility); "y" = the
# wafer normal of the templates' vertical devices
CAXES = ("y","x","z","off")
CAXIS_ID = {"x":0,"y":1,"z":2,"off":-1}
def caxis_of(t):
    """The c-axis of a device dict: 'x', 'y' (default), 'z' or 'off'."""
    c=str(t.get("caxis") or "y").lower()
    return c if c in CAXIS_ID else "y"

def progress():
    """(t of the running ramp, Gummel it, residual, steps, phase, total its)"""
    b=(D*8)(); api_prog(b); return tuple(b[:6])

def con_groups(cons):
    """Electrical nodes of the device: [(key, [contact indices])].  Contacts
    that share a net name form one node (key = net name); every other contact
    is its own node (key = its label; made unique if labels repeat)."""
    out=[]; where={}
    for k,c in enumerate(cons):
        net=(getattr(c,"net","") or "").strip()
        if net:
            if net in where: out[where[net]][1].append(k); continue
            where[net]=len(out); out.append([net,[k]])
        else:
            key=c.label; n=2
            while key in where: key=f"{c.label} #{n}"; n+=1
            where[key]=len(out); out.append([key,[k]])
    return [(k,v) for k,v in out]

def group_of(cons,key):
    """Contact indices of the node `key` (net name or label), [] if unknown."""
    for k,idx in con_groups(cons):
        if k==key: return list(idx)
    return []

def group_label(cons,key,idx):
    if len(idx)>1 or getattr(cons[idx[0]],"net",""):
        return f"{key}  [net: {len(idx)} contact{'s' if len(idx)>1 else ''}]"
    return key

class Job:
    """Progress/stop record shared between a worker thread and the GUI."""
    def __init__(self,kind="run",N=1):
        self.kind=kind; self.N=max(1,N); self.k=0; self.ev=0; self.stop=False
        self.msg=""; self.t0=time.time()
    def request_stop(self):
        self.stop=True; api_stop()

def _fl_eval(fidx,V):
    """Put the floating node at V and solve: returns (I_net, tol, ok, V_reached).
    I_net = total current INTO the device through the node's contacts."""
    for c in fidx: api_setV(c,V)
    ok=api_resolve()
    Vr=api_Vsol(fidx[0])
    if Vr!=Vr: Vr=V
    nc=_lib.api3_get_ncon()
    Inet=sum(api_conI(c) for c in fidx)
    Imax=max([abs(api_conI(c)) for c in range(nc)]+[0.])
    Fl=sum(api_conF(c) for c in fidx)
    return Inet, max(1e-3*Imax, 3.*Fl, 1e-30), bool(ok), Vr

def solve_floating(fidx,V0,lo,hi,job=None,slope=None,vtol=1e-9,maxev=40,max_bad=0):
    """Zero-current (floating) node: find V in [lo,hi] such that the total
    current into the device through the contacts `fidx` vanishes.
    The current is non-decreasing in V and, by the maximum principle, the root
    lies between the lowest and highest applied voltages (lo, hi), so the
    bracket needs no evaluation of its ends.  Safeguarded secant (Illinois
    regula falsi once both signs are known, bisection as a fallback); every
    evaluation continues from the previous solution.  max_bad > 0: give up
    after that many evaluations in a row fail to converge (past avalanche
    breakdown every one would).
    Returns (V, I_net, converged, evaluations, dI/dV estimate)."""
    a,b=float(lo),float(hi); fa=fb=None; side=0
    x=min(max(float(V0),a),b); hist=[]; ok=False; fx=0.; xr=x; found=False; bad=0
    for ev in range(1,maxev+1):
        if job is not None:
            if job.stop: break
            job.ev=ev
        fx,tol,ok,xr=_fl_eval(fidx,x)
        hist.append((xr,fx))
        if ok and abs(fx)<=tol: found=True; break
        bad=0 if ok else bad+1
        if max_bad and bad>=max_bad: break
        if fx>0.: b,fb=xr,fx; side=(side-1 if side<0 else -1)
        else:     a,fa=xr,fx; side=(side+1 if side>0 else 1)
        if b-a<=vtol: found=ok; break
        cand=None
        if len(hist)>=2:                            # secant through the last two points
            (x1,f1),(x2,f2)=hist[-2],hist[-1]
            if f2!=f1 and x2!=x1: cand=x2-f2*(x2-x1)/(f2-f1)
        elif slope and slope>0.: cand=xr-fx/slope   # slope from the previous bias point
        if fa is not None and fb is not None and not (cand is not None and a<cand<b):
            fa2,fb2=fa,fb                           # Illinois: damp the stale end
            if side>=2: fb2=0.5*fb                  # a replaced twice -> b is stale
            if side<=-2: fa2=0.5*fa                 # b replaced twice -> a is stale
            cand=b-fb2*(b-a)/(fb2-fa2) if fb2!=fa2 else 0.5*(a+b)
        if cand is None or not (a<cand<b):
            cand=0.5*(a+b)
        # keep a minimum step so the secant cannot stall on a flat plateau
        if abs(cand-xr)<0.25*vtol: cand=xr+(0.25*vtol if fx<0 else -0.25*vtol)
        # The node sits on a rail when one transistor is off (inverter output
        # within nV of VDD): the current there is a steep linear function of
        # V, so the tolerance is on the CURRENT - a bracket of 0.1 mV would
        # leave microamps of spurious rail-to-rail current.
        x=min(max(cand,a),b)
    sl=None
    if len(hist)>=2:
        (x1,f1),(x2,f2)=hist[-2],hist[-1]
        if x2!=x1 and (f2-f1)/(x2-x1)>0: sl=(f2-f1)/(x2-x1)
    return xr,fx,found,len(hist),(sl or slope)

def run_sweep(cons,tgt,Vs,Ve,Np,flt=None,job=None,on_point=None,vapp=None,refine=True,max_fail=0,cap=None):
    """Sweep the node `tgt` (contact indices, driven together) from Vs to Ve in
    Np points, continuing from the present C state (setup_device first).
    Every point also records the electron and hole charge stored in the
    device (Qn, Qp in C: charge-control capacitances, the quasi-static f_T).
    vapp: applied voltage of every contact (default: the Con.V values); the
    non-swept, non-floating contacts are held there.
    flt: contact indices of a floating node solved for zero current at every
    point (e.g. an inverter output).  With refine=True an output jump larger
    than 8 % of the voltage span between neighbouring points is bisected
    (the steep part of a transfer curve gets its own points).
    on_point(k, rec) is called after every solved point (calling thread).
    max_fail: stop after this many points in a row fail to converge (at and
    just past avalanche breakdown the Gummel iteration fails at every point,
    and each failed point costs the solver its whole step-halving search);
    0 = never (the GUI uses 2 when impact ionisation is on).
    cap: dict(groups, ref[, dV]) (cap_roles) - also the quasi-static
    capacitance matrix of those terminals at every converged point (K,
    points x n x n, F per cell; capm/capr/capn: meeting edges, reciprocity
    and charge-conservation errors - see cap_matrix); not with flt.
    Returns a dict of numpy arrays ordered along the sweep (+ 'stop_fail':
    the voltage where max_fail stopped it, NaN if it did not)."""
    nc=len(cons); Np=max(1,int(Np))
    vapp=list(vapp) if vapp is not None else [c.V for c in cons]
    tgt=list(tgt); flt=[c for c in (flt or []) if c not in tgt]
    if flt: cap=None
    for c in range(nc):
        if c not in tgt and c not in flt: api_setV(c,vapp[c])
    Vv=np.linspace(Vs,Ve,Np) if Np>1 else np.array([float(Vs)])
    R=dict(V=[],I=[],F=[],conv=[],Vf=[],nev=[],t=[],Qn=[],Qp=[],dcm=[])
    if cap: R.update(K=[],capm=[],capr=[],capn=[])
    fixed=[vapp[c] for c in range(nc) if c not in flt and c not in tgt]
    span=max(fixed+[Vs,Ve])-min(fixed+[Vs,Ve]) or 1.
    st={"slope":None}
    if job is not None: job.N=Np; job.extra=0
    def solve_at(Vt,guess):
        for c in tgt: api_setV(c,Vt)
        if flt:
            f=fixed+[Vt]; lo,hi=min(f),max(f)
            Vx,fx,ok,ne,sl=solve_floating(flt,min(max(guess,lo),hi),lo,hi,job,st["slope"],
                                          max_bad=1 if max_fail else 0)
            st["slope"]=sl
        else:
            ok=bool(api_resolve()); ne=1; Vx=float("nan")
        Vr=api_Vsol(tgt[0]); Qn,Qp=carrier_charge()
        rec=dict(V=(Vr if Vr==Vr else Vt),I=[api_conI(c) for c in range(nc)],
                 F=[api_conF(c) for c in range(nc)],conv=bool(ok),Vf=Vx,nev=ne,t=time.time(),Qn=Qn,Qp=Qp,
                 dcm=int(api_dcused()))
        if cap:
            n=len(cap["groups"]); r=None
            if ok and not (job is not None and job.stop):
                vc=list(vapp)
                for c in tgt: vc[c]=Vt
                r=cap_matrix(cons,cap["groups"],vapp=vc,dV=cap.get("dV"),ref=cap.get("ref"),restore=True,job=job)
            rec.update(K=r["K"] if r else np.full((n,n),np.nan),capm=r["meet"] if r else -1,
                       capr=r["recip"] if r else np.nan,capn=r["neutral"] if r else np.nan)
        for kk in R: R[kk].append(rec[kk])
        if on_point: on_point(len(R["V"])-1,rec)
        return rec
    def guess_at(Vt):
        if not flt: return 0.
        if not R["V"]: return vapp[flt[0]]
        V=np.array(R["V"]); Vf=np.array(R["Vf"],dtype=float)
        o=np.argsort(np.abs(V-Vt))
        if len(o)>=2 and V[o[0]]!=V[o[1]]:
            a,b=o[0],o[1]; return Vf[a]+(Vf[a]-Vf[b])*(Vt-V[a])/(V[a]-V[b])
        return Vf[o[0]]
    dVmax=0.08*span; dVin_min=abs(Ve-Vs)/max(Np-1,1)/32.; budget=3*Np
    prev=None; nfail=0; stop_fail=float("nan")
    for k,Vt in enumerate(Vv):
        if job is not None:
            if job.stop: break
            job.k=k; job.ev=0
        rec=solve_at(Vt,guess_at(Vt))
        nfail=0 if rec["conv"] else nfail+1
        if max_fail and nfail>=max_fail and k<len(Vv)-1:
            stop_fail=float(Vt); break
        if flt and refine and prev is not None:
            stack=[(prev,rec)]
            while stack and budget>0 and not (job is not None and job.stop):
                a,b=stack.pop()
                if abs(b["Vf"]-a["Vf"])<=dVmax or abs(b["V"]-a["V"])<=dVin_min: continue
                Vm=0.5*(a["V"]+b["V"])
                m=solve_at(Vm,0.5*(a["Vf"]+b["Vf"])); budget-=1
                if job is not None: job.extra=getattr(job,"extra",0)+1
                stack.append((m,b)); stack.append((a,m))
        prev=rec
    if cap and R["V"] and not (job is not None and job.stop):
        api_resolve()              # currents and fields of the last point, not of its last C-V perturbation
    out={k:np.array(v) for k,v in R.items()}
    if len(out["V"]):
        o=np.argsort(out["V"],kind="stable")
        if Ve<Vs: o=o[::-1]
        out={k:v[o] for k,v in out.items()}
    out["conv"]=out["conv"].astype(bool) if len(out["conv"]) else np.zeros(0,bool)
    out["stop_fail"]=stop_fail
    return out

# ── transient (time domain; GUI-independent: the Sweep page, the comparison grid, semiagent and validate.py use these) ──
# The core integrates the carrier continuity equations in time (BDF1/BDF2 storage
# terms, the displacement current from the electrode charges) and, on a tensor
# mesh whose band fits, solves every time level by Newton's method on the
# coupled (psi, n, p) - with the driven terminal's circuit as one more unknown.
# Here: the source waveforms, the step-size control (local truncation error,
# corners of the input), the start (the DC operating point with the circuit)
# and the numbers of the waveforms (reverse recovery, storage time,
# rectification).
TR_WAVES=[("sine","sine"),("square","square wave"),("pulse","pulse"),("step","step"),("triangle","triangle"),
          ("dc","constant"),("pwl","piecewise linear")]
TR_CIRCUITS=[("RL","voltage source + series R, L"),("V","voltage source (no series R)"),("I","current source")]
TR_MAX_SNAPS=60            # states kept for the time slider / GIF
_TR_DEBUG=bool(os.environ.get("SEMISIM_TRDEBUG"))
_TR_PI=os.environ.get("SEMISIM_STEPCTL","pi").lower()!="elementary"   # the PI step controller (else the elementary rule)

def wave_period(w):
    """Period (s) of a periodic waveform, None otherwise."""
    k=w.get("kind","sine"); f=float(w.get("f",0.) or 0.)
    if k in ("sine","square","triangle") and f>0: return 1./f
    if k=="pulse" and f>0: return 1./f
    return None

def _wave_edges(w):
    """Square / pulse shape inside one period: (rise, high, fall) durations."""
    T=wave_period(w); tr=max(float(w.get("tr",0.) or 0.),0.); tf=max(float(w.get("tf",tr) or 0.),0.)
    if w.get("kind")=="square":
        if T:
            if tr<=0: tr=0.01*T
            if tf<=0: tf=tr
            hi=max(float(w.get("duty",0.5))*T-tr,0.)
        else: hi=0.
    else:
        hi=max(float(w.get("tw",0.) or 0.),0.)
    return tr,hi,tf

def wave_value(w,t):
    """The source waveform w (dict) at time t (s)."""
    k=w.get("kind","sine"); v0=float(w.get("v0",0.)); v1=float(w.get("v1",1.)); td=float(w.get("td",0.) or 0.)
    if k=="dc": return v1
    if k=="pwl":
        P=sorted((float(a),float(b)) for a,b in (w.get("pts") or [[0.,v1]]))
        ts=[p[0] for p in P]; vs=[p[1] for p in P]
        return float(np.interp(t,ts,vs))
    if t<td: return (0.5*(v0+v1)) if k=="sine" else v0
    s=t-td
    if k=="sine":
        f=float(w.get("f",1e3)); return 0.5*(v0+v1)+0.5*(v1-v0)*math.sin(2*math.pi*f*s)
    if k=="step":
        tr=max(float(w.get("tr",0.) or 0.),0.)
        return v1 if s>=tr else v0+(v1-v0)*s/tr
    if k=="triangle":
        T=wave_period(w) or 1.; x=(s/T)%1.
        return v0+(v1-v0)*(2*x if x<0.5 else 2-2*x)
    T=wave_period(w); tr,hi,tf=_wave_edges(w)
    if T: s=s%T
    if s<tr: return v0+(v1-v0)*s/tr
    if s<tr+hi: return v1
    if s<tr+hi+tf: return v1+(v0-v1)*(s-tr-hi)/tf
    return v0

def wave_breaks(w,t_end):
    """The corners of the waveform in (0, t_end] (sorted): its value or slope
    jumps there, so the integration restarts (BDF1, a short step)."""
    k=w.get("kind","sine"); td=float(w.get("td",0.) or 0.); out=[]
    if k=="dc": return []
    if k=="pwl": return sorted(float(a) for a,_ in (w.get("pts") or []) if 0.<float(a)<=t_end)
    if k=="sine": return [td] if 0.<td<=t_end else []
    if k=="step":
        tr=max(float(w.get("tr",0.) or 0.),0.)
        out=[td,td+tr] if tr>0 else [td]
    else:
        T=wave_period(w)
        if k=="triangle":
            shape=[0.,0.5*T]
        else:
            tr,hi,tf=_wave_edges(w); shape=[0.,tr,tr+hi,tr+hi+tf]
        if T:
            n=int(math.ceil(max(t_end-td,0.)/T))+1
            out=[td+i*T+x for i in range(n) for x in shape]
        else: out=[td+x for x in shape]
    out=sorted(set(round(x,18) for x in out if 0.<x<=t_end))
    return [float(x) for x in out]

def _tr_mask(drv):
    m=0
    for c in drv: m|=1<<int(c)
    return m

def run_transient(cons,drv,wave,circ,t_end,job=None,on_step=None,rtol=1e-3,dt_max=None,dt_first=None,
                  nsnap=TR_MAX_SNAPS,vapp=None,settle=True,max_steps=1000000,snap_span=None,order=2,steady=None):
    """Time-domain run: the terminal `drv` (contact indices, driven together)
    follows the source waveform `wave` (wave_value) through the circuit `circ`
    - dict(kind='RL', R=ohm, L=H): a voltage source with a series resistance
    and inductance; 'V': the source directly on the terminal; 'I': a current
    source (wave in A, into the device) - every value PER SIMULATED CELL.
    The other contacts stay at vapp (default: their Con.V).  Starts from the
    present C state (setup_device and a DC solve first): the DC operating
    point at the source's value at t = 0 is found first (settle; with a
    circuit by a pseudo-transient - the circuit's start must be its steady
    state).  Steps: local truncation error below rtol (BDF2, BDF1 for the two
    steps after every corner of the input), at most dt_max (default: a 40th
    of the period, a 200th of t_end).
    on_step(k, rec) after every accepted step.  Returns a dict of arrays:
    t, Vs (source), V (contact voltages), I (total contact currents, A per
    cell), Ic (conduction part), Q (electrode charges, C), Qn, Qp (stored
    electron / hole charge, C), Vo (the load's voltage), its, err, order -
    and snaps: up to nsnap states [(t, state)] at evenly spaced times (over
    snap_span = (t0, t1), default the whole run); plus stats.
    circ may hold a load in series with the terminal: C (F) with Rp (ohm, 0 =
    none) across it - a smoothing capacitor and its load; it starts
    discharged.  steady = dict(tol, max, out, acc) - a periodic source only:
    stabilized cycles.  The run goes on cycle after cycle (t_end is then
    ignored) until a cycle repeats the one before: the state at its end -
    every contact's current and charge, the terminal and load voltages, the
    stored electron and hole charge - differs from the state at its start
    by <= tol (each relative to its peak, or swing, over the cycle), and so
    does the distance to the periodic state estimated from how fast that
    change shrinks (d rho/(1 - rho), rho = the ratio of the last changes) -
    or `max` cycles have run; then `out` cycles more are recorded (the
    snapshots cover them; snap_span='last': their last period only).  With
    a load capacitor (acc, default on) its voltage at the cycle ends is
    extrapolated to its limit when it approaches geometrically (Aitken),
    and the cycles after the jump verify it.  stats['steady'] tells how it
    went (d: the changes, dw: the largest change point by point, jumps)."""
    nc=len(cons); drv=[int(c) for c in drv]; mask=_tr_mask(drv)
    vapp=list(vapp) if vapp is not None else [c.V for c in cons]
    kind=(circ or {}).get("kind","V"); R=float((circ or {}).get("R",0.) or 0.); Lh=float((circ or {}).get("L",0.) or 0.)
    Cl=float((circ or {}).get("C",0.) or 0.) if kind=="RL" else 0.; Rp=float((circ or {}).get("Rp",0.) or 0.)
    Cl=Cl if Cl>0 else 0.; Rp=Rp if (Rp>0 and Cl>0) else 0.
    if kind=="RL" and R<=0 and Lh<=0 and Cl<=0: kind="V"
    newton=bool(api_trnewton())
    for c in range(nc):
        if c not in drv: api_setV(c,vapp[c])
    T=wave_period(wave); t_end=float(t_end)
    st_on=bool(steady)
    if st_on:
        if not T: raise ValueError("stabilized cycles need a periodic source")
        st_tol=float(steady.get("tol",1e-3) or 1e-3); st_max=max(int(steady.get("max",100) or 100),3)
        st_out=max(int(steady.get("out",1) or 1),1); td_=float(wave.get("td",0.) or 0.)
        st_acc=bool(steady.get("acc",True))
        t_end=td_+(st_max+st_out)*T                   # the longest the run can take
    if not t_end>0: raise ValueError("the end time must be > 0")
    if dt_max is None: dt_max=min(T/40. if T else t_end/200.,t_end/200.)
    fixed=[vapp[c] for c in range(nc) if c not in drv]
    def vscale():
        vs=[abs(wave_value(wave,0.))]+[abs(v) for v in fixed]
        if kind!="I":
            for x in (float(wave.get("v0",0.)),float(wave.get("v1",1.))): vs.append(abs(x))
        return max(max(vs),1.)
    VSc=[vscale()]                                   # potential scale of the error norm (grows with the voltages seen)
    out=(D*8)()
    stats=dict(steps=0,rejected=0,failed=0,its=0,newton=newton,settle_steps=0,t0=time.time())
    gstate={"I_prev":None}
    def step(h,src,guess):
        """One time level at source value src: (ok, out). Newton: the circuit
        inside the core; Gummel: direct drive, or a secant on the terminal
        voltage for a circuit."""
        VS=VSc[0]
        if kind=="V": return api_trstep2(h,order,guess,VS,mask,1,src,0.,0.,out),list(out)
        if kind=="RL" and newton: return api_trstep2(h,order,guess,VS,mask,2,R,Lh,src,out),list(out)
        if kind=="I" and newton: return api_trstep2(h,order,guess,VS,mask,3,src,0.,0.,out),list(out)
        return _tr_secant(h,src,guess)
    def _tr_secant(h,src,guess):
        # Gummel path with a circuit: G V + I = S solved by a secant on V (each
        # evaluation a full time-level solve at that voltage)
        nh=stats.get("nh",1); hp=stats.get("hp",h)
        if nh>=3 and order>=2: w=h/hp; a0,a1,a2=(1+2*w)/(1+w),-(1+w),w*w/(1+w)
        else: a0,a1,a2=1.,-1.,0.
        Ih=gstate.get("Ih",[0.,0.]); Zl=Vh=0.
        if kind=="I": G,S=0.,src
        else:
            if Cl>0 and gstate.get("load"):
                Zl=1./(Cl*a0/h+(1./Rp if Rp>0 else 0.)); Vo=gstate["Vo"]; Vh=-Zl*Cl*(a1*Vo[0]+a2*Vo[1])/h
            Rt=R+Lh*a0/h+Zl; G=1./Rt; S=G*(src-Lh*(a1*Ih[0]+a2*Ih[1])/h-Vh)
        V=gstate.get("Vd",src if kind!="I" else 0.)
        hist=[]; ok=False; o=None
        for ev in range(30):
            ok=api_trstep2(h,order,0 if ev==0 else 1,VSc[0],mask,1,V,0.,0.,out); o=list(out)
            if not ok: return False,o
            I=sum(api_conI(c) for c in drv); F=G*V+I-S
            hist.append((V,F))
            if abs(F)<=1e-6*max(abs(I),abs(S),1e-30)+1e-15*abs(G*V):
                gstate["Vo_new"]=Zl*(S-G*V)+Vh if Zl>0 else 0.
                return True,o
            if len(hist)>=2 and hist[-1][0]!=hist[-2][0]:
                (x1,f1),(x2,f2)=hist[-2],hist[-1]; sl=(f2-f1)/(x2-x1)
            else:
                sl=G+gstate.get("dIdV",1e-12)
            if not sl>0: sl=G+abs(gstate.get("dIdV",1e-12))+1e-30
            V=V-F/sl
        return False,o
    # ---- start: the DC operating point at the source's value at t = 0
    api_trend(); api_trload(0.,0.)                 # (a load capacitor joins at t = 0, discharged)
    s0=wave_value(wave,0.)
    if kind=="V":
        for c in drv: api_setV(c,s0)
        api_resolve()
    if not api_trbegin():                  # nothing solved yet: the DC point at the contacts' voltages first
        api_resolve()
        if not api_trbegin(): raise RuntimeError("the transient cannot start: the DC solution at t = 0 did not converge")
    if kind!="V" and newton:
        if settle:
            # pseudo-transient: the source held at its t = 0 value, steps doubling
            # until the state no longer moves (the circuit's DC point)
            h=1e-12; t=0.; old=None; ok_settle=False; calm=0
            for k in range(300):
                if job is not None and job.stop: break
                ok,o=step(h,s0,0)
                if _TR_DEBUG: print(f"  settle t={t:.3e} h={h:.3e} ok={ok} its={o[3]:.0f} V={o[7]:.6g}",file=sys.stderr)
                if not ok:
                    api_trback(); h*=0.25
                    if h<1e-18: break
                    continue
                t+=h; api_tracc(t); stats["settle_steps"]+=1
                I=sum(api_conI(c) for c in drv); Vd=o[7]
                if old is not None and abs(I-old[0])<=1e-7*max(abs(I),abs(old[0]),1e-30) and abs(Vd-old[1])<=1e-7*max(abs(Vd),1.):
                    calm+=1
                    if calm>=3 and h>=1e-4: ok_settle=True; break
                else: calm=0
                old=(I,Vd); h*=2. if k>3 else 1.5
            stats["settled"]=ok_settle
            api_trbegin()                              # the settled state is t = 0
    if Cl>0:
        if newton: api_trload(Cl,Rp)
        gstate["load"]=True; gstate["Vo"]=[0.,0.]; gstate["Vo_new"]=0.
    # ---- the run
    corners=wave_breaks(wave,t_end)
    if st_on:                                       # cycle ends: steps land there (no restart), the cycles are compared
        soft=[td_+k*T for k in range(1,st_max+st_out+1)]
        cs=set(round(x,18) for x in corners)
        bps=sorted(set([round(x,18) for x in corners+soft]+[round(t_end,18)]))
        bcorner=[x in cs for x in bps]
    else:
        bps=corners+[t_end]; bcorner=[True]*len(bps)
    if snap_span=="last": snap_span=(t_end-T,t_end) if T else None
    s0_,s1_=(0.,t_end) if not snap_span else (max(0.,float(snap_span[0])),min(t_end,float(snap_span[1])))
    snap_t=list(np.linspace(s0_,s1_,max(2,int(nsnap)))) if (nsnap and not st_on) else []
    snap_last=bool(st_on and snap_span is not None)
    rec=dict(t=[],Vs=[],V=[],I=[],Ic=[],Q=[],Qn=[],Qp=[],Vo=[],its=[],err=[],order=[])
    snaps=[]
    def record(t,src,o):
        Qb=(D*nc)(); Icb=(D*nc)(); Idb=(D*nc)(); api_trget(Qb,Icb,Idb)
        Qn,Qp=carrier_charge()
        V=[api_Vsol(c) if c not in drv else (o[7] if (o and o[7]) else api_Vsol(c)) for c in range(nc)]
        V=[float(v) if v==v else float(vapp[c]) for c,v in enumerate(V)]
        Vo=(float(api_trvout()) if newton else float(gstate.get("Vo_new",0.))) if Cl>0 else 0.
        r=dict(t=t,Vs=src,V=V,I=[api_conI(c) for c in range(nc)],Ic=list(Icb),Q=list(Qb),Qn=Qn,Qp=Qp,Vo=Vo,
               its=int(o[3]) if o else 0,err=float(o[0]) if o else -1.,order=int(o[4]) if o else 0)
        for kk in rec: rec[kk].append(r[kk])
        snap_now(t)
        if on_step: on_step(len(rec["t"])-1,r)
    def snap_now(t):
        while snap_t and t>=snap_t[0]-1e-15*max(t_end,1e-30):
            st=get_state()
            if st is not None: snaps.append((float(t),[np.asarray(a,np.float64) for a in st]))
            snap_t.pop(0)
    NPH=256
    def cycle_change(k):
        """How much cycle k differs from cycle k-1 (cycle ends: recorded
        indices cyc[k]): (de, dw).  de, the convergence measure: the change of
        the state from one cycle end to the next - every contact's current
        and electrode charge, the driven terminal's voltage, the load
        voltage, the stored electron and hole charge - each relative to that
        quantity's peak over cycle k (a stored charge: its swing).  Exact
        values at the cycle ends (the steps land there): free of where the
        steps fall in between; the state at a cycle end decides the next
        cycle.  dw, for the record: the largest change point by point of the
        current, the terminal voltage and the load voltage (interpolated at
        256 phases), relative to their peaks - its floor is the step
        control's own noise (~rtol), higher with sharp edges."""
        i0,i1,i2=cyc[k-2],cyc[k-1],cyc[k]
        Ia=np.asarray(rec["I"][i1:i2+1],float); Ipk=max(float(np.max(np.abs(Ia))),Ifloor[0],1e-300)
        Qfl=1e-3*Ipk*T                                   # (a charge floor: a thousandth of a peak current's period)
        de=0.
        def ch(q,fl):
            q=np.asarray(q,float); return abs(q[-1]-q[0])/max(float(np.max(np.abs(q))),fl,1e-300)
        for c in range(nc):
            de=max(de,ch(Ia[:,c],1e-6*Ipk),ch(np.asarray(rec["Q"][i1:i2+1],float)[:,c],Qfl))
        de=max(de,ch(np.asarray(rec["V"][i1:i2+1],float)[:,drv[0]],1e-3*VSc[0]))
        if Cl>0: de=max(de,ch(rec["Vo"][i1:i2+1],1e-3*VSc[0]))
        for key in ("Qn","Qp"):
            q=np.asarray(rec[key][i1:i2+1],float)
            if np.all(np.isfinite(q)): de=max(de,abs(q[-1]-q[0])/max(float(q.max()-q.min()),Qfl,1e-300))
        tt=np.asarray(rec["t"][i0:i2+1])
        qs=[(np.asarray(rec["I"][i0:i2+1])[:,drv].sum(axis=1),Ifloor[0]),
            (np.asarray(rec["V"][i0:i2+1])[:,drv[0]],1e-3*VSc[0])]
        if Cl>0: qs.append((np.asarray(rec["Vo"][i0:i2+1]),1e-3*VSc[0]))
        a=td_+(k-2)*T; ph=np.linspace(0.,T,NPH,endpoint=False); dw=0.
        for q,fl in qs:
            qa=np.interp(a+ph,tt,q); qb=np.interp(a+T+ph,tt,q)
            sc=max(float(np.max(np.abs(qa))),float(np.max(np.abs(qb))),fl,1e-300)
            dw=max(dw,float(np.max(np.abs(qb-qa)))/sc)
        return de,dw
    # t = 0 record (the start state; its currents are DC ones)
    o0=[0.]*8; o0[7]=api_Vsol(drv[0]) if drv else 0.
    Q0=(D*nc)(); api_trget(Q0,None,None)
    Qn,Qp=carrier_charge()
    r0=dict(t=0.,Vs=s0,V=[float(api_Vsol(c)) if api_Vsol(c)==api_Vsol(c) else float(vapp[c]) for c in range(nc)],
            I=[api_conI(c) for c in range(nc)],Ic=[api_conI(c) for c in range(nc)],Q=list(Q0),Qn=Qn,Qp=Qp,Vo=0.,its=0,err=0.,order=0)
    for kk in rec: rec[kk].append(r0[kk])
    if snap_t and snap_t[0]<=0.:
        st=get_state()
        if st is not None: snaps.append((0.,[np.asarray(a,np.float64) for a in st]))
        snap_t.pop(0)
    if on_step: on_step(0,r0)
    gstate["Ih"]=[sum(r0["I"][c] for c in drv),0.]; gstate["Vd"]=r0["V"][drv[0]] if drv else 0.
    t=0.; nh=1; bi=0; restart=True; h=None; hp=None
    dtmin=1e-9*t_end
    cyc={0:0}; Ifloor=[1e-30]                           # record index of every cycle end; current scale
    if st_on:
        stats["steady"]=dict(tol=st_tol,max=st_max,out=st_out,d=[],dw=[],est=None,rho=None,converged=False,cycles=None,
                             t_ss=None,jumps=0)
        if td_>0: cyc={}                              # cycle 1 starts at the delay
    st_done=False; last_jump=0; dvalid=[]; cut=False; jumped=False
    e_prev=None; was_cut=False                       # the PI step controller's memory
    while t<t_end*(1-1e-12) and stats["steps"]<max_steps:
        if job is not None and job.stop: break
        while bi<len(bps) and bps[bi]<=t*(1+1e-12)+1e-300: bi+=1
        tb=bps[bi] if bi<len(bps) else t_end
        tb_corner=bcorner[bi] if bi<len(bps) else True
        if restart:
            api_trrest(); nh=1; e_prev=None
            hr=(tb-t)/50.
            if dt_first: hr=min(hr,float(dt_first))
            if jumped: hr=min(hr,dt_max/50.); jumped=False      # (after a jump of the load: a short first step)
            h=hr if h is None else min(h,hr)
        h=min(h,dt_max,tb-t)
        if tb-t-h<0.2*h:                              # no sliver before a corner: land on it - after a cut
            h=tb-t if (not cut or tb-t<=h*(1+1e-9)) else 0.5*(tb-t)    # step, in two halves (never longer again)
        stats["nh"]=nh; stats["hp"]=hp if hp else h
        # a step that ends on a corner sees the source's value just before it
        # (a jump belongs to the next step, which restarts the integration)
        src=wave_value(wave,t+h-1e-9*h if (tb_corner and abs(t+h-tb)<=1e-12*max(t_end,1e-30)) else t+h)
        ok,o=step(h,src,0)
        if _TR_DEBUG: print(f"  tr t={t:.4e} h={h:.3e} ok={ok} its={o[3]:.0f} ord={o[4]:.0f} lte={o[0]:.2e},{o[1]:.2e},{o[2]:.2e} V={o[7]:.5g} nh={nh}",file=sys.stderr)
        if not ok:
            api_trback(); stats["failed"]+=1; h*=0.25; cut=True
            if h<dtmin: break
            continue
        p=int(o[4]) if o[4] else 1
        e=None
        if o[0]>=0: e=max(o[0],o[1],0.1*o[2])/rtol
        if e is not None and e>1.:
            api_trback(); stats["rejected"]+=1; cut=True
            h*=max(0.2,0.9*e**(-1./(p+1)))
            if h<dtmin: break
            continue
        t+=h; nh=api_tracc(t); stats["steps"]+=1; stats["its"]+=int(o[3]); hp=h; was_cut=cut; cut=False
        Inow=sum(api_conI(c) for c in drv)
        gstate["Ih"]=[Inow,gstate["Ih"][0]]; gstate["Vd"]=o[7] if o[7] else gstate.get("Vd",0.)
        if Cl>0 and not newton: gstate["Vo"]=[gstate.get("Vo_new",0.),gstate["Vo"][0]]
        record(t,src,o)
        VSc[0]=max(VSc[0],max(abs(v) for v in rec["V"][-1])); Ifloor[0]=max(Ifloor[0],1e-6*abs(Inow))
        on_bp=bi<len(bps) and abs(t-bps[bi])<=1e-12*max(t_end,1e-30)
        restart=on_bp and bcorner[bi]
        if st_on and on_bp and t>=td_-1e-9*T and abs((t-td_)/T-round((t-td_)/T))<1e-6:
            k=int(round((t-td_)/T)); cyc[k]=len(rec["t"])-1
            if k-2 in cyc and st_done:                  # the recorded cycles: their change, for the record
                de,dw=cycle_change(k); sd=stats["steady"]
                sd.setdefault("d_out",[]).append(de); sd.setdefault("dw_out",[]).append(dw)
            elif k-2 in cyc:
                sd=stats["steady"]; dk,dw=cycle_change(k); sd["d"].append(dk); sd["dw"].append(dw)
                if job is not None: job.cyc=k; job.dcyc=dk
                if k-2>=last_jump: dvalid.append(dk)         # both cycles after the last jump of the load
                dl=dvalid; conv=False; ests=[]
                if len(dl)>=2:
                    # the waveforms: the change, and the distance to the periodic state it implies
                    # when the changes shrink steadily (rho: their ratio); changes that do not
                    # shrink are the step control's noise - the cycles repeat as well as they can
                    sd["rho"]=rho=_geo_ratio(dl[-3:])
                    ests.append(dl[-1]*max(rho/(1.-rho),1.) if rho else dl[-1])
                ro=None; xv=[]; sc=1.
                if Cl>0:
                    # the load voltage at the cycle ends after the last jump (the value at the jump's
                    # own cycle end is the old one): a slow mode (R_load C) whose change per cycle can
                    # hide under the waveforms' noise - its own distance estimate
                    xv=[float(rec["Vo"][cyc[q]]) for q in range(max(last_jump+1,k-3),k+1) if q in cyc]
                    sc=max(max(abs(v) for v in rec["Vo"][cyc[k-1]:cyc[k]+1]),1e-3*VSc[0])
                    if len(xv)>=3:
                        dd=np.diff(xv); ro=_geo_ratio(np.abs(dd),signs=np.sign(dd))
                        ests.append(abs(dd[-1])/sc*(max(ro/(1.-ro),1.) if ro else 1.))
                if ests and (Cl<=0 or len(xv)>=3):
                    sd["est"]=max(ests); conv=dl[-1]<=st_tol and sd["est"]<=st_tol
                if _TR_DEBUG:
                    print(f"  cycle {k}: d {dk:.2e} jump@{last_jump} Vo {rec['Vo'][cyc[k]]:.6g} ro {ro} ests {ests} conv {conv}",file=sys.stderr)
                if not conv and st_acc and len(xv)>=4 and k<st_max-4:
                    # the load capacitor is the slow part: when its voltage at the cycle ends moves
                    # geometrically (three changes, one ratio), extrapolate it to the limit (Aitken),
                    # set it, and let the next cycles verify
                    dd=np.diff(xv[-4:]); r1=dd[1]/dd[0] if dd[0] else 0.; r2=dd[2]/dd[1] if dd[1] else 0.
                    if 0.3<r1<0.999 and 0.3<r2<0.999 and abs(r2-r1)<=0.25*(1.-r2):
                        dx=dd[2]*r2/(1.-r2); cap=200.*abs(dd[2]); dx=max(-cap,min(cap,dx))
                        if abs(dx)>st_tol*sc:
                            xs=xv[-1]+dx
                            if newton: api_trsetvo(xs)
                            else: gstate["Vo"]=[xs,xs]; gstate["Vo_new"]=xs
                            last_jump=k; dvalid=[]; sd["jumps"]+=1; restart=True; jumped=True
                            sd.setdefault("jump_t",[]).append(float(t))
                if conv or k>=st_max:
                    st_done=True; sd.update(converged=bool(conv),cycles=k,t_ss=t)
                    t_end=t+st_out*T                    # the stabilized cycles: recorded from here
                    s0_=t_end-T if snap_last else t
                    snap_t[:]=list(np.linspace(s0_,t_end,max(2,int(nsnap)))) if nsnap else []
                    snap_now(t)
            if job is not None and not st_done: job.frac=0.9*min(k/st_max,1.)
        if job is not None:
            job.k=stats["steps"]; job.ev=int(o[3])
            if not st_on: job.frac=t/t_end
            elif st_done: job.frac=0.9+0.1*min(max((t-stats["steady"]["t_ss"])/(st_out*T),0.),1.)
        if e is None: h*=1.5; e_prev=None
        else:
            # PI control (Gustafsson 1994): the last two error estimates set the
            # next step, which damps the grow-reject cycles of the elementary rule;
            # no growth right after a rejected or failed step
            k_=p+1.; e_=max(e,1e-10)
            fac=0.9*e_**(-1./k_) if (e_prev is None or not _TR_PI) else 0.9*e_**(-0.3/k_)*(e_prev/e_)**(0.4/k_)
            fac=min(2.,max(0.5,fac))
            if was_cut and _TR_PI: fac=min(fac,1.)
            h*=fac; e_prev=e_
    api_trend()
    if st_on and not st_done:                       # stopped (or a step failed) during the search: how far it got
        stats["steady"]["cycles"]=max([q for q in cyc if q>0] or [0])
    R={k:np.array(v,dtype=float) for k,v in rec.items()}
    R["snaps"]=snaps
    stats["dt"]=time.time()-stats["t0"]; stats["t_end"]=t; stats["done"]=bool(t>=t_end*(1-1e-9))
    R["stats"]=stats
    return R

def _geo_ratio(d,signs=None):
    """The ratio of a geometrically shrinking sequence of changes d (the last
    two or three, magnitudes): their mean ratio when every one is smaller
    than the one before, else 0 - not shrinking steadily: noise.  With the
    changes' signs: mixed signs are noise (0), one sign but not shrinking a
    mode too slow to tell from a drift (0.999, the most)."""
    d=[float(x) for x in d][-3:]
    if len(d)<2: return 0.
    shrinking=all(d[q]<d[q-1] for q in range(1,len(d))) and d[0]>0
    if signs is not None:
        s=[float(x) for x in signs][-len(d):]
        if any(x!=s[-1] or x==0 for x in s): return 0.
        if not shrinking: return 0.999
    if not shrinking: return 0.
    return min((d[-1]/d[0])**(1./(len(d)-1)),0.999)

# ── numbers of a transient (GUI-independent) ──
def tr_recovery(t,I,t_sw=None,frac=0.1):
    """Reverse recovery of a diode current I(t) (A, positive = forward) after
    it is switched off at t_sw (default: the first time it turns negative):
    t0 the zero crossing, I_RM the peak reverse current (a negative number),
    t_a = t(I_RM) - t0, t_rr (IEC 60747-2: from t0 to where the straight line
    through 0.9 I_RM and 0.25 I_RM on the recovering slope reaches zero),
    t_b = t_rr - t_a, softness S = t_b/t_a, Q_rr = the reverse charge
    (integral of -I from t0 until the current is back within frac of I_RM).
    None when the current never reverses."""
    t=np.asarray(t,float); I=np.asarray(I,float)
    if len(t)<4: return None
    k0=0
    if t_sw is not None:
        k0=int(np.searchsorted(t,t_sw))
    neg=np.where((I[k0:]<0)&(np.arange(len(I)-k0)>0))[0]
    if not len(neg): return None
    j=k0+int(neg[0])
    if j==0: return None
    t0=t[j-1]+(t[j]-t[j-1])*I[j-1]/(I[j-1]-I[j]) if I[j-1]>0 else t[j]
    # the reverse pulse: from j while I < 0 (until the current turns positive again)
    e=j
    while e<len(I) and I[e]<0: e+=1
    seg=slice(j,e); ts=t[seg]; Is=I[seg]
    m=int(np.argmin(Is)); IRM=float(Is[m]); tRM=float(ts[m])
    out=dict(t0=float(t0),IRM=IRM,tRM=tRM,ta=tRM-float(t0))
    # recovery: after the peak, |I| falls through 0.9 and 0.25 I_RM
    tail_t=ts[m:]; tail_I=Is[m:]
    def cross(level):
        for q in range(1,len(tail_I)):
            if tail_I[q-1]<=level<tail_I[q] or (tail_I[q]>=level and tail_I[q-1]<level):
                a,b=tail_I[q-1],tail_I[q]
                return float(tail_t[q-1]+(tail_t[q]-tail_t[q-1])*(level-a)/(b-a)) if b!=a else float(tail_t[q])
        return None
    t90,t25=cross(0.9*IRM),cross(0.25*IRM)
    if t90 is not None and t25 is not None and t25>t90:
        tend=t90+(t25-t90)*0.9/(0.9-0.25)              # the line reaches I = 0
        out.update(trr=tend-float(t0),tb=tend-tRM)
        out["S"]=out["tb"]/out["ta"] if out["ta"]>0 else float("nan")
    tq=cross(frac*IRM); tq=tq if tq is not None else float(ts[-1])
    mq=(t>=t0)&(t<=tq)
    tt=np.concatenate([[t0],t[mq],[tq]]); ii=np.concatenate([[0.],np.minimum(I[mq],0.),[np.interp(tq,t,np.minimum(I,0.))]])
    out["Qrr"]=float(-np.trapezoid(ii,tt)) if hasattr(np,"trapezoid") else float(-np.trapz(ii,tt))
    out["recovered"]=t25 is not None
    return out

def tr_cross(t,y,level=0.,after=None,falling=True):
    """First time after `after` where y crosses `level` (falling or rising), interpolated; None if never."""
    t=np.asarray(t,float); y=np.asarray(y,float)
    k0=int(np.searchsorted(t,after)) if after is not None else 0
    for q in range(max(k0,1),len(t)):
        a,b=y[q-1]-level,y[q]-level
        if (falling and a>0>=b) or (not falling and a<0<=b):
            return float(t[q-1]+(t[q]-t[q-1])*a/(a-b)) if a!=b else float(t[q])
    return None

def tr_rectifier(t,I,T,periods=1):
    """Rectification over the last `periods` full periods T of a current I(t)
    (positive = forward): the forward and reverse charges Q_f, Q_r (C) and
    eta = (Q_f - Q_r)/(Q_f + Q_r): 1 a perfect rectifier, 0 none (the
    reverse half-wave conducts as much as the forward one)."""
    t=np.asarray(t,float); I=np.asarray(I,float)
    if not T or t[-1]<T*periods: return None
    t1=t[-1]; t0=t1-T*periods
    tt=np.concatenate([[t0],t[t>t0]]); ii=np.interp(tt,t,I)
    trap=getattr(np,"trapezoid",None) or np.trapz
    Qf=float(trap(np.maximum(ii,0.),tt)); Qr=float(-trap(np.minimum(ii,0.),tt))
    return dict(Qf=Qf,Qr=Qr,eta=(Qf-Qr)/(Qf+Qr) if Qf+Qr>0 else float("nan"),t0=float(t0),t1=float(t1))

TR_DEFAULT=dict(tgt=None,wave=dict(kind="sine",v0=-10.,v1=10.,f=1e5,duty=0.5,tr=0.,tf=0.,td=0.,tw=0.,pts=[]),
                circ=dict(kind="RL",R=1.,L=0.,C=0.,Rp=0.),periods=3.,t_end=0.,rtol=1e-3,dtmax=0.,
                steady=dict(on=False,tol=1e-3,max=100,out=1,acc=True))

def tr_settings(d=None):
    """A complete transient settings dict (device file 'transient' block):
    missing keys from TR_DEFAULT."""
    s=copy.deepcopy(TR_DEFAULT)
    if d:
        for k,v in d.items():
            if k in ("wave","circ","steady") and isinstance(v,dict): s[k].update(copy.deepcopy(v))
            else: s[k]=copy.deepcopy(v)
    return s

TR_NEWTON_FLOPS=4e8        # the core's default (api3_tr_method): banded LU flops per factorisation
def tr_newton_fits(Nx,Ny,Nz,prism=False,method="auto"):
    """Whether the core solves this mesh by the coupled Newton method (time
    levels and DC steps), from the base node counts: 'band' - a quasi-1-D
    device (banded LU), '2d' - when the device is the same along z (a 2-D
    template extruded along z: one layer's sparse LU), 'sparse' - the whole
    mesh fits the sparse LU, '' - the Gummel loop (a prism mesh, a large 3-D
    mesh, or method 'gummel').  The core decides at run time (it checks z)."""
    if prism or str(method).lower()=="gummel": return ""
    n=sorted([int(Nx),int(Ny),int(Nz)]); kl=3*n[0]*n[1]+2; nu=3.*n[0]*n[1]*n[2]
    if 4.*nu*kl*kl<=TR_NEWTON_FLOPS and nu*(3.*kl+1.)<=6e7: return "band"
    if int(Nx)*int(Ny)*int(Nz)<=12000: return "sparse"
    if int(Nz)<=8 and int(Nx)*int(Ny)<=120000: return "2d"
    return ""

def tr_cells(L,power=None):
    """How many simulated cells make the die: the active area (power['area'],
    mm^2) over the cell footprint (its x-z face, L = (Lx, Ly, Lz) in nm); 1
    when no area is set - the circuit's values are then per cell."""
    try: Afp=float(L[0])*float(L[2])*1e-18
    except Exception: return 1.
    ar=float((power or {}).get("area",0.) or 0.)*1e-6
    return ar/Afp if (ar>0 and Afp>0) else 1.

def tr_steady(s):
    """The stabilized-cycles settings of s when they are on and the source is periodic, else None."""
    st=(s or {}).get("steady") or {}
    return st if (st.get("on") and wave_period((s or {}).get("wave") or {})) else None

def tr_end_time(s):
    """The run's end time (s): t_end, else `periods` periods of the source, else 3 x the delay + rise + width.
    Stabilized cycles: the longest the run can take (the delay + max + out periods)."""
    st=tr_steady(s)
    if st:
        return float(s["wave"].get("td",0.) or 0.)+(int(st.get("max",100) or 100)+int(st.get("out",1) or 1))*wave_period(s["wave"])
    te=float(s.get("t_end",0.) or 0.)
    if te>0: return te
    T=wave_period(s["wave"])
    if T: return max(float(s.get("periods",3.) or 3.),0.05)*T
    w=s["wave"]; base=float(w.get("td",0.) or 0.)+float(w.get("tr",0.) or 0.)+float(w.get("tw",0.) or 0.)+float(w.get("tf",0.) or 0.)
    if w.get("kind")=="pwl" and w.get("pts"): base=max(float(a) for a,_ in w["pts"])
    return 3.*base if base>0 else 1e-6

def tr_check(s,groups):
    """Problems of a transient settings dict (a list of text; empty = runnable)."""
    out=[]; w=s.get("wave") or {}; k=w.get("kind")
    if s.get("tgt") not in [g for g,_ in groups]: out.append("choose the driven terminal")
    if k not in [a for a,_ in TR_WAVES]: out.append(f"unknown waveform {k!r}")
    if k in ("sine","square","triangle") and not float(w.get("f",0.) or 0.)>0: out.append("the frequency must be > 0")
    if k=="pwl" and len(w.get("pts") or [])<2: out.append("a piecewise-linear source needs two points or more")
    if (s.get("circ") or {}).get("kind") not in [a for a,_ in TR_CIRCUITS]: out.append("unknown circuit")
    c=s.get("circ") or {}
    if any(float(c.get(q,0.) or 0.)<0 for q in ("R","L","C","Rp")): out.append("R, L, C and the load resistance must be >= 0")
    if float(c.get("C",0.) or 0.)>0 and c.get("kind")!="RL": out.append("a load capacitor needs the voltage source + R, L circuit")
    st=s.get("steady") or {}
    if st.get("on"):
        if not wave_period(w): out.append("stabilized cycles need a periodic source (sine, square, triangle, pulse with a frequency)")
        if not 1e-6<=float(st.get("tol",1e-3) or 0.)<=0.1: out.append("cycle tolerance 1e-6 ... 0.1")
        if not 3<=int(st.get("max",100) or 0)<=100000: out.append("at most 3 ... 100000 cycles")
        if not 1<=int(st.get("out",1) or 0)<=1000: out.append("1 ... 1000 stabilized cycles to record")
    if not tr_end_time(s)>0: out.append("the end time must be > 0")
    if not 1e-6<=float(s.get("rtol",1e-3))<=0.1: out.append("accuracy (rtol) 1e-6 ... 0.1")
    return out

def run_transient_dev(cons,s,L,power=None,vapp=None,job=None,on_step=None,nsnap=TR_MAX_SNAPS,last_period=False):
    """A transient as the Sweep page, the comparison grid and semiagent run it:
    settings s (tr_settings), the driven net s['tgt'], die values scaled to
    the simulated cell (tr_cells).  Returns the run_transient dict plus m
    (cells per die), tgt (contact indices), s, and its metrics (tr_metrics)."""
    s=tr_settings(s); groups=con_groups(cons)
    bad=tr_check(s,groups)
    if bad: raise ValueError("; ".join(bad))
    tgt=group_of(cons,s["tgt"]); m=tr_cells(L,power)
    c=dict(s["circ"]); w=dict(s["wave"])
    if c["kind"]=="RL":                                  # die values -> per cell (C shares the die's charge)
        c["R"]=float(c.get("R",0.) or 0.)*m; c["L"]=float(c.get("L",0.) or 0.)*m
        c["C"]=float(c.get("C",0.) or 0.)/m; c["Rp"]=float(c.get("Rp",0.) or 0.)*m
    if c["kind"]=="I":                                   # die current -> per cell
        for k in ("v0","v1"): w[k]=float(w.get(k,0.))/m
        if w.get("pts"): w["pts"]=[[float(a),float(b)/m] for a,b in w["pts"]]
    t_end=tr_end_time(s); dtm=float(s.get("dtmax",0.) or 0.) or None
    T=wave_period(w); st=tr_steady(s)
    span=("last" if st else (t_end-T,t_end)) if (last_period and T and t_end>T) else None
    R=run_transient(cons,tgt,w,c,t_end,job=job,on_step=on_step,rtol=float(s.get("rtol",1e-3)),dt_max=dtm,
                    nsnap=nsnap,vapp=vapp,snap_span=span,steady=st)
    R.update(m=m,tgt=tgt,s=s,t_end=float(R["t"][-1]) if len(R["t"]) else t_end)
    R["metrics"]=tr_metrics(R)
    return R

def tr_metrics(R):
    """The numbers of a transient (die values: currents x m): peaks, the
    reverse recovery of the last turn-off (t_rr, Q_rr, I_RM, t_a, t_b,
    softness), with a periodic source the rectification eta and the energy
    and mean power dissipated in the device over the last period."""
    t=np.asarray(R["t"],float); m=float(R.get("m",1.)); tgt=list(R.get("tgt") or [0]); s=R.get("s") or {}
    if len(t)<2: return dict(npts=int(len(t)))
    I=np.asarray(R["I"],float)[:,tgt].sum(axis=1)*m
    V=np.asarray(R["V"],float)[:,tgt[0]]
    out=dict(npts=int(len(t)),t_end=float(t[-1]),Imax=float(I.max()),Imin=float(I.min()),Vmax=float(V.max()),Vmin=float(V.min()),
             done=bool((R.get("stats") or {}).get("done",True)))
    w=s.get("wave") or {}; T=wave_period(w) if w else None
    trap=getattr(np,"trapezoid",None) or np.trapz
    t0=t[0]
    sd=(R.get("stats") or {}).get("steady")
    if isinstance(sd,dict):
        out.update(steady=True,stable=bool(sd.get("converged")),cycles=sd.get("cycles"),
                   dcyc=(sd.get("d") or [None])[-1],dw=(sd.get("dw") or [None])[-1],est=sd.get("est"),t_ss=sd.get("t_ss"),
                   jumps=int(sd.get("jumps") or 0))
    if T and t[-1]>=T*(1-1e-9):
        t0=t[-1]-T
        rr=tr_rectifier(t,I,T)
        if rr: out.update(eta=rr["eta"],Qf=rr["Qf"],Qr=rr["Qr"])
        mk=t>=t0-1e-15
        tt=np.concatenate([[t0],t[mk]]); P=np.interp(tt,t,V*I)
        E=float(trap(P,tt)); out.update(E=E,P=E/T)
        c=s.get("circ") or {}
        if float(c.get("C",0.) or 0.)>0 and R.get("Vo") is not None and len(R["Vo"])==len(t):
            Vo=np.interp(tt,t,np.asarray(R["Vo"],float))
            out.update(Vo=float(trap(Vo,tt))/T,ripple=float(Vo.max()-Vo.min()),Vo_max=float(Vo.max()),Vo_min=float(Vo.min()),
                       drift=float(Vo[-1]-Vo[0])/max(abs(float(trap(Vo,tt))/T),1e-30))   # per cycle; 0 when periodic
            Rp=float(c.get("Rp",0.) or 0.)
            if Rp>0: out.update(Pload=float(trap(Vo*Vo,tt))/T/Rp,Iload=out["Vo"]/Rp)
    # the last turn-off inside the window: the current goes from > 2 % of its peak to negative
    seg=t>=t0-1e-15
    ts,Is=t[seg],I[seg]
    if len(ts)>3 and Is.max()>0:
        thr=0.02*max(Is.max(),1e-30)
        pos=np.where(Is>thr)[0]
        if len(pos):
            k0=pos[0]
            rec=tr_recovery(ts[k0:],Is[k0:])
            if rec and abs(rec["IRM"])<0.005*max(Is.max(),1e-30):
                rec=None; out["no_recovery"]=True          # the reverse current is a trace: nothing to time
            if rec:
                for k in ("t0","IRM","ta","tb","trr","S","Qrr"):
                    if k in rec and rec[k]==rec[k]: out[k]=float(rec[k])
                out["recovered"]=bool(rec.get("recovered"))
                # the turn-off: forward current before it, di/dt through zero, the stored (hole) charge then
                t0_=out["t0"]; kz=int(np.searchsorted(t,t0_)); a,b=max(kz-3,0),min(kz+2,len(t)-1)
                if t[b]>t[a]: out["didt"]=float((I[b]-I[a])/(t[b]-t[a]))
                pre=np.where(t<t0_)[0]
                thr_on=0.02*max(float(I[pre].max()) if len(pre) else 0.,1e-30)
                up=[q for q in pre[1:] if I[q-1]<=thr_on<I[q]]      # the last switch-on before it (2 % of the
                                                                     # peak: not a junction's displacement current)
                if up: out["ton"]=float(t0_-t[up[-1]])               # (none: forward since the DC start)
                if len(pre):
                    kF=int(pre[np.argmax(I[pre])]); out["IF"]=float(I[kF])
                    if R.get("Qp") is not None and len(R["Qp"])==len(t):
                        Qs=(np.asarray(R["Qp"],float)-float(np.min(R["Qp"])))*m
                        out["QsF"]=float(Qs[kF]); out["Qs0"]=float(np.interp(t0_,t,Qs))
    return out

def tr_results(path,device,R,note=""):
    """Save a transient as a results file: the snapshots as states (t of each
    in its label), the waveforms and the settings as tool data."""
    nc=np.asarray(R["V"]).shape[1] if np.asarray(R["V"]).ndim==2 else 0
    states=[]
    for i,(ts,st) in enumerate(R.get("snaps") or []):
        k=int(np.argmin(np.abs(np.asarray(R["t"])-ts)))
        states.append(dict(name=f"snap{i}",label=f"t = {fmt_time(ts)}",t=float(ts),
                           Vs=[float(v) for v in np.asarray(R["V"])[k]],state=st))
    xa={f"tr_{k}":np.asarray(R[k]) for k in ("t","Vs","V","I","Ic","Q","Qn","Qp","Vo","its","err","order") if k in R}
    st=R.get("stats") or {}
    meta=dict(tool="transient",s=R.get("s"),m=float(R.get("m",1.)),tgt=list(R.get("tgt") or []),metrics=R.get("metrics") or {},
              stats={k:v for k,v in st.items() if isinstance(v,(int,float,bool,str))},t_end=R.get("t_end"))
    if isinstance(st.get("steady"),dict): meta["stats"]["steady"]=_jsonable(st["steady"])
    return save_results(path,device,states,[],extra=meta,extra_arrays=xa,note=note)

def tr_from_results(res):
    """The transient dict (as run_transient_dev returns it) of a read results
    file, None if the file holds no transient."""
    ex=res.get("extra") or {}
    if ex.get("tool")!="transient": return None
    xa=res.get("extra_arrays") or {}
    R={k[3:]:np.asarray(v) for k,v in xa.items() if k.startswith("tr_")}
    R["snaps"]=[(float(st.get("t",0.)),st.get("state")) for st in res.get("states") or [] if st.get("state") is not None]
    R.update(m=float(ex.get("m",1.)),tgt=list(ex.get("tgt") or []),s=ex.get("s"),metrics=ex.get("metrics") or {},
             stats=ex.get("stats") or {},t_end=ex.get("t_end"))
    return R

def tr_source_text(s):
    """A short description of a transient settings dict's source and circuit."""
    s=tr_settings(s); w=s["wave"]; c=s["circ"]; k=w.get("kind"); u="A" if c.get("kind")=="I" else "V"
    v0,v1=float(w.get("v0",0.)),float(w.get("v1",0.))
    if k=="sine": src=f"sine {v0:g}…{v1:g} {u}, {fmt_freq(w.get('f',0.))}"
    elif k in ("square","triangle"): src=f"{k} {v0:g}/{v1:g} {u}, {fmt_freq(w.get('f',0.))}"
    elif k=="pulse": src=f"pulse {v0:g}→{v1:g} {u}"+(f", {fmt_freq(w['f'])}" if float(w.get("f",0.) or 0.)>0 else "")
    elif k=="step": src=f"step {v0:g}→{v1:g} {u}"
    elif k=="dc": src=f"{v1:g} {u}"
    else: src="piecewise linear"
    if c.get("kind")=="RL":
        rl=[f"{float(c.get('R',0.)):g} Ω"]+([f"{float(c['L']):g} H"] if float(c.get("L",0.) or 0.)>0 else [])
        if float(c.get("C",0.) or 0.)>0:
            Cv=float(c["C"]); p_=next(((f_,u_) for f_,u_ in ((1.,"F"),(1e-3,"mF"),(1e-6,"µF"),(1e-9,"nF"),(1e-12,"pF"))
                                     if Cv>=f_*0.9995),(1e-15,"fF"))
            rl.append(f"{Cv/p_[0]:.4g} {p_[1]}"+(f" ∥ {float(c['Rp']):g} Ω" if float(c.get("Rp",0.) or 0.)>0 else ""))
        src+=", "+" + ".join(rl)
    if tr_steady(s): src+=", stabilized cycles"
    return f"{s.get('tgt')}: {src}"

def tr_summary(mt,short=False,tiny=False,cycles=None):
    """One line of a transient's numbers (tr_metrics); tiny: η, I_RM, t_rr
    only (a panel's title).  Stabilized cycles: after how many (cycles=None:
    not in the short form unless it was NOT stable)."""
    p=[]
    if tiny:
        if "eta" in mt: p.append(f"η {mt['eta']:.3f}")
        if "IRM" in mt and mt.get("IRM",0)<0: p.append(f"I_RM {mt['IRM']:.3g} A")
        if "trr" in mt: p.append(f"t_rr {fmt_time(mt['trr'])}")
        return " · ".join(p) or f"I {mt.get('Imin',0):.3g} … {mt.get('Imax',0):.3g} A"
    if "eta" in mt: p.append(f"η = {mt['eta']:.3f}")
    if "IRM" in mt and mt.get("IRM",0)<0: p.append(f"I_RM = {mt['IRM']:.3g} A")
    if "trr" in mt: p.append(f"t_rr = {fmt_time(mt['trr'])}")
    if "Qrr" in mt and mt["Qrr"]>0: p.append(f"Q_rr = {mt['Qrr']*1e6:.3g} µC" if mt["Qrr"]>=1e-7 else f"Q_rr = {mt['Qrr']*1e9:.3g} nC")
    if "S" in mt and not short: p.append(f"softness {mt['S']:.2f}")
    if "P" in mt: p.append(f"P = {mt['P']:.3g} W")
    if "Vo" in mt: p.append(f"V_load {mt['Vo']:.4g} V (ripple {mt['ripple']:.3g} V)")
    if "Pload" in mt and not short: p.append(f"P_load {mt['Pload']:.3g} W")
    if mt.get("steady") and (cycles or (cycles is None and (not short or not mt.get("stable")))):
        p.append(f"stable after {mt.get('cycles')} cycles" if mt.get("stable") else
                 f"NOT stable after {mt.get('cycles')} cycles (change {mt.get('dcyc') or 0:.1e})")
    if not p: p.append(f"I {mt.get('Imin',0):.3g} … {mt.get('Imax',0):.3g} A")
    return " · ".join(p)

def fmt_freq(f):
    """A frequency in the unit that suits it (Hz, kHz, MHz, GHz)."""
    a=abs(float(f))
    for u,s in (("GHz",1e9),("MHz",1e6),("kHz",1e3)):
        if a>=s: return f"{f/s:.4g} {u}"
    return f"{f:.4g} Hz"

def fmt_time(t):
    """A time in the unit that suits it (ns, µs, ms, s)."""
    a=abs(float(t))
    for u,f in (("s",1.),("ms",1e-3),("µs",1e-6),("ns",1e-9),("ps",1e-12)):
        if a>=f or u=="ps": return f"{t/f:.4g} {u}"
    return f"{t:g} s"

# ── sweep analysis (GUI-independent; the I-V tab and validate.py use these) ──
def avalanche_bv(V,J,conv,thr=0.,vmin=3.,floor=None):
    """Breakdown voltage of a sweep solved with impact ionisation: where the
    current runs away.  V: swept voltage, J: |current density| (A/cm^2) of
    the observed terminal, conv: converged flags, floor: the current
    resolution (A/cm^2; currents below it are round-off and do not count) -
    all in sweep order.  Returns (BV, how) or (None, why).  Tried in turn:
      1. thr > 0: the current density reaches thr (the data-sheet way, BV
         at a stated leakage), interpolated in log J;
      2. the solver stops converging after the current has started to
         multiply (or the failed point already carries 100x the current):
         near breakdown (M ~ 10-50) the Gummel iteration fails.  BV is where
         1/J, extrapolated from the last two converged points, reaches zero
         (1/J ~ 1/M falls linearly to zero at BV - for a junction and for
         the open-base transistor alike), but at least the last converged
         voltage; without two resolved points, the middle of the interval;
      3. the current jumps tenfold between neighbouring converged points (a
         series resistance can keep the solver converging past breakdown),
         counted from at least 4 floors (just above the floor a current is
         still mostly round-off).
    Only points with |V| >= vmin count (a forward-biased junction's current
    rises steeply too)."""
    V=np.asarray(V,float); J=np.abs(np.asarray(J,float)); cv=np.asarray(conv,bool)
    n=len(V)
    if n<3: return None,"too few points"
    res=np.isfinite(J)&(J>0)
    if floor is not None: res&=J>=np.asarray(floor,float)
    ok=cv&res; big=np.abs(V)>=vmin
    idx=np.where(ok)[0]
    if thr>0:
        for a,b in zip(idx[:-1],idx[1:]):
            if big[b] and J[a]<thr<=J[b]:
                la,lb=np.log(J[a]),np.log(J[b]); f=(np.log(thr)-la)/(lb-la) if lb>la else 1.
                return float(V[a]+f*(V[b]-V[a])),f"|J| reaches {thr:g} A/cm²"
    conv_idx=np.where(cv)[0]
    fail=[k for k in range(n) if not cv[k] and big[k] and np.any(conv_idx<k)]
    if fail:
        kf=fail[0]; prev=conv_idx[conv_idx<kf]
        k0=prev[-1]; kp=prev[-2] if len(prev)>=2 else None
        grow=bool(ok[k0]) and kp is not None and J[k0]>=1.3*(J[kp] if res[kp] else 0.)
        # or the failed point's (partial) state already carries a current far
        # above the last converged one (leakage below the resolution, then a
        # runaway - the open-base transistor)
        ref=J[k0] if res[k0] else (float(np.asarray(floor,float)[k0]) if floor is not None else 0.)
        jump=bool(np.isfinite(J[kf]) and J[kf]>0 and J[kf]>=100.*max(ref,1e-300))
        if grow or jump:
            BV=0.5*float(V[k0]+V[kf]); how=(f"the current runs away - the solver stops converging between "
                                            f"{V[k0]:.4g} and {V[kf]:.4g} V")
            if grow and res[kp] and J[k0]>J[kp] and V[k0]!=V[kp]:
                BV=float(V[k0])
                x=V[k0]+(V[k0]-V[kp])*(1./J[k0])/((1./J[kp])-(1./J[k0]))     # 1/J -> 0
                lim=V[k0]+3.*(V[k0]-V[kp])                  # at most three steps beyond the last point
                if (x-V[k0])*(V[k0]-V[kp])>=0 and abs(x-V[k0])<=abs(lim-V[k0]):
                    BV=float(x); how+=f"; 1/I extrapolates to zero at {x:.4g} V"
            return BV,how
    # a current only a few floors above the resolution is still mostly round-off (Newton's leakage below
    # breakdown reaches ~4 floors, more with some compilers): a tenfold rise counts from at least 4 floors
    ref=np.maximum(J,4.*np.asarray(floor,float)) if floor is not None else J
    for a,b in zip(idx[:-1],idx[1:]):
        if big[b] and J[b]>=10.*ref[a]:
            return float(V[a]),f"the current jumps {J[b]/J[a]:.0f}x between {V[a]:.4g} and {V[b]:.4g} V"
    return None,"no breakdown in the sweep range"

def early_voltage(V,I,conv):
    """Early voltage of an output characteristic (I_C vs V_CE at fixed V_BE,
    or I_D vs V_DS): a straight line I = a + b V fitted to the flat part of
    the curve - after the saturation knee, before any breakdown upturn -
    gives V_A = a/b (the line meets I = 0 at V = -V_A) and the output
    conductance g_o = b.  Works on magnitudes (PNP/PMOS curves too).
    Returns dict(VA, go, V0, V1, a, b, s) - s: the sign of V - or None."""
    V=np.asarray(V,float); I=np.asarray(I,float); cv=np.asarray(conv,bool)
    ok=cv&np.isfinite(I)&np.isfinite(V)
    if ok.sum()<5: return None
    V,I=V[ok],I[ok]
    sv=1. if V[np.argmax(np.abs(V))]>=0 else -1.
    m=(V*sv)>0
    if m.sum()<5: return None
    x=V[m]*sv; y=I[m]; o=np.argsort(x); x,y=x[o],y[o]
    if not np.all(np.diff(x)>0): x,iu=np.unique(x,return_index=True); y=y[iu]
    if len(x)<5: return None
    sy=1. if y[-1]>=0 else -1.; y=y*sy
    if y[-1]<=0: return None
    g=np.gradient(y,x)
    hi_=y>=0.3*y.max()                     # the flat part carries most of the current
    hi_[0]=hi_[-1]=False
    if not hi_.any(): return None
    j=int(np.argmin(np.where(hi_,g,np.inf)))
    gm=max(g[j],0.)
    tol=max(2.*gm,0.02*y[j]/max(x[j],1e-12))
    lo=hi=j
    while lo>0 and g[lo-1]<=tol: lo-=1
    while hi<len(g)-1 and g[hi+1]<=tol: hi+=1
    if hi-lo<2: return None
    b,a=np.polyfit(x[lo:hi+1],y[lo:hi+1],1)
    if not (b>0 and a>0): return None
    return dict(VA=float(a/b),go=float(b),V0=float(x[lo]*sv),V1=float(x[hi]*sv),a=float(a*sy),b=float(b*sy/sv),s=sv)

def bjt_gain_ft(V,Ib,Ic,Q,conv):
    """Current gain and quasi-static transit frequency along a Gummel sweep
    (V: the swept base voltage, V_CE held; Ib, Ic: base and collector
    currents; Q: the charge of the base's majority carrier stored in the
    device, C - holes for an NPN, electrons for a PNP).
       beta = I_C / I_B,   f_T = g_m / (2 pi C_in),
       g_m = dI_C/dV_BE,   C_in = dQ/dV_BE
    - the charge-control (low-frequency) estimate of the frequency where
    |h21| = 1: C_in holds the emitter and collector depletion charges and
    the stored minority charge, so the base pushing into the collector at
    high current (Kirk effect) shows as a fall of f_T past its peak.
    Returns dict(Ic, beta, fT, k) of numpy arrays over the converged points
    in |V| order (fT NaN where Q is unknown) - or None."""
    V=np.asarray(V,float); Ib=np.asarray(Ib,float); Ic=np.asarray(Ic,float)
    Q=np.asarray(Q,float) if Q is not None else np.full_like(V,np.nan)
    ok=np.asarray(conv,bool)&np.isfinite(Ic)&np.isfinite(Ib)&(np.abs(Ib)>0)
    if ok.sum()<3: return None
    V,Ib,Ic,Q=V[ok],Ib[ok],Ic[ok],Q[ok]
    o=np.argsort(np.abs(V)); V,Ib,Ic,Q=V[o],Ib[o],Ic[o],Q[o]
    keep=np.concatenate(([True],np.diff(V)!=0)); V,Ib,Ic,Q=V[keep],Ib[keep],Ic[keep],Q[keep]
    if len(V)<3: return None
    a=np.abs(Ic); beta=a/np.abs(Ib)
    # g_m = I_C d(ln I_C)/dV: no sinh-type error of a plain difference on coarse steps
    la=np.log(np.where(a>0,a,np.nan)); gm=np.abs(a*np.gradient(la,V))
    # f_T per interval between neighbouring points, dI_C/dQ = Delta I_C / Delta Q,
    # placed at the logarithmic mean current of the interval (IcT): on a coarse
    # Gummel sweep (I_C changing 2-3x per step) a point-wise value would sit at
    # the wrong current and shift the f_T peak (the Kirk current)
    if np.all(np.isfinite(Q)) and len(V)>=2:
        dI=np.abs(np.diff(a)); dQ=np.abs(np.diff(Q))
        fT=np.where(dQ>0,dI/(2.*np.pi*np.where(dQ>0,dQ,1.)),np.nan)
        a0,a1=a[:-1],a[1:]
        IcT=np.where((a0>0)&(a1>0)&(a0!=a1),(a1-a0)/np.log(np.where((a0>0)&(a1>0),a1/np.where(a0>0,a0,1.),2.)),0.5*(a0+a1))
    else: fT=np.full(max(len(V)-1,0),np.nan); IcT=0.5*(a[:-1]+a[1:])
    return dict(V=V,Ic=a,beta=beta,fT=fT,IcT=IcT,gm=gm)

KB_Q=8.617333262e-5          # Boltzmann constant / q (V/K)

def diode_ideality(V,J,T=300.,floor=None,decades=2.):
    """Ideality factor n and saturation current density J_0 of a forward
    diode branch J = J_0 exp(V/(n kT/q)): a straight line through ln J over
    the window of consecutive points (>= 3 points spanning >= `decades`
    decades, above 10x the resolution floor, V > 8 kT/q) with the smallest
    n - the ideal-diffusion part, away from depletion-region recombination
    at low bias and series resistance / high injection at high bias.
    Returns dict(n, J0, V0, V1) or None."""
    VT=KB_Q*(T if T else 300.)
    V=np.asarray(V,float); J=np.asarray(J,float)
    ok=np.isfinite(V)&np.isfinite(J)&(J>0)&(V>8.*VT)        # exp(V/nkT) >> 1 for n up to ~2
    if floor is not None: ok&=J>10.*np.abs(np.asarray(floor,float))
    V,J=V[ok],J[ok]
    if len(V)<3: return None
    o=np.argsort(V); V,J=V[o],J[o]; lj=np.log(J); need=decades*np.log(10.)
    best=None
    for i in range(len(V)-2):
        for k in range(i+2,len(V)):
            if lj[k]-lj[i]>=need: break
        else: break
        try: m,b=np.polyfit(V[i:k+1],lj[i:k+1],1)
        except Exception: continue
        if not m>0: continue
        n=1./(m*VT)
        if 0.5<n<10. and (best is None or n<best[0]): best=(n,float(np.exp(b)),float(V[i]),float(V[k]))
    if best is None: return None
    return dict(n=best[0],J0=best[1],V0=best[2],V1=best[3])

def subthreshold_swing(Vg,I,floor=None,decades=1.):
    """Subthreshold swing (mV/dec): the steepest straight line of log10|I|
    over windows of consecutive points spanning >= `decades` decades, all
    below 1 % of the largest current and above 10x the resolution floor (a
    single noisy pair near the floor cannot give a too-small SS).
    Returns dict(SS, V0, V1) or None."""
    Vg=np.asarray(Vg,float); I=np.abs(np.asarray(I,float))
    ok=np.isfinite(Vg)&np.isfinite(I)&(I>0)
    if floor is not None: ok&=I>10.*np.abs(np.asarray(floor,float))
    if ok.sum()<2: return None
    Imax=float(np.max(I[ok])); ok&=I<0.01*Imax
    Vg,I=Vg[ok],I[ok]
    if len(Vg)<2: return None
    o=np.argsort(Vg); Vg,I=Vg[o],I[o]; lg=np.log10(I)
    best=None
    for i in range(len(Vg)-1):
        for k in range(i+1,len(Vg)):
            if abs(lg[k]-lg[i])>=decades: break
        else: break
        if k-i>=2: m=np.polyfit(Vg[i:k+1],lg[i:k+1],1)[0]
        else: m=(lg[k]-lg[i])/(Vg[k]-Vg[i])
        if m==0: continue
        ss=abs(1e3/m)
        if best is None or ss<best[0]: best=(ss,float(Vg[i]),float(Vg[k]))
    if best is None: return None
    return dict(SS=best[0],V0=best[1],V1=best[2])

def threshold_voltage(Vg,I,Vds=None):
    """MOSFET threshold from a transfer curve (Ortiz-Conde et al. 2002):
    linear region (|V_DS| <= 0.1 V or unknown): tangent at maximum g_m,
    V_th = intercept - V_DS/2; saturation: tangent of sqrt|I_D| at its
    steepest point, V_th = intercept.  Returns dict(Vth, method, edge,
    gm, Vgm) or None; edge: the steepest point is at the end of the sweep."""
    Vg=np.asarray(Vg,float); I=np.abs(np.asarray(I,float))
    ok=np.isfinite(Vg)&np.isfinite(I)
    Vg,I=Vg[ok],I[ok]
    if len(Vg)<3: return None
    o=np.argsort(Vg); Vg,I=Vg[o],I[o]
    keep=np.concatenate(([True],np.diff(Vg)!=0)); Vg,I=Vg[keep],I[keep]
    if len(Vg)<3: return None
    gm=np.gradient(I,Vg)
    sat = Vds is not None and abs(Vds)>0.1
    if sat:
        y=np.sqrt(I); dy=np.gradient(y,Vg)
    else: y,dy=I,gm
    # the turn-on direction: the side where the current is larger
    sgn = 1. if I[-1]>=I[0] else -1.
    j=int(np.argmax(sgn*dy))
    if not sgn*dy[j]>0: return None
    Vint=Vg[j]-y[j]/dy[j]
    Vth = Vint if sat else Vint-(0.5*Vds if Vds is not None else 0.)
    return dict(Vth=float(Vth),method="sat" if sat else "lin",edge=j in (0,len(Vg)-1),
                gm=float(abs(gm[j])),Vgm=float(Vg[j]))

def contact_profile(s,cons,idx):
    """Current density through face contacts, node by node, from a pulled
    solution s: J into the device (A/cm^2) over each contact's nodes - how
    evenly a contact carries its current (emitter current crowding: the
    base current's lateral voltage drop debiases the middle of a wide
    emitter).  cons: the contacts of the solution, idx: the ones to show.
    Returns dict(parts=[(label, u, v, J(nu, nv), w(nu, nv))], axes=(U, V),
    skipped=[labels]) - u, v in nm along the face's two in-plane axes, w the
    node areas inside the contact (nm^2) - or None if no face contact."""
    x,y,z=s["x"],s["y"],s["z"]; Nx,Ny,Nz=len(x),len(y),len(z)
    comp={0:("Jx",1.),1:("Jx",-1.),2:("Jy",1.),3:("Jy",-1.),4:("Jz",1.),5:("Jz",-1.)}
    co={"X":x,"Y":y,"Z":z}
    def dual(c,lo,hi):                    # node widths clipped to [lo, hi]
        m=np.concatenate(([c[0]],0.5*(c[1:]+c[:-1]),[c[-1]]))
        return np.clip(np.minimum(m[1:],hi)-np.maximum(m[:-1],lo),0.,None)
    parts=[]; skipped=[]; axes=None
    for k in idx:
        c=cons[k]
        if c.face==6 or c.bc==2: skipped.append(c.label); continue
        i0,i1,j0,j1=c.to_idx(Nx,Ny,Nz,x,y,z)
        U,Vn=Con.FAXES[c.face]; cu,cv=co[U],co[Vn]
        key,sg=comp[c.face]; A=np.nan_to_num(s[key])*sg          # (Nz, Ny, Nx)
        e=(0 if c.face%2==0 else -1)
        if c.face in (0,1): J=A[j0:j1+1,i0:i1+1,e].T             # u = y, v = z
        elif c.face in (2,3): J=A[j0:j1+1,e,i0:i1+1].T           # u = x, v = z
        else: J=A[e,j0:j1+1,i0:i1+1].T                           # u = x, v = y
        u=cu[i0:i1+1]; v=cv[j0:j1+1]
        ulo,uhi=cu[0]+c.i0p*(cu[-1]-cu[0]),cu[0]+c.i1p*(cu[-1]-cu[0])
        vlo,vhi=cv[0]+c.j0p*(cv[-1]-cv[0]),cv[0]+c.j1p*(cv[-1]-cv[0])
        wu=dual(cu,ulo,uhi)[i0:i1+1]; wv=dual(cv,vlo,vhi)[j0:j1+1]
        if axes is None: axes=(U,Vn)
        elif axes!=(U,Vn): skipped.append(c.label); continue
        parts.append((c.label,u,v,J,np.outer(wu,wv)))
    if not parts: return None
    return dict(parts=parts,axes=axes,skipped=skipped)

def profile_stats(prof):
    """Mean (area-weighted), maximum, and centre / edge values of a contact
    profile; the edge and centre are read across the narrow direction of
    each contact (along u when the profile is one-dimensional)."""
    J=np.concatenate([p[3].ravel() for p in prof["parts"]]); W=np.concatenate([p[4].ravel() for p in prof["parts"]])
    W=np.where(W>0,W,0.)
    if W.sum()<=0: W=np.ones_like(J)
    mean=float((J*W).sum()/W.sum()); mx=float(J.max()); mn=float(J.min())
    ce=[]
    for _,u,v,Jp,Wp in prof["parts"]:
        alu=len(v)<3 or (len(u)>=3 and (u[-1]-u[0])<=(v[-1]-v[0]))     # across the narrow direction
        ax=1 if alu else 0
        w=Wp.sum(axis=ax); pr=(Jp*Wp).sum(axis=ax)/np.where(w>0,w,1.)
        if len(pr)>=3: ce.append((float(pr[len(pr)//2]),float(max(pr[0],pr[-1]))))
    return dict(mean=mean,max=mx,min=mn,ratio=mx/mean if mean else float("nan"),ce=ce)

api_getstate= _opt("api3_get_state",I,DP,DP,DP,default=0)
api_setstate= _opt("api3_set_state",I,DP,DP,DP,default=0)

def get_state():
    """(psi, phi_n, phi_p) of every node (V, flat arrays) of the C state, or None."""
    N=_PRISM.N if _PRISM is not None else api_Nx()*api_Ny()*api_Nz()
    bufs=[(D*N)() for _ in range(3)]
    if not api_getstate(*bufs): return None
    return [np.frombuffer(b,dtype=np.float64,count=N).copy() for b in bufs]

def set_state(state):
    """Make (psi, phi_n, phi_p) the solution at the present contact voltages."""
    arrs=[np.ascontiguousarray(a,dtype=np.float64) for a in state]
    return bool(api_setstate(*[a.ctypes.data_as(DP) for a in arrs]))

# ── results files (GUI-independent; the GUI, the short-channel grid and validate.py use these) ──
# One .npz (NumPy's zip of arrays, readable with numpy.load) holding the
# device file, the mesh's fingerprint, one or more solved states (psi, phi_n,
# phi_p of every node and the contact voltages they solve), sweeps (the
# run_sweep arrays) and tool data.  Opening one rebuilds the mesh from the
# device and puts the state back into the core: every view works, and a run
# continues from it, with nothing solved again.
RESULTS_FORMAT="semisim3d-results"; RESULTS_VERSION=1
DATA_DIR=os.path.join(os.path.dirname(os.path.abspath(__file__)),"data")    # results that come with the program

def mesh_fingerprint():
    """dict(nodes, kind, hash) of the mesh now in the core: a state fits a mesh only if all match."""
    import hashlib
    if _PRISM is not None and api_isgraph():
        N=int(_PRISM.N); lines=[np.asarray(c,float) for c in _PRISM.lines]; kind="tri"
    else:
        Nx,Ny,Nz=api_Nx(),api_Ny(),api_Nz(); N=Nx*Ny*Nz; kind="rect"
        lines=[np.array([api_xs(i)*1e9 for i in range(Nx)]),np.array([api_ys(j)*1e9 for j in range(Ny)]),
               np.array([api_zs(l)*1e9 for l in range(Nz)])]
    h=hashlib.sha256(repr((kind,N,[np.round(a,6).tolist() for a in lines])).encode()).hexdigest()[:16]
    return dict(nodes=N,kind=kind,hash=h)

def _jsonable(o):
    if isinstance(o,dict): return {str(k):_jsonable(v) for k,v in o.items()}
    if isinstance(o,(list,tuple)): return [_jsonable(v) for v in o]
    if isinstance(o,np.ndarray): return _jsonable(o.tolist())
    if isinstance(o,np.bool_): return bool(o)
    if isinstance(o,np.integer): return int(o)
    if isinstance(o,np.floating): return float(o)
    return o

def save_results(path,device,states,sweeps=(),extra=None,extra_arrays=None,note=""):
    """Write a results file.  device: the device-file dict; states: list of
    dict(name, label, Vs (solved voltage of every contact), state (psi,
    phi_n, phi_p) - plus any JSON-able info: conv, its, dt, vapp, flt, Vx);
    sweeps: list of dict(name, R (run_sweep dict), info (JSON-able)); extra:
    JSON-able tool data, extra_arrays: its arrays.  Written to a temporary
    file first and renamed, so a crash never leaves half a file."""
    import json
    arrays={}; js=dict(format=RESULTS_FORMAT,version=RESULTS_VERSION,program=VERSION,
                       created=time.strftime("%Y-%m-%d %H:%M:%S"),note=note,device=device,
                       mesh=mesh_fingerprint(),states=[],sweeps=[],extra=_jsonable(extra or {}))
    for i,st in enumerate(states):
        for key,a in zip(("psi","phin","phip"),st["state"]): arrays[f"st{i}__{key}"]=np.asarray(a,np.float64)
        js["states"].append(_jsonable({k:v for k,v in st.items() if k!="state"}))
    for i,sw in enumerate(sweeps):
        sc={}
        for k,v in sw["R"].items():
            if isinstance(v,np.ndarray): arrays[f"sw{i}__{k}"]=v
            else: sc[k]=v
        js["sweeps"].append(_jsonable(dict(name=sw.get("name",f"sweep {i+1}"),scalars=sc,info=sw.get("info") or {})))
    for k,v in (extra_arrays or {}).items(): arrays[f"x__{k}"]=np.asarray(v)
    arrays["results_json"]=np.frombuffer(json.dumps(js).encode("utf-8"),dtype=np.uint8)
    tmp=path+".part"
    with open(tmp,"wb") as f: np.savez_compressed(f,**arrays)
    os.replace(tmp,path)
    return path

def read_results(path):
    """A results file as dict(device, mesh, states, sweeps, extra, extra_arrays,
    program, created, note); states carry 'state' = (psi, phi_n, phi_p), sweeps
    'R'.  Raises ValueError for anything that is not a readable results file."""
    import json, zipfile
    try:
        with np.load(path,allow_pickle=False) as z:
            if "results_json" not in z.files: raise ValueError("not a SemiSim 3D results file")
            js=json.loads(bytes(z["results_json"]).decode("utf-8"))
            arr={k:z[k] for k in z.files if k!="results_json"}
    except (OSError,zipfile.BadZipFile,EOFError) as e:
        raise ValueError(f"not a readable results file ({e})")
    if js.get("format")!=RESULTS_FORMAT: raise ValueError("not a SemiSim 3D results file")
    if int(js.get("version",0))>RESULTS_VERSION:
        raise ValueError(f"made by a newer SemiSim 3D ({js.get('program')}): results file version "
                         f"{js.get('version')} > {RESULTS_VERSION}")
    states=[]
    for i,st in enumerate(js.get("states",[])):
        st=dict(st); keys=[f"st{i}__{k}" for k in ("psi","phin","phip")]
        st["state"]=tuple(arr[k] for k in keys) if all(k in arr for k in keys) else None   # None: a light copy
        states.append(st)
    sweeps=[]
    for i,sw in enumerate(js.get("sweeps",[])):
        pre=f"sw{i}__"; R={k[len(pre):]:v for k,v in arr.items() if k.startswith(pre)}
        R.update(sw.get("scalars") or {})
        if "conv" in R: R["conv"]=np.asarray(R["conv"],bool)
        sweeps.append(dict(name=sw.get("name",""),R=R,info=sw.get("info") or {}))
    xa={k[3:]:v for k,v in arr.items() if k.startswith("x__")}
    return dict(device=js["device"],mesh=js.get("mesh") or {},states=states,sweeps=sweeps,
                extra=js.get("extra") or {},extra_arrays=xa,program=js.get("program","?"),
                created=js.get("created",""),note=js.get("note",""),light=bool(js.get("light")))

def results_light_copy(src,dst):
    """Copy a results file without its solved states (the 3-D fields of every
    node): the device, the sweeps and the tool data (maps, numbers) stay, at a
    tenth of the size or less.  Opening the copy shows the curves at once; the
    fields take one solve (_load_results does it)."""
    import json
    with np.load(src,allow_pickle=False) as z:
        if "results_json" not in z.files: raise ValueError(f"{src}: not a SemiSim 3D results file")
        js=json.loads(bytes(z["results_json"]).decode("utf-8"))
        arr={k:z[k] for k in z.files if k!="results_json" and not k.startswith("st")}
    js["light"]=True
    for st in js.get("states",[]): st["stored"]=False
    arr["results_json"]=np.frombuffer(json.dumps(js).encode("utf-8"),dtype=np.uint8)
    tmp=dst+".part"
    with open(tmp,"wb") as f: np.savez_compressed(f,**arr)
    os.replace(tmp,dst)
    return dst

def ramp_to(cons,vapp,flt=None,job=None,vstep=None):
    """From the C state (the device's own contact voltages) to vapp in steps
    small enough to converge: up to 1 V at once below 20 V, else 40 steps.
    Returns (ok, V_float) of the last step."""
    v0=[c.V for c in cons]; d=max([abs(a-b) for a,b in zip(vapp,v0)] or [0.])
    n=1 if d<=1. else (int(np.ceil(d/(vstep or 1.))) if d<=20. else 40)
    ok,Vx=True,None
    for k in range(1,n+1):
        if job is not None and job.stop: break
        va=[b+(a-b)*k/n for a,b in zip(vapp,v0)]
        ok,Vx=run_point(cons,flt,job,va)
    return ok,Vx

def restore_state(res,k=0):
    """Put state k of a read results file into the core, whose device must
    already be set up from res['device'] (the mesh is checked against the
    file's fingerprint).  Returns the pull() of it (all the views' data)."""
    fp=mesh_fingerprint(); want=res.get("mesh") or {}
    if want and (fp["nodes"]!=want.get("nodes") or fp["hash"]!=want.get("hash")):
        raise ValueError(f"the mesh built from this device ({fp['nodes']:,} nodes) is not the one the results "
                         f"were computed on ({want.get('nodes','?'):,} nodes, SemiSim 3D {res.get('program','?')}) - "
                         f"the state cannot be placed on it")
    st=res["states"][k]
    if st.get("state") is None:
        raise ValueError("this file holds no field solution (a light copy: curves and maps only)")
    for c,V in enumerate(st.get("Vs") or []):
        if V is not None and V==V: api_setV(c,float(V))
    if not set_state(st["state"]): raise ValueError("the solver core did not accept the stored state")
    return pull()

# ── device files without the GUI: what loading a template / Open device puts into the editor ──
TMETA_KEYS=("nodes","clear","refine","view","ivnet","ivfloat","ivout","wl","extrude")
def template_device_json(name,t):
    """A template dict as the device-file dict that loading it into the editor
    and File → Save device would write (the editor's default solver settings)."""
    mdl=int(t.get("models",M_DEFAULT)); groups=con_groups(t["cons"])
    tgt=t.get("ivnet")
    if not tgt:
        ivc=t.get("ivc",0); tgt=next((k for k,idx in groups if ivc in idx),groups[0][0] if groups else "")
    tau=t.get("tau0"); pw=t.get("power") or {}
    d=dict(format="semisim3d-device",version=2 if t.get("implants") else 1,name=name,
           Lx=float(t["Lx"]),Ly=float(t["Ly"]),Lz=float(t["Lz"]),Nx=int(t["Nx"]),Ny=int(t["Ny"]),Nz=int(t["Nz"]),
           graded=True,dense_x=list(t.get("dense_x",[])),dense_y=list(t.get("dense_y",[])),
           dense_z=list(t.get("dense_z",[])),meta={k:copy.deepcopy(t.get(k)) for k in TMETA_KEYS},
           regs=[obj_dict(r) for r in t["regs"]],cons=[obj_dict(c) for c in t["cons"]],
           sheets=[obj_dict(s) for s in t.get("sheets",[])],defects=[x.to_dict() for x in (t.get("defects") or [])],
           mesh=dict(type=t.get("mesh","rect"),prism_axis="auto",amr={}),
           sweep=dict(tgt=tgt,flt=t.get("ivfloat"),out=t.get("ivout"),Vs=t["ivS"],Ve=t["ivE"],N=t["ivN"],
                      bv=t.get("bv_thr",0.),cap=False),
           run=t.get("run","sweep"),transient=tr_settings(dict(t.get("tran") or {},tgt=(t.get("tran") or {}).get("tgt") or tgt)),
           power=dict(area=float(pw.get("area",0.) or 0.),rsp=float(pw.get("rsp",0.) or 0.),
                      rpkg=float(pw.get("rpkg",0.) or 0.)),
           solver=dict(T=300.,max_p=2000,max_c=1000,max_g=500,tol_p=1e-8,tol_c=1e-6,bgn=bool(mdl&M_BGN),
                       tau=bool(mdl&M_TAU),vsat=bool(mdl&M_VSAT),qc=bool(mdl&M_QC),lombardi=bool(mdl&M_LB),
                       tunnel=bool(mdl&M_TUN),metal_te=bool(mdl&M_TE),metal_tunnel=bool(mdl&M_SBT),
                       avalanche=bool(mdl&M_II),ionisation=bool(mdl&M_INC),
                       tau0="" if tau is None else ("none" if tau==0 else f"{tau:g}"),caxis=caxis_of(t)))
    if t.get("implants"): d["implants"]=[obj_dict(im) for im in t["implants"]]
    return _jsonable(d)

def device_from_json(d):
    """(t, solver, models, T, graded) of a device-file dict: what the editor
    hands the solver after Open device (the GUI's _apply_device_json and
    _device_dict, without the widgets)."""
    import semidefects as _SD
    meta=d.get("meta") or {}; ms=d.get("mesh") or {}; so=d.get("solver") or {}
    v=str(so.get("tau0","") or "").strip().lower()
    tau0=None if v in ("","default","material") else (0. if v in ("none","off","inf","∞","0") else float(v))
    amr={k:[float(x) for x in vals] for k,vals in (ms.get("amr") or {}).items() if k in ("x","y","z")}
    t=dict(Lx=float(d["Lx"]),Ly=float(d["Ly"]),Lz=float(d["Lz"]),Nx=int(d["Nx"]),Ny=int(d["Ny"]),Nz=int(d["Nz"]),
           regs=[Reg(**r) for r in d["regs"]],cons=[Con(**c) for c in d["cons"]],
           sheets=[Sheet(**s) for s in d.get("sheets",[])],implants=[Implant(**x) for x in (d.get("implants") or [])],
           defects=[_SD.Defect.from_dict(x) for x in d.get("defects",[])],
           dense_x=list(d.get("dense_x",[])),dense_y=list(d.get("dense_y",[])),dense_z=list(d.get("dense_z",[])),
           nodes=copy.deepcopy(meta.get("nodes")),clear=copy.deepcopy(meta.get("clear")),
           refine=copy.deepcopy(meta.get("refine")),mesh=ms.get("type","rect"),
           prism=None if ms.get("prism_axis","auto")=="auto" else ms.get("prism_axis"),
           extrude=meta.get("extrude"),tau0=tau0,caxis=caxis_of(so),amr=amr or None,
           ivS=(d.get("sweep") or {}).get("Vs",0.),ivE=(d.get("sweep") or {}).get("Ve",1.),
           ivN=(d.get("sweep") or {}).get("N",11),wl=meta.get("wl"))
    dflt=dict(qc=False,lombardi=False,tunnel=False,avalanche=False,metal_te=True,metal_tunnel=True,ionisation=True,
              bgn=True,tau=True,vsat=True)
    models=0
    for k,b in (("bgn",M_BGN),("tau",M_TAU),("vsat",M_VSAT),("qc",M_QC),("lombardi",M_LB),("tunnel",M_TUN),
                ("metal_te",M_TE),("metal_tunnel",M_SBT),("avalanche",M_II),("ionisation",M_INC)):
        if so.get(k,dflt[k]): models|=b
    solver=(int(so.get("max_p",2000)),int(so.get("max_c",1000)),int(so.get("max_g",500)),
            float(so.get("tol_p",1e-8)),float(so.get("tol_c",1e-6)),1.,1.,dc_method((0,)*7+(so.get("method","auto"),)))
    return t,solver,models,float(so.get("T",300.)),bool(d.get("graded",True))

# ── the short-channel grid (Analysis → Short-channel effects; GUI-independent: validate.py runs cells) ──
def vth_constant_current(Vg,I,Icrit):
    """Gate voltage where |I| first reaches Icrit (interpolated in log I), NaN if never."""
    Vg=np.asarray(Vg,float); lg=np.log10(np.maximum(np.abs(np.asarray(I,float)),1e-300)); lc=np.log10(Icrit)
    for k in range(len(Vg)-1):
        if (lg[k]-lc)*(lg[k+1]-lc)<=0 and lg[k+1]!=lg[k]:
            return float(Vg[k]+(lc-lg[k])*(Vg[k+1]-Vg[k])/(lg[k+1]-lg[k]))
    return float("nan")

def sce_cut(s,meta):
    """The panel data of one solution: the vertical section along the channel
    through its middle (z = meta['zc']), and E_c,min(x) - the lowest
    conduction-band edge of every cross-section, i.e. along the leakiest path."""
    x,y,z=s["x"],s["y"],s["z"]; iz=int(np.argmin(np.abs(np.asarray(z)-meta["zc"])))
    kind=np.rint(s["kind"][iz]).astype(np.int8); semi=kind==0
    def f32(a): return np.asarray(a,np.float32)
    n=np.where(semi,s["n"][iz],np.nan); p=np.where(semi,s["p"][iz],np.nan)
    Ec3=np.where(np.rint(s["kind"])==0,s["Ec"],np.nan)
    with np.errstate(all="ignore"):
        ecmin=np.nanmin(Ec3.reshape(-1,Ec3.shape[-1]),axis=0)
        efs=np.nanmedian(np.where(np.rint(s["kind"][:,:,0])==0,s["Efn"][:,:,0],np.nan))   # source Fermi level
        return dict(x=f32(x),y=f32(y),kind=kind,lgn=f32(np.log10(n)),lgp=f32(np.log10(p)),
                    phi=f32(s["phi"][iz]),Ec=f32(np.where(semi,s["Ec"][iz],np.nan)),
                    Nnet=f32(np.where(semi,s["Nnet"][iz],np.nan)),ecmin=f32(ecmin),efs=f32([efs]))

SCE_SS_OK,SCE_DIBL_OK=80.,100.             # "works": SS <= 80 mV/dec and DIBL <= 100 mV/V
def sce_metrics(t,R_lo,R_hi,drain):
    """V_th (constant current 100 nA x W/L) at low and high V_D, DIBL, SS at
    low V_D, I_off and I_on (A/um) and the verdict of one cell."""
    Wum=t["sce"]["W"]*1e-3
    Id_lo=np.abs(np.asarray(R_lo["I"])[:,drain].sum(axis=1)); Id_hi=np.abs(np.asarray(R_hi["I"])[:,drain].sum(axis=1))
    Ic=1e-7*t["wl"]
    v_lo=vth_constant_current(R_lo["V"],Id_lo,Ic); v_hi=vth_constant_current(R_hi["V"],Id_hi,Ic)
    ss=subthreshold_swing(R_lo["V"],Id_lo)
    dibl=(v_lo-v_hi)/(SCE_VDD-SCE_VDL)*1e3
    SS=ss["SS"] if ss else float("nan")
    if not (v_lo==v_lo and v_hi==v_hi): verdict="no gate control"
    elif SS<=SCE_SS_OK and dibl<=SCE_DIBL_OK: verdict="works"
    else: verdict="short-channel effects"
    return dict(Vth_lo=v_lo,Vth_hi=v_hi,DIBL=dibl,SS=SS,Ioff=float(Id_hi[0])/Wum,Ion=float(Id_hi[-1])/Wum,
                Icrit=Ic,verdict=verdict,conv=int(np.sum(R_lo["conv"])+np.sum(R_hi["conv"])),
                npts=int(len(R_lo["conv"])+len(R_hi["conv"])))

def sce_cell_path(folder,arch,L,fine=False):
    return os.path.join(folder,f"sce_{arch}_L{L:g}nm{'_fine' if fine else ''}.npz")
SCE_BUNDLED=os.path.join(DATA_DIR,"short_channel")   # the grid computed for the release (light copies)

def sce_run_cell(arch,L,folder=None,fine=False,job=None,nthreads=None):
    """Solve one cell of the grid - the gate-off state at low and high V_D and
    the transfer curve at both - and (folder given) save it as a results file.
    Returns the panel dict of sce_load_cell, or None when stopped."""
    name=SCE_NAMES[(arch,L)]+(" (fine mesh)" if fine else "")
    t0=dict(planar=_sce_planar,finfet=_sce_finfet,gaa=_sce_gaa)[arch](L,fine=fine)
    dev=template_device_json(name,t0)
    t,solver,models,T,graded=device_from_json(dev); t["sce"]=t0["sce"]
    tic=time.time()
    if nthreads: api_threads(int(nthreads))
    setup_device(t,solver=solver,models=models,T=T,graded=graded)
    cons=t["cons"]; nc=len(cons); gr=dict(con_groups(cons)); gate,drain=gr["Gate"],gr["Drain"]
    def vapp_at(VG,VD): return [VG if c in gate else (VD if c in drain else cons[c].V) for c in range(nc)]
    A=[api_conA(c) for c in range(nc)]
    states=[]; cuts={}; R={}
    for tag,VD in (("lo",SCE_VDL),("hi",SCE_VDD)):
        if job is not None and job.stop: return None
        va=vapp_at(0.,VD)
        for c in range(nc): api_setV(c,va[c])
        ok=bool(api_resolve()); s=pull()
        states.append(dict(name=f"off_{tag}",label=f"gate off, V_D = {VD:g} V",Vs=list(s["Vs"]),conv=ok,
                           vapp=va,flt=[],Vx=None,state=get_state()))
        cuts[tag]=sce_cut(s,t["sce"])
        R[tag]=run_sweep(cons,gate,0.,SCE_VDD,t["ivN"],job=job,vapp=va)
        if job is not None and job.stop: return None
    m=sce_metrics(t,R["lo"],R["hi"],drain); dt=time.time()-tic
    meta=dict(t["sce"],lam=sce_lambda(arch),fine=bool(fine),name=SCE_NAMES[(arch,L)])
    out=dict(arch=arch,L=L,fine=fine,name=name,metrics=m,sce=meta,cuts=cuts,dt=dt,path=None,
             curves={k:(np.asarray(R[k]["V"]),np.abs(np.asarray(R[k]["I"])[:,drain].sum(axis=1))) for k in R},
             created=time.strftime("%Y-%m-%d %H:%M:%S"),program=VERSION)
    if folder:
        os.makedirs(folder,exist_ok=True)
        base=dict(tkey="Gate",fkey=None,okey="Drain",bv=0.,wl=t["wl"],models=models,tname=name,
                  labels=[c.label for c in cons],bcs=[c.bc for c in cons],Vs=0.,Ve=SCE_VDD,T=T,cap=None,
                  L=[t["Lx"],t["Ly"],t["Lz"]],power={},A=A)
        sweeps=[dict(name=f"V_D = {SCE_VDD:g} V",R=R["hi"],info=dict(base,vapp=vapp_at(0.,SCE_VDD))),
                dict(name=f"V_D = {SCE_VDL:g} V",R=R["lo"],
                     info=dict(base,vapp=vapp_at(0.,SCE_VDL),pin=dict(color="#38bdf8",show=True,
                                                                     when=time.strftime("%H:%M:%S"))))]
        xa={f"{tag}_{k}":v for tag,c in cuts.items() for k,v in c.items()}
        path=sce_cell_path(folder,arch,L,fine)
        save_results(path,dev,states,sweeps,extra=dict(tool="short-channel grid",current=1,sce=meta,
                                                         metrics=m,dt=dt),extra_arrays=xa,note=name)
        out["path"]=path
    return out

SCE_CMP_TITLE="Short-channel effects: planar, FinFET and gate-all-around"
def sce_comparison():
    """The short-channel grid as a comparison (kind 'sce'): rows the gate
    lengths, columns the three architectures, every cell its SCE template.
    Its cells are computed by sce_run_cell (two transfer sweeps and the
    gate-off states at low and high V_D) - Compare devices shows its own
    views for it (depletion & potential, barrier along the channel, transfer
    curves)."""
    cmp=cmp_new(rows=len(SCE_L),cols=len(SCE_ARCH),title=SCE_CMP_TITLE)
    cmp.update(kind="sce",rows=[f"L = {L:g} nm" for L in SCE_L],
               cols=[dict(planar="Planar (bulk)",finfet="FinFET (tri-gate)",gaa="Gate all around (nanowire)")[a] for a in SCE_ARCH],
               note=("Nine n-FETs: three gate lengths (rows) and three ways to wrap the gate around the silicon "
                     "(columns). Each is solved gate-off at low and high V_D and swept along its transfer curve at "
                     "both: the depletion regions, the source barrier along the channel (DIBL) and I_D(V_G) (SS, "
                     "V_th, I_off) - the more gate around the silicon, the shorter the channel can be."))
    for r,L in enumerate(SCE_L):
        for c,a in enumerate(SCE_ARCH):
            nm=SCE_NAMES[(a,L)]
            cell=cmp_put(cmp,r,c,template_device_json(nm,SCE_TEMPLATES[nm]()),nm); cell["sce"]=[a,L]
    return cmp
def sce_cmp_panel(c):
    """A short-channel cell (sce_load_cell) as a comparison panel: its two
    gate-off sections (V_D low, high) as the maps (field from the potential),
    the numbers for the table, the cell itself for the transfer curves."""
    lo=c["cuts"].get("lo") or {}; hi=c["cuts"].get("hi") or {}
    x=np.asarray(lo.get("x",[]),float); y=np.asarray(lo.get("y",[]),float)
    kind=np.asarray(lo.get("kind",np.zeros((len(y),len(x)))),np.int8); Nn=np.asarray(lo.get("Nnet",np.zeros(kind.shape)),float)
    f16=lambda a: np.asarray(np.clip(a,-6e4,6e4),np.float16)
    cuts=[]
    for k in (lo,hi):
        if not k: continue
        phi=np.asarray(k["phi"],float)
        with np.errstate(all="ignore"):
            gy=np.gradient(phi,y*1e-7,axis=0) if len(y)>1 else np.zeros_like(phi)
            gx=np.gradient(phi,x*1e-7,axis=1) if len(x)>1 else np.zeros_like(phi)
            E=np.where(kind<=1,np.sqrt(gx*gx+gy*gy)*1e-6,np.nan)
        cuts.append(dict(E=f16(E),phi=f16(phi),lgn=f16(k["lgn"]),lgp=f16(k["lgp"]),gen=f16(np.full(phi.shape,np.nan))))
    with np.errstate(all="ignore"):
        dop=np.where(kind==0,np.sign(Nn)*np.log10(1.+np.abs(Nn)),np.nan)
    m=c["metrics"]
    return dict(metrics=dict(kind="sce",SS=m.get("SS"),Vth=m.get("Vth_lo"),DIBL=m.get("DIBL"),verdict=m.get("verdict"),
                             Ioff=m.get("Ioff"),dt=c.get("dt")),
                static=dict(h=x-float(c["sce"].get("g0",0.)),v=y,kind=kind,Nnet=Nn,dop=dop),cuts=cuts,
                points=[SCE_VDL,SCE_VDD][:len(cuts)],plane="xy",stale=False,bundled=c.get("bundled",False),
                path=c.get("path"),light=c.get("light"),created=c.get("created"),program=c.get("program","?"),
                name=c["name"],sce_c=c,tr=None)

def sce_cmp_key(cmp,a,L):
    """The cell key of (arch, L) in an 'sce' comparison."""
    for k,cell in cmp["cells"].items():
        s=cell.get("sce")
        if s and s[0]==a and float(s[1])==float(L): return k
    return None

def sce_load_cell(path):
    """The panel dict of a saved grid cell (results file), or None."""
    res=read_results(path); ex=res["extra"]
    if ex.get("tool")!="short-channel grid": return None
    xa=res["extra_arrays"]; cuts={}
    for tag in ("lo","hi"):
        cuts[tag]={k[len(tag)+1:]:v for k,v in xa.items() if k.startswith(tag+"_")}
    curves={}
    for sw in res["sweeps"]:
        R=sw["R"]; tag="lo" if "pin" in sw["info"] else "hi"
        I=np.asarray(R["I"]); curves[tag]=(np.asarray(R["V"]),np.abs(I[:,[k for k,c in enumerate(sw["info"]
                                                         .get("labels") or []) if c=="Drain"] or [1]].sum(axis=1)))
    meta=ex.get("sce") or {}
    return dict(arch=meta.get("arch"),L=meta.get("L"),fine=meta.get("fine",False),name=meta.get("name",""),
                metrics=ex.get("metrics") or {},sce=meta,cuts=cuts,curves=curves,dt=ex.get("dt"),path=path,
                created=res.get("created",""),program=res.get("program","?"),
                light=bool(res.get("light")) or any(st.get("state") is None for st in res["states"]),
                nodes=(res.get("mesh") or {}).get("nodes"))

# ── comparison grid (Analysis → Compare devices; GUI-independent: validate.py runs it) ──
# A comparison is a table of devices, rows x columns.  Every cell is a whole
# device file - structure, mesh, models, temperature and its own sweep (the
# Sweep page) - put in from the editor or varied from another cell (a region's
# doping or material, the temperature, the sweep's end).  Each cell is solved
# the way the Sweep button does it and saved as a results file
# (<comparison>_results/cell_<id>.npz): the first and the last converged
# state, the I-V curve, the numbers (BV, R_on, V_th, SS, peak field) and a cut
# through the device at up to CMP_STORE points of the sweep (maps of the
# field, potential, carriers, doping and avalanche generation).
CMP_FORMAT="semisim3d-comparison"; CMP_VERSION=1
CMP_MAX=6                  # rows and columns at most
CMP_STORE=9                # sweep points whose maps are kept (first ... last converged)
CMP_QTY=[("E","electric field |E|","MV/cm"),("phi","potential φ","V"),("lgn","electron density log₁₀ n","cm⁻³"),
         ("lgp","hole density log₁₀ p","cm⁻³"),("dop","net doping ±log₁₀(1+|N_D−N_A|)","cm⁻³"),
         ("gen","avalanche generation log₁₀ G","cm⁻³s⁻¹")]
CMP_VARY=[("doping","doping of a region (cm⁻³)"),("material","material of a region"),
          ("allmat","material of every region of one material"),("T","temperature (K)"),
          ("Ve","sweep end voltage (V)"),("f","transient: source frequency (Hz)"),
          ("tau","carrier lifetime τ0 (s)")]
CMP_EXAMPLES=os.path.join(DATA_DIR,"comparisons")

def cmp_new(rows=2,cols=2,title="New comparison"):
    """An empty comparison (JSON-able dict)."""
    return dict(format=CMP_FORMAT,version=CMP_VERSION,title=title,program=VERSION,
                created=time.strftime("%Y-%m-%d %H:%M:%S"),rows=[f"row {i+1}" for i in range(int(rows))],
                cols=[f"column {j+1}" for j in range(int(cols))],cells={},next_id=1,plane="auto",pos=0.5,
                note="")
def cmp_key(r,c): return f"{int(r)},{int(c)}"
def cmp_rc(key):
    r,c=str(key).split(","); return int(r),int(c)
def cmp_device_hash(device):
    """Fingerprint of a device file: results stay valid while it matches."""
    import hashlib, json
    return hashlib.sha256(json.dumps(device,sort_keys=True,default=str).encode()).hexdigest()[:16]
def cmp_put(cmp,r,c,device,name):
    """Put a device (device-file dict) into cell (r, c); returns the cell."""
    if not (0<=r<len(cmp["rows"]) and 0<=c<len(cmp["cols"])): raise ValueError("no such cell")
    if not isinstance(device,dict) or device.get("format")!="semisim3d-device": raise ValueError("not a device file")
    old=cmp["cells"].get(cmp_key(r,c))
    cid=old["id"] if old else f"c{int(cmp.get('next_id',1)):03d}"
    if not old: cmp["next_id"]=int(cmp.get("next_id",1))+1
    cell=dict(id=cid,name=str(name or device.get("name") or cid),device=_jsonable(copy.deepcopy(device)))
    cmp["cells"][cmp_key(r,c)]=cell
    return cell
def cmp_check(cmp):
    """Check (and tidy) a comparison dict; raises ValueError."""
    if not isinstance(cmp,dict) or cmp.get("format")!=CMP_FORMAT: raise ValueError("not a SemiSim 3D comparison")
    if int(cmp.get("version",0))>CMP_VERSION:
        raise ValueError(f"made by a newer SemiSim 3D ({cmp.get('program')}): comparison version {cmp.get('version')}")
    rows,cols=list(cmp.get("rows") or []),list(cmp.get("cols") or [])
    if not (1<=len(rows)<=CMP_MAX and 1<=len(cols)<=CMP_MAX): raise ValueError(f"1 to {CMP_MAX} rows and columns")
    cells={}; ids=set(); top=0
    for k,cell in (cmp.get("cells") or {}).items():
        r,c=cmp_rc(k)
        if not (0<=r<len(rows) and 0<=c<len(cols)): continue
        if not isinstance(cell,dict) or not isinstance(cell.get("device"),dict) or cell.get("id") in ids:
            raise ValueError(f"cell {k} is damaged")
        check_device_json(cell["device"]); ids.add(cell["id"]); cells[cmp_key(r,c)]=cell
        try: top=max(top,int(str(cell["id"]).lstrip("c")))
        except ValueError: pass
    cmp.update(rows=[str(x) for x in rows],cols=[str(x) for x in cols],cells=cells,
               next_id=max(int(cmp.get("next_id",1)),top+1))
    cmp.setdefault("title","Comparison"); cmp.setdefault("plane","auto"); cmp.setdefault("pos",0.5)
    return cmp
def cmp_save(path,cmp):
    import json
    cmp=dict(cmp); cmp.pop("_path",None); cmp.pop("_bundled",None); cmp["program"]=VERSION
    tmp=path+".part"
    with open(tmp,"w",encoding="utf-8") as f: json.dump(_jsonable(cmp),f,indent=1)
    os.replace(tmp,path)
def cmp_load(path):
    import json
    try:
        with open(path,encoding="utf-8") as f: d=json.load(f)
    except (OSError,ValueError) as e: raise ValueError(f"cannot read {path} ({e})")
    return cmp_check(d)
def cmp_results_dir(path):
    """Folder of a comparison's results files (next to its .json)."""
    return os.path.splitext(os.path.abspath(path))[0]+"_results"
def cmp_cell_path(folder,cell): return os.path.join(folder,f"cell_{cell['id']}.npz")
def glob_files(folder,ext):
    """Files of one extension in a folder (none if it does not exist)."""
    try: return [os.path.join(folder,f) for f in os.listdir(folder) if f.lower().endswith(ext)]
    except OSError: return []
def cmp_resize(cmp,rows,cols):
    """New table size (1 ... CMP_MAX); cells outside it are dropped."""
    rows=max(1,min(CMP_MAX,int(rows))); cols=max(1,min(CMP_MAX,int(cols)))
    R,Cc=list(cmp["rows"]),list(cmp["cols"])
    cmp["rows"]=(R+[f"row {i+1}" for i in range(len(R),rows)])[:rows]
    cmp["cols"]=(Cc+[f"column {j+1}" for j in range(len(Cc),cols)])[:cols]
    cmp["cells"]={k:v for k,v in cmp["cells"].items() if cmp_rc(k)[0]<rows and cmp_rc(k)[1]<cols}
def cmp_regions(device):
    """[(index, text)] of a device's regions, for choosing what to vary."""
    out=[]
    for i,r in enumerate(device.get("regs") or []):
        semi=r.get("mat") not in INSULATORS
        out.append((i,f"{i+1}: {r.get('label') or r.get('mat')} ({r.get('mat')}"+
                       (f", {r.get('dtype')} {float(r.get('doping',0)):.1e} cm⁻³)" if semi else ")")))
    return out
def cmp_vary(device,kind,target,value):
    """A copy of a device file with one thing changed.  kind: 'doping'
    (target: region index, value cm^-3), 'material' (region index, material),
    'allmat' (target: a material - every region of it gets value), 'T' (K),
    'Ve' (the sweep's end voltage)."""
    d=copy.deepcopy(device); regs=d.get("regs") or []
    if kind=="doping":
        r=regs[int(target)]
        if r.get("mat") in INSULATORS: raise ValueError(f"region {int(target)+1} is an insulator: no doping")
        if not float(value)>0: raise ValueError("a doping must be > 0")
        r["doping"]=float(value)
    elif kind in ("material","allmat"):
        if value not in MATS: raise ValueError(f"unknown material {value!r} (known: {', '.join(MATS)})")
        hit=[r for i,r in enumerate(regs) if (i==int(target) if kind=="material" else r.get("mat")==target)]
        if not hit: raise ValueError(f"no region of {target}" if kind=="allmat" else "no such region")
        for r in hit:
            if (r.get("mat") in INSULATORS)!=(value in INSULATORS):
                raise ValueError(f"{r.get('mat')} → {value}: a semiconductor stays a semiconductor, an insulator an insulator")
            r["mat"]=value
    elif kind=="T":
        if not 50.<=float(value)<=800.: raise ValueError("temperature 50 ... 800 K")
        d.setdefault("solver",{})["T"]=float(value)
    elif kind=="Ve":
        d.setdefault("sweep",{})["Ve"]=float(value)
    elif kind=="f":
        if not float(value)>0: raise ValueError("a frequency must be > 0")
        tr=tr_settings(d.get("transient")); tr["wave"]["f"]=float(value); d["transient"]=tr
    elif kind=="tau":
        if not float(value)>0: raise ValueError("a lifetime must be > 0 s")
        d.setdefault("solver",{})["tau0"]=f"{float(value):g}"
    else: raise ValueError(f"unknown change {kind!r}")
    return d
def cmp_parse_values(kind,text):
    """The values typed for a fill ('1e15, 1e16'; 'Si, 4H-SiC, GaN'; '300 400')
    -> (values, header labels)."""
    import re
    parts=[p for p in re.split(r"[,;\s]+",str(text).strip()) if p]
    if not parts: raise ValueError("type the values, separated by commas")
    if len(parts)>CMP_MAX: raise ValueError(f"at most {CMP_MAX} values")
    if kind in ("material","allmat"):
        names={m.lower():m for m in MATS}; names.update({"sic":"4H-SiC","4hsic":"4H-SiC","4h-sic":"4H-SiC"})
        vals=[]
        for p in parts:
            m=names.get(p.lower())
            if m is None: raise ValueError(f"unknown material {p!r} (known: {', '.join(MATS)})")
            vals.append(m)
        return vals,vals
    try: vals=[float(p) for p in parts]
    except ValueError: raise ValueError("the values must be numbers (e.g. 1e15, 3e15, 1e16)")
    if kind=="doping": return vals,[f"N = {v:.1e} cm⁻³".replace("e+","e") for v in vals]
    if kind=="T": return vals,[f"T = {v:g} K" for v in vals]
    if kind=="f": return vals,[f"f = {fmt_freq(v)}" for v in vals]
    if kind=="tau": return vals,[f"τ = {fmt_time(v)}" for v in vals]
    return vals,[f"V_end = {v:g} V" for v in vals]
def cmp_fill(cmp,r,c,direction,kind,target,values,labels=None,name_headers=True):
    """Fill cells from cell (r, c): value k goes to the cell k steps to the
    right (direction 'row') or below ('col'); the first replaces (r, c).
    The table grows as needed (at most CMP_MAX).  Returns the cells made."""
    src=cmp["cells"].get(cmp_key(r,c))
    if src is None: raise ValueError("the starting cell is empty: put a device into it first")
    n=len(values)
    if direction=="row": need_r,need_c=len(cmp["rows"]),max(len(cmp["cols"]),c+n)
    else: need_r,need_c=max(len(cmp["rows"]),r+n),len(cmp["cols"])
    if need_r>CMP_MAX or need_c>CMP_MAX: raise ValueError(f"that needs more than {CMP_MAX} rows or columns")
    devs=[cmp_vary(src["device"],kind,target,v) for v in values]       # all checked before anything changes
    cmp_resize(cmp,need_r,need_c); base=str(src["name"]).split(" · ")[0]; out=[]
    labels=labels or [str(v) for v in values]
    for k,(dv,lab) in enumerate(zip(devs,labels)):
        rr,cc=(r,c+k) if direction=="row" else (r+k,c)
        out.append(cmp_put(cmp,rr,cc,dv,f"{base} · {lab}"))
        if name_headers:
            if direction=="row": cmp["cols"][cc]=lab
            else: cmp["rows"][rr]=lab
    return out
def _dev_groups(device):
    cons=[Con(**c) for c in device.get("cons") or []]
    return [k for k,_ in con_groups(cons)]
def cmp_copy_sweep(cmp,src_key):
    """Copy a cell's sweep (terminal, range, points, BV knee) to every other
    cell that has terminals of those names.  Returns (copied, skipped) names."""
    sw=copy.deepcopy((cmp["cells"][src_key]["device"].get("sweep") or {}))
    done,skip=[],[]
    for k,cell in cmp["cells"].items():
        if k==src_key: continue
        names=_dev_groups(cell["device"])
        if sw.get("tgt") not in names or (sw.get("flt") not in (None,"","(none)") and sw.get("flt") not in names):
            skip.append(cell["name"]); continue
        s=dict(sw)
        if s.get("out") not in names: s["out"]="auto"
        cell["device"]["sweep"]=s; done.append(cell["name"])
    return done,skip

def cmp_plane(t,plane="auto"):
    """The plane of a cell's maps: 'xy', 'xz' or 'yz'; auto = across the axis
    with the fewest nodes (the cross-section of a quasi-2-D device; z on a tie)."""
    if plane in ("xy","xz","yz"): return plane
    n={"x":int(t.get("Nx",1)),"y":int(t.get("Ny",1)),"z":int(t.get("Nz",1))}
    normal=min(("z","y","x"),key=lambda a:n[a])
    return {"x":"yz","y":"xz","z":"xy"}[normal]
def cmp_cut(s,plane,pos=0.5,static=False):
    """The maps of one solution (pull()) on a plane through the device: h, v
    (nm, the plot's horizontal and vertical axes), E (|E|, MV/cm, from the
    potential's gradient), phi, lgn, lgp, gen (log10 G avalanche); with
    static also kind, dop (signed log doping) and Nnet."""
    x,y,z=(np.asarray(s[k],float) for k in ("x","y","z"))
    def at(c,f): return int(np.argmin(np.abs(c-(c[0]+f*(c[-1]-c[0]))))) if len(c)>1 else 0
    if plane=="xy": k=at(z,pos); cut=lambda F: F[k,:,:]; h,v=x,y
    elif plane=="xz": k=at(y,pos); cut=lambda F: F[:,k,:]; h,v=x,z
    else: k=at(x,pos); cut=lambda F: F[:,:,k].T; h,v=z,y
    phi=np.asarray(s["phi"],float); kind=np.rint(np.asarray(s["kind"],float))
    g=[np.gradient(phi,c*1e-7,axis=a) if len(c)>1 else np.zeros_like(phi) for a,c in ((0,z),(1,y),(2,x))]
    E=np.sqrt(g[0]**2+g[1]**2+g[2]**2)*1e-6
    E=np.where(kind<=1,E,np.nan)                                   # no field inside metal
    semi=kind==0
    f32=lambda a: np.asarray(a,np.float32)
    f16=lambda a: np.asarray(np.clip(a,-6e4,6e4),np.float16)     # maps for the eye: 3 digits, half the file
    with np.errstate(all="ignore"):
        G=np.nan_to_num(np.asarray(s.get("Gii",np.zeros_like(phi)),float))
        out=dict(E=f16(cut(E)),phi=f16(cut(phi)),lgn=f16(cut(np.where(semi,np.log10(s["n"]),np.nan))),
                 lgp=f16(cut(np.where(semi,np.log10(s["p"]),np.nan))),
                 gen=f16(cut(np.where(semi&(G>0),np.log10(np.maximum(G,1e-300)),np.nan))))
        if static:
            Nn=np.asarray(s["Nnet"],float)
            out.update(h=f32(h),v=f32(v),kind=cut(kind).astype(np.int8),Nnet=f32(cut(np.where(semi,Nn,np.nan))),
                       dop=f32(cut(np.where(semi,np.sign(Nn)*np.log10(1.+np.abs(Nn)),np.nan))))
    return out
def cmp_peaks(s):
    """(peak |E| in the semiconductor in MV/cm, its position (x, y, z) nm,
    peak log10 G avalanche or None) of one solution."""
    x,y,z=(np.asarray(s[k],float) for k in ("x","y","z"))
    phi=np.asarray(s["phi"],float); semi=np.rint(np.asarray(s["kind"],float))==0
    g=[np.gradient(phi,c*1e-7,axis=a) if len(c)>1 else np.zeros_like(phi) for a,c in ((0,z),(1,y),(2,x))]
    E=np.where(semi,np.sqrt(g[0]**2+g[1]**2+g[2]**2)*1e-6,-1.)
    i=int(np.argmax(E)); kz,ky,kx=np.unravel_index(i,E.shape)
    G=np.nan_to_num(np.asarray(s.get("Gii",np.zeros_like(phi)),float))
    gm=float(np.log10(G[semi].max())) if (semi.any() and G[semi].max()>0) else None
    return float(E.flat[i]),[float(x[kx]),float(y[ky]),float(z[kz])],gm
def auto_out(tkey,fkey,cand,gate,gI,vapp=None,groups=None):
    """The terminal a sweep observes when it is left at 'auto': the swept
    terminal itself, unless it is a gate or a terminal floats; otherwise the
    non-gate terminal with the largest current.  Terminals whose currents are
    equal (to 0.1 %: a MOSFET's source and drain, an inverter's supplies) go
    to the one farther from 0 V - the drain - not to round-off."""
    big=lambda k: float(np.nanmax(np.abs(gI[k]))) if len(gI[k]) else 0.
    if fkey: pool=[k for k in cand if k!=tkey] or cand or [tkey]
    elif tkey in gI and not gate[tkey]: return tkey
    else: pool=cand or [tkey]
    top=max(big(k) for k in pool)
    near=[k for k in pool if big(k)>=(1.-1e-3)*top]
    vb={}
    if vapp is not None and groups:
        for k,idx in groups:
            try: vb[k]=abs(float(np.mean([vapp[c] for c in idx])))
            except (IndexError,TypeError,ValueError): pass
    return max(near,key=lambda k:(vb.get(k,0.),big(k)))
def cmp_metrics(R,info):
    """The numbers of one cell's sweep (the I-V tab's rules): the observed
    terminal, BV (impact ionisation on), V_th / SS / I_on / I_off of a
    transfer curve, R_on,sp of an output curve, the last converged point."""
    V=np.asarray(R["V"],float); cv=np.asarray(R["conv"],bool); I=np.asarray(R["I"],float); F=np.asarray(R["F"],float)
    labels=info.get("labels") or []; bcs=info.get("bcs") or []; vapp=info.get("vapp") or []
    groups=[(k,list(idx)) for k,idx in info["groups"]]; gd=dict(groups); A=info.get("A") or []
    m=dict(npts=int(len(V)),conv=int(cv.sum()),kind="sweep",okey=None)
    if not len(V) or I.ndim!=2: return m
    gI={k:I[:,idx].sum(axis=1) for k,idx in groups}; gF={k:F[:,idx].sum(axis=1) for k,idx in groups}
    gate={k:all(bcs[c]==2 for c in idx) if bcs else False for k,idx in groups}
    gA={k:float(sum(A[c] for c in idx)) if A else 0. for k,idx in groups}
    tkey,fkey,okey=info.get("tkey"),info.get("fkey"),info.get("okey")
    cand=[k for k,_ in groups if not gate[k] and k!=fkey]
    if okey in (None,"auto") or okey not in gI:
        okey=auto_out(tkey,fkey,cand,gate,gI,vapp or None,groups)
    m["okey"]=okey
    Io=gI[okey]; Fo=gF[okey]; good=cv&(np.abs(Io)>=Fo); a=np.abs(Io)
    if cv.any():
        j=int(np.where(cv)[0][-1]); m.update(Vlast=float(V[j]),Ilast=float(Io[j]))
        if gA.get(okey,0.)>0: m["Jlast"]=float(Io[j]/(gA[okey]*1e4))
    L=info.get("L"); Afp=float(L[0])*float(L[2])*1e-14 if L else 0.
    vk=(lambda k: float(np.mean([vapp[c] for c in gd[k]]))) if vapp else None
    if gate.get(tkey) and not gate.get(okey):                       # transfer curve
        m["kind"]="transfer"; okp=good&(a>0)
        if okp.sum()>=3:
            sw=subthreshold_swing(V[okp],a[okp],floor=Fo[okp])
            if sw: m["SS"]=float(sw["SS"])
            Vds=None
            if vk is not None:
                oth=[k for k in gd if not gate.get(k) and k not in (okey,tkey)]
                if oth:
                    vo=vk(okey); vs=[vk(k) for k in oth]; Vds=vo-min(vs) if vo>=min(vs) else vo-max(vs)
            th=threshold_voltage(V[okp],a[okp],Vds)
            if th: m["Vth"]=float(th["Vth"])
            Ion,Ioff=float(a[okp][-1]),float(a[okp][0])
            if abs(V[okp][0])>abs(V[okp][-1]): Ion,Ioff=Ioff,Ion
            m.update(Ion=Ion,Ioff=Ioff)
        return m
    Aok=gA.get(okey,0.)*1e4
    aval=bool(int(info.get("models") or 0)&M_II)
    if tkey==okey and Aok>0 and np.max(np.abs(V))>=3.:
        Ja=a/Aok
        if aval:
            bvv,how=avalanche_bv(V,Ja,cv,thr=float(info.get("bv") or 0.),floor=Fo/Aok)
            if bvv is not None: m.update(BV=abs(float(bvv)),BV_how=how)
            elif cv.any():
                m["BV_above"]=float(np.max(np.abs(V[cv])))
                # the sweep stopped at a voltage the solver cannot pass while the current is still below its
                # resolution: in a wide-gap material there are almost no carriers to multiply, so the
                # avalanche shows only as this stall (refine the sweep there to confirm)
                # (a failed point records the bias it reached: when the solver could not move past the last
                # solved voltage at all, that is the same voltage, and a reverse sweep lists it before it)
                fails=[k for k in range(len(V)) if not cv[k] and abs(V[k])>=m["BV_above"]]
                sf=R.get("stop_fail",float("nan"))
                if fails and sf==sf: m["BV_stall"]=float(np.max(np.abs(V[fails])))
        m["kind"]="blocking"
    gates=[k for k in gd if gate.get(k)]
    if tkey==okey and gates and vk is not None and len(V)>=2:        # output curve with the gate on
        src=[k for k in gd if k!=tkey and not gate.get(k)]
        if src:
            V0=float(np.mean([vk(k) for k in src])); Vgs=float(np.mean([vk(k) for k in gates]))-V0
            span=float(np.nanmax(np.abs(V-V0)))
            if abs(Vgs)>=0.1 and span>0 and float(np.nanmin(np.abs(V-V0)))<=0.2*span and np.max(a[cv] if cv.any() else [0])>0:
                r=rdson_lin(V,Io,good,V0=V0)
                if r is not None and r[0]>0 and np.isfinite(r[0]):
                    m["Ron"]=float(r[0])
                    if Afp>0: m["Ronsp"]=float(r[0]*Afp*1e3)
                    if m["kind"]=="blocking" and "BV" not in m and m.get("Jlast",0.)!=0. and abs(m.get("Jlast",0.))>1.:
                        m["kind"]="output"
    if m["kind"]=="sweep" and tkey==okey: m["kind"]="output" if "Ron" in m else "sweep"
    return m

def cmp_run_cell_tr(cell,folder=None,plane="auto",pos=0.5,job=None,nthreads=None):
    """cmp_run_cell for a device whose Sweep page is in Transient mode: its
    time-domain run (the device's 'transient' block), the maps at CMP_STORE
    moments evenly spread over the run (a periodic source: over its last
    period), the numbers of tr_metrics."""
    dev=cell["device"]; t,solver,models,T,graded=device_from_json(dev)
    s=tr_settings(dev.get("transient")); tic=time.time()
    if nthreads: api_threads(int(nthreads))
    setup_device(t,solver=solver,models=models,T=T,graded=graded)
    cons=t["cons"]; nc=len(cons); groups=con_groups(cons); L=(t["Lx"],t["Ly"],t["Lz"])
    if s.get("tgt") not in [k for k,_ in groups]: raise ValueError(f"'{cell['name']}': its transient has no driven terminal (Sweep page)")
    api_resolve()
    R=run_transient_dev(cons,s,L,dev.get("power"),job=job,nsnap=CMP_STORE,last_period=True)
    if job is not None and job.stop: return None
    plane=cmp_plane(t,plane); static=None; cuts=[]; tpts=[]; first=last=None; lastpk=None
    for ts,st in R["snaps"]:
        k=int(np.argmin(np.abs(np.asarray(R["t"])-ts))); va=[float(v) for v in np.asarray(R["V"])[k]]
        for c,V in enumerate(va): api_setV(c,V)
        if not set_state(st): continue
        sp=pull()
        if sp is None: continue
        c=cmp_cut(sp,plane,pos,static=static is None)
        if static is None: static={q:c.pop(q) for q in ("h","v","kind","Nnet","dop")}
        cuts.append(c); tpts.append(float(ts)); lastpk=cmp_peaks(sp)
        snap=dict(Vs=list(sp["Vs"]),conv=True,vapp=va,flt=[],Vx=None,state=st,t=float(ts))
        if first is None: first=snap
        last=snap
    if last is None: raise ValueError(f"'{cell['name']}': the transient kept no state")
    m=dict(R["metrics"]); m.update(kind="transient",npts=int(R["stats"]["steps"]),conv=int(R["stats"]["steps"]),okey=s["tgt"])
    if lastpk is not None:
        Em,Ep,gm=lastpk; m.update(Emax=Em,Epos=Ep)
        if gm is not None: m["Gmax"]=gm
    dt=time.time()-tic; m["dt"]=dt
    A=[api_conA(c) for c in range(nc)]
    info=dict(tkey=s["tgt"],okey=s["tgt"],models=models,tname=cell["name"],labels=[c.label for c in cons],
              bcs=[c.bc for c in cons],vapp=[c.V for c in cons],T=T,L=list(L),power=dev.get("power") or {},A=A,transient=s)
    meta=dict(tool="comparison",current=1,cell=cell["id"],name=cell["name"],dhash=cmp_device_hash(dev),plane=plane,
              pos=float(pos),points=tpts,metrics=m,dt=dt,tkey=s["tgt"],okey=s["tgt"],T=T,models=models,transient=s,
              m=float(R["m"]),tgt=list(R["tgt"]))
    xa={f"s_{k}":v for k,v in static.items()}
    for i,c in enumerate(cuts):
        for q,v in c.items(): xa[f"p{i}_{q}"]=v
    keep=np.ones(len(R["t"]),bool)
    if m.get("t_ss") is not None:                  # stabilized cycles: the waveforms of those only (small files)
        keep=np.asarray(R["t"])>=float(m["t_ss"])-1e-12*float(R["t"][-1])
    for k in ("t","Vs","V","I"): xa[f"tr_{k}"]=np.asarray(R[k],np.float64)[keep]
    states=[dict(name="first",label=f"t = {fmt_time(first['t'])}",**{k:v for k,v in first.items()}),
            dict(name="last",label=f"t = {fmt_time(last['t'])}",**{k:v for k,v in last.items()})]
    tr=dict(t=np.asarray(R["t"])[keep],Vs=np.asarray(R["Vs"])[keep],V=np.asarray(R["V"])[keep],I=np.asarray(R["I"])[keep],
            m=float(R["m"]),tgt=list(R["tgt"]),s=s)
    empty=dict(V=np.zeros(0),I=np.zeros((0,nc)),F=np.zeros((0,nc)),conv=np.zeros(0,bool))
    out=dict(id=cell["id"],name=cell["name"],dhash=meta["dhash"],metrics=m,plane=plane,points=tpts,static=static,cuts=cuts,
             R=empty,info=info,groups=groups,dt=dt,path=None,created=time.strftime("%Y-%m-%d %H:%M:%S"),program=VERSION,
             light=False,meta=meta,tr=tr)
    if folder:
        os.makedirs(folder,exist_ok=True)
        path=cmp_cell_path(folder,cell)
        save_results(path,dev,states,[],extra=meta,extra_arrays=xa,note=cell["name"])
        out["path"]=path
    return out
def cmp_run_cell(cell,folder=None,plane="auto",pos=0.5,job=None,nthreads=None):
    """Solve one cell: set its device up, run its sweep (the Sweep page's
    rules: max_fail 2 with impact ionisation), keep the maps at up to
    CMP_STORE points and both end states, save the results file (folder
    given).  Returns the panel dict (cmp_load_cell) or None when stopped.
    A device in Transient mode (run = 'transient') runs its time-domain
    run instead (cmp_run_cell_tr)."""
    if cell["device"].get("run")=="transient": return cmp_run_cell_tr(cell,folder,plane,pos,job,nthreads)
    dev=cell["device"]; t,solver,models,T,graded=device_from_json(dev)
    sw=dev.get("sweep") or {}
    tic=time.time()
    if nthreads: api_threads(int(nthreads))
    setup_device(t,solver=solver,models=models,T=T,graded=graded)
    cons=t["cons"]; nc=len(cons); groups=con_groups(cons)
    tkey=sw.get("tgt"); tgt=group_of(cons,tkey) if tkey else []
    if not tgt: raise ValueError(f"'{cell['name']}': its sweep has no swept terminal (Sweep page)")
    fkey=sw.get("flt"); flt=group_of(cons,fkey) if fkey not in (None,"","(none)") else []
    if set(flt)&set(tgt): raise ValueError(f"'{cell['name']}': the floating terminal is the swept one")
    Vs,Ve,Np=float(sw.get("Vs",0.)),float(sw.get("Ve",1.)),max(1,min(2000,int(sw.get("N",11))))
    vapp=[c.V for c in cons]; plane=cmp_plane(t,plane)
    want=set(np.unique(np.round(np.linspace(0,Np-1,min(CMP_STORE,Np))).astype(int)).tolist())
    keep={"static":None,"cuts":[],"first":None,"last":None,"lastcut":None,"lastpk":None}
    def snap(rec,s):
        va=list(vapp)
        for c in tgt: va[c]=float(rec["V"])
        for c in flt:
            if rec.get("Vf") is not None and rec["Vf"]==rec["Vf"]: va[c]=float(rec["Vf"])
        return dict(Vs=list(s["Vs"]),conv=True,vapp=va,flt=list(flt),Vx=rec.get("Vf"),state=get_state(),V=float(rec["V"]))
    def on_point(k,rec):
        if not rec["conv"]: return
        s=pull()
        if s is None: return
        c=cmp_cut(s,plane,pos,static=keep["static"] is None)
        if keep["static"] is None: keep["static"]={q:c.pop(q) for q in ("h","v","kind","Nnet","dop")}
        st=snap(rec,s)
        if keep["first"] is None: keep["first"]=st
        keep["last"]=st; keep["lastcut"]=(float(rec["V"]),c); keep["lastpk"]=cmp_peaks(s)
        if k in want and len(keep["cuts"])<CMP_STORE: keep["cuts"].append((float(rec["V"]),c))
    R=run_sweep(cons,tgt,Vs,Ve,Np,flt,job,on_point=on_point,vapp=vapp,refine=True,max_fail=2 if models&M_II else 0)
    if job is not None and job.stop: return None
    if keep["last"] is None: raise ValueError(f"'{cell['name']}': no point of the sweep converged")
    cuts=keep["cuts"]
    if keep["lastcut"] is not None and (not cuts or cuts[-1][0]!=keep["lastcut"][0]):
        if len(cuts)>=CMP_STORE: cuts=cuts[:CMP_STORE-1]
        cuts.append(keep["lastcut"])
    A=[api_conA(c) for c in range(nc)]
    info=dict(tkey=tkey,fkey=fkey if flt else None,okey=sw.get("out") or "auto",bv=float(sw.get("bv",0.) or 0.),
              wl=t.get("wl"),models=models,tname=cell["name"],labels=[c.label for c in cons],bcs=[c.bc for c in cons],
              vapp=vapp,Vs=Vs,Ve=Ve,T=T,cap=None,L=[t["Lx"],t["Ly"],t["Lz"]],power=dev.get("power") or {},A=A)
    m=cmp_metrics(R,dict(info,groups=groups))
    if keep["lastpk"] is not None:
        Em,Ep,gm=keep["lastpk"]; m.update(Emax=Em,Epos=Ep)
        if gm is not None: m["Gmax"]=gm
    dt=time.time()-tic; m["dt"]=dt
    meta=dict(tool="comparison",current=1,cell=cell["id"],name=cell["name"],dhash=cmp_device_hash(dev),plane=plane,
              pos=float(pos),points=[V for V,_ in cuts],metrics=m,dt=dt,tkey=tkey,okey=m.get("okey"),T=T,
              models=models,sweep=dict(Vs=Vs,Ve=Ve,N=Np))
    xa={f"s_{k}":v for k,v in keep["static"].items()}
    for i,(_,c) in enumerate(cuts):
        for q,v in c.items(): xa[f"p{i}_{q}"]=v
    first,last=keep["first"],keep["last"]
    states=[dict(name="first",label=f"first converged point, {tkey} = {first['V']:g} V",
                 **{k:v for k,v in first.items() if k!="V"}),
            dict(name="last",label=f"last converged point, {tkey} = {last['V']:g} V",
                 **{k:v for k,v in last.items() if k!="V"})]
    out=dict(id=cell["id"],name=cell["name"],dhash=meta["dhash"],metrics=m,plane=plane,points=meta["points"],
             static=keep["static"],cuts=[c for _,c in cuts],R=R,info=info,groups=groups,dt=dt,path=None,
             created=time.strftime("%Y-%m-%d %H:%M:%S"),program=VERSION,light=False,meta=meta)
    if folder:
        os.makedirs(folder,exist_ok=True)
        path=cmp_cell_path(folder,cell)
        save_results(path,dev,states,[dict(name=cell["name"],R=R,info=info)],extra=meta,extra_arrays=xa,
                     note=cell["name"])
        out["path"]=path
    return out
def cmp_load_cell(path):
    """The panel dict of a saved comparison cell, or None if the file is not one."""
    res=read_results(path); ex=res["extra"]
    if ex.get("tool")!="comparison": return None
    xa=res["extra_arrays"]; n=len(ex.get("points") or [])
    static={k[2:]:v for k,v in xa.items() if k.startswith("s_")}
    cuts=[{k[len(f"p{i}_"):]:v for k,v in xa.items() if k.startswith(f"p{i}_")} for i in range(n)]
    sw=res["sweeps"][0] if res["sweeps"] else dict(R=dict(V=np.zeros(0),I=np.zeros((0,0)),F=np.zeros((0,0)),
                                                         conv=np.zeros(0,bool)),info={})
    cons=[Con(**c) for c in res["device"].get("cons") or []]
    tr=None
    if ex.get("transient") is not None and "tr_t" in xa:
        tr=dict(t=np.asarray(xa["tr_t"]),Vs=np.asarray(xa.get("tr_Vs",[])),V=np.asarray(xa.get("tr_V",[])),
                I=np.asarray(xa.get("tr_I",[])),m=float(ex.get("m",1.)),tgt=list(ex.get("tgt") or [0]),s=ex.get("transient"))
    return dict(id=ex.get("cell"),name=ex.get("name",""),dhash=ex.get("dhash"),metrics=ex.get("metrics") or {},
                plane=ex.get("plane","xy"),points=list(ex.get("points") or []),static=static,cuts=cuts,
                R=sw["R"],info=sw["info"],groups=con_groups(cons),dt=ex.get("dt"),path=path,
                created=res.get("created",""),program=res.get("program","?"),
                light=bool(res.get("light")) or any(st.get("state") is None for st in res["states"]),meta=ex,tr=tr)

# ── quasi-static capacitance (GUI-independent; the I-V tab and validate.py use these) ──
def cap_terminals(cons,groups):
    """Terminal index of every contact (its net / group in `groups`)."""
    cterm=[-1]*len(cons)
    for t,(_,idx) in enumerate(groups):
        for c in idx: cterm[c]=t
    return cterm

def charge_partition(cterm):
    """Split the nodes into terminals at the present solution (see
    api3_charge_partition): the number of meeting edges (0 = off state), -1 = error."""
    arr=(I*max(1,len(cterm)))(*[int(c) for c in cterm]); return int(api_qpart(arr))

def terminal_charges(nt):
    """Charge of each terminal (C per simulated cell) for the last partition,
    plus the flux into no terminal as the last entry; None on error."""
    out=(D*(nt+1))()
    if not api_qterm(int(nt),out): return None
    return np.array(out[:nt+1],float)

def cap_matrix(cons,groups,vapp=None,dV=None,ref=None,restore=True,job=None):
    """Quasi-static capacitance matrix at the present solution (solved at the
    contact voltages vapp): K[i,j] = dQ_i/dV_j (F per simulated cell) of the
    terminals `groups` (con_groups).  Every terminal but the reference `ref`
    (default: the last) is moved by +-dV and re-solved (central differences);
    the reference column follows from the rows summing to zero (moving every
    terminal together changes nothing).  The nodes are split into terminals
    once, at the central point.  The off-diagonal branch capacitances are
    C_ij = -K[i,j]; with one gate G, drain D and source S: C_iss = K[G,G],
    C_oss = K[D,D], C_rss = -K[G,D].
    restore: put the central solution back afterwards (no extra solve; its
    terminal currents are those of the last perturbed solve until the next one).
    Returns dict(K, Q (central charges), meet (meeting edges of the partition:
    0 = off state, where the method is exact), recip (largest relative
    asymmetry |K_ij - K_ji| of the pairs computed both ways), neutral (largest
    column sum / max |K|: charge conservation), ok (every solve converged),
    nsolve, dV)."""
    nc=len(cons); nt=len(groups)
    vapp=list(vapp) if vapp is not None else [c.V for c in cons]
    if nt<2: return None
    if ref is None: ref=nt-1
    cterm=cap_terminals(cons,groups)
    st0=get_state() if restore else None
    meet=charge_partition(cterm)
    if meet<0: return None
    Q0=terminal_charges(nt)
    if Q0 is None: return None
    span=(max(vapp)-min(vapp)) if nc else 0.
    if dV is None: dV=max(5e-3,1e-3*span)
    K=np.full((nt,nt),np.nan); ok=True; ns=0
    for j in range(nt):
        if j==ref: continue
        if job is not None and job.stop: ok=False; break
        idx=groups[j][1]; Qs=[]
        for sg in (1.,-1.):
            for c in idx: api_setV(c,vapp[c]+sg*dV)
            ok=bool(api_resolve()) and ok; ns+=1
            Q=terminal_charges(nt)
            Qs.append(Q[:nt] if Q is not None else np.full(nt,np.nan))
        for c in idx: api_setV(c,vapp[c])
        K[:,j]=(Qs[0]-Qs[1])/(2.*dV)
    others=[j for j in range(nt) if j!=ref]
    K[:,ref]=-np.nansum(K[:,others],axis=1) if others else np.nan
    if st0 is not None: set_state(st0)
    sc=float(np.nanmax(np.abs(K))) if np.isfinite(K).any() else 0.
    rec=0.
    for a in others:
        for b in others:
            if b<=a: continue
            m=max(abs(K[a,b]),abs(K[b,a]))
            if m>1e-6*sc: rec=max(rec,abs(K[a,b]-K[b,a])/m)
    neu=max((abs(float(np.sum(K[:,j])))/sc for j in others),default=0.) if sc>0 else 0.
    return dict(K=K,Q=Q0[:nt],meet=meet,recip=rec,neutral=neu,ok=ok,nsolve=ns,dV=dV)

def cap_roles(groups,bcs,tkey):
    """Terminals of a C-V sweep of the terminal tkey.  With insulated gates
    and a swept terminal that is not a gate: the MOSFET set - gate (every gate
    contact), drain (the swept terminal), source (all the rest) - whose
    matrix gives the datasheet capacitances C_iss = K[0,0] (input, drain
    shorted to source), C_oss = K[1,1] (output, gate shorted to source) and
    C_rss = -K[0,1] (reverse transfer, C_gd).  Otherwise the swept terminal
    against all the others tied together (a diode, a MOS capacitor, a gate
    sweep: C = K[0,0]).  -> dict(kind 'mos' / 'two', groups [(key, contacts)],
    ref) or None."""
    gd=dict(groups)
    if tkey not in gd: return None
    sw=list(gd[tkey]); rest=[c for k,idx in groups if k!=tkey for c in idx]
    if not rest: return None
    gate=[c for c in rest if bcs[c]==2]
    if gate and not all(bcs[c]==2 for c in sw):
        src=[c for c in rest if bcs[c]!=2]
        if src: return dict(kind="mos",groups=[("gate",gate),(tkey,sw),("source",src)],ref=2)
    return dict(kind="two",groups=[(tkey,sw),("others",rest)],ref=1)

def cv_curves(roles,K):
    """Named capacitance curves (F per simulated cell) of a C-V sweep from its
    matrices K (points x n x n) for the roles of cap_roles."""
    K=np.asarray(K,float)
    if K.ndim!=3 or not len(K): return {}
    if roles and roles.get("kind")=="mos":
        return {"C_iss":K[:,0,0],"C_oss":K[:,1,1],"C_rss":-K[:,0,1],
                "C_gs":K[:,0,0]+K[:,0,1],"C_ds":K[:,1,1]+K[:,0,1]}
    return {"C":K[:,0,0]}

def oss_metrics(V,C,V0=None):
    """Charge-equivalent quantities of an output capacitance C(V) (F) from V0
    (default: the first point) - Q_oss(V) = int C dV, E_oss(V) = int (v-V0) C dv,
    C_o(tr) = Q_oss/(V-V0) (same charging time), C_o(er) = 2 E_oss/(V-V0)^2
    (same stored energy); arrays along the sorted voltages."""
    V=np.asarray(V,float); C=np.asarray(C,float)
    ok=np.isfinite(V)&np.isfinite(C)
    if ok.sum()<2: return None
    o=np.argsort(np.abs(V[ok]-(V[ok][0] if V0 is None else V0))); Vs=V[ok][o]; Cs=C[ok][o]
    V0=Vs[0] if V0 is None else V0
    u=np.abs(Vs-V0)
    Qo=np.concatenate([[0.],np.cumsum(0.5*(Cs[1:]+Cs[:-1])*np.diff(u))])
    Eo=np.concatenate([[0.],np.cumsum(0.5*(Cs[1:]*u[1:]+Cs[:-1]*u[:-1])*np.diff(u))])
    with np.errstate(invalid="ignore",divide="ignore"):
        Ctr=np.where(u>0,Qo/np.where(u>0,u,1.),np.nan); Cer=np.where(u>0,2.*Eo/np.where(u>0,u*u,1.),np.nan)
    return dict(V=Vs,u=u,Q=Qo,E=Eo,Ctr=Ctr,Cer=Cer)

def rdson_lin(V,I,conv,V0=0.,frac=0.1):
    """On-resistance of an output curve near V_DS = 0: 1 / slope of I(V_DS)
    over the converged points with |V_DS| up to frac of the swept range (at
    least the two closest to 0).  V0: the source voltage.  -> (R in ohm per
    simulated cell, points used) or None."""
    V=np.asarray(V,float)-V0; I=np.asarray(I,float); ok=np.asarray(conv,bool)&np.isfinite(V)&np.isfinite(I)
    if ok.sum()<2: return None
    Vk,Ik=V[ok],I[ok]; a=np.abs(Vk); o=np.argsort(a)
    lim=max(frac*a.max(),a[o[1]])
    m=a<=lim*(1+1e-12)
    if m.sum()<2: return None
    b=np.polyfit(Vk[m],Ik[m],1)[0] if m.sum()>2 else (Ik[m][1]-Ik[m][0])/(Vk[m][1]-Vk[m][0]) if Vk[m][1]!=Vk[m][0] else 0.
    if not b or not np.isfinite(b): return None
    return 1./b,int(m.sum())

def _mgrad(F,c,axis,ok):
    """dF/dc along `axis` (node coordinates c) from the nodes where `ok`:
    the mean of the adjacent differences that join two such nodes (one-sided
    at the edge of `ok`, 0 where neither is there)."""
    F=np.moveaxis(np.where(ok,F,0.),axis,-1); okm=np.moveaxis(ok,axis,-1); c=np.asarray(c,float)
    if F.shape[-1]<2: return np.zeros(np.moveaxis(F,-1,axis).shape)
    h=np.diff(c); dd=np.diff(F,axis=-1)/np.where(h>0,h,1.); v=okm[...,1:]&okm[...,:-1]
    dd=np.where(v,dd,0.); num=np.zeros(F.shape); cnt=np.zeros(F.shape)
    num[...,1:]+=dd; cnt[...,1:]+=v; num[...,:-1]+=dd; cnt[...,:-1]+=v
    return np.moveaxis(np.where(cnt>0,num/np.maximum(cnt,1.),0.),-1,axis)

def _dual_len(c):
    """Box-method lengths of node lines c (half cells at the ends)."""
    c=np.asarray(c,float)
    if len(c)<2: return np.ones(len(c))
    L=np.zeros(len(c)); L[1:]+=0.5*np.diff(c); L[:-1]+=0.5*np.diff(c); return L

def joule_breakdown(s,owner,nreg):
    """Where a solution dissipates its power: H = J_n . grad E_Fn + J_p . grad E_Fp
    (>= 0 in every node: the carriers lose the energy they gain from the field)
    summed over the nodes of each region (owner: region index per node, -1 none).
    -> dict(P: W per simulated cell for each region, Ptot) or None without
    the per-carrier currents.  With one current I through the device,
    R_i = P_i / I^2 is the share of the on-resistance in region i."""
    if s is None or "Jnx" not in s or owner is None: return None
    x,y,z=s["x"],s["y"],s["z"]; semi=np.asarray(s.get("semi",s["kind"]==0),bool)
    P=np.zeros(nreg); Ptot=0.
    for Ef,Js in (("Efn",("Jnx","Jny","Jnz")),("Efp",None)):
        E=np.asarray(s[Ef],float); ok=semi&np.isfinite(E)
        if Js is None: Jc=[s["Jx"]-s["Jnx"],s["Jy"]-s["Jny"],s["Jz"]-s["Jnz"]]
        else: Jc=[s[k] for k in Js]
        H=np.zeros(E.shape)
        for ax,(Jk,cc) in enumerate(zip(Jc,(x,y,z))):
            g=_mgrad(E,cc,2-ax,ok)                       # eV/nm = V/nm; arrays are (z, y, x)
            H+=np.nan_to_num(Jk)*g*1e7                   # A/cm2 x V/cm = W/cm3
        H=np.where(ok,H,0.)
        vol=(_dual_len(z)[:,None,None]*_dual_len(y)[None,:,None]*_dual_len(x)[None,None,:])*1e-21   # cm3
        Pn=H*vol; Ptot+=float(Pn.sum())
        ow=np.asarray(owner)
        for r in range(nreg): P[r]+=float(Pn[ow==r].sum())
    return dict(P=P,Ptot=Ptot)

# ── current flow pictures (GUI-independent) ──
def stream_function(U,V,hx,vy):
    """Stream function of a 2-D current density (U along hx, V along vy;
    arrays (len(vy), len(hx)), A/cm2, coordinates nm): U = dpsi/dvy,
    V = -dpsi/dhx, so the current between two points is the difference of psi
    (A per cm of the third direction).  psi is integrated along two paths
    (first along hx then vy, and the reverse) and averaged; err = their largest
    difference / the range of psi: small when the in-plane current is
    divergence-free (steady state, no current leaving the plane - every DC
    solution of a 2-D device, generation and recombination included)."""
    U=np.nan_to_num(np.asarray(U,float)); V=np.nan_to_num(np.asarray(V,float))
    hx=np.asarray(hx,float); vy=np.asarray(vy,float)
    def ct(F,c,axis):      # cumulative trapezoid from the first node
        F=np.moveaxis(F,axis,-1); d=np.diff(c)
        out=np.concatenate([np.zeros(F.shape[:-1]+(1,)),np.cumsum(0.5*(F[...,1:]+F[...,:-1])*d,axis=-1)],axis=-1)
        return np.moveaxis(out,-1,axis)
    a1=-ct(V[:1,:],hx,1)                # along the first row
    p1=a1+ct(U,vy,0)                    # then down every column
    b2=ct(U[:,:1],vy,0)                 # down the first column
    p2=b2-ct(V,hx,1)                    # then along every row
    psi=0.5*(p1+p2)*1e-7                # A/cm2 x nm -> A/cm
    rng=float(psi.max()-psi.min())
    err=float(np.max(np.abs(p1-p2))*1e-7/rng) if rng>0 else 0.
    return psi,err

def stream_function_faces(Fh,Fv,hx,vy):
    """Exact stream function of a 2-D finite-volume current field, on the
    corners of the node cells (coordinates: the first node, the midpoints,
    the last node).  Fh (len(vy), len(hx)-1): current density (A/cm2) through
    the face between nodes i and i+1 of every row (+hx); Fv (len(vy)-1,
    len(hx)): through the face between rows j and j+1 (+vy).  The flux of
    each face (times its dual-cell length) is the jump of psi across it; what
    enters through the domain boundary (contacts) is what the boundary nodes
    pass on to their neighbours.  Integrated along columns and along rows;
    err = their largest difference / the range of psi - round-off when the
    in-plane current is divergence-free (every steady state of a 2-D device),
    large when current leaves the plane.  -> (psi A/cm, corner hx, corner vy, err)."""
    hx=np.asarray(hx,float); vy=np.asarray(vy,float); nh,nv=len(hx),len(vy)
    fh=np.nan_to_num(np.asarray(Fh,float))*(_dual_len(vy)*1e-7)[:,None]    # A per cm of width
    fv=np.nan_to_num(np.asarray(Fv,float))*(_dual_len(hx)*1e-7)[None,:]
    out=np.zeros((nv,nh))                     # net outflow through the inner faces = boundary inflow
    if nh>1: out[:,:-1]+=fh; out[:,1:]-=fh
    if nv>1: out[:-1,:]+=fv; out[1:,:]-=fv
    btop=out[0,:].copy(); bbot=-out[-1,:].copy() if nv>1 else np.zeros(nh)   # flux along +vy through top / bottom
    bl=np.zeros(nv); br=np.zeros(nv)                                          # flux along +hx through left / right
    if nv>2: bl[1:-1]=out[1:-1,0]; br[1:-1]=-out[1:-1,-1]
    if nv==1: bbot=np.zeros(nh)
    p1=np.zeros((nv+1,nh+1)); p2=np.zeros((nv+1,nh+1))
    p1[0,1:]=-np.cumsum(btop)                                 # along the top, then down every column
    cross=np.zeros((nv,nh+1)); cross[:,0]=bl; cross[:,-1]=br
    if nh>1: cross[:,1:-1]=fh
    p1[1:,:]=p1[0,:]+np.cumsum(cross,axis=0)
    p2[1:,0]=np.cumsum(bl)                                    # down the left side, then along every row
    row=np.zeros((nv+1,nh)); row[0,:]=btop; row[-1,:]=bbot
    if nv>1: row[1:-1,:]=fv
    p2[:,1:]=p2[:,:1]-np.cumsum(row,axis=1)
    psi=0.5*(p1+p2); rng=float(psi.max()-psi.min())
    err=float(np.max(np.abs(p1-p2))/rng) if rng>0 else 0.
    ch=np.r_[hx[0],0.5*(hx[1:]+hx[:-1]),hx[-1]] if nh>1 else np.r_[hx[0],hx[0]]
    cv=np.r_[vy[0],0.5*(vy[1:]+vy[:-1]),vy[-1]] if nv>1 else np.r_[vy[0],vy[0]]
    return psi,ch,cv,err

def to_corners(M):
    """Node values (rows, cols) -> the corners of the node cells (rows+1, cols+1): mean of the adjacent nodes."""
    Mp=np.pad(np.asarray(M,float),1,mode="edge")
    return 0.25*(Mp[:-1,:-1]+Mp[1:,:-1]+Mp[:-1,1:]+Mp[1:,1:])

def flowline_levels(psi,n,mask=None):
    """n stream-function levels splitting the current into equal tubes (each
    line carries 1/n of the current between the extreme values of psi)."""
    p=np.asarray(psi,float)[mask] if mask is not None else np.asarray(psi,float)
    p=p[np.isfinite(p)]
    if p.size==0: return np.array([])
    lo,hi=float(p.min()),float(p.max())
    if hi<=lo: return np.array([])
    return lo+(np.arange(n)+0.5)*(hi-lo)/n

class FlowParticles:
    """Particles carried along a 2-D current field (animation, 'wind map').
    The field (U along hx, V along vy, on the node lines) is resampled onto a
    uniform G x G grid of the plotted box, normalised to the unit square, so
    the particles follow the current lines whatever the aspect ratio.  A
    particle moves along the field direction at a speed that grows with
    log10 |J| - slow at the threshold, fastest at the maximum: |J| spans many
    decades, so a linear speed would freeze everything but the hot spot - and
    is reborn at a place drawn with probability proportional to |J| when it
    leaves the box, enters the region below the threshold (thr x max |J|) or
    ends its life (1.5-4 s).  A short history of every particle makes its tail."""
    def __init__(self,U,V,hx,vy,thr=1e-4,n=400,tail=8,G=160,seed=1):
        hx=np.asarray(hx,float); vy=np.asarray(vy,float)
        self.x0,self.y0=float(hx[0]),float(vy[0]); self.Lx=max(float(hx[-1]-hx[0]),1e-12); self.Ly=max(float(vy[-1]-vy[0]),1e-12)
        self.G=G=int(max(16,G))
        gx=np.linspace(hx[0],hx[-1],G); gy=np.linspace(vy[0],vy[-1],G)
        Us=_lin_axis(_lin_axis(np.nan_to_num(np.asarray(U,float)),hx,gx,1),vy,gy,0)
        Vs=_lin_axis(_lin_axis(np.nan_to_num(np.asarray(V,float)),hx,gx,1),vy,gy,0)
        M=np.hypot(Us,Vs); Mx=float(M.max()) if M.size else 0.
        thr=float(thr) if thr and thr>0 else 1e-12
        self.ok=(M>thr*Mx)&(M>0) if Mx>0 else np.zeros(M.shape,bool)
        du=Us/self.Lx; dv=Vs/self.Ly; nr=np.hypot(du,dv)
        self.du=np.where(nr>0,du/np.where(nr>0,nr,1.),0.); self.dv=np.where(nr>0,dv/np.where(nr>0,nr,1.),0.)
        lo=np.log10(max(thr*Mx,1e-300)) if Mx>0 else 0.; hi=np.log10(Mx) if Mx>0 else 1.
        with np.errstate(divide="ignore",invalid="ignore"):
            f=np.clip((np.log10(np.where(M>0,M,1e-300))-lo)/max(hi-lo,1e-9),0.,1.)
        self.sp=np.where(self.ok,0.15+0.85*f,0.)
        w=np.where(self.ok,M,0.).ravel(); tot=float(w.sum())
        self.cdf=np.cumsum(w)/tot if tot>0 else None
        self.rng=np.random.default_rng(seed); self.n=int(max(1,n)); self.tail=int(max(2,tail))
        self.P=self._sample(self.n); self.H=np.repeat(self.P[:,None,:],self.tail,axis=1)
        self.life=self.rng.uniform(1.5,4.,self.n); self.age=self.rng.uniform(0.,1.,self.n)*self.life
    @property
    def empty(self): return self.cdf is None
    def _sample(self,m):
        if self.cdf is None: return np.full((m,2),0.5)
        idx=np.minimum(np.searchsorted(self.cdf,self.rng.random(m)),self.G*self.G-1)
        jy,ix=np.divmod(idx,self.G)
        u=np.clip((ix+self.rng.random(m)-0.5)/(self.G-1),0.,1.); v=np.clip((jy+self.rng.random(m)-0.5)/(self.G-1),0.,1.)
        return np.stack([u,v],1)
    def _at(self,F,P):
        """F bilinear at the unit-square points P (n, 2)."""
        G=self.G; u=np.clip(P[:,0],0.,1.)*(G-1); v=np.clip(P[:,1],0.,1.)*(G-1)
        i=np.minimum(u.astype(int),G-2); j=np.minimum(v.astype(int),G-2); a=u-i; b=v-j
        return (F[j,i]*(1-a)*(1-b)+F[j,i+1]*a*(1-b)+F[j+1,i]*(1-a)*b+F[j+1,i+1]*a*b)
    def _vel(self,P,k):
        s=self._at(self.sp,P)*k
        return np.stack([self._at(self.du,P)*s,self._at(self.dv,P)*s],1)
    def step(self,dt,speed=1.):
        """Advance dt seconds (midpoint rule); speed 1 crosses the box in ~4 s at the maximum |J|."""
        if self.cdf is None: return
        k=0.25*float(speed); P=self.P
        Pm=P+0.5*dt*self._vel(P,k); Pn=P+dt*self._vel(Pm,k)
        self.H[:,1:]=self.H[:,:-1]; self.H[:,0]=Pn; self.P=Pn; self.age+=dt
        G=self.G; iu=np.clip(np.rint(Pn[:,0]*(G-1)).astype(int),0,G-1); iv=np.clip(np.rint(Pn[:,1]*(G-1)).astype(int),0,G-1)
        dead=(Pn[:,0]<0)|(Pn[:,0]>1)|(Pn[:,1]<0)|(Pn[:,1]>1)|(~self.ok[iv,iu])|(self.age>self.life)
        if dead.any():
            m=int(dead.sum()); New=self._sample(m)
            self.P[dead]=New; self.H[dead]=New[:,None,:]; self.age[dead]=0.
            self.life[dead]=self.rng.uniform(1.5,4.,m)
    def to_data(self,P):
        return np.stack([self.x0+P[...,0]*self.Lx,self.y0+P[...,1]*self.Ly],-1)
    def segments(self):
        """Tail segments in data coordinates (n (tail-1), 2, 2) and the
        fraction along the tail of each (0 = the head)."""
        H=self.to_data(self.H)
        seg=np.stack([H[:,:-1],H[:,1:]],2).reshape(-1,2,2)
        f=np.tile(np.arange(self.tail-1)/(self.tail-1),self.n)
        return seg,f

class FlowParticles3D:
    """Particles carried along the 3-D current field (animation of the 3-D
    view) - FlowParticles in three dimensions.  The field (FX, FY, FZ: arrays
    (Nz, Ny, Nx) on the node lines x, y, z) is resampled onto a uniform grid
    of at most G points per axis.  A particle lives in the unit cube of the
    device; it moves along the field line (the physical direction of J) at a
    speed, measured in the 3-D view (box = the drawn size of the x, y, z
    edges, as set_box_aspect), that grows with log10 |J| - the longest edge is
    crossed in ~4 s at the maximum |J| - and is reborn at a place drawn with
    probability proportional to |J| when it leaves the device, enters the
    region below the threshold (thr x max |J|) or ends its life (1.5-4 s)."""
    def __init__(self,FX,FY,FZ,x,y,z,thr=1e-4,n=400,tail=8,G=48,box=None,seed=2):
        cs=[np.asarray(c,float) for c in (x,y,z)]
        F=[np.nan_to_num(np.asarray(A,float)) for A in (FX,FY,FZ)]
        for ax,c in ((2,cs[0]),(1,cs[1]),(0,cs[2])):          # a single plane of nodes: give it a thickness
            if len(c)<2:
                F=[np.concatenate([A,A],axis=ax) for A in F]
        cs=[c if len(c)>1 else np.array([c[0],c[0]+1.]) for c in cs]
        self.c0=np.array([c[0] for c in cs]); self.L=np.array([max(float(c[-1]-c[0]),1e-12) for c in cs])
        B=np.asarray(box,float) if box is not None else self.L.copy()
        B=np.where(np.isfinite(B)&(B>0),B,1.); self.B=B/B.max()
        g=[np.linspace(c[0],c[-1],int(np.clip(2*len(c),2,G))) for c in cs]
        U,V,W=(_lin_axis(_lin_axis(_lin_axis(A,cs[0],g[0],2),cs[1],g[1],1),cs[2],g[2],0) for A in F)
        self.shape=U.shape                                     # (nz, ny, nx)
        M=np.sqrt(U*U+V*V+W*W); Mx=float(M.max()) if M.size else 0.
        thr=float(thr) if thr and thr>0 else 1e-12
        self.ok=(M>thr*Mx)&(M>0) if Mx>0 else np.zeros(M.shape,bool)
        # the direction as drawn (unit cube scaled by the box), unit length,
        # then back to unit-cube rates: the path is the physical field line
        dd=[A*b/l for A,b,l in zip((U,V,W),self.B,self.L)]
        nr=np.sqrt(dd[0]**2+dd[1]**2+dd[2]**2); safe=np.where(nr>0,nr,1.)
        self.d=[np.where(nr>0,a/safe,0.)/b for a,b in zip(dd,self.B)]
        lo=np.log10(max(thr*Mx,1e-300)) if Mx>0 else 0.; hi=np.log10(Mx) if Mx>0 else 1.
        with np.errstate(divide="ignore",invalid="ignore"):
            f=np.clip((np.log10(np.where(M>0,M,1e-300))-lo)/max(hi-lo,1e-9),0.,1.)
        self.sp=np.where(self.ok,0.15+0.85*f,0.)
        w=np.where(self.ok,M,0.).ravel(); tot=float(w.sum())
        self.cdf=np.cumsum(w)/tot if tot>0 else None
        self.rng=np.random.default_rng(seed); self.n=int(max(1,n)); self.tail=int(max(2,tail))
        self.P=self._sample(self.n); self.H=np.repeat(self.P[:,None,:],self.tail,axis=1)
        self.life=self.rng.uniform(1.5,4.,self.n); self.age=self.rng.uniform(0.,1.,self.n)*self.life
    @property
    def empty(self): return self.cdf is None
    def _sample(self,m):
        if self.cdf is None: return np.full((m,3),0.5)
        nz,ny,nx=self.shape
        idx=np.minimum(np.searchsorted(self.cdf,self.rng.random(m)),nz*ny*nx-1)
        kz,jy,ix=np.unravel_index(idx,self.shape)
        r=self.rng.random((m,3))-0.5
        return np.clip(np.stack([(ix+r[:,0])/(nx-1),(jy+r[:,1])/(ny-1),(kz+r[:,2])/(nz-1)],1),0.,1.)
    def _at(self,F,P):
        """F trilinear at the unit-cube points P (n, 3)."""
        nz,ny,nx=F.shape
        u=np.clip(P[:,0],0.,1.)*(nx-1); v=np.clip(P[:,1],0.,1.)*(ny-1); w=np.clip(P[:,2],0.,1.)*(nz-1)
        i=np.minimum(u.astype(int),nx-2); j=np.minimum(v.astype(int),ny-2); k=np.minimum(w.astype(int),nz-2)
        a=u-i; b=v-j; c=w-k
        lo=(F[k,j,i]*(1-a)+F[k,j,i+1]*a)*(1-b)+(F[k,j+1,i]*(1-a)+F[k,j+1,i+1]*a)*b
        hi=(F[k+1,j,i]*(1-a)+F[k+1,j,i+1]*a)*(1-b)+(F[k+1,j+1,i]*(1-a)+F[k+1,j+1,i+1]*a)*b
        return lo*(1-c)+hi*c
    def _vel(self,P,k):
        s=self._at(self.sp,P)*k
        return np.stack([self._at(d,P)*s for d in self.d],1)
    def step(self,dt,speed=1.):
        """Advance dt seconds (midpoint rule)."""
        if self.cdf is None: return
        k=0.25*float(speed); P=self.P
        Pm=P+0.5*dt*self._vel(P,k); Pn=P+dt*self._vel(Pm,k)
        self.H[:,1:]=self.H[:,:-1]; self.H[:,0]=Pn; self.P=Pn; self.age+=dt
        nz,ny,nx=self.shape
        iu=np.clip(np.rint(Pn[:,0]*(nx-1)).astype(int),0,nx-1); iv=np.clip(np.rint(Pn[:,1]*(ny-1)).astype(int),0,ny-1)
        iw=np.clip(np.rint(Pn[:,2]*(nz-1)).astype(int),0,nz-1)
        dead=((Pn<0)|(Pn>1)).any(1)|(~self.ok[iw,iv,iu])|(self.age>self.life)
        if dead.any():
            m=int(dead.sum()); New=self._sample(m)
            self.P[dead]=New; self.H[dead]=New[:,None,:]; self.age[dead]=0.
            self.life[dead]=self.rng.uniform(1.5,4.,m)
    def to_phys(self,P):
        """Unit-cube points to the device coordinates (x, y, z) in nm."""
        return self.c0+np.asarray(P)*self.L
    def segments(self):
        """Tail segments in the coordinates of the 3-D view - (x, z, -depth y)
        - shape (n (tail-1), 2, 3), and the fraction along the tail of each
        (0 = the head)."""
        c=self.to_phys(self.H); H=np.stack([c[...,0],c[...,2],-c[...,1]],-1)
        seg=np.stack([H[:,:-1],H[:,1:]],2).reshape(-1,2,3)
        f=np.tile(np.arange(self.tail-1)/(self.tail-1),self.n)
        return seg,f

def _interp_axis(A,c_old,c_new,axis):
    c_old=np.asarray(c_old,float); c_new=np.asarray(c_new,float)
    i=np.clip(np.searchsorted(c_old,c_new)-1,0,len(c_old)-2)
    w=np.clip((c_new-c_old[i])/(c_old[i+1]-c_old[i]),0.,1.)
    shp=[1]*A.ndim; shp[axis]=len(c_new); w=w.reshape(shp)
    return np.take(A,i,axis=axis)*(1.-w)+np.take(A,i+1,axis=axis)*w

def transfer_state(state,old,new):
    """A tensor-mesh state on the lines old=(xs,ys,zs) interpolated (linearly)
    onto the lines new."""
    (xo,yo,zo),(xn,yn,zn)=old,new; out=[]
    for a in state:
        A=np.asarray(a).reshape(len(zo),len(yo),len(xo))
        A=_interp_axis(A,xo,xn,2); A=_interp_axis(A,yo,yn,1); A=_interp_axis(A,zo,zn,0)
        out.append(np.ascontiguousarray(A.ravel()))
    return out

AMR_HMIN=0.5        # nm: no interval is split below twice this

def amr_marks(lines,state,s,kappa=1.,T=300.,mat=None):
    """Where a tensor-mesh solution is under-resolved.  Indicator at each node
    and axis: how far a potential deviates from the straight line through
    the node's two neighbours (curvature x h^2), in units of kT/q - the
    electrostatic potential, the band edge each carrier moves in (Ec, Ev:
    with band-gap narrowing and the quantum-confinement potential) and the
    quasi-Fermi potentials, the carrier quantities only where that carrier
    is within 2 decades of the majority; semiconductor nodes of one material
    only (mat: material index per node).  Unresolved space charge (h above
    ~ the Debye length), inversion layers and current crowding show up; a
    uniform field (a depleted drift region, a resistor) does not.  Returns
    [(eta, axis, [new positions nm], cost in nodes)] for the intervals next
    to nodes with eta > kappa, largest eta first; an interval is split into
    sqrt(eta/kappa) parts (the deviation falls as h^2), at most 8."""
    VT=8.617333262e-5*T; nz,ny,nx=len(lines[2]),len(lines[1]),len(lines[0])
    shape=(nz,ny,nx)
    psi,phn,php=(np.asarray(a).reshape(shape) for a in state)
    semi=np.asarray(s["semi"],bool).reshape(shape)
    n=np.nan_to_num(np.asarray(s["n"],float)).reshape(shape); p=np.nan_to_num(np.asarray(s["p"],float)).reshape(shape)
    Ec=np.nan_to_num(np.asarray(s["Ec"],float)).reshape(shape); Ev=np.nan_to_num(np.asarray(s["Ev"],float)).reshape(shape)
    big=np.maximum(n,p); sn=semi&(n>=1e-2*big); sp=semi&(p>=1e-2*big)
    mid=np.zeros(shape,np.int32) if mat is None else np.asarray(mat).reshape(shape)
    out=[]; cnt=(nx,ny,nz)
    for q,axn in enumerate("xyz"):
        c=np.asarray(lines[q],float); m=len(c)
        if m<3: continue
        ax=2-q; h=np.diff(c); hm=h[:-1]; hp=h[1:]
        bs=[1,1,1]; bs[ax]=m-2; hm=hm.reshape(bs); hp=hp.reshape(bs)
        tk=lambda F,a,b: np.take(F,np.arange(a,b),axis=ax)
        def dev(F):
            return np.abs(tk(F,1,m-1)-(hp*tk(F,0,m-2)+hm*tk(F,2,m))/(hm+hp))
        same=(tk(mid,0,m-2)==tk(mid,1,m-1))&(tk(mid,1,m-1)==tk(mid,2,m))
        def all3(M): return tk(M,0,m-2)&tk(M,1,m-1)&tk(M,2,m)&same
        e=np.where(all3(semi),dev(psi),0.)
        mn_=all3(sn); mp_=all3(sp)
        e=np.maximum(e,np.where(mn_,np.maximum(dev(phn),dev(Ec)),0.))
        e=np.maximum(e,np.where(mp_,np.maximum(dev(php),dev(Ev)),0.))
        oth=tuple(a for a in range(3) if a!=ax)
        en=e.max(axis=oth)/VT                       # interior nodes 1..m-2
        ei=np.zeros(m-1); ei[:-1]=np.maximum(ei[:-1],en); ei[1:]=np.maximum(ei[1:],en)
        cost=int(np.prod([cnt[k] for k in range(3) if k!=q]))
        for j in np.nonzero(ei>kappa)[0]:
            hn=h[j]*1e9
            if hn<2.*AMR_HMIN: continue
            ns=int(min(8,np.ceil(np.sqrt(ei[j]/kappa)),max(2,hn//AMR_HMIN)))
            pos=[(c[j]+(c[j+1]-c[j])*f/ns)*1e9 for f in range(1,ns)]
            out.append((float(ei[j]),axn,pos,cost*len(pos)))
    out.sort(key=lambda r:-r[0])
    return out

def amr_run(t,cons,flt=None,job=None,vapp=None,solver=(2000,1000,500,1e-8,1e-6,1.,1.),models=7,T=300.,
            graded=True,passes=3,max_nodes=None,kappa=1.,on_pass=None):
    """Solve at the applied voltages (the device set up from t), then refine
    the rectangular mesh where the solution is under-resolved (amr_marks) and
    solve again from the interpolated solution, up to `passes` times or until
    nothing is under-resolved or the node budget max_nodes (default: twice
    the starting mesh) is used.  t['amr'] collects the added lines (nm).
    Returns (ok, V_float, [(lines added, nodes, converged) per pass])."""
    vapp=list(vapp) if vapp is not None else [c.V for c in cons]
    ok,Vx=run_point(cons,flt,job,vapp)
    info=[]
    if t.get("mesh")=="tri" or _PRISM is not None: return ok,Vx,info
    lines=tuple(np.asarray(a,float) for a in make_grid(t,graded))
    N0=len(lines[0])*len(lines[1])*len(lines[2])
    cap=int(max_nodes) if max_nodes else 2*N0
    for ps in range(int(passes)):
        if (job is not None and job.stop) or not ok: break
        s=pull(); st=get_state()
        if st is None: break
        own=owner_grid(t["regs"],*lines)
        mats=np.array([MATS[r.mat] for r in t["regs"]]+[-1])[np.where(own<0,len(t["regs"]),own)]
        cand=amr_marks(lines,st,s,kappa,T,mats); sel=[]
        cnt=[len(lines[0]),len(lines[1]),len(lines[2])]            # lines per axis as they grow
        for eta,axn,pos,_ in cand:
            q="xyz".index(axn); trial=list(cnt); trial[q]+=len(pos)
            if trial[0]*trial[1]*trial[2]>cap: continue
            sel.append((axn,pos)); cnt=trial
        if not sel: break
        amr=t.get("amr") or {}; t["amr"]=amr
        for axn,pos in sel: amr.setdefault(axn,[]).extend(pos)
        if flt and Vx is not None:
            for c in flt: vapp[c]=Vx
        volt={cons[c].label:vapp[c] for c in range(len(cons))}
        new=setup_device(t,solver=solver,models=models,T=T,graded=graded,volt=volt)
        new=tuple(np.asarray(a,float) for a in new)
        set_state(transfer_state(st,lines,new)); lines=new
        ok,Vx=run_point(cons,flt,job,vapp)
        if not ok and not (job is not None and job.stop):
            # the interpolated start did not converge: the refined device from equilibrium
            setup_device(t,solver=solver,models=models,T=T,graded=graded,volt=volt)
            ok,Vx=run_point(cons,flt,job,vapp)
        info.append((sum(len(p) for _,p in sel),len(lines[0])*len(lines[1])*len(lines[2]),bool(ok)))
        if on_pass: on_pass(ps,info[-1])
    return ok,Vx,info

def run_point(cons,flt=None,job=None,vapp=None):
    """Solve at the applied voltages (continuing from the C state); with a
    floating node, solve it for zero current.  Returns (ok, V_float)."""
    nc=len(cons); vapp=list(vapp) if vapp is not None else [c.V for c in cons]
    flt=list(flt or [])
    for c in range(nc):
        if c not in flt: api_setV(c,vapp[c])
    if not flt: return bool(api_resolve()), None
    fixed=[vapp[c] for c in range(nc) if c not in flt]
    lo,hi=(min(fixed),max(fixed)) if fixed else (-1.,1.)
    Vx,fx,ok,ne,_=solve_floating(flt,vapp[flt[0]],lo,hi,job)
    return ok,Vx

def _shape_key(o):
    sh=getattr(o,"shape",None)
    return None if sh is None else repr(sh.to_dict())

def _mesh_desc(s):
    """'Nx×Ny×Nz nodes' or the prism mesh size of a pulled solution."""
    if s.get("mesh")=="tri":
        pm=s.get("prism")
        return (f"{s['nodes']:,} nodes (prisms {pm.N2:,} × {pm.NL})" if pm is not None else f"{s['nodes']:,} nodes")
    return f"{s['Nx']}×{s['Ny']}×{s['Nz']} nodes"

def device_signature(t,solver,models,T,graded):
    """Everything that requires a fresh setup_device (not the voltages)."""
    regs=[(r.mat,r.x0,r.y0,r.z0,r.x1,r.y1,r.z1,r.dtype,r.doping,_shape_key(r)) for r in t["regs"]]
    cons=[(c.face,c.i0p,c.i1p,c.j0p,c.j1p,c.k0p,c.k1p,c.bc,c.pm,c.tox,c.nox,repr(c.stack),_shape_key(c),
           getattr(c,"metal","")) for c in t["cons"]]
    shs=[(s.axis,s.pos,s.a0,s.a1,s.b0,s.b1,s.sigma) for s in t.get("sheets",[])]
    shs+=[tuple(sorted(vars(im).items())) for im in (t.get("implants") or [])]
    return repr((t["Lx"],t["Ly"],t["Lz"],t["Nx"],t["Ny"],t["Nz"],regs,cons,shs,
                 sorted(t.get("dense_x",[])),sorted(t.get("dense_y",[])),sorted(t.get("dense_z",[])),
                 repr(t.get("nodes")),repr(t.get("clear")),repr(t.get("refine")),tuple(solver),models,T,graded,
                 t.get("mesh","rect"),t.get("prism"),t.get("extrude"),
                 [d.key() for d in (t.get("defects") or [])],t.get("tau0"),caxis_of(t),
                 repr(sorted((k,sorted(v)) for k,v in (t.get("amr") or {}).items()))))

# ══════════════════════════════════════════════════════════════
#  GUI TOOLKIT: fonts, two-way scrolling pages, tooltips, help text
# ══════════════════════════════════════════════════════════════
import queue, json, copy, textwrap
import tkinter.font as tkfont
from matplotlib.ticker import FuncFormatter

VERSION="0.2.8"
# the settings file: SEMISIM_SETTINGS (a file path) wins - the tests use it;
# on Windows os.path.expanduser ignores HOME, so HOME cannot redirect it there
SETTINGS_FILE=os.environ.get("SEMISIM_SETTINGS") or os.path.join(os.path.expanduser("~"),".semisim3d.json")
# label-based buttons (FlatButton) and themed check boxes: macOS draws the
# classic Tk ones natively, without the app's colours; SEMISIM_FLAT_BUTTONS=1
# uses them elsewhere too (tests)
FLAT_BUTTONS=IS_MAC or os.environ.get("SEMISIM_FLAT_BUTTONS")=="1"
MOD="Cmd" if IS_MAC else "Ctrl"           # shortcut modifier shown in menus and help
def _aqua(w):
    """Is Tk drawing with macOS's native toolkit?  (SEMISIM_FAKE_AQUA=1 takes
    the macOS code paths elsewhere, for tests; the Mac-only Tk commands then
    fail quietly.)"""
    if os.environ.get("SEMISIM_FAKE_AQUA")=="1": return True
    try: return w.tk.call("tk","windowingsystem")=="aqua"
    except Exception: return False
def _x11(w):
    try: return w.tk.call("tk","windowingsystem")=="x11"
    except Exception: return False
ARROWS_2D=(4,120)          # Current tab: arrows across the in-plane map (min, max)
ARROWS_3D=(2,40)           # ... along x in the 3-D field (y: 3/4, z: 5/8 of it)
ARROWS_3D_MAX=4000         # total 3-D arrows (mplot3d redraws every arrow on each rotation step)
FLOWLINES=(4,60)           # Current tab: equal-current flowlines (min, max)
PARTICLES=(50,3000)        # ... animated particles
# nothing is drawn where |J| < this fraction of its maximum (arrows, flowlines, particles)
THR_CHOICES={"off":0.,"10 %":1e-1,"1 %":1e-2,"0.1 %":1e-3,"1e-4":1e-4,"1e-5":1e-5,"1e-6":1e-6,"1e-8":1e-8}
CUR_FIELDS=("current J","electron flow","hole flow")
ANIM_MS=40                 # animation frame interval (ms)
GIF_COLORS=128             # one palette of this many colours for all the frames of a GIF

def _lin_axis(F,c,g,axis):
    """Linear interpolation of the array F along `axis` (node coordinates c,
    increasing) at the points g.  Where a neighbour is NaN (no carriers: an
    oxide, a void) the nearer node's value is used."""
    c=np.asarray(c,float); g=np.asarray(g,float); n=len(c)
    if n<2: return np.take(F,np.zeros(len(g),int),axis=axis)
    i=np.clip(np.searchsorted(c,g)-1,0,n-2)
    d=c[i+1]-c[i]; t=np.clip((g-c[i])/np.where(d>0,d,1.),0.,1.)
    A=np.take(F,i,axis=axis); B=np.take(F,i+1,axis=axis)
    sh=[1]*F.ndim; sh[axis]=len(g); t=t.reshape(sh)
    with np.errstate(invalid="ignore"):
        out=(1.-t)*A+t*B
    bad=~np.isfinite(out)
    if bad.any(): out=np.where(bad,np.where(t>0.5,B,A),out)
    return out

def _first_family(root,cands,fallback):
    try: fams=set(tkfont.families(root))
    except Exception: fams=set()
    for c in cands:
        if c in fams: return c
    return fallback

class ScrollFrame(tk.Frame):
    """A page whose content (.inner) scrolls vertically AND horizontally.
    The inner frame is stretched to the viewport when it is smaller, so
    widgets packed with expand=True still fill the page."""
    def __init__(self,parent,bg,**kw):
        super().__init__(parent,bg=bg,**kw)
        self.canvas=tk.Canvas(self,bg=bg,highlightthickness=0,bd=0,
                              xscrollincrement=24,yscrollincrement=24)
        self.vsb=ttk.Scrollbar(self,orient="vertical",command=self.canvas.yview)
        self.hsb=ttk.Scrollbar(self,orient="horizontal",command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=self.vsb.set,xscrollcommand=self.hsb.set)
        self.canvas.grid(row=0,column=0,sticky="nsew")
        self.vsb.grid(row=0,column=1,sticky="ns"); self.hsb.grid(row=1,column=0,sticky="ew")
        self.rowconfigure(0,weight=1); self.columnconfigure(0,weight=1)
        self.inner=tk.Frame(self.canvas,bg=bg)
        self._win=self.canvas.create_window(0,0,window=self.inner,anchor="nw")
        self.inner.bind("<Configure>",self._sync); self.canvas.bind("<Configure>",self._sync)
        self.canvas.wheel_target=True
    def _sync(self,_=None):
        rw,rh=self.inner.winfo_reqwidth(),self.inner.winfo_reqheight()
        cw,ch=self.canvas.winfo_width(),self.canvas.winfo_height()
        W,H=max(rw,cw),max(rh,ch)
        self.canvas.itemconfigure(self._win,width=W,height=H)
        self.canvas.configure(scrollregion=(0,0,W,H))

class Tip:
    """Hover tooltip."""
    def __init__(self,w,text,font=None):
        self.w=w; self.text=text; self.tw=None; self.id=None; self.font=font
        w.bind("<Enter>",self._sched,add="+"); w.bind("<Leave>",self._hide,add="+")
        w.bind("<ButtonPress>",self._hide,add="+")
    def _sched(self,_=None):
        self._cancel(); self.id=self.w.after(650,self._show)
    def _cancel(self):
        if self.id:
            try: self.w.after_cancel(self.id)
            except Exception: pass
            self.id=None
    def _show(self):
        self.id=None
        try:
            x=self.w.winfo_rootx()+12; y=self.w.winfo_rooty()+self.w.winfo_height()+4
            self.tw=tk.Toplevel(self.w); self.tw.wm_overrideredirect(True)
            if IS_MAC:          # a help-style window that never takes the focus
                try: self.tw.tk.call("::tk::unsupported::MacWindowStyle","style",self.tw._w,"help","noActivates")
                except tk.TclError: pass
            self.tw.wm_geometry(f"+{x}+{y}")
            tk.Label(self.tw,text=self.text,bg=C["tipbg"],fg=C["tipfg"],relief="solid",bd=1,
                     justify="left",padx=7,pady=4,wraplength=420,font=self.font).pack()
        except Exception: self.tw=None
    def _hide(self,_=None):
        self._cancel()
        if self.tw is not None:
            try: self.tw.destroy()
            except Exception: pass
            self.tw=None

class FlatButton(tk.Label):
    """Push button that keeps its colours on every platform.  macOS draws
    tk.Button natively and ignores -background, so the white captions of
    the coloured buttons would sit on a white button.  A Label has the same
    -state, -activebackground and -disabledforeground options; this adds the
    -command, the hover highlight, invoke() and the space/enter keys."""
    def __init__(self,master=None,command=None,**kw):
        kw.pop("relief",None); kw.pop("overrelief",None)
        kw.setdefault("cursor","hand2"); kw.setdefault("takefocus",1)
        self._cmd=command
        super().__init__(master,relief="flat",**kw)
        self._hover=False
        self.bind("<Enter>",self._enter,add="+"); self.bind("<Leave>",self._leave,add="+")
        self.bind("<ButtonRelease-1>",self._release,add="+")
        for k in ("<space>","<Return>","<KP_Enter>"): self.bind(k,lambda e:self.invoke(),add="+")
    def _enter(self,_=None):
        self._hover=True
        if str(super().cget("state"))=="normal": super().configure(state="active")
    def _leave(self,_=None):
        self._hover=False
        if str(super().cget("state"))=="active": super().configure(state="normal")
    def _release(self,e):
        if 0<=e.x<self.winfo_width() and 0<=e.y<self.winfo_height(): self.invoke()
    def invoke(self):
        if str(super().cget("state"))!="disabled" and self._cmd: return self._cmd()
    def configure(self,cnf=None,**kw):
        if isinstance(cnf,dict): kw={**cnf,**kw}; cnf=None
        elif isinstance(cnf,str): return self._cmd if cnf=="command" else super().configure(cnf)
        if "command" in kw: self._cmd=kw.pop("command")
        kw.pop("relief",None); kw.pop("overrelief",None)
        if kw.get("state")=="normal" and self._hover: kw["state"]="active"
        return super().configure(**kw)
    config=configure
    def cget(self,key):
        if key=="command": return self._cmd
        v=super().cget(key)
        return "normal" if key=="state" and str(v)=="active" else v
    __getitem__=cget
    def __setitem__(self,key,val): self.configure(**{key:val})

def render_markup(txt,body):
    """Tiny markup -> Tk text tags:  '# ' heading, '## ' / '### ' subheading,
    '- ' bullet, '  - ' sub-bullet, '  ' (two spaces) preformatted line,
    `code` spans."""
    import re
    for line in body.strip("\n").split("\n"):
        if line.startswith("### "):
            txt.insert("end",line[4:]+"\n","h2"); continue
        if line.startswith("## "):
            txt.insert("end",line[3:]+"\n","h2"); continue
        if line.startswith("# "):
            txt.insert("end",line[2:]+"\n","h1"); continue
        tag=()
        if line.startswith("- "):
            txt.insert("end","  •  ","bullet"); line=line[2:]; tag=("bullet",)
        elif line.startswith("  - "):
            txt.insert("end","      ◦  ","bullet2"); line=line[4:]; tag=("bullet2",)
        elif line.startswith("  "):
            txt.insert("end",line+"\n","pre"); continue
        parts=re.split(r"(`[^`]+`)",line)
        for p in parts:
            if p.startswith("`") and p.endswith("`") and len(p)>1:
                txt.insert("end",p[1:-1],("code",)+tag)
            else:
                txt.insert("end",p,tag)
        txt.insert("end","\n",tag)

def help_topics():
    """[(title, markup)] - the user manual shown in Help (F1)."""
    cats="\n".join(
        f"## {cat}\n"+"\n".join(f"- `{n}` - {TEMPLATES[n]().get('desc','')}" for n in names)
        for cat,names in template_groups())
    return [
("Quick start", f"""
# Quick start
- Pick a device from the `Device ▾` menu in the toolbar (or `Devices` in the menu bar). The structure appears in the `Structure` tab.
- Press `▶ Run` (F5) to solve the device at the voltages listed in the editor's `Contacts` page.
- Press `↔ Sweep` (F6) to run the I-V sweep defined in the `Sweep` page. The curve builds up live in the `I-V` tab.
- Press `■ Stop` (Esc) at any time. The solver keeps the last converged bias point, so all plots stay valid.
- Open or close the editor panel with `☰` ({MOD}+E). With the panel closed the plots use the whole window.
- F11 makes the window fill the screen (and back). On WSL use F11 rather than the window's maximise button - WSLg mis-routes clicks in maximised windows (the maximise button is turned into F11 automatically).
- Every panel scrolls both ways. Use the scroll bars, the mouse wheel, or Shift + wheel for sideways scrolling.
- Text too small or too large? Use View → Text size, or {MOD} + / {MOD} − ({MOD} 0 resets). Plot labels scale too.

Typical workflow for a new design: load the closest template, change regions and contacts, press Run, inspect the Bands/Current/Field tabs, then sweep.
"""),
("Status and terms", f"""
# Status and terms
SemiSim 3D {VERSION} is an early public version - a test version: it is still being tested, so read its results with care.
- The physics is checked against textbook theory (`validate.py`, 344 checks), not yet against measurements of real devices. How the simulator works - the equations, the numerics, the checks - is explained with animations in `docs/PHYSICS.md`.
- Results can be wrong, and some effects are not modelled at all (see Limitations). Check anything important against measurements, the literature or an established simulator.
- The `RW:` templates are modelled on the device class and ratings of real parts, not on their real dies; currents are per simulated cell.
- macOS support, native Windows support (new in 0.2.5), the WSL2 full-screen workaround and the light theme (new in 0.2.6) are new and have been tried on few computers so far.
- The formats of saved device and results files may change between versions.
- Problems and suggestions: https://github.com/kotmariusz/Semiconductor_devices_simulator/issues - say what you did, attach the saved device (File → Save device) and the output of `python3 semibuild.py --check` (Windows: `py semibuild.py --check`, and the log file %LOCALAPPDATA%\\SemiSim3D\\semisim.log).
## Licence
SemiSim 3D is released under the MIT License (the LICENSE file in the SemiSim 3D folder): free to use, copy, change and share, for any purpose, as long as the copyright and licence notice stay with it. There is no warranty of any kind: whoever uses it is responsible for how they use its results.
Part numbers and company names in the `RW:` templates only identify the parts the templates are modelled on; they belong to their owners, who are not connected with this project. The ready-made Windows core (release zip) contains runtime libraries of the MinGW-w64 compiler under their own permissive licences: THIRD_PARTY_NOTICES.md in the SemiSim 3D folder.
## Sources
The models, the material and defect parameters, the device structures and the test references come from the literature listed under Sources (also `docs/SOURCES.md`).
"""),
("Window layout", """
# Window layout
## Toolbar
- `☰` shows or hides the editor panel (drawer). Drag the divider to resize it.
- `Device ▾` opens the template library by category. `Browse…` shows full descriptions.
- `▶ Run`, `↔ Sweep` and `■ Stop` control the solver. The progress bar shows the bias ramp (Run) or the sweep points (Sweep). The text beside it shows the continuation step, the Gummel iteration and the residual.
## Editor panel (drawer) pages
- `Device`: the template description, domain size, base mesh, mesh type (rectangular or triangular prisms), adaptive mesh refinement and mesh statistics.
- `Regions`: the material/doping blocks. Later rows override earlier ones where they overlap.
- `Contacts`: electrodes, their voltages, work functions, gate oxides and nets.
- `Defects`: voids, particles, contamination, radiation damage, interface traps, dislocations - placed by hand or scattered at random (see Defects).
- `Solver`: temperature, physical models, background SRH lifetime, iteration limits, tolerances and CPU threads.
- `Sweep`: the swept terminal, the voltage range, a floating (zero-current) terminal and the plotted current.
## Plot tabs
- `Structure`: 3-D view and a cross-section with the real mesh (lines, or the triangles of a prism mesh). Pick the plane XY/YZ/XZ and its position.
- `3D Slicer`: any solution quantity on three orthogonal planes.
- `Bands`: Ec, Ev and the quasi-Fermi levels along a line cut, plus n and p.
- `Current`: current density along a cut, recombination, the in-plane current field and a 3-D arrow field (arrow counts adjustable).
- `I-V`: the sweep result. For a transfer curve (floating output) it shows Vout(Vin), the gain and the supply current.
- `Field & Mobility`: electric field and carrier mobilities along a cut.
- `Results`: a table of every terminal (voltage, current, current density, resolution), extracted parameters and a run log.
Each plot has the matplotlib toolbar (zoom, pan, save) under it.
"""),
("Device templates", """
# Device templates
The library has textbook structures and `RW:` devices modelled on real commercial parts. RW devices use physically consistent dopings and thicknesses for their voltage class, not reverse-engineered dies. Currents are per simulated cell (a few µm wide, Lz deep). Real parts contain thousands of cells in parallel.

"""+cats+"""

## CMOS inverter
Two complementary MOSFETs share the gate net `Vin` and the drain net `Out`.
The default sweep is the voltage transfer curve. `Vin` goes from 0 to 2.5 V, and at every point `Out` is solved for zero current (an unloaded output).
The I-V tab reports:
- the switching threshold V_M, where Vout = Vin;
- the maximum gain;
- V_OH, V_OL, V_IL and V_IH, the points where the gain equals −1;
- the noise margins NM_L = V_IL − V_OL and NM_H = V_OH − V_IH;
- the short-circuit supply-current peak.
Both transistors have the same width, so V_M sits below VDD/2 (the PMOS is weaker).
## FinFET
A 10 nm fin wraps the gate on three sides. The three box electrodes form the net `Gate` and are swept as one terminal.
The gate dielectric is a real high-k stack, meshed node by node: 0.5 nm SiO2 interfacial layer + 2.5 nm HfO2 (EOT 0.94 nm).
The structure tab opens on the YZ cross-section through the gate, so the tri-gate and the stack are visible.
The I-V tab reports the subthreshold swing SS, V_th (linear extrapolation at maximum g_m minus V_DS/2, or √I_D extrapolation in saturation) and I_on/I_off; the semi-log panel also shows the gate tunnelling current.
## Gate dielectrics & tunnelling
- `Gate leakage: 1.2nm SiO2 NMOS` and `Gate leakage: HfO2 high-k NMOS` are the same transistor (EOT 1.2 nm) with two gate stacks. The sweep plots the gate current: about 1e2 A/cm² through 1.2 nm SiO2 at +1 V against about 1e-2 A/cm² through 0.5 nm SiO2 + 3.95 nm HfO2.
- `Fowler-Nordheim: 8nm SiO2 MOS`: gate current through a thick oxide at 4-10 V, where the barrier turns triangular.
"""),
("Regions, mesh and geometry", """
# Regions, mesh and geometry
Coordinates are in nm. x runs left to right. y is depth: y = 0 is the top surface, so the plots show y growing downwards. z is the third direction. Planar devices are thin in z (a 2-D cross-section).
## Regions
A region is a box of one material with one doping type and concentration (cm⁻³). Regions are applied in table order, and a later region overwrites an earlier one where they overlap. So start with a background block and carve wells, sources and drains on top. Use ▲/▼ to reorder.
Insulators (SiO2, Al2O3, HfO2, Si3N4) carry no carriers. They hold fixed potential gradients and shape gate fields; with gate tunnelling on, carriers can cross them into a gate electrode.
## Doping profiles (Regions page)
Graded doping - implants and diffusions - is added on top of the regions: a profile puts donors (n) or acceptors (p) into the semiconductor under a mask window on one face of the domain (y0 = the top surface), whatever the regions there are.
- `gauss` (an implant): N = peak·exp(−((d − Rp)/Lv)²) at depth d below the face - Rp the projected range, Lv the straggle (a driven-in implant: Lv = 2√(Dt)).
- `erfc` (a diffusion from a surface source): N = peak·erfc(d/Lv).
- Under a mask edge the profile spreads sideways: across a window [a, b] it is multiplied by ½[erf((s − a)/(r·Lv)) + erf((b − s)/(r·Lv))], the exact lateral diffusion through a slit. r ≈ 0.7-0.85 for diffused Si; r = 0 is a sharp edge (implants into SiC do not diffuse). A window edge on or beyond the domain boundary is no edge.
- The junction a profile makes with the regions (and the other profiles) is found along its normal and across its mask edges, and the graded mesh refines there. The Structure tab draws the junctions as dashed contours and the mask windows on their face; the 3D Slicer's net-doping map shows the result node by node.
- A DMOS channel: implant the p-body and the n+ source through the same mask edge (the gate poly edge, self-aligned); the channel is the difference of their lateral diffusions, and its doping falls from the source towards the drift region - see 'RW: Si MOSFET 55V (IRLZ44N), diffused' and its A/B twin with box doping.
- A device file with profiles is written as version 2; older versions of the program open it with a warning and without the profiles.
## Mesh
Nx, Ny and Nz are the base node counts. With `Graded mesh` on, nodes cluster at every junction and material interface, and the mesher adds:
- boundary layers (0.5 nm first cell) under oxide-gated faces and at insulator interfaces;
- two-sided layers at interface sheet charges (2DEGs);
- pinned nodes on both sides of every oxide face and buried electrode, so thin oxides keep their exact thickness.
The `Device` page shows the final node count and memory estimate (about 760 bytes per node). There is no fixed node limit. The limit is your RAM and your patience: 3-D devices with 10⁵–10⁶ nodes take minutes per bias point.
## Mesh types (Device page)
- `Rectangular`: the tensor mesh above - every x, y and z line runs through the whole device.
- `Triangular (prisms)`: the cross-section normal to the `Prism axis` is a Delaunay triangulation, extruded along the axis over the same 1-D grid the rectangular mesh uses on that axis. The control volumes are the Voronoi cells of the triangles, so the box method (Scharfetter-Gummel, the same physics) runs unchanged. `auto` picks the axis of the template's outlines, else the axis with the fewest base nodes (z for a 2-D cross-section).
  - Box geometry: near every interface, junction, gate and contact edge the triangular mesh uses the rectangular mesh's own nodes, so interfaces and inversion layers are resolved identically; the fine lines that the rectangular mesh drags through the whole device are dropped away from where they are needed (typically 10-50 % fewer nodes, same results within ~1 %).
  - Round and sloped geometry (regions or gates with an outline, see below): the outline is meshed as it is. A node pair straddles every interface (the face between the two nodes IS the interface), a boundary layer grows into the semiconductor, the metal surface of a wrapped gate carries its own row, and the layers of a gate stack line up along the normals, so tunnelling paths run straight through the stack. The rectangular mesh can only draw such a device as a staircase.
## Adaptive mesh refinement (Device page)
With `Refine the mesh to the solution on ▶ Run` ticked (rectangular mesh), every Run is followed by a check of the solution: at each node and along each axis, how far the electrostatic potential, the band edges the carriers move in (with band-gap narrowing and the quantum-confinement potential) and the quasi-Fermi potentials of the carriers that matter there bend away from the straight line through the two neighbours - a measure of how much detail falls inside one cell. Where that exceeds the threshold (in kT/q, 26 mV at 300 K), the mesh does not resolve the solution: an unresolved depletion edge, an inversion layer, current crowding at a junction. Those intervals are split - into √(deviation/threshold) parts, since the deviation falls with the square of the spacing - and the device is solved again, starting from the old solution interpolated onto the new mesh (if that does not converge, from equilibrium).
- `Passes`: how many check-and-refine rounds (default 3).
- `Max nodes ×`: the budget, as a multiple of the unrefined node count (default 2); the largest deviations are refined first.
- `Threshold`: lower = finer (default 1 kT/q).
- A uniform field (a depleted drift region), a resistor or a resolved junction needs no refinement and gets none.
- On a rectangular mesh a new line runs through the whole device, so the budget counts whole planes.
- The added lines stay for sweeps and later runs until `Clear refinement` or another template; they are saved with the device. Refine at the bias that matters most (the highest current, the region you study), then sweep.
- Quantities that hinge on something the mesh cannot fix are not improved: a model discontinuity (the quantum-confinement potential ends abruptly where a face gate ends), or a part of the device the indicator does not flag. When in doubt, compare with a run on a uniformly finer mesh.
## Outlines (shapes)
A region or a Box contact may carry an outline in the plane normal to one axis: a convex polygon with rounded corners, or a circle. The region is then its box cut to the outline (a gate electrode: its box minus the outline). Outlines come from the templates (`FinFET (tapered, rounded fin)`, `GAA nanowire FET (round)`) and are marked ◯ in the tables; editing the box keeps the outline. A gate stack is built as offsets of one outline (constant film thickness, corners rounded r + t), which is what lets the mesher align its layers.
"""),
("Contacts, gates and nets", """
# Contacts, gates and nets
## Faces and ranges
A contact sits on one of the six domain faces or is a `Box` (a buried electrode).
The i/j ranges are percentages of the face's two in-plane axes. The Contacts page shows which axes they are (for example `i→X j→Z` on the Y faces). A Box uses the percentages of X, Y and Z.
## Boundary conditions
- `Ohmic`: charge-neutral, equilibrium carrier densities at the applied voltage. It works over n and p regions at once, like a source contact that also shorts the body tap.
- `Schottky`: metal with work function φm (eV). The barrier is φm − χ for electrons.
- `Gate`: on a semiconductor face, an oxide of thickness tox (EOT, nm) with fixed charge Nox (q/cm²) is modelled as a boundary condition. On insulator nodes or as a Box, it is a metal electrode.
## Contact metal
`Metal` makes the contact out of a real metal or silicide: Al, Ti, Ag, Cr, W, Mo, Cu, Au, Pd, Ni, Pt, TiN, TaN, TiSi2, CoSi2, NiSi, PtSi, ErSi2, n+ or p+ poly-Si. The line under the field shows the Schottky barrier the metal forms on the semiconductor under the contact, and where the number comes from:
- measured: barrier heights on n-type Si, GaAs, 4H-SiC and GaN from the literature (Sze & Ng; the SiC/GaN contact literature), for example Al/n-Si 0.72 eV, Ti/n-Si 0.50, PtSi/n-Si 0.84, Ni/4H-SiC 1.5 eV;
- pinning model: any other pair, φBn = S(φm − χ) + (1 − S)φpin (Cowley-Sze; S = 0.27 and φpin = 0.80 eV on Si; S ≈ 0.07 on GaAs - strongly pinned; S ≈ 0.4 on SiC and GaN).
The hole barrier is Eg − φBn. On a semiconductor face, both `Ohmic` and `Schottky` contacts with a metal become physical metal contacts (Solver page, metal-contact physics): the metal's barrier sits at the interface, and electrons and holes cross it by thermionic emission over the image-force-lowered barrier and by tunnelling through it. The doping then decides what the contact does: on 1e20 cm⁻³ Si the barrier is ~3 nm thin and electrons tunnel straight through - an ohmic contact (ρc ≈ 1e-7..1e-6 Ω·cm²); on 1e16 it is a Schottky diode. A `Gate` with a metal takes the metal's work function as φm. A Box contact keeps an ideal ohmic contact (Ohmic) or the fixed barrier (Schottky). `(ideal / custom φm)` keeps the classic contacts: ideal ohmic, or a Schottky barrier from the φm you type. Real barriers vary by ±0.1 eV with surface cleaning and anneal: type φm to override.
- `Gate stack` (face gates): the layers between the semiconductor and the metal, semiconductor side first, in nm, e.g. `SiO2 0.5, HfO2 2.5`. The gate capacitance uses the stack's EOT (tox is then computed) and gate tunnelling sees every layer. Empty means one SiO2 layer of thickness tox. A Box gate needs no stack: tunnelling follows the meshed insulator regions between the semiconductor and the metal.
Common work functions: n+ poly 4.05–4.1 eV, p+ poly 5.1–5.2 eV, TiN 4.5–4.6 eV, Ni 5.1 eV.
## Nets
Contacts with the same `Net` name are wired together outside the simulated cell. They always carry the same voltage, they are swept together, and their currents add up in the plots. Editing the voltage of one member updates the whole net.
Examples: the NMOS and PMOS gates of an inverter (`Vin`), the three sides of a FinFET gate (`Gate`), and a source and substrate contact tied to ground.
## Sign convention
A terminal current is positive when current flows INTO the device through that terminal. The currents of all terminals add up to zero (Kirchhoff).
"""),
("Defects", """
# Defects
The `Defects` page puts defects into any device. A defect is a physical effect from the library (literature values, every number editable) placed in a shape.
## What a defect does
- Deep levels (traps): Shockley-Read-Hall recombination through the level - any energy, its own capture cross sections σn and σp, thermal velocities from the effective masses - and the charge the level holds. An acceptor is negative when it holds an electron, a donor positive when it is empty; the occupancy follows the local electron and hole densities (steady state) and enters Poisson's equation, so traps compensate doping, deplete regions and shift thresholds. A neutral level only recombines.
- Interface traps, D_it (cm⁻²eV⁻¹): a constant density across the gap at the semiconductor/insulator interfaces inside the shape and under face gates, as 24 levels - acceptor-like above midgap, donor-like below. They add C_it = q²D_it to the subthreshold swing and shift the threshold by the charge they hold.
- Fixed charge: at interfaces (q/cm², e.g. oxide charge from processing or radiation) or in a volume (q/cm³).
- Inclusions: the shape becomes another material - a void (ε = 1), SiO2 (an oxide precipitate) or a metal particle (ε → ∞, a floating equipotential) - with interface states on its surface. A metal particle's states (5e13 cm⁻² each side of the pinning level) pin the Fermi level at the metal's Schottky barrier on that semiconductor: it depletes its surroundings like a floating Schottky contact and recombines like one.
- Extended defects: dislocations (deep levels along a line, states per cm), stacking faults and grain boundaries (states per cm² of the plane, or a D_it band).
- Radiation damage: neutron fluence (three-level Perugia model, level densities = η × Φ) and total ionizing dose (oxide charge + D_it).
## Library
- Voids & inclusions: void, oxide precipitate (SiO2), metal/silicide particle (any metal of the Contacts page), Cu3Si precipitate (copper contamination), COP (crystal-originated void), micropipe (4H-SiC).
- Point defects & contamination: a custom deep trap, interstitial iron Fe_i, the FeB pair, gold and platinum (lifetime control).
- Radiation damage: neutron fluence (Perugia), ionizing dose.
- Interfaces: Si/SiO2 D_it, 4H-SiC/SiO2 (D_it + near-interface acceptor traps), oxide fixed charge, volume charge.
- Extended defects: dislocation (Si), threading dislocation (GaN), stacking fault (4H-SiC), grain boundary (poly-Si).
- SiC · GaN · GaAs: Z1/2 and EH6/7 (SiC lifetime killers), C_N and Fe_Ga (semi-insulating GaN buffers), EL2 (GaAs).
The description under the selection gives each value and its source. Measured capture cross sections scatter by up to 10x (much more for Pt), so treat them as starting points.
## Shapes and placement
- `sphere` (diameter), `box` (dx, dy, dz), `cylinder` (diameter, and length along its axis - 0 = through the device), `slab` (thickness along its normal axis and two widths - 0 = across the device), `everywhere` (the whole host material).
- Centre in nm; `centre` puts it in the middle of the device. `Host`: the semiconductor the defect lives in (`any` = every semiconductor). `Level`: type, energy (below Ec, above Ev or from midgap Ei) and σn/σp; editing it replaces the first level of the preset.
- Manual: fill the form, `+ Add`; select a row to load it, `✎ Update`. Later rows override earlier ones where inclusions overlap.
- Random: `Random scatter` places copies of the form's defect at random centres in a box - a number, or a density (per cm³ of the box; per cm² for lines through the device, e.g. a threading-dislocation density), a seed (the same seed gives the same layout) and a size spread. The copies form a group that `Remove group` deletes at once.
## Mesh and exactness
The number of states is exact on any mesh: deep levels in a shape smaller than the cells are spread over the nearest nodes, a dislocation over the nearest row of nodes, and interface states carry the true surface area of the shape (the cell faces around a meshed sphere add up to ~1.5x its area). An inclusion replaces whole control volumes, so the graded mesh is made denser through the first 40 inclusions, lines and planes (boxes get exact faces). An inclusion smaller than the cells around it would grow several times its size, so it acts through its surface states only; the Defects page says so after a run, together with inclusions meshed with a very different volume. Raise Nx/Ny/Nz (or add dense planes) to resolve them.
## Background lifetime
`Background SRH τ0` (Solver page) is the lifetime of the semiconductors' built-in midgap recombination: empty = material defaults (Si 10 µs), `1e-3` = float-zone-quality silicon, `none` = no background SRH at all - only the defects recombine. With the 10 µs default a weak defect can drown in the background.
## Seeing them
- `Structure`: defects cut by the section are filled, the others dotted (their projection on the plane); the 3-D view shows all of them; hovering names the defect under the cursor.
- Solution maps (3D Slicer, Current) outline the defects cut by the plane when `Regions` is on. Slicer quantities `trap density` (all deep levels, cm⁻³) and `trapped charge`.
- Defects are saved with the device (File → Save device).
## Templates
- `Defects: leaky p-n junction (particle, void, dislocation)`: a NiSi precipitate in the depletion region raises the reverse leakage and the low-bias recombination current by three orders of magnitude; the void and the dislocation add their own recombination.
- `Defects: NMOS after irradiation (oxide charge + D_it)`: the threshold shift and swing of a total-ionizing-dose damaged MOSFET.
## Validation (validate.py, section 15)
Compensation of n-Si by a deep acceptor against charge neutrality (exact); the forward current of a p+/n diode whose lifetime comes from a trap level against Shockley's long-base theory (within 0.7 %, also with no background SRH); the swing increase from D_it against kT/q ln10 C_it/C_ox (1 %) and the threshold shift from oxide charge against −qQ/C_ox (0.02 %) on the NMOS; a void defect against the same box as a region; a NiSi particle pinning the Fermi level at 0.65 eV; and the exact number of states of lines, spheres and void surfaces on both mesh types, resolved and below the mesh size.
"""),
("Running and sweeps", """
# Running and sweeps
## Run (F5)
Solves the device at the contact voltages. If only voltages changed since the last solve, the solver continues from the previous solution, which is much faster. Turn this off in the `Solver` page to always start from equilibrium.
The bias is ramped adaptively from the previous state. MOS gates are ramped first, then the other terminals, like a real measurement. If a step fails, the step shrinks. If it still fails, the last converged bias point is kept and the status says NOT CONVERGED.
## Sweep (F6)
- `Swept terminal`: a contact or a whole net.
- `Start / End / Points`: the voltage range.
- `Floating terminal (I = 0)`: optional. At every point this terminal is solved for zero current, like the output of a logic gate with no load. This gives transfer curves. Steep parts of the curve are refined automatically when `Adaptive refinement` is on.
- `Plot current of`: the terminal whose current appears in the linear panel. `auto` uses the swept terminal, or the terminal with the largest current if the swept one is an insulated gate.
- `BV knee`: a current density (A/cm²) for breakdown. With impact ionisation on (Solver page) the breakdown voltage is where the current reaches it - 0: where the current runs away. With impact ionisation off it only places a heuristic knee marker.
- With impact ionisation on, a sweep ends once two points in a row fail to converge (at and just past avalanche breakdown every point would fail, and each failed point costs the solver its whole step-halving search).
- `Capacitances (quasi-static C-V)`: at every point also the capacitances (2-4 extra solves per point; see 'MOSFET: R_DS(on), capacitances'). Not with a floating terminal.
## Power device (die values)
`Active area` (mm²) turns the simulated cell into a die in the parameter table: R_DS(on) and the capacitances are scaled by the active area over the cell footprint (the x-z face of the cell). `Series outside` (mΩ·cm²) adds what the mesh leaves out, per area - a substrate is ρ·t, 4H-SiC 20 mΩ·cm × 350 µm = 0.70 mΩ·cm², Si 2 mΩ·cm × 100 µm = 0.02 mΩ·cm², plus contact resistivity. `Package` (mΩ) adds bond wires and leads. 0 = per cell only. The values are saved with the device.
## Stop (Esc)
Stops within one Gummel iteration. A sweep keeps the points already solved, and the device keeps its last converged state.
## Extracted parameters
The I-V tab and the Results tab report what fits the sweep:
- diode ideality factor and J0 (forward exponential branch);
- subthreshold swing, V_th and I_on/I_off (gate sweeps);
- V_M, gain and noise margins (transfer curves);
- the Early voltage V_A = I/g_o − V of output curves (collector or drain swept and observed): a straight line through the flat part, drawn dotted;
- for a Gummel plot (base swept, collector observed): the current gain β = I_C/I_B and the quasi-static f_T against I_C (the BJT panel), f_T,max and where β halves;
- the avalanche breakdown voltage when impact ionisation is on (else a heuristic current knee);
- R_DS(on) of a MOSFET: from the slope of an output curve at V_DS → 0 (drain swept from 0 with the gate on), or V_DS/I_D of a transfer curve taken at a small V_DS (up to 2 V); per cell, specific (mΩ·cm² of the cell footprint) and for the die when an active area is set;
- C_iss, C_oss, C_rss at the start and end of a C-V sweep, the output charge Q_oss, energy E_oss and the effective output capacitances C_o(tr) and C_o(er) from 0 V; C(V) of a diode or MOS capacitor.
Pinned sweeps get the same parameters, listed below those of the last sweep; `Table…` puts them side by side with their differences.
## Comparing designs
- `Pin sweep` (I-V tab) keeps the last sweep as a reference: later sweeps of the same swept terminal are drawn over it, dashed in the pin's colour, on the linear, semi-log and BJT panels.
- `Pins…`: show or hide each pin (click 'Shown'), rename it (double-click), change its colour, show the fields of its last point in the solution tabs ('Show fields'), export all pins to CSV, remove them.
- `A/B compare…`: capture two designs and run the Sweep page's sweep on both. A design is the whole editor state - structure, mesh, contact voltages, physics models, temperature and an open (floating) terminal - captured with 'Capture the editor's device'; 'Load into the editor' brings it back. Templates of the 'BJT effects & breakdown' group have variant pairs: pick one under 'Variants', press '→ A', pick the other, '→ B', then '▶ Run A and B'. The two results become pins (A blue, B pink); the older pins are hidden.
- A design B can differ from A in anything: a doping, a finger layout, one physics switch (impact ionisation on/off), the temperature.
- `Table…` (I-V tab): a pane under the plots (drag the divider; ⇱ puts it in a window, ✕ closes it) with the parameters of the shown pins and the last sweep side by side - device, sweep, temperature, physics models ('default' = the Solver page's default switches, + and − what differs), then V_th (max-g_m and constant current), SS, g_m, I_on, I_off, diode n and J_0, V_A, BV, β,max, f_T,max, V_M, V_OH/V_OL, V_IL/V_IH, noise margins and the output current at the sweep end. Choose the `Reference` column: the others show their difference from it - voltages in mV or V, currents and frequencies as ratios (×), gain, f_T, V_A and BV also in per cent. `Show`: values, values and differences, or differences only; `Hidden pins too` adds hidden pins. `Copy` (tab-separated, for a spreadsheet) and `Export CSV…` (numbers in V, A, S, Hz). `*` = a value with a note in the I-V tab, e.g. still rising at the sweep end.
"""),
("Plots", """
# Plots
- `Structure`: choose the cross-section plane (XY, YZ, XZ) and slide its position. Mesh lines are the real nodes. Hover over the section to read the region, material and doping under the cursor (and the defect, if any). Defects cut by the plane are filled, the others dotted.
- Every cut control has an axis selector and two position sliders for the other two axes. The label shows the position in nm.
- `Bands`: Ec and Ev (solid), the quasi-Fermi levels Efn and Efp (dashed) and a combined Ef, weighted towards the majority carrier. The energy zero is the vacuum level at φ = 0, so absolute values depend on the gauge but differences are physical. The n and p overlay uses a log scale on the right axis.
- `3D Slicer`: pick a quantity and slide the plane. The three small maps are the XY, YZ and XZ planes through the slice point, drawn on the real (non-uniform) mesh.
- `Current`: the in-plane map shows |J| with direction arrows. Arrow length is log-scaled so weak and strong regions are both visible. The number boxes next to `2-D arrows` and `3-D arrows` set how many arrows are drawn: 2-D, the arrows across the map (4-120; the rows follow the map's shape); 3-D, the arrows along x (2-40; depth y gets 3/4 and z 5/8 of them, never more than the mesh lines along an axis, at most 4000 arrows). The current is interpolated between the mesh nodes, so the count is not limited by the mesh; denser arrows are drawn shorter and thinner.
- `Current` → `Show`: `current J` (the total, conventional current, from + to −), `electron flow` (where the electrons go: −J_n - in an n-channel MOSFET from the source through the channel to the drain) or `hole flow` (J_p). Line cut, map, arrows, flowlines and particles all follow it.
- `Current` → `Hide below`: nothing is drawn where the current density is below this fraction of its maximum (in the map's plane for the map, in the device for the 3-D arrows) - the leakage paths disappear and the main current path stands out. `log |J|` colours the map on a log scale (from the threshold up).
- `Current` → `Flowlines`: lines that each carry the same share of the in-plane current (contours of the stream function built from the finite-volume face currents: exact in a 2-D device). They crowd where the current is dense - a MOSFET channel, a JFET neck - and fan out where it spreads: in a VDMOS cell the electrons come out of the two channels, squeeze through the JFET region between the p-bodies and spread at about 45° into the drift region (a reversed funnel). The box sets their number. When current leaves the plane (a 3-D device, or a single carrier where it recombines) evenly spaced streamlines are drawn instead; the note in the corner says which.
- `Current` → `▶ Animate`: particles flow along the current of the in-plane map and, with `3-D` ticked, through the 3-D view - along the current of the whole device; drag to turn the view while it runs (untick `3-D arrows` to see the particles alone). They start where the current is, with a probability proportional to |J|; their speed grows with log |J| (|J| spans many decades - fast in the channel, slow where the current fans out). `Hide below` keeps them out of the leakage, `Particles` sets their number and `Speed` the pace. `GIF…` saves the animation - the map (with its labels and colour bar) and the 3-D view as it is turned - as an animated GIF.
- `Panels ▾` (every plot tab): hide panels to give the others the room - the Structure tab's 3-D view, cross-section and legend; the Slicer's 3-D view and its three planes; the band diagram and ribbon; the five Current panels; E-field and mobility; the linear, semi-log and BJT panels of the I-V tab.
- `Layers…` (Structure and Current tabs): click 'Shown' to hide or show a region, contact or the defects in the 3-D view. Select one or more parts (Ctrl/Shift for several) and move 'Opacity of the selected parts' to give them their own opacity - a see-through substrate under an opaque channel, say; 'Auto' hands them back to the sliders for all regions and all contacts ('See-through contacts' sets 0.15). 'Insulators in 3-D' draws the oxides too; 'Apply to the cross-section too' uses the same choices in the section.
- `Current` → `Map`: what lies under the arrows of the in-plane map - `|J|`, the device `structure` (region colours) or `|J| + structure`. `Structure in 3-D` draws the regions and contacts around the 3-D arrows; the defects of the solved device are drawn there too (counted in the title; `Layers…` → `Defects` hides them). `Opacity` sets how see-through that structure is; parts hidden in `Layers…` stay hidden and a part with its own opacity there keeps it.
- `Current` → `Contact`: pick a contact or net and the panel 'Current under a contact' shows the current density through it node by node - a profile across it (2-D sections) or a map over it (3-D devices) - with J max/mean and centre/edge. Emitter current crowding shows as a profile that rises towards the emitter edges.
- `I-V` BJT panel: β (left axis) and f_T (right axis, dotted; dash-dot for pins) against I_C for Gummel sweeps; the stars mark f_T,max.
- 3D Slicer `log10 G avalanche`: where impact ionisation makes electron-hole pairs (cm⁻³s⁻¹).
- Oxide and metal nodes carry no carriers. They are blank in carrier plots.
- Triangular (prism) mesh: line cuts and maps use the rectangular lines as a display grid (every prism node lies on it or is interpolated inside its triangle, from the same material). In the 3D Slicer the map of the cross-section normal to the prism axis is drawn on the triangulation itself, and the Structure tab's mesh overlay shows the triangles.
- Use the matplotlib toolbar under each plot to zoom and pan. File → Export plot saves the visible tab (PNG/PDF/SVG).
"""),
("MOSFET: R_DS(on), capacitances", """
# MOSFET: R_DS(on), capacitances
## R_DS(on)
- Sweep the drain from 0 V with the gate held on (Contacts page): the I-V tab gives R_DS(on) from the slope of the output curve at V_DS → 0 - per simulated cell (Ω), specific (mΩ·cm², times the cell footprint: the x-z face of the cell) and, with an active area on the Sweep page, for the die (with the series resistance and package outside the cell added). A gate sweep at a small V_DS gives V_DS/I_D at its highest gate voltage instead.
- Datasheets quote R_DS(on) at a drain current and a junction temperature: sweep at the Solver page's temperature (25 °C = 298 K, 150 °C = 423 K), pin each sweep and read the ratio in `Table…`.
- Analysis → `On-resistance by region…`: where the solution loses its power, P_i = ∫ (J_n·∇E_Fn + J_p·∇E_Fp) dV over each region, and its share R_i = P_i/I² - channel (in the p-body), JFET and drift region, substrate. Run the device at its on-state bias first. The total is compared with Σ V·I; the difference is the node-to-node discretisation of the gradients.
- Real dies add a substrate (part of it is often outside the mesh), contacts, metal and the package: `Series outside` and `Package` on the Sweep page.
## Capacitances
- Turn on `Capacitances (quasi-static C-V)` on the Sweep page. At every point each terminal is moved by a few mV and re-solved; the change of every terminal's charge gives C_ij = dQ_i/dV_j.
- A terminal's charge is Gauss's law around its part of the device: its contact nodes plus the semiconductor of the same majority carrier connected to it (an n-drift region belongs to the drain, a p-body tied to the source to the source); a gate's charge is the flux through its oxide. An inversion layer with no source of its own (a MOS capacitor) belongs to the bulk that feeds it.
- With a gate and a swept drain, the terminals are gate (all gate contacts), drain and source (everything else): C_iss = dQ_G/dV_G (input, drain shorted to source), C_oss = dQ_D/dV_D (output, gate shorted to source) and C_rss = −dQ_G/dV_D (= C_gd), the datasheet curves. Sweep the drain from 0 V with the gate at 0 V (off). Otherwise the swept terminal against all the others: C(V) of a diode or a MOS capacitor (the low-frequency curve - minority carriers follow).
- From 0 V the I-V tab also gives the output charge Q_oss = ∫ C_oss dV, the stored energy E_oss = ∫ V C_oss dV, and the effective capacitances C_o(tr) = Q_oss/V (same charging time) and C_o(er) = 2 E_oss/V² (same energy).
- Exact at low frequency in the off state, where no DC current joins two terminals: the result is reciprocal (C_gd = C_dg) and charge is conserved; the I-V tab reports both errors (round-off, ~1e-6). When a channel is on, its charge is split between source and drain where the two terminals' regions meet - an approximation; the I-V tab says at how many points.
- Analysis → `Capacitances at this bias…`: the full matrix between every pair of terminals (nets) at the present solution, and the datasheet set when there is a gate.
- Units: nF/cm² of the cell footprint, or pF for the die with an active area set (Sweep page).
- The gate charge Q_g of a switching event needs a transient solver; the quasi-static curves above give its static parts (Q_oss, and Q_gs, Q_gd from C_iss and C_rss).
## Gate oxide field
The Results tab title shows the largest field in the insulators (a gate oxide) and where it is - a design limit of SiC trench MOSFETs (about 3-4 MV/cm).
## Interface traps of SiC MOSFETs
Defects → 'Interface traps 4H-SiC/SiO2: band tail': acceptor states rising exponentially towards Ec (Potbhare et al.). They trap a large part of the channel electrons near threshold: V_th up, a stretched subthreshold swing, and a channel that improves as the temperature empties them. With the surface model on (Solver page: Lombardi; on in the SiC MOSFET templates) the trapped charge also scatters the channel electrons (Coulomb scattering): ~30 cm²/Vs at the peak with the templates' NO-annealed density (D_edge 1.5e13), less with the preset's 5.7e13 of older oxides.
"""),
("Physics and numerics", """
# Physics and numerics
## Equations
Drift-diffusion: Poisson's equation plus electron and hole continuity with Scharfetter-Gummel fluxes, on a non-uniform 3-D box mesh (finite volumes).
## Models
- Heterojunctions (electron affinity rule).
- Fermi statistics are not used (Boltzmann).
- Klaassen band-gap narrowing.
- Doping-dependent mobility (Masetti in Si, Caughey-Thomas/Arora form elsewhere) with velocity saturation.
- 4H-SiC mobility anisotropy: along the c-axis electrons move 1/0.83 = 1.20× faster than across it, holes 1/1.15 = 0.87× (Burin et al. 2024). The material data are the across-c values; the c-axis is set on the Solver page (default y, the wafer normal of the vertical templates: their drift regions conduct along c, their MOS channels across it). The mobility maps show the across-c value.
- SRH with doping-dependent lifetimes, Auger and radiative recombination.
- Incomplete ionisation of dopants (Solver page, on by default; 4H-SiC): N_D⁺ = N_D Σ w/(1 + g_D n/N_c e^(ΔE/kT)) over the hexagonal and cubic nitrogen sites (70.9 and 123.7 meV, 1:1), N_A⁻ = N_A/(1 + g_A p/N_v e^(ΔE_A/kT)) for aluminium (225 meV), each level ΔE = ΔE0 − α N^(1/3) (α 3.4e-8, 4.7e-8 and 3.2e-8 eV·cm), g_D = 2, g_A = 4. At 300 K about 6 % of 1e18 cm⁻³ Al is ionised (25 % at 450 K) and 95 % of 1e16 N: p-type SiC is far less conductive than its doping, and more so the colder it is. Depletion ionises every dopant, so blocking fields do not change. The map 'ionised doping' (3D Slicer) shows N_D⁺ − N_A⁻; mobility, lifetimes and band-gap narrowing keep the chemical doping. Other materials stay fully ionised.
- Deep levels of defects: SRH through any level with its own capture cross sections, plus the charge it traps (see Defects).
- Oxide gates with fixed charge, interface sheet charges (GaN polarisation) and buried metal electrodes.
## Nanoscale MOS models (Solver page; MOS templates switch them on)
- Quantum confinement, MLDA (modified local-density approximation): at every semiconductor/insulator interface the density of states is cut by the factor 1 − exp(−(z/λ)²), λ = ħ/√(2 m kT), per valley: Si electrons in the Δ2 (m = 0.916, λ = 1.27 nm, 1/3 of the states) and Δ4 valleys (m = 0.19, λ = 2.79 nm, 2/3), holes heavy/light. The inversion layer moves ~1 nm off the oxide: V_th rises by 40-100 mV and the gate capacitance drops. The Bands tab draws Ec + Λn and Ev − Λp (the quantum potentials).
- Lombardi surface mobility (Si): 1/µ = 1/µ_bulk + D/µ_ac + D/µ_sr with the field normal to the current, D = exp(−d/10 nm). Reproduces the universal mobility curve (~400 cm²/Vs at 0.5 MV/cm, ~250 at 1 MV/cm for electrons).
- The same switch for 4H-SiC electrons (inversion channels at SiO2): surface phonons and roughness with the parameters of Uhnevionak (thesis, Erlangen 2015; the set of its 34 nm-oxide device) plus Coulomb scattering on the interface charge, 1/µ = 1/µ_bulk + D (1/µ_ac + 1/µ_sr + 1/µ_C), µ_C = µ1 (T/300) [1 + (n/(n_trans (N_C/N0)))^1.5] / ((N_C/N0)^0.5 f(E⊥)), f = 1 − exp(−(E⊥/2e5 V/cm)²), µ1 = 40 cm²/Vs, N0 = 1e11 cm⁻², n_trans from the body doping (2.8e16…1.55e18 cm⁻³ for N_A = 1e15…5e17). N_C, the interface charge per area, is what sits at the nearest SiC/oxide interface: the oxide charge of a face gate, fixed charge on the oxide nodes or at the surface, and the charge trapped in interface states (Defects page: 'Interface traps 4H-SiC/SiO2: band tail'), updated as they fill. Screened by the channel electrons, it fades at high gate drive. A long-channel NMOS with NO-annealed band-tail traps (D_edge 1.5e13) peaks at µ_FE ≈ 34 cm²/Vs and gives ~12 at 1 MV/cm (measured 30-40 and 10-20); with N_A = 5e17 its current rises with temperature above threshold. Holes keep their bulk mobility (no parameters).
- Gate tunnelling: Tsu-Esaki current with WKB transmission through the gate stack for electrons (conduction band) and holes (valence band), both directions (semiconductor → gate and gate → semiconductor). Direct tunnelling and Fowler-Nordheim are the same formula. Barriers from the electron affinities: SiO2 3.1 eV (tunnelling mass 0.42), HfO2 1.5 eV (0.18), Al2O3 2.7 eV (0.35), Si3N4 2.0 eV (0.5). The supply of an inversion or accumulation layer comes from its pressure on the interface, so the result does not depend on the mesh or on MLDA. The gate current appears in the Results table and the I-V semi-log panel; the 3D Slicer shows log10|J gate| at the interface nodes.
## Impact ionisation (Solver page; off by default, on in the avalanche templates)
- Electron-hole pairs are generated at G = (α_n|J_n| + α_p|J_p|)/q, with α = γ a exp(−(γ b/F)^m) (Chynoweth law), F the field along each carrier's current, and γ = tanh(ħω/2kT₀)/tanh(ħω/2kT) the optical-phonon temperature factor (ħω = 63 meV, T₀ = 300 K): breakdown voltages rise with temperature.
- Coefficients: Si van Overstraeten - de Man (holes: two field ranges, split at 4e5 V/cm); GaAs Bulman et al. (m = 1.6 / 1.75); 4H-SiC Hatakeyama et al. (along the c axis); GaN Ji et al. Germanium, InP and the alloys have none (no avalanche there).
- The generation is a source in both continuity equations (and in the balance of floating regions), updated every Gummel iteration.
- Near breakdown the multiplication grows without bound (M ~ 10-50) and the Gummel iteration, which solves the equations one after the other, stops converging; the I-V tab takes BV where 1/I, extrapolated from the last converged points, reaches zero. Past breakdown the current is held back only by the series resistance and the space charge of the avalanche carriers, and the solver may converge again on that high-current branch (a jump in the I-V curve).
- Checked in validate.py section 17: Si p+/n junctions break down where the ionisation integral of the simulated field reaches 1 (within 0.2 %, at 300 and 400 K), 3 % under Baliga's closed form.
## Quasi-static f_T (I-V tab, BJT panel)
- Every sweep point stores the electron and hole charge in the device. Along a Gummel sweep (V_CE held) f_T = g_m / (2π C_in), g_m = dI_C/dV_BE, C_in = dQ/dV_BE with Q the base's majority carrier (holes for an NPN): the charge-control estimate of where |h21| falls to 1. It contains the emitter and collector depletion charges and the stored minority charge (base, emitter, and the collector once the base pushes into it - the Kirk effect); it leaves out the non-quasi-static phase delay and every parasitic outside the simulated cell.
## Metal contacts (Solver page; on by default)
- Thermionic emission: at a Schottky contact or a contact with a metal, carriers are not pinned to their equilibrium densities; electrons and holes cross the interface with the Richardson velocity v = A**T²/(q·N_c,v) (A** = 112 A/cm²K² for n-Si, 32 for p-Si; per material) against the density in equilibrium with the metal. Drift-diffusion then carries them through the depletion region: together this is the thermionic-emission-diffusion theory of Crowell and Sze.
- Image-force lowering: the field at the interface lowers the barrier by Δφ = √(qF/4πε) (Schottky effect); the lowered barrier - flat up to the maximum x_m = Δφ/2F, −q/16πεx beyond - is part of the band the carriers move in, screened by the free carriers (Debye length) so that it acts in the depletion region only. Reverse currents therefore keep rising with voltage, as on real diodes.
- Tunnelling through the barrier (field and thermionic-field emission): Tsu-Esaki current with WKB transmission through the band along the contact normal (60 nm deep), injected where the carriers leave the barrier; it is what makes a metal on heavily doped silicon ohmic.
- Velocity saturation is tapered off for motion across the barrier region of a metal contact (carriers emitted over or tunnelling through it are hot); motion along the contact (a channel under a Schottky gate) keeps it.
- Off: Schottky contacts are the classic fixed-density barrier and Ohmic contacts with a metal stay ideal.
## Solver
- Newton-Poisson with multigrid-preconditioned CG.
- Continuity with BiCGSTAB and aggregation multigrid (on a prism mesh: strength-based pairwise aggregation of the mesh graph, aggregates of up to 8 nodes along the strongest couplings).
- Solver `auto` (Solver page, the default since v0.2.8): the three equations solved together by Newton's method on (ψ, n, p) wherever a direct solver fits the mesh: a quasi-1-D device (banded LU), a device that is the same along z - the 2-D templates, extruded along z: one layer's 2-D system is solved and its update applies to every layer (the check is made on the assembled equations) - and a small 3-D mesh (the whole mesh). The direct solver is the program's own: nested dissection of the grid and a multifrontal LU (George 1973; Duff & Reid 1983). Near the solution the iteration converges quadratically: the velocity-saturation mobility's dependence on the fields is in the Jacobian there; the other field-dependent terms (avalanche, tunnelling, the metal contacts) are re-evaluated every iteration. While an update shrinks fast the factorisation is reused. A step where Newton fails is retried shorter, and then by the Gummel loop. Large 3-D meshes and prism meshes always use the Gummel loop. On the 2-D power templates sweeps run 5-25x faster than with the Gummel loop, and transients ~15x; the Newton result is the more accurate one (its error falls quadratically, the Gummel loop stops on small updates of a linear iteration).
- `gummel`: a Gummel map on (ψ, φn, φp) accelerated by Anderson mixing (as up to v0.2.7); `newton`: Newton alone (a failure stops).
- A floating-region balance step for regions tied to no contact.
- Adaptive bias continuation: voltage steps grow while they converge easily and shrink when they fail; inside a ramp each step starts from the extrapolation of the last two.
- Sweep predictor: when a solve continues the previous bias change in the same direction (the next point of a sweep, or the secant steps of a floating terminal), it starts from the secant extrapolation of the states before and after the previous solve instead of from the old state - 20-30 % fewer Gummel iterations on typical sweeps, about half on the IGBT; the results are unchanged (to ~1e-5).
- Terminal currents are exact in the discrete Kirchhoff sense and come with a round-off resolution floor. Currents below the floor are shown hollow or omitted.
## Validation
`validate.py` compares the core with closed-form theory (section 15, defects: see Defects; section 16: adaptive mesh refinement against uniformly refined meshes, and the sweep predictor against plain continuation): built-in voltage, depletion width, Shockley diode current, SiC blocking field, heterojunction offsets, MOS threshold, MOSFET linear current, the BJT Gummel integral and more. Section 14 checks the metal contacts: Schottky diodes against Crowell-Sze thermionic-emission-diffusion theory with image-force lowering (forward and reverse, within 0.3 %), the specific contact resistivity of a 0.65 eV barrier on 1e18-2e20 cm⁻³ n-Si (7 decades) against an independent Tsu-Esaki calculation, and aluminium being ohmic on n+ and rectifying on n− silicon. Section 13 checks the triangular-prism mesh: with every rectangular node kept it reproduces the rectangular solution exactly, the thinned mesh agrees within 1 % on MOSFETs, a GaN HEMT and the FinFET, and a round MOS capacitor (Si wire in an oxide shell) matches the radial Poisson-Boltzmann solution within a few mV where a staircase mesh misses by 20-80 mV. Sections 11-12 check the tunnelling kernel against direct integration, gate leakage against textbook values (1.2 nm SiO2: 1e2-1e3 A/cm² at 1 V; ~5 decades per nm), the Fowler-Nordheim slope against measured Si/SiO2 data, the MLDA threshold shift and inversion-layer centroid against quantum-mechanical results, and Lombardi against the universal mobility curve.
"""),
("Limitations", """
# Limitations and troubleshooting
## Not modelled
- impact ionisation is a local-field model (no dead space, no energy relaxation): very short high-field regions (below ~100 nm) break down at too low a voltage; the voltage-driven contacts make snapback and second breakdown out of reach; the runaway shows only when the leakage it multiplies is above the current resolution (in tiny cells with long lifetimes shorten τ0 on the Solver page - it raises the leakage, not BV); no coefficients for Ge, InP and the alloys;
- band-to-band tunnelling: Zener behaviour and GIDL are absent; it also adds to avalanche breakdown above ~5e16 cm⁻³, and the silicon ionisation coefficients (van Overstraeten & de Man) are fitted for 1.75–6e5 V/cm only - an abrupt Si junction at 1e17 cm⁻³ breaks down at 14 V here against about 11 V measured;
- incomplete ionisation of dopants: 4H-SiC only (N, Al), with Boltzmann statistics and in steady state; no Mott transition, so heavily doped n+/p+ SiC stays partly ionised (the level depths fall with doping but not to a metal); p-GaN (Mg) and the other materials are fully ionised - p-GaN is far too conductive;
- Fermi-Dirac statistics: carriers follow Boltzmann statistics, so degenerate layers (n++/p++ contacts, GaAs above ~4e17 cm⁻³, HEMT channels) are approximate;
- negative differential mobility: GaAs and InP electrons saturate smoothly at v_sat (no transferred-electron velocity peak, no Gunn effect), so short GaAs/InP channels carry 2–3x too little current near the peak field;
- temperature dependence: silicon's saturation velocity follows Canali et al.; the other materials keep their 300 K v_sat, and the SiC/GaN Auger and ionisation coefficients have no temperature dependence;
- currents near avalanche: the multiplied current is converged to its resolution floor; below ~1e-16 A per cell it can still move by a few per cent between solves (the floor shown in the results says by how much);
- optical generation: solar cells show dark I-V only;
- quantisation beyond MLDA: no subband energies, and MLDA underestimates the dark space at very high fields; no quantum confinement in heterostructure 2DEGs;
- gate tunnelling: no image-force barrier lowering, no trap-assisted tunnelling, no valence-electron (EVB) tunnelling;
- thermionic emission at heterointerfaces;
- ballistic transport, strain and remote-phonon scattering in high-k stacks: nanoscale on-currents are drift-diffusion estimates;
- self-heating;
- small-signal AC: f_T is the quasi-static charge-control estimate, and the capacitances are quasi-static (low-frequency) values - no high-frequency MOS C-V with frozen inversion charge, no gate-charge curve; with a channel on, the split of its charge between source and drain is approximate;
- transients: one driven terminal (a source with a series R and L, or a current source), isothermal (no self-heating); a large 3-D mesh runs on the Gummel loop - minutes where a quasi-1-D or 2-D device takes seconds;
- SiC MOSFET channels: the surface model (Lombardi switch) is checked against measured field-effect mobilities of NO-annealed Si-face devices, not fitted to a process - roughness and the Coulomb parameters vary from oxide to oxide (the thesis's 25.5 nm set gives 3x the mobility); the Coulomb term needs the interface charge to be in the device (band-tail traps, oxide charge) and sees it at the nearest interface only; hole channels and other faces ((11-20) trench sidewalls conduct ~2x better) have no own parameters;
- anisotropic mobility: only the low-field mobility of 4H-SiC (velocity saturation and impact ionisation stay isotropic, GaN is isotropic), with the c-axis along x, y or z (no 4° off-cut);
- doping profiles are analytic (Gaussian or erfc through a rectangular mask window on a domain face, added to the regions): no process simulation - no segregation at oxides, no oxidation-enhanced or concentration-dependent diffusion, no channelling tails - and one face per profile;
- defects: traps are in steady state (no transient trapping, current collapse or hysteresis), without field-enhanced emission (Poole-Frenkel, trap-assisted tunnelling); a metal particle carries no current through itself (a particle spanning a junction does not short it), and dislocations are not conducting pipes;
- general 3-D (tetrahedral) meshes: the triangular mesh is a 2-D triangulation extruded along one axis, so an outline must be normal to the prism axis (others fall back to a staircase), and geometry along the axis stays blocky;
- gate tunnelling through a curved stack uses the planar WKB barrier along each normal path (the field is exact, the barrier shape ignores the film's curvature).
## If a solve does not converge
- Sweep in smaller steps, or approach high bias from a converged point.
- Refine the mesh where fields are high (increase Nx/Ny, keep `Graded mesh` on).
- Increase `Gummel its/step` in the Solver page.
- Try the other solver (Solver page: `gummel` where `auto` struggles, `auto` where the Gummel loop does): a step where Newton fails is already retried by the Gummel loop in `auto`.
- Very high injection (IGBT on-state far above rating) and floating high-voltage regions converge slowly. The status bar says so, and the last converged point is kept.
- IGBT forward blocking (gate off, collector positive) does not converge yet: the n- base floats between two junctions with almost no current (the open-base case) and both solvers stall below 1 V (the Gummel iteration, and Newton's nearly singular Jacobian there). Its on-state works, and so do the blocking sweeps of the VDMOS and the superjunction MOSFET; take an IGBT's blocking voltage from the same drift region in a diode or a MOSFET.
- Breakdown sweeps: use steps small against the breakdown voltage (a few per cent of it); a coarse step can stop the sweep at a numerical failure that the BV rule takes for the runaway.
## Performance
- Use all CPU cores (Solver page).
- 2-D cross-sections: Nz = 3–6 nodes. Keep a 2-D device the same along z (the templates are): `auto` then solves one z-layer by Newton's method - the fast path for sweeps and transients.
- The coupled Newton costs one sparse factorisation per iteration (about 30 ms for 4000 nodes in a layer, 0.1 s for 7000); the Gummel loop is cheaper per iteration and wins on some easy, small devices - the Solver page offers both.
- For interactive work keep 3-D meshes under about 200k nodes.
- The triangular mesh has fewer nodes but its multigrid is less effective than the rectangular one, so box geometry runs at a similar speed (faster on large power devices, slower on some others); use it where the geometry needs it.
"""),
("Files and export", """
# Files and export
- File → Save device / Open device: the full editor state (regions, contacts, nets, sheets, defects, mesh, solver and sweep settings) as JSON.
- File → Save results / Open results: the device together with its solution - so a long run (a fine mesh, a big comparison) is computed once and looked at later. The file (.npz) holds the device file, the solver state of every node (potential and both quasi-Fermi levels) with the contact voltages it solves, the last sweep and the pinned sweeps. Opening it rebuilds the mesh from the device and puts the solution back - every tab shows it, a Run continues from it, nothing is solved again (it takes seconds). The mesh must come out the same: results from a version whose mesher differs are refused with a message. Save results needs the solution the solver holds now, so it refuses after the device was edited (run again first). The file opens in Python too: numpy.load(path) (the arrays) - the description is the JSON in its 'results_json' entry. A light copy (the results that come with the program) has the curves and the grids' maps but no solver state: opening it solves that one state first.
- File → Export solution CSV: every node's x, y, z, φ, n, p, Ec, Ev, J and mobility.
- File → Export sweep CSV: the voltage, the floating-node voltage and the current and resolution floor of every terminal.
- File → Export plot: the visible tab as PNG, PDF or SVG.
- `validate.py`: physics regression battery (python3 validate.py; --templates also solves every template).
- `install.sh`: installs what is missing, builds the core and adds a launcher (Linux, WSL2, macOS).
- `install.bat` (double-click; runs `install_win.py`): the same on native Windows - a private Python environment in `.venv`, the core (ready-made from a release zip, or built with MinGW-w64 gcc), a self-test and Start-menu and Desktop shortcuts. No administrator rights.
- `semibuild.py`: builds the C core (python3 semibuild.py; --portable for any CPU of this kind; --cross CC -o semiconductor_core.dll builds a Windows core with a MinGW-w64 cross-compiler). main.py runs it by itself when the core is missing or out of date.
- `semimesh.py`: the triangular-prism mesher; `semidefects.py`: the defect library and its mapping onto a mesh. Both must sit next to main.py.
"""),
("Short-channel effects", f"""
# Short-channel effects: planar, FinFET and gate-all-around
Analysis → Short-channel effects (or Compare devices → Examples ▾) opens a 3×3 grid in the Compare devices window: rows are gate lengths ({", ".join(f"{L:g}" for L in SCE_L)} nm), columns the three ways to put a gate on silicon - a bulk planar FET (one gate on top), a tri-gate FinFET (an 8 nm fin, gate on three sides) and a gate-all-around nanowire (an 8 nm wire, gate on every side). The nine devices are the `SCE …` templates; they share the gate stack (0.5 nm SiO2 + 2.5 nm HfO2, EOT 0.94 nm), the abrupt n+ source/drain and V_DD = {SCE_VDD:g} V. ▶ Run missing solves each one gate-off at low and high V_D and sweeps its transfer curve at both (all nine take some minutes on two cores); every cell is saved as a results file in the grid's folder as soon as it is done, so the grid opens instantly next time. With `Fine mesh` the nine are solved on 2.5-3× the nodes into their own files (about four times as long).
The grid computed for this release, on both meshes, comes with the program and shows at once; your own results take the place of any cell you compute. `Open this cell in the main window` opens a device there (the files that come with the program are light copies: the cell's fields are solved first, seconds to minutes). On the fine mesh the verdicts are the same and SS changes by less than 0.5 %, DIBL by up to 6 % (planar 30 nm: 296 → 313 mV/V) - the grid is converged in its mesh.

## What the grid shows
Besides the views of every comparison - Maps (any quantity of the cut, at the V_D chosen on the grid's bar, one colour scale for all nine) and Curves (the transfer curves; `curves in one plot` puts the nine 0.7 V curves together, colour by architecture, line by length) - the grid has three views of its own:
- Depletion & potential: a vertical cut along the channel through its middle, gate off. Colour is the electron density, the white line the edge of the depletion regions, the thin lines equipotentials. Switch V_D between {SCE_VDL:g} and {SCE_VDD:g} V (or export the GIF): in a short planar device the drain's depletion region spreads under the gate and meets the source's below the surface, where the gate has least control - electrons leak there (punch-through).
- Barrier along the channel: the lowest conduction-band edge of every cross-section, i.e. the barrier along the leakiest path. A high V_D lowers it - drain-induced barrier lowering (DIBL); each panel prints by how much.
- Transfer curves: I_D(V_G) at both drain voltages with V_th (constant current 100 nA × W/L). The panel titles give the subthreshold swing SS and DIBL = (V_th,low − V_th,high)/ΔV_D; works = SS ≤ {SCE_SS_OK:g} mV/dec and DIBL ≤ {SCE_DIBL_OK:g} mV/V.

## Why the planar device fails first, then the FinFET
The source and drain are n+ regions whose potential reaches into the channel over a natural length λ. While the gate length L is many λ, the gate alone sets the barrier that keeps electrons in the source; once L is a few λ the drain's field reaches the source end of the channel, lowers the barrier and the gate loses control: V_th rolls off, DIBL grows, the subthreshold swing degrades and the off-current rises by decades.
- Planar bulk: the gate sits on one side of a doped body. The body must be doped heavily (1e18) just to keep the source's and drain's depletion regions apart, and its gate-controlled depletion depth (~35 nm) plays the role of the silicon thickness: λ ≈ √(ε_Si/ε_ox · EOT · W_dep) ≈ {sce_lambda("planar"):.0f} nm (the single-gate natural length of Yan, Ourmazd and Lee 1992 with W_dep for the film thickness - an estimate). Part of the depletion charge under the gate belongs to the source and drain junctions (charge sharing), and with a high V_D the drain's share grows until the two depletion regions meet. Fine at 100 nm, failing at 30 nm.
- FinFET: the 8 nm fin is fully depleted and held by the gate from both sidewalls (and the top) - a double gate with λ ≈ t_eff/π ≈ {sce_lambda("finfet"):.1f} nm, t_eff = t_Si + 2 (ε_Si/ε_ox) EOT. Fine at 30 nm; at 12 nm (L ≈ 3λ) the drain reaches the middle of the fin, the point furthest from the gates.
- Gate all around: the same 8 nm of silicon with the gate on every side: λ ≈ d_eff/4.81 ≈ {sce_lambda("gaa"):.1f} nm (Oh, Monroe, Hergenrother 2000) - a third less, and enough for 12 nm.
Yan, Ourmazd and Lee give L ≈ 5-10 λ as generally enough for reasonable subthreshold behaviour; the grid agrees: each column works down to about 4-7 λ and fails at about 3 λ.
The trend - more gate around a thinner body, shorter λ, shorter usable channels - is why the industry went from planar transistors to FinFETs (~22 nm node) and then to gate-all-around nanosheets.

Not modelled here: ballistic transport and source/drain tunnelling (important below ~10 nm), the subband quantisation of the wire beyond the MLDA density correction, and the halos, extensions and strain that real planar devices used to push their limit down; the on-currents are drift-diffusion estimates.
"""),
("Comparing devices", f"""
# Comparing devices: your own grid
Analysis → Compare devices opens a table of up to {CMP_MAX} × {CMP_MAX} devices that you fill yourself - the same kind of grid as the short-channel one, for any devices: doping variants of a power MOSFET, an IGBT next to VDMOS transistors, one structure in Si, 4H-SiC and GaN, the same device at several temperatures.
## Filling the table
- Every cell is a whole device: structure, mesh, physics models, temperature and its own sweep (the Sweep page). Set a device up in the main window (a template, your edits) together with its sweep, click a cell and press `Put the editor's device here`. For a blocking voltage: sweep the drain (collector, cathode) from 0 V to beyond the expected breakdown with the gate at 0 V, with impact ionisation on (Solver page).
- `Fill a row / column…` makes variants of the selected cell: the doping of a region (e.g. 1e15, 3e15, 1e16 for a drift region), the material of a region, of every region of one material (Si, 4H-SiC, GaN), the temperature, the sweep's end voltage (a wide-gap device needs a longer sweep), the carrier lifetime τ0 or - for a device whose Sweep page is in Transient mode - the source frequency. The first value replaces the selected cell, the next ones go to its right (or below it), and the column (row) headers take the values.
- `Same sweep for all` gives every cell the selected cell's sweep (cells without a terminal of that name keep their own).
- `Load into the editor` puts a cell's device back into the main window to change it; store it back with `Put the editor's device here`. Click a header to rename it; right-click (or double-click) a cell for its menu. `+` / `−` add or remove rows and columns. `Save` writes the comparison (title, headers, every cell's device) as a .json file.
## Running
▶ Run missing solves every cell without up-to-date results (a cell changed after its run counts as missing) and saves each as soon as it is done, in the folder next to the .json (`<name>_results`): the table opens instantly next time, and a run can be stopped and continued - a long comparison can run overnight. A cell is solved as the Sweep button would; with impact ionisation on, its sweep stops after two points in a row fail to converge (breakdown).
## What it shows
- Maps: a cut through each device - across its thinnest direction, i.e. the cross-section of a quasi-2-D device - at one point of its sweep: the slider goes from the first to the last converged point, GIF… animates it. The electric field |E| (MV/cm), the potential, the electron and hole densities, the net doping or the avalanche generation; white lines are the depletion edges (carriers below half the doping), dashed lines the junctions, thin lines equipotentials. With `same colour scale` every cell is drawn on one scale - the fair comparison (4H-SiC and GaN hold about ten times the field of silicon).
- I-V curves: each cell's observed current (density over its contact) along its sweep, with BV and V_th; `curves in one plot` overlays them.
- A cell in Transient mode (Sweep page) is run in the time domain: its maps are moments of the last period of the source (the slider), Curves shows I(t) over that period (t/T, so different frequencies line up), and the table has η (rectification), I_RM, t_rr and Q_rr (reverse recovery) - see Help → Transient.
- The table shows only the columns some cell fills: BV (avalanche breakdown, by the I-V tab's rules; "≈ … stall": the solver could not pass this voltage while the current was still below its resolution - in a wide-gap material at room temperature there are almost no carriers to multiply, so the avalanche shows only as this stall; refine the sweep there to confirm), the voltage reached and the current density there, R_on,sp of an output curve, V_th and SS of a transfer curve, the peak field in the semiconductor at the last converged point and the run time. CSV… saves it.
- `Open this cell in the main window` opens its results file (the last converged point): every tab of the main window shows that device.
## Examples
Examples ▾ holds four ready-made comparisons, computed for this release (their results come with the program): the same p+n diode in Si, 4H-SiC and GaN at two drift dopings (BV 53 / 931 / 1022 V at 1e16 cm⁻³); Si VDMOS cells with three drift dopings next to a superjunction MOSFET, blocking and conducting (BV 156 / 86 / 44 / 762 V, R_on,sp 70 / 2.9 / 0.76 / 17 mΩ·cm² - the trade-off of a plain drift region, broken by the superjunction); a Si PiN rectifier at 1 kHz, 100 kHz and 1 MHz with lifetimes of 100 ns, 1 µs and 10 µs (the frequency at which it stops rectifying - Help → Transient); and the short-channel grid (planar, FinFET, gate-all-around - Help → Short-channel effects). An example opens unsaved; Run asks where to save it first.
IGBT forward blocking does not converge yet (see Limitations), and the `RW: SiC MOSFET 900V` template, built for the on-state, punches through its thin p-body at about 75 V in blocking.
"""),
("Transient", """
# Transient: switching and frequency response in time
Sweep page → `Transient` (in place of `I-V sweep`) solves the device in time: one terminal (a contact or a net) follows a source, every other contact stays at its Contacts-page voltage. ⏱ Run transient (F6) puts the results in the Transient tab.
## The source and the circuit
- Waveforms: sine, square wave (duty, edge time), pulse (width, rise, fall; with frequency 0 a single pulse), step (a ramp over the rise time; 0 = a jump), triangle, constant, piecewise linear (t,V pairs).
- Circuit: a voltage source with a series R and L (R limits the forward current and sets di/dt at turn-off, L gives the inductive turn-off of a double-pulse test), a voltage source directly on the terminal, or a current source (the waveform in amperes).
- A load: a capacitor in series with the terminal (Load C), with a resistor across it (R across C, 0 = none) - a rectifier's smoothing capacitor and its load. It starts discharged, so the first cycles charge it; the Transient tab draws its voltage.
- With Power device → Active area set, the simulated cell is scaled to the die: currents, R, L, C and the load resistor are die values.
- Run length: periods of a periodic source, or an end time - or Stabilized cycles (below). Accuracy: the local error allowed per step (1e-3; 1e-4 for precise waveforms).
## Stabilized cycles
A circuit switched on needs a few cycles - or many - before each cycle repeats the one before: a capacitor charges, the stored charge builds up. With a periodic source, `Stabilized cycles` runs cycle after cycle until that start-up is over, then records the chosen number of stabilized cycles (Record): the numbers, the time slider and the maps come from those. A cycle counts as repeated when the state at its end - every contact's current and charge, the terminal and load voltages, the charge stored in the device - differs from the state at its start by less than the tolerance (each relative to its peak, or swing, over the cycle), and so does the distance to the periodic state estimated from how fast those changes shrink (a slow approach with small steps is not mistaken for the end). The cycle ends are exact solution points, so the comparison is free of the step pattern in between. At most `At most` cycles: the summary says NOT stable if they run out.
A load capacitor's charge-up can take hundreds of periods (it discharges into its load with R·C). When its voltage at the cycle ends approaches its limit geometrically (three changes, one ratio), the search jumps it to the limit (Aitken's extrapolation) and the following cycles verify the jump - the ▼ marks on the load curve. What comes before the shaded stabilized cycles is then the search, not the physical start-up: switch the option off and run the periods to watch that. `only the stabilized cycles` (Transient tab) hides the search. Keep the tolerance at or above the accuracy (1e-3 with 1e-3): two cycles never repeat closer than the step control's own noise. Checked in validate.py (section 26): an R + C ∥ R load on a resistor reaches the exact phasor solution, and the search and plain cycling end in the same periodic state.
## How it is solved
The drift-diffusion equations with the time derivatives of both carrier densities and the displacement current at the contacts, implicit in time: backward Euler for the first steps and after every corner of the source, then second-order BDF with variable steps. The local truncation error of each step (Milne's estimate from the predictor) sets the next one; steps land on the corners of the source. The run starts from the DC state at the source's value at t = 0 (with a series R or L, the circuit's own DC point). The time levels are solved by a coupled Newton method on the potential and both densities with the circuit in the same system wherever a direct solver fits the mesh (Solver page: `auto`) - a quasi-1-D device (the PiN templates, any 1-D stack) in seconds, a 2-D device (one that is the same along z) in about a minute; a large 3-D mesh, a prism mesh or the solver `gummel` by the Gummel loop - many minutes.
## What it shows
- The Transient tab: the source and terminal voltages, the current into the driven terminal, the charge stored in the device and the carriers along it at the slider's moment. The time slider puts any stored moment into every other tab (Show in all tabs): watch the plasma being extracted in Bands or the 3D Slicer. GIF… animates the run; File → Save results keeps it.
- The numbers: for a current that reverses, the reverse recovery - I_RM (the peak reverse current), t_rr (IEC 60747-2: from the zero crossing to where the line through 90 % and 25 % of I_RM meets zero), Q_rr (the reverse charge until the current is back within 10 % of I_RM) and the softness t_b/t_a; for a periodic source, over the last period, the rectification η = (Q_forward − Q_reverse)/(Q_forward + Q_reverse) and the mean power dissipated; with a load capacitor its mean voltage V_load, the ripple (peak to peak) and the power into the load resistor; with stabilized cycles, after how many cycles the run was stable.
## Why a rectifier stops rectifying at high frequency
While a PiN diode conducts, its lightly doped middle fills with electrons and holes - a plasma of about lifetime × current. When the voltage reverses, the junction cannot block until that charge is gone: it flows back as reverse current (and recombines). With a half period long against the lifetime this is a short spike at each turn-off; once the half period comes near the lifetime, the diode conducts backwards for much of every reverse half-wave and η falls towards 0. Compare devices → Examples ▾ → `PiN rectifier: frequency × lifetime` shows it: at 1 kHz all three lifetimes rectify, at 1 MHz η drops to about 0.8 (τ = 100 ns), 0.3 (1 µs) and 0.1 (10 µs). Fast-recovery diodes shorten the lifetime (platinum, gold, electron irradiation) at the cost of a higher forward voltage; Schottky diodes store no minority charge.
For an abrupt switch-off from I_F to a reverse current I_R, Kingston (1954) gives the storage time from erf √(t_s/τ) = I_F/(I_F + I_R); the solver reproduces it within a few per cent for a long-base diode (validate.py, section 26).
## Templates
`Transient: Si PiN rectifier vs frequency` (a 600 V, 10 mm² PiN diode on a ±100 V sine through 10 Ω), `Transient: Si PiN reverse recovery (t_rr)` (10 A forward, then the source ramps to −300 V: about −50 A/µs) and `Transient: Si PiN half-wave rectifier with capacitor` (the same diode on a ±100 V, 100 kHz sine through 5 Ω into 5 µF ∥ 200 Ω, stabilized cycles: about 79 V with 0.9 V of ripple after ~15 cycles, where plain cycling needs ~85; each turn-off's Q_rr is drawn back out of the capacitor). `semiagent.py transient` runs the same from the command line (`--C`, `--Rload`, `--stabilize`).
Not modelled: self-heating (the run is isothermal), a circuit beyond one source with a series R and L and a load capacitor (with its resistor), more than one driven terminal.
"""),
("Agent toolkit", """
# Agent toolkit: design, check, run and judge devices from the command line
`semiagent.py` (next to main.py) is a set of tools for an AI assistant - or for you - that does without the window what the editor, Run and Sweep do, and checks the physics before and after. Every command takes `--json` (for an agent) and opens a terminal in the program's folder:
- `python3 semiagent.py templates --search avalanche` - the template library; `show "NMOS"` - what a device is made of.
- `families`, then e.g. `new pn --Na 1e17 --Nd 1e16 --bias 0.5 -o pn.json` - a complete device from a few numbers: `pn`, `pin` (also from a target breakdown voltage: `--bv 600`), `schottky`, `moscap`, `nmos`, `pmos` (from a target V_th), `npn`, `pnp`, `resistor`. Each file carries a description with its design numbers, shown in the Device page when you open it.
- `derive "PN Diode" --set "regs[n-Si cathode].doping=2e17" --bias "Anode=0.4" -o pn2.json` - any template or file with a few edits (`regs[*].mat=4H-SiC` changes every semiconductor region).
- `check DEVICE` - the physics before a run (also Analysis → Check the device's physics…): the depletion of every junction at the voltages the bias and the sweep apply, punch-through and reach-through, the avalanche breakdown voltage (ionisation integral with the solver's own coefficients) against those voltages and the impact-ionisation switch, MOS threshold, oxide field and natural length, metal contacts that would rectify, floating regions, the mesh across each junction, the sweep's range and steps.
- `run DEVICE` - the bias point and the sweep, saved as a results file (File → Open results), a CSV, a plot and the extracted numbers; `assess RUN_FOLDER` - those numbers against theory for that very device (Shockley J₀, ideality, BV, subthreshold swing, V_th, mobility, C_ox, the unipolar R_on-BV limit) and typical values of real devices.
- `diagnose DEVICE` - why it does not converge: one remedy at a time (smaller steps, gates first, one model off, a finer mesh, a shorter lifetime) until one works.
- `grid DEVICE --vary "regs[1].doping=1e15,1e16,1e17" --run` - a comparison grid for Analysis → Compare devices, solved in the background (overnight).
- `transient DEVICE` - the time-domain run of the device's Transient settings (Sweep page), or of a source given on the command line (`--shape sine --freq 1e6 --R 10`, `--tau 1e-7` for the lifetime): the results file with the time slider, the waveforms as CSV, a plot and the numbers (I_RM, t_rr, Q_rr, softness; η and the power of a periodic source). `assess` judges them: Q_rr against the plasma stored at the zero crossing, I_RM against di/dt·t_a, Kingston's storage time for an abrupt switch, the half period against the lifetime, typical t_rr of diode classes.
- `waveform DEVICE --terminal Anode --shape sine --amplitude 0.7 --freq 50` - the quasi-static response, I(t) = I_DC(V(t)) + dQ/dt, with the frequency up to which that picture holds (a quick sketch; `transient` is the real thing).
The checks are estimates from closed-form theory (the depletion approximation, the 1-D ionisation integral, long-channel MOS formulas) computed with the same material parameters as the core - a guide for setting up a run and reading its results, not a replacement for either. `tests/test_agent.py` checks the toolkit against the core. For Claude, the repository has an agent (`.claude/agents/semisim-device-engineer.md`) and a skill (`.claude/skills/semisim-device-design`); see docs/AGENT.md.
"""),
("Themes and plot colours", """
# Themes and plot colours
- Options → Theme: Dark (the default) or Light. The switch happens at once - every open window, all plots and the plot toolbars take the new colours - and is kept for the next start (the settings file `.semisim3d.json` in your home folder).
- Options → Plot colours…: the colour map of every kind of map (potential, carrier densities, band edges, quasi-Fermi levels, current, mobility, doping and charge, avalanche and tunnelling, traps, recombination, the Current tab, the comparison grid's field and the grids' carrier maps; any matplotlib map name can be typed), the palette of the curves (I-V, pins, the comparison overlay: SemiSim bright, colour-blind safe (Okabe-Ito), Tableau 10, Classic (matplotlib) or your own - click a colour to change it, add or remove colours), the band-edge colours, the short-channel grid's two V_D curves and the colour of every material (n-type / p-type) in the structure views.
- Every change is drawn at once and kept. The theme sets the defaults (the light theme uses darker curves and band edges); your choices override them in both themes. `Reset all to the theme's colours` goes back to the defaults.
"""),
("Keyboard shortcuts", "# Keyboard shortcuts\n"+"\n".join(
    f"  {k.replace('{MOD}',MOD):<14}{v}" for k,v in [
        ("F1","Help"),
        ("F5","Run (solve at the contact voltages)"),
        ("F6","Sweep"),
        ("Esc","Stop the running solve or sweep"),
        ("F11","Fill the screen / restore the window size"),
        ("{MOD}+E","Show / hide the editor panel"),
        ("{MOD}+O","Open device (JSON)"),
        ("{MOD}+S","Save device (JSON)"),
        ("{MOD} +/-/0","Text size larger / smaller / reset"),
        ("{MOD}+Q","Quit"),
        ("Mouse wheel","Scroll the panel under the pointer"),
        ("Shift+wheel","Scroll sideways"),
    ]+([("Cmd+R","Run (Mac keyboards need fn for F5)"),("Cmd+.","Stop")] if IS_MAC else []))+"\n"),
("Sources", _sources_text()),
]

def _sources_text():
    """docs/SOURCES.md - the literature and software SemiSim 3D is built on."""
    p=os.path.join(os.path.dirname(os.path.abspath(__file__)),"docs","SOURCES.md")
    try:
        with open(p,encoding="utf-8") as f: return f.read()
    except Exception:
        return ("# Sources\nThe list of sources is in docs/SOURCES.md in the SemiSim 3D folder "
                "(and on the project's GitHub page).")

def _clip_poly(P,u0,u1,v0,v1):
    """Polygon P (n,2) clipped to the box [u0,u1] x [v0,v1] (Sutherland-Hodgman)."""
    for axis,val,ge in ((0,u0,True),(0,u1,False),(1,v0,True),(1,v1,False)):
        if len(P)==0: break
        out=[]; n=len(P)
        for i in range(n):
            a,b=P[i],P[(i+1)%n]
            ia=a[axis]>=val if ge else a[axis]<=val; ib=b[axis]>=val if ge else b[axis]<=val
            if ia: out.append(a)
            if ia!=ib: out.append(a+(val-a[axis])/(b[axis]-a[axis])*(b-a))
        P=np.array(out) if out else np.zeros((0,2))
    return P

def _section_polys(sh,box,H,Vv,N,pos):
    """Pieces of (box ∩ outline) - or (box minus outline) for a hole - cut by
    the section plane N = pos, as [(polygon (n,2) in plane coords, holes)]."""
    ax=sh.axis; u,v=[a for a in "xyz" if a!=ax]
    (u0,u1),(v0,v1)=box[u],box[v]
    if N==ax:                                         # section normal to the outline axis
        pl=sh.polyline(2e-3)
        inner=_clip_poly(pl,u0,u1,v0,v1)
        rect=np.array([(u0,v0),(u1,v0),(u1,v1),(u0,v1)])
        tohv=lambda Q:np.c_[Q[:,0] if H==u else Q[:,1], Q[:,1] if Vv==v else Q[:,0]]
        if sh.hole: return [(tohv(rect),[tohv(inner)] if len(inner)>2 else [])]
        return [(tohv(inner),[])] if len(inner)>2 else []
    # the plane contains the outline axis: the outline cut by the line N = pos
    ci=0 if N==u else 1
    pl=sh.polyline(2e-3); c=pl[:,ci]-pos; c2=np.roll(c,-1); q=pl[:,1-ci]; q2=np.roll(q,-1)
    hit=(c*c2<=0)&(c!=c2)
    xs=q[hit]+c[hit]/(c[hit]-c2[hit])*(q2[hit]-q[hit])
    wlo,whi=(box[v] if ci==0 else box[u])
    ivs=[]
    if len(xs)>=2:
        a,b=max(xs.min(),wlo),min(xs.max(),whi)
        ivs=[(wlo,a),(b,whi)] if sh.hole else ([(a,b)] if b>a else [])
    elif sh.hole: ivs=[(wlo,whi)]
    wax=v if ci==0 else u
    out=[]
    for a,b in ivs:
        if b<=a: continue
        (h0,h1)=box[H] if H!=wax else (a,b); (g0,g1)=box[Vv] if Vv!=wax else (a,b)
        out.append((np.array([(h0,g0),(h1,g0),(h1,g1),(h0,g1)]),[]))
    return out

def defect_section(d, H, Vv, N, pos, L3, tol=1e-6):
    """How a defect shows in the section plane N = pos (axes names H, Vv, N):
    (cut, kind, geom) - kind 'circle' geom (h, v, r) or 'rect' (h0, v0, h1, v1);
    cut: the plane cuts the defect (else geom is its projection on the plane).
    None: no outline (everywhere, or a slab parallel to the plane missing it)."""
    if d.shape=="everywhere": return None
    ih,iv,inn="xyz".index(H),"xyz".index(Vv),"xyz".index(N)
    lo,hi=d.extent(L3); c=np.array([d.x,d.y,d.z],float); r=0.5*d.a
    dn=pos-c[inn]
    if d.shape=="sphere":
        cut=abs(dn)<=r+tol
        return cut,"circle",(c[ih],c[iv],float(np.sqrt(max(r*r-dn*dn,0.))) if cut else r)
    if d.shape=="box":
        return lo[inn]-tol<=pos<=hi[inn]+tol,"rect",(lo[ih],lo[iv],hi[ih],hi[iv])
    ax="xyz".index(d.axis)
    if d.shape=="cylinder":
        if ax==inn:
            return lo[inn]-tol<=pos<=hi[inn]+tol,"circle",(c[ih],c[iv],r)
        cut=abs(dn)<=r+tol; w=float(np.sqrt(max(r*r-dn*dn,0.))) if cut else r
        if ax==ih: return cut,"rect",(lo[ih],c[iv]-w,hi[ih],c[iv]+w)
        return cut,"rect",(c[ih]-w,lo[iv],c[ih]+w,hi[iv])
    if ax==inn:                                          # slab parallel to the plane
        return (True,"rect",(lo[ih],lo[iv],hi[ih],hi[iv])) if abs(dn)<=r+tol else None
    cut=lo[inn]-tol<=pos<=hi[inn]+tol
    if ax==ih: return cut,"rect",(c[ih]-r,lo[iv],c[ih]+r,hi[iv])
    return cut,"rect",(lo[ih],c[iv]-r,hi[ih],c[iv]+r)

def _poly_patch(pg,**kw):
    """PathPatch of a polygon with holes: pg = (outer (n,2), [inner, ...])."""
    from matplotlib.path import Path
    from matplotlib.patches import PathPatch
    outer,holes=pg
    verts=[outer,*[h[::-1] for h in holes]]
    codes=[]
    for vv in verts: codes+= [Path.MOVETO]+[Path.LINETO]*(len(vv)-1)
    return PathPatch(Path(np.concatenate(verts),codes),**kw)

def _prism_faces(sh,box,caps=True,nmax=64):
    """3-D faces (plot coordinates x, z, -y) of an outline extruded over its box."""
    ax=sh.axis; u,v=[a for a in "xyz" if a!=ax]
    pl=_clip_poly(sh.polyline(2e-3),box[u][0],box[u][1],box[v][0],box[v][1])
    if len(pl)<3: return []
    if len(pl)>nmax: pl=pl[np.linspace(0,len(pl)-1,nmax).astype(int)]
    a0,a1=box[ax]
    def P(a,q):
        d={ax:a,u:q[0],v:q[1]}; return (d["x"],d["z"],-d["y"])
    faces=[[P(a0,pl[i]),P(a0,pl[(i+1)%len(pl)]),P(a1,pl[(i+1)%len(pl)]),P(a1,pl[i])] for i in range(len(pl))]
    if caps: faces+=[[P(a0,q) for q in pl],[P(a1,q) for q in pl]]
    return faces

def con_extent(c,Lx,Ly,Lz):
    """Physical extent (nm) of a contact: {axis: (lo, hi)}; lo == hi on a face."""
    L={"x":Lx,"y":Ly,"z":Lz}
    if c.face==6:
        return {"x":(c.i0p*Lx,c.i1p*Lx),"y":(c.j0p*Ly,c.j1p*Ly),"z":(c.k0p*Lz,c.k1p*Lz)}
    n="xyz"[c.face//2]; v=0. if c.face%2==0 else L[n]
    a1,a2={"x":("y","z"),"y":("x","z"),"z":("x","y")}[n]
    return {n:(v,v),a1:(c.i0p*L[a1],c.i1p*L[a1]),a2:(c.j0p*L[a2],c.j1p*L[a2])}

def _ram_bytes():
    """Available physical memory (bytes); a large number if unknown."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"): return int(line.split()[1])*1024
    except Exception: pass
    try:
        if sys.platform.startswith("win"):
            class MS(ctypes.Structure):
                _fields_=[("dwLength",ctypes.c_ulong),("dwMemoryLoad",ctypes.c_ulong),
                          ("ullTotalPhys",ctypes.c_ulonglong),("ullAvailPhys",ctypes.c_ulonglong),
                          ("ullTotalPageFile",ctypes.c_ulonglong),("ullAvailPageFile",ctypes.c_ulonglong),
                          ("ullTotalVirtual",ctypes.c_ulonglong),("ullAvailVirtual",ctypes.c_ulonglong),
                          ("ullAvailExtendedVirtual",ctypes.c_ulonglong)]
            m=MS(); m.dwLength=ctypes.sizeof(MS)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)): return int(m.ullAvailPhys)
    except Exception: pass
    if IS_MAC:
        # free + inactive + speculative + purgeable pages (what macOS hands out
        # without swapping); macOS also compresses memory, so never less than
        # half of the RAM
        try: half=os.sysconf("SC_PAGE_SIZE")*os.sysconf("SC_PHYS_PAGES")//2
        except Exception: half=0
        try:
            out=subprocess.run(["vm_stat"],capture_output=True,text=True,timeout=5).stdout
            import re
            ps=int(re.search(r"page size of (\d+)",out).group(1)); tot=0
            for key in ("Pages free","Pages inactive","Pages speculative","Pages purgeable"):
                m=re.search(key+r":\s+(\d+)",out)
                if m: tot+=int(m.group(1))
            if tot>0 or half>0: return max(tot*ps,half)
        except Exception: pass
        if half>0: return half
    return 1<<62

def _map3(x,y,z):
    """Device (x, y=depth, z) -> 3-D plot axes (x, z, -y): top surface up."""
    return x,z,-np.asarray(y) if not np.isscalar(y) else -y

def _depth_axis(ax3):
    ax3.zaxis.set_major_formatter(FuncFormatter(lambda v,p:f"{(-v)+0.:g}"))


# ══════════════════════════════════════════════════════════════
#  APPLICATION
# ══════════════════════════════════════════════════════════════
class App(tk.Tk):
    TEXT_SCALES=[0.8,0.9,1.0,1.15,1.3,1.5,1.75]
    _TABS=[("Structure","td"),("3D Slicer","ts"),("Bands","tb"),("Current","tc"),
           ("I-V","ti"),("Transient","tt"),("Field & Mobility","tf"),("Results","tr")]

    def __init__(self):
        super().__init__()
        self.cfg=self._load_settings()
        apply_theme(self.cfg.get("theme","Dark"))                 # palette before any widget takes a colour
        apply_plot_colors(self.cfg.get("plot_colors") or {}); self._pin_palette()
        self.title(f"SemiSim 3D {VERSION} — drift-diffusion device simulator")
        self.configure(bg=C["bg"])
        try:                                    # window / taskbar / Dock icon
            ic=os.path.join(os.path.dirname(os.path.abspath(__file__)),"docs","icon.png")
            if os.path.isfile(ic): self._icon=tk.PhotoImage(file=ic); self.iconphoto(True,self._icon)
        except Exception: pass
        sw,sh=self.winfo_screenwidth(),self.winfo_screenheight()
        W=min(1680,max(800,sw-40)); H=min(1020,max(560,sh-90))
        geo=self.cfg.get("geometry")
        try:                                   # a saved window must fit this screen
            import re
            g=re.match(r"(\d+)x(\d+)\+(-?\d+)\+(-?\d+)",geo or "")
            gw,gh,gx,gy=map(int,g.groups())
            if gw>sw or gh>sh or gx<-50 or gy<-50 or gx>sw-150 or gy>sh-150: geo=None
        except Exception: geo=None
        self.geometry(geo if geo else f"{W}x{H}+{max(0,(sw-W)//2)}+{max(0,(sh-H)//4)}")
        self.minsize(760,500)
        # ── state ──
        self.regs:list[Reg]=[]; self.cons:list[Con]=[]; self.sheets:list[Sheet]=[]; self.implants:list[Implant]=[]
        self.sol=None; self.ivd=None; self.busy=False; self.job=None
        self.tname=""; self.tmeta={}; self.tdesc=""        # tdesc: a device file's own description ('desc')
        self.dense_x=[]; self.dense_y=[]; self.dense_z=[]
        self._c_sig=None; self._c_ok=False; self._grid=None; self._mesh_cache=(None,None)
        self._q=queue.Queue(); self._live=[]; self._live_last=0.; self._poll_id=None
        self._helpwin=None; self._browser=None; self._gmap={}
        # domain / mesh
        self.Lx=tk.DoubleVar(value=400.); self.Ly=tk.DoubleVar(value=200.); self.Lz=tk.DoubleVar(value=200.)
        self.Nx=tk.IntVar(value=36); self.Ny=tk.IntVar(value=20); self.Nz=tk.IntVar(value=20)
        self.use_graded=tk.BooleanVar(value=True)
        self.mesh_type=tk.StringVar(value="rect")     # "rect" tensor mesh | "tri" triangular prisms
        self.prism_ax=tk.StringVar(value="auto")      # prism (extrusion) axis of the triangular mesh
        self._prism_cache=(None,None)
        # adaptive mesh refinement (rectangular mesh): settings and the added lines (nm)
        self.amr_on=tk.BooleanVar(value=False); self.amr_passes=tk.IntVar(value=3)
        self.amr_budget=tk.DoubleVar(value=2.); self.amr_kappa=tk.DoubleVar(value=1.)
        self.amr_nodes={}
        # solver (meanings: CG its / BiCGSTAB its / Gummel its per bias step /
        # Gummel tolerance (V) / relative terminal-current tolerance)
        self.T=tk.DoubleVar(value=300.); self.max_p=tk.IntVar(value=2000)
        self.max_c=tk.IntVar(value=1000); self.max_g=tk.IntVar(value=500)
        self.tol_p=tk.DoubleVar(value=1e-8); self.tol_c=tk.DoubleVar(value=1e-6)
        self.dc_method=tk.StringVar(value="auto")     # steady-state solver (DC_METHODS)
        self.m_bgn=tk.BooleanVar(value=True); self.m_tau=tk.BooleanVar(value=True)
        self.m_vsat=tk.BooleanVar(value=True); self.reuse_sol=tk.BooleanVar(value=True)
        # nanoscale MOS physics (set by each template, see its "models" key)
        self.m_qc=tk.BooleanVar(value=False); self.m_lb=tk.BooleanVar(value=False)
        self.m_tun=tk.BooleanVar(value=False)
        # metal contacts: thermionic emission (+ image force), barrier tunnelling
        self.m_te=tk.BooleanVar(value=True); self.m_sbt=tk.BooleanVar(value=True)
        self.m_ii=tk.BooleanVar(value=False)          # impact ionisation (avalanche)
        self.m_inc=tk.BooleanVar(value=True)          # incomplete ionisation (4H-SiC N, Al)
        self.tau0=tk.StringVar(value="")              # background SRH lifetime (s); "" = material defaults
        self.caxis=tk.StringVar(value="y")            # c-axis of hexagonal crystals (4H-SiC mobility)
        try: ncpu=len(os.sched_getaffinity(0))
        except Exception: ncpu=os.cpu_count() or 1
        self.ncpu=ncpu; self.threads=tk.IntVar(value=int(os.environ.get("OMP_NUM_THREADS",ncpu)))
        # sweep
        self.ivS=tk.DoubleVar(value=-0.5); self.ivE=tk.DoubleVar(value=0.8); self.ivN=tk.IntVar(value=27)
        self.iv_tgt=tk.StringVar(); self.iv_flt=tk.StringVar(value="(none)"); self.iv_out=tk.StringVar(value="auto")
        self.bv_thr=tk.DoubleVar(value=0.); self.iv_refine=tk.BooleanVar(value=True)
        self.iv_live=tk.BooleanVar(value=True)
        self.iv_cap=tk.BooleanVar(value=False)        # quasi-static C-V at every sweep point
        # power device: active area (mm2, 0 = none) and the series resistances
        # outside the simulated cell (mOhm cm2: substrate, contacts; mOhm: package)
        self.pw_area=tk.DoubleVar(value=0.); self.pw_rsp=tk.DoubleVar(value=0.); self.pw_rpkg=tk.DoubleVar(value=0.)
        # time domain (Sweep page, Transient): source, circuit, duration, accuracy
        self.run_mode=tk.StringVar(value="sweep")     # sweep | transient (what F6 runs)
        self.tr_tgt=tk.StringVar(); self.tr_kind=tk.StringVar(value=dict(TR_WAVES)["sine"])
        self.tr_v0=tk.DoubleVar(value=-10.); self.tr_v1=tk.DoubleVar(value=10.); self.tr_f=tk.DoubleVar(value=1e5)
        self.tr_duty=tk.DoubleVar(value=50.); self.tr_rise=tk.DoubleVar(value=0.); self.tr_fall=tk.DoubleVar(value=0.)
        self.tr_delay=tk.DoubleVar(value=0.); self.tr_width=tk.DoubleVar(value=0.); self.tr_pts=tk.StringVar(value="")
        self.tr_circ=tk.StringVar(value=dict(TR_CIRCUITS)["RL"]); self.tr_R=tk.DoubleVar(value=1.); self.tr_L=tk.DoubleVar(value=0.)
        self.tr_periods=tk.DoubleVar(value=3.); self.tr_tend=tk.DoubleVar(value=0.); self.tr_rtol=tk.DoubleVar(value=1e-3)
        self.tr_C=tk.DoubleVar(value=0.); self.tr_Rp=tk.DoubleVar(value=0.)      # load capacitor in series, R across it
        self.tr_ss=tk.BooleanVar(value=False); self.tr_ss_tol=tk.DoubleVar(value=1e-3)   # stabilized cycles
        self.tr_ss_max=tk.IntVar(value=100); self.tr_ss_out=tk.IntVar(value=1)
        self.tr_onlyss=tk.BooleanVar(value=False)       # Transient tab: only the stabilized cycles
        self.trd=None                                  # the last transient (run_transient_dev dict + display state)
        # structure view
        self.sec_plane=tk.StringVar(value="XY"); self.sec_pos=tk.DoubleVar(value=0.)
        self.sec_mesh=tk.BooleanVar(value=True); self.sec_3d=tk.BooleanVar(value=True)
        # slicer
        self.sl_axis=tk.StringVar(value="Z"); self.sl_qty=tk.StringVar(value="log10(n)")
        self.sl_pos=tk.IntVar(value=0)
        self._sl_after_id=self._bd_after_id=self._cur_after_id=self._fi_after_id=None
        self._sec_after_id=None
        # band / current / field cuts
        self.bd_axis=tk.StringVar(value="X"); self.bd_p1=tk.IntVar(value=0); self.bd_p2=tk.IntVar(value=0)
        self.show_ef=tk.BooleanVar(value=True); self.show_efnp=tk.BooleanVar(value=True)
        self.show_carriers=tk.BooleanVar(value=True)
        self.show_regions=tk.BooleanVar(value=True)   # region overlay on solution plots
        self.show_labels=tk.BooleanVar(value=True)    # ... with region names where they fit
        self.cur_axis=tk.StringVar(value="X"); self.cur_p1=tk.IntVar(value=0); self.cur_p2=tk.IntVar(value=0)
        self.cur_show_arrows2d=tk.BooleanVar(value=True); self.cur_show_arrows3d=tk.BooleanVar(value=True)
        # arrow density: arrows across the in-plane map / along x in the 3-D field
        def _ci(v,d,lo,hi):
            try: return max(lo,min(hi,int(v)))
            except Exception: return d
        self.cur_n2d=tk.IntVar(value=_ci(self.cfg.get("arrows2d"),22,*ARROWS_2D))
        self.cur_n3d=tk.IntVar(value=_ci(self.cfg.get("arrows3d"),8,*ARROWS_3D))
        # current-flow pictures: which current, the threshold below which
        # nothing is drawn, equal-current flowlines, log colours, animation
        self.cur_field=tk.StringVar(value="current J")    # current J / electron flow / hole flow
        thr=self.cfg.get("cur_thr"); self.cur_thr=tk.StringVar(value=thr if thr in THR_CHOICES else "off")
        self.cur_lines=tk.BooleanVar(value=bool(self.cfg.get("flowlines",False)))
        self.cur_nl=tk.IntVar(value=_ci(self.cfg.get("nlines"),16,*FLOWLINES))
        self.cur_log=tk.BooleanVar(value=bool(self.cfg.get("jlog",False)))
        self.cur_np=tk.IntVar(value=_ci(self.cfg.get("particles"),400,*PARTICLES))
        try: spd=max(0.2,min(4.,float(self.cfg.get("aspeed",1.))))
        except Exception: spd=1.
        self.cur_spd=tk.DoubleVar(value=spd)
        self.cur_anim3=tk.BooleanVar(value=bool(self.cfg.get("anim3d",True)))   # animate the 3-D view too
        self._anim3=None; self._anim3_art=None; self._anim3_ax=None; self._anim3_bg=None
        self._anim=None; self._anim_on=False; self._anim_art=None; self._anim_ax=None
        self._anim_bg=None; self._anim_t=None; self._anim_id=None; self._anim_box=None
        self.fi_axis=tk.StringVar(value="X"); self.fi_p1=tk.IntVar(value=0); self.fi_p2=tk.IntVar(value=0)
        self.fi_show_field=tk.BooleanVar(value=True); self.fi_show_mob=tk.BooleanVar(value=True)
        # which panels each plot tab shows (Panels ▾ menus); the Structure 3-D
        # view and the Field tab's E / µ switches are the same variables
        self.pv={"td":{"3d":self.sec_3d},"tf":{"E":self.fi_show_field,"mu":self.fi_show_mob}}
        # Structure tab layers (Layers… window): hidden parts (by object id),
        # opacities, insulators in 3-D, defects, apply to the cross-section too
        self.lay_hide=set(); self.lay_def=tk.BooleanVar(value=True); self.lay_ins3d=tk.BooleanVar(value=False)
        self.lay_ra=tk.DoubleVar(value=0.35); self.lay_ca=tk.DoubleVar(value=0.85); self.lay_sec=tk.BooleanVar(value=False)
        self.lay_alpha={}                                 # id(part) -> its own opacity (Layers… window)
        self.lay_sa=tk.DoubleVar(value=0.35)              # the opacity slider of the selected parts
        self._lay_top=None
        # Current tab: the structure under the current arrows
        self.cur_bg=tk.StringVar(value="|J|")             # in-plane map: |J| / structure / |J| + structure
        self.cur_st3=tk.BooleanVar(value=False)           # structure in the 3-D current field
        self.cur_sa=tk.DoubleVar(value=0.25)              # its opacity
        # current under a contact (Current tab), pinned sweeps, A/B designs
        self.cur_prof=tk.StringVar(value="(none)")
        self.pins=[]; self._pin_top=None; self._ab_top=None; self.ab={"A":None,"B":None}
        self._ptab_top=None; self.ptab_ref=tk.StringVar(value="")       # the parameter table (I-V tab ▸ Table…)
        self._ptab_host=None; self._ptab_tv=None                         # where it is shown: "dock" (under the plots) or "window"
        self.ptab_mode=tk.StringVar(value="Values and differences"); self.ptab_all=tk.BooleanVar(value=False)
        self.ab_keep=tk.BooleanVar(value=True)
        # region form
        self.rb_mat=tk.StringVar(value="Si"); self.rb_dt=tk.StringVar(value="p")
        self.rb_dp=tk.StringVar(value="1e16"); self.rb_lbl=tk.StringVar(value="")
        self.rb_x0=tk.DoubleVar(); self.rb_y0=tk.DoubleVar(); self.rb_z0=tk.DoubleVar()
        self.rb_x1=tk.DoubleVar(value=200.); self.rb_y1=tk.DoubleVar(value=200.); self.rb_z1=tk.DoubleVar(value=200.)
        # doping-profile (implant) form
        self.ib_dt=tk.StringVar(value="p"); self.ib_kind=tk.StringVar(value="gauss"); self.ib_face=tk.StringVar(value="y0")
        self.ib_peak=tk.StringVar(value="1e17"); self.ib_Lv=tk.StringVar(value="300"); self.ib_Rp=tk.StringVar(value="0")
        self.ib_lat=tk.StringVar(value="0.8"); self.ib_lbl=tk.StringVar(value="")
        self.ib_a0=tk.StringVar(value="0"); self.ib_a1=tk.StringVar(value="1e9")
        self.ib_b0=tk.StringVar(value="0"); self.ib_b1=tk.StringVar(value="1e9")
        # contact form
        self.cb_face=tk.StringVar(value="Y-Min"); self.cb_bc=tk.StringVar(value="Ohmic")
        self.cb_V=tk.DoubleVar(); self.cb_pm=tk.DoubleVar(value=4.05); self.cb_lbl=tk.StringVar()
        self.cb_net=tk.StringVar()
        self.cb_i0=tk.DoubleVar(value=0.); self.cb_i1=tk.DoubleVar(value=100.)
        self.cb_j0=tk.DoubleVar(value=0.); self.cb_j1=tk.DoubleVar(value=100.)
        self.cb_k0=tk.DoubleVar(value=0.); self.cb_k1=tk.DoubleVar(value=100.)
        self.cb_tox=tk.DoubleVar(value=10.); self.cb_nox=tk.DoubleVar(value=0.)
        self.cb_stack=tk.StringVar(value="")
        self.cb_metal=tk.StringVar(value=METAL_NONE)
        # defects (semidefects.py): the list, the defect form, random scatter
        self.defects=[]
        self.df_cat=tk.StringVar(value=SD.CATEGORIES[0]); self.df_kind=tk.StringVar(value="Void")
        self.df_shape=tk.StringVar(value="sphere"); self.df_axis=tk.StringVar(value="y")
        self.df_x=tk.StringVar(value="0"); self.df_y=tk.StringVar(value="0"); self.df_z=tk.StringVar(value="0")
        self.df_a=tk.StringVar(value="100"); self.df_b=tk.StringVar(value="0"); self.df_c=tk.StringVar(value="0")
        self.df_dens=tk.StringVar(value="0"); self.df_dit=tk.StringVar(value="0"); self.df_q=tk.StringVar(value="0")
        self.df_metal=tk.StringVar(value="NiSi"); self.df_host=tk.StringVar(value="(any)")
        self.df_lt=tk.StringVar(value="A"); self.df_lr=tk.StringVar(value="Ei"); self.df_lE=tk.StringVar(value="0")
        self.df_lsn=tk.StringVar(value="1e-15"); self.df_lsp=tk.StringVar(value="1e-15")
        self.df_lbl=tk.StringVar(value="")
        self.sc_mode=tk.StringVar(value="count"); self.sc_n=tk.StringVar(value="20")
        self.sc_seed=tk.StringVar(value="1"); self.sc_spread=tk.StringVar(value="0")
        self.sc_box=[tk.StringVar(value="0") for _ in range(6)]        # x0 x1 y0 y1 z0 z1 (nm)
        self.sc_grp=tk.StringVar(value="")
        # text size
        sc=self.cfg.get("text_scale",1.0)
        self.txt_scale=tk.DoubleVar(value=sc if sc in self.TEXT_SCALES else 1.0)
        # defaults for widgets that do not set their own colours (the
        # matplotlib toolbars pick light icons on a dark button background)
        self._option_defaults()
        self._win_init(); _mac_no_app_nap()
        self._fonts(); self._style(); self._build_ui(); self._bind_keys()
        self._apply_text_scale(redraw=False)
        self.protocol("WM_DELETE_WINDOW",self._quit)
        last=self.cfg.get("template")
        self._load(last if last in TEMPLATES else "PN Diode")
        if not self.cfg.get("drawer",True): self.after(50,self._toggle_drawer)
        if self.cfg.get("filled"): self.after(400,self._toggle_fill)    # it was closed full-size
        if IS_MAC:             # started from a terminal: come to the front
            self.lift(); self.attributes("-topmost",True)
            self.after(600,lambda:self.attributes("-topmost",False)); self.focus_force()

    # ─── settings file ─────────────────────────────────────────
    def _load_settings(self):
        try:
            with open(SETTINGS_FILE,encoding="utf-8") as f: d=json.load(f)
            return d if isinstance(d,dict) else {}
        except Exception: return {}
    def _save_settings(self):
        try:
            w=None
            if self._drawer_on:
                try: w=self.pw.sashpos(0)
                except Exception: w=None
            # a maximised, filled or full-screen window is saved as the size it returns to
            big=self._fill_on or self._zoomed() or self._fullscreen()
            geo=(self._normal_geo or self._restore_geo or self.geometry()) if big else self.geometry()
            d=dict(geometry=geo,text_scale=self.txt_scale.get(),
                   template=self.tname,drawer=self._drawer_on,drawer_w=w or self._drawer_w,
                   workarea=self._workarea,wsl_max_fix=bool(self.wsl_fix.get()),filled=bool(big),
                   arrows2d=self._arrow_n()[0],arrows3d=self._arrow_n()[1],
                   cur_thr=self.cur_thr.get(),flowlines=bool(self.cur_lines.get()),nlines=self._nlines(),
                   jlog=bool(self.cur_log.get()),particles=self._nparticles(),aspeed=float(self.cur_spd.get()),
                   anim3d=bool(self.cur_anim3.get()),theme=THEME_NOW[0],plot_colors=_jsonable(PLOT_USER))
            self._settings_put(**d)
        except Exception: pass
    def _settings_put(self,**kw):
        """Update keys of the settings file (the others are kept)."""
        try:
            st=self._load_settings(); st.update(kw)
            tmp=SETTINGS_FILE+".part"
            with open(tmp,"w",encoding="utf-8") as f: json.dump(st,f)
            os.replace(tmp,SETTINGS_FILE)
        except Exception: pass

    # ─── theme and plot colours (Options menu) ─────────────────
    PIN_DEFAULT=["#f472b6","#38bdf8","#facc15","#a78bfa","#fb923c","#4ade80","#f87171","#22d3ee"]
    def _pin_palette(self):
        """Colours of new pins: the classic set on the dark theme, else the curve palette."""
        cols=self.PIN_DEFAULT if (THEME_NOW[0]=="Dark" and not PLOT_USER.get("lines")) else TCOLS[1:]+TCOLS[:1]
        App.PIN_COLS[:]=list(cols)
    def _option_defaults(self):
        """Colours of widgets that set none themselves (the matplotlib toolbars
        pick light or dark icons for their button background)."""
        opts=[("*Label.background",C["deep"]),("*Label.foreground",C["dimtext"])]
        if not _aqua(self):
            # (macOS draws these natively in light colours: light icons would vanish)
            opts+=[("*Button.background",C["panel"]),("*Button.foreground",C["btnfg"]),
                   ("*Button.activeBackground",C["border"]),("*Checkbutton.background",C["panel"]),
                   ("*Checkbutton.foreground",C["btnfg"]),("*Checkbutton.selectColor",C["border"])]
        for k,v in opts: self.option_add(k,v,"widgetDefault")
    _COLOUR_OPTS=("background","foreground","activebackground","activeforeground","highlightbackground",
                  "highlightcolor","insertbackground","selectbackground","selectforeground","selectcolor",
                  "troughcolor","disabledforeground","disabledbackground","readonlybackground")
    def _recolour(self,w,mp):
        """Give widget w and everything inside it the new theme: every colour
        option holding an old theme colour gets the new one (mp: old -> new)."""
        for o in self._COLOUR_OPTS:
            try: v=str(w.cget(o)).lower()
            except Exception: continue
            if v in mp:
                try: w.configure(**{o:mp[v]})
                except Exception: pass
        if getattr(w,"_autofg",False):
            try: w.configure(fg=text_on(w.cget("bg")),activeforeground=text_on(w.cget("activebackground")))
            except Exception: pass
        if isinstance(w,tk.Text):
            try:
                for tag in w.tag_names():
                    for o in ("foreground","background"):
                        v=str(w.tag_cget(tag,o)).lower()
                        if v in mp: w.tag_configure(tag,**{o:mp[v]})
                tags=w.tag_names()
                if "code" in tags: w.tag_configure("code",foreground=C["code"])
                if "pre" in tags: w.tag_configure("pre",foreground=C["pre"])
                if "hit" in tags: w.tag_configure("hit",background=C["hitbg"],foreground=C["hitfg"])
            except Exception: pass
        elif isinstance(w,tk.Canvas):
            try:
                for it in w.find_all():
                    for o in ("fill","outline"):
                        try: v=str(w.itemcget(it,o)).lower()
                        except Exception: continue
                        if v in mp: w.itemconfigure(it,**{o:mp[v]})
            except Exception: pass
        elif isinstance(w,tk.Menu):
            try:
                end=w.index("end")
                for i in range(0 if end is None else end+1):
                    for o in ("background","foreground","activebackground","activeforeground","selectcolor"):
                        try: v=str(w.entrycget(i,o)).lower()
                        except Exception: continue
                        if v in mp: w.entryconfigure(i,**{o:mp[v]})
            except Exception: pass
        for ch in w.winfo_children(): self._recolour(ch,mp)
    def _set_theme(self,name):
        """Switch the theme now: the palette, the themed widgets, every open
        window's colours, the matplotlib toolbars' icons and all plots."""
        if name not in THEMES: return
        if hasattr(self,"theme_var"): self.theme_var.set(name)
        if name==THEME_NOW[0]: return
        old=apply_theme(name); self._pin_palette()
        mp={}
        for k in CHROME_KEYS:
            a=str(old.get(k,"")).lower()
            if a and a!=C[k].lower(): mp[a]=C[k]
        self._style(); self._option_defaults()
        for st in list(getattr(self,"_chk_styles",())):        # themed check buttons with their own text colour
            try:
                fg="#"+st.split(".")[0][1:]; fg=mp.get(fg.lower(),fg)
                s=ttk.Style(self); s.configure(st,foreground=fg,background=C["panel"])
                s.map(st,foreground=[("disabled",C["sub"]),("active",fg)],background=[("active",C["panel"])])
            except Exception: pass
        self._recolour(self,mp)
        for tb in list(_TOOLBARS):
            try:
                for b in tb._buttons.values(): tb._set_image_for_button(b)
            except Exception: pass
        self._refigure()
        self._settings_put(theme=name)
        self.sv.set(f"Theme: {name}")
    def _refigure(self):
        """Redraw every plot in the present palette and plot colours."""
        for f in list(getattr(self,"_figs",[]))+[getattr(self,"_sce_fig",None),getattr(self,"_cmp_fig",None)]:
            if f is not None:
                try: f.set_facecolor(C["bg"])
                except Exception: pass
        try: self._ddev()
        except Exception: pass
        if self.sol is None:
            try: self._clear_solution_plots()
            except Exception: pass
        else:
            for fn in (self._plot_band,self._plot_curr,self._plot_fi,self._upd_slice):
                try: fn()
                except Exception: pass
        try:
            if self.ivd is not None or self.pins: self._plot_iv()
            else: self._placeholder(self.fiv,self.cviv,"No sweep yet - set it up in the Sweep page and press ↔ Sweep (F6)")
        except Exception: pass
        for fn in ("_sce_draw","_cmp_draw"):
            try: getattr(self,fn)()
            except Exception: pass
    def _plot_colours_win(self):
        """Options → Plot colours: colour maps, the curve palette, band edges,
        the short-channel grid's curves and the materials; changes show at once."""
        top=getattr(self,"_pc_top",None)
        if top is not None and top.winfo_exists():
            top.deiconify(); top.lift(); return
        top=tk.Toplevel(self); top.title("Plot colours"); top.configure(bg=C["panel"]); top.transient(self)
        self._pc_top=top
        try:
            top.geometry(f"640x{min(820,int(self.winfo_screenheight()*0.85))}+{self.winfo_rootx()+80}+{self.winfo_rooty()+40}")
        except Exception: pass
        bf=tk.Frame(top,bg=C["panel"]); bf.pack(side=tk.BOTTOM,fill=tk.X,padx=8,pady=6)
        self._btn(bf,"Close",top.destroy,bg=C["border"]).pack(side=tk.RIGHT,padx=3)
        self._btn(bf,"Reset all to the theme's colours",self._pc_reset,bg=C["border"]).pack(side=tk.LEFT,padx=3)
        sf=ScrollFrame(top,bg=C["panel"]); sf.pack(fill=tk.BOTH,expand=True); Pn=sf.inner
        tk.Label(Pn,text="Every change is drawn at once and kept for the next start (the settings file). "
                         "The theme (Options → Theme) sets the defaults; what you choose here overrides them.",
                 bg=C["panel"],fg=C["sub"],font=self.F["small"],justify="left",anchor="w",wraplength=580
                 ).pack(fill=tk.X,padx=10,pady=(8,2))
        # colour maps
        fr=self._sec(Pn,"Colour maps"); g=tk.Frame(fr,bg=C["panel"]); g.pack(fill=tk.X,padx=4,pady=4)
        self._pc_cm={}; self._pc_strips={}
        for i,(k,lab,d) in enumerate(CMAP_KEYS):
            tk.Label(g,text=lab,bg=C["panel"],fg=C["text"],font=self.F["ui"]).grid(row=i,column=0,sticky="w",padx=(4,6),pady=1)
            v=tk.StringVar(value=cmap_for(k)); self._pc_cm[k]=v
            cb=ttk.Combobox(g,textvariable=v,values=CMAP_CHOICES,width=13,font=self.F["ui"])
            cb.grid(row=i,column=1,padx=2,pady=1)
            for ev in ("<<ComboboxSelected>>","<Return>","<FocusOut>"): cb.bind(ev,lambda e,k=k:self._pc_set_cmap(k))
            cv=tk.Canvas(g,width=150,height=14,highlightthickness=0,bd=0,bg=C["panel"]); cv.grid(row=i,column=2,padx=6)
            self._pc_strips[k]=cv; self._pc_strip(cv,v.get())
        # curves
        fr=self._sec(Pn,"Curves: I-V, pins, comparison overlays")
        r=tk.Frame(fr,bg=C["panel"]); r.pack(fill=tk.X,padx=4,pady=(4,2))
        tk.Label(r,text="Palette",bg=C["panel"],fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT,padx=4)
        ln=PLOT_USER.get("lines")
        self._pc_pal=tk.StringVar(value="Custom" if isinstance(ln,list) else (ln if ln in LINE_PALETTES else
                                                                                   "(theme default)"))
        cb=ttk.Combobox(r,textvariable=self._pc_pal,values=["(theme default)"]+list(LINE_PALETTES)+["Custom"],
                        state="readonly",width=30,font=self.F["ui"]); cb.pack(side=tk.LEFT,padx=4)
        cb.bind("<<ComboboxSelected>>",lambda e:self._pc_set_palette())
        self._pc_sw=tk.Frame(fr,bg=C["panel"]); self._pc_sw.pack(fill=tk.X,padx=8,pady=(2,2))
        r=tk.Frame(fr,bg=C["panel"]); r.pack(fill=tk.X,padx=4,pady=(0,4))
        self._btn(r,"+ colour",lambda:self._pc_line_add(1),bg=C["border"]).pack(side=tk.LEFT,padx=3)
        self._btn(r,"− last colour",lambda:self._pc_line_add(-1),bg=C["border"]).pack(side=tk.LEFT,padx=3)
        tk.Label(r,text="click a colour to change it",bg=C["panel"],fg=C["sub"],font=self.F["small"]).pack(side=tk.LEFT,padx=6)
        self._pc_lines_fill()
        # band edges and the grid's curves
        fr=self._sec(Pn,"Band diagram and the short-channel grid")
        g=tk.Frame(fr,bg=C["panel"]); g.pack(fill=tk.X,padx=4,pady=4)
        items=[("bands","Ec","E_c"),("bands","Ev","E_v"),("bands","Efn","E_Fn"),("bands","Efp","E_Fp"),
               ("sce","lo",f"V_D = {SCE_VDL:g} V"),("sce","hi",f"V_D = {SCE_VDD:g} V")]
        for i,(grp,k,lab) in enumerate(items):
            col=C[k] if grp=="bands" else SCE_LINE[k]
            tk.Label(g,text=lab,bg=C["panel"],fg=C["text"],font=self.F["ui"]).grid(row=i//3,column=2*(i%3),sticky="e",padx=(8,3),pady=2)
            self._pc_swatch(g,col,lambda c,grp=grp,k=k:self._pc_set(grp,k,c)).grid(row=i//3,column=2*(i%3)+1,sticky="w",pady=2)
        # materials
        fr=self._sec(Pn,"Materials in the structure views (n-type / p-type)")
        g=tk.Frame(fr,bg=C["panel"]); g.pack(fill=tk.X,padx=4,pady=4)
        for i,m in enumerate(MATS):
            rr,cc=divmod(i,2)
            tk.Label(g,text=m,bg=C["panel"],fg=C["text"],font=self.F["ui"]).grid(row=rr,column=3*cc,sticky="e",padx=(10,3),pady=1)
            two=m not in INSULATORS
            for j in range(2 if two else 1):
                self._pc_swatch(g,MCOLS[m][j],lambda c,m=m,j=j,two=two:self._pc_set_mat(m,j,c,two)
                                ).grid(row=rr,column=3*cc+1+j,sticky="w",padx=1,pady=1)
    def _pc_swatch(self,parent,col,on_pick):
        b=tk.Label(parent,text="    ",bg=col,relief="solid",bd=1,cursor="hand2",width=4)
        def pick(_=None):
            from tkinter import colorchooser
            try: rgb,hx=colorchooser.askcolor(color=b.cget("bg"),parent=self._pc_top,title="Choose a colour")
            except Exception: return
            if hx:
                b.configure(bg=hx); on_pick(hx)
        b.bind("<Button-1>",pick)
        return b
    def _pc_strip(self,cv,name):
        import matplotlib
        from matplotlib.colors import to_hex
        cv.delete("all")
        try: cm=matplotlib.colormaps[name]
        except Exception:
            cv.create_text(75,7,text="unknown map",fill=C["red"],font=self.F["small"]); return
        n=50; w=150/n
        for i in range(n):
            cv.create_rectangle(i*w,0,(i+1)*w+1,14,fill=to_hex(cm(i/(n-1))),outline="")
    def _pc_apply(self):
        apply_plot_colors(); self._pin_palette()
        self._settings_put(plot_colors=_jsonable(PLOT_USER))
        self._debounce("_pc_redraw_id",self._refigure,150)
    def _pc_set_cmap(self,k):
        import matplotlib
        v=self._pc_cm[k].get().strip()
        try: matplotlib.colormaps[v]
        except Exception:
            self._pc_strip(self._pc_strips[k],v); return
        cm=dict(PLOT_USER.get("cmaps") or {})
        if v==CMAP_DEFAULT[k]: cm.pop(k,None)
        else: cm[k]=v
        PLOT_USER["cmaps"]=cm; self._pc_strip(self._pc_strips[k],v); self._pc_apply()
    def _pc_lines_fill(self):
        for w in self._pc_sw.winfo_children(): w.destroy()
        for i,c in enumerate(TCOLS):
            self._pc_swatch(self._pc_sw,c,lambda hx,i=i:self._pc_line_set(i,hx)).grid(row=i//10,column=i%10,padx=2,pady=2)
    def _pc_set_palette(self):
        v=self._pc_pal.get()
        if v=="(theme default)": PLOT_USER.pop("lines",None)
        elif v in LINE_PALETTES: PLOT_USER["lines"]=v
        else: PLOT_USER["lines"]=list(TCOLS)
        self._pc_apply(); self._pc_lines_fill()
    def _pc_line_set(self,i,hx):
        cols=list(TCOLS); cols[i]=hx; PLOT_USER["lines"]=cols; self._pc_pal.set("Custom"); self._pc_apply()
    def _pc_line_add(self,d):
        cols=list(TCOLS)
        if d>0: cols.append(cols[len(cols)%len(cols)] if cols else "#888888")
        elif len(cols)>2: cols.pop()
        PLOT_USER["lines"]=cols; self._pc_pal.set("Custom"); self._pc_apply(); self._pc_lines_fill()
    def _pc_set(self,grp,k,hx):
        d=dict(PLOT_USER.get(grp) or {}); d[k]=hx; PLOT_USER[grp]=d; self._pc_apply()
    def _pc_set_mat(self,m,j,hx,two):
        d=dict(PLOT_USER.get("materials") or {}); cur=list(MCOLS[m])
        if two: cur[j]=hx
        else: cur=[hx,hx]
        d[m]=cur; PLOT_USER["materials"]=d; self._pc_apply()
    def _pc_reset(self):
        PLOT_USER.clear(); self._pc_apply()
        top=self._pc_top; top.destroy(); self.after(50,self._plot_colours_win)

    def _quit(self):
        if self.busy and self.job is not None: self.job.request_stop()
        self._save_settings(); self.destroy()

    # ─── window size: fill the screen (F11) ────────────────────
    # WSLg (the window system of WSL2) mis-routes the mouse in MAXIMISED X11
    # windows: after the maximise button, clicks miss the buttons while a
    # drag on a plot still rotates it.  A normal window as large as the
    # screen does not have that problem, so on WSL F11 makes one, and a
    # maximise (button, title double-click, Win+Up) is turned into one: the
    # window is un-maximised and given the rectangle the maximise chose.
    def _win_init(self):
        self._fill_on=False; self._restore_geo=None; self._unzoom_job=None
        self._normal_geo=None; self._last_cmd={}
        wa=self.cfg.get("workarea")
        self._workarea=wa if isinstance(wa,str) and wa.count("+")==2 else None
        self.wsl_fix=tk.BooleanVar(value=IS_WSL and bool(self.cfg.get("wsl_max_fix",True)))
        self.bind("<Configure>",self._win_configure,add="+")

    def _zoomed(self):
        """Is the window maximised by the window manager?"""
        try:
            if _x11(self):
                return bool(int(self.wm_attributes("-zoomed")))
            return str(self.wm_state())=="zoomed"
        except Exception: return False

    def _fullscreen(self):
        try: return bool(int(self.wm_attributes("-fullscreen")))
        except Exception: return False

    def _win_configure(self,e):
        if e.widget is not self: return
        if self._zoomed():
            if IS_WSL and self.wsl_fix.get() and self._unzoom_job is None:
                self._unzoom_job=self.after(250,self._wsl_unzoom)
        elif not self._fill_on:
            # remember the normal size to return to, once it has held for half
            # a second (a maximise passes through intermediate sizes first)
            self._debounce("_normal_job",self._commit_normal,500)

    def _commit_normal(self):
        if self._fill_on or self._zoomed() or self._fullscreen(): return
        if (self.winfo_width()<self.winfo_screenwidth()-8 or
                self.winfo_height()<self.winfo_screenheight()-160):    # not a screen-sized one
            self._normal_geo=self.geometry()

    def _wsl_unzoom(self):
        self._unzoom_job=None
        if not self._zoomed(): return
        now=time.monotonic(); hist=[t for t in getattr(self,"_unzoom_t",[]) if now-t<6.]+[now]
        self._unzoom_t=hist
        if len(hist)>3:          # the window system insists on maximising: leave it alone
            self.wsl_fix.set(False)
            self.sv.set("Maximised by the window system - if clicks stop working, press F11 twice")
            return
        self.update_idletasks()
        geo=self.geometry()                     # the rectangle the maximise chose = the work area
        if not self._fill_on: self._restore_geo=self._normal_geo
        self._workarea=geo
        try: self.wm_attributes("-zoomed",0)
        except Exception: return
        self._fill_on=True
        self.after(150,lambda:self._fill_apply(geo))
        self.sv.set("Window filled to the screen (F11 restores) - WSLg mis-routes clicks in maximised windows")

    def _fill_apply(self,geo,tries=3):
        """Set geometry and check it stuck (the window manager may still be
        restoring the old size when the first request arrives)."""
        try: self.geometry(geo)
        except Exception: return
        def check():
            import re
            m=re.match(r"(\d+)x(\d+)",geo)
            if m and tries>1 and self._fill_on and not self._zoomed():
                w,h=int(m.group(1)),int(m.group(2))
                if abs(self.winfo_width()-w)>4 or abs(self.winfo_height()-h)>4:
                    self._fill_apply(geo,tries-1)
        self.after(350,check)

    def _screen_geo(self):
        """The screen area for F11: learnt from a maximise when there was one,
        else the screen minus the Windows taskbar and the title bar.  Several
        monitors side by side form one wide screen: use the one under the window."""
        if self._workarea: return self._workarea
        sw,sh=self.winfo_screenwidth(),self.winfo_screenheight()
        k=max(1,int(round(sw/(sh*16/9.)))) if sw>2*sh else 1
        mw=sw//k; cx=self.winfo_x()+self.winfo_width()//2
        i=min(k-1,max(0,cx//max(mw,1)))
        top=0; bottom=48+34 if IS_WSL else 60
        return f"{mw}x{max(400,sh-bottom)}+{i*mw}+{top}"

    def _toggle_fill(self):
        if self._fill_on or self._zoomed():
            if self._zoomed():
                try: (self.wm_attributes("-zoomed",0) if _x11(self)
                      else self.wm_state("normal"))
                except Exception: pass
            self._fill_on=False
            g=self._normal_geo or self._restore_geo      # the last normal size
            if g: self.after(150,lambda:self.geometry(g))
            return
        self._restore_geo=self._normal_geo or self.geometry()
        if IS_WSL:
            self._fill_on=True; self._fill_apply(self._screen_geo())
            return
        try:
            if _x11(self): self.wm_attributes("-zoomed",1)
            else: self.wm_state("zoomed")
        except Exception:
            self._fill_on=True; self._fill_apply(self._screen_geo())

    def _reset_window(self):
        """Back to the default size in the middle of the screen."""
        if self._zoomed():
            try: (self.wm_attributes("-zoomed",0) if _x11(self)
                  else self.wm_state("normal"))
            except Exception: pass
        self._fill_on=False; self._workarea=None
        sw,sh=self.winfo_screenwidth(),self.winfo_screenheight()
        W=min(1680,max(800,sw-40)); H=min(1020,max(560,sh-90))
        g=f"{W}x{H}+{max(0,(sw-W)//2)}+{max(0,(sh-H)//4)}"
        self.after(150,lambda:self.geometry(g))

    def _once(self,key,fn):
        """fn behind a 0.35 s guard: on macOS a menu shortcut can arrive both
        as the menu's key equivalent and as a key binding."""
        def w(*_):
            t=time.monotonic()
            if t-self._last_cmd.get(key,-1.)<0.35: return "break"
            self._last_cmd[key]=t; fn(); return "break"
        return w

    # ─── fonts & style ─────────────────────────────────────────
    def _fonts(self):
        ui=_first_family(self,["Segoe UI","Ubuntu","DejaVu Sans","Noto Sans","Liberation Sans",
                               "Helvetica Neue","Arial","Helvetica"],"TkDefaultFont")
        mono=_first_family(self,["Consolas","Cascadia Mono","DejaVu Sans Mono","Ubuntu Mono",
                                 "Liberation Mono","Noto Sans Mono","Menlo","Courier New"],"TkFixedFont")
        # Tk on macOS counts 72 points per inch of the screen (96 elsewhere):
        # the same point size would come out 25 % smaller there
        k=1.25 if _aqua(self) else 1.0
        mk=lambda fam,sz,**kw: tkfont.Font(self,family=fam,size=int(round(sz*k)),**kw)
        self.F={"ui":mk(ui,9),"uib":mk(ui,9,weight="bold"),"small":mk(ui,8),
                "head":mk(ui,10,weight="bold"),"big":mk(ui,12,weight="bold"),
                "mono":mk(mono,9),"monos":mk(mono,8),"tab":mk(ui,9)}
        self._fbase={k:f.cget("size") for k,f in self.F.items()}
        self._tkbase={}
        for nm in ("TkDefaultFont","TkTextFont","TkMenuFont","TkHeadingFont","TkFixedFont",
                   "TkTooltipFont","TkCaptionFont","TkSmallCaptionFont","TkIconFont"):
            try: self._tkbase[nm]=tkfont.nametofont(nm).cget("size")
            except Exception: pass

    def _style(self):
        s=ttk.Style(self)
        try: s.theme_use("clam")
        except Exception: pass
        bg,pn,bd,tx,sub,ac=C["bg"],C["panel"],C["border"],C["text"],C["sub"],C["accent"]
        fl=C["field"]
        s.configure(".",background=pn,foreground=tx,fieldbackground=fl,bordercolor=bd,
                    darkcolor=pn,lightcolor=pn,troughcolor=bg,font=self.F["ui"])
        s.configure("TFrame",background=pn)
        s.configure("TLabel",background=pn,foreground=tx,font=self.F["ui"])
        s.configure("TNotebook",background=bg,borderwidth=0,tabmargins=[2,4,2,0])
        s.configure("TNotebook.Tab",background=pn,foreground=sub,padding=[10,4],font=self.F["tab"])
        s.map("TNotebook.Tab",background=[("selected",bg)],foreground=[("selected",ac)])
        s.configure("Drawer.TNotebook",background=pn)
        s.configure("Treeview",background=fl,foreground=tx,fieldbackground=fl,font=self.F["monos"])
        s.map("Treeview",background=[("selected",C["select"])],foreground=[("selected",C["selfg"])])
        s.configure("Treeview.Heading",background=pn,foreground=ac,font=self.F["small"],relief="flat")
        s.map("Treeview.Heading",background=[("active",bd)])
        s.configure("TProgressbar",background=ac,troughcolor=bg,bordercolor=bd,lightcolor=ac,darkcolor=ac)
        s.configure("TScale",background=pn,troughcolor=bd)
        for st in ("TCheckbutton","TRadiobutton"):
            s.configure(st,background=pn,foreground=tx,font=self.F["ui"],indicatorbackground=fl,
                        indicatorforeground=ac,upperbordercolor=sub,lowerbordercolor=sub)
            s.map(st,background=[("active",pn)],foreground=[("disabled",sub)],
                  indicatorbackground=[("pressed",bd),("disabled",pn),("!disabled",fl)],
                  indicatorforeground=[("disabled",sub),("!disabled",ac)])
        s.configure("TCombobox",fieldbackground=fl,background=pn,foreground=tx,arrowcolor=tx,
                    selectbackground=fl,selectforeground=tx)
        s.map("TCombobox",fieldbackground=[("readonly",fl)],foreground=[("readonly",tx)],
              selectbackground=[("readonly",fl)],selectforeground=[("readonly",tx)])
        s.configure("TSpinbox",fieldbackground=fl,foreground=tx,arrowcolor=tx,background=pn)
        s.configure("TScrollbar",background=pn,troughcolor=bg,bordercolor=bd,arrowcolor=sub,
                    lightcolor=pn,darkcolor=pn)
        s.map("TScrollbar",background=[("active",bd)])
        s.configure("TPanedwindow",background=bd)
        s.configure("Sash",sashthickness=6,gripcount=12)
        s.configure("TMenubutton",background=pn,foreground=tx,font=self.F["uib"],padding=[8,3])
        s.map("TMenubutton",background=[("active",bd)])
        s.configure("TSeparator",background=bd)
        self.option_add("*TCombobox*Listbox.background",fl)
        self.option_add("*TCombobox*Listbox.foreground",tx)
        self.option_add("*TCombobox*Listbox.selectBackground",ac)
        self.option_add("*TCombobox*Listbox.font",self.F["ui"])
        # the wheel must scroll pages, not silently change combobox values
        for seq in ("<MouseWheel>","<Button-4>","<Button-5>"):
            try: self.unbind_class("TCombobox",seq)
            except Exception: pass

    def _apply_text_scale(self,redraw=True):
        sc=self.txt_scale.get()
        for k,f in self.F.items():
            b=self._fbase[k]; n=int(round(b*sc)); f.configure(size=n if n!=0 else (1 if b>0 else -1))
        for nm,b in self._tkbase.items():
            try:
                n=int(round(b*sc)); tkfont.nametofont(nm).configure(size=n if n!=0 else (1 if b>0 else -1))
            except Exception: pass
        ls=self.F["monos"].metrics("linespace")
        ttk.Style(self).configure("Treeview",rowheight=int(ls*1.3)+2)
        self.after_idle(self._fit_trees); self.after(120,self._fit_drawer)
        for fig in getattr(self,"_figs",[]):
            self._scale_fig(fig,sc)
        if redraw: self._redraw_all()

    @staticmethod
    def _scale_fig(fig,sc):
        """Plot text follows the UI text size: change the figure dpi while
        keeping its pixel size (the Tk backend re-derives dpi from
        _original_dpi when the screen's pixel ratio changes)."""
        try:
            W,H=fig.bbox.width,fig.bbox.height
            r=getattr(fig.canvas,"_device_pixel_ratio",1.) or 1.
            fig._original_dpi=100.*sc; dpi=100.*sc*r
            fig._set_dpi(dpi,forward=False)
            if W>2 and H>2: fig.set_size_inches(W/dpi,H/dpi,forward=False)
        except Exception: pass

    def _text_step(self,d):
        L=self.TEXT_SCALES; cur=self.txt_scale.get()
        i=min(range(len(L)),key=lambda k:abs(L[k]-cur))
        i=0 if d is None else max(0,min(len(L)-1,i+d))
        self.txt_scale.set(L[i] if d is not None else 1.0); self._apply_text_scale()

    # ─── small widget factories ────────────────────────────────
    def _sec(self,p,t):
        f=tk.LabelFrame(p,text=f" {t} ",bg=C["panel"],fg=C["accent"],font=self.F["uib"],
                        relief="groove",bd=1,labelanchor="nw")
        f.pack(fill=tk.X,padx=6,pady=4,anchor="n"); return f
    def _L(self,p,t,r,c,fg=None,**kw):
        l=tk.Label(p,text=t,bg=C["panel"],fg=fg or C["sub"],font=self.F["ui"])
        l.grid(row=r,column=c,sticky="w",padx=(4,2),pady=2,**kw); return l
    def _E(self,p,v,r,c,w=8,**kw):
        e=tk.Entry(p,textvariable=v,bg=C["field"],fg=C["text"],insertbackground=C["text"],relief="flat",
                   font=self.F["mono"],width=w,highlightbackground=C["border"],highlightcolor=C["accent"],
                   highlightthickness=1)
        e.grid(row=r,column=c,padx=2,pady=2,sticky="w",**kw); return e
    @staticmethod
    def _fnum(v,default=0.):
        """A DoubleVar's value, or default when its entry does not hold a number."""
        try:
            x=float(v.get()); return x if math.isfinite(x) else default
        except Exception: return default
    def _power(self):
        """Power-device settings (active area mm2, series outside mOhm cm2, package mOhm), never negative."""
        return dict(area=max(0.,self._fnum(self.pw_area)),rsp=max(0.,self._fnum(self.pw_rsp)),
                    rpkg=max(0.,self._fnum(self.pw_rpkg)))
    def _CB(self,p,v,opts,r,c,w=10,**kw):
        cb=ttk.Combobox(p,textvariable=v,values=list(opts),state="readonly",width=w,font=self.F["ui"])
        cb.grid(row=r,column=c,padx=2,pady=2,sticky="w",**kw); return cb
    def _btn(self,p,t,cmd,bg=None,fg=None,**kw):
        """A push button; without fg its text is white or dark, whichever reads
        better on bg (and stays so when the theme changes)."""
        fn=kw.pop("font",self.F["ui"])
        cls=FlatButton if FLAT_BUTTONS else tk.Button
        bg=bg or C["accent"]
        b=cls(p,text=t,command=cmd,bg=bg,fg=fg or text_on(bg),activebackground=C["border"],
              activeforeground=text_on(C["border"]),relief="flat",cursor="hand2",font=fn,padx=8,pady=3,
              disabledforeground=C["disabled"],**kw)
        b._autofg=fg is None
        return b
    def _hint(self,p,t,**kw):
        """Wrapped help text inside an editor page.  The wrap width follows
        the VISIBLE drawer width (wrapping to the label's own width would let
        a long line widen the page instead)."""
        l=tk.Label(p,text=t,bg=C["panel"],fg=C["sub"],font=self.F["small"],justify="left",anchor="w",
                   wraplength=self._hint_wrap())
        l.pack(fill=tk.X,padx=8,pady=(0,4),**kw)
        self._hints=getattr(self,"_hints",[])+[l]
        return l
    def _hint_wrap(self):
        try: w=self.drawer.winfo_width()
        except Exception: w=0
        return max(220,(w if w>50 else 420)-70)
    def _rewrap(self,_=None):
        wl=self._hint_wrap()
        for l in getattr(self,"_hints",[]):
            try: l.configure(wraplength=wl)
            except Exception: pass
    def _tree(self,parent,cols,widths,height=7,anchor="center",fixed=True):
        """Treeview with both scrollbars in its own frame.  fixed=True: the
        frame does not grow with the table's natural width (a 10-column table
        must not widen the whole editor page) - the table scrolls instead."""
        fr=tk.Frame(parent,bg=C["panel"])
        tv=ttk.Treeview(fr,columns=cols,show="headings",height=height,selectmode="browse")
        for c2,w in zip(cols,widths):
            tv.heading(c2,text=c2); tv.column(c2,width=w,minwidth=30,anchor=anchor,stretch=False)
        vs=ttk.Scrollbar(fr,orient="vertical",command=tv.yview)
        hs=ttk.Scrollbar(fr,orient="horizontal",command=tv.xview)
        tv.configure(yscrollcommand=vs.set,xscrollcommand=hs.set)
        tv.grid(row=0,column=0,sticky="nsew"); vs.grid(row=0,column=1,sticky="ns"); hs.grid(row=1,column=0,sticky="ew")
        fr.rowconfigure(0,weight=1); fr.columnconfigure(0,weight=1)
        if fixed:
            fr.grid_propagate(False)
            self._trees=getattr(self,"_trees",[])+[(fr,tv,hs)]
            self.after_idle(self._fit_trees)
        return fr,tv
    def _fit_trees(self):
        for fr,tv,hs in getattr(self,"_trees",[]):
            try:
                fr.update_idletasks()
                fr.configure(width=240,height=tv.winfo_reqheight()+hs.winfo_reqheight()+2)
            except Exception: pass
    def _mfig(self,p,fs=(11,5.5)):
        fig,cv=mfig(p,fs)
        cv.get_tk_widget().wheel_native=True
        cv.mpl_connect("draw_event",self._clear_3d_on_draw)
        self._scale_fig(fig,self.txt_scale.get())
        self._figs=getattr(self,"_figs",[])+[fig]
        return fig,cv

    # ─── BUILD UI ──────────────────────────────────────────────
    def _build_ui(self):
        self._menus()
        self._toolbar()
        sb=tk.Frame(self,bg=C["status"]); sb.pack(fill=tk.X,side=tk.BOTTOM)
        self.sv=tk.StringVar(value="Ready")
        self.sv_lbl=tk.Label(sb,textvariable=self.sv,bg=C["status"],fg=C["sub"],font=self.F["small"],
                             anchor="w",padx=8)
        self.sv_lbl.pack(side=tk.LEFT,fill=tk.X,expand=True)
        self.cv2=tk.StringVar(value="")
        tk.Label(sb,textvariable=self.cv2,bg=C["status"],fg=C["green"],font=self.F["small"],padx=8).pack(side=tk.RIGHT)
        self.pw=ttk.PanedWindow(self,orient=tk.HORIZONTAL)
        self.pw.pack(fill=tk.BOTH,expand=True,padx=2,pady=(0,2))
        self.drawer=tk.Frame(self.pw,bg=C["panel"],width=440)
        self.plots=tk.Frame(self.pw,bg=C["bg"])
        self.pw.add(self.drawer,weight=0); self.pw.add(self.plots,weight=1)
        self._drawer_on=True; self._drawer_w=None
        self._build_drawer(self.drawer); self._right(self.plots)
        self.drawer.bind("<Configure>",lambda e:self._debounce("_wrap_after_id",self._rewrap,60),add="+")
        self._sash_init=False
        def first_layout(e):
            if not self._sash_init and e.width>300:
                self._sash_init=True
                w=int(self.cfg.get("drawer_w") or min(480,max(340,0.32*e.width)))
                self.after_idle(lambda:self._set_sash(w))
        self.pw.bind("<Configure>",first_layout,add="+")

    def _fit_drawer(self):
        """After a text-size change: widen the drawer so its tabs fit
        (at most 55 % of the window)."""
        if not self._drawer_on: return
        try:
            need=self.dnb.winfo_reqwidth()+6; cur=self.pw.sashpos(0)
            mx=int(0.55*self.pw.winfo_width())
            if cur<need: self._set_sash(min(need,mx))
        except Exception: pass
    def _set_sash(self,x):
        try: self.pw.sashpos(0,x)
        except Exception: pass

    def _menus(self):
        mkw=dict(tearoff=0,bg=C["panel"],fg=C["text"],activebackground=C["accent"],
                 activeforeground="white",font=self.F["ui"])
        mb=tk.Menu(self,**mkw); self.config(menu=mb)
        aqua=_aqua(self)
        if aqua:            # macOS application menu (SemiSim 3D ▸ About, Quit)
            am=tk.Menu(mb,name="apple",tearoff=0)
            am.add_command(label="About SemiSim 3D",command=self._about); am.add_separator()
            mb.add_cascade(menu=am)
            try: self.createcommand("tk::mac::Quit",self._quit)
            except Exception: pass
        A=self._acc_cmd
        fm=tk.Menu(mb,**mkw)
        fm.add_command(label="Open device…",accelerator=f"{MOD}+O",command=A("open",self._open_device))
        fm.add_command(label="Save device as…",accelerator=f"{MOD}+S",command=A("save",self._save_device))
        fm.add_separator()
        fm.add_command(label="Open results…",command=self._open_results)
        fm.add_command(label="Save results as…",command=self._save_results)
        fm.add_separator()
        fm.add_command(label="Export solution CSV…",command=self._xcsv)
        fm.add_command(label="Export sweep CSV…",command=self._xiv_csv)
        fm.add_command(label="Export visible plot…",command=self._xplt)
        if not aqua:        # (macOS: Quit is in the application menu)
            fm.add_separator(); fm.add_command(label="Quit",accelerator=f"{MOD}+Q",command=self._quit)
        mb.add_cascade(label="File",menu=fm)
        dm=tk.Menu(mb,**mkw); self._fill_template_menu(dm,mkw)
        mb.add_cascade(label="Devices",menu=dm)
        rm=tk.Menu(mb,**mkw)
        rm.add_command(label="▶ Run",accelerator="F5",command=A("run",self._run))
        rm.add_command(label="↔ Sweep",accelerator="F6",command=A("sweep",self._sweep))
        rm.add_command(label="■ Stop",accelerator="Esc",command=self._stop)
        rm.add_separator()
        rm.add_checkbutton(label="Continue from previous solution",variable=self.reuse_sol)
        rm.add_command(label="Forget solution (next run starts from equilibrium)",command=self._forget)
        mb.add_cascade(label="Run",menu=rm)
        an=tk.Menu(mb,**mkw)
        an.add_command(label="Check the device's physics…",command=self._physics_check)
        an.add_separator()
        an.add_command(label="Capacitances at this bias…",command=self._cap_here)
        an.add_command(label="On-resistance by region…",command=self._ron_here)
        an.add_separator()
        an.add_command(label="Short-channel effects: planar, FinFET, GAA…",command=self._cmp_sce_open)
        an.add_command(label="Compare devices (your own grid)…",command=self._cmp_win)
        mb.add_cascade(label="Analysis",menu=an)
        vm=tk.Menu(mb,**mkw)
        vm.add_command(label="Show / hide editor panel",accelerator=f"{MOD}+E",command=A("drawer",self._toggle_drawer))
        vm.add_command(label="Fill the screen / restore",accelerator="F11",command=A("fill",self._toggle_fill))
        vm.add_command(label="Reset window size",command=self._reset_window)
        if IS_WSL:
            vm.add_checkbutton(label="WSL: turn maximise into fill screen (fixes dead clicks)",
                               variable=self.wsl_fix)
        vm.add_separator()
        ts=tk.Menu(vm,**mkw)
        for sc in self.TEXT_SCALES:
            ts.add_radiobutton(label=f"{int(sc*100)} %",variable=self.txt_scale,value=sc,
                               command=self._apply_text_scale)
        vm.add_cascade(label="Text size",menu=ts)
        vm.add_command(label="Larger text",accelerator=f"{MOD}++",command=A("txt+",lambda:self._text_step(1)))
        vm.add_command(label="Smaller text",accelerator=f"{MOD}+-",command=A("txt-",lambda:self._text_step(-1)))
        vm.add_separator()
        for i,(nm,_) in enumerate(self._TABS):
            vm.add_command(label=f"{nm.strip()} tab",command=lambda i=i:self.nb.select(i))
        mb.add_cascade(label="View",menu=vm)
        om=tk.Menu(mb,**mkw)
        thm=tk.Menu(om,**mkw); self.theme_var=tk.StringVar(value=THEME_NOW[0])
        for nm in THEMES:
            thm.add_radiobutton(label=nm,variable=self.theme_var,value=nm,
                                command=lambda:self._set_theme(self.theme_var.get()))
        om.add_cascade(label="Theme",menu=thm)
        om.add_command(label="Plot colours…",command=self._plot_colours_win)
        mb.add_cascade(label="Options",menu=om)
        hm=tk.Menu(mb,**mkw)
        hm.add_command(label="Help contents",accelerator="F1",command=self._help)
        hm.add_command(label="Keyboard shortcuts",command=lambda:self._help("Keyboard shortcuts"))
        hm.add_command(label="Template library…",command=self._browse_templates)
        hm.add_command(label="Status (test version) and terms",command=lambda:self._help("Status and terms"))
        hm.add_command(label="Sources",command=lambda:self._help("Sources"))
        hm.add_separator(); hm.add_command(label="About SemiSim 3D",command=self._about)
        mb.add_cascade(label="Help",menu=hm)

    def _fill_template_menu(self,m,mkw):
        for cat,names in template_groups():
            sub=tk.Menu(m,**mkw)
            for n in names: sub.add_command(label=n,command=lambda n=n:self._load(n))
            m.add_cascade(label=cat,menu=sub)
        m.add_separator(); m.add_command(label="Browse templates with descriptions…",command=self._browse_templates)

    def _toolbar(self):
        tb=tk.Frame(self,bg=C["panel"],highlightthickness=1,highlightbackground=C["border"])
        tb.pack(fill=tk.X,side=tk.TOP)
        self.toolbar=tb
        b=self._btn(tb,"☰",self._toggle_drawer,bg=C["border"],font=self.F["big"]); b.pack(side=tk.LEFT,padx=(4,2),pady=3)
        Tip(b,f"Show / hide the editor panel ({MOD}+E)",self.F["small"])
        tk.Label(tb,text="Device",bg=C["panel"],fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT,padx=(8,2))
        self.tmpl_btn=ttk.Menubutton(tb,text="—",style="TMenubutton",width=26)
        mkw=dict(tearoff=0,bg=C["panel"],fg=C["text"],activebackground=C["accent"],
                 activeforeground="white",font=self.F["ui"])
        tm=tk.Menu(self.tmpl_btn,**mkw); self._fill_template_menu(tm,mkw)
        self.tmpl_btn["menu"]=tm; self.tmpl_btn.pack(side=tk.LEFT,padx=2,pady=3)
        Tip(self.tmpl_btn,"Template library by category",self.F["small"])
        ttk.Separator(tb,orient="vertical").pack(side=tk.LEFT,fill=tk.Y,padx=6,pady=4)
        self.b_run=self._btn(tb,"▶ Run",self._run,bg="#0a8f5a",font=self.F["uib"])
        self.b_run.pack(side=tk.LEFT,padx=2,pady=3)
        Tip(self.b_run,"Solve at the contact voltages (F5)",self.F["small"])
        self.b_swp=self._btn(tb,"↔ Sweep",self._sweep,bg="#7a3fc4",font=self.F["uib"])
        self.b_swp.pack(side=tk.LEFT,padx=2,pady=3)
        Tip(self.b_swp,"Run the sweep defined in the Sweep page (F6)",self.F["small"])
        self.b_stop=self._btn(tb,"■ Stop",self._stop,bg="#a3243b",font=self.F["uib"],state="disabled")
        self.b_stop.pack(side=tk.LEFT,padx=2,pady=3)
        Tip(self.b_stop,"Stop the solver (Esc) - the last converged bias point is kept",self.F["small"])
        hb=self._btn(tb,"?",self._help,bg=C["border"],font=self.F["uib"]); hb.pack(side=tk.RIGHT,padx=4,pady=3)
        Tip(hb,"Help (F1)",self.F["small"])
        self.pg=ttk.Progressbar(tb,mode="determinate",maximum=100.,length=150)
        self.pg.pack(side=tk.LEFT,padx=(10,4),pady=3)
        self.pg_txt=tk.StringVar(value="")
        tk.Label(tb,textvariable=self.pg_txt,bg=C["panel"],fg=C["yellow"],font=self.F["small"],
                 anchor="w").pack(side=tk.LEFT,fill=tk.X,expand=True,padx=4)

    def _acc_cmd(self,key,fn):
        """Menu command of an entry that has a keyboard shortcut (see _once)."""
        if not _aqua(self): return fn
        w=self._once(key,fn); return lambda:w()

    def _bind_keys(self):
        aqua=_aqua(self)
        K=(lambda key,fn:self._once(key,fn)) if aqua else (lambda key,fn:(lambda e:(fn(),"break")[1]))
        self.bind_all("<F1>",lambda e:self._help())
        self.bind_all("<F5>",K("run",self._run))
        self.bind_all("<F6>",K("sweep",self._sweep))
        self.bind_all("<F11>",K("fill",self._toggle_fill))
        self.bind_all("<Escape>",lambda e:self._stop())
        def B(seq,fn):
            try: self.bind_all(seq,fn)
            except tk.TclError: pass        # (a Command binding outside macOS: tests)
        keys=[("e","drawer",self._toggle_drawer),("o","open",self._open_device),("s","save",self._save_device)]
        mods=["Control"]+(["Command"] if aqua else [])
        for mod in mods:
            for k,nm,fn in keys:
                for kk in (k,k.upper()): B(f"<{mod}-{kk}>",K(nm,fn))
            for seq in ("plus","equal","KP_Add"): B(f"<{mod}-{seq}>",K("txt+",lambda:self._text_step(1)))
            for seq in ("minus","KP_Subtract"): B(f"<{mod}-{seq}>",K("txt-",lambda:self._text_step(-1)))
            B(f"<{mod}-0>",K("txt0",lambda:self._text_step(None)))
        if aqua:            # Mac keyboards need fn for F5: Cmd+R runs, Cmd+. stops (Cmd+Q: application menu)
            B("<Command-r>",K("run",self._run))
            B("<Command-period>",lambda e:self._stop())
        else:
            B("<Control-q>",K("quit",self._quit))
        for seq in ("<MouseWheel>","<Shift-MouseWheel>","<Button-4>","<Button-5>",
                    "<Shift-Button-4>","<Shift-Button-5>"):
            self.bind_all(seq,self._wheel,add="+")
        try:                # Tk 9: trackpads send TouchpadScroll, not MouseWheel
            self.bind_all("<TouchpadScroll>",self._touch_scroll,add="+")
        except tk.TclError: pass

    def _wheel_target(self,e):
        """The ScrollFrame canvas under the pointer, or None (widgets that
        scroll by themselves - tables, text, plots, sliders - are left alone)."""
        try: x=self.winfo_containing(e.x_root,e.y_root)
        except Exception: return None
        while x is not None:
            if getattr(x,"wheel_native",False): return None
            if isinstance(x,(tk.Text,tk.Listbox,ttk.Treeview,ttk.Scale,tk.Scale)): return None
            if getattr(x,"wheel_target",False): return x
            x=getattr(x,"master",None)
        return None

    def _wheel(self,e):
        """Scroll the ScrollFrame under the pointer (Windows/macOS MouseWheel
        and X11 buttons 4/5; Shift = sideways)."""
        x=self._wheel_target(e)
        if x is None: return
        if getattr(e,"num",None)==4: step=-1
        elif getattr(e,"num",None)==5: step=1
        else:
            d=getattr(e,"delta",0)
            if not d: return
            step=-max(1,abs(d)//120) if d>0 else max(1,abs(d)//120)
        horiz=bool(e.state & 0x0001)
        (x.xview_scroll if horiz else x.yview_scroll)(step,"units"); return "break"

    def _touch_scroll(self,e):
        """Tk 9 trackpad scrolling (pixel deltas; macOS)."""
        x=self._wheel_target(e)
        if x is None: return
        try: dx,dy=(int(float(v)) for v in self.tk.splitlist(self.tk.call("tk::PreciseScrollDeltas",e.delta)))
        except Exception: return
        acc=self.__dict__.setdefault("_tacc",[0.,0.])
        acc[0]-=dx; acc[1]-=dy
        for i,view in ((0,x.xview_scroll),(1,x.yview_scroll)):
            n=int(acc[i]/24.)                   # the pages scroll in 24-px units
            if n: view(n,"units"); acc[i]-=24.*n
        return "break"

    def _toggle_drawer(self):
        if self._drawer_on:
            try: self._drawer_w=self.pw.sashpos(0)
            except Exception: self._drawer_w=None
            self.pw.forget(self.drawer); self._drawer_on=False
        else:
            self.pw.insert(0,self.drawer,weight=0); self._drawer_on=True
            w=self._drawer_w or 440
            self.after(30,lambda:self._set_sash(w))

    # ─── DRAWER (editor pages) ─────────────────────────────────
    def _build_drawer(self,p):
        nb=ttk.Notebook(p,style="Drawer.TNotebook"); nb.pack(fill=tk.BOTH,expand=True)
        self.dnb=nb
        pages={}
        for key,title in [("dev","Device"),("reg","Regions"),("con","Contacts"),("def","Defects"),
                          ("sol","Solver"),("swp","Sweep")]:
            sf=ScrollFrame(nb,C["panel"]); nb.add(sf,text=title); pages[key]=sf.inner
        self._page_device(pages["dev"]); self._page_regions(pages["reg"])
        self._page_contacts(pages["con"]); self._page_defects(pages["def"])
        self._page_solver(pages["sol"]); self._page_sweep(pages["swp"])

    def _page_device(self,p):
        fr=self._sec(p,"Template")
        self.t_name=tk.Label(fr,text="—",bg=C["panel"],fg=C["accent"],font=self.F["head"],anchor="w",justify="left")
        self.t_name.pack(fill=tk.X,padx=6,pady=(2,0))
        self.t_cat=tk.Label(fr,text="",bg=C["panel"],fg=C["sub"],font=self.F["small"],anchor="w")
        self.t_cat.pack(fill=tk.X,padx=6)
        tf=tk.Frame(fr,bg=C["panel"]); tf.pack(fill=tk.BOTH,expand=True,padx=4,pady=4)
        self.t_doc=tk.Text(tf,height=9,width=30,wrap="word",bg=C["field"],fg=C["text"],relief="flat",
                           font=self.F["small"],padx=6,pady=4,highlightthickness=0)
        ds=ttk.Scrollbar(tf,orient="vertical",command=self.t_doc.yview); self.t_doc.configure(yscrollcommand=ds.set)
        self.t_doc.pack(side=tk.LEFT,fill=tk.BOTH,expand=True); ds.pack(side=tk.RIGHT,fill=tk.Y)
        bf=tk.Frame(fr,bg=C["panel"]); bf.pack(fill=tk.X,padx=4,pady=(0,4))
        self._btn(bf,"Browse templates…",self._browse_templates,bg=C["border"]).pack(side=tk.LEFT,padx=2)
        self._btn(bf,"Reload template",lambda:self._load(self.tname),bg=C["border"]).pack(side=tk.LEFT,padx=2)

        fr=self._sec(p,"Domain & mesh")
        fm=tk.Frame(fr,bg=C["panel"]); fm.pack(fill=tk.X,padx=4,pady=4)
        self._L(fm,"Size (nm)",0,0)
        for k,(t,v) in enumerate([("Lx",self.Lx),("Ly",self.Ly),("Lz",self.Lz)]):
            self._L(fm,t,0,1+2*k); self._E(fm,v,0,2+2*k,8)
        self._L(fm,"Base nodes",1,0)
        for k,(t,v) in enumerate([("Nx",self.Nx),("Ny",self.Ny),("Nz",self.Nz)]):
            self._L(fm,t,1,1+2*k); self._E(fm,v,1,2+2*k,8)
        ttk.Checkbutton(fm,text="Graded mesh (dense at junctions, interfaces, gates)",
                        variable=self.use_graded).grid(row=2,column=0,columnspan=7,sticky="w",padx=4,pady=3)
        self._L(fm,"Mesh",3,0)
        for k,(txt,val) in enumerate((("Rectangular","rect"),("Triangular (prisms)","tri"))):
            ttk.Radiobutton(fm,text=txt,variable=self.mesh_type,value=val,
                            command=self._mesh_changed).grid(row=3,column=1+2*k,columnspan=2,sticky="w",padx=2)
        self._L(fm,"Prism axis",4,0)
        cb=self._CB(fm,self.prism_ax,["auto","x","y","z"],4,1,w=6,columnspan=2)
        cb.bind("<<ComboboxSelected>>",lambda e:self._mesh_changed())
        bf=tk.Frame(fr,bg=C["panel"]); bf.pack(fill=tk.X,padx=4)
        self._btn(bf,"Update mesh & structure",self._mesh_update,bg=C["accent"]).pack(side=tk.LEFT,padx=2,pady=2)
        self.mesh_lbl=tk.Label(fr,text="",bg=C["panel"],fg=C["green"],font=self.F["mono"],anchor="w",justify="left")
        self.mesh_lbl.pack(fill=tk.X,padx=8,pady=2)
        self.dense_lbl=self._hint(fr,"")
        self._hint(fr,"y is depth (y = 0 is the top surface). For a 2-D cross-section keep Lz small in "
                      "nodes (Nz = 3-6); currents are then per Lz of width.")
        self._hint(fr,"Triangular (prisms): the cross-section normal to the prism axis is a Delaunay "
                      "triangulation, extruded along the axis. Round and sloped outlines (the shaped "
                      "templates: GAA nanowire, rounded FinFET) are meshed as they are, not as staircases, "
                      "and fine rows stay near the interfaces that need them. Box geometry gives the same "
                      "results as the rectangular mesh with fewer nodes. The graded setting does not apply.")
        fr=self._sec(p,"Adaptive mesh refinement")
        fm=tk.Frame(fr,bg=C["panel"]); fm.pack(fill=tk.X,padx=4,pady=4)
        ttk.Checkbutton(fm,text="Refine the mesh to the solution on ▶ Run (rectangular mesh)",
                        variable=self.amr_on).grid(row=0,column=0,columnspan=6,sticky="w",padx=4,pady=2)
        self._L(fm,"Passes",1,0); self._E(fm,self.amr_passes,1,1,5)
        self._L(fm,"Max nodes ×",1,2); self._E(fm,self.amr_budget,1,3,5)
        self._L(fm,"Threshold (kT/q)",2,0); self._E(fm,self.amr_kappa,2,1,5)
        self._btn(fm,"Clear refinement",self._amr_clear,bg=C["border"]).grid(row=2,column=2,columnspan=2,padx=2,sticky="w")
        self.amr_lbl=tk.Label(fr,text="no refinement",bg=C["panel"],fg=C["green"],font=self.F["small"],
                              anchor="w",justify="left")
        self.amr_lbl.pack(fill=tk.X,padx=8,pady=(0,2))
        self._hint(fr,"After the solve, every node is checked along each axis: where the potential, or the "
                      "quasi-Fermi potential of a carrier that matters there, bends away from the straight line "
                      "through its neighbours by more than the threshold (in kT/q = 26 mV), the mesh does not "
                      "resolve the solution - an unresolved space-charge region, an inversion layer, current "
                      "crowding. Those intervals are split (a new mesh line through the device) and the device is "
                      "solved again, starting from the interpolated solution; up to 'Passes' times, until "
                      "nothing is under-resolved or the mesh reaches 'Max nodes ×' the unrefined node count. "
                      "Uniform fields and resistors need no refinement and get none. The added lines stay for "
                      "sweeps and later runs (refine at the bias that matters most - e.g. the highest current - "
                      "then sweep) until 'Clear refinement' or a new template; they are saved with the device.")
        fr=self._sec(p,"Interface sheet charges")
        self.sheet_lbl=self._hint(fr,"none")

    def _page_regions(self,p):
        fr=self._sec(p,"Regions (applied in order - later rows override)")
        cols=("#","Label","Mat","Type","Doping cm⁻³","x0","x1","y0","y1","z0","z1")
        tf,self.rtree=self._tree(fr,cols,[30,170,56,40,78,52,52,52,52,52,52],height=9)
        tf.pack(fill=tk.BOTH,expand=True,padx=4,pady=4)
        self.rtree.bind("<<TreeviewSelect>>",lambda _:self._loadreg())
        fr2=self._sec(p,"Edit region")
        fm=tk.Frame(fr2,bg=C["panel"]); fm.pack(fill=tk.X,padx=4,pady=4)
        self._L(fm,"Material",0,0); self._CB(fm,self.rb_mat,list(MATS),0,1,w=8)
        self._L(fm,"Type",0,2); self._CB(fm,self.rb_dt,["n","p","i"],0,3,w=3)
        self._L(fm,"Doping (cm⁻³)",1,0); self._E(fm,self.rb_dp,1,1,10)
        self._L(fm,"x0 / x1",2,0); self._E(fm,self.rb_x0,2,1,8); self._E(fm,self.rb_x1,2,2,8,columnspan=2)
        self._L(fm,"y0 / y1",3,0); self._E(fm,self.rb_y0,3,1,8); self._E(fm,self.rb_y1,3,2,8,columnspan=2)
        self._L(fm,"z0 / z1",4,0); self._E(fm,self.rb_z0,4,1,8); self._E(fm,self.rb_z1,4,2,8,columnspan=2)
        self._L(fm,"Label",5,0); self._E(fm,self.rb_lbl,5,1,26,columnspan=3)
        bf=tk.Frame(fr2,bg=C["panel"]); bf.pack(fill=tk.X,padx=4,pady=4)
        items=[("+ Add",self._addreg,"#0a8f5a"),("✎ Update",self._editreg,C["accent"]),
               ("⧉ Duplicate",self._dupreg,"#0e7490"),("✕ Delete",self._delreg,"#a3243b"),
               ("▲ Up",self._regup,C["border"]),("▼ Down",self._regdn,C["border"]),
               ("Fill domain",self._fillreg,"#4f46e5"),("Clear all",self._clrreg,"#444")]
        for k,(t2,cmd,bg) in enumerate(items):
            self._btn(bf,t2,cmd,bg=bg).grid(row=k//4,column=k%4,padx=2,pady=2,sticky="ew")
        for c in range(4): bf.columnconfigure(c,weight=1)
        self._hint(fr2,"Select a row to load it into the form, edit, then Update. Coordinates in nm; "
                       "'i' = intrinsic. Insulators (SiO2, Al2O3) ignore the doping.")
        fr3=self._sec(p,"Doping profiles (implants, diffusions) - added to the regions")
        cols=("#","Label","Type","Kind","Peak cm⁻³","Face","Lv","Rp","r","Window (nm)")
        tf,self.itree=self._tree(fr3,cols,[30,150,40,48,72,40,50,46,36,170],height=4)
        tf.pack(fill=tk.BOTH,expand=True,padx=4,pady=4)
        self.itree.bind("<<TreeviewSelect>>",lambda _:self._loadimp())
        fm=tk.Frame(fr3,bg=C["panel"]); fm.pack(fill=tk.X,padx=4,pady=4)
        self._L(fm,"Type",0,0); self._CB(fm,self.ib_dt,["n","p"],0,1,w=3)
        self._L(fm,"Kind",0,2); self._CB(fm,self.ib_kind,list(Implant.KINDS),0,3,w=6)
        self._L(fm,"Face",0,4); cb=self._CB(fm,self.ib_face,list(Implant.FACES),0,5,w=4)
        cb.bind("<<ComboboxSelected>>",lambda _:self._imp_axes())
        self._L(fm,"Peak (cm⁻³)",1,0); self._E(fm,self.ib_peak,1,1,9,columnspan=2)
        self._L(fm,"Lv / Rp (nm)",1,3); self._E(fm,self.ib_Lv,1,4,6); self._E(fm,self.ib_Rp,1,5,6)
        self._L(fm,"Lateral r",2,0); self._E(fm,self.ib_lat,2,1,6)
        self.ia_lbl=self._L(fm,"x from / to",3,0); self._E(fm,self.ib_a0,3,1,8,columnspan=2); self._E(fm,self.ib_a1,3,3,8,columnspan=2)
        self.ib_lbl2=self._L(fm,"z from / to",4,0); self._E(fm,self.ib_b0,4,1,8,columnspan=2); self._E(fm,self.ib_b1,4,3,8,columnspan=2)
        self._L(fm,"Label",5,0); self._E(fm,self.ib_lbl,5,1,26,columnspan=5)
        bf=tk.Frame(fr3,bg=C["panel"]); bf.pack(fill=tk.X,padx=4,pady=4)
        items=[("+ Add",self._addimp,"#0a8f5a"),("✎ Update",self._editimp,C["accent"]),
               ("⧉ Duplicate",self._dupimp,"#0e7490"),("✕ Delete",self._delimp,"#a3243b"),
               ("Whole face",self._fullimp,"#4f46e5"),("Clear all",self._clrimp,"#444")]
        for k,(t2,cmd,bg) in enumerate(items):
            self._btn(bf,t2,cmd,bg=bg).grid(row=k//3,column=k%3,padx=2,pady=2,sticky="ew")
        for c in range(3): bf.columnconfigure(c,weight=1)
        self._hint(fr3,"A profile adds donors (n) or acceptors (p) to the semiconductor under a mask window "
                       "on one face (y0 = the top surface): 'gauss' = an implant, peak·exp(−((d − Rp)/Lv)²) at "
                       "depth d (Rp the projected range, Lv the straggle); 'erfc' = a diffusion from the surface, "
                       "peak·erfc(d/Lv). Under a mask edge it spreads sideways over r·Lv (lateral diffusion, "
                       "r ≈ 0.7-0.85 for Si); r = 0 is a sharp edge (SiC implants do not diffuse). The window is "
                       "given in nm along the face's two axes; an edge at or beyond the domain boundary is no edge. "
                       "The mesh refines at the junctions the profiles make; the net-doping map on the 3D Slicer tab "
                       "shows the result. A DMOS channel is the difference of a p-body and an n+ source diffusion "
                       "under one mask edge.")

    def _page_contacts(self,p):
        fr=self._sec(p,"Contacts")
        cols=("#","Label","Net","Face","BC","Metal","V","φm","EOT (stack)","Nox","Range (nm)")
        tf,self.ctree=self._tree(fr,cols,[30,150,60,56,60,70,56,46,90,52,260],height=8)
        tf.pack(fill=tk.BOTH,expand=True,padx=4,pady=4)
        self.ctree.bind("<<TreeviewSelect>>",lambda _:self._loadcon())
        fr2=self._sec(p,"Edit contact")
        fm=tk.Frame(fr2,bg=C["panel"]); fm.pack(fill=tk.X,padx=4,pady=4)
        self._L(fm,"Face",0,0); self._CB(fm,self.cb_face,Con.FNAME,0,1,w=8)
        self._L(fm,"BC",0,2); self._CB(fm,self.cb_bc,Con.BCNAME,0,3,w=9)
        self._L(fm,"V (V)",1,0); self._E(fm,self.cb_V,1,1,9)
        self._L(fm,"φm (eV)",1,2); self.cb_pm_e=self._E(fm,self.cb_pm,1,3,7)
        self._L(fm,"Metal",2,0); self._CB(fm,self.cb_metal,[METAL_NONE]+list(METALS),2,1,w=17,columnspan=3)
        self.metal_lbl=tk.Label(fm,text="",bg=C["panel"],fg=C["green"],font=self.F["small"],justify="left",anchor="w")
        self.metal_lbl.grid(row=3,column=0,columnspan=4,sticky="w",padx=4)
        self._L(fm,"Net",4,0); self._E(fm,self.cb_net,4,1,9)
        self._L(fm,"(same net = wired together)",4,2,columnspan=2)
        self.con_axis_lbl=tk.Label(fm,text="",bg=C["panel"],fg=C["yellow"],font=self.F["uib"])
        self.con_axis_lbl.grid(row=5,column=0,columnspan=4,sticky="w",padx=4,pady=(4,0))
        self.cb_face.trace_add("write",self._upd_con_axes)
        for v in (self.cb_metal,self.cb_bc,self.cb_face,self.cb_i0,self.cb_i1,self.cb_j0,self.cb_j1):
            v.trace_add("write",lambda *_:self._debounce("_metal_after",self._upd_metal,120))
        self.ci_lbl=self._L(fm,"i0 / i1 %",6,0); self._E(fm,self.cb_i0,6,1,8); self._E(fm,self.cb_i1,6,2,8)
        self.cj_lbl=self._L(fm,"j0 / j1 %",7,0); self._E(fm,self.cb_j0,7,1,8); self._E(fm,self.cb_j1,7,2,8)
        self.ck_lbl=self._L(fm,"k0 / k1 %",8,0); self._E(fm,self.cb_k0,8,1,8); self._E(fm,self.cb_k1,8,2,8)
        self._L(fm,"Gate tox (nm)",9,0); self._E(fm,self.cb_tox,9,1,8)
        self._L(fm,"Nox (q/cm²)",9,2); self._E(fm,self.cb_nox,9,3,9)
        self._L(fm,"Gate stack",10,0); self._E(fm,self.cb_stack,10,1,26,columnspan=3)
        self._L(fm,"Label",11,0); self._E(fm,self.cb_lbl,11,1,26,columnspan=3)
        bf=tk.Frame(fr2,bg=C["panel"]); bf.pack(fill=tk.X,padx=4,pady=4)
        items=[("+ Add",self._addcon,"#0a8f5a"),("✎ Update",self._editcon,C["accent"]),
               ("⧉ Duplicate",self._dupcon,"#0e7490"),("✕ Delete",self._delcon,"#a3243b"),
               ("Full face",self._full_face,C["border"]),("Clear all",self._clrcon,"#444")]
        for k,(t2,cmd,bg) in enumerate(items):
            self._btn(bf,t2,cmd,bg=bg).grid(row=k//3,column=k%3,padx=2,pady=2,sticky="ew")
        for c in range(3): bf.columnconfigure(c,weight=1)
        self._hint(fr2,"Ranges are % of the face's two in-plane axes (Box: % of X, Y and Z). "
                       "Ohmic = charge-neutral contact; Schottky uses φm; Metal: the contact is made of that "
                       "metal - its measured Schottky barrier on the semiconductor underneath (or the Cowley-Sze "
                       "pinning model) replaces φm, and thermionic emission plus tunnelling through the barrier "
                       "decide whether an 'Ohmic' contact really is ohmic (heavy doping) or rectifies (Solver "
                       "page, metal-contact physics); a gate takes the metal's work function. Gate on a semiconductor face = "
                       "oxide of thickness tox (EOT) with fixed charge Nox; Gate on oxide nodes or as a Box = "
                       "metal electrode. Gate stack (face gates, optional): layers from the semiconductor "
                       "outwards in nm, e.g. 'SiO2 0.5, HfO2 2.5' - it replaces tox (EOT computed from the "
                       "permittivities) and is what gate tunnelling sees; empty = SiO2 of thickness tox. "
                       "Contacts sharing a Net always have the same voltage - editing one member's V "
                       "updates the whole net.")
        self._upd_con_axes()

    def _page_defects(self,p):
        fr=self._sec(p,"Defects (applied in order)")
        cols=("#","Label","Kind","Shape (nm)","Centre x, y, z (nm)","Strength","Host")
        tf,self.dtree=self._tree(fr,cols,[34,190,190,110,150,130,60],height=8)
        tf.pack(fill=tk.BOTH,expand=True,padx=4,pady=4)
        self.dtree.bind("<<TreeviewSelect>>",lambda _:self._loaddef())
        self.def_sum=tk.Label(fr,text="no defects",bg=C["panel"],fg=C["green"],font=self.F["small"],
                              justify="left",anchor="w",wraplength=self._hint_wrap())
        self.def_sum.pack(fill=tk.X,padx=8,pady=(0,4)); self._hints=getattr(self,"_hints",[])+[self.def_sum]
        fr2=self._sec(p,"Edit defect")
        fm=tk.Frame(fr2,bg=C["panel"]); fm.pack(fill=tk.X,padx=4,pady=4)
        self._L(fm,"Category",0,0)
        cb=self._CB(fm,self.df_cat,SD.CATEGORIES,0,1,w=30,columnspan=4)
        cb.bind("<<ComboboxSelected>>",lambda e:self._def_cat_changed())
        self._L(fm,"Defect",1,0)
        self.df_kind_cb=self._CB(fm,self.df_kind,[],1,1,w=30,columnspan=4)
        self.df_kind_cb.bind("<<ComboboxSelected>>",lambda e:self._def_kind_changed())
        self.df_desc=tk.Label(fm,text="",bg=C["panel"],fg=C["text"],font=self.F["small"],justify="left",
                              anchor="w",wraplength=self._hint_wrap())
        self.df_desc.grid(row=2,column=0,columnspan=5,sticky="w",padx=4,pady=(0,4))
        self._hints.append(self.df_desc)
        self._L(fm,"Shape",3,0)
        self.df_shape_cb=self._CB(fm,self.df_shape,SD.SHAPES,3,1,w=10)
        self.df_shape_cb.bind("<<ComboboxSelected>>",lambda e:self._def_fields())
        self._L(fm,"Axis",3,2); self.df_axis_cb=self._CB(fm,self.df_axis,["x","y","z"],3,3,w=3)
        self._L(fm,"Centre x / y / z",4,0)
        self.df_ce=[self._E(fm,v,4,1+k,8) for k,v in enumerate((self.df_x,self.df_y,self.df_z))]
        self._btn(fm,"centre",self._def_centre,bg=C["border"]).grid(row=4,column=4,padx=2,sticky="w")
        self.df_sz_lbl=self._L(fm,"Size (nm)",5,0)
        self.df_se=[self._E(fm,v,5,1+k,8) for k,v in enumerate((self.df_a,self.df_b,self.df_c))]
        self.df_sz_txt=tk.Label(fm,text="",bg=C["panel"],fg=C["sub"],font=self.F["small"],anchor="w")
        self.df_sz_txt.grid(row=6,column=1,columnspan=4,sticky="w",padx=2)
        self._L(fm,"Density",7,0); self.df_dens_e=self._E(fm,self.df_dens,7,1,10)
        self.df_dens_u=self._L(fm,"",7,2,columnspan=3)
        self._L(fm,"D_it (cm⁻²eV⁻¹)",8,0); self.df_dit_e=self._E(fm,self.df_dit,8,1,10)
        self._L(fm,"Charge",8,2); self.df_q_e=self._E(fm,self.df_q,8,3,9)
        self.df_q_u=self._L(fm,"",8,4)
        self._L(fm,"Metal",9,0); self.df_metal_cb=self._CB(fm,self.df_metal,[m for m in METALS if "poly" not in m],9,1,w=10)
        self._L(fm,"Host",9,2)
        self._CB(fm,self.df_host,["(any)"]+sorted(SEMIS,key=lambda m:MATS[m]),9,3,w=8,columnspan=2)
        self._L(fm,"Level",10,0)
        lf=tk.Frame(fm,bg=C["panel"]); lf.grid(row=10,column=1,columnspan=4,sticky="w")
        self.df_lv_w=[ttk.Combobox(lf,textvariable=self.df_lt,values=["A","D","N"],state="readonly",width=3,font=self.F["ui"]),
                      ttk.Combobox(lf,textvariable=self.df_lr,values=["Ec","Ev","Ei"],state="readonly",width=4,font=self.F["ui"])]
        for w in self.df_lv_w: w.pack(side=tk.LEFT,padx=2)
        e=tk.Entry(lf,textvariable=self.df_lE,bg=C["field"],fg=C["text"],insertbackground=C["text"],relief="flat",
                   font=self.F["mono"],width=7,highlightbackground=C["border"],highlightcolor=C["accent"],highlightthickness=1)
        e.pack(side=tk.LEFT,padx=2); self.df_lv_w.append(e)
        tk.Label(lf,text="eV",bg=C["panel"],fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT)
        self._L(fm,"σn / σp (cm²)",11,0)
        self.df_lv_w+= [self._E(fm,self.df_lsn,11,1,9),self._E(fm,self.df_lsp,11,2,9)]
        self.df_lvl_txt=tk.Label(fm,text="",bg=C["panel"],fg=C["green"],font=self.F["small"],justify="left",
                                 anchor="w",wraplength=self._hint_wrap())
        self.df_lvl_txt.grid(row=12,column=0,columnspan=5,sticky="w",padx=4); self._hints.append(self.df_lvl_txt)
        self._L(fm,"Label",13,0); self._E(fm,self.df_lbl,13,1,30,columnspan=4)
        bf=tk.Frame(fr2,bg=C["panel"]); bf.pack(fill=tk.X,padx=4,pady=4)
        items=[("+ Add",self._adddef,"#0a8f5a"),("✎ Update",self._editdef,C["accent"]),
               ("⧉ Duplicate",self._dupdef,"#0e7490"),("✕ Delete",self._deldef,"#a3243b"),
               ("▲ Up",self._defup,C["border"]),("▼ Down",self._defdn,C["border"]),
               ("Clear all",self._clrdef,"#444")]
        for k,(t2,cmd,bg) in enumerate(items):
            self._btn(bf,t2,cmd,bg=bg).grid(row=k//4,column=k%4,padx=2,pady=2,sticky="ew")
        for c in range(4): bf.columnconfigure(c,weight=1)
        self._hint(fr2,"Pick a category and a defect: the library values (literature, editable) fill the form. "
                       "Geometry in nm (y = depth); the centre is ignored by 'everywhere'. Size: sphere = "
                       "diameter; box = dx, dy, dz; cylinder = diameter and length along its axis (0 = through the "
                       "device); slab = thickness along its normal axis and the two widths (0 = across the device). "
                       "Deep levels: acceptor (−) when filled, donor (+) when empty, neutral = recombination only; "
                       "energy below Ec, above Ev or from midgap (Ei); editing the level replaces the first level "
                       "of the defect. Host = the semiconductor the defect lives in. Inclusions (voids, oxide "
                       "and metal particles) replace the material in their shape; a metal particle pins the Fermi "
                       "level at its Schottky barrier. Later rows override earlier ones where inclusions overlap.")
        fr3=self._sec(p,"Random scatter")
        fm=tk.Frame(fr3,bg=C["panel"]); fm.pack(fill=tk.X,padx=4,pady=4)
        ttk.Radiobutton(fm,text="Number",variable=self.sc_mode,value="count",
                        command=self._def_sc_unit).grid(row=0,column=0,sticky="w",padx=4)
        ttk.Radiobutton(fm,text="Density",variable=self.sc_mode,value="density",
                        command=self._def_sc_unit).grid(row=0,column=1,sticky="w")
        self._E(fm,self.sc_n,0,2,9); self.sc_unit=self._L(fm,"",0,3,columnspan=2)
        self._L(fm,"Seed",1,0); self._E(fm,self.sc_seed,1,1,8)
        self._L(fm,"Size ±%",1,2); self._E(fm,self.sc_spread,1,3,6)
        for k,ax in enumerate("xyz"):
            self._L(fm,f"{ax}0 / {ax}1",2+k,0)
            self._E(fm,self.sc_box[2*k],2+k,1,8); self._E(fm,self.sc_box[2*k+1],2+k,2,8)
        self._btn(fm,"whole device",self._def_sc_whole,bg=C["border"]).grid(row=2,column=3,columnspan=2,padx=2,sticky="w")
        bf=tk.Frame(fr3,bg=C["panel"]); bf.pack(fill=tk.X,padx=4,pady=2)
        self._btn(bf,"⁘ Scatter the form's defect",self._def_scatter,bg="#7a3fc4").pack(side=tk.LEFT,padx=2)
        gf=tk.Frame(fr3,bg=C["panel"]); gf.pack(fill=tk.X,padx=4,pady=2)
        tk.Label(gf,text="Group",bg=C["panel"],fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT,padx=(4,2))
        self.sc_grp_cb=ttk.Combobox(gf,textvariable=self.sc_grp,values=[],state="readonly",width=28,font=self.F["ui"])
        self.sc_grp_cb.pack(side=tk.LEFT,padx=2)
        self._btn(gf,"✕ Remove group",self._def_rmgroup,bg="#a3243b").pack(side=tk.LEFT,padx=4)
        self._hint(fr3,"Scatters copies of the defect in the form at random centres inside the box (reproducible "
                       "with the seed; sizes varied by ±%). Density: per cm³ of the box, or per cm² of the plane "
                       "normal to the axis for lines through the whole device (e.g. a threading-dislocation "
                       "density). Scattered defects are ordinary rows afterwards, kept together as a group.")
        self._hint(fr3,f"Mesh: the graded mesh is made denser through the first {SD.REFINE_MAX} voids, particles, "
                       "lines and planes (the node count stays Nx × Ny × Nz; boxes get exact faces). Numbers of "
                       "states are exact on any mesh - deep levels in a shape smaller than the cells are spread "
                       "over the nearest nodes, and interface states carry the true surface area. A void or "
                       "particle smaller than the cells around it cannot replace whole cells without growing "
                       "several times its size, so it acts through its surface states only; the summary above "
                       "says so after a run - raise Nx/Ny/Nz (or add dense planes) to resolve it.")
        for e in self.df_ce+self.df_se+[self.df_dens_e,self.df_dit_e,self.df_q_e]+self.df_lv_w[2:]:
            e.configure(disabledbackground=C["panel"],disabledforeground=C["disfg2"])
        self._def_cat_changed(); self._def_kind_changed()
        self._def_sc_unit()

    # ─── DEFECT CRUD ───────────────────────────────────────────
    def _def_cat_changed(self):
        names=[n for n,d in SD.LIB.items() if d["cat"]==self.df_cat.get()]
        self.df_kind_cb.configure(values=names)
        if names and self.df_kind.get() not in names:
            self.df_kind.set(names[0]); self._def_kind_changed()
    def _def_kind_changed(self,fill=True):
        p=SD.LIB.get(self.df_kind.get())
        if p is None: return
        self.df_desc.config(text=p["desc"])
        if fill:
            d=SD.Defect(self.df_kind.get())
            self._def_to_form(d,label=False,centre=False)
            self._def_fill_level(p)
        self._def_fields()
    def _def_fill_level(self,p):
        if p["levels"]:
            lv=p["levels"][0]
            self.df_lt.set(lv.type); self.df_lr.set(lv.ref); self.df_lE.set(f"{lv.E:g}")
            self.df_lsn.set(f"{lv.sn:g}"); self.df_lsp.set(f"{lv.sp:g}")
    def _def_fields(self):
        """Enable the form fields the chosen defect uses; units and size labels."""
        p=SD.LIB.get(self.df_kind.get())
        if p is None: return
        g=p["geom"]
        shapes={"inclusion":["sphere","box","cylinder"],"line":["cylinder"],"plane":["slab"]}.get(g,SD.SHAPES)
        self.df_shape_cb.configure(values=shapes)
        if self.df_shape.get() not in shapes: self.df_shape.set(shapes[0])
        sh=self.df_shape.get()
        def st(w,on,ro=False): w.configure(state=("readonly" if ro else "normal") if on else "disabled")
        labs=SD.SIZE_LABELS.get(sh,("","",""))
        for e,l in zip(self.df_se,labs): st(e,bool(l))
        self.df_sz_txt.config(text=" / ".join(l for l in labs if l) if any(labs) else "(whole host material)")
        for e in self.df_ce: st(e,sh!="everywhere")
        st(self.df_axis_cb,sh in ("cylinder","slab"),True)
        dens_on=g in ("volume","uniform","fluence","line") or (g=="plane" and bool(p["levels"]))
        st(self.df_dens_e,dens_on)
        self.df_dens_u.config(text=SD.DENSITY_UNIT.get(g,"") if dens_on else "")
        st(self.df_dit_e,(g=="inclusion" and not p["pin"]) or g=="interface" or (g=="plane" and p["dit"]>0))
        q_on=g in ("interface","charge"); st(self.df_q_e,q_on)
        self.df_q_u.config(text=("q/cm²" if g=="interface" else "q/cm³") if q_on else "")
        st(self.df_metal_cb,bool(p["pin"]),True)
        for w in self.df_lv_w: st(w,bool(p["levels"]),isinstance(w,ttk.Combobox))
        if p["levels"]:
            unit={"fluence":" cm⁻¹ (introduction rate)","interface":" cm⁻²"}.get(g,"")
            txt=["Levels:"]+[f"  {lv.text()}"+(f", {'η' if g=='fluence' else '×'} {lv.w:g}{unit}"
                                                if lv.w!=1. else "") for lv in p["levels"]]
            if len(p["levels"])>1: txt.append("  (the level fields edit the first one)")
            self.df_lvl_txt.config(text="\n".join(txt))
        else:
            self.df_lvl_txt.config(text="")
    def _def_to_form(self,d,label=True,centre=True):
        self.df_shape.set(d.shape); self.df_axis.set(d.axis)
        for v,x in (((self.df_x,d.x),(self.df_y,d.y),(self.df_z,d.z)) if centre else ())+((self.df_a,d.a),(self.df_b,d.b),(self.df_c,d.c)):
            v.set(f"{x:.6g}")
        self.df_dens.set(f"{d.density:g}"); self.df_dit.set(f"{d.dit:g}"); self.df_q.set(f"{d.charge:g}")
        if d.metal: self.df_metal.set(d.metal)
        self.df_host.set(d.host or "(any)")
        if label: self.df_lbl.set(d.label)
        else: self.df_lbl.set("")
        if not centre:                                # keep the form's centre if it lies in the device
            try:
                L3=(float(self.Lx.get()),float(self.Ly.get()),float(self.Lz.get()))
                if not all(0<=float(v.get())<=Lq for v,Lq in zip((self.df_x,self.df_y,self.df_z),L3)):
                    self._def_centre()
            except Exception: self._def_centre()
    def _def_centre(self):
        for v,L in ((self.df_x,self.Lx),(self.df_y,self.Ly),(self.df_z,self.Lz)):
            try: v.set(f"{0.5*float(L.get()):.6g}")
            except Exception: pass
    def _def_from_form(self):
        k=self.df_kind.get(); p=SD.LIB.get(k)
        if p is None: messagebox.showerror("Defect","Choose a defect from the library."); return None
        try:
            f=lambda v:float(str(v.get()).strip() or 0.)
            x,y,z,a,b,c=(f(v) for v in (self.df_x,self.df_y,self.df_z,self.df_a,self.df_b,self.df_c))
            dens,dit,q=f(self.df_dens),f(self.df_dit),f(self.df_q)
            E,sn,sp=f(self.df_lE),f(self.df_lsn),f(self.df_lsp)
        except Exception:
            messagebox.showerror("Defect","Centre, size, density, D_it, charge and level fields must be numbers."); return None
        sh=self.df_shape.get(); labs=SD.SIZE_LABELS.get(sh,("","",""))
        if labs[0] and a<=0: messagebox.showerror("Defect",f"The {labs[0]} must be larger than 0 nm."); return None
        if sh=="box" and min(b,c)<=0: messagebox.showerror("Defect","A box needs dx, dy and dz > 0 nm."); return None
        if min(b,c)<0 or dens<0 or dit<0:
            messagebox.showerror("Defect","Sizes, densities and D_it cannot be negative."); return None
        level=None
        if p["levels"]:
            lv=p["levels"][0]
            if sn<=0 or sp<=0: messagebox.showerror("Defect","Capture cross sections must be > 0."); return None
            if (self.df_lr.get()!="Ei" and not 0.<=E<=6.5) or (self.df_lr.get()=="Ei" and abs(E)>3.3):
                messagebox.showerror("Defect","The level must lie in the gap: 0…Eg below Ec / above Ev, "
                                              "or −Eg/2…+Eg/2 from midgap."); return None
            cur=(self.df_lt.get(),self.df_lr.get(),E,sn,sp)
            if ((cur[0],cur[1])!=(lv.type,lv.ref) or abs(E-lv.E)>1e-9 or abs(sn/lv.sn-1.)>1e-6
                    or abs(sp/lv.sp-1.)>1e-6):
                level=cur
        host=self.df_host.get(); host="" if host=="(any)" else host
        return SD.Defect(k,shape=sh,x=x,y=y,z=z,a=a,b=b,c=c,axis=self.df_axis.get(),density=dens,dit=dit,
                         charge=q,metal=self.df_metal.get() if p["pin"] else p["metal"],level=level,host=host,
                         label=self.df_lbl.get().strip())
    def _adddef(self):
        d=self._def_from_form()
        if d: self.defects.append(d); self._rfd(); self._select(self.dtree,len(self.defects)-1,False)
    def _editdef(self):
        i=self._sel_idx(self.dtree)
        if i is None: messagebox.showinfo("Defect","Select a defect in the table first."); return
        d=self._def_from_form()
        if d: d.group=self.defects[i].group; self.defects[i]=d; self._rfd()
    def _dupdef(self):
        i=self._sel_idx(self.dtree)
        if i is None: return
        d=SD.Defect.from_dict(self.defects[i].to_dict()); d.label+=" copy"; d.group=""
        self.defects.insert(i+1,d); self._rfd(); self._select(self.dtree,i+1,False)
    def _loaddef(self):
        if getattr(self,"_noload",False): return
        i=self._sel_idx(self.dtree)
        if i is None or i>=len(self.defects): return
        d=self.defects[i]; p=d.preset()
        self.df_cat.set(p["cat"])
        self.df_kind_cb.configure(values=[n for n,q in SD.LIB.items() if q["cat"]==p["cat"]])
        self.df_kind.set(d.kind); self._def_kind_changed(fill=False)
        self._def_to_form(d)
        lv=d.levels()
        if lv:
            self.df_lt.set(lv[0].type); self.df_lr.set(lv[0].ref); self.df_lE.set(f"{lv[0].E:g}")
            self.df_lsn.set(f"{lv[0].sn:g}"); self.df_lsp.set(f"{lv[0].sp:g}")
        self._def_fields()
    def _deldef(self):
        i=self._sel_idx(self.dtree)
        if i is not None: del self.defects[i]; self._rfd()
    def _defup(self):
        i=self._sel_idx(self.dtree)
        if i: self.defects[i-1],self.defects[i]=self.defects[i],self.defects[i-1]; self._rfd(); self._select(self.dtree,i-1,False)
    def _defdn(self):
        i=self._sel_idx(self.dtree)
        if i is not None and i<len(self.defects)-1:
            self.defects[i],self.defects[i+1]=self.defects[i+1],self.defects[i]; self._rfd(); self._select(self.dtree,i+1,False)
    def _clrdef(self):
        if self.defects and messagebox.askyesno("Defects","Delete all defects?"): self.defects.clear(); self._rfd()
    def _def_sc_unit(self):
        self.sc_unit.config(text="defects" if self.sc_mode.get()=="count" else "cm⁻³ (lines: cm⁻²)")
    def _def_sc_whole(self):
        for k,L in enumerate((self.Lx,self.Ly,self.Lz)):
            self.sc_box[2*k].set("0"); self.sc_box[2*k+1].set(f"{float(L.get()):g}")
    def _def_scatter(self):
        d=self._def_from_form()
        if d is None: return
        if d.shape=="everywhere":
            messagebox.showinfo("Scatter","This defect fills its host material already - choose a shape to scatter it."); return
        try:
            L3=(float(self.Lx.get()),float(self.Ly.get()),float(self.Lz.get()))
            bx=[float(v.get()) for v in self.sc_box]; val=float(self.sc_n.get())
            seed=int(float(self.sc_seed.get())); spread=float(self.sc_spread.get())/100.
        except Exception:
            messagebox.showerror("Scatter","Number/density, seed, spread and box must be numbers."); return
        if bx[1]<=bx[0] and bx[3]<=bx[2] and bx[5]<=bx[4]: bx=[0.,L3[0],0.,L3[1],0.,L3[2]]
        lo=np.clip([bx[0],bx[2],bx[4]],0.,L3); hi=np.clip([bx[1],bx[3],bx[5]],0.,L3)
        if np.any(hi<=lo): messagebox.showerror("Scatter","The box must have x1 > x0, y1 > y0, z1 > z0 inside the device."); return
        if not 0.<=spread<1.: messagebox.showerror("Scatter","Size spread must be 0…99 %."); return
        if self.sc_mode.get()=="count": n=int(round(val)); how=f"{n}"
        else:
            nexp=SD.count_for_density(d,val,L3,(lo,hi)); n=int(round(nexp))
            how=f"{val:g} {'cm⁻²' if (d.shape=='cylinder' and d.b<=0) else 'cm⁻³'} → {nexp:.3g}"
            if n<1:
                messagebox.showinfo("Scatter",f"That density gives {nexp:.2g} defects in the box - fewer than one. "
                                               f"Enlarge the box or raise the density."); return
        if n<1: return
        if n>5000: messagebox.showerror("Scatter",f"{n} defects is too many (at most 5000)."); return
        if n>500 and not messagebox.askyesno("Scatter",f"Scatter {n} defects? Each one is mapped onto the mesh "
                                                      f"separately, which takes a few seconds per thousand."): return
        new=SD.scatter(d,n,(lo,hi),seed,spread)
        self.defects.extend(new); self._rfd()
        self.sc_grp.set(new[0].group)
        self._log(f"Scattered {how} × {d.kind} (seed {seed}) in x {lo[0]:g}-{hi[0]:g}, y {lo[1]:g}-{hi[1]:g}, "
                  f"z {lo[2]:g}-{hi[2]:g} nm")
    def _def_rmgroup(self):
        g=self.sc_grp.get()
        if not g: return
        n=sum(1 for d in self.defects if d.group==g)
        self.defects=[d for d in self.defects if d.group!=g]; self._rfd()
        self._log(f"Removed the {n} defects of group '{g}'")
    def _rfd(self,redraw=True):
        tv=self.dtree; sel=tv.selection(); idx=tv.index(sel[0]) if sel else None
        tv.delete(*tv.get_children())
        for k,d in enumerate(self.defects):
            cen="-" if d.shape=="everywhere" else f"{d.x:.4g}, {d.y:.4g}, {d.z:.4g}"
            tv.insert("","end",values=(k,d.label,d.kind,d.describe(),cen,d.strength_text(),d.host or "any"))
        if idx is not None and idx<len(self.defects): self._select(tv,idx,load=False)
        groups=[]
        for d in self.defects:
            if d.group and d.group not in groups: groups.append(d.group)
        self.sc_grp_cb.configure(values=groups)
        if self.sc_grp.get() not in groups: self.sc_grp.set(groups[-1] if groups else "")
        self._def_summary()
        if redraw: self._geometry_changed()
    def _def_summary(self,notes=None):
        if not self.defects: txt="no defects"
        else:
            n=len(self.defects); ng=len({d.group for d in self.defects if d.group})
            nm=sum(1 for d in self.defects if d.preset()["geom"] in ("inclusion","line","plane") and d.shape!="everywhere")
            txt=f"{n} defect{'s' if n>1 else ''}"+(f" ({ng} scattered group{'s' if ng>1 else ''})" if ng else "")
            if nm>SD.REFINE_MAX: txt+=f" · {nm-SD.REFINE_MAX} voids/particles/lines/planes beyond the first {SD.REFINE_MAX} get no mesh refinement"
        if notes: txt+="\n⚠ "+"\n⚠ ".join(notes)
        self.def_sum.config(text=txt,fg=C["yellow"] if notes else C["green"])

    # ─── DEFECT DRAWING ────────────────────────────────────────
    _DEF_DRAW_MAX=1500
    _DEF_CAT_COL={"Point defects & contamination":"#fb923c","Radiation damage":"#e879f9","Interfaces":"#22d3ee",
                  "Extended defects":"#a3e635","SiC · GaN · GaAs":"#f472b6"}
    @classmethod
    def _def_color(cls,d):
        p=d.preset()
        if p["geom"]=="inclusion":
            return "#facc15" if p["pin"] else ("#93c5fd" if p["material"]=="SiO2" else "#f1f5f9")
        return cls._DEF_CAT_COL.get(p["cat"],"#fb923c")
    def _draw_defects_2d(self,ax,defects,H,Vv,N,pos,L3,overlay=False):
        """Defects in a section plane: those the plane cuts filled (overlay on a
        solution map: outlined), the others as dotted outlines of their
        projection (structure view only).  Returns the number cut."""
        from matplotlib.patches import Circle,Rectangle
        if not defects: return 0
        span=max(L3["xyz".index(H)],L3["xyz".index(Vv)]); thin=0.004*span; tol=1e-9*max(L3); ncut=0
        for d in defects[:self._DEF_DRAW_MAX]:
            sec=defect_section(d,H,Vv,N,pos,L3,tol)
            if sec is None or (overlay and not sec[0]): continue
            cut,kind,g=sec; col=self._def_color(d); ncut+=bool(cut)
            if cut and not overlay: kw=dict(facecolor=col,edgecolor=col,alpha=0.6,lw=1.0,zorder=5)
            elif cut: kw=dict(facecolor="none",edgecolor=col,alpha=0.95,lw=1.1,zorder=6)
            else: kw=dict(facecolor="none",edgecolor=col,alpha=0.5,lw=0.9,ls=":",zorder=4)
            if kind=="circle":
                ax.add_patch(Circle((g[0],g[1]),max(g[2],0.5*thin),**kw))
            else:
                h0,v0,h1,v1=g
                if h1-h0<thin: m=0.5*(h0+h1); h0,h1=m-0.5*thin,m+0.5*thin
                if v1-v0<thin: m=0.5*(v0+v1); v0,v1=m-0.5*thin,m+0.5*thin
                ax.add_patch(Rectangle((h0,v0),h1-h0,v1-v0,**kw))
        return ncut
    def _draw_defects_3d(self,a3,defects,L3):
        if not defects: return
        xs,zs,ys,ss,cs=[],[],[],[],[]; Lm=max(L3)
        for d in defects[:self._DEF_DRAW_MAX]:
            if d.shape=="everywhere": continue
            col=self._def_color(d); lo,hi=d.extent(L3)
            if d.shape in ("sphere","box"):
                xs.append(d.x); zs.append(d.z); ys.append(-d.y); cs.append(col)
                ss.append(float(np.clip((float(np.max(hi-lo))/Lm*260.)**2,6.,500.)))
            elif d.shape=="cylinder":
                q="xyz".index(d.axis); a=np.array([d.x,d.y,d.z]); b=a.copy(); a[q]=lo[q]; b[q]=hi[q]
                a3.plot([a[0],b[0]],[a[2],b[2]],[-a[1],-b[1]],color=col,lw=1.6,alpha=0.9)
            else:
                q="xyz".index(d.axis); o=[k for k in range(3) if k!=q]; pts=[]
                for u,v in ((0,0),(1,0),(1,1),(0,1)):
                    pp=np.array([d.x,d.y,d.z],float); pp[o[0]]=(lo,hi)[u][o[0]]; pp[o[1]]=(lo,hi)[v][o[1]]
                    pts.append((pp[0],pp[2],-pp[1]))
                a3.add_collection3d(Poly3DCollection([pts],alpha=0.22,facecolor=col,edgecolor=col,linewidth=0.5))
        if xs: a3.scatter(xs,zs,ys,s=ss,c=cs,depthshade=False,edgecolors="#111111",linewidths=0.3,alpha=0.95)
    def _defect_legend(self,defects):
        from matplotlib.lines import Line2D
        if not defects: return []
        by={}
        for d in defects: by.setdefault(d.kind,[]).append(d)
        out=[Line2D([0],[0],color="none",label="Defects (dotted: off this plane)")]
        for k,ds in by.items():
            d=ds[0]; col=self._def_color(d)
            where=(" everywhere"+(f" in {d.host}" if d.host else "")) if d.shape=="everywhere" else ""
            lab=f"{k}{f' ×{len(ds)}' if len(ds)>1 else ''}: {d.strength_text()}{where}"
            out.append(Line2D([0],[0],marker="o",ls="none",markersize=7,markerfacecolor=col,markeredgecolor=col,
                              label=textwrap.fill(lab,34,subsequent_indent="  ")))
        return out
    def _defect_at(self,P,H,Vv,N,pos,L3):
        """The defect drawn under the point P (dict of x, y, z) in the section, or None."""
        span=max(L3["xyz".index(H)],L3["xyz".index(Vv)]); thin=0.006*span
        for d in reversed(self.defects[:self._DEF_DRAW_MAX]):
            sec=defect_section(d,H,Vv,N,pos,L3)
            if sec is None or not sec[0]: continue
            _,kind,g=sec
            if kind=="circle":
                if (P[H]-g[0])**2+(P[Vv]-g[1])**2<=max(g[2],thin)**2: return d
            elif min(g[0],g[2])-thin<=P[H]<=max(g[0],g[2])+thin and min(g[1],g[3])-thin<=P[Vv]<=max(g[1],g[3])+thin:
                return d
        return None

    def _page_solver(self,p):
        fr=self._sec(p,"Physics")
        fm=tk.Frame(fr,bg=C["panel"]); fm.pack(fill=tk.X,padx=4,pady=4)
        self._L(fm,"Temperature (K)",0,0); self._E(fm,self.T,0,1,8)
        self._L(fm,"Background SRH τ0 (s)",11,0); self._E(fm,self.tau0,11,1,8)
        self._L(fm,"empty = material",11,2)
        self._L(fm,"4H-SiC c-axis",12,0); self._CB(fm,self.caxis,list(CAXES),12,1,w=5)
        self._L(fm,"along it: μn +20 %, μp −13 %",12,2)
        for k,(txt,var) in enumerate([("Band-gap narrowing (Klaassen)",self.m_bgn),
                                      ("SRH lifetime τ(N)",self.m_tau),
                                      ("Velocity saturation",self.m_vsat),
                                      ("Quantum confinement at oxide interfaces (MLDA)",self.m_qc),
                                      ("Surface mobility (Lombardi; SiC: + Coulomb on interface charge)",self.m_lb),
                                      ("Gate tunnelling (direct + Fowler-Nordheim)",self.m_tun),
                                      ("Metal contacts: thermionic emission + image-force lowering",self.m_te),
                                      ("Tunnelling through Schottky barriers (field emission)",self.m_sbt),
                                      ("Impact ionisation (avalanche breakdown)",self.m_ii),
                                      ("Incomplete ionisation of dopants (4H-SiC: N, Al)",self.m_inc)]):
            ttk.Checkbutton(fm,text=txt,variable=var).grid(row=1+k,column=0,columnspan=3,sticky="w",padx=4,pady=1)
        self._hint(fr,"MLDA, Lombardi and gate tunnelling matter for thin-oxide MOS devices: MLDA pushes the "
                      "inversion layer ~1 nm off the oxide (V_th up, gate capacitance down), Lombardi lowers "
                      "the channel mobility with the normal field, and tunnelling lets current flow through "
                      "the gate stack (see each gate's stack on the Contacts page). The metal-contact models act "
                      "on Schottky contacts and on contacts with a metal: carriers cross the interface by "
                      "thermionic emission over the image-force-lowered barrier and by tunnelling through it "
                      "(Tsu-Esaki with WKB), so a metal on heavily doped silicon is ohmic and on lightly doped "
                      "silicon rectifies. Off: a Schottky contact is the classic fixed-density barrier and an "
                      "Ohmic contact with a metal stays ideal. Templates set these switches.")
        self._hint(fr,"Impact ionisation: carriers accelerated by a high field knock out electron-hole pairs "
                      "(Chynoweth law with the van Overstraeten-de Man coefficients for Si; GaAs, 4H-SiC and GaN "
                      "from the literature, see the Help). It turns a reverse-biased junction's current into an "
                      "avalanche: the I-V tab then reports the breakdown voltage where the current runs away. "
                      "Near breakdown the multiplication grows without bound and the solver stops converging; "
                      "the last converged points mark BV. Off: fields can be read, breakdown cannot.")
        self._hint(fr,"Background SRH τ0: the lifetime of the semiconductors' built-in midgap recombination "
                      "(empty = material defaults: Si 10 µs, Ge 1 ms, 4H-SiC 1 µs for electrons and 0.1 µs for "
                      "holes, GaN 10 ns, GaAs 1 ns; τ(N) still "
                      "divides it by 1 + N/Nref). 1e-3 = float-zone-quality silicon, 'none' = no background SRH at "
                      "all, so only the deep levels of the Defects page recombine - the clean way to study what "
                      "a defect does.")
        self._hint(fr,"Incomplete ionisation: in 4H-SiC the dopant levels are deep (N 71/124 meV on its two "
                      "lattice sites, Al 225 meV), so only part of the dopants give up their carriers - at 300 K "
                      "~6 % of 1e18 cm⁻³ aluminium. Depleted regions are fully ionised. Off: every dopant ionised, "
                      "as before v0.2.5. Silicon and the other materials are always fully ionised.")
        self._hint(fr,"4H-SiC c-axis: the hexagonal crystal conducts electrons about 20 % better along its "
                      "c-axis than across it, holes about 13 % worse (Burin et al. 2024). The low-field mobility "
                      "of the material data is the in-plane value; edges along the c-axis get μ∥ (on the "
                      "triangular-prism mesh: the tensor projected on each edge). y = the wafer normal of the "
                      "vertical templates (the drift region conducts along c, the MOS channel across it); "
                      "off = isotropic, as before v0.2.5. Velocity saturation stays isotropic.")
        fr=self._sec(p,"Iterations & tolerances")
        fm=tk.Frame(fr,bg=C["panel"]); fm.pack(fill=tk.X,padx=4,pady=4)
        self._L(fm,"Solver",0,0); cb=self._CB(fm,self.dc_method,list(DC_METHODS),0,1,w=9)
        cb.bind("<<ComboboxSelected>>",lambda e:self._tr_note(),add="+")
        rows=[("Gummel iterations per bias step",self.max_g),("Tolerance (V)",self.tol_p),
              ("Terminal-current rel. tolerance",self.tol_c),("CG iterations (Poisson)",self.max_p),
              ("BiCGSTAB iterations (continuity)",self.max_c)]
        for k,(t,v) in enumerate(rows):
            self._L(fm,t,k+1,0); self._E(fm,v,k+1,1,10)
        self._hint(fr,"Solver: 'auto' solves the three equations together by Newton's method (ψ, n, p; "
                      "own sparse direct solver) where it fits the mesh - a quasi-1-D device, a 2-D device "
                      "(one that is the same along z: one layer is solved), or a small 3-D mesh - and falls "
                      "back to the Gummel loop where Newton fails at a short bias step; 3-10x faster on the 2-D "
                      "power templates and, near the solution, converging quadratically, so its result is the "
                      "more accurate one. 'newton': Newton only (a failure stops the sweep). 'gummel': the "
                      "Gummel loop only (solves the equations one after the other; as in v0.2.7). Transients "
                      "follow: Newton unless 'gummel'. Large 3-D meshes and prism meshes use the Gummel loop.")
        fr=self._sec(p,"Performance")
        fm=tk.Frame(fr,bg=C["panel"]); fm.pack(fill=tk.X,padx=4,pady=4)
        self._L(fm,"CPU threads",0,0)
        sp=ttk.Spinbox(fm,from_=1,to=max(1,self.ncpu),textvariable=self.threads,width=5,
                       command=self._set_threads,font=self.F["mono"])
        sp.grid(row=0,column=1,padx=2,pady=2,sticky="w"); sp.bind("<Return>",lambda e:self._set_threads())
        self._L(fm,f"of {self.ncpu}",0,2)
        ttk.Checkbutton(fm,text="Continue from the previous solution when only voltages changed",
                        variable=self.reuse_sol).grid(row=1,column=0,columnspan=3,sticky="w",padx=4,pady=2)
        self._hint(fr,"Gummel loop: Newton-Poisson (multigrid CG) + Scharfetter-Gummel continuity (multigrid "
                      "BiCGSTAB), Anderson-accelerated; coupled Newton: nested-dissection multifrontal LU. Both "
                      "with adaptive bias continuation. Defaults suit every template; raise 'Gummel iterations' "
                      "if a hard bias point stops early.")

    def _page_sweep(self,p):
        fr=self._sec(p,"Sweep")
        mf=tk.Frame(fr,bg=C["panel"]); mf.pack(fill=tk.X,padx=4,pady=(4,0))
        for val,txt in (("sweep","I-V sweep (DC)"),("transient","Transient (time domain)")):
            ttk.Radiobutton(mf,text=txt,variable=self.run_mode,value=val,command=self._run_mode_changed).pack(side=tk.LEFT,padx=4)
        Tip(mf,"What ↔ (F6) runs: a DC sweep of one terminal's voltage, or a time-domain run -\n"
               "one terminal driven by a source waveform (sine, square, pulse, step …) through\n"
               "a series R and L, the charge stored in the device followed in time.",self.F["small"])
        self.sw_box=tk.Frame(fr,bg=C["panel"]); self.sw_box.pack(fill=tk.X)
        fm=tk.Frame(self.sw_box,bg=C["panel"]); fm.pack(fill=tk.X,padx=4,pady=4)
        self._L(fm,"Swept terminal",0,0)
        self.cb_tgt=self._CB(fm,self.iv_tgt,[],0,1,w=26,columnspan=3)
        self._L(fm,"V start",1,0); self._E(fm,self.ivS,1,1,9)
        self._L(fm,"V end",1,2); self._E(fm,self.ivE,1,3,9)
        self._L(fm,"Points",2,0); self._E(fm,self.ivN,2,1,9)
        self._L(fm,"Floating (I = 0)",3,0)
        self.cb_flt=self._CB(fm,self.iv_flt,["(none)"],3,1,w=26,columnspan=3)
        self._L(fm,"Plot current of",4,0)
        self.cb_out=self._CB(fm,self.iv_out,["auto"],4,1,w=26,columnspan=3)
        self._L(fm,"BV knee (A/cm²)",5,0); self._E(fm,self.bv_thr,5,1,9)
        self._L(fm,"0 = off",5,2)
        ttk.Checkbutton(fm,text="Adaptive refinement of steep transfer curves",
                        variable=self.iv_refine).grid(row=6,column=0,columnspan=4,sticky="w",padx=4,pady=1)
        ttk.Checkbutton(fm,text="Live plot while sweeping",
                        variable=self.iv_live).grid(row=7,column=0,columnspan=4,sticky="w",padx=4,pady=1)
        cb=ttk.Checkbutton(fm,text="Capacitances (quasi-static C-V)",variable=self.iv_cap)
        cb.grid(row=8,column=0,columnspan=4,sticky="w",padx=4,pady=1)
        Tip(cb,"At every point also the capacitances: each terminal is moved by a few mV and\n"
               "re-solved, and the change of every terminal's charge (Gauss's law) gives\n"
               "C_ij = dQ_i/dV_j (2-4 extra solves per point).  Sweep the drain of a MOSFET\n"
               "with the gate at 0 V for C_iss, C_oss and C_rss (the datasheet curves);\n"
               "a diode or a MOS capacitor gives C(V).  Exact in the off state (no DC current\n"
               "between the terminals); with a channel on the split of the channel charge\n"
               "between source and drain is an approximation (the I-V tab says so).",self.F["small"])
        self._hint(self.sw_box,"The swept terminal may be a whole net (all members move together). A floating "
                      "terminal is solved for zero current at every point - e.g. an inverter output - which "
                      "turns the sweep into a transfer curve. All other contacts stay at the voltages in the "
                      "Contacts page.")
        self.tr_box=tk.Frame(fr,bg=C["panel"]); self._tr_fields(self.tr_box)
        self.sw_bf=bf=tk.Frame(fr,bg=C["panel"]); bf.pack(fill=tk.X,padx=4,pady=4)
        self.b_swp2=self._btn(bf,"↔ Run sweep (F6)",self._sweep,bg="#7a3fc4",font=self.F["uib"])
        self.b_swp2.pack(side=tk.LEFT,padx=2)
        fr=self._sec(p,"Power device (die values)")
        fm=tk.Frame(fr,bg=C["panel"]); fm.pack(fill=tk.X,padx=4,pady=4)
        self._L(fm,"Active area (mm²)",0,0); self._E(fm,self.pw_area,0,1,9); self._L(fm,"0 = per cell only",0,2)
        self._L(fm,"Series outside (mΩ·cm²)",1,0); self._E(fm,self.pw_rsp,1,1,9)
        self._L(fm,"Package (mΩ)",2,0); self._E(fm,self.pw_rpkg,2,1,9)
        self._hint(fr,"Turn the simulated cell into a die: the parameter table scales R_DS(on) and the "
                      "capacitances by the active area (cell footprint = the x-z face of the cell). "
                      "'Series outside' adds what the mesh leaves out, per area - a substrate is "
                      "ρ·t (4H-SiC 20 mΩ·cm × 350 µm = 0.70 mΩ·cm², Si 2 mΩ·cm × 100 µm = 0.02), "
                      "plus contact resistivity; 'Package' adds bond wires and leads (TO-220/TO-247 "
                      "about 0.5-2 mΩ).")


    # ─── PLOT TABS ─────────────────────────────────────────────
    def _right(self,p):
        nb=ttk.Notebook(p); nb.pack(fill=tk.BOTH,expand=True); self.nb=nb
        for name,attr in self._TABS:
            f=tk.Frame(nb,bg=C["bg"]); nb.add(f,text=f" {name} "); setattr(self,attr,f)
        self._init_device_tab(); self._init_slicer_tab(); self._init_band_tab()
        self._init_curr_tab(); self._init_fi_tab(); self._init_iv_tab(); self._init_tr_tab(); self._init_results_tab()

    def _strip(self,parent):
        f=tk.Frame(parent,bg=C["panel"]); f.pack(fill=tk.X,padx=4,pady=(3,1)); return f
    def _radio_axes(self,parent,var,cmd,label="Cut axis",vals=("X","Y","Z")):
        tk.Label(parent,text=label,bg=C["panel"],fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT,padx=(4,2))
        for v in vals:
            ttk.Radiobutton(parent,text=v,variable=var,value=v,command=cmd).pack(side=tk.LEFT,padx=2)
    def _check(self,parent,text,var,cmd,fg=None):
        if FLAT_BUTTONS:       # macOS draws tk.Checkbutton natively: use the themed one
            w=ttk.Checkbutton(parent,text=text,variable=var,command=cmd,style=self._check_style(fg or C["text"]))
            w.pack(side=tk.LEFT,padx=4); return w
        w=tk.Checkbutton(parent,text=text,variable=var,command=cmd,bg=C["panel"],fg=fg or C["text"],
                         selectcolor=C["field"],activebackground=C["panel"],activeforeground=fg or C["text"],
                         font=self.F["ui"],highlightthickness=0)
        w.pack(side=tk.LEFT,padx=4); return w
    def _check_style(self,fg):
        st=f"C{fg.lstrip('#')}.TCheckbutton"
        done=self.__dict__.setdefault("_chk_styles",set())
        if st not in done:
            s=ttk.Style(self)
            s.configure(st,foreground=fg,background=C["panel"],font=self.F["ui"])
            s.map(st,foreground=[("disabled",C["sub"]),("active",fg)],background=[("active",C["panel"])])
            done.add(st)
        return st

    # ─── PANEL VISIBILITY (Panels ▾ menu of every plot tab) ───
    _PANELS={"td":[("3d","3-D view"),("sec","Cross-section"),("leg","Legend")],
             "ts":[("3d","3-D slices"),("xy","XY plane"),("yz","YZ plane"),("xz","XZ plane")],
             "tb":[("band","Band diagram"),("ribbon","Band ribbon (3-D)")],
             "tc":[("line","Line cut: current density"),("map","In-plane map"),
                   ("prof","Current under a contact"),("rec","Line cut: recombination"),("3d","3-D current field")],
             "tf":[("E","Electric field"),("mu","Mobility")],
             "ti":[("lin","Linear I-V"),("log","Semi-log I-V (all terminals)"),("bjt","BJT: gain and f_T vs I_C"),
                   ("cv","C-V: capacitances")],
             "tt":[("wave","Voltages"),("cur","Current"),("prof","Carriers along the device"),("charge","Stored charge")]}
    def _panels_menu(self,parent,tab,cmd,side=tk.RIGHT):
        """A 'Panels ▾' menu button: show / hide each panel of a plot tab
        (the panels left take the room of the hidden ones)."""
        mb=ttk.Menubutton(parent,text="Panels ▾",style="TMenubutton")
        m=tk.Menu(mb,tearoff=0,bg=C["panel"],fg=C["text"],activebackground=C["accent"],
                  activeforeground="white",selectcolor=C["green"],font=self.F["ui"])
        d=self.pv.setdefault(tab,{})
        for key,label in self._PANELS[tab]:
            v=d.setdefault(key,tk.BooleanVar(value=True))
            m.add_checkbutton(label=label,variable=v,command=cmd)
        m.add_separator()
        m.add_command(label="Show all",command=lambda:(self._panels_all(tab,True),cmd()))
        mb["menu"]=m; mb.pack(side=side,padx=4)
        Tip(mb,"Show or hide the panels of this tab - the panels left share the room.",self.F["small"])
        return mb
    def _panels_all(self,tab,on):
        for v in self.pv.get(tab,{}).values(): v.set(on)
    def _vis(self,tab):
        """Keys of the visible panels of a tab, in display order."""
        d=self.pv.get(tab,{})
        return [k for k,_ in self._PANELS[tab] if (d[k].get() if k in d else True)]
    def _no_panels(self,fig,cv):
        self._placeholder(fig,cv,"All panels of this tab are hidden - use Panels ▾ to show them")

    def _init_device_tab(self):
        cf=self._strip(self.td)
        self._radio_axes(cf,self.sec_plane,self._sec_changed,"Cross-section",("XY","YZ","XZ"))
        self.sec_lbl=tk.Label(cf,text="",bg=C["panel"],fg=C["yellow"],font=self.F["mono"],width=13,anchor="w")
        self.sec_lbl.pack(side=tk.LEFT,padx=4)
        self.sec_scale=ttk.Scale(cf,from_=0,to=100,orient=tk.HORIZONTAL,variable=self.sec_pos,
                                 command=lambda _:self._sec_moved())
        self.sec_scale.pack(side=tk.LEFT,fill=tk.X,expand=True,padx=4)
        self._check(cf,"mesh",self.sec_mesh,self._ddev)
        self._check(cf,"3-D view",self.sec_3d,self._ddev)
        lb=self._btn(cf,"Layers…",self._layers_win,bg=C["border"])
        lb.pack(side=tk.LEFT,padx=4)
        Tip(lb,"Show or hide regions, contacts and defects in the 3-D view (and optionally the\n"
               "cross-section), make contacts see-through, show the insulators in 3-D.",self.F["small"])
        self._panels_menu(cf,"td",self._ddev)
        self.fd,self.cvd=self._mfig(self.td,fs=(13,6))

    def _sec_changed(self):
        self._sec_range(None); self._ddev()
    def _sec_range(self,pos=None):
        L={"XY":self.Lz,"YZ":self.Lx,"XZ":self.Ly}[self.sec_plane.get()]
        try: Lm=float(L.get())
        except Exception: Lm=1.
        self.sec_scale.configure(from_=0.,to=Lm)
        self.sec_pos.set(Lm/2. if pos is None else min(max(pos,0.),Lm))
        self._sec_lbl_upd()
    def _sec_lbl_upd(self):
        n={"XY":"z","YZ":"x","XZ":"y"}[self.sec_plane.get()]
        self.sec_lbl.config(text=f"{n} = {self.sec_pos.get():.1f} nm")
    def _sec_moved(self):
        self._sec_lbl_upd(); self._debounce("_sec_after_id",self._ddev,180)

    def _init_slicer_tab(self):
        cf=self._strip(self.ts)
        self._radio_axes(cf,self.sl_axis,self._upd_slice,"Slice normal")
        tk.Label(cf,text="Quantity",bg=C["panel"],fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT,padx=(12,2))
        qtys=["phi","log10(n)","log10(p)","Ec","Ev","Efn","Efp","log10|J|","mobility µn","log10|R|","net doping","ionised doping",
              "log10|J gate|","Λn quantum","trap density","trapped charge","log10 G avalanche"]
        cb=ttk.Combobox(cf,textvariable=self.sl_qty,values=qtys,state="readonly",width=13,font=self.F["ui"])
        cb.pack(side=tk.LEFT,padx=2); cb.bind("<<ComboboxSelected>>",lambda _:self._upd_slice())
        ttk.Separator(cf,orient="vertical").pack(side=tk.LEFT,fill=tk.Y,padx=6,pady=2)
        self._check(cf,"Regions",self.show_regions,self._redraw_solution,C["pink"])
        self._check(cf,"Labels",self.show_labels,self._redraw_solution,C["pink"])
        self._panels_menu(cf,"ts",self._upd_slice,side=tk.LEFT)
        self.sl_hover=tk.Label(cf,text="",bg=C["panel"],fg=C["text"],font=self.F["small"],anchor="w")
        self.sl_hover.pack(side=tk.LEFT,fill=tk.X,expand=True,padx=(10,4))
        sf=self._strip(self.ts)
        tk.Label(sf,text="Position",bg=C["panel"],fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT,padx=4)
        self.sl_scale=ttk.Scale(sf,from_=0,to=30,orient=tk.HORIZONTAL,variable=self.sl_pos,
                                command=lambda _:self._debounce('_sl_after_id',self._upd_slice))
        self.sl_scale.pack(side=tk.LEFT,fill=tk.X,expand=True,padx=6)
        self.sl_lbl=tk.Label(sf,text="",bg=C["panel"],fg=C["yellow"],font=self.F["mono"],width=22,anchor="w")
        self.sl_lbl.pack(side=tk.LEFT,padx=4)
        self.fsl,self.cvsl=self._mfig(self.ts,fs=(15,7))
        self.cvsl.mpl_connect("motion_notify_event",lambda e:self._map_hover(e,self.sl_hover))
        self.cvsl.mpl_connect("draw_event",self._labels_on_draw)

    def _slider_row(self,parent,var,cb,name):
        sf=self._strip(parent)
        tk.Label(sf,text=name,bg=C["panel"],fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT,padx=4)
        lbl=tk.Label(sf,text="—",bg=C["panel"],fg=C["yellow"],font=self.F["mono"],width=14,anchor="w")
        lbl.pack(side=tk.LEFT,padx=2)
        sc=ttk.Scale(sf,from_=0,to=30,orient=tk.HORIZONTAL,variable=var,command=cb)
        sc.pack(side=tk.LEFT,fill=tk.X,expand=True,padx=4)
        return lbl,sc

    def _build_cut_controls(self,parent,axis_var,p1_var,p2_var,axis_callback,slider_callback,extra_widgets=None):
        cf=self._strip(parent)
        self._radio_axes(cf,axis_var,axis_callback)
        if extra_widgets:
            ttk.Separator(cf,orient="vertical").pack(side=tk.LEFT,fill=tk.Y,padx=6,pady=2)
            extra_widgets(cf)
        l1,s1=self._slider_row(parent,p1_var,slider_callback,"Position 1")
        l2,s2=self._slider_row(parent,p2_var,slider_callback,"Position 2")
        return l1,l2,s1,s2

    def _init_band_tab(self):
        def extras(cf):
            self._check(cf,"Ef (combined)",self.show_ef,self._upd_band_plot,C["yellow"])
            self._check(cf,"Efn / Efp",self.show_efnp,self._upd_band_plot,C["green"])
            self._check(cf,"n, p overlay",self.show_carriers,self._upd_band_plot)
            self._check(cf,"Regions",self.show_regions,self._redraw_solution,C["pink"])
            self._check(cf,"Labels",self.show_labels,self._redraw_solution,C["pink"])
            self._panels_menu(cf,"tb",self._upd_band_plot,side=tk.LEFT)
        self.bd_lbl1,self.bd_lbl2,self.bd_scale1,self.bd_scale2=self._build_cut_controls(
            self.tb,self.bd_axis,self.bd_p1,self.bd_p2,self._upd_band_axis,
            lambda _:self._debounce('_bd_after_id',self._upd_band_plot),extras)
        self.fb,self.cvb=self._mfig(self.tb)

    def _arrow_n(self):
        """Arrow counts (2-D: across the map, 3-D: along x), clipped to their ranges."""
        out=[]
        for v,(lo,hi),d in ((self.cur_n2d,ARROWS_2D,22),(self.cur_n3d,ARROWS_3D,8)):
            try: out.append(max(lo,min(hi,int(v.get()))))
            except Exception: out.append(d)
        return tuple(out)
    def _arrows_changed(self,_=None):
        n2,n3=self._arrow_n()
        if (self.cur_n2d.get() if self._intok(self.cur_n2d) else None)!=n2: self.cur_n2d.set(n2)
        if (self.cur_n3d.get() if self._intok(self.cur_n3d) else None)!=n3: self.cur_n3d.set(n3)
        self._debounce('_cur_after_id',self._upd_curr_plot,250)
    @staticmethod
    def _intok(v):
        try: v.get(); return True
        except Exception: return False
    def _spin_int(self,cf,var,rng,step,tip,cb):
        """An integer spinbox clipped to rng that calls cb() when changed."""
        def changed(_=None):
            try: v=max(rng[0],min(rng[1],int(var.get())))
            except Exception: v=rng[0]
            try:
                if int(var.get())!=v: var.set(v)
            except Exception: var.set(v)
            cb()
        sp=ttk.Spinbox(cf,from_=rng[0],to=rng[1],increment=step,width=5,textvariable=var,
                       command=changed,font=self.F["ui"])
        sp.pack(side=tk.LEFT,padx=(0,4))
        for ev in ("<Return>","<KP_Enter>","<FocusOut>"): sp.bind(ev,changed,add="+")
        Tip(sp,tip,self.F["small"])
        return sp
    def _nlines(self):
        try: return max(FLOWLINES[0],min(FLOWLINES[1],int(self.cur_nl.get())))
        except Exception: return 16
    def _nparticles(self):
        try: return max(PARTICLES[0],min(PARTICLES[1],int(self.cur_np.get())))
        except Exception: return 400
    def _cur_thr_v(self):
        return THR_CHOICES.get(self.cur_thr.get(),0.)
    def _cur_vec(self,s):
        """The current shown in the Current tab: (Fx, Fy, Fz) arrays (A/cm2),
        its symbol and its name - the total current J, the electron flow
        -J_n (where the electrons go) or the hole flow J_p."""
        w=self.cur_field.get()
        if w!="current J" and "Jnx" in s:
            if w=="electron flow":
                return (-s["Jnx"],-s["Jny"],-s["Jnz"]),"-Jn","electron flow"
            return (s["Jx"]-s["Jnx"],s["Jy"]-s["Jny"],s["Jz"]-s["Jnz"]),"Jp","hole flow"
        return (s["Jx"],s["Jy"],s["Jz"]),"J","current"
    def _arrow_spin(self,cf,var,rng,step,tip):
        sp=ttk.Spinbox(cf,from_=rng[0],to=rng[1],increment=step,width=4,textvariable=var,
                       command=self._arrows_changed,font=self.F["ui"])
        sp.pack(side=tk.LEFT,padx=(0,6))
        for ev in ("<Return>","<KP_Enter>","<FocusOut>"): sp.bind(ev,self._arrows_changed,add="+")
        Tip(sp,tip,self.F["small"])
        return sp

    def _init_curr_tab(self):
        def extras(cf):
            self._check(cf,"2-D arrows",self.cur_show_arrows2d,self._upd_curr_plot,C["green"])
            self._arrow_spin(cf,self.cur_n2d,ARROWS_2D,2,
                             "Number of arrows across the in-plane map (the rows follow the map's shape).\n"
                             "More arrows show finer detail of the current paths.")
            self._check(cf,"3-D arrows",self.cur_show_arrows3d,self._upd_curr_plot,C["yellow"])
            self._arrow_spin(cf,self.cur_n3d,ARROWS_3D,1,
                             "Number of arrows along x in the 3-D field; depth y gets 3/4 and z 5/8 of it\n"
                             "(never more than the mesh lines along an axis, so a 2-D cross-section keeps\n"
                             f"its few z planes; at most {ARROWS_3D_MAX} arrows in all).")
            self._check(cf,"Regions",self.show_regions,self._redraw_solution,C["pink"])
            self._check(cf,"Labels",self.show_labels,self._redraw_solution,C["pink"])
            self.cur_hover=tk.Label(cf,text="",bg=C["panel"],fg=C["text"],font=self.F["small"],anchor="w")
            self.cur_hover.pack(side=tk.LEFT,fill=tk.X,expand=True,padx=(10,4))
            cf2=self._strip(self.tc)                  # second row: contact profile, structure, panels
            tk.Label(cf2,text="Contact",bg=C["panel"],fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT,padx=(4,2))
            self.cb_prof=ttk.Combobox(cf2,textvariable=self.cur_prof,values=["(none)"],state="readonly",width=22,
                                      font=self.F["ui"])
            self.cb_prof.pack(side=tk.LEFT,padx=2); self.cb_prof.bind("<<ComboboxSelected>>",self._prof_pick)
            Tip(self.cb_prof,"Current density through a contact, node by node (the 'Current under a contact'\n"
                             "panel): how evenly it carries its current. A wide emitter crowds its current\n"
                             "to the edges nearest the base contact - the base current's lateral voltage\n"
                             "drop turns the middle off. Face contacts only.",self.F["small"])
            ttk.Separator(cf2,orient="vertical").pack(side=tk.LEFT,fill=tk.Y,padx=6,pady=2)
            tk.Label(cf2,text="Map",bg=C["panel"],fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT,padx=(2,2))
            cb=ttk.Combobox(cf2,textvariable=self.cur_bg,values=["|J|","structure","|J| + structure"],state="readonly",
                            width=16,font=self.F["ui"])
            cb.pack(side=tk.LEFT,padx=2); cb.bind("<<ComboboxSelected>>",lambda e:self._upd_curr_plot())
            Tip(cb,"What lies under the arrows of the in-plane map: the current density |J|, the device\n"
                   "structure (region colours, see-through), or both.",self.F["small"])
            self._check(cf2,"Structure in 3-D",self.cur_st3,self._upd_curr_plot,C["pink"])
            tk.Label(cf2,text="Opacity",bg=C["panel"],fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT,padx=(6,2))
            sc=ttk.Scale(cf2,from_=0.,to=1.,orient=tk.HORIZONTAL,variable=self.cur_sa,length=120,
                         command=lambda *_:self._debounce("_cur_sa_id",self._upd_curr_plot,200))
            sc.pack(side=tk.LEFT,padx=2)
            self._cur_sa_lbl=tk.Label(cf2,text=f"{self.cur_sa.get():.2f}",width=4,bg=C["panel"],fg=C["text"],font=self.F["ui"])
            self._cur_sa_lbl.pack(side=tk.LEFT)
            def _sa_txt(*_):
                try: self._cur_sa_lbl.config(text=f"{float(self.cur_sa.get()):.2f}")
                except (tk.TclError,ValueError): pass
            self.cur_sa.trace_add("write",_sa_txt)      # also when set from a script or a loaded file
            Tip(sc,"Opacity of the structure drawn with the current arrows (map and 3-D). Parts\n"
                   "hidden in Layers… stay hidden; a part given its own opacity there keeps it.",self.F["small"])
            b=self._btn(cf2,"Layers…",self._layers_win,bg=C["border"]); b.pack(side=tk.LEFT,padx=6)
            self._panels_menu(cf2,"tc",self._upd_curr_plot,side=tk.LEFT)
            cf3=self._strip(self.tc)                  # third row: what flows, threshold, flowlines, animation
            tk.Label(cf3,text="Show",bg=C["panel"],fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT,padx=(4,2))
            cb=ttk.Combobox(cf3,textvariable=self.cur_field,values=list(CUR_FIELDS),state="readonly",width=13,
                            font=self.F["ui"])
            cb.pack(side=tk.LEFT,padx=2); cb.bind("<<ComboboxSelected>>",lambda e:self._upd_curr_plot())
            Tip(cb,"current J: the total (conventional) current density - it runs from + to -.\n"
                   "electron flow: where the electrons go (-J_n; opposite to their current) - in an\n"
                   "n-channel MOSFET from the source through the channel to the drain.\n"
                   "hole flow: where the holes go (J_p).  Arrows, map, flowlines and particles follow it.",
                self.F["small"])
            tk.Label(cf3,text="Hide below",bg=C["panel"],fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT,padx=(8,2))
            cb=ttk.Combobox(cf3,textvariable=self.cur_thr,values=list(THR_CHOICES),state="readonly",width=6,
                            font=self.F["ui"])
            cb.pack(side=tk.LEFT,padx=2); cb.bind("<<ComboboxSelected>>",lambda e:self._upd_curr_plot())
            Tip(cb,"Threshold: no arrows, flowlines or particles where the current density is below\n"
                   "this fraction of its largest value (in the plane for the map, in the device for\n"
                   "3-D).  Removes the leakage paths, so the main current path stands out.",self.F["small"])
            self._check(cf3,"Flowlines",self.cur_lines,self._upd_curr_plot,C["light"])
            self._spin_int(cf3,self.cur_nl,FLOWLINES,2,
                           "Number of flowlines.  In a 2-D device each line carries the same share of the\n"
                           "current (stream-function contours), so the lines crowd where the current is\n"
                           "dense - a channel, a JFET neck - and spread where it fans out.  When current\n"
                           "leaves the plane (a 3-D device) evenly spaced streamlines are drawn instead.",
                           lambda:self._debounce('_cur_after_id',self._upd_curr_plot,250))
            self._check(cf3,"log |J|",self.cur_log,self._upd_curr_plot,C["light"])
            ttk.Separator(cf3,orient="vertical").pack(side=tk.LEFT,fill=tk.Y,padx=6,pady=2)
            self._anim_btn=self._btn(cf3,"▶ Animate",self._anim_toggle,bg="#0a8f5a"); self._anim_btn.pack(side=tk.LEFT,padx=2)
            Tip(self._anim_btn,"Particles flow along the current in the in-plane map - and through the 3-D\n"
                               "view when '3-D' is ticked; their speed grows with log |J| (fast in the\n"
                               "channel, slow in the spreading region).  'Hide below' keeps them out of the\n"
                               "leakage paths.",self.F["small"])
            c3=self._check(cf3,"3-D",self.cur_anim3,self._anim_rebuild,C["light"])
            Tip(c3,"Animate the 3-D view too: particles travel through the device along the 3-D\n"
                   "current.  Drag to rotate while it runs; untick '3-D arrows' to see the particles\n"
                   "alone.",self.F["small"])
            tk.Label(cf3,text="Particles",bg=C["panel"],fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT,padx=(6,2))
            self._spin_int(cf3,self.cur_np,PARTICLES,50,"Number of particles in the animation.",
                           lambda:self._anim_rebuild())
            tk.Label(cf3,text="Speed",bg=C["panel"],fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT,padx=(6,2))
            ttk.Scale(cf3,from_=0.2,to=4.,orient=tk.HORIZONTAL,variable=self.cur_spd,length=90).pack(side=tk.LEFT,padx=2)
            b=self._btn(cf3,"GIF…",self._anim_gif,bg=C["border"]); b.pack(side=tk.LEFT,padx=6)
            Tip(b,"Save the animation as an animated GIF: the in-plane map and, when it is\n"
                  "animated, the 3-D view (as it is turned now).",self.F["small"])
        self.cur_lbl1,self.cur_lbl2,self.cur_scale1,self.cur_scale2=self._build_cut_controls(
            self.tc,self.cur_axis,self.cur_p1,self.cur_p2,self._upd_curr_axis,
            lambda _:self._debounce('_cur_after_id',self._upd_curr_plot),extras)
        self.fc,self.cvc=self._mfig(self.tc)
        self.cvc.mpl_connect("motion_notify_event",lambda e:self._map_hover(e,self.cur_hover))
        self.cvc.mpl_connect("draw_event",self._labels_on_draw)
        self.cvc.mpl_connect("draw_event",self._anim_on_draw)

    def _prof_choices(self):
        cb=getattr(self,"cb_prof",None)
        if cb is None: return
        vals=["(none)"]+list(self._gmap.keys()); cb.configure(values=vals)
        if self.cur_prof.get() not in vals: self.cur_prof.set("(none)")
    def _prof_pick(self,_=None):
        if self.cur_prof.get()!="(none)": self.pv["tc"]["prof"].set(True)
        self._upd_curr_plot()

    def _init_fi_tab(self):
        def extras(cf):
            self._check(cf,"E-field",self.fi_show_field,self._upd_fi_plot,C["accent"])
            self._check(cf,"Mobility",self.fi_show_mob,self._upd_fi_plot,C["green"])
            self._check(cf,"Regions",self.show_regions,self._redraw_solution,C["pink"])
            self._check(cf,"Labels",self.show_labels,self._redraw_solution,C["pink"])
            self._panels_menu(cf,"tf",self._upd_fi_plot,side=tk.LEFT)
        self.fi_lbl1,self.fi_lbl2,self.fi_scale1,self.fi_scale2=self._build_cut_controls(
            self.tf,self.fi_axis,self.fi_p1,self.fi_p2,self._upd_fi_axis,
            lambda _:self._debounce('_fi_after_id',self._upd_fi_plot),extras)
        self.ff,self.cvf=self._mfig(self.tf)

    def _init_iv_tab(self):
        cf=self._strip(self.ti)
        b=self._btn(cf,"Pin sweep",self._pin_sweep,bg=C["border"]); b.pack(side=tk.LEFT,padx=4)
        Tip(b,"Keep the last sweep as a reference curve: later sweeps are drawn over it, e.g.\n"
              "before and after a design change. Pins… lists, hides, renames and removes them.",self.F["small"])
        self._btn(cf,"Pins…",self._pins_win,bg=C["border"]).pack(side=tk.LEFT,padx=4)
        b=self._btn(cf,"A/B compare…",self._ab_win,bg=C["border"]); b.pack(side=tk.LEFT,padx=4)
        Tip(b,"Capture two designs - two templates, two variants of one, or one device before\n"
              "and after an edit - and run the same sweep on both: their curves come out side\n"
              "by side, each pinned, with the parameters of both.",self.F["small"])
        b=self._btn(cf,"Table…",self._ptab_show,bg=C["border"]); b.pack(side=tk.LEFT,padx=4)
        Tip(b,"The parameters of the last sweep and of every pinned sweep side by side - V_th, SS,\n"
              "I_on/I_off, n, V_A, BV, β, f_T, V_M … - with their differences from a reference\n"
              "column; copy it into a spreadsheet or export it as CSV. It opens under the plots\n"
              "(drag the bar between them); ⇱ moves it into a window of its own.",self.F["small"])
        self.iv_pin_lbl=tk.Label(cf,text="",bg=C["panel"],fg=C["sub"],font=self.F["small"],anchor="w")
        self.iv_pin_lbl.pack(side=tk.LEFT,padx=8)
        self._panels_menu(cf,"ti",self._replot_iv)
        # the plots, and under them (when opened) the parameter table: nothing covers the curves
        self.iv_pw=ttk.PanedWindow(self.ti,orient=tk.VERTICAL); self.iv_pw.pack(fill=tk.BOTH,expand=True)
        figf=tk.Frame(self.iv_pw,bg=C["bg"]); self.iv_pw.add(figf,weight=3)
        self._ptab_dock=tk.Frame(self.iv_pw,bg=C["panel"])
        self.fiv,self.cviv=self._mfig(figf)

    # ─── TRANSIENT (Sweep page, Transient mode; Transient tab) ─────────
    _TR_ROWS={"sine":("v0","v1","f","td"),"square":("v0","v1","f","duty","tr","td"),
              "pulse":("v0","v1","f","tw","tr","tf","td"),"step":("v0","v1","tr","td"),
              "triangle":("v0","v1","f","td"),"dc":("v1",),"pwl":("pts",)}
    def _tr_fields(self,box):
        """The Transient form of the Sweep page (built once, rows shown per waveform)."""
        fm=tk.Frame(box,bg=C["panel"]); fm.pack(fill=tk.X,padx=4,pady=4)
        self._L(fm,"Driven terminal",0,0)
        self.cb_trt=self._CB(fm,self.tr_tgt,[],0,1,w=26,columnspan=3)
        self._L(fm,"Circuit",1,0)
        cb=self._CB(fm,self.tr_circ,[t for _,t in TR_CIRCUITS],1,1,w=26,columnspan=3)
        cb.bind("<<ComboboxSelected>>",lambda e:self._tr_kind_changed())
        self._L(fm,"Waveform",2,0)
        cb=self._CB(fm,self.tr_kind,[t for _,t in TR_WAVES],2,1,w=14)
        cb.bind("<<ComboboxSelected>>",lambda e:self._tr_kind_changed())
        self._tr_rowsw={}
        def row(key,label,var,r,c,w=11,hint=None):
            lb=self._L(fm,label,r,c); en=self._E(fm,var,r,c+1,w)
            if hint: Tip(en,hint,self.F["small"])
            self._tr_rowsw[key]=(lb,en)
        row("v0","Low (V)",self.tr_v0,3,0,hint="The source's low level (a step: its value before the step)")
        row("v1","High (V)",self.tr_v1,3,2,hint="The source's high level (a step: its value after the step;\nconstant: its value)")
        row("f","Frequency (Hz)",self.tr_f,4,0,hint="Periodic sources; a pulse with frequency 0 is a single pulse")
        row("duty","Duty (%)",self.tr_duty,4,2,hint="Square wave: the share of the period at the high level")
        row("tr","Rise (s)",self.tr_rise,5,0,hint="Rise time of the edges (a step: its ramp; 0 = a jump).\nSquare wave: 0 = 1 % of the period")
        row("tf","Fall (s)",self.tr_fall,5,2,hint="Fall time of a pulse (0 = the rise time)")
        row("td","Delay (s)",self.tr_delay,6,0,hint="The source starts (or steps) after this time")
        row("tw","Width (s)",self.tr_width,6,2,hint="Pulse: time at the high level")
        lb=self._L(fm,"Points t,V;…",7,0); en=self._E(fm,self.tr_pts,7,1,34,columnspan=3)
        Tip(en,"Piecewise linear: time,value pairs separated by ; e.g. 0,0; 1e-6,10; 2e-6,10; 3e-6,-5",self.F["small"])
        self._tr_rowsw["pts"]=(lb,en)
        self.tr_lR=self._L(fm,"R (Ω)",8,0); self.tr_eR=self._E(fm,self.tr_R,8,1,11)
        self.tr_lL=self._L(fm,"L (H)",8,2); self.tr_eL=self._E(fm,self.tr_L,8,3,11)
        Tip(self.tr_eR,"Series resistance of the die (Power device: active area below; 0 mm² = per simulated cell)",self.F["small"])
        Tip(self.tr_eL,"Series inductance: sets di/dt at turn-off (an inductive switching test)",self.F["small"])
        self.tr_lC=self._L(fm,"Load C (F)",9,0); self.tr_eC=self._E(fm,self.tr_C,9,1,11)
        self.tr_lRp=self._L(fm,"R across C (Ω)",9,2); self.tr_eRp=self._E(fm,self.tr_Rp,9,3,11)
        Tip(self.tr_eC,"A capacitor in series with the terminal (0 = none), discharged at the start: with a\n"
                       "diode it is a rectifier's smoothing capacitor - the first cycles charge it",self.F["small"])
        Tip(self.tr_eRp,"The load across the capacitor (Ω, die; 0 = none: a series capacitor alone)",self.F["small"])
        self._L(fm,"Periods",10,0); self.tr_ePer=self._E(fm,self.tr_periods,10,1,11)
        Tip(self.tr_ePer,"How long to run, in periods of a periodic source",self.F["small"])
        self._L(fm,"or end (s)",10,2); self.tr_eEnd=self._E(fm,self.tr_tend,10,3,11)
        Tip(self.tr_eEnd,"End time in seconds (0 = the periods; a step or a single pulse needs one)",self.F["small"])
        self._L(fm,"Accuracy",11,0); e=self._E(fm,self.tr_rtol,11,1,11)
        Tip(e,"Relative error per step (local truncation error, 1e-3 is a good default;\n"
              "1e-4 for precise waveforms - more steps)",self.F["small"])
        cb=tk.Checkbutton(fm,text="Stabilized cycles",variable=self.tr_ss,command=self._tr_kind_changed,bg=C["panel"],
                          fg=C["text"],selectcolor=C["field"],activebackground=C["panel"],activeforeground=C["text"],
                          font=self.F["ui"],anchor="w")
        cb.grid(row=12,column=0,columnspan=2,sticky="w",padx=2,pady=1)
        Tip(cb,"Run cycle after cycle until a cycle repeats the one before (the start-up is over: a\n"
               "capacitor charged, the stored charge built up), then record the stabilized cycles -\n"
               "the numbers, the slider and the maps come from them. Periodic sources only.",self.F["small"])
        self.tr_lTol=self._L(fm,"Tolerance",12,2); self.tr_eTol=self._E(fm,self.tr_ss_tol,12,3,11)
        Tip(self.tr_eTol,"How alike two cycles must be: the change of the state from one cycle end to the next\n"
                         "(the currents, voltages and stored charges, relative to their peaks over the cycle) -\n"
                         "and the distance to the periodic state that change implies",
            self.F["small"])
        self.tr_lMax=self._L(fm,"At most (cycles)",13,0); self.tr_eMax=self._E(fm,self.tr_ss_max,13,1,11)
        self.tr_lOut=self._L(fm,"Record (cycles)",13,2); self.tr_eOut=self._E(fm,self.tr_ss_out,13,3,11)
        Tip(self.tr_eOut,"Stabilized cycles recorded after the search (the slider and the numbers use them)",self.F["small"])
        self.tr_info=tk.Label(box,text="",bg=C["panel"],fg=C["sub"],font=self.F["small"],anchor="w",justify="left")
        self.tr_info.pack(fill=tk.X,padx=8)
        self._hint(box,"One terminal (a net) follows the source through the series R and L (and a load capacitor, "
                       "discharged at the start); every other contact stays "
                       "at its Contacts-page voltage. The run starts from the DC operating point at the source's value "
                       "at t = 0. Stabilized cycles: the run goes on until the start-up is over, then records the "
                       "repeating cycles. Currents and R, L are die values when Power device → Active area is set "
                       "(the cell scaled up), else per simulated cell. A current source drives the terminal with "
                       "the waveform in amperes. Results: the Transient tab - the time slider there puts any "
                       "moment into the other tabs.")
        self._tr_kind_changed()
    def _tr_key(self,var,table):
        rev={t:k for k,t in table}; return rev.get(var.get(),table[0][0])
    def _tr_kind_changed(self):
        k=self._tr_key(self.tr_kind,TR_WAVES); ck=self._tr_key(self.tr_circ,TR_CIRCUITS)
        show=set(self._TR_ROWS.get(k,()))
        for key,(lb,en) in self._tr_rowsw.items():
            if key in show: lb.grid(); en.grid()
            else: lb.grid_remove(); en.grid_remove()
        u="A" if ck=="I" else "V"
        lo,hi=("Before (%s)","After (%s)") if k=="step" else (("Value (%s)",)*2 if k=="dc" else ("Low (%s)","High (%s)"))
        self._tr_rowsw["v0"][0].configure(text=lo%u); self._tr_rowsw["v1"][0].configure(text=hi%u)
        for w in (self.tr_lR,self.tr_eR,self.tr_lL,self.tr_eL,self.tr_lC,self.tr_eC,self.tr_lRp,self.tr_eRp):
            if ck=="RL": w.grid()
            else: w.grid_remove()
        ss=bool(self.tr_ss.get())
        for w in (self.tr_lTol,self.tr_eTol,self.tr_lMax,self.tr_eMax,self.tr_lOut,self.tr_eOut):
            if ss: w.grid()
            else: w.grid_remove()
        for e in (self.tr_ePer,self.tr_eEnd):
            try: e.configure(state="disabled" if ss else "normal")
            except Exception: pass
        self._tr_note()
    def _tr_note(self):
        try:
            s=self._tr_settings(strict=False); n=self._tr_cells()
            T=wave_period(s["wave"]); te=tr_end_time(s); st=tr_steady(s)
            if st: txt=(f"Runs until the cycles repeat (at most {int(st['max'])} of {fmt_time(T)}), "
                        f"then records {int(st['out'])}")
            elif (s.get("steady") or {}).get("on"): txt="Stabilized cycles need a periodic source"
            else: txt=f"Runs {fmt_time(te)}"+(f" = {te/T:.3g} periods of {fmt_time(T)}" if T else "")
            txt+=f" · die = {n:.3g} cells" if n!=1. else " · values per simulated cell (no active area)"
            fast=tr_newton_fits(self._fnum(self.Nx,2),self._fnum(self.Ny,2),self._fnum(self.Nz,2),
                                self.mesh_type.get()=="tri",self.dc_method.get())
            txt+={"band":" · coupled Newton (fast)","sparse":" · coupled Newton (sparse LU)",
                  "2d":" · coupled Newton on one z-layer if the device is the same along z, else the Gummel loop"}.get(
                  fast," · Gummel loop - expect minutes")
            self.tr_info.configure(text=txt)
        except Exception: self.tr_info.configure(text="")
    def _tr_cells(self):
        return tr_cells((self._fnum(self.Lx,1.),self._fnum(self.Ly,1.),self._fnum(self.Lz,1.)),self._power())
    def _run_mode_changed(self):
        tr=self.run_mode.get()=="transient"
        if tr:
            self.sw_box.pack_forget(); self.tr_box.pack(fill=tk.X,before=self.sw_bf); self._tr_note()
        else:
            self.tr_box.pack_forget(); self.sw_box.pack(fill=tk.X,before=self.sw_bf)
        txt="⏱ Transient" if tr else "↔ Sweep"
        try:
            self.b_swp.configure(text=txt); self.b_swp2.configure(text=("⏱ Run transient (F6)" if tr else "↔ Run sweep (F6)"))
        except Exception: pass
    def _tr_settings(self,strict=True):
        """The Transient form as a settings dict (tr_settings); strict: raise ValueError on a bad field."""
        def f(v,name,lo=None):
            try: x=float(v.get())
            except Exception:
                if strict: raise ValueError(f"Transient: {name} must be a number")
                return 0.
            if not math.isfinite(x) or (lo is not None and x<lo):
                if strict: raise ValueError(f"Transient: {name} must be ≥ {lo:g}")
                return 0.
            return x
        k=self._tr_key(self.tr_kind,TR_WAVES); ck=self._tr_key(self.tr_circ,TR_CIRCUITS)
        pts=[]
        if k=="pwl":
            for part in str(self.tr_pts.get()).replace("\\n",";").split(";"):
                part=part.strip()
                if not part: continue
                try:
                    a,b=[float(x) for x in part.replace(" ",",").split(",") if x!=""][:2]; pts.append([a,b])
                except Exception:
                    if strict: raise ValueError(f"Transient points: '{part}' is not 'time,value'")
        w=dict(kind=k,v0=f(self.tr_v0,"low"),v1=f(self.tr_v1,"high"),f=f(self.tr_f,"frequency",0.),
               duty=f(self.tr_duty,"duty",0.)/100.,tr=f(self.tr_rise,"rise",0.),tf=f(self.tr_fall,"fall",0.),
               td=f(self.tr_delay,"delay",0.),tw=f(self.tr_width,"width",0.),pts=pts)
        s=tr_settings(dict(tgt=self._gmap.get(self.tr_tgt.get()),wave=w,
                           circ=dict(kind=ck,R=f(self.tr_R,"R",0.),L=f(self.tr_L,"L",0.),
                                     C=f(self.tr_C,"load C",0.),Rp=f(self.tr_Rp,"R across C",0.)),
                           periods=f(self.tr_periods,"periods",0.),t_end=f(self.tr_tend,"end time",0.),
                           rtol=f(self.tr_rtol,"accuracy",0.),
                           steady=dict(on=bool(self.tr_ss.get()),tol=f(self.tr_ss_tol,"cycle tolerance",0.),
                                       max=int(f(self.tr_ss_max,"at most (cycles)",0.)),
                                       out=int(f(self.tr_ss_out,"record (cycles)",0.)),
                                       acc=bool(getattr(self,"_tr_acc",True)))))   # (device files only: acc)
        return s
    def _tr_apply(self,s):
        """Put a transient settings dict into the form."""
        s=tr_settings(s); w=s["wave"]; c=s["circ"]
        self.tr_kind.set(dict(TR_WAVES).get(w.get("kind"),TR_WAVES[0][1]))
        self.tr_circ.set(dict(TR_CIRCUITS).get(c.get("kind"),TR_CIRCUITS[0][1]))
        for v,k,sc in ((self.tr_v0,"v0",1.),(self.tr_v1,"v1",1.),(self.tr_f,"f",1.),(self.tr_duty,"duty",100.),
                       (self.tr_rise,"tr",1.),(self.tr_fall,"tf",1.),(self.tr_delay,"td",1.),(self.tr_width,"tw",1.)):
            v.set(float(w.get(k,0.) or 0.)*sc)
        self.tr_pts.set("; ".join(f"{a:g},{b:g}" for a,b in (w.get("pts") or [])))
        self.tr_R.set(float(c.get("R",0.) or 0.)); self.tr_L.set(float(c.get("L",0.) or 0.))
        self.tr_C.set(float(c.get("C",0.) or 0.)); self.tr_Rp.set(float(c.get("Rp",0.) or 0.))
        st=s.get("steady") or {}
        self.tr_ss.set(bool(st.get("on"))); self.tr_ss_tol.set(float(st.get("tol",1e-3) or 1e-3))
        self._tr_acc=bool(st.get("acc",True))
        self.tr_ss_max.set(int(st.get("max",100) or 100)); self.tr_ss_out.set(int(st.get("out",1) or 1))
        self.tr_periods.set(float(s.get("periods",3.) or 0.)); self.tr_tend.set(float(s.get("t_end",0.) or 0.))
        self.tr_rtol.set(float(s.get("rtol",1e-3)))
        rev={k:d for d,k in self._gmap.items()}
        if s.get("tgt") in rev: self.tr_tgt.set(rev[s["tgt"]])
        self._tr_kind_changed()

    def _transient(self):
        if self.busy: return
        try: t,solver,models,T,graded=self._snapshot()
        except ValueError as e: messagebox.showerror("Cannot run the transient",str(e)); return
        try: s=self._tr_settings()
        except ValueError as e: messagebox.showerror("Cannot run the transient",str(e)); return
        cons=t["cons"]; groups=con_groups(cons)
        bad=tr_check(s,groups)
        if bad: messagebox.showerror("Cannot run the transient","Transient: "+"; ".join(bad)+"."); return
        sig=device_signature(t,solver,models,T,graded)
        vapp=[c.V for c in cons]; L=(t["Lx"],t["Ly"],t["Lz"]); pw=self._power()
        te=tr_end_time(s); job=Job("transient",1); job.nthreads=self._nthreads(); job.frac=0.
        self._trlive=dict(t=[],I=[],V=[],Vs=[]); self._trlive_last=0.; self._trlive_tgt=group_of(cons,s["tgt"])
        self.sv.set(f"Transient {s['tgt']}: {fmt_time(te)}…"); self._log(f"Transient {self.tname}: {s['tgt']}, "
                    f"{dict(TR_WAVES)[s['wave']['kind']]}, {dict(TR_CIRCUITS)[s['circ']['kind']]}, {fmt_time(te)}")
        reuse=bool(self.reuse_sol.get()); self.nb.select(self.tt)
        def on_step(k,rec): self._q.put(("trpoint",rec))
        def work(job):
            fresh=self._prepare(job,t,solver,models,T,graded,sig,reuse)
            R=run_transient_dev(cons,s,L,pw,vapp=vapp,job=job,on_step=on_step)
            self._c_ok=True
            s_=pull()
            if s_ is not None:
                s_["dev"]=dict(regs=t["regs"],cons=cons,sheets=t.get("sheets",[]),L=L,defects=t.get("defects") or [])
                s_["models"]=models
            return dict(R=R,s=s_,fresh=fresh,dt=time.time()-job.t0,stopped=job.stop,cons=cons,vapp=vapp,
                        t=t,models=models,T=T,dev=dict(regs=t["regs"],cons=cons,sheets=t.get("sheets",[]),L=L,
                        defects=t.get("defects") or []))
        self._start(job,work,self._tr_done)
    def _tr_point(self,rec):
        lv=self._trlive; m=self._tr_cells()
        lv["t"].append(rec["t"]); lv["Vs"].append(rec["Vs"])
        lv["I"].append(rec["I"]); lv["V"].append(rec["V"])
        now=time.time()
        if now-self._trlive_last>0.7 and len(lv["t"])>2:
            self._trlive_last=now
            try: self._plot_tr(live=True)
            except Exception: pass
    def _tr_done(self,r):
        R=r["R"]; st=R["stats"]; mt=R["metrics"]
        self.trd=dict(R=R,cons=r["cons"],labels=[c.label for c in r["cons"]],tname=self.tname,dev=r["dev"],
                      models=r["models"],T=r["T"],k=len(R["snaps"])-1,device=self._device_json_safe(),sig=self._c_sig)
        state="STOPPED" if r["stopped"] else ("done" if st.get("done") else f"stopped at {fmt_time(st.get('t_end',0.))}")
        self.cv2.set(f"transient {st['steps']} steps · {r['dt']:.1f} s")
        self.sv.set(f"Transient {state}: {st['steps']} steps ({st['rejected']} repeated for accuracy, "
                    f"{st['failed']} for convergence), {r['dt']:.1f} s"+("" if st.get("newton") else " (Gummel path)"))
        self._log(f"Transient {state}: {st['steps']} steps, {st['its']} iterations, {r['dt']:.1f} s; "+tr_summary(mt))
        if r["s"] is not None:
            self.sol=r["s"]; self._c_sol=r["s"]
            self._sol_ctx=dict(vapp=list(np.asarray(R["V"])[-1]) if len(R["t"]) else r["vapp"],flt=[],Vx=None,
                               note=f"transient, t = {fmt_time(R['t'][-1]) if len(R['t']) else 0}")
            self._new_solution_views()
        self._tr_slider_range(); self._plot_tr(); self.nb.select(self.tt)
    def _device_json_safe(self):
        try: return self._device_json()
        except Exception: return None

    def _init_tr_tab(self):
        cf=self._strip(self.tt)
        tk.Label(cf,text="Time",bg=C["panel"],fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT,padx=(4,2))
        self.tr_pos=tk.IntVar(value=0)
        self.tr_scale=ttk.Scale(cf,from_=0,to=1,orient=tk.HORIZONTAL,command=lambda v:self._tr_slider(v))
        self.tr_scale.pack(side=tk.LEFT,fill=tk.X,expand=True,padx=4)
        self.tr_tl=tk.Label(cf,text="—",bg=C["panel"],fg=C["yellow"],font=self.F["mono"],width=16,anchor="w")
        self.tr_tl.pack(side=tk.LEFT,padx=4)
        b=self._btn(cf,"Show in all tabs",self._tr_show_snap,bg=C["border"]); b.pack(side=tk.LEFT,padx=4)
        Tip(b,"Put the device's state at the slider's time into the other tabs (Bands, 3D Slicer,\n"
              "Current, Field) - the plasma being swept out, the depletion region growing.",self.F["small"])
        b=self._btn(cf,"GIF…",self._tr_gif,bg=C["border"]); b.pack(side=tk.LEFT,padx=4)
        Tip(b,"Save the run as an animated GIF: the waveforms with a moving cursor and the\n"
              "electron and hole densities along the device at each moment.",self.F["small"])
        cb=tk.Checkbutton(cf,text="only the stabilized cycles",variable=self.tr_onlyss,command=self._plot_tr,
                          bg=C["panel"],fg=C["text"],selectcolor=C["field"],activebackground=C["panel"],
                          activeforeground=C["text"],font=self.F["ui"])
        cb.pack(side=tk.LEFT,padx=4)
        Tip(cb,"With stabilized cycles: plot only the recorded cycles (else the whole run, the\n"
               "start-up included, with the stabilized part shaded)",self.F["small"])
        self._panels_menu(cf,"tt",self._plot_tr)
        self.ftr,self.cvtr=self._mfig(self.tt,fs=(13,6))
    def _tr_slider_range(self):
        d=self.trd; n=len((d or {}).get("R",{}).get("snaps") or [])
        self.tr_scale.configure(from_=0,to=max(n-1,1)); self.tr_scale.set(max(n-1,0))
        self._tr_label(max(n-1,0))
    def _tr_label(self,k):
        d=self.trd
        try: self.tr_tl.configure(text=f"t = {fmt_time(d['R']['snaps'][k][0])}")
        except Exception: self.tr_tl.configure(text="—")
    def _tr_slider(self,v):
        d=self.trd
        if not d or not d["R"].get("snaps"): return
        k=int(round(float(v))); k=max(0,min(k,len(d["R"]["snaps"])-1))
        if k==d.get("k"): return
        d["k"]=k; self._tr_label(k); self._debounce("_tr_after",lambda:self._plot_tr(),120)
    def _tr_show_snap(self):
        d=self.trd
        if self.busy: return
        if not d or not d["R"].get("snaps"):
            messagebox.showinfo("Transient","Run a transient first (Sweep page → Transient, F6)."); return
        k=d.get("k",0); ts,st=d["R"]["snaps"][k]
        if st is None: messagebox.showinfo("Transient","This run holds no field states (a light results file)."); return
        R=d["R"]; i=int(np.argmin(np.abs(np.asarray(R["t"])-ts)))
        try:
            for c,V in enumerate(np.asarray(R["V"])[i]): api_setV(c,float(V))
            if not set_state(st): raise ValueError("the core did not accept the state (another device is loaded?)")
            s=pull()
        except Exception as e: messagebox.showerror("Transient",f"Cannot show this moment: {e}"); return
        if s is None: return
        s["dev"]=d["dev"]; s["models"]=d["models"]
        self.sol=s; self._c_sol=s
        self._sol_ctx=dict(vapp=[float(v) for v in np.asarray(R["V"])[i]],flt=[],Vx=None,note=f"transient, t = {fmt_time(ts)}")
        self._fill_results(s,d["cons"],self._sol_ctx["vapp"],[],None,note=self._sol_ctx["note"])
        self._new_solution_views(); self.sv.set(f"Showing the transient at t = {fmt_time(ts)} in every tab")

    def _tr_ax(self,ax,grid=True):
        ax.set_facecolor(C["bg"])
        if grid: ax.grid(alpha=0.25)
    def _tr_prof_setup(self,d):
        """Per-node ln N_c,eff, ln N_v,eff of the mesh now in the core (the run's):
        any stored state then gives its densities, n = exp(lnc + (psi - phi_n)/VT)."""
        if d.get("lnc") is not None: return True
        try:
            Nx,Ny,Nz=api_Nx(),api_Ny(),api_Nz(); N=Nx*Ny*Nz
            st=(d["R"].get("snaps") or [(0,None)])[-1][1]
            if st is None or len(st[0])!=N or _PRISM is not None: return False
            def get(w):
                b=(D*N)(); api_bulk(w,b); return np.frombuffer(b,dtype=np.float64,count=N).copy()
            VT=1.380649e-23*float(d.get("T",300.))/1.602176634e-19
            psi,n,p,qn,qp,kind=get(0),get(1),get(2),get(15),get(16),get(13)
            semi=np.rint(kind)==0
            with np.errstate(all="ignore"):
                d["lnc"]=np.where(semi,np.log(np.maximum(n,1e-300))-(psi-qn)/VT,np.nan)
                d["lnv"]=np.where(semi,np.log(np.maximum(p,1e-300))-(qp-psi)/VT,np.nan)
            d["VT"]=VT; d["shape"]=(Nz,Ny,Nx)
            d["xyz"]=(np.array([api_xs(i) for i in range(Nx)]),np.array([api_ys(j) for j in range(Ny)]),
                      np.array([api_zs(l) for l in range(Nz)]))
            Nn=get(14); d["Nnet"]=np.where(semi,np.abs(Nn),np.nan)
            return True
        except Exception: return False
    def _tr_profile(self,d,k):
        """(position nm, log10 n, log10 p, log10 |N|) in cm^-3 along the middle of the cell's longest axis at snapshot k."""
        if not self._tr_prof_setup(d): return None
        ts,st=d["R"]["snaps"][k]
        if st is None: return None
        Nz,Ny,Nx=d["shape"]; ax=int(np.argmax([Nx,Ny,Nz]))
        idx=[Nz//2,Ny//2,Nx//2]; idx[2-ax]=slice(None); idx=tuple(idx)
        r=lambda a: np.asarray(a,float).reshape(Nz,Ny,Nx)[idx]
        psi,qn,qp=(r(a) for a in st); VT=d["VT"]
        with np.errstate(all="ignore"):
            ln=(r(d["lnc"])+(psi-qn)/VT)/math.log(10.)-6.; lp=(r(d["lnv"])+(qp-psi)/VT)/math.log(10.)-6.
            lN=np.log10(np.maximum(r(d["Nnet"]),1.))-6.
        pos=d["xyz"][ax]*1e9
        return pos,ln,lp,lN,"xyz"[ax]

    def _plot_tr(self,live=False):
        fig,cv=self.ftr,self.cvtr
        d=self.trd
        if live:
            lv=self._trlive; m=self._tr_cells()
            if not lv["t"]: return
            t=np.asarray(lv["t"]); Iall=np.asarray(lv["I"]); Vall=np.asarray(lv["V"]); Vs=np.asarray(lv["Vs"])
            tgt=[c for c in getattr(self,"_trlive_tgt",[0]) if c<Iall.shape[1]] or [0]
            I=Iall[:,tgt].sum(axis=1)*m; V=Vall[:,tgt[0]]; R=None; mt={}
            ck=self._tr_key(self.tr_circ,TR_CIRCUITS)
        else:
            if not d: self._placeholder(fig,cv,"No transient yet - Sweep page → Transient, then ⏱ (F6)"); return
            R=d["R"]; m=float(R.get("m",1.)); tgt=list(R.get("tgt") or [0])
            t=np.asarray(R["t"]); I=np.asarray(R["I"])[:,tgt].sum(axis=1)*m; V=np.asarray(R["V"])[:,tgt[0]]
            Vs=np.asarray(R["Vs"]); mt=R.get("metrics") or {}
            ck=((R.get("s") or {}).get("circ") or {}).get("kind","RL")
            if ck=="I": Vs=Vs*m
        Vo=np.asarray(R["Vo"]) if (R is not None and R.get("Vo") is not None and len(R["Vo"])==len(t)
                                   and float(((R.get("s") or {}).get("circ") or {}).get("C",0.) or 0.)>0) else None
        tss=mt.get("t_ss") if (mt and not live) else None
        sel=None
        if tss is not None and self.tr_onlyss.get() and len(t):
            sel=t>=tss-1e-12*max(t[-1],1e-30)
            t,I,V,Vs=t[sel],I[sel],V[sel],Vs[sel]
            if Vo is not None: Vo=Vo[sel]
        vis=self._vis("tt")
        if not live and not (R.get("snaps")): vis=[k for k in vis if k!="prof"]
        if not vis: self._no_panels(fig,cv); return
        fig.clear(); n=len(vis)
        tu,tf=1.,1.
        span=float(t[-1]-t[0]) if len(t) else 1.
        for u,f_ in (("s",1.),("ms",1e-3),("µs",1e-6),("ns",1e-9),("ps",1e-12)):
            if span>=f_*0.999 or u=="ps": tu,tf=u,f_; break
        tt=t/tf
        cols=2 if n>1 else 1; rows=(n+1)//2
        gs=GridSpec(rows,cols,figure=fig,hspace=0.42,wspace=0.28,left=0.07,right=0.97,top=0.9,bottom=0.1)
        cur=None
        if d and not live and R.get("snaps"):
            k=max(0,min(d.get("k",0),len(R["snaps"])-1)); cur=R["snaps"][k][0]/tf
        for i,key in enumerate(vis):
            ax=fig.add_subplot(gs[i//cols,i%cols]); self._tr_ax(ax)
            if key=="wave":
                if ck=="I":
                    ax.plot(tt,V,color=TCOLS[0],lw=1.4,label="terminal voltage")
                    ax.set_ylabel("V (V)")
                    a2=ax.twinx(); self._tr_ax(a2,grid=False); a2.plot(tt,Vs,color=TCOLS[2],lw=1.,ls="--",label="source (A)")
                    a2.set_ylabel("source current (A)")
                else:
                    ax.plot(tt,Vs,color=TCOLS[2],lw=1.,ls="--",label="source")
                    ax.plot(tt,V,color=TCOLS[0],lw=1.4,label="terminal")
                    if Vo is not None:
                        ax.plot(tt,Vo,color=TCOLS[4%len(TCOLS)],lw=1.6,label="load (across C)")
                        jt=[x for x in (((R.get("stats") or {}).get("steady") or {}).get("jump_t") or [])
                            if len(t) and t[0]<=x<t[-1]]
                        if jt:                                   # the search's extrapolations of the load voltage
                            ix=np.minimum(np.searchsorted(t,jt,side="right"),len(t)-1)
                            ax.plot(np.asarray(jt)/tf,Vo[ix],ls="none",marker="v",ms=6,color=TCOLS[4%len(TCOLS)],
                                    mec=C["text"],mew=0.6,label="extrapolated (search)")
                    ax.set_ylabel("V (V)")
                ax.legend(loc="best",fontsize=8,framealpha=0.5); ax.set_title("Voltages",fontsize=10,color=C["text"])
            elif key=="cur":
                ax.plot(tt,I,color=TCOLS[1],lw=1.4); ax.axhline(0,color=C["sub"],lw=0.6)
                ax.set_ylabel("I (A, die)" if m!=1. else "I (A, cell)")
                if "IRM" in mt and not live:
                    ax.axhline(mt["IRM"],color=TCOLS[3],lw=0.8,ls=":")
                    if "t0" in mt: ax.axvline(mt["t0"]/tf,color=TCOLS[3],lw=0.8,ls=":")
                    if "trr" in mt and "t0" in mt: ax.axvline((mt["t0"]+mt["trr"])/tf,color=TCOLS[3],lw=0.8,ls="--")
                ax.set_title("Current into the driven terminal",fontsize=10,color=C["text"])
            elif key=="charge":
                if R is not None and len(t):
                    qn=(np.asarray(R["Qn"])-np.nanmin(R["Qn"]))*m*1e6; qp=(np.asarray(R["Qp"])-np.nanmin(R["Qp"]))*m*1e6
                    if sel is not None: qn,qp=qn[sel],qp[sel]
                    ax.plot(tt,qn,color=TCOLS[0],lw=1.2,label="electrons"); ax.plot(tt,qp,color=TCOLS[3],lw=1.2,label="holes")
                    ax.legend(loc="best",fontsize=8,framealpha=0.5)
                ax.set_ylabel("stored charge (µC)" if m!=1. else "stored charge (µC, cell)")
                ax.set_title("Charge stored in the device (above its lowest value in the run)",fontsize=10,color=C["text"])
            elif key=="prof":
                pr=self._tr_profile(d,d.get("k",0)) if (d and not live) else None
                if pr is not None:
                    pos,ln,lp,lN,an=pr
                    ax.plot(pos/1e3,ln,color=TCOLS[0],lw=1.4,label="n"); ax.plot(pos/1e3,lp,color=TCOLS[3],lw=1.4,label="p")
                    ax.plot(pos/1e3,lN,color=C["sub"],lw=0.8,ls="--",label="|N_D − N_A|")
                    hi=np.nanmax(np.concatenate([ln,lp,lN])) if len(ln) else 20.
                    ax.set_ylim(max(hi-14.,-5.),hi+0.5); ax.set_xlabel(f"{an} (µm)"); ax.set_ylabel("log₁₀ density (cm⁻³)")
                    ax.legend(loc="best",fontsize=8,framealpha=0.5)
                    ax.set_title(f"Carriers along the device at t = {fmt_time(R['snaps'][d.get('k',0)][0])}",fontsize=10,color=C["text"])
                else: ax.text(0.5,0.5,"(after the run)",ha="center",va="center",color=C["sub"],transform=ax.transAxes)
                continue
            ax.set_xlabel(f"t ({tu})")
            if cur is not None: ax.axvline(cur,color=C["yellow"],lw=1.0,alpha=0.8)
            if tss is not None and sel is None and len(tt):
                ax.axvspan(tss/tf,tt[-1],color=C["green"],alpha=0.08,lw=0)     # the stabilized cycles
        title=f"{(d or {}).get('tname',self.tname)} - transient"
        if mt and not live:
            sm=tr_summary(mt,short=True,cycles=True)
            fits=len(title)+3+len(sm)<=fig.get_figwidth()*72./6.2      # (~6 pt a character at 10 pt)
            title+=("   " if fits else "\n")+sm
            if not fits: gs.update(top=0.85)
        fig.suptitle(title,fontsize=10,color=C["text"])
        cv.draw_idle()
    def _tr_gif(self):
        d=self.trd
        if not d or not d["R"].get("snaps"):
            messagebox.showinfo("Transient","Run a transient first (Sweep page → Transient, F6)."); return
        try: from PIL import Image
        except Exception: messagebox.showerror("Export GIF","Needs Pillow (pip install pillow)."); return
        p=filedialog.asksaveasfilename(defaultextension=".gif",filetypes=[("Animated GIF","*.gif")],
                                       initialfile=f"{(d.get('tname') or 'device').replace(' ','_').replace(':','')}_transient.gif")
        if not p: return
        keep=d.get("k",0); frames=[]; pal=None
        try:
            n=len(d["R"]["snaps"])
            for k in range(n):
                d["k"]=k; self._plot_tr(); self.cvtr.draw()
                img=Image.fromarray(np.asarray(self.cvtr.buffer_rgba())[:,:,:3].copy())
                if pal is None: pal=img.quantize(colors=GIF_COLORS)
                frames.append(img.quantize(palette=pal))
                if k%10==0: self.sv.set(f"Writing GIF… frame {k+1}/{n}"); self.update_idletasks()
            frames[0].save(p,save_all=True,append_images=frames[1:],duration=[120]*(len(frames)-1)+[1500],loop=0)
            self.sv.set(f"Saved the transient ({len(frames)} frames) to {p}"); self._log(f"Transient GIF → {p}")
        except Exception as e: messagebox.showerror("Export GIF",str(e))
        finally:
            d["k"]=keep; self._plot_tr()

    def _init_results_tab(self):
        pw=ttk.PanedWindow(self.tr,orient=tk.VERTICAL); pw.pack(fill=tk.BOTH,expand=True)
        top=tk.Frame(pw,bg=C["panel"])
        self.res_title=tk.Label(top,text="No solution yet - press ▶ Run (F5)",bg=C["panel"],fg=C["accent"],
                                font=self.F["head"],anchor="w",justify="left")
        self.res_title.pack(fill=tk.X,padx=8,pady=(6,2))
        self.res_title.bind("<Configure>",lambda e:self.res_title.configure(wraplength=max(200,e.width-10)))
        cols=("Terminal","Net","BC","V applied","V solved","I (A)","J (A/cm²)","Resolution (A)","Area (cm²)","Note")
        tf,self.res_tree=self._tree(top,cols,[170,70,60,80,80,110,110,110,100,220],height=7,fixed=False)
        for c2 in cols[3:9]: self.res_tree.column(c2,anchor="e")
        self.res_tree.column("Terminal",anchor="w"); self.res_tree.column("Note",anchor="w")
        tf.pack(fill=tk.BOTH,expand=True,padx=6,pady=4)
        mid=tk.Frame(pw,bg=C["panel"])
        tk.Label(mid,text="Extracted parameters (last sweep and pinned sweeps)",bg=C["panel"],fg=C["accent"],
                 font=self.F["uib"],anchor="w").pack(fill=tk.X,padx=8,pady=(4,0))
        self.res_par=self._textbox(mid,6)
        bot=tk.Frame(pw,bg=C["panel"])
        hb=tk.Frame(bot,bg=C["panel"]); hb.pack(fill=tk.X)
        tk.Label(hb,text="Run log",bg=C["panel"],fg=C["accent"],font=self.F["uib"],anchor="w").pack(side=tk.LEFT,padx=8,pady=(4,0))
        self._btn(hb,"Clear",lambda:(self.res_log.configure(state="normal"),self.res_log.delete("1.0","end"),
                                     self.res_log.configure(state="disabled")),bg=C["border"]).pack(side=tk.RIGHT,padx=6,pady=2)
        self.res_log=self._textbox(bot,8)
        pw.add(top,weight=3); pw.add(mid,weight=1); pw.add(bot,weight=2)

    def _textbox(self,parent,h):
        fr=tk.Frame(parent,bg=C["panel"]); fr.pack(fill=tk.BOTH,expand=True,padx=6,pady=4)
        t=tk.Text(fr,height=h,width=40,wrap="none",bg=C["field"],fg=C["text"],relief="flat",font=self.F["monos"],
                  padx=6,pady=4,highlightthickness=0,state="disabled")
        vs=ttk.Scrollbar(fr,orient="vertical",command=t.yview); hs=ttk.Scrollbar(fr,orient="horizontal",command=t.xview)
        t.configure(yscrollcommand=vs.set,xscrollcommand=hs.set)
        t.grid(row=0,column=0,sticky="nsew"); vs.grid(row=0,column=1,sticky="ns"); hs.grid(row=1,column=0,sticky="ew")
        fr.rowconfigure(0,weight=1); fr.columnconfigure(0,weight=1)
        return t
    def _settext(self,t,s):
        t.configure(state="normal"); t.delete("1.0","end"); t.insert("end",s); t.configure(state="disabled")
    def _log(self,msg):
        try:
            self.res_log.configure(state="normal")
            self.res_log.insert("end",time.strftime("%H:%M:%S  ")+msg+"\n")
            self.res_log.see("end"); self.res_log.configure(state="disabled")
        except Exception: pass

    def _placeholder(self,fig,cv,msg):
        fig.clear()
        fig.text(0.5,0.5,msg,ha="center",va="center",color=C["sub"],fontsize=11)
        cv.draw_idle()
    def _clear_solution_plots(self):
        msg="No solution for this device yet - press ▶ Run (F5)"
        for fig,cv in [(self.fb,self.cvb),(self.fc,self.cvc),(self.ff,self.cvf),(self.fsl,self.cvsl)]:
            self._placeholder(fig,cv,msg)
        self._placeholder(self.fiv,self.cviv,"No sweep yet - set it up in the Sweep page and press ↔ Sweep (F6)")
        self.sl_lbl.config(text="")
        self._ptab_fill()

    # ─── TEMPLATE LOADING ──────────────────────────────────────
    def _load(self,name):
        if self.busy:
            messagebox.showinfo("Busy","A solve is running - stop it first (Esc)."); return
        try: t=TEMPLATES[name]()
        except Exception:
            messagebox.showerror("Template error",traceback.format_exc()); return
        self._apply_template(name,t)
    def _apply_template(self,name,t,base=None):
        """Put a template dict into the editor; base = the template a variant
        belongs to (its documentation and menu category)."""
        base=base or name
        self.tname=name; self.tdesc=""
        self.tmeta={k:copy.deepcopy(t.get(k)) for k in ("nodes","clear","refine","view","ivnet","ivfloat","ivout","wl","extrude")}
        self.mesh_type.set(t.get("mesh","rect")); self.prism_ax.set("auto")
        self.Lx.set(t["Lx"]); self.Ly.set(t["Ly"]); self.Lz.set(t["Lz"])
        self.Nx.set(t["Nx"]); self.Ny.set(t["Ny"]); self.Nz.set(t["Nz"])
        self.use_graded.set(True)
        self.regs=t["regs"]; self.cons=t["cons"]; self.sheets=t.get("sheets",[])
        self.implants=[copy.deepcopy(im) for im in (t.get("implants") or [])]
        self.defects=[SD.Defect.from_dict(d.to_dict()) for d in (t.get("defects") or [])]
        self.amr_nodes={}; self._amr_label()
        self.dense_x=list(t.get("dense_x",[])); self.dense_y=list(t.get("dense_y",[])); self.dense_z=list(t.get("dense_z",[]))
        self.ivS.set(t["ivS"]); self.ivE.set(t["ivE"]); self.ivN.set(t["ivN"])
        self.bv_thr.set(t.get("bv_thr",0.))
        self.tau0.set("" if t.get("tau0") is None else ("none" if t["tau0"]==0 else f"{t['tau0']:g}"))
        self.caxis.set(caxis_of(t))
        pw=t.get("power") or {}                       # die scaling (Sweep page): the template's, else none
        self.pw_area.set(float(pw.get("area",0.) or 0.)); self.pw_rsp.set(float(pw.get("rsp",0.) or 0.))
        self.pw_rpkg.set(float(pw.get("rpkg",0.) or 0.))
        mdl=int(t.get("models",M_DEFAULT))
        for v,b in ((self.m_bgn,M_BGN),(self.m_tau,M_TAU),(self.m_vsat,M_VSAT),(self.m_qc,M_QC),
                    (self.m_lb,M_LB),(self.m_tun,M_TUN),(self.m_te,M_TE),(self.m_sbt,M_SBT),
                    (self.m_ii,M_II),(self.m_inc,M_INC)): v.set(bool(mdl&b))
        groups=con_groups(self.cons)
        tgt=t.get("ivnet")
        if not tgt:
            ivc=t.get("ivc",0); tgt=next((k for k,idx in groups if ivc in idx),groups[0][0] if groups else "")
        self._refresh_groups(tgt=tgt,flt=t.get("ivfloat") or "(none)",out=t.get("ivout") or "auto")
        self._tr_apply(dict(t.get("tran") or {},tgt=(t.get("tran") or {}).get("tgt") or tgt))
        self.run_mode.set(t.get("run","sweep")); self._run_mode_changed()
        self.trd=None; self._plot_tr()
        self._rfr(redraw=False); self._rfi(redraw=False); self._rfc(redraw=False); self._rfd(redraw=False); self._def_centre(); self._def_sc_whole()
        pk=t.get("prof")                  # Current tab: show the current under this contact
        if pk and group_of(self.cons,pk):
            disp=group_label(self.cons,pk,group_of(self.cons,pk))
            if disp in self._gmap: self.cur_prof.set(disp); self.pv["tc"]["prof"].set(True)
        cat=next((c for c,ns in template_groups() if base in ns),"")
        self.t_name.config(text=name); self.t_cat.config(text=cat)
        self.t_doc.configure(state="normal"); self.t_doc.delete("1.0","end")
        self.t_doc.insert("end",template_doc(base)); self.t_doc.configure(state="disabled")
        self.tmpl_btn.config(text=name if len(name)<=30 else name[:29]+"…")
        self.sol=None; self.ivd=None
        view=self.tmeta.get("view")
        if view: self.sec_plane.set(view[0]); self._sec_range(view[1])
        else: self.sec_plane.set("XY"); self._sec_range(None)
        self._show_sheets(); self._clear_solution_plots(); self._fill_results(None)
        for l in (self.bd_lbl1,self.bd_lbl2,self.cur_lbl1,self.cur_lbl2,self.fi_lbl1,self.fi_lbl2): l.configure(text="—")
        self._fresh_cuts=True
        cut=t.get("cut")                  # line-cut direction: along the device's junction sequence
        if cut not in ("X","Y","Z"):
            jx,jy,_=detect_junctions(self.regs,t["Lx"],t["Ly"],t["Lz"])
            nx_=len(set(jx)|set(self.dense_x)); ny_=len(set(jy)|set(self.dense_y))
            cut="Y" if ny_>nx_ else "X"
        for v in (self.bd_axis,self.cur_axis,self.fi_axis): v.set(cut)
        self._mesh_update()
        self.sv.set(f"{name}: {t.get('desc','')}")
        self._log(f"Loaded template '{name}'")

    def _show_sheets(self):
        if not self.sheets: self.sheet_lbl.config(text="none"); return
        self.sheet_lbl.config(text="\n".join(f"{s.label}: σ = {s.sigma:+.2e} q/cm² on {s.axis} = {s.pos:g} nm"
                                             for s in self.sheets))

    def _refresh_groups(self,tgt=None,flt=None,out=None):
        """Rebuild the sweep-terminal lists from the contacts (nets merged)."""
        groups=con_groups(self.cons)
        disp=[group_label(self.cons,k,idx) for k,idx in groups]
        self._gmap={d:k for d,(k,_) in zip(disp,groups)}
        rev={k:d for d,k in self._gmap.items()}
        cur_t=self._gmap.get(self.iv_tgt.get()) if tgt is None else tgt
        cur_f=self._gmap.get(self.iv_flt.get(),"(none)") if flt is None else flt
        cur_o=self._gmap.get(self.iv_out.get(),"auto") if out is None else out
        cur_tr=self._gmap.get(self.tr_tgt.get()) if hasattr(self,"cb_trt") else None
        self.cb_tgt.configure(values=disp)
        self.cb_flt.configure(values=["(none)"]+disp)
        self.cb_out.configure(values=["auto"]+disp)
        if hasattr(self,"cb_trt"):
            self.cb_trt.configure(values=disp)
            self.tr_tgt.set(rev.get(cur_tr,rev.get(cur_t,disp[0] if disp else "")))
        self.iv_tgt.set(rev.get(cur_t,disp[0] if disp else ""))
        self.iv_flt.set(rev.get(cur_f,"(none)"))
        self.iv_out.set(rev.get(cur_o,"auto"))

    # ─── MESH ──────────────────────────────────────────────────
    def _device_dict(self,deep=True):
        cp=copy.deepcopy if deep else (lambda x:x)
        return dict(Lx=float(self.Lx.get()),Ly=float(self.Ly.get()),Lz=float(self.Lz.get()),
                    Nx=int(self.Nx.get()),Ny=int(self.Ny.get()),Nz=int(self.Nz.get()),
                    regs=cp(self.regs),cons=cp(self.cons),sheets=cp(self.sheets),implants=cp(self.implants),
                    defects=[SD.Defect.from_dict(d.to_dict()) for d in self.defects] if deep else self.defects,
                    dense_x=list(self.dense_x),dense_y=list(self.dense_y),dense_z=list(self.dense_z),
                    nodes=cp(self.tmeta.get("nodes")),clear=cp(self.tmeta.get("clear")),
                    refine=cp(self.tmeta.get("refine")),
                    mesh=self.mesh_type.get(),prism=None if self.prism_ax.get()=="auto" else self.prism_ax.get(),
                    extrude=self.tmeta.get("extrude"),tau0=self._tau0(strict=False),caxis=self.caxis.get(),
                    amr=copy.deepcopy(self.amr_nodes) if self.amr_nodes else None)
    def _amr_clear(self):
        if self.busy: return
        had=bool(self.amr_nodes); self.amr_nodes={}; self._amr_label()
        if had: self._log("Adaptive mesh refinement cleared"); self._mesh_update()
    def _amr_label(self,info=None):
        n={k:len(v) for k,v in (self.amr_nodes or {}).items() if v}
        if not n: self.amr_lbl.config(text="no refinement"); return
        txt="refined: +"+", ".join(f"{len(self.amr_nodes[k])} {k}" for k in "xyz" if self.amr_nodes.get(k))+" lines"
        if info: txt+="  ("+"; ".join(f"pass {i+1}: +{a} → {b:,} nodes{'' if c else ', NOT converged'}"
                                     for i,(a,b,c) in enumerate(info))+")"
        self.amr_lbl.config(text=txt)
    def _tau0(self,strict=True):
        """Background SRH lifetime from the Solver page: None = material
        defaults, 0 = none.  strict: a bad entry raises ValueError."""
        v=self.tau0.get().strip().lower()
        if v in ("","default","material"): return None
        if v in ("none","off","inf","∞","0"): return 0.
        try:
            x=float(v)
            if x<0: raise ValueError
            return x
        except ValueError:
            if strict: raise ValueError("Background SRH τ0 (Solver page) must be a lifetime in s, 'none' or empty.")
            return None
    def _mesh(self):
        """Node coordinates (nm) of the present device, cached."""
        try: t=self._device_dict(deep=False)
        except Exception: return None
        key=repr((t["Lx"],t["Ly"],t["Lz"],t["Nx"],t["Ny"],t["Nz"],self.use_graded.get(),
                  [(r.mat,r.x0,r.y0,r.z0,r.x1,r.y1,r.z1,r.dtype,r.doping,_shape_key(r)) for r in t["regs"]],
                  [(c.face,c.i0p,c.i1p,c.j0p,c.j1p,c.k0p,c.k1p,c.bc) for c in t["cons"]],
                  [(s.axis,s.pos) for s in t["sheets"]],t["dense_x"],t["dense_y"],t["dense_z"],
                  repr(t["nodes"]),repr(t.get("clear")),repr(t["refine"]),
                  [(d.kind,d.shape,d.x,d.y,d.z,d.a,d.b,d.c,d.axis) for d in t.get("defects") or []
                   if d.preset()["geom"] in ("inclusion","line","plane")],repr(t.get("amr"))))
        if self._mesh_cache[0]==key: return self._mesh_cache[1]
        try:
            xs,ys,zs=make_grid(t,self.use_graded.get())
            m=(np.asarray(xs)*1e9,np.asarray(ys)*1e9,np.asarray(zs)*1e9)
        except Exception: m=None
        self._mesh_cache=(key,m); return m
    def _prism(self):
        """Triangular-prism mesh of the present device (cached); None on the
        rectangular mesh or if it cannot be built."""
        if self.mesh_type.get()!="tri": return None
        try: t=self._device_dict(deep=False)
        except Exception: return None
        key=device_signature(t,(),0,0.,True)
        if self._prism_cache[0]==key: return self._prism_cache[1]
        try:
            xs,ys,zs=make_grid(t,True)
            pm=SM.PrismMesh(t,(xs,ys,zs),prism_axis(t,t.get("prism")),INSULATORS)
        except Exception:
            traceback.print_exc(); pm=None
        self._prism_cache=(key,pm); return pm
    def _node_count(self):
        """Nodes of the mesh the next run will use."""
        if self.mesh_type.get()=="tri":
            pm=self._prism(); return pm.N if pm is not None else 0
        m=self._mesh(); return len(m[0])*len(m[1])*len(m[2]) if m else 0
    def _mesh_changed(self):
        self._mesh_update(); self._log(f"Mesh: {'triangular prisms' if self.mesh_type.get()=='tri' else 'rectangular'}"
                                       +(f", prism axis {self.prism_ax.get()}" if self.mesh_type.get()=='tri' else ""))
    def _mesh_update(self,redraw=True):
        m=self._mesh()
        if m is None: self.mesh_lbl.config(text="mesh: invalid domain / node counts"); return
        nx,ny,nz=len(m[0]),len(m[1]),len(m[2]); N=nx*ny*nz; mb=N*BYTES_PER_NODE/1024**2
        mem=f"{mb/1024:.2f} GB" if mb>=1024 else f"{mb:.0f} MB"
        h=lambda a:np.min(np.diff(a)) if len(a)>1 else 0.
        pm=self._prism()
        if self.mesh_type.get()=="tri" and pm is not None:
            st=pm.stats(); mb2=st["N"]*BYTES_PER_NODE*1.3/1024**2
            mem2=f"{mb2/1024:.2f} GB" if mb2>=1024 else f"{mb2:.0f} MB"
            self.mesh_lbl.config(text=f"prisms: {st['N2']:,} nodes x {st['NL']} layers (axis {st['axis'].upper()}) = {st['N']:,} nodes   ~{mem2}\n"
                                      f"{st['ntri']:,} triangles, min angle {st['min_angle']:.1f}° "
                                      f"(rectangular: {N:,} nodes)")
        elif self.mesh_type.get()=="tri":
            self.mesh_lbl.config(text="triangular mesh could not be built - see the terminal")
        else:
            self.mesh_lbl.config(text=f"{nx} × {ny} × {nz} = {N:,} nodes   ~{mem}\n"
                                      f"min spacing  x {h(m[0]):.2g}  y {h(m[1]):.2g}  z {h(m[2]):.2g} nm")
        auto=detect_junctions(self.regs,self.Lx.get(),self.Ly.get(),self.Lz.get()) if self.use_graded.get() else ([],[],[])
        fmt=lambda a,b:", ".join(f"{v:g}" for v in sorted(set(list(a)+list(b)))) or "-"
        self.dense_lbl.config(text=f"Dense planes (nm)  x: {fmt(self.dense_x,auto[0])}   "
                                   f"y: {fmt(self.dense_y,auto[1])}   z: {fmt(self.dense_z,auto[2])}")
        if redraw: self._ddev()

    # ─── TABLES ────────────────────────────────────────────────
    def _rfr(self,redraw=True):
        sel=self.rtree.selection(); idx=self.rtree.index(sel[0]) if sel else None
        for it in self.rtree.get_children(): self.rtree.delete(it)
        for k,r in enumerate(self.regs):
            ins=r.mat in INSULATORS
            self.rtree.insert("","end",values=(k,r.label+(" ◯" if r.shape is not None else ""),r.mat,"-" if ins else r.dtype.upper(),
                "-" if ins else f"{r.doping:.2e}",f"{r.x0:g}",f"{r.x1:g}",f"{r.y0:g}",f"{r.y1:g}",f"{r.z0:g}",f"{r.z1:g}"))
        if idx is not None and idx<len(self.regs):
            self._select(self.rtree,idx,load=False)
        self._lay_prune()
        if redraw: self._geometry_changed()
    def _con_range(self,c):
        e=con_extent(c,float(self.Lx.get()),float(self.Ly.get()),float(self.Lz.get()))
        parts=[]; fixed=[]
        for ax in ("x","y","z"):
            lo,hi=e[ax]
            if abs(hi-lo)<1e-9: fixed.append(f"{ax}={lo:g}")
            else: parts.append(f"{ax} {lo:g}–{hi:g}")
        return ", ".join(parts)+(("  @ "+", ".join(fixed)) if fixed else "")
    def _rfc(self,redraw=True):
        sel=self.ctree.selection(); idx=self.ctree.index(sel[0]) if sel else None
        for it in self.ctree.get_children(): self.ctree.delete(it)
        L3=None
        for k,c in enumerate(self.cons):
            gate=c.bc==2 and c.face!=6
            tx=(f"{c.eot():.3g}"+(f" ({Con.stack_str(c.stack)})" if c.stack else "")) if gate else "-"
            pm=f"{c.pm:g}" if c.bc else "-"
            if getattr(c,"metal",""):
                try:
                    if L3 is None: L3=(float(self.Lx.get()),float(self.Ly.get()),float(self.Lz.get()))
                    bc_c,pm_c,_=contact_core(c,self.regs,L3)
                    pm=f"{pm_c:.3g}"
                except Exception: pass
            self.ctree.insert("","end",values=(k,c.label+(" ◯" if getattr(c,"shape",None) is not None else ""),
                c.net or "",Con.FNAME[c.face],Con.BCNAME[c.bc],getattr(c,"metal","") or "-",
                f"{c.V:g}",pm,tx,
                f"{c.nox:.1e}" if gate and c.nox else "-",self._con_range(c)))
        if idx is not None and idx<len(self.cons):
            self._select(self.ctree,idx,load=False)
        self._refresh_groups(); self._lay_prune(); self._prof_choices()
        if redraw: self._geometry_changed()
    def _select(self,tv,idx,load=True):
        ch=tv.get_children()
        if 0<=idx<len(ch):
            self._noload=not load
            tv.selection_set(ch[idx]); tv.see(ch[idx])
            self.after_idle(lambda:setattr(self,"_noload",False))
    def _geometry_changed(self):
        self._debounce("_geo_after_id",lambda:self._mesh_update(),250)

    # ─── REGION CRUD ───────────────────────────────────────────
    def _reg_from_form(self):
        try:
            d=float(self.rb_dp.get())
            vals=[float(v.get()) for v in (self.rb_x0,self.rb_y0,self.rb_z0,self.rb_x1,self.rb_y1,self.rb_z1)]
        except Exception:
            messagebox.showerror("Region","Doping and coordinates must be numbers."); return None
        x0,y0,z0,x1,y1,z1=vals
        if not (x1>x0 and y1>y0 and z1>z0):
            messagebox.showerror("Region","Each upper coordinate must exceed the lower one."); return None
        dtype=self.rb_dt.get()
        if dtype=="i": dtype="n"; d=1e10
        lbl=self.rb_lbl.get().strip() or f"{self.rb_mat.get()} {dtype} {d:.0e}"
        return Reg(self.rb_mat.get(),x0,y0,z0,x1,y1,z1,dtype,d,lbl)
    def _sel_idx(self,tv):
        sel=tv.selection(); return tv.index(sel[0]) if sel else None
    def _addreg(self):
        r=self._reg_from_form()
        if r: self.regs.append(r); self._rfr(); self._select(self.rtree,len(self.regs)-1,False)
    def _editreg(self):
        i=self._sel_idx(self.rtree)
        if i is None: messagebox.showinfo("Region","Select a region in the table first."); return
        r=self._reg_from_form()
        if r:
            r.shape=self.regs[i].shape            # an outline is kept (template-defined)
            self.regs[i]=r; self._rfr()
    def _dupreg(self):
        i=self._sel_idx(self.rtree)
        if i is None: return
        r=copy.deepcopy(self.regs[i]); r.label+=" copy"; self.regs.insert(i+1,r); self._rfr(); self._select(self.rtree,i+1,False)
    def _fillreg(self):
        self.rb_x0.set(0.); self.rb_y0.set(0.); self.rb_z0.set(0.)
        self.rb_x1.set(self.Lx.get()); self.rb_y1.set(self.Ly.get()); self.rb_z1.set(self.Lz.get())
    def _loadreg(self):
        if getattr(self,"_noload",False): return
        i=self._sel_idx(self.rtree)
        if i is None or i>=len(self.regs): return
        r=self.regs[i]
        self.rb_mat.set(r.mat); self.rb_dt.set("i" if r.doping<=1e11 else r.dtype)
        self.rb_dp.set(f"{r.doping:.3g}"); self.rb_lbl.set(r.label)
        for v,x in zip((self.rb_x0,self.rb_y0,self.rb_z0,self.rb_x1,self.rb_y1,self.rb_z1),
                       (r.x0,r.y0,r.z0,r.x1,r.y1,r.z1)): v.set(x)
    def _delreg(self):
        i=self._sel_idx(self.rtree)
        if i is not None: del self.regs[i]; self._rfr()
    def _regup(self):
        i=self._sel_idx(self.rtree)
        if i: self.regs[i-1],self.regs[i]=self.regs[i],self.regs[i-1]; self._rfr(); self._select(self.rtree,i-1,False)
    def _regdn(self):
        i=self._sel_idx(self.rtree)
        if i is not None and i<len(self.regs)-1:
            self.regs[i],self.regs[i+1]=self.regs[i+1],self.regs[i]; self._rfr(); self._select(self.rtree,i+1,False)
    def _clrreg(self):
        if self.regs and messagebox.askyesno("Regions","Delete all regions?"): self.regs.clear(); self._rfr()

    # ─── DOPING-PROFILE CRUD ───────────────────────────────────
    def _imp_axes(self):
        f=self.ib_face.get(); q="xyz".index(f[0]) if f and f[0] in "xyz" else 1
        o=[a for a in "xyz" if a!="xyz"[q]]
        if hasattr(self,"ia_lbl"):
            self.ia_lbl.config(text=f"{o[0]} from / to"); self.ib_lbl2.config(text=f"{o[1]} from / to")
    def _rfi(self,redraw=True):
        if not hasattr(self,"itree"): return
        sel=self.itree.selection(); idx=self.itree.index(sel[0]) if sel else None
        for it in self.itree.get_children(): self.itree.delete(it)
        try: L3=(float(self.Lx.get()),float(self.Ly.get()),float(self.Lz.get()))
        except Exception: L3=(1e9,1e9,1e9)
        for k,im in enumerate(self.implants):
            q,ia,ib=im.axes(); (a0,a1),(b0,b1)=im.window(L3)
            win=f"{'xyz'[ia]} {a0:g}–{a1:g}, {'xyz'[ib]} {b0:g}–{b1:g}"
            self.itree.insert("","end",values=(k,im.label,im.dtype.upper(),im.kind,f"{im.peak:.2e}",im.face,
                                               f"{im.Lv:g}",f"{im.Rp:g}" if im.kind=="gauss" else "-",f"{im.lat:g}",win))
        if idx is not None and idx<len(self.implants): self._select(self.itree,idx,load=False)
        if redraw: self._geometry_changed()
    def _imp_from_form(self):
        try:
            vals=[float(v.get()) for v in (self.ib_peak,self.ib_Lv,self.ib_Rp,self.ib_lat,
                                           self.ib_a0,self.ib_a1,self.ib_b0,self.ib_b1)]
        except Exception:
            messagebox.showerror("Doping profile","Peak, lengths and window must be numbers."); return None
        peak,Lv,Rp,lat,a0,a1,b0,b1=vals
        if not (peak>0. and Lv>0. and Rp>=0. and lat>=0.):
            messagebox.showerror("Doping profile","Peak and Lv must be positive, Rp and r not negative."); return None
        if not (a1>a0 and b1>b0):
            messagebox.showerror("Doping profile","Each window end must exceed its start."); return None
        dt=self.ib_dt.get(); kind=self.ib_kind.get()
        lbl=self.ib_lbl.get().strip() or f"{dt} {kind} {peak:.0e} @{self.ib_face.get()}"
        return Implant(dt,peak,self.ib_face.get(),a0,a1,b0,b1,kind,Lv,Rp,lat,lbl)
    def _addimp(self):
        im=self._imp_from_form()
        if im: self.implants.append(im); self._rfi(); self._select(self.itree,len(self.implants)-1,False)
    def _editimp(self):
        i=self._sel_idx(self.itree)
        if i is None: messagebox.showinfo("Doping profile","Select a profile in the table first."); return
        im=self._imp_from_form()
        if im: self.implants[i]=im; self._rfi()
    def _dupimp(self):
        i=self._sel_idx(self.itree)
        if i is None: return
        im=copy.deepcopy(self.implants[i]); im.label+=" copy"; self.implants.insert(i+1,im)
        self._rfi(); self._select(self.itree,i+1,False)
    def _loadimp(self):
        if getattr(self,"_noload",False): return
        i=self._sel_idx(self.itree)
        if i is None or i>=len(self.implants): return
        im=self.implants[i]
        self.ib_dt.set(im.dtype); self.ib_kind.set(im.kind); self.ib_face.set(im.face)
        for v,x in ((self.ib_peak,f"{im.peak:.4g}"),(self.ib_Lv,f"{im.Lv:g}"),(self.ib_Rp,f"{im.Rp:g}"),
                    (self.ib_lat,f"{im.lat:g}"),(self.ib_a0,f"{im.a0:g}"),(self.ib_a1,f"{im.a1:g}"),
                    (self.ib_b0,f"{im.b0:g}"),(self.ib_b1,f"{im.b1:g}"),(self.ib_lbl,im.label)): v.set(x)
        self._imp_axes()
    def _delimp(self):
        i=self._sel_idx(self.itree)
        if i is not None: del self.implants[i]; self._rfi()
    def _fullimp(self):
        q="xyz".index(self.ib_face.get()[0]); o=[a for a in range(3) if a!=q]
        L=(self.Lx.get(),self.Ly.get(),self.Lz.get())
        self.ib_a0.set("0"); self.ib_a1.set(f"{L[o[0]]:g}"); self.ib_b0.set("0"); self.ib_b1.set(f"{L[o[1]]:g}")
    def _clrimp(self):
        if self.implants and messagebox.askyesno("Doping profiles","Delete all doping profiles?"):
            self.implants.clear(); self._rfi()

    # ─── CONTACT CRUD ──────────────────────────────────────────
    def _full_face(self):
        for v,x in ((self.cb_i0,0.),(self.cb_i1,100.),(self.cb_j0,0.),(self.cb_j1,100.),(self.cb_k0,0.),(self.cb_k1,100.)): v.set(x)
    def _upd_con_axes(self,*_):
        f={n:k for k,n in enumerate(Con.FNAME)}.get(self.cb_face.get(),0)
        a=Con.FAXES[f]
        if hasattr(self,"con_axis_lbl"):
            self.con_axis_lbl.config(text=(f"Box: i → X, j → Y, k → Z (% of Lx, Ly, Lz)" if f==6 else
                                           f"{Con.FNAME[f]} face: i → {a[0]}, j → {a[1]} (% of the face)"))
            self.ci_lbl.config(text=f"{a[0] if f!=6 else 'X'} from / to %")
            self.cj_lbl.config(text=f"{a[1] if f!=6 else 'Y'} from / to %")
            self.ck_lbl.config(text="Z from / to %" if f==6 else "(Box only) k %",
                               fg=C["sub"] if f==6 else C["border"])
    def _con_from_form(self):
        FM={n:k for k,n in enumerate(Con.FNAME)}; BM={n:k for k,n in enumerate(Con.BCNAME)}
        try:
            face=FM[self.cb_face.get()]; bc=BM[self.cb_bc.get()]
            vals=[float(v.get()) for v in (self.cb_V,self.cb_pm,self.cb_i0,self.cb_i1,self.cb_j0,self.cb_j1,
                                          self.cb_k0,self.cb_k1,self.cb_tox,self.cb_nox)]
        except Exception:
            messagebox.showerror("Contact","All contact fields must be numbers."); return None
        V,pm,i0,i1,j0,j1,k0,k1,tox,nox=vals
        if not (i1>i0 and j1>j0 and (face!=6 or k1>k0)):
            messagebox.showerror("Contact","Each 'to' percentage must exceed its 'from'."); return None
        try: stack=Con.parse_stack(self.cb_stack.get())
        except ValueError as e:
            messagebox.showerror("Contact",f"Gate stack: {e}.\nUse e.g. 'SiO2 0.5, HfO2 2.5' "
                                 f"(nm, semiconductor side first; materials: {', '.join(sorted(INSULATORS))})."); return None
        lbl=self.cb_lbl.get().strip() or f"{Con.FNAME[face]} {Con.BCNAME[bc]} {V:g}V"
        metal=self.cb_metal.get(); metal=metal if metal in METALS else ""
        c=Con(face,i0/100.,i1/100.,j0/100.,j1/100.,bc,V,pm,lbl,tox,nox,k0/100.,k1/100.,
              net=self.cb_net.get().strip(),stack=stack,metal=metal)
        if stack: c.tox=round(c.eot(),4)
        return c
    def _sync_net(self,c):
        """All members of c's net take c's voltage."""
        if not c.net: return
        n=0
        for o in self.cons:
            if o is not c and o.net==c.net and o.V!=c.V: o.V=c.V; n+=1
        if n: self._log(f"Net '{c.net}': {n} other contact(s) set to {c.V:g} V")
    def _addcon(self):
        c=self._con_from_form()
        if c: self.cons.append(c); self._sync_net(c); self._rfc(); self._select(self.ctree,len(self.cons)-1,False)
    def _editcon(self):
        i=self._sel_idx(self.ctree)
        if i is None: messagebox.showinfo("Contact","Select a contact in the table first."); return
        c=self._con_from_form()
        if c:
            if c.face==6: c.shape=self.cons[i].shape
            self.cons[i]=c; self._sync_net(c); self._rfc()
    def _dupcon(self):
        i=self._sel_idx(self.ctree)
        if i is None: return
        c=copy.deepcopy(self.cons[i]); c.label+=" copy"; self.cons.insert(i+1,c); self._rfc(); self._select(self.ctree,i+1,False)
    def _loadcon(self):
        if getattr(self,"_noload",False): return
        i=self._sel_idx(self.ctree)
        if i is None or i>=len(self.cons): return
        c=self.cons[i]
        self.cb_face.set(Con.FNAME[c.face]); self.cb_bc.set(Con.BCNAME[c.bc])
        self.cb_V.set(c.V); self.cb_pm.set(c.pm); self.cb_net.set(c.net or "")
        for v,x in ((self.cb_i0,c.i0p),(self.cb_i1,c.i1p),(self.cb_j0,c.j0p),(self.cb_j1,c.j1p),
                    (self.cb_k0,c.k0p),(self.cb_k1,c.k1p)): v.set(round(x*100.,4))
        self.cb_tox.set(round(c.eot(),4)); self.cb_nox.set(c.nox); self.cb_lbl.set(c.label)
        self.cb_stack.set(Con.stack_str(c.stack)); self.cb_metal.set(getattr(c,"metal","") or METAL_NONE)
    def _upd_metal(self):
        """Barrier of the metal chosen in the contact form, on whatever lies
        under the contact; the φm entry is locked while a metal sets it."""
        if not hasattr(self,"metal_lbl"): return
        metal=self.cb_metal.get()
        if metal not in METALS:
            self.metal_lbl.config(text=""); self.cb_pm_e.config(state="normal"); return
        FM={n:k for k,n in enumerate(Con.FNAME)}; BM={n:k for k,n in enumerate(Con.BCNAME)}
        try:
            c=Con(FM[self.cb_face.get()],float(self.cb_i0.get())/100.,float(self.cb_i1.get())/100.,
                  float(self.cb_j0.get())/100.,float(self.cb_j1.get())/100.,BM[self.cb_bc.get()],
                  k0p=float(self.cb_k0.get())/100.,k1p=float(self.cb_k1.get())/100.,metal=metal)
            L3=(float(self.Lx.get()),float(self.Ly.get()),float(self.Lz.get()))
            bc_c,pm_c,info=contact_core(c,self.regs,L3,self._models())
        except Exception:
            return
        self.cb_pm.set(round(pm_c,4)); self.cb_pm_e.config(state="disabled")
        self.metal_lbl.config(text=info+(f"  →  φm used {pm_c:.3f} eV" if bc_c==1 else ""))
    def _delcon(self):
        i=self._sel_idx(self.ctree)
        if i is not None: del self.cons[i]; self._rfc()
    def _clrcon(self):
        if self.cons and messagebox.askyesno("Contacts","Delete all contacts?"): self.cons.clear(); self._rfc()


    # ─── JOBS: run / sweep / stop ──────────────────────────────
    def _snapshot(self):
        """Everything a worker thread needs, read from the widgets NOW (the
        worker never touches Tk).  Raises ValueError with a readable message."""
        try:
            t=self._device_dict()
            solver=(int(self.max_p.get()),int(self.max_c.get()),int(self.max_g.get()),
                    float(self.tol_p.get()),float(self.tol_c.get()),1.,1.,
                    dc_method((0,)*7+(self.dc_method.get(),)))
            T=float(self.T.get())
        except Exception:
            raise ValueError("Domain, mesh and solver fields must be numbers (background lifetime: "
                             "a time in s, 'none', or empty for the material defaults).")
        self._tau0(strict=True)
        if not t["regs"]: raise ValueError("Add at least one region.")
        if not t["cons"]: raise ValueError("Add at least one contact.")
        if min(t["Nx"],t["Ny"],t["Nz"])<2: raise ValueError("Each base node count must be at least 2.")
        if not min(t["Lx"],t["Ly"],t["Lz"])>0: raise ValueError("The domain sizes Lx, Ly, Lz must be positive.")
        if not 20.<=T<=2000.: raise ValueError(f"Temperature {T:g} K is outside 20 … 2000 K.")
        bad=[r.label for r in t["regs"] if not (r.x1>r.x0 and r.y1>r.y0 and r.z1>r.z0)]
        if bad: raise ValueError("Region(s) with an end coordinate not above the start: "+", ".join(bad))
        if len(t["cons"])>MAX_CONTACTS: raise ValueError(f"At most {MAX_CONTACTS} contacts.")
        models=self._models()
        graded=bool(self.use_graded.get())
        info=[f"'{c.label}': "+contact_core(c,t["regs"],(t["Lx"],t["Ly"],t["Lz"]),models)[2]
              for c in t["cons"] if getattr(c,"metal","")]
        if info and info!=getattr(self,"_metal_logged",None):
            self._metal_logged=info
            for x in info: self._log("Contact "+x)
        N=self._node_count()
        if N:
            if N*BYTES_PER_NODE>0.8*_ram_bytes():
                raise ValueError(f"The mesh has {N:,} nodes (~{N*BYTES_PER_NODE/1024**3:.1f} GB) - more than "
                                 f"this computer's free memory allows. Reduce Nx/Ny/Nz.")
        return t,solver,models,T,graded

    def _models(self):
        return ((M_BGN if self.m_bgn.get() else 0)|(M_TAU if self.m_tau.get() else 0)|
                (M_VSAT if self.m_vsat.get() else 0)|(M_QC if self.m_qc.get() else 0)|
                (M_LB if self.m_lb.get() else 0)|(M_TUN if self.m_tun.get() else 0)|
                (M_TE if self.m_te.get() else 0)|(M_SBT if self.m_sbt.get() else 0)|
                (M_II if self.m_ii.get() else 0)|(M_INC if self.m_inc.get() else 0))
    def _forget(self):
        self._c_sig=None; self._c_ok=False; self._log("Solution forgotten - next run starts from equilibrium")

    # ─── ANALYSIS MENU ─────────────────────────────────────────
    def _solved_here(self,what):
        """The shown solution is the one held by the solver (needed by tools that re-solve)."""
        s=self.sol
        if s is None or not getattr(self,"_c_ok",False) or getattr(self,"_c_sol",None) is not s or not s.get("dev"):
            messagebox.showinfo(what,"Solve the device first (▶ Run, F5, or a sweep): the tool works at the bias "
                                     "of that solution.  (A pinned sweep's fields are not held by the solver.)")
            return None
        return s
    def _cap_here(self):
        if self.busy: return
        s=self._solved_here("Capacitances")
        if s is None: return
        cons=s["dev"]["cons"]; groups=con_groups(cons); vapp=[float(v) for v in s["Vs"]]
        if len(groups)<2: messagebox.showinfo("Capacitances","The device needs two terminals at least."); return
        job=Job("cap",1); job.nthreads=self._nthreads()
        self.sv.set(f"Capacitances at this bias: {2*(len(groups)-1)} extra solves…")
        def work(job):
            r=cap_matrix(cons,groups,vapp=vapp,restore=True,job=job)
            api_resolve()                          # back to this bias with its own currents
            return dict(r=r,groups=groups,cons=cons,vapp=vapp,L=s["dev"].get("L"),dt=time.time()-job.t0)
        self._start(job,work,self._cap_here_done)
    def _cap_here_done(self,res):
        r=res["r"]
        if r is None: messagebox.showerror("Capacitances","The terminal charges could not be evaluated."); return
        groups=res["groups"]; cons=res["cons"]; vapp=res["vapp"]; K=r["K"]; keys=[k for k,_ in groups]
        P=dict(L=res["L"],power=self._power())
        fac,un=self._cap_scale(P)
        bcs=[c.bc for c in cons]; gv=lambda idx: float(np.mean([vapp[c] for c in idx]))
        w=max(10,max(len(k) for k in keys)+2)
        lines=["Bias: "+", ".join(f"{k} = {gv(idx):g} V" for k,idx in groups),
               f"Unit: {un}"+(" (of the cell footprint, the x-z face)" if un=="nF/cm²" else ""),"",
               "Capacitance between two terminals C_ij = -dQ_i/dV_j; on the diagonal dQ_i/dV_i (all other",
               "terminals held): the capacitance of terminal i to everything else.",
               "".ljust(w)+"".join(k[:w-1].rjust(w) for k in keys)]
        for i,k in enumerate(keys):
            lines.append(k[:w-1].ljust(w)+"".join(f"{(K[i,j] if i==j else -K[i,j])*fac:{w}.4g}" for j in range(len(keys))))
        gi=[i for i,(_,idx) in enumerate(groups) if all(bcs[c]==2 for c in idx)]
        ng=[i for i in range(len(groups)) if i not in gi]
        if gi and len(ng)>=2:
            vmin=min(gv(groups[i][1]) for i in ng)
            d=max(ng,key=lambda i:abs(gv(groups[i][1])-vmin))
            Ciss=float(K[np.ix_(gi,gi)].sum()); Coss=float(K[d,d]); Crss=-float(K[gi,d].sum())
            lines+=["",f"MOSFET datasheet set (drain = {keys[d]}, gates together, the rest as source):",
                    f"  C_iss = {Ciss*fac:.4g}   C_oss = {Coss*fac:.4g}   C_rss = {Crss*fac:.4g}  {un}"]
        lines+=["",f"Partition of the nodes: {r['meet']} meeting edges"+
                (" (off state: exact low-frequency capacitances)" if r["meet"]==0 else
                 " - a conducting channel joins two terminals; the split of its charge between them is approximate"),
                f"Reciprocity |C_ij - C_ji| / C: {r['recip']:.1e}   charge conservation: {r['neutral']:.1e}",
                f"{r['nsolve']} extra solves (±{r['dV']*1e3:.3g} mV)"+("" if r["ok"] else " - NOT all converged")+
                f", {res['dt']:.1f} s"]
        self._log(f"Capacitances at this bias: {r['nsolve']} solves, meeting edges {r['meet']}")
        self.sv.set("Capacitances at this bias: see the window")
        self._report("Capacitances at this bias (quasi-static)","\n".join(lines))
    def _ron_here(self):
        s=self._solved_here("On-resistance by region")
        if s is None: return
        regs=s["dev"]["regs"]; cons=s["dev"]["cons"]; own=self._owner(s)
        b=joule_breakdown(s,own,len(regs))
        if b is None: messagebox.showinfo("On-resistance by region","This solution has no per-carrier currents (solve again)."); return
        groups=con_groups(cons); I=np.asarray(s["I"],float); Vs=np.asarray(s["Vs"],float)
        bcs=[c.bc for c in cons]
        gI={k:float(I[idx].sum()) for k,idx in groups}
        car=[k for k,idx in groups if not all(bcs[c]==2 for c in idx)]
        if not car: messagebox.showinfo("On-resistance by region","No carrier terminal."); return
        kmax=max(car,key=lambda k:abs(gI[k])); Iref=abs(gI[kmax])
        Pterm=float(np.sum(Vs*I))
        if Iref<=0: messagebox.showinfo("On-resistance by region","No current flows in this solution."); return
        Afp=self._cell_area(dict(L=s["dev"].get("L")))
        rows=[(r.label,float(b["P"][k])) for k,r in enumerate(regs)]
        rest=b["Ptot"]-sum(p for _,p in rows)
        if abs(rest)>1e-6*abs(b["Ptot"]): rows.append(("(nodes of no region)",rest))
        w=max(22,max(len(n) for n,_ in rows)+2)
        lines=[f"Current: |I({kmax})| = {Iref:.4e} A per cell;  terminal power Σ V·I = {Pterm:.4e} W",
               "Each region's share of the on-resistance R_i = P_i / I², P_i = ∫ (J_n·∇E_Fn + J_p·∇E_Fp) dV",
               "(the power the carriers lose in it).  Meaningful when one current runs through the device",
               "(drain to source) - not with large gate or body currents.","",
               "Region".ljust(w)+"P (W per cell)".rjust(16)+"share".rjust(9)+"R_i (Ω per cell)".rjust(18)
               +("R_i,sp (mΩ·cm²)".rjust(18) if Afp>0 else "")]
        for n,Pk in sorted(rows,key=lambda t:-abs(t[1])):
            Ri=Pk/Iref**2
            lines.append(n[:w-1].ljust(w)+f"{Pk:16.4e}"+f"{100*Pk/b['Ptot'] if b['Ptot'] else 0:8.1f}%"+f"{Ri:18.4e}"
                         +(f"{Ri*Afp*1e3:18.4g}" if Afp>0 else ""))
        tot=b["Ptot"]; Rt=tot/Iref**2
        lines+=["",f"Total in the semiconductor: {tot:.4e} W = {100*tot/Pterm if Pterm else 0:.1f} % of Σ V·I;  "
                   f"R = {Rt:.4e} Ω per cell"+(f" = {Rt*Afp*1e3:.4g} mΩ·cm²" if Afp>0 else ""),
                "The rest is lost in the node-to-node discretisation of the gradients (thin channels, contacts):",
                "refine the mesh where the current crowds for a closer match."]
        if s.get("mesh")=="tri": lines.append("Triangular mesh: computed on its tensor-line resampling (approximate).")
        self._report("On-resistance by region","\n".join(lines))
    def _physics_check(self):
        """Analysis → Check the device's physics: the agent toolkit's check
        (semiagent.check_device) of the editor's device before anything is
        solved - junction depletion, punch- and reach-through, breakdown
        against the voltages applied, MOS threshold and oxide field, contacts,
        floating regions, the mesh and the sweep.  Pure Python: the solver
        core and the solution are not touched."""
        try:
            import semiagent as SA
        except Exception as e:
            messagebox.showerror("Check the device's physics",f"semiagent.py could not be loaded:\n{e}"); return
        try:
            R=SA.check_device(_jsonable(self._device_json()))
        except Exception as e:
            messagebox.showerror("Check the device's physics",f"{type(e).__name__}: {e}"); return
        c=R.counts()
        msg=f"Physics check: {c['error']} error(s), {c['warn']} warning(s), {c['info']} note(s)"
        self._log(msg); self.sv.set(msg+" - see the window")
        self._report("Check the device's physics (before a run)",R.text()+
                     "\n\nEstimates from closed-form theory with the solver's own material parameters (semiagent.py; "
                     "Help → Agent toolkit) - a guide for setting up a run, not a replacement for it.")
    def _report(self,title,text):
        top=self._text_window(title,w=980,h=560)
        fr,t=self._styled_text(top); fr.pack(fill=tk.BOTH,expand=True,padx=6,pady=6)
        t.configure(wrap="none"); t.insert("1.0",text,("pre",)); t.configure(state="disabled")
        bf=tk.Frame(top,bg=C["panel"]); bf.pack(fill=tk.X,padx=6,pady=(0,6))
        def cp():
            self.clipboard_clear(); self.clipboard_append(text); self.sv.set("Copied to the clipboard")
        self._btn(bf,"Copy",cp,bg=C["border"]).pack(side=tk.LEFT,padx=3)
        self._btn(bf,"Close",top.destroy,bg=C["border"]).pack(side=tk.RIGHT,padx=3)
        self._last_report=(title,text)
        return top

    def _set_threads(self):
        try: n=max(1,min(int(self.threads.get()),self.ncpu))
        except Exception: return
        self.threads.set(n); os.environ["OMP_NUM_THREADS"]=str(n)
        self._log(f"CPU threads: {n} (used from the next run)")
    def _nthreads(self):
        try: return max(1,min(int(self.threads.get()),self.ncpu))
        except Exception: return self.ncpu

    def _set_busy(self,busy):
        self.busy=busy
        st_on,st_off=("disabled","normal") if busy else ("normal","disabled")
        self.b_run.config(state=st_on); self.b_swp.config(state=st_on); self.b_stop.config(state=st_off)
        self.tmpl_btn.config(state="disabled" if busy else "normal")
        if not busy: self.pg["value"]=0.

    def _start(self,job,work,on_done):
        """Run work(job) in a thread; progress and results come back through
        a queue polled from the Tk main loop."""
        self.job=job; api_unstop(); self._q=queue.Queue(); self._set_busy(True)
        def W():
            try: res=work(job); self._q.put(("done",res))
            except MemoryError as e: self._q.put(("error",str(e)))
            except Exception: self._q.put(("error",traceback.format_exc()))
        threading.Thread(target=W,daemon=True).start()
        self._poll_id=self.after(120,lambda:self._poll(on_done))

    def _poll(self,on_done):
        job=self.job
        try:
            t,it,res,steps,phase,tot=progress()
            ph={1:"equilibrium",2:"gate ramp",3:"bias ramp"}.get(int(phase),"")
            el=time.time()-job.t0
            if job.kind=="transient":
                frac=min(max(getattr(job,"frac",0.),0.),1.); txt=f"step {job.k} · Newton {job.ev}" if job.k else "starting"
                if getattr(job,"cyc",None): txt+=f" · cycle {job.cyc} (change {getattr(job,'dcyc',0.):.1e})"
            elif job.kind=="sweep":
                frac=(job.k+min(max(t,0.),1.))/max(job.N,1)
                ex=getattr(job,"extra",0)
                txt=getattr(job,"tag","")+f"point {min(job.k+1,job.N)}/{job.N}"+(f" (+{ex} refined)" if ex else "")
            else:
                frac=min(max(t,0.),1.); txt="solving"
            if job.ev>1 and job.kind!="transient": txt+=f" · I=0 search #{job.ev}"
            if ph: txt+=f" · {ph} {100*t:.0f}% · Gummel {int(it)} · res {res:.1e}"
            if job.stop: txt="stopping…"
            self.pg["value"]=100.*frac; self.pg_txt.set(f"{txt} · {el:.0f} s")
        except Exception: pass
        try:
            while True:
                kind,data=self._q.get_nowait()
                if kind=="point": self._iv_point(data)
                elif kind=="trpoint": self._tr_point(data)
                elif kind=="call":                 # a worker asks the Tk thread to run this
                    try: data()
                    except Exception: self._log("ERROR: "+traceback.format_exc().strip().splitlines()[-1])
                elif kind=="done":
                    self._set_busy(False); self.pg_txt.set("")
                    try: on_done(data)
                    except Exception: messagebox.showerror("Display error",traceback.format_exc())
                    return
                elif kind=="error":
                    self._set_busy(False); self.pg_txt.set(""); self._c_sig=None
                    self.sv.set("Solver error - see the message"); self._log("ERROR: "+data.strip().splitlines()[-1])
                    messagebox.showerror("Solver error",data); return
        except queue.Empty: pass
        self._poll_id=self.after(150,lambda:self._poll(on_done))

    def _stop(self):
        if self.busy and self.job is not None:
            self.job.request_stop(); self.pg_txt.set("stopping…"); self._log("Stop requested")

    def _prepare(self,job,t,solver,models,T,graded,sig,reuse):
        """(worker) set the device up unless the C state can be continued.
        The OpenMP thread count is a per-thread setting, so it is applied
        here, in the worker thread that runs the solver."""
        api_threads(max(1,int(getattr(job,"nthreads",0) or self.ncpu)))
        if reuse and sig==self._c_sig and self._c_ok:
            return False
        self._c_ok=False
        xs,ys,zs=setup_device(t,solver=solver,models=models,T=T,graded=graded)
        self._c_sig=sig; self._grid=(xs,ys,zs)
        return True

    def _run(self):
        if self.busy: return
        try: t,solver,models,T,graded=self._snapshot()
        except ValueError as e: messagebox.showerror("Cannot run",str(e)); return
        sig=device_signature(t,solver,models,T,graded)
        cons=t["cons"]; vapp=[c.V for c in cons]
        fkey=self._gmap.get(self.iv_flt.get(),"(none)")
        flt=group_of(cons,fkey) if fkey!="(none)" else []
        job=Job("run",1); reuse=bool(self.reuse_sol.get()); job.nthreads=self._nthreads()
        nn=self._node_count()
        amr=None
        if self.amr_on.get() and t.get("mesh")!="tri":
            try: amr=(max(1,int(self.amr_passes.get())),max(1.,float(self.amr_budget.get())),
                      max(0.05,float(self.amr_kappa.get())))
            except Exception:
                messagebox.showerror("Cannot run","Adaptive mesh refinement: passes, max nodes and threshold must be numbers."); return
        self.sv.set(f"Solving {self.tname} ({nn:,} nodes{', prisms' if t.get('mesh')=='tri' else ''}"
                    f"{', adaptive mesh' if amr else ''})…")
        def work(job):
            fresh=self._prepare(job,t,solver,models,T,graded,sig,reuse)
            info=[]
            if amr:
                base=dict(t); base["amr"]=None
                N0=int(np.prod([len(a) for a in make_grid(base,graded)]))
                ok,Vx,info=amr_run(t,cons,flt,job,vapp,solver,models,T,graded,passes=amr[0],
                                   max_nodes=int(amr[1]*N0),kappa=amr[2])
                if info:                                  # the C state is the refined device now
                    self._c_sig=device_signature(t,solver,models,T,graded); self._grid=tuple(make_grid(t,graded))
                    fresh=True
            else:
                ok,Vx=run_point(cons,flt,job,vapp)
            self._c_ok=True
            s=pull()
            if s is not None:
                s["dev"]=dict(regs=t["regs"],cons=cons,sheets=t.get("sheets",[]),L=(t["Lx"],t["Ly"],t["Lz"]),
                              defects=t.get("defects") or [])
                s["models"]=models
            return dict(ok=ok,Vx=Vx,s=s,fresh=fresh,dt=time.time()-job.t0,flt=flt,cons=cons,vapp=vapp,
                        its=api_stat(3),stopped=job.stop,notes=list(_DEFECT_NOTES) if t.get("defects") else [],
                        amr=copy.deepcopy(t.get("amr")) if amr else None,amr_info=info,amr_on=bool(amr))
        self._start(job,work,self._run_done)

    def _defect_notes(self,r):
        """Log what the defect mapping reported (defects that found no mesh node...)."""
        notes=r.get("notes") or []
        if r.get("fresh"): self._def_summary(notes)
        for n in notes if r.get("fresh") else []: self._log("Defect: "+n)
    def _run_done(self,r):
        s=r["s"]; self.sol=s; self._c_sol=s; self._defect_notes(r)
        self._sol_ctx=dict(vapp=r["vapp"],flt=r["flt"],Vx=r.get("Vx"),note=None)
        if r.get("amr_info"):
            self.amr_nodes=r.get("amr") or {}; self._amr_label(r["amr_info"])
            self._log("Adaptive mesh: "+"; ".join(f"pass {i+1} +{a} lines → {b:,} nodes{'' if c else ' (not converged)'}"
                                                  for i,(a,b,c) in enumerate(r["amr_info"])))
            self._mesh_update(redraw=False); self._ddev()
        elif r.get("amr_on") and r["ok"]:
            self._log("Adaptive mesh: the solution is resolved at this bias - no refinement needed")
        elif self.amr_on.get() and self.mesh_type.get()=="tri":
            self._log("Adaptive mesh refinement works on the rectangular mesh only - skipped")
        ok=r["ok"]; dt=r["dt"]
        state="STOPPED" if r["stopped"] else ("CONVERGED" if ok else "NOT CONVERGED (last converged bias kept)")
        extra=""
        if r["flt"] and r["Vx"] is not None:
            extra=f" · floating {r['cons'][r['flt'][0]].net or r['cons'][r['flt'][0]].label} = {r['Vx']:.4f} V"
        self.cv2.set(f"{'✓' if ok else '✗'} {dt:.1f} s · Gummel {r['its']}"+(" · from equilibrium" if r["fresh"] else " · continued"))
        self.sv.set(f"{self.tname}: {state} in {dt:.1f} s{extra}")
        self._log(f"Run {self.tname}: {state}, {dt:.1f} s, Gummel its {r['its']}"+extra)
        self._fill_results(s,r["cons"],r["vapp"],r["flt"],r.get("Vx"))
        if s:
            self._new_solution_views()
            self.nb.select(self.tb)

    def _new_solution_views(self):
        s=self.sol
        Nx,Ny,Nz=s["Nx"],s["Ny"],s["Nz"]
        keep=not getattr(self,"_fresh_cuts",True); self._fresh_cuts=False
        ax=self.sl_axis.get(); mx={"X":Nx,"Y":Ny,"Z":Nz}[ax]-1
        self.sl_scale.configure(to=mx)
        if not keep or self.sl_pos.get()>mx or self.sl_pos.get()<=0: self.sl_pos.set(mx//2)
        self._upd_band_axis(keep=keep); self._upd_curr_axis(keep=keep); self._upd_fi_axis(keep=keep)
        self._upd_slice()

    def _sweep(self):
        if self.busy: return
        if self.run_mode.get()=="transient": return self._transient()
        try: t,solver,models,T,graded=self._snapshot()
        except ValueError as e: messagebox.showerror("Cannot sweep",str(e)); return
        try:
            Vs=float(self.ivS.get()); Ve=float(self.ivE.get()); Np=int(self.ivN.get())
            bv=float(self.bv_thr.get())
        except Exception:
            messagebox.showerror("Cannot sweep","Start, end, points and BV knee must be numbers."); return
        if not (1<=Np<=2000): messagebox.showerror("Cannot sweep","Points must be 1…2000."); return
        cons=t["cons"]; groups=con_groups(cons)
        tkey=self._gmap.get(self.iv_tgt.get())
        tgt=group_of(cons,tkey) if tkey else []
        if not tgt: messagebox.showerror("Cannot sweep","Choose the swept terminal in the Sweep page."); return
        fkey=self._gmap.get(self.iv_flt.get(),"(none)")
        flt=group_of(cons,fkey) if fkey!="(none)" else []
        if set(flt)&set(tgt): messagebox.showerror("Cannot sweep","The floating terminal cannot be the swept one."); return
        okey=self._gmap.get(self.iv_out.get(),"auto")
        cap=None
        if self.iv_cap.get():
            if flt: messagebox.showerror("Cannot sweep","Capacitances need every terminal driven: clear the floating terminal "
                                         "(or turn 'Capacitances' off)."); return
            roles=cap_roles(groups,[c.bc for c in cons],tkey)
            if roles is None: messagebox.showerror("Cannot sweep","Capacitances need a second terminal."); return
            cap=dict(groups=roles["groups"],ref=roles["ref"],kind=roles["kind"])
        sig=device_signature(t,solver,models,T,graded)
        vapp=[c.V for c in cons]
        job=Job("sweep",Np); job.nthreads=self._nthreads()
        self._live=[]; self._live_meta=dict(cons=cons,groups=groups,tkey=tkey,fkey=fkey if flt else None,
                                            okey=okey,bv=bv,Vs=Vs,Ve=Ve,wl=self.tmeta.get("wl"),models=models,T=T,
                                            cap=cap,L=(t["Lx"],t["Ly"],t["Lz"]),power=self._power(),vapp=vapp)
        self.sv.set(f"Sweeping {tkey}: {Vs:g} → {Ve:g} V, {Np} points"+(f", {fkey} floating" if flt else "")+"…")
        self._log(f"Sweep {self.tname}: {tkey} {Vs:g}→{Ve:g} V ({Np} pts)"+(f", floating {fkey}" if flt else ""))
        refine=bool(self.iv_refine.get()); reuse=bool(self.reuse_sol.get())
        if self.iv_live.get(): self.nb.select(self.ti)
        def work(job):
            fresh=self._prepare(job,t,solver,models,T,graded,sig,reuse)
            R=run_sweep(cons,tgt,Vs,Ve,Np,flt,job,on_point=lambda k,rec:self._q.put(("point",rec)),
                        vapp=vapp,refine=refine,max_fail=2 if models&M_II else 0,cap=cap)
            self._c_ok=True
            A=np.array([api_conA(c) for c in range(len(cons))])
            s=pull()
            if s is not None:
                s["dev"]=dict(regs=t["regs"],cons=cons,sheets=t.get("sheets",[]),L=(t["Lx"],t["Ly"],t["Lz"]),
                              defects=t.get("defects") or [])
                s["models"]=models
            return dict(R=R,A=A,s=s,fresh=fresh,dt=time.time()-job.t0,stopped=job.stop,
                        cons=cons,vapp=vapp,tgt=tgt,flt=flt,notes=list(_DEFECT_NOTES) if t.get("defects") else [])
        self._start(job,work,self._sweep_done)

    def _iv_point(self,rec):
        self._live.append(rec)
        if not self.iv_live.get(): return
        now=time.time()
        if now-self._live_last>0.6:
            self._live_last=now
            try: self._plot_iv(live=True)
            except Exception: pass

    def _sweep_done(self,r):
        R=r["R"]; m=self._live_meta; cons=r["cons"]; self._defect_notes(r)
        self.ivd=dict(R=R,A=r["A"],cons=cons,groups=con_groups(cons),tkey=m["tkey"],fkey=m["fkey"],
                      okey=m["okey"],bv=m["bv"],labels=[c.label for c in cons],bcs=[c.bc for c in cons],
                      vapp=r["vapp"],tname=self.tname,wl=m.get("wl"),models=m.get("models"),
                      Vs=m.get("Vs"),Ve=m.get("Ve"),T=m.get("T"),cap=m.get("cap"),L=m.get("L"),power=m.get("power"))
        n=len(R["V"]); nc=int(np.sum(R["conv"])) if n else 0
        state="STOPPED" if r["stopped"] else "done"
        sf=R.get("stop_fail",float("nan"))
        if sf==sf:
            self._log(f"Sweep ended early at V = {sf:g} V: the last points did not converge"
                      +(" (avalanche breakdown)" if (m.get("models") or 0)&M_II else ""))
        self.cv2.set(f"sweep {nc}/{n} converged · {r['dt']:.1f} s")
        self.sv.set(f"Sweep {state}: {nc}/{n} points converged in {r['dt']:.1f} s (fields show the last point)")
        self._log(f"Sweep {state}: {nc}/{n} converged, {r['dt']:.1f} s")
        if r["s"] is not None:
            self.sol=r["s"]; self.ivd["s"]=r["s"]; self._c_sol=r["s"]
            self._sol_ctx=dict(vapp=r["vapp"],flt=r["flt"],Vx=None,note="last sweep point")
            self._fill_results(r["s"],cons,r["vapp"],r["flt"],None,note="last sweep point")
            self._new_solution_views()
        self._plot_iv(); self.nb.select(self.ti)

    # ─── PINNED SWEEPS ─────────────────────────────────────────
    PIN_COLS=["#f472b6","#38bdf8","#facc15","#a78bfa","#fb923c","#4ade80","#f87171","#22d3ee"]
    PIN_FIELDS_MAX=600_000            # nodes: larger solutions are pinned without their fields
    def _pin_record(self,d,name,s=None,color=None):
        """A pinned copy of a sweep record (arrays and contacts copied)."""
        keep=dict(R={k:np.array(v,copy=True) for k,v in d["R"].items()},
                  A=None if d.get("A") is None else np.array(d["A"],copy=True),
                  cons=copy.deepcopy(d.get("cons")),groups=copy.deepcopy(d["groups"]),
                  tkey=d["tkey"],fkey=d.get("fkey"),okey=d.get("okey"),bv=d.get("bv",0.),wl=d.get("wl"),
                  models=d.get("models"),tname=d.get("tname",""),labels=list(d.get("labels") or []),
                  bcs=list(d.get("bcs") or [c.bc for c in d["cons"]]),vapp=list(d.get("vapp") or []),
                  Vs=d.get("Vs"),Ve=d.get("Ve"),T=d.get("T"),cap=copy.deepcopy(d.get("cap")),L=d.get("L"),
                  power=dict(d.get("power") or {}))
        if s is not None and s.get("nodes",0)>self.PIN_FIELDS_MAX: s=None
        if color is None:
            used={p["color"] for p in self.pins}
            color=next((c for c in self.PIN_COLS if c not in used),self.PIN_COLS[len(self.pins)%len(self.PIN_COLS)])
        return dict(name=name,color=color,show=True,d=keep,s=s,when=time.strftime("%H:%M:%S"))
    def _unique_pin_name(self,name):
        have={p["name"] for p in self.pins}
        if name not in have: return name
        k=2
        while f"{name} ({k})" in have: k+=1
        return f"{name} ({k})"
    def _pin_sweep(self):
        d=self.ivd
        if d is None or not len(d["R"]["V"]):
            messagebox.showinfo("Pin sweep","Run a sweep first (↔ Sweep, F6): the last sweep is what gets pinned."); return
        name=self._unique_pin_name(d.get("tname") or self.tname or "sweep")
        self.pins.append(self._pin_record(d,name,s=d.get("s")))
        self._log(f"Pinned sweep '{name}'"); self.sv.set(f"Pinned '{name}' - the next sweeps are drawn over it")
        self._plot_iv(); self._pins_fill()
    def _pins_win(self):
        top=self._pin_top
        if top is not None and top.winfo_exists():
            top.deiconify(); top.lift(); self._pins_fill(); return
        top=tk.Toplevel(self); top.title("Pinned sweeps"); top.configure(bg=C["panel"]); top.transient(self)
        self._pin_top=top
        try: top.geometry(f"+{self.winfo_rootx()+120}+{self.winfo_rooty()+110}")
        except Exception: pass
        tk.Label(top,text="Pinned sweeps are drawn over the last sweep on the I-V tab. Click 'Shown' to hide or show one.",
                 bg=C["panel"],fg=C["sub"],font=self.F["small"],anchor="w").pack(fill=tk.X,padx=10,pady=(8,2))
        lf=tk.Frame(top,bg=C["panel"]); lf.pack(fill=tk.BOTH,expand=True,padx=8,pady=2)
        cols=(("show",56,"Shown"),("name",200,"Name"),("dev",190,"Device"),("sweep",210,"Sweep"),
              ("when",70,"Pinned"),("fields",56,"Fields"))
        tv=ttk.Treeview(lf,columns=[c for c,_,_ in cols],show="headings",height=10,selectmode="browse")
        for c,w,t in cols:
            tv.heading(c,text=t); tv.column(c,width=w,anchor="center" if c in ("show","when","fields") else "w",
                                            stretch=c in ("name","dev","sweep"))
        vs=ttk.Scrollbar(lf,orient="vertical",command=tv.yview); tv.configure(yscrollcommand=vs.set)
        tv.pack(side=tk.LEFT,fill=tk.BOTH,expand=True); vs.pack(side=tk.LEFT,fill=tk.Y)
        tv.bind("<ButtonRelease-1>",self._pins_click); tv.bind("<Double-1>",lambda e:self._pins_rename())
        self._pin_tv=tv
        bf=tk.Frame(top,bg=C["panel"]); bf.pack(fill=tk.X,padx=8,pady=(4,8))
        for txt,fn in (("Rename…",self._pins_rename),("Colour…",self._pins_colour),("Show fields",self._pins_fields),
                       ("Export CSV…",self._pins_csv),("Remove",self._pins_remove),("Remove all",self._pins_clear)):
            self._btn(bf,txt,fn,bg=C["border"]).pack(side=tk.LEFT,padx=3)
        self._pins_fill()
    def _pins_fill(self):
        self._ptab_fill()
        top=self._pin_top
        if top is None or not top.winfo_exists(): return
        tv=self._pin_tv; sel=tv.selection()
        for it in tv.get_children(): tv.delete(it)
        for k,p in enumerate(self.pins):
            d=p["d"]; R=d["R"]; V=R["V"]
            rng=f"{d['tkey']} {V.min():.3g}…{V.max():.3g} V ({int(np.sum(R['conv']))}/{len(V)} conv.)" if len(V) else d["tkey"]
            tag="p"+p["color"].lstrip("#"); tv.tag_configure(tag,foreground=p["color"])
            tv.insert("","end",iid=str(k),values=("✓" if p.get("show",True) else "–",p["name"],d.get("tname",""),rng,
                                                  p["when"],"yes" if p.get("s") is not None else "-"),tags=(tag,))
        if sel and tv.exists(sel[0]): tv.selection_set(sel[0])
        self.iv_pin_lbl.config(text=f"{len(self.pins)} pinned" if self.pins else "")
    def _pin_sel(self):
        tv=getattr(self,"_pin_tv",None)
        if tv is None or not tv.selection(): return None
        k=int(tv.selection()[0]); return k if k<len(self.pins) else None
    def _pins_click(self,e):
        tv=self._pin_tv; it=tv.identify_row(e.y); col=tv.identify_column(e.x)
        if not it or col!="#1": return
        p=self.pins[int(it)]; p["show"]=not p.get("show",True)
        self._pins_fill(); self._replot_iv()
    def _pins_rename(self):
        k=self._pin_sel()
        if k is None: return
        from tkinter import simpledialog
        v=simpledialog.askstring("Rename pinned sweep","Name:",initialvalue=self.pins[k]["name"],parent=self._pin_top)
        if v and v.strip(): self.pins[k]["name"]=v.strip(); self._pins_fill(); self._replot_iv()
    def _pins_colour(self):
        k=self._pin_sel()
        if k is None: return
        from tkinter import colorchooser
        c=colorchooser.askcolor(color=self.pins[k]["color"],parent=self._pin_top,title="Curve colour")
        if c and c[1]: self.pins[k]["color"]=c[1]; self._pins_fill(); self._replot_iv()
    def _pins_fields(self):
        k=self._pin_sel()
        if k is None: messagebox.showinfo("Pinned sweeps","Select a pinned sweep first.",parent=self._pin_top); return
        p=self.pins[k]
        if p.get("s") is None:
            messagebox.showinfo("Pinned sweeps","This pin was stored without its fields (an A/B run with 'keep the "
                                "fields' off, or a very large mesh).",parent=self._pin_top); return
        d=p["d"]; self.sol=p["s"]
        self._fill_results(p["s"],d["cons"],d.get("vapp") or None,None,None,note=f"pinned '{p['name']}', last sweep point")
        self._fresh_cuts=False; self._new_solution_views()
        self.sv.set(f"Fields of '{p['name']}' (its last sweep point) in the solution tabs")
    def _pins_remove(self):
        k=self._pin_sel()
        if k is None: return
        del self.pins[k]; self._pins_fill(); self._replot_iv()
        if not self.pins and self.ivd is None: self._plot_iv()
    def _pins_clear(self):
        if not self.pins: return
        if not messagebox.askyesno("Pinned sweeps",f"Remove all {len(self.pins)} pinned sweeps?",parent=self._pin_top): return
        self.pins=[]; self._pins_fill()
        if self.ivd is not None: self._plot_iv()
        else: self._placeholder(self.fiv,self.cviv,"No sweep yet - set it up in the Sweep page and press ↔ Sweep (F6)")
        self.iv_pin_lbl.config(text="")
    def _pins_csv(self):
        if not self.pins: return
        p=filedialog.asksaveasfilename(defaultextension=".csv",filetypes=[("CSV","*.csv")],parent=self._pin_top,
                                       initialfile="pinned_sweeps.csv")
        if not p: return
        n=max(len(q["d"]["R"]["V"]) for q in self.pins); cols=[]; hdr=[]
        for q in self.pins:
            P=self._iv_prep(q["d"]); V=P["V"]; I=P["gI"][P["okey"]]
            pad=lambda a:np.concatenate([np.asarray(a,float),np.full(n-len(a),np.nan)])
            nm=q["name"].replace(",",";")
            cols+= [pad(V),pad(I),pad(P["cv"].astype(float))]
            hdr+=[f"{nm}: V_{P['tkey']}_V",f"{nm}: I_{P['okey']}_A",f"{nm}: converged"]
        np.savetxt(p,np.column_stack(cols),delimiter=",",fmt="%.8e",comments="",header=",".join(hdr))
        self.sv.set(f"Pinned sweeps → {p}"); self._log(f"Pinned sweeps exported to {p}")

    # ─── A/B COMPARE ───────────────────────────────────────────
    MODEL_NAMES={M_BGN:"BGN",M_TAU:"τ(N)",M_VSAT:"v_sat",M_QC:"MLDA",M_LB:"Lombardi",M_TUN:"tunnelling",
                 M_TE:"TE",M_SBT:"barrier tunnelling",M_II:"avalanche",M_INC:"incomplete ionisation"}
    def _ab_win(self):
        top=self._ab_top
        if top is not None and top.winfo_exists():
            top.deiconify(); top.lift(); self._ab_fill(); return
        top=tk.Toplevel(self); top.title("Compare designs A and B"); top.configure(bg=C["panel"]); top.transient(self)
        self._ab_top=top
        try: top.geometry(f"+{self.winfo_rootx()+100}+{self.winfo_rooty()+80}")
        except Exception: pass
        tk.Label(top,text="Capture two designs, then run the Sweep page's sweep on both - their curves come out side "
                          "by side on the I-V tab (each one pinned). A design is everything in the editor: structure, "
                          "mesh, contact voltages, physics models and temperature, as they are when you press Capture. "
                          "Load a template (or edit the device) and capture A; change it and capture B; Run.",
                 bg=C["panel"],fg=C["sub"],font=self.F["small"],justify="left",anchor="w",wraplength=600
                 ).pack(fill=tk.X,padx=10,pady=(8,4))
        row=tk.Frame(top,bg=C["panel"]); row.pack(fill=tk.X,padx=8,pady=2)
        self.ab_name={}; self.ab_lbl={}
        for k,slot in enumerate(("A","B")):
            fr=tk.LabelFrame(row,text=f" Design {slot} ",bg=C["panel"],fg=C["accent"],font=self.F["uib"],bd=1,relief="groove")
            fr.grid(row=0,column=k,sticky="nsew",padx=4); row.columnconfigure(k,weight=1)
            v=tk.StringVar(value=(self.ab[slot] or {}).get("name","")); self.ab_name[slot]=v
            f1=tk.Frame(fr,bg=C["panel"]); f1.pack(fill=tk.X,padx=6,pady=(4,2))
            tk.Label(f1,text="Name",bg=C["panel"],fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT)
            e=tk.Entry(f1,textvariable=v,width=24,bg=C["field"],fg=C["text"],insertbackground=C["text"],relief="flat",
                       font=self.F["ui"]); e.pack(side=tk.LEFT,fill=tk.X,expand=True,padx=4)
            e.bind("<FocusOut>",lambda _e,sl=slot:self._ab_rename(sl)); e.bind("<Return>",lambda _e,sl=slot:self._ab_rename(sl))
            l=tk.Label(fr,text="",bg=C["panel"],fg=C["text"],font=self.F["small"],justify="left",anchor="w",wraplength=280)
            l.pack(fill=tk.X,padx=6,pady=2); self.ab_lbl[slot]=l
            f2=tk.Frame(fr,bg=C["panel"]); f2.pack(fill=tk.X,padx=6,pady=(2,6))
            self._btn(f2,"Capture the editor's device",lambda sl=slot:self._ab_capture(sl)).pack(side=tk.LEFT,padx=2)
            self._btn(f2,"Load into the editor",lambda sl=slot:self._ab_load(sl),bg=C["border"]).pack(side=tk.LEFT,padx=2)
        vf=tk.Frame(top,bg=C["panel"]); vf.pack(fill=tk.X,padx=10,pady=4); self._ab_vf=vf
        tk.Label(vf,text="Variants of the loaded template",bg=C["panel"],fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT)
        self.ab_var=tk.StringVar()
        self.ab_vcb=ttk.Combobox(vf,textvariable=self.ab_var,values=[],state="readonly",width=34,font=self.F["ui"])
        self.ab_vcb.pack(side=tk.LEFT,padx=4)
        for slot in ("A","B"):
            self._btn(vf,f"→ {slot}",lambda sl=slot:self._ab_variant(sl),bg=C["border"]).pack(side=tk.LEFT,padx=2)
        self.ab_sw=tk.Label(top,text="",bg=C["panel"],fg=C["yellow"],font=self.F["small"],justify="left",anchor="w",
                            wraplength=600)
        self.ab_sw.pack(fill=tk.X,padx=10,pady=2)
        bf=tk.Frame(top,bg=C["panel"]); bf.pack(fill=tk.X,padx=8,pady=(4,8))
        self._check(bf,"Keep the final fields of both (Pins… → Show fields)",self.ab_keep,lambda:None)
        self._btn(bf,"Close",top.destroy,bg=C["border"]).pack(side=tk.RIGHT,padx=3)
        self.ab_run_btn=self._btn(bf,"▶ Run A and B",self._ab_run,bg=C["green"],fg="#03130a")
        self.ab_run_btn.pack(side=tk.RIGHT,padx=3)
        self._ab_fill()
    def _ab_fill(self):
        top=self._ab_top
        if top is None or not top.winfo_exists(): return
        mn=self.MODEL_NAMES
        for slot in ("A","B"):
            a=self.ab[slot]
            if a is None: self.ab_lbl[slot].config(text="(empty - press Capture)",fg=C["sub"]); continue
            t,solver,models,T,graded=a["snap"]
            ml=", ".join(v for b,v in mn.items() if models&b) or "none"
            vv=", ".join(f"{c.label} {c.V:g} V" for c in t["cons"][:6])+(" …" if len(t["cons"])>6 else "")
            fk=a.get("fkey","(none)")
            self.ab_lbl[slot].config(fg=C["text"],text=f"{a['tname']} · {a['nodes']:,} nodes · {T:g} K · captured {a['when']}\n"
                                                       f"models: {ml}\ncontacts: {vv}"+
                                                       (f"\nopen (floating, I = 0): {fk}" if fk!="(none)" else ""))
        base=self.tname.split(" [")[0]
        vars_=[lab for lab,_ in TEMPLATE_VARIANTS.get(base,[])]
        self.ab_vcb.configure(values=vars_,state="readonly" if vars_ else "disabled")
        if vars_ and self.ab_var.get() not in vars_: self.ab_var.set(vars_[0])
        if not vars_: self.ab_var.set("(this template has no variants)")
        tk_=self._gmap.get(self.iv_tgt.get()); fk=self._gmap.get(self.iv_flt.get(),"(none)"); ok=self._gmap.get(self.iv_out.get(),"auto")
        try: rng=f"{float(self.ivS.get()):g} → {float(self.ivE.get()):g} V, {int(self.ivN.get())} points"
        except Exception: rng="(check the Sweep page)"
        self.ab_sw.config(text=f"Sweep (from the Sweep page): {tk_ or '?'} {rng}, observing {ok}. The terminal names "
                               f"must exist in both designs; an open (floating) terminal is taken from each design as "
                               f"captured.")
    def _ab_rename(self,slot):
        a=self.ab.get(slot); v=self.ab_name[slot].get().strip()
        if a is not None and v: a["name"]=v
    def _ab_capture(self,slot,name=None):
        try: snap=self._snapshot()
        except ValueError as e: messagebox.showerror("Capture design",str(e),parent=self._ab_top); return False
        js=json.loads(json.dumps(self._device_json()))
        nm=(name or self.ab_name[slot].get().strip() or f"{slot}: {self.tname}")
        fk=self._gmap.get(self.iv_flt.get(),"(none)")          # an open terminal is part of the design
        self.ab[slot]=dict(snap=snap,js=js,tname=self.tname,name=nm,when=time.strftime("%H:%M:%S"),
                           nodes=self._node_count() or 0,fkey=fk or "(none)")
        self.ab_name[slot].set(nm); self._ab_fill()
        self._log(f"A/B: design {slot} = '{nm}' ({self.tname})")
        return True
    def _ab_load(self,slot):
        a=self.ab.get(slot)
        if a is None or self.busy: return
        js=copy.deepcopy(a["js"])
        try: check_device_json(js); parts=self._device_parts(js)
        except Exception as e: messagebox.showerror("Load design",str(e),parent=self._ab_top); return
        self._apply_device_json(js,*parts,src=a["tname"],label=f"A/B design {slot}")
        self.sv.set(f"Design {slot} ('{a['name']}') is in the editor"); self._ab_fill()
    def _ab_variant(self,slot):
        if self.busy: return
        base=self.tname.split(" [")[0]; lab=self.ab_var.get()
        fn=dict(TEMPLATE_VARIANTS.get(base,[])).get(lab)
        if fn is None: return
        try: t=fn()
        except Exception: messagebox.showerror("Template variant",traceback.format_exc(),parent=self._ab_top); return
        keep=(self.iv_tgt.get(),self.iv_flt.get(),self.iv_out.get(),self.ivS.get(),self.ivE.get(),self.ivN.get())
        self._apply_template(f"{base} [{lab}]",t,base=base)
        # the variants share their terminals: keep the sweep set up on the Sweep
        # page (an open, floating terminal belongs to the variant itself)
        if keep[0] in self._gmap:
            self.iv_tgt.set(keep[0])
            self.iv_out.set(keep[2] if keep[2]=="auto" or keep[2] in self._gmap else "auto")
            self.ivS.set(keep[3]); self.ivE.set(keep[4]); self.ivN.set(keep[5])
        self._ab_capture(slot,name=lab)
    def _ab_run(self):
        if self.busy: return
        A,B=self.ab["A"],self.ab["B"]
        if A is None or B is None:
            messagebox.showinfo("A/B compare","Capture both designs first.",parent=self._ab_top); return
        try: Vs=float(self.ivS.get()); Ve=float(self.ivE.get()); Np=int(self.ivN.get()); bv=float(self.bv_thr.get())
        except Exception:
            messagebox.showerror("A/B compare","Start, end, points and BV knee (Sweep page) must be numbers.",parent=self._ab_top); return
        if not (1<=Np<=2000): messagebox.showerror("A/B compare","Points must be 1…2000.",parent=self._ab_top); return
        tkey=self._gmap.get(self.iv_tgt.get())
        okey=self._gmap.get(self.iv_out.get(),"auto")
        if not tkey: messagebox.showerror("A/B compare","Choose the swept terminal in the Sweep page.",parent=self._ab_top); return
        plan=[]
        for slot,a in (("A",A),("B",B)):
            cons=a["snap"][0]["cons"]; tgt=group_of(cons,tkey)
            fkey=a.get("fkey","(none)")
            flt=group_of(cons,fkey) if fkey!="(none)" else []
            if not tgt or (fkey!="(none)" and not flt):
                messagebox.showerror("A/B compare",f"Design {slot} ('{a['name']}') has no terminal "
                                     f"'{tkey if not tgt else fkey}'.",parent=self._ab_top); return
            if set(flt)&set(tgt):
                messagebox.showerror("A/B compare",f"Design {slot}: the open terminal cannot be the swept one.",
                                     parent=self._ab_top); return
            plan.append((slot,a,tgt,flt))
        keepf=bool(self.ab_keep.get()); refine=bool(self.iv_refine.get())
        job=Job("sweep",Np); job.nthreads=self._nthreads()
        self.sv.set(f"A/B compare: sweeping {tkey} {Vs:g} → {Ve:g} V on both designs…")
        self._log(f"A/B compare: '{A['name']}' vs '{B['name']}', {tkey} {Vs:g}→{Ve:g} V ({Np} pts)")
        def work(job):
            out=[]
            for slot,a,tgt,flt in plan:
                if job.stop: break
                t,solver,models,T,graded=a["snap"]; cons=t["cons"]
                job.tag=f"design {slot} · "; job.extra=0
                sig=device_signature(t,solver,models,T,graded)
                self._prepare(job,t,solver,models,T,graded,sig,False)
                vapp=[c.V for c in cons]
                R=run_sweep(cons,tgt,Vs,Ve,Np,flt,job,vapp=vapp,refine=refine,max_fail=2 if models&M_II else 0)
                self._c_ok=True
                Aa=np.array([api_conA(c) for c in range(len(cons))])
                s=None
                if keepf:
                    s=pull()
                    if s is not None:
                        s["dev"]=dict(regs=t["regs"],cons=cons,sheets=t.get("sheets",[]),L=(t["Lx"],t["Ly"],t["Lz"]),
                                      defects=t.get("defects") or [])
                        s["models"]=models
                out.append(dict(slot=slot,name=a["name"],tname=a["tname"],R=R,A=Aa,s=s,cons=cons,vapp=vapp,
                                models=models,flt=flt,fkey=a.get("fkey") if flt else None,T=T))
            return dict(out=out,stopped=job.stop,dt=time.time()-job.t0,tkey=tkey,okey=okey,bv=bv)
        self._start(job,work,self._ab_done)
    def _ab_done(self,r):
        outs=r["out"]
        if not outs: self.sv.set("A/B compare stopped"); return
        for p in self.pins: p["show"]=False             # the comparison on its own (older pins: Pins…)
        cols={"A":"#38bdf8","B":"#f472b6"}; msg=[]
        for o in outs:
            cons=o["cons"]
            d=dict(R=o["R"],A=o["A"],cons=cons,groups=con_groups(cons),tkey=r["tkey"],fkey=o["fkey"],okey=r["okey"],
                   bv=r["bv"],labels=[c.label for c in cons],bcs=[c.bc for c in cons],vapp=o["vapp"],
                   tname=o["tname"],models=o["models"],T=o["T"])
            self.pins.append(self._pin_record(d,self._unique_pin_name(o["name"]),s=o["s"],color=cols[o["slot"]]))
            n=len(o["R"]["V"]); msg.append(f"{o['slot']} {int(np.sum(o['R']['conv'])) if n else 0}/{n}")
        last=outs[-1]
        if last["s"] is not None:
            self.sol=last["s"]
            self._fill_results(last["s"],last["cons"],last["vapp"],last["flt"],None,
                               note=f"A/B design {last['slot']} '{last['name']}', last sweep point")
            self._fresh_cuts=True; self._new_solution_views()
        self.ivd=None
        state="STOPPED" if r["stopped"] else "done"
        self.sv.set(f"A/B compare {state}: {', '.join(msg)} points converged in {r['dt']:.0f} s - both curves are pinned")
        self._log(f"A/B compare {state}: {', '.join(msg)} converged, {r['dt']:.1f} s")
        self._plot_iv(); self._pins_fill(); self.nb.select(self.ti)

    # ─── RESULTS TABLE ─────────────────────────────────────────
    def _fill_results(self,s,cons=None,vapp=None,flt=None,Vx=None,note=""):
        for it in self.res_tree.get_children(): self.res_tree.delete(it)
        if s is None:
            self.res_title.config(text="No solution yet - press ▶ Run (F5)"); return
        cons=cons or self.cons; flt=flt or []
        nconv=s.get("conv",True)
        raw=s.get("Iraw") or []
        kir=""
        if raw:
            big=max([abs(x) for x in raw]+[1e-300]); fl=sum(s.get("Ifl") or [0.])
            kir=(f" · Kirchhoff check of the contact fluxes {abs(sum(raw))/big:.1e}" if big>10.*fl else
                 " · currents below the resolution floor")
        Ei,Ep=s.get("Eins") or (float("nan"),None)
        eox=(f" · max field in insulators {Ei*1e-8:.3g} MV/cm at ({Ep[0]:.0f}, {Ep[1]:.0f}, {Ep[2]:.0f}) nm"
             if Ei==Ei and Ep is not None and Ei>1e3 else "")
        self.res_title.config(text=f"{self.tname} - {'converged' if nconv else 'NOT converged'}"
                                   f"{' ('+note+')' if note else ''} · {_mesh_desc(s)}{kir}{eox}")
        for k,c in enumerate(cons):
            if k>=len(s["I"]): break
            I_=s["I"][k]; A_=s["A"][k]; fl=s["Ifl"][k]; Vs_=s["Vs"][k]
            J_=I_/A_*1e-4 if A_>0 else float("nan")
            va=vapp[k] if vapp else c.V
            if k in flt: va=float("nan")
            nt=[]
            tun = c.bc==2 and bool(s.get("models",0)&M_TUN)
            insul = c.bc==2 and not tun
            if insul: nt.append("insulated gate (no DC current)")
            elif tun: nt.append("gate tunnelling current")
            elif abs(I_)<fl: nt.append("below resolution")
            if k in flt: nt.append("floating: I = 0 solved")
            if c.bc!=2 and abs(Vs_-(va if va==va else Vs_))>1e-9: nt.append("bias not reached")
            self.res_tree.insert("","end",values=(f"{k}: {c.label}",c.net or "",Con.BCNAME[c.bc],
                "-" if va!=va else f"{va:.4g}",f"{Vs_:.5g}",
                "-" if insul else f"{I_:+.4e}","-" if insul or J_!=J_ else f"{J_:+.4e}",
                "-" if insul else f"{fl:.1e}",f"{A_*1e4:.3e}" if A_>0 else "-","; ".join(nt)))


    # ─── PLOT HELPERS ──────────────────────────────────────────
    def _debounce(self,attr_name,callback,delay_ms=120):
        prev=getattr(self,attr_name,None)
        if prev is not None:
            try: self.after_cancel(prev)
            except Exception: pass
        setattr(self,attr_name,self.after(delay_ms,lambda:(setattr(self,attr_name,None),callback())))

    def _redraw_all(self):
        self._ddev()
        if self.sol is not None:
            for f in (self._plot_band,self._plot_curr,self._plot_fi,self._upd_slice):
                try: f()
                except Exception: pass
        if self.ivd is not None:
            try: self._plot_iv()
            except Exception: pass

    @staticmethod
    def _box_faces(x0,x1,y0,y1,z0,z1):
        """6 quads of a box in plot coordinates (x, z, -y)."""
        P=lambda x,y,z:(x,z,-y)
        return [[P(x0,y0,z0),P(x1,y0,z0),P(x1,y1,z0),P(x0,y1,z0)],
                [P(x0,y0,z1),P(x1,y0,z1),P(x1,y1,z1),P(x0,y1,z1)],
                [P(x0,y0,z0),P(x0,y1,z0),P(x0,y1,z1),P(x0,y0,z1)],
                [P(x1,y0,z0),P(x1,y1,z0),P(x1,y1,z1),P(x1,y0,z1)],
                [P(x0,y0,z0),P(x1,y0,z0),P(x1,y0,z1),P(x0,y0,z1)],
                [P(x0,y1,z0),P(x1,y1,z0),P(x1,y1,z1),P(x0,y1,z1)]]
    @staticmethod
    def _aspect3(a3,Lx,Ly,Lz):
        m=max(Lx,Ly,Lz)
        try: a3.set_box_aspect((max(Lx,0.18*m),max(Lz,0.18*m),max(Ly,0.18*m)))
        except Exception: pass

    _CC=[C["yellow"],C["green"],"#ff5c7a",C["orange"],C["purple"],"#06b6d4","#f0abfc","#a3e635","#fb7185","#38bdf8"]
    @staticmethod
    def _reg_color(r):
        if r.mat in INSULATORS: return "#9aa7b8",0.25
        fc=MCOLS.get(r.mat,("#38bdf8","#f87171"))[0 if r.dtype=="n" else 1]
        al=float(np.clip(0.30+0.08*np.log10(max(r.doping,1e10)/1e14),0.22,0.85))
        return fc,al

    # ─── STRUCTURE ─────────────────────────────────────────────
    def _ddev(self):
        fig=self.fd; fig.clear()
        try: Lx,Ly,Lz=float(self.Lx.get()),float(self.Ly.get()),float(self.Lz.get())
        except Exception: self.cvd.draw_idle(); return
        L={"x":Lx,"y":Ly,"z":Lz}; L3=(Lx,Ly,Lz)
        plane=self.sec_plane.get(); pos=float(self.sec_pos.get())
        H,Vv,N={"XY":("x","y","z"),"YZ":("z","y","x"),"XZ":("x","z","y")}[plane]
        vis=self._vis("td")
        if not vis: self._sec_axes=None; self._no_panels(fig,self.cvd); return
        W={"3d":1.0 if "sec" in vis else 2.2,"sec":1.55 if "3d" in vis else 2.6,"leg":0.62}
        ax=row_axes(fig,[(k,W[k],"3d" if k=="3d" else None) for k in vis],
                    wspace=0.08 if "3d" in vis else 0.05)
        a3=ax.get("3d"); aLg=ax.get("leg")
        # section hidden: draw it on an axes of a figure that is never shown (the
        # legend still lists what the plane cuts)
        a2=ax.get("sec") or Figure().add_subplot()
        if aLg is not None: aLg.axis("off")
        a2.set_facecolor(C["bg"])
        hide=self.lay_hide if self.lay_sec.get() else set()          # the Layers… choices
        ext=lambda r,ax:{"x":(r.x0,r.x1),"y":(r.y0,r.y1),"z":(r.z0,r.z1)}[ax]
        tol=1e-9*max(Lx,Ly,Lz); lab_pts=[]
        for r in self.regs:
            n0,n1=ext(r,N)
            if not (n0-tol<=pos<=n1+tol) or id(r) in hide: continue
            fc,al=self._reg_color(r)
            if self.lay_sec.get() and id(r) in self.lay_alpha: al=self.lay_alpha[id(r)]
            box={a:ext(r,a) for a in "xyz"}
            polys=_section_polys(r.shape,box,H,Vv,N,pos) if r.shape is not None else None
            if polys is None:
                h0,h1=ext(r,H); v0,v1=ext(r,Vv)
                a2.add_patch(plt.Rectangle((h0,v0),h1-h0,v1-v0,facecolor=fc,edgecolor=C["border"],alpha=al,lw=0.6,zorder=1))
                if (h1-h0)>0.12*L[H] and (v1-v0)>0.07*L[Vv]:
                    lab_pts.append((r,(h0+h1)/2,(v0+v1)/2))
            else:
                for pg in polys:
                    a2.add_patch(_poly_patch(pg,facecolor=fc,edgecolor=C["border"],alpha=al,lw=0.6,zorder=1))
                if polys:
                    pg=max(polys,key=lambda q:np.ptp(q[0][:,0])*np.ptp(q[0][:,1]))[0]
                    if np.ptp(pg[:,0])>0.12*L[H] and np.ptp(pg[:,1])>0.07*L[Vv]:
                        lab_pts.append((r,float(pg[:,0].mean()),float(pg[:,1].mean())))
        # a region label is drawn only where no later region covers it
        for k,(r,hc,vc) in enumerate(lab_pts):
            P={H:np.array([hc]),Vv:np.array([vc]),N:np.array([pos])}
            if SM.region_index(self.regs,P["x"],P["y"],P["z"],L3)[0]!=self.regs.index(r): continue
            a2.text(hc,vc,r.label,ha="center",va="center",fontsize=6.5,color="#eef5ff",zorder=6,clip_on=True)
        from matplotlib.lines import Line2D
        hand=[]; hidden=0
        for k,c in enumerate(self.cons):
            e=con_extent(c,Lx,Ly,Lz); col=self._CC[k%len(self._CC)]
            n0,n1=e[N]
            if not (n0-tol<=pos<=n1+tol) or id(c) in hide: hidden+=1; continue
            h0,h1=e[H]; v0,v1=e[Vv]
            if c.face==6 and getattr(c,"shape",None) is not None:
                for pg in _section_polys(c.shape,e,H,Vv,N,pos) or []:
                    a2.add_patch(_poly_patch(pg,facecolor=col,edgecolor=col,alpha=0.55,hatch="///",lw=1.,zorder=3))
            elif c.face==6:
                a2.add_patch(plt.Rectangle((h0,v0),h1-h0,v1-v0,facecolor=col,edgecolor=col,alpha=0.55,hatch="///",lw=1.,zorder=3))
            elif abs(h1-h0)<tol or abs(v1-v0)<tol:
                a2.plot([h0,h1],[v0,v1],color=col,lw=5,solid_capstyle="butt",zorder=4)
            else:
                a2.add_patch(plt.Rectangle((h0,v0),h1-h0,v1-v0,facecolor="none",edgecolor=col,lw=1.6,ls="--",zorder=4))
            bc={0:"ohmic",1:"Schottky",2:"gate"}[c.bc]
            if getattr(c,"metal",""): bc=f"{c.metal}, {bc}"
            hand.append(Line2D([0],[0],color=col,lw=4,label=f"{k}: {c.label} ({bc}, {c.V:g} V)"+(f" [{c.net}]" if c.net else "")))
        for sh in self.sheets:
            oth={"x":("y","z"),"y":("x","z"),"z":("x","y")}[sh.axis]
            rg={sh.axis:(sh.pos,sh.pos),oth[0]:(sh.a0,sh.a1),oth[1]:(sh.b0,sh.b1)}
            if N!=sh.axis and rg[N][0]-tol<=pos<=rg[N][1]+tol:
                a2.plot(rg[H],rg[Vv],color="#f0abfc",lw=2,ls="--",zorder=5)
                hand.append(Line2D([0],[0],color="#f0abfc",lw=2,ls="--",label=f"σ {sh.sigma:+.1e} q/cm²"))
        if self.implants:
            self._draw_implants_2d(a2,H,Vv,N,pos,L3,tol,hand)
        if self.defects and (self.lay_def.get() or not self.lay_sec.get()):
            self._draw_defects_2d(a2,self.defects,H,Vv,N,pos,L3)
            hand.extend(self._defect_legend(self.defects))
        m=self._mesh(); pm=self._prism() if self.mesh_type.get()=="tri" else None
        if self.sec_mesh.get() and pm is not None:
            self._draw_prism_mesh(a2,pm,H,Vv,N,pos,L)
        elif m is not None and self.sec_mesh.get():
            mm={"x":m[0],"y":m[1],"z":m[2]}
            a2.vlines(mm[H],0,L[Vv],colors=C["sub"],lw=0.25,alpha=0.45,zorder=2)
            a2.hlines(mm[Vv],0,L[H],colors=C["sub"],lw=0.25,alpha=0.45,zorder=2)
        a2.set_xlim(-0.03*L[H],1.03*L[H])
        if Vv=="y": a2.set_ylim(1.03*Ly,-0.03*Ly)
        else: a2.set_ylim(-0.03*L[Vv],1.03*L[Vv])
        if 1/3<=L[H]/max(L[Vv],1e-12)<=3: a2.set_aspect("equal",adjustable="box")   # true shapes
        lab={"x":"x (nm)","y":"depth y (nm)","z":"z (nm)"}
        a2.set_xlabel(lab[H],fontsize=8,color=C["sub"]); a2.set_ylabel(lab[Vv],fontsize=8,color=C["sub"])
        a2.tick_params(labelsize=7,colors=C["sub"])
        if pm is not None: nn=f" · prism mesh {pm.N2:,}×{pm.NL} (axis {'XYZ'[pm.ax]})"
        else: nn=f" · mesh {len(m[0])}×{len(m[1])}×{len(m[2])}" if m is not None else ""
        a2.set_title(f"{plane} section at {N} = {pos:.1f} nm{nn}",fontsize=9,fontweight="bold",color=C["text"])
        if hand and aLg is not None:
            if hidden:
                k=next((i for i,h in enumerate(hand) if h.get_label().startswith("Defects (")),len(hand))
                hand.insert(k,Line2D([0],[0],color="none",label=f"(+{hidden} contact(s) off this plane or hidden)"))
            aLg.legend(handles=hand,loc="upper left",fontsize=7,borderaxespad=0.,framealpha=0.9,
                       title="Contacts & defects" if self.defects else "Contacts",title_fontsize=8)
        self._sec_axes=(a2,H,Vv,N,pos) if "sec" in vis else None
        self._hover_txt=a2.text(0.01,0.01,"",transform=a2.transAxes,fontsize=7,color=C["yellow"],
                                va="bottom",ha="left",zorder=10,
                                bbox=dict(boxstyle="round,pad=0.25",facecolor=C["panel"],edgecolor=C["border"],alpha=0.85))
        self._hover_txt.set_visible(False)
        if not getattr(self,"_hover_cid",None):
            self._hover_cid=self.cvd.mpl_connect("motion_notify_event",self._struct_hover)
        if a3 is not None:
            a3.set_facecolor(C["bg"])
            self._draw_struct3(a3,self.regs,self.cons,L3)
            if self.lay_def.get(): self._draw_defects_3d(a3,self.defects,L3)
            for im in self.implants:                      # mask windows of the doping profiles
                q,ia,ib=im.axes(); (a0,a1),(b0,b1)=im.window(L3); fp=0. if im.face[1]=="0" else L3[q]
                pts=[]
                for u,v in ((a0,b0),(a1,b0),(a1,b1),(a0,b1),(a0,b0)):
                    P=[0.,0.,0.]; P[q]=fp; P[ia]=u; P[ib]=v; pts.append((P[0],P[2],-P[1]))
                X_,Y_,Z_=zip(*pts)
                a3.plot(X_,Y_,Z_,color="#38bdf8" if im.dtype=="n" else "#facc15",lw=1.6,ls="--",zorder=6)
            q={"z":[(0,0,pos),(Lx,0,pos),(Lx,Ly,pos),(0,Ly,pos)],
               "x":[(pos,0,0),(pos,Ly,0),(pos,Ly,Lz),(pos,0,Lz)],
               "y":[(0,pos,0),(Lx,pos,0),(Lx,pos,Lz),(0,pos,Lz)]}[N]
            a3.add_collection3d(Poly3DCollection([[(x,z,-y) for x,y,z in q]],alpha=0.12,facecolor="#ffffff",
                                                 edgecolor=C["yellow"],linewidth=0.8))
            a3.set_xlim(0,Lx); a3.set_ylim(0,Lz); a3.set_zlim(-Ly,0); self._aspect3(a3,Lx,Ly,Lz)
            sax3(a3,"x (nm)","z (nm)","depth y (nm)","3-D view")
            _depth_axis(a3)
        try: fig.tight_layout(pad=0.6)
        except Exception: pass
        self.cvd.draw_idle()

    # ─── LAYERS (show / hide parts of the Structure view) ───────
    def _lay_part(self,kind,k,obj=None):
        """(hidden, own opacity or None) of region / contact k as the Layers
        window set it.  obj: a solution's copy of the part - matched to the
        editor's part by position and label."""
        lst=self.regs if kind=="r" else self.cons
        if k>=len(lst) or (obj is not None and lst[k].label!=obj.label): return False,None
        o=lst[k]
        return id(o) in self.lay_hide,self.lay_alpha.get(id(o))
    def _reg_alpha(self,r):
        """A region's opacity in 3-D without its own setting (the global slider)."""
        ra=max(0.,min(1.,float(self.lay_ra.get()))); al=self._reg_color(r)[1]
        return min(al,ra) if ra<=0.35 else ra*min(1.,al/0.35)
    def _con_alpha(self,c):
        ca=max(0.,min(1.,float(self.lay_ca.get())))
        return 0.45*ca/0.85 if (c.face==6 and getattr(c,"shape",None) is not None) else ca
    def _draw_implants_2d(self,a2,H,Vv,N,pos,L3,tol,hand):
        """The doping profiles in a section: the junctions they make (net
        doping = 0 with the regions) and their mask windows on the face."""
        from matplotlib.lines import Line2D
        ih,iv,inn="xyz".index(H),"xyz".index(Vv),"xyz".index(N)
        hs=np.linspace(0.,L3[ih],181); vs=np.linspace(0.,L3[iv],181)
        HH,VV=np.meshgrid(hs,vs)
        P=np.zeros((HH.size,3)); P[:,ih]=HH.ravel(); P[:,iv]=VV.ravel(); P[:,inn]=pos
        n0,semi=_region_net(self.regs,P); nd,na=implant_conc(self.implants,P,L3)
        net=np.where(semi,n0+nd-na,np.nan).reshape(HH.shape)
        if np.isfinite(net).any() and np.nanmax(net)>0. and np.nanmin(net)<0.:
            a2.contour(HH,VV,net,levels=[0.],colors="#facc15",linewidths=1.3,linestyles="--",zorder=5)
            hand.append(Line2D([0],[0],color="#facc15",lw=1.3,ls="--",label="junctions (regions + doping profiles)"))
        shown=False
        for im in self.implants:
            q,ia,ib=im.axes(); (a0,a1),(b0,b1)=im.window(L3); fq="xyz"[q]
            fp=0. if im.face[1]=="0" else L3[q]
            rg={fq:(fp,fp),"xyz"[ia]:(a0,a1),"xyz"[ib]:(b0,b1)}
            if N!=fq and rg[N][0]-tol<=pos<=rg[N][1]+tol:
                a2.plot(rg[H],rg[Vv],color="#38bdf8" if im.dtype=="n" else "#facc15",lw=3,ls=":",zorder=6)
                shown=True
        if shown:
            hand.append(Line2D([0],[0],color="#38bdf8",lw=3,ls=":",label="mask window: n profile"))
            hand.append(Line2D([0],[0],color="#facc15",lw=3,ls=":",label="mask window: p profile"))
    def _draw_struct3(self,a3,regs,cons,L3,overlay=None,editor=True):
        """Regions and contacts in a 3-D axes (plot coordinates x, z, -y) as the
        Layers window shows them: hidden parts left out, each part's own
        opacity or the global sliders.  overlay: an opacity for every part
        without its own (the structure under the Current tab's arrows)."""
        Lx,Ly,Lz=L3
        ext=lambda r,ax:{"x":(r.x0,r.x1),"y":(r.y0,r.y1),"z":(r.z0,r.z1)}[ax]
        for k,r in enumerate(regs):
            hid,own=self._lay_part("r",k,None if editor else r)
            if hid or (r.mat in INSULATORS and not self.lay_ins3d.get()): continue
            fc,_=self._reg_color(r)
            a=own if own is not None else (overlay if overlay is not None else self._reg_alpha(r))
            a=max(0.,min(1.,a))
            faces=(_prism_faces(r.shape,{q:ext(r,q) for q in "xyz"}) if r.shape is not None
                   else self._box_faces(r.x0,r.x1,r.y0,r.y1,r.z0,r.z1))
            a3.add_collection3d(Poly3DCollection(faces,alpha=a,facecolor=fc,edgecolor=C["border"],
                                                 linewidth=0.25 if a>0.02 else 0.4))
        for k,c in enumerate(cons):
            hid,own=self._lay_part("c",k,None if editor else c)
            if hid: continue
            e=con_extent(c,Lx,Ly,Lz); col=self._CC[k%len(self._CC)]
            if c.face==6 and getattr(c,"shape",None) is not None: faces=_prism_faces(c.shape,e,caps=not c.shape.hole)
            else: faces=self._box_faces(e["x"][0],e["x"][1],e["y"][0],e["y"][1],e["z"][0],e["z"][1])
            a=own if own is not None else (min(1.,1.6*overlay) if overlay is not None else self._con_alpha(c))
            a=max(0.,min(1.,a))
            a3.add_collection3d(Poly3DCollection(faces,alpha=a,facecolor=col,edgecolor=col,linewidth=0.4 if a>0.02 else 0.8))
    def _layers_win(self):
        top=self._lay_top
        if top is not None and top.winfo_exists():
            top.deiconify(); top.lift(); self._lay_fill(); return
        top=tk.Toplevel(self); top.title("Layers - Structure and Current views"); top.configure(bg=C["panel"])
        top.transient(self); self._lay_top=top
        try: top.geometry(f"+{self.winfo_rootx()+80}+{self.winfo_rooty()+90}")
        except Exception: pass
        tk.Label(top,text="Click 'Shown' to hide or show a part. Select parts (Ctrl / Shift for several) to give them "
                          "their own opacity.",bg=C["panel"],fg=C["sub"],font=self.F["small"],anchor="w",justify="left",
                 wraplength=640).pack(fill=tk.X,padx=10,pady=(8,2))
        lf=tk.Frame(top,bg=C["panel"]); lf.pack(fill=tk.BOTH,expand=True,padx=8,pady=2)
        cols=(("show",54,"Shown"),("part",210,"Part"),("kind",80,"Kind"),("opac",70,"Opacity"),("info",230,"Details"))
        tv=ttk.Treeview(lf,columns=[c for c,_,_ in cols],show="headings",height=14,selectmode="extended")
        for c,w,t in cols:
            tv.heading(c,text=t); tv.column(c,width=w,anchor="center" if c in ("show","opac") else "w",
                                            stretch=c in ("part","info"))
        vs=ttk.Scrollbar(lf,orient="vertical",command=tv.yview); tv.configure(yscrollcommand=vs.set)
        tv.pack(side=tk.LEFT,fill=tk.BOTH,expand=True); vs.pack(side=tk.LEFT,fill=tk.Y)
        tv.bind("<ButtonRelease-1>",self._lay_click); tv.bind("<space>",self._lay_click)
        tv.bind("<<TreeviewSelect>>",self._lay_selected)
        self._lay_tv=tv
        sf=tk.Frame(top,bg=C["panel"]); sf.pack(fill=tk.X,padx=10,pady=(4,2)); sf.columnconfigure(1,weight=1)
        tk.Label(sf,text="Opacity of the selected parts",bg=C["panel"],fg=C["accent"],font=self.F["ui"]
                 ).grid(row=0,column=0,sticky="w",padx=(0,8))
        self._lay_sc=ttk.Scale(sf,from_=0.,to=1.,orient=tk.HORIZONTAL,variable=self.lay_sa,command=self._lay_sel_alpha)
        self._lay_sc.grid(row=0,column=1,sticky="ew")
        self._lay_sv=tk.Label(sf,text="",width=5,bg=C["panel"],fg=C["text"],font=self.F["ui"]); self._lay_sv.grid(row=0,column=2,padx=4)
        b=self._btn(sf,"Auto",self._lay_sel_auto,bg=C["border"]); b.grid(row=0,column=3,padx=2)
        Tip(b,"The selected parts follow the region and contact sliders again.",self.F["small"])
        bf=tk.Frame(top,bg=C["panel"]); bf.pack(fill=tk.X,padx=8,pady=4)
        for txt,fn in (("All visible",lambda:self._lay_set("all")),
                       ("Semiconductors only",lambda:self._lay_set("semi")),
                       ("Hide contacts",lambda:self._lay_set("nocon")),
                       ("See-through contacts",lambda:self._lay_set("glass"))):
            self._btn(bf,txt,fn,bg=C["border"]).pack(side=tk.LEFT,padx=3)
        of=tk.Frame(top,bg=C["panel"]); of.pack(fill=tk.X,padx=10,pady=(2,4)); of.columnconfigure(1,weight=1)
        redraw=lambda *_:self._debounce("_lay_after_id",self._lay_redraw,150)
        for r,(txt,var) in enumerate((("Region opacity (all)",self.lay_ra),("Contact opacity (all)",self.lay_ca))):
            tk.Label(of,text=txt,bg=C["panel"],fg=C["text"],font=self.F["ui"]).grid(row=r,column=0,sticky="w",padx=(0,8))
            ttk.Scale(of,from_=0.,to=1.,orient=tk.HORIZONTAL,variable=var,command=lambda *_:(redraw(),self._lay_fill_later())
                      ).grid(row=r,column=1,sticky="ew",pady=1)
        cf=tk.Frame(top,bg=C["panel"]); cf.pack(fill=tk.X,padx=6,pady=(0,8))
        self._check(cf,"Insulators in 3-D",self.lay_ins3d,self._lay_redraw)
        self._check(cf,"Defects",self.lay_def,self._lay_redraw)
        self._check(cf,"Apply to the cross-section too",self.lay_sec,self._lay_redraw)
        self._lay_fill()
    def _lay_redraw(self):
        """Redraw the views the Layers choices act on."""
        self._ddev()
        if self.sol is not None and (self.cur_st3.get() or self.cur_bg.get()!="|J|"
                                     or (self.sol.get("dev") or {}).get("defects")): self._upd_curr_plot()
    def _lay_fill_later(self):
        self._debounce("_lay_fill_id",self._lay_fill,250)
    def _lay_fill(self):
        top=self._lay_top
        if top is None or not top.winfo_exists(): return
        tv=self._lay_tv; sel=tv.selection()
        for it in tv.get_children(): tv.delete(it)
        for k,r in enumerate(self.regs):
            fc,_=self._reg_color(r); tag="c"+fc.lstrip("#"); tv.tag_configure(tag,foreground=fc)
            ins=r.mat in INSULATORS
            info=r.mat+("" if ins else f" {r.dtype} {r.doping:.1e} cm⁻³")
            hid=id(r) in self.lay_hide or (ins and not self.lay_ins3d.get())
            a=self.lay_alpha.get(id(r)); op=f"{a:.2f}" if a is not None else f"auto {self._reg_alpha(r):.2f}"
            tv.insert("","end",iid=f"r{k}",values=("–" if hid else "✓",r.label,"insulator" if ins else "region",op,info),
                      tags=(tag,))
        for k,c in enumerate(self.cons):
            col=self._CC[k%len(self._CC)]; tag="c"+col.lstrip("#"); tv.tag_configure(tag,foreground=col)
            bc={0:"ohmic",1:"Schottky",2:"gate"}[c.bc]
            a=self.lay_alpha.get(id(c)); op=f"{a:.2f}" if a is not None else f"auto {self._con_alpha(c):.2f}"
            tv.insert("","end",iid=f"c{k}",values=("–" if id(c) in self.lay_hide else "✓",c.label,"contact",op,
                                                   f"{Con.FNAME[c.face]}, {bc}, {c.V:g} V"+(f" [{c.net}]" if c.net else "")),
                      tags=(tag,))
        if self.defects:
            tv.insert("","end",iid="d",values=("✓" if self.lay_def.get() else "–",f"{len(self.defects)} defect(s)","defects",
                                               "","the Defects page"))
        keep=[i for i in sel if tv.exists(i)]
        if keep: tv.selection_set(keep)
    def _lay_obj(self,it):
        if not it or it=="d": return None
        k=int(it[1:]); lst=self.regs if it[0]=="r" else self.cons
        return lst[k] if k<len(lst) else None
    def _lay_click(self,e=None):
        tv=self._lay_tv
        if e is not None and e.type!=tk.EventType.KeyPress:
            if tv.identify_column(e.x)!="#1": return            # elsewhere: just select
            items=[tv.identify_row(e.y)]
        else: items=list(tv.selection())
        changed=False
        for it in items:
            if not it: continue
            if it=="d": self.lay_def.set(not self.lay_def.get()); changed=True; continue
            o=self._lay_obj(it)
            if o is None: continue
            if it[0]=="r" and o.mat in INSULATORS and not self.lay_ins3d.get():
                self.lay_ins3d.set(True); self.lay_hide.discard(id(o))
            elif id(o) in self.lay_hide: self.lay_hide.discard(id(o))
            else: self.lay_hide.add(id(o))
            changed=True
        if changed: self._lay_fill(); self._lay_redraw()
    def _lay_selected(self,_=None):
        """Show the opacity of the first selected part on the slider."""
        objs=[self._lay_obj(i) for i in self._lay_tv.selection()]; objs=[o for o in objs if o is not None]
        if not objs: self._lay_sv.config(text=""); return
        o=objs[0]; a=self.lay_alpha.get(id(o))
        if a is None: a=self._reg_alpha(o) if isinstance(o,Reg) else self._con_alpha(o)
        self.lay_sa.set(round(a,2)); self._lay_sv.config(text=f"{a:.2f}")
    def _lay_sel_alpha(self,*_):
        objs=[self._lay_obj(i) for i in self._lay_tv.selection()]; objs=[o for o in objs if o is not None]
        if not objs: return
        a=max(0.,min(1.,float(self.lay_sa.get())))
        for o in objs: self.lay_alpha[id(o)]=a
        self._lay_sv.config(text=f"{a:.2f}")
        self._lay_fill_later(); self._debounce("_lay_after_id",self._lay_redraw,150)
    def _lay_sel_auto(self):
        for i in self._lay_tv.selection():
            o=self._lay_obj(i)
            if o is not None: self.lay_alpha.pop(id(o),None)
        self._lay_fill(); self._lay_selected(); self._lay_redraw()
    def _lay_set(self,what):
        if what=="all":
            self.lay_hide.clear(); self.lay_alpha.clear(); self.lay_def.set(True)
            self.lay_ca.set(0.85); self.lay_ra.set(0.35)
        elif what=="semi":
            self.lay_hide={id(o) for o in self.cons}|{id(r) for r in self.regs if r.mat in INSULATORS}
            self.lay_ins3d.set(False); self.lay_def.set(False)
        elif what=="nocon":
            self.lay_hide|={id(o) for o in self.cons}
        elif what=="glass":
            self.lay_hide-={id(o) for o in self.cons}; self.lay_ca.set(0.15)
            for o in self.cons: self.lay_alpha.pop(id(o),None)
        self._lay_fill(); self._lay_redraw()
    def _lay_prune(self):
        """Forget hidden parts and opacities of parts that no longer exist."""
        live={id(o) for o in self.regs}|{id(o) for o in self.cons}
        self.lay_hide&=live
        self.lay_alpha={k:v for k,v in self.lay_alpha.items() if k in live}
        self._lay_fill()

    def _draw_prism_mesh(self,a2,pm,H,Vv,N,pos,L):
        """Mesh overlay of a triangular-prism mesh in a section plane: the
        triangulation itself when the plane is a cross-section, else the
        layer planes and the triangle edges cut by the plane."""
        un,vn,an="xyz"[pm.iu],"xyz"[pm.iv],"xyz"[pm.ax]
        if N==an:
            hu=pm.P2[:,0] if H==un else pm.P2[:,1]; vv=pm.P2[:,1] if Vv==vn else pm.P2[:,0]
            a2.triplot(mtri.Triangulation(hu,vv,pm.T),color="#9fb3c8",lw=0.3,alpha=0.45,zorder=4.5)
            return
        # plane containing the prism axis: w = the other in-plane coordinate
        ci=0 if N==un else 1; wi=1-ci
        E=pm.tri.edges; p0=pm.P2[E[:,0]]; p1=pm.P2[E[:,1]]
        c0,c1=p0[:,ci]-pos,p1[:,ci]-pos
        cut=(c0*c1<=0)&(c0!=c1)
        t=c0[cut]/(c0[cut]-c1[cut]); w=p0[cut,wi]+t*(p1[cut,wi]-p0[cut,wi])
        on=np.abs(pm.P2[:,ci]-pos)<1e-9
        w=np.unique(np.round(np.concatenate([w,pm.P2[on,wi]]),9))
        kw=dict(colors="#9fb3c8",lw=0.3,alpha=0.4,zorder=4.5)
        if H==an:
            a2.vlines(pm.A,0,L[Vv],**kw); a2.hlines(w,0,L[H],**kw)
        else:
            a2.hlines(pm.A,0,L[H],**kw); a2.vlines(w,0,L[Vv],**kw)

    def _struct_hover(self,ev):
        sa=getattr(self,"_sec_axes",None); ht=getattr(self,"_hover_txt",None)
        if sa is None or ht is None: return
        a2,H,Vv,N,pos=sa
        if ev.inaxes is not a2 or ev.xdata is None:
            if ht.get_visible(): ht.set_visible(False); self.cvd.draw_idle()
            return
        P={H:ev.xdata,Vv:ev.ydata,N:pos}
        L=(float(self.Lx.get()),float(self.Ly.get()),float(self.Lz.get()))
        k=int(SM.region_index(self.regs,np.array([P["x"]]),np.array([P["y"]]),np.array([P["z"]]),L)[0])
        hit=self.regs[k] if k>=0 else None
        s=f"x {P['x']:.1f}  y {P['y']:.1f}  z {P['z']:.1f} nm"
        if hit is not None:
            s+=f"   {hit.label}: {hit.mat}"+("" if hit.mat in INSULATORS else f" {hit.dtype} {hit.doping:.2e} cm⁻³")
        hd=self._defect_at(P,H,Vv,N,pos,L) if self.defects else None
        if hd is not None: s+=f"   ◆ {hd.label}: {hd.strength_text()}"
        ht.set_text(s); ht.set_visible(True); self.cvd.draw_idle()

    # ─── LINE CUTS ─────────────────────────────────────────────
    def _line_cut_at(self,arr,axis,p1,p2):
        s=self.sol; Nz,Ny,Nx=arr.shape
        if axis=="X":
            j=max(0,min(int(p1),Ny-1)); l=max(0,min(int(p2),Nz-1))
            return s["x"],arr[l,j,:],("y",s["y"][j]),("z",s["z"][l])
        if axis=="Y":
            i=max(0,min(int(p1),Nx-1)); l=max(0,min(int(p2),Nz-1))
            return s["y"],arr[l,:,i],("x",s["x"][i]),("z",s["z"][l])
        i=max(0,min(int(p1),Nx-1)); j=max(0,min(int(p2),Ny-1))
        return s["z"],arr[:,j,i],("x",s["x"][i]),("y",s["y"][j])

    def _setup_cut_sliders(self,axis_var,p1_var,p2_var,scale1,scale2,lbl1,lbl2,keep=False):
        s=self.sol; Nx,Ny,Nz=s["Nx"],s["Ny"],s["Nz"]
        ax=axis_var.get()
        s1,s2={"X":(Ny,Nz),"Y":(Nx,Nz),"Z":(Nx,Ny)}[ax]
        scale1.configure(to=max(0,s1-1)); scale2.configure(to=max(0,s2-1))
        if not (keep and 0<=p1_var.get()<s1): p1_var.set(self._default_cut(ax,1,s1))
        if not (keep and 0<=p2_var.get()<s2): p2_var.set(self._default_cut(ax,2,s2))
    def _default_cut(self,ax,which,n):
        """Initial transverse cut index: through the channel/junction region
        where it matters - just under the top surface for lateral devices."""
        s=self.sol
        other={"X":("y","z"),"Y":("x","z"),"Z":("x","y")}[ax][which-1]
        c=s[other]
        if other=="y":                    # horizontal cut: 2 nm below the top semiconductor surface
            semi=s["semi"]; rows=semi[semi.shape[0]//2,:,:].any(axis=1)
            js=np.where(rows)[0]
            if len(js):
                y0=c[js[0]]; return int(np.argmin(np.abs(c-(y0+2.))))
        return n//2
    def _upd_band_axis(self,keep=False):
        if not self.sol: return
        self._setup_cut_sliders(self.bd_axis,self.bd_p1,self.bd_p2,self.bd_scale1,self.bd_scale2,
                                self.bd_lbl1,self.bd_lbl2,keep)
        self._plot_band()
    def _upd_curr_axis(self,keep=False):
        if not self.sol: return
        self._setup_cut_sliders(self.cur_axis,self.cur_p1,self.cur_p2,self.cur_scale1,self.cur_scale2,
                                self.cur_lbl1,self.cur_lbl2,keep)
        self._plot_curr()
    def _upd_fi_axis(self,keep=False):
        if not self.sol: return
        self._setup_cut_sliders(self.fi_axis,self.fi_p1,self.fi_p2,self.fi_scale1,self.fi_scale2,
                                self.fi_lbl1,self.fi_lbl2,keep)
        self._plot_fi()
    def _upd_band_plot(self):
        if self.sol: self._plot_band()
    def _upd_curr_plot(self):
        if self.sol: self._plot_curr()
    def _upd_fi_plot(self):
        if self.sol: self._plot_fi()

    # ─── REGION OVERLAY ────────────────────────────────────────
    def _redraw_solution(self):
        if self.sol is None: return
        for f in (self._plot_band,self._plot_curr,self._plot_fi,self._upd_slice):
            try: f()
            except Exception: traceback.print_exc()
    def _owner(self,s):
        """Index of the region that owns every node of solution s (the last
        region containing it, half-open rule exactly as in setup_device);
        -1 where no region reaches.  Cached on the solution."""
        if s is None: return None
        if "owner" in s: return s["owner"]
        dev=s.get("dev")
        if dev: own=owner_grid(dev["regs"],s["x"]*1e-9,s["y"]*1e-9,s["z"]*1e-9)
        else: own=np.full((s["Nz"],s["Ny"],s["Nx"]),-1,dtype=np.int32)
        s["owner"]=own
        return own
    @staticmethod
    def _txt_px(ax,label,fs):
        """Approximate size (px) of a label at fontsize fs on this figure."""
        k=ax.figure.dpi/72.
        return 0.56*fs*k*len(label)+4., 1.25*fs*k
    def _ov_line(self,ax,coord,own,regs):
        """Shade and label the regions a line cut passes through; thin lines
        mark every region boundary (junctions, heterointerfaces, oxides).
        A label is drawn only where it fits (two staggered rows)."""
        if not self.show_regions.get() or own is None or len(coord)<2 or not regs: return
        coord=np.asarray(coord,float); n=len(coord)
        mids=np.concatenate(([coord[0]],0.5*(coord[1:]+coord[:-1]),[coord[-1]]))
        x0,x1=ax.get_xlim(); wpx=max(ax.bbox.width,1.); ppd=wpx/((x1-x0) or 1.)
        tr=ax.get_xaxis_transform(); k=0; last=[-1e30,-1e30]; row=0; used=0
        lo,hi=min(x0,x1),max(x0,x1)
        while k<n:
            j=k
            while j+1<n and own[j+1]==own[k]: j+=1
            idx=int(own[k])
            if 0<=idx<len(regs):
                r=regs[idx]; fc,_=self._reg_color(r); a,b=mids[k],mids[j+1]
                ax.axvspan(a,b,color=fc,alpha=0.12,lw=0,zorder=0)
                if k>0: ax.axvline(a,color=fc,lw=0.7,alpha=0.55,zorder=0.5)
                lab=r.label; tw,_=self._txt_px(ax,lab,6.)
                xc=min(max(0.5*(a+b),lo),hi)
                cpx=(xc-x0)*ppd; room=abs(b-a)*ppd
                if self.show_labels.get() and room>=0.5*tw:   # fits (may overhang its span a little)
                    # a strip ABOVE the plot area (under the title): never on top of curves or legends
                    for rr in (row,1-row):             # first free row (no overlap with its last label)
                        if cpx-0.5*tw>last[rr]+4:
                            # rows a fixed number of points above the axes: the title pad below matches
                            ax.annotate(lab,xy=(xc,1.0),xycoords=tr,xytext=(0,3+10*rr),textcoords="offset points",
                                        ha="center",va="bottom",fontsize=6,color=fc,annotation_clip=False,zorder=6,
                                        bbox=dict(boxstyle="round,pad=0.12",facecolor="#05090f",alpha=0.8,edgecolor="none"))
                            last[rr]=cpx+0.5*tw; row=1-rr; used=max(used,rr+1); break
            k=j+1
        if used:                                       # lift the title above the label rows
            ax.set_title(ax.get_title(),fontsize=9,fontweight="bold",pad=6+10*used)
    @staticmethod
    def _components(mask):
        """4-connected components of a 2-D boolean mask: list of index arrays."""
        H,W=mask.shape; lab=-np.ones(mask.shape,dtype=np.int64); comps=[]
        for j0,i0 in zip(*np.nonzero(mask)):
            if lab[j0,i0]>=0: continue
            c=len(comps); stack=[(j0,i0)]; lab[j0,i0]=c; members=[]
            while stack:
                j,i=stack.pop(); members.append((j,i))
                for jj,ii in ((j-1,i),(j+1,i),(j,i-1),(j,i+1)):
                    if 0<=jj<H and 0<=ii<W and mask[jj,ii] and lab[jj,ii]<0:
                        lab[jj,ii]=c; stack.append((jj,ii))
            comps.append(np.array(members))
        return comps
    def _ov_plane(self,ax,hc,vc,own2,regs,cons=None,axes=None,pos=None,L=None,cuts=()):
        """Region boundaries (the cell faces between nodes of different
        regions: exactly what the solver sees), region labels and the
        contacts cut by the plane on a 2-D map.  own2: shape (len(vc), len(hc)).
        cuts: [('h', y) | ('v', x)] line cuts drawn on the map - labels keep
        clear of them.  Call after the axis limits (and any inversion) are set."""
        if not self.show_regions.get() or own2 is None or not regs: return
        from matplotlib.collections import LineCollection
        hc=np.asarray(hc,float); vc=np.asarray(vc,float)
        hm=np.concatenate(([hc[0]],0.5*(hc[1:]+hc[:-1]),[hc[-1]]))
        vm=np.concatenate(([vc[0]],0.5*(vc[1:]+vc[:-1]),[vc[-1]]))
        segs=[]
        jj,ii=np.nonzero(own2[:,1:]!=own2[:,:-1])
        if len(jj): segs.append(np.stack([np.stack([hm[ii+1],vm[jj]],1),np.stack([hm[ii+1],vm[jj+1]],1)],1))
        jj,ii=np.nonzero(own2[1:,:]!=own2[:-1,:])
        if len(jj): segs.append(np.stack([np.stack([hm[ii],vm[jj+1]],1),np.stack([hm[ii+1],vm[jj+1]],1)],1))
        if segs:
            ax.add_collection(LineCollection(np.concatenate(segs),colors="white",linewidths=0.6,alpha=0.75,zorder=4))
        cpaths=[]                                   # contact areas: no labels on them
        if cons and axes and L:
            Hn,Vn,Nn=axes; tol=1e-9*max(L)
            for k,c in enumerate(cons):
                e=con_extent(c,*L); col=self._CC[k%len(self._CC)]
                if not (e[Nn][0]-tol<=pos<=e[Nn][1]+tol): continue
                h0,h1=e[Hn]; v0,v1=e[Vn]
                if c.face==6:
                    if getattr(c,"shape",None) is not None:
                        pgs=_section_polys(c.shape,e,Hn,Vn,Nn,pos) or []
                    else:
                        pgs=[(np.array([(h0,v0),(h1,v0),(h1,v1),(h0,v1)]),[])]
                    for pg in pgs:
                        # light hatch + crisp outline: the metal stays visible without hiding the map
                        ax.add_patch(_poly_patch(pg,facecolor="none",edgecolor=col,lw=0.,hatch="//",alpha=0.35,zorder=5))
                        p=_poly_patch(pg,facecolor="none",edgecolor=col,lw=1.0,alpha=0.9,zorder=6)
                        ax.add_patch(p); cpaths.append(p.get_path())
                elif abs(h1-h0)<tol or abs(v1-v0)<tol:
                    ax.plot([h0,h1],[v0,v1],color=col,lw=4,solid_capstyle="butt",zorder=6,clip_on=False)
        defs=((self.sol or {}).get("dev") or {}).get("defects")
        if defs and axes and L:
            self._draw_defects_2d(ax,defs,axes[0],axes[1],axes[2],pos,tuple(L),overlay=True)
        if self.show_labels.get():
            ax._ov_label_job=(hm,vm,own2,regs,cuts,cpaths)   # placed by _flush_labels once the layout is final

    def _flush_labels(self,fig):
        """Place the pending region labels of every map in fig (call after
        tight_layout/colorbars, just before drawing: placement is in pixels).
        The canvas re-places them whenever a map's size changes (window
        resize, first display of a tab) - see _labels_on_draw."""
        for ax in fig.axes:
            if getattr(ax,"_ov_label_job",None) is not None: self._place_labels(ax)

    def _place_labels(self,ax):
        for a in getattr(ax,"_ov_label_artists",None) or []:
            try: a.remove()
            except Exception: pass
        ax._ov_label_artists=[]
        try: ax.apply_aspect()
        except Exception: pass
        bb=ax.get_window_extent(); ax._ov_label_size=(bb.width,bb.height)
        try: ax._ov_label_artists=self._ov_labels(ax,*ax._ov_label_job) or []
        except Exception: traceback.print_exc()

    def _clear_3d_on_draw(self,ev):
        """draw_event: a 3-D view whose projected box, tick labels or axis
        labels run into a neighbouring plot (a long, flat device seen in
        perspective pokes out of its grid cell) is moved clear of it - into
        free room left/right/below/above - and shrunk only if there is not
        enough room (its labels keep their distance from the box, so shrinking
        alone does not help); then one more draw.  Its position is restored
        first whenever the canvas changes size."""
        fig=ev.canvas.figure; r=ev.renderer; moved=False
        FW,FH=fig.bbox.width,fig.bbox.height
        key=(round(FW),round(FH))
        a3s=[a for a in fig.axes if getattr(a,"name","")=="3d" and a.get_visible()]
        for a3 in a3s:
            if getattr(a3,"_clr_key",None)!=key:
                p0=getattr(a3,"_clr_pos0",None)
                if p0 is None: a3._clr_pos0=a3.get_position().frozen()
                elif a3._clr_key is not None: a3.set_position(p0); moved=True
                a3._clr_key=key; a3._clr_n=0
                if moved: continue
            if a3._clr_n>=8: continue
            try:
                tb=a3.get_tightbbox(r)
                obs=[o.get_tightbbox(r) for o in fig.axes if o is not a3 and o.get_visible()]
            except Exception: continue
            if tb is None: continue
            obs=[o for o in obs if o is not None and o.width>1 and o.height>1]
            hit=[o for o in obs if tb.overlaps(o)]
            if not hit: continue
            o=hit[0]; g=6.
            band_y=[b for b in obs if b.y1>tb.y0 and b.y0<tb.y1 and b is not o]
            band_x=[b for b in obs if b.x1>tb.x0 and b.x0<tb.x1 and b is not o]
            roomL=tb.x0-max([0.]+[b.x1 for b in band_y if b.x1<=tb.x0+0.5])
            roomR=min([FW]+[b.x0 for b in band_y if b.x0>=tb.x1-0.5])-tb.x1
            roomD=tb.y0-max([0.]+[b.y1 for b in band_x if b.y1<=tb.y0+0.5])
            roomU=min([FH]+[b.y0 for b in band_x if b.y0>=tb.y1-0.5])-tb.y1
            cands=[(tb.x1-o.x0+g,roomL,-1,0),(o.x1-tb.x0+g,roomR,1,0),
                   (tb.y1-o.y0+g,roomD,0,-1),(o.y1-tb.y0+g,roomU,0,1)]
            fit=[c for c in cands if 0<c[0]<=c[1]]
            if fit: need,room,sx,sy=min(fit,key=lambda c:c[0]); shift,f=need,1.
            else:   need,room,sx,sy=max(cands,key=lambda c:c[1]-c[0]); shift,f=max(room-1.,0.),0.85
            p=a3.get_position(); w,h=p.width*f,p.height*f
            x0=p.x0+sx*shift/FW+(p.width-w if sx>0 else 0.)+(0.5*(p.width-w) if sx==0 else 0.)
            y0=p.y0+sy*shift/FH+(p.height-h if sy>0 else 0.)+(0.5*(p.height-h) if sy==0 else 0.)
            a3.set_position([x0,y0,w,h]); a3._clr_n+=1; moved=True
        if moved: self._redraw_soon(ev.canvas)

    def _redraw_soon(self,cv):
        """One more draw once this one is over (TkAgg ignores draw_idle()
        from inside its own draw).  Requests are merged, and a canvas gets at
        most 6 chained re-draws in 3 s, so the draw handlers can never keep
        it redrawing (and the window busy) for ever."""
        t=time.monotonic(); n,t0=getattr(cv,"_chain",(0,0.))
        if t-t0>3.: n,t0=0,t
        if n>=6: return
        cv._chain=(n+1,t0)
        if getattr(cv,"_redraw_job",None) is None:
            def go():
                cv._redraw_job=None
                try: cv.draw_idle()
                except Exception: pass
            cv._redraw_job=self.after(20,go)

    def _labels_on_draw(self,ev):
        """draw_event: a map drawn at another size than its labels were placed
        for gets them placed again (then one more draw)."""
        redo=False
        for ax in ev.canvas.figure.axes:
            if getattr(ax,"_ov_label_job",None) is None: continue
            bb=ax.get_window_extent(); w0,h0=getattr(ax,"_ov_label_size",(0,0))
            if abs(bb.width-w0)>2 or abs(bb.height-h0)>2:
                self._place_labels(ax); redo=True
        if redo: self._redraw_soon(ev.canvas)

    def _ov_labels(self,ax,hm,vm,own2,regs,cuts,cpaths):
        """Region labels that stay readable: each label goes where its whole
        box fits inside its own region, clear of region boundaries, line cuts,
        contacts and the labels already placed (a pixel raster of the axes with
        a summed-area fit test), as central as possible; a label that fits
        nowhere is left out (hover over the map to read any region)."""
        bb=ax.get_window_extent(); W=int(bb.width); H=int(bb.height)
        if W<60 or H<40: return
        st=max(1,int(np.ceil(max(W,H)/480.)))       # raster step (screen px)
        Wr,Hr=max(W//st,8),max(H//st,8)
        x0,x1=ax.get_xlim(); y0,y1=ax.get_ylim()
        px=x0+(np.arange(Wr)+0.5)/Wr*(x1-x0); py=y0+(np.arange(Hr)+0.5)/Hr*(y1-y0)   # row 0 = bottom edge
        lo_h,hi_h=min(hm[0],hm[-1]),max(hm[0],hm[-1]); lo_v,hi_v=min(vm[0],vm[-1]),max(vm[0],vm[-1])
        ih=np.clip(np.searchsorted(hm,px,side="right")-1,0,len(hm)-2)
        jv=np.clip(np.searchsorted(vm,py,side="right")-1,0,len(vm)-2)
        R=np.asarray(own2)[jv[:,None],ih[None,:]]
        R=np.where(((py>=lo_v)&(py<=hi_v))[:,None]&((px>=lo_h)&(px<=hi_h))[None,:],R,-2)
        blk=np.zeros((Hr,Wr),bool)
        d=R[:,1:]!=R[:,:-1]; blk[:,1:]|=d; blk[:,:-1]|=d
        d=R[1:,:]!=R[:-1,:]; blk[1:,:]|=d; blk[:-1,:]|=d
        for kind,val in cuts or ():
            if val is None: continue
            if kind=="v":
                c=int((val-x0)/((x1-x0) or 1.)*Wr)
                if 0<=c<Wr: blk[:,max(0,c-2):c+3]=True
            else:
                r=int((val-y0)/((y1-y0) or 1.)*Hr)
                if 0<=r<Hr: blk[max(0,r-2):r+3,:]=True
        if cpaths:
            G=np.stack(np.meshgrid(px,py),-1).reshape(-1,2)
            for pth in cpaths:
                try: blk|=pth.contains_points(G).reshape(Hr,Wr)
                except Exception: pass
        ids,cnt=np.unique(R[R>=0],return_counts=True)
        arts=[]
        for idx in ids[np.argsort(-cnt)]:
            if idx>=len(regs): continue
            lab=regs[idx].label; own_free=(R==idx)&~blk
            if own_free.sum()<20: continue
            for fs,mg in ((6.5,3),(6.5,1),(5.5,1)):
                tw,th=self._txt_px(ax,lab,fs)
                bw=int(np.ceil((tw+4)/st))+2*mg; bh=int(np.ceil((th+3)/st))+2*mg
                if bw>=Wr or bh>=Hr: continue
                S=np.zeros((Hr+1,Wr+1),np.int32); S[1:,1:]=np.cumsum(np.cumsum(~own_free,0),1)
                tot=S[bh:,bw:]-S[:-bh,bw:]-S[bh:,:-bw]+S[:-bh,:-bw]
                rr,cc=np.nonzero(tot==0)
                if not len(rr): continue
                k=int(np.argmin((rr-rr.mean())**2+(cc-cc.mean())**2))
                r0,c0=rr[k],cc[k]
                xc=x0+(c0+bw/2)/Wr*(x1-x0); yc=y0+(r0+bh/2)/Hr*(y1-y0)
                arts.append(ax.text(xc,yc,lab,fontsize=fs,color="white",ha="center",va="center",zorder=7,clip_on=True,
                            bbox=dict(boxstyle="round,pad=0.18",facecolor="#05090f",alpha=0.72,edgecolor="none")))
                blk[max(0,r0-1):r0+bh+1,max(0,c0-1):c0+bw+1]=True
                break
        return arts

    def _reg_hover(self,ax,hc,vc,Z,lbl,axes,pos):
        """Remember a 2-D map for the hover readout (region + value under the cursor)."""
        if not hasattr(self,"_hmaps"): self._hmaps={}
        self._hmaps[ax]=dict(hc=np.asarray(hc,float),vc=np.asarray(vc,float),Z=np.asarray(Z),lbl=lbl,
                             axes=axes,pos=pos)

    def _map_hover(self,ev,label):
        """Status-line readout of the map under the cursor: coordinates, the
        plotted value, the region (material, doping) and any contact there."""
        m=getattr(self,"_hmaps",{}).get(ev.inaxes) if ev.inaxes is not None else None
        if m is None or ev.xdata is None or self.sol is None:
            if label.cget("text"): label.config(text="")
            return
        h,v=float(ev.xdata),float(ev.ydata); hc,vc,Z=m["hc"],m["vc"],m["Z"]
        i=int(np.argmin(np.abs(hc-h))); j=int(np.argmin(np.abs(vc-v)))
        try: val=float(Z[j,i])
        except Exception: val=float("nan")
        Hn,Vn,Nn=m["axes"]
        txt=f"{Hn} {h:.2f}  {Vn} {v:.2f} nm   {m['lbl']} = "+(f"{val:.4g}" if np.isfinite(val) else "—")
        dev=self.sol.get("dev") or {}; regs=dev.get("regs") or []; L=dev.get("L")
        if regs and L:
            P={Hn:np.array([h]),Vn:np.array([v]),Nn:np.array([m["pos"]])}
            try:
                ri=int(np.asarray(SM.region_index(regs,P["x"],P["y"],P["z"],L)).ravel()[0])
                if 0<=ri<len(regs):
                    r=regs[ri]
                    txt+=f"   │ {r.label}: {r.mat}"+("" if r.mat in INSULATORS else f" {r.dtype} {r.doping:.2e} cm⁻³")
                for k,c in enumerate(dev.get("cons") or []):
                    if c.face==6 and bool(np.asarray(SM.box_contact_mask(c,P["x"],P["y"],P["z"],L)).ravel()[0]):
                        txt+=f"   │ contact {c.label}"
            except Exception: pass
        label.config(text=txt)

    # ─── BANDS ─────────────────────────────────────────────────
    def _plot_band(self):
        s=self.sol; fig=self.fb; fig.clear()
        if s is None: self.cvb.draw_idle(); return
        vis=self._vis("tb")
        if not vis: self._no_panels(fig,self.cvb); return
        axs=row_axes(fig,[(k,1.6 if k=="band" else 1.,"3d" if k=="ribbon" else None) for k in vis])
        ax=axs.get("band") or Figure().add_subplot()       # hidden: drawn off screen
        ax3=axs.get("ribbon")
        ax.set_facecolor(C["bg"])
        if ax3 is not None: ax3.set_facecolor(C["bg"])
        A,p1,p2=self.bd_axis.get(),self.bd_p1.get(),self.bd_p2.get()
        x,Ec,(an1,av1),(an2,av2)=self._line_cut_at(s["Ec"],A,p1,p2)
        Ev=self._line_cut_at(s["Ev"],A,p1,p2)[1]; Efn=self._line_cut_at(s["Efn"],A,p1,p2)[1]
        Efp=self._line_cut_at(s["Efp"],A,p1,p2)[1]; n=self._line_cut_at(s["n"],A,p1,p2)[1]
        p=self._line_cut_at(s["p"],A,p1,p2)[1]
        self.bd_lbl1.configure(text=f"{an1} = {av1:.1f} nm"); self.bd_lbl2.configure(text=f"{an2} = {av2:.1f} nm")
        xl=f"{'depth y' if A=='Y' else A.lower()} (nm)"
        own=self._owner(s); regs=(s.get("dev") or {}).get("regs",[])
        ownl=self._line_cut_at(own,A,p1,p2)[1] if own is not None else None
        ax.plot(x,Ec,color=C["Ec"],lw=2.2,label="Ec"); ax.plot(x,Ev,color=C["Ev"],lw=2.2,label="Ev")
        ax.fill_between(x,Ev,Ec,color=C["accent"],alpha=0.05)
        if self.show_efnp.get():
            ax.plot(x,Efn,color=C["Efn"],lw=1.6,ls="--",label="Efn"); ax.plot(x,Efp,color=C["Efp"],lw=1.6,ls="--",label="Efp")
        if self.show_ef.get():
            wn=n/(n+p+1e-30); ax.plot(x,wn*Efn+(1.-wn)*Efp,color=C["yellow"],lw=2.0,ls="-.",label="Ef (combined)")
        if s.get("models",0)&M_QC and "Lqn" in s:
            Lqn=self._line_cut_at(s["Lqn"],A,p1,p2)[1]; Lqp=self._line_cut_at(s["Lqp"],A,p1,p2)[1]
            if np.nanmax(np.abs(np.nan_to_num(Lqn)))>1e-4 or np.nanmax(np.abs(np.nan_to_num(Lqp)))>1e-4:
                ax.plot(x,Ec+Lqn,color=C["Ec"],lw=1.1,ls=(0,(1,1)),label="Ec + Λn (quantum)")
                ax.plot(x,Ev-Lqp,color=C["Ev"],lw=1.1,ls=(0,(1,1)),label="Ev − Λp (quantum)")
        ax.legend(loc="best",fontsize=7,framealpha=0.85)
        sax(ax,xl,"Energy (eV)",f"Band diagram along {A}  ({an1} = {av1:.1f}, {an2} = {av2:.1f} nm)")
        self._ov_line(ax,x,ownl,regs)
        if self.show_carriers.get():
            a2=ax.twinx()
            a2.semilogy(x,n,color=C["Ec"],lw=1.2,ls=":",alpha=0.85,label="n")
            a2.semilogy(x,p,color=C["Ev"],lw=1.2,ls=":",alpha=0.85,label="p")
            a2.set_ylabel("n, p (cm⁻³)",fontsize=8,color=C["sub"]); a2.tick_params(labelsize=7,colors=C["sub"])
        for d in {"X":self.dense_x,"Y":self.dense_y,"Z":self.dense_z}[A]:
            ax.axvline(d,color=C["yellow"],lw=0.8,ls=":",alpha=0.35)
        if ax3 is not None:
            Y=np.linspace(0,0.5,5); X2,Y2=np.meshgrid(x,Y)
            ax3.plot_surface(X2,Y2,np.tile(Ec,(5,1)),color=C["Ec"],alpha=0.7,linewidth=0)
            ax3.plot_surface(X2,Y2,np.tile(Ev,(5,1)),color=C["Ev"],alpha=0.7,linewidth=0)
            if self.show_efnp.get():
                ax3.plot(x,np.full_like(x,.25),Efn,color=C["Efn"],lw=2,ls="--")
                ax3.plot(x,np.full_like(x,.25),Efp,color=C["Efp"],lw=2,ls="--")
            sax3(ax3,xl,"","E (eV)",f"Band ribbon along {A}"); ax3.set_yticks([])
        try: fig.tight_layout(pad=1.)
        except Exception: pass
        self.cvb.draw_idle()

    # ─── CURRENT ───────────────────────────────────────────────
    def _plot_curr(self):
        s=self.sol; fig=self.fc; fig.clear()
        self._anim_art=None; self._anim_ax=None; self._anim_bg=None; self._anim_cax=None
        self._anim=None; self._anim3=None; self._anim3_art=None; self._anim3_ax=None; self._anim3_bg=None
        self._hmaps={k:v for k,v in getattr(self,"_hmaps",{}).items() if k.figure is not fig}
        self.cur_hover.config(text="")
        if s is None:
            if self._anim_on: self._anim_stop(redraw=False)
            self.cvc.draw_idle(); return
        vis=self._vis("tc")
        pkey=self._gmap.get(self.cur_prof.get()) if self.cur_prof.get()!="(none)" else None
        if pkey is None and "prof" in vis: vis.remove("prof")
        if not vis: self._no_panels(fig,self.cvc); return
        axs=grid_axes(fig,[(k,"3d" if k=="3d" else None) for k in vis])
        aJ,aR,aQ,aQ3,aP=(axs.get(k) for k in ("line","rec","map","3d","prof"))
        for a in axs.values(): a.set_facecolor(C["bg"])
        A,p1,p2=self.cur_axis.get(),self.cur_p1.get(),self.cur_p2.get()
        (FX,FY,FZ),sym,fname=self._cur_vec(s)
        cx,Jx,(an1,av1),(an2,av2)=self._line_cut_at(FX,A,p1,p2)
        Jy=self._line_cut_at(FY,A,p1,p2)[1]; Jz=self._line_cut_at(FZ,A,p1,p2)[1]
        Rt=self._line_cut_at(s["R"],A,p1,p2)[1]
        self.cur_lbl1.configure(text=f"{an1} = {av1:.1f} nm"); self.cur_lbl2.configure(text=f"{an2} = {av2:.1f} nm")
        xl=f"{'depth y' if A=='Y' else A.lower()} (nm)"
        own=self._owner(s); dev=s.get("dev") or {}; regs=dev.get("regs",[])
        ownl=self._line_cut_at(own,A,p1,p2)[1] if own is not None else None
        cl=(lambda c:f"J{c}") if sym=="J" else (lambda c:f"{sym},{c}")
        mag=f"|{sym.lstrip('-')}|"
        if aJ is not None:
            aJ.plot(cx,Jx,color="#34d399",lw=1.6,label=cl("x")); aJ.plot(cx,Jy,color="#fbbf24",lw=1.6,label=cl("y"))
            aJ.plot(cx,Jz,color="#f87171",lw=1.6,label=cl("z"))
            aJ.plot(cx,np.sqrt(Jx**2+Jy**2+Jz**2),color=C["green"],lw=2.2,ls="--",label=mag)
            aJ.axhline(0,color=C["border"],lw=0.5); aJ.legend(fontsize=7,framealpha=0.85)
            what="Current density" if sym=="J" else f"{fname.capitalize()} ({sym})"
            sax(aJ,xl,f"{sym} (A/cm²)",f"{what} along {A} ({an1} = {av1:.1f}, {an2} = {av2:.1f} nm)")
            self._ov_line(aJ,cx,ownl,regs)
        if aR is not None:
            if np.any(np.abs(np.nan_to_num(Rt))>1e-30):
                aR.plot(cx,Rt,color=C["red"],lw=2.,label="R net"); aR.legend(fontsize=7)
            else:
                aR.text(0.5,0.5,"R ≈ 0 (near equilibrium)",transform=aR.transAxes,ha="center",va="center",fontsize=10,color=C["sub"])
            sax(aR,xl,"R (cm⁻³s⁻¹)",f"Net recombination along {A}")
            self._ov_line(aR,cx,ownl,regs)
        if aP is not None: self._plot_prof(aP,s,pkey)
        Nz_,Ny_,Nx_=s["Jx"].shape
        # in-plane map: the plane that CONTAINS the cut line
        if A in ("X","Y"):
            l=max(0,min(int(p2),Nz_-1))
            U=FX[l,:,:]; Vq=FY[l,:,:]; hx,vy=s["x"],s["y"]; xlab,ylab="x (nm)","depth y (nm)"
            ttl=f"XY plane @ z = {s['z'][l]:.1f} nm"; invert=True
            cut=("h",s["y"][max(0,min(int(p1),Ny_-1))]) if A=="X" else ("v",s["x"][max(0,min(int(p1),Nx_-1))])
            own2=own[l,:,:] if own is not None else None; ovax=("x","y","z"); ovpos=s["z"][l]
        else:
            i=max(0,min(int(p1),Nx_-1))
            U=FZ[:,:,i].T; Vq=FY[:,:,i].T; hx,vy=s["z"],s["y"]; xlab,ylab="z (nm)","depth y (nm)"
            ttl=f"YZ plane @ x = {s['x'][i]:.1f} nm"; invert=True
            cut=("h",s["y"][max(0,min(int(p2),Ny_-1))])
            own2=own[:,:,i].T if own is not None else None; ovax=("z","y","x"); ovpos=s["x"][i]
        M=np.sqrt(U**2+Vq**2)
        n2,n3=self._arrow_n()
        bg=self.cur_bg.get(); sa=max(0.,min(1.,float(self.cur_sa.get())))
        thr=self._cur_thr_v(); Mmax=float(np.nanmax(M)) if np.isfinite(M).any() else 0.
        if aQ is None: pass
        elif Mmax>1e-30:
            X1,Y1=np.meshgrid(hx,vy)
            if bg!="structure":
                if self.cur_log.get():
                    from matplotlib.colors import LogNorm
                    Mp=M[np.isfinite(M)&(M>0)]
                    vmin=max(float(Mp.min()) if Mp.size else Mmax*1e-12,Mmax*(thr if thr>0 else 1e-10))
                    pc=aQ.pcolormesh(X1,Y1,np.ma.masked_where(~(np.isfinite(M)&(M>=vmin)),M),cmap=cmap_for("flow"),
                                     shading="nearest",norm=LogNorm(vmin=vmin,vmax=Mmax))
                else:
                    pc=aQ.pcolormesh(X1,Y1,np.ma.masked_invalid(M),cmap=cmap_for("flow"),shading="nearest")
                self._anim_cax=fig.colorbar(pc,ax=aQ,label=f"{mag} (A/cm²)",shrink=0.85,pad=0.02).ax
            if bg!="|J|": self._struct_plane(aQ,hx,vy,own2,regs,sa)
            if self.cur_lines.get():
                self._flowlines(aQ,U,Vq,hx,vy,M,thr,self._plane_faces(s,A in ("X","Y"),l if A in ("X","Y") else i))
            if self._anim_on: self._anim_build(aQ,U,Vq,hx,vy,thr)
            if self.cur_show_arrows2d.get():
                # n2 arrows across, rows spaced alike on screen; J interpolated to the
                # arrow points (so the count is not limited by the mesh)
                try:
                    W_,H_=fig.get_size_inches(); bb=aQ.get_position()
                    asp=(bb.height*H_)/max(bb.width*W_*0.85,1e-6)       # (the colour bar takes ~15 %)
                except Exception: asp=14/22.
                ny2=max(3,int(round(n2*min(max(asp,0.15),6.))))
                ex,ey=(hx[-1]-hx[0])/(2.*n2),(vy[-1]-vy[0])/(2.*ny2)   # cell centres
                gx=np.linspace(hx[0]+ex,hx[-1]-ex,n2); gy=np.linspace(vy[0]+ey,vy[-1]-ey,ny2)
                Us=_lin_axis(_lin_axis(U,hx,gx,1),vy,gy,0); Vs=_lin_axis(_lin_axis(Vq,hx,gx,1),vy,gy,0)
                ms=np.sqrt(Us**2+Vs**2)
                okm=np.isfinite(ms)&(ms>max(1e-30,thr)*Mmax+1e-300)
                ln=np.log10(np.where(okm,ms,1e-300)); lo,hi=(np.nanmin(ln[okm]),np.nanmax(ln[okm])) if okm.any() else (0.,0.)
                sc=0.3+0.7*(ln-lo)/(hi-lo+1e-30); sc=np.where(okm,sc,0.)
                Gx,Gy=np.meshgrid(gx,gy)
                f=22./n2                     # denser arrows: shorter and thinner
                aQ.quiver(Gx,Gy,np.where(okm,Us/np.where(okm,ms,1),0)*sc,
                          np.where(okm,Vs/np.where(okm,ms,1),0)*sc*(-1 if invert else 1),
                          color="white",scale=25./f,width=min(0.006,max(0.0012,0.004*f**0.7)),
                          headwidth=4,headlength=5,alpha=0.9,pivot="mid")
        else:
            if bg!="|J|": self._struct_plane(aQ,hx,vy,own2,regs,sa)
            aQ.text(0.5,0.5,f"{sym} ≈ 0 (no {fname} in this plane)",transform=aQ.transAxes,ha="center",va="center",
                    fontsize=10,color=C["sub"])
        if aQ is not None:
            if cut[0]=="h": aQ.axhline(cut[1],color=C["yellow"],lw=0.9,ls="--",alpha=0.8)
            else: aQ.axvline(cut[1],color=C["yellow"],lw=0.9,ls="--",alpha=0.8)
            aQ.set_xlim(hx[0],hx[-1]); aQ.set_ylim(vy[0],vy[-1])
            if invert: aQ.invert_yaxis()
            self._ov_plane(aQ,hx,vy,own2,regs,dev.get("cons"),ovax,ovpos,dev.get("L"),[cut])
            sax(aQ,xlab,ylab,ttl+"  (dashed: the line cut)")
            self._reg_hover(aQ,hx,vy,M,f"{mag} (A/cm²)",ovax,ovpos)
        if aQ3 is not None and self.cur_st3.get() and regs:      # the structure, see-through, under the arrows
            L3d=dev.get("L") or (float(s["x"][-1]),float(s["y"][-1]),float(s["z"][-1]))
            self._draw_struct3(aQ3,regs,dev.get("cons") or [],L3d,overlay=sa,editor=False)
        dtag=""                                                    # the defects of the solved device (Layers → Defects)
        defs3=dev.get("defects") if (aQ3 is not None and self.lay_def.get()) else None
        if defs3:
            L3d=dev.get("L") or (float(s["x"][-1]),float(s["y"][-1]),float(s["z"][-1]))
            self._draw_defects_3d(aQ3,defs3,L3d)
            nd=sum(1 for d in defs3[:self._DEF_DRAW_MAX] if d.shape!="everywhere")
            if nd: dtag=f" · {nd} defect{'s' if nd>1 else ''}"
        if aQ3 is None: pass
        elif self.cur_show_arrows3d.get():
            x,y,z=s["x"],s["y"],s["z"]
            # a regular lattice of n3 x 0.75 n3 x 0.625 n3 arrows (x, depth y, z;
            # 8 x 6 x 5 by default), never more planes than mesh lines along an
            # axis (a 2-D cross-section keeps its few z planes), at most
            # ARROWS_3D_MAX arrows; J interpolated between the nodes
            Ls=np.array([x[-1]-x[0],y[-1]-y[0],z[-1]-z[0]],float); Lm=max(Ls.max(),1e-9)
            nn=(len(x),len(y),len(z)); k3=float(n3)
            while True:
                na=[max(1,min(nn[i],max(2,int(round(k3*r))))) for i,r in enumerate((1.,0.75,0.625))]
                if na[0]*na[1]*na[2]<=ARROWS_3D_MAX or k3<=2: break
                k3*=0.93
            d=Lm/max(k3,1.)
            g=[np.linspace(c[0]+(c[-1]-c[0])/(2.*k),c[-1]-(c[-1]-c[0])/(2.*k),k) if k>1 else np.array([0.5*(c[0]+c[-1])])
               for c,k in zip((x,y,z),na)]
            def samp(F):   # F (Nz,Ny,Nx) -> (ny,nx,nz) like meshgrid(..., indexing="xy")
                return _lin_axis(_lin_axis(_lin_axis(F,x,g[0],2),y,g[1],1),z,g[2],0).transpose(1,2,0)
            Xa,Ya,Za=np.meshgrid(g[0],g[1],g[2],indexing="xy")
            Ua,Va,Wa=samp(FX),samp(FY),samp(FZ)
            Ma=np.nan_to_num(np.sqrt(Ua**2+Va**2+Wa**2))
            keep=(Ma>max(1e-30,thr*Ma.max())).flatten()
            nar=int(np.count_nonzero(keep))
            if Ma.max()>1e-30:
                msf=np.where(Ma>1e-30,Ma,1.); Lr=0.64*d
                from matplotlib.colors import LogNorm
                mf=Ma.flatten(); mpos=mf[keep]
                norm=LogNorm(vmin=max(mpos.min(),Ma.max()*max(thr,1e-4)),vmax=Ma.max())
                cols=plt.cm.viridis(norm(np.clip(mf[keep],norm.vmin,None)))
                lw=1.2*min(1.,(8./max(na))**0.5)
                fl=lambda a:np.nan_to_num(a).flatten()[keep]
                aQ3.quiver(fl(Xa),fl(Za),-fl(Ya),fl(Ua/msf*Lr),fl(Wa/msf*Lr),-fl(Va/msf*Lr),
                           colors=cols,arrow_length_ratio=0.4,linewidth=lw)
            aQ3.set_xlim(0,x.max()); aQ3.set_ylim(0,z.max()); aQ3.set_zlim(-y.max(),0)
            self._aspect3(aQ3,x.max(),y.max(),z.max())
            what="current" if sym=="J" else fname
            sax3(aQ3,"x","z","depth y",f"3-D {what} field ({nar} arrows){dtag}"); _depth_axis(aQ3)
        else:
            x,y,z=s["x"],s["y"],s["z"]
            moving=self._anim_on and self.cur_anim3.get()            # particles instead of arrows
            if not self.cur_st3.get() and not moving:
                aQ3.text2D(0.5,0.5,"3-D arrows hidden",transform=aQ3.transAxes,ha="center",fontsize=10,color=C["sub"])
            aQ3.set_xlim(0,x.max()); aQ3.set_ylim(0,z.max()); aQ3.set_zlim(-y.max(),0)
            self._aspect3(aQ3,x.max(),y.max(),z.max())
            what="current" if sym=="J" else fname
            sax3(aQ3,"x","z","depth y",f"3-D {what} field ({'particles' if moving else 'arrows off'}){dtag}"); _depth_axis(aQ3)
        if aQ3 is not None and self._anim_on and self.cur_anim3.get():
            self._anim3_build(aQ3,FX,FY,FZ,s["x"],s["y"],s["z"],thr)
        try: fig.tight_layout(pad=1.)
        except Exception: pass
        self._flush_labels(fig)
        self.cvc.draw_idle()

    def _plane_faces(self,s,xy,idx):
        """Face current densities of the shown field in the map plane (XY at z
        index idx, or YZ at x index idx): (Fh, Fv) for stream_function_faces,
        None without them (a prism mesh)."""
        if "Fx" not in s: return None
        w=self.cur_field.get()
        def comp(c):
            T=s["F"+c].astype(float)
            if w=="current J" or "Fn"+c not in s: return T
            En=s["Fn"+c].astype(float)
            return -En if w=="electron flow" else T-En
        if xy: return comp("x")[idx,:,:-1],comp("y")[idx,:-1,:]
        return comp("z")[:-1,:,idx].T,comp("y")[:,:-1,idx].T
    def _flowlines(self,ax,U,V,hx,vy,M,thr,faces=None):
        """Flowlines of the in-plane map: stream-function contours, so that
        every line carries the same share of the current (they crowd in a
        channel or a JFET neck and fan out where the current spreads); when
        the in-plane current is not divergence-free (current leaving the
        plane of a 3-D device) evenly spaced streamlines instead."""
        n=self._nlines(); Mmax=float(np.nanmax(M))
        if faces is not None:          # the finite-volume fluxes: exact (on the corners of the cells)
            psi,gx,gy,err=stream_function_faces(faces[0],faces[1],hx,vy); Mc=to_corners(np.nan_to_num(M))
        else:
            psi,err=stream_function(U,V,hx,vy); gx,gy,Mc=hx,vy,np.nan_to_num(M)
        keep=Mc>max(thr,1e-6)*Mmax
        if err<=0.05:
            lv=flowline_levels(psi,n,keep)
            if len(lv):
                ax.contour(gx,gy,np.ma.masked_where(~keep,psi),levels=lv,colors="white",linewidths=0.8,alpha=0.85,
                           linestyles="solid")
            note=f"flowlines: 1/{n} of the in-plane current each"
        else:
            G=200; gx=np.linspace(hx[0],hx[-1],G); gy=np.linspace(vy[0],vy[-1],G)
            Us=_lin_axis(_lin_axis(np.nan_to_num(U),hx,gx,1),vy,gy,0); Vs=_lin_axis(_lin_axis(np.nan_to_num(V),hx,gx,1),vy,gy,0)
            k2=np.hypot(Us,Vs)>max(thr,1e-6)*Mmax
            try:
                ax.streamplot(gx,gy,np.ma.masked_where(~k2,Us),np.ma.masked_where(~k2,Vs),density=max(0.3,n/16.),
                              color="white",linewidth=0.7,arrowsize=0.8)
            except Exception: pass
            note="streamlines (current leaves this plane: not equal-current lines)"
        ax.text(0.01,0.01,note,transform=ax.transAxes,fontsize=7,color="white",alpha=0.8,va="bottom",
                bbox=dict(boxstyle="round,pad=0.2",facecolor="black",alpha=0.35,edgecolor="none"))

    # ── animation: particles along the current (in-plane map and 3-D view) ──
    def _anim_ready(self):
        """(2-D map ready, 3-D view ready) - built, and their backgrounds kept."""
        ok2=self._anim is not None and self._anim_art is not None and self._anim_bg is not None
        ok3=self._anim3 is not None and self._anim3_art is not None and self._anim3_bg is not None
        return ok2,ok3
    def _anim_toggle(self):
        if self._anim_on: self._anim_stop(); return
        if self.sol is None:
            self.sv.set("Solve a device first (▶ Run): the animation follows its current"); return
        vis=self._vis("tc")
        if "map" not in vis and not ("3d" in vis and self.cur_anim3.get()): self.pv["tc"]["map"].set(True)
        self._anim_on=True; self._anim_btn.config(text="■ Stop"); self._anim_t=time.time()
        self._plot_curr(); self._anim_sched()
    def _anim_stop(self,redraw=True):
        self._anim_on=False
        if self._anim_id is not None:
            try: self.after_cancel(self._anim_id)
            except Exception: pass
            self._anim_id=None
        try: self._anim_btn.config(text="▶ Animate")
        except Exception: pass
        for art in (self._anim_art,self._anim3_art):
            if art is not None:
                try: art.remove()
                except Exception: pass
        self._anim_art=None; self._anim=None; self._anim_bg=None
        self._anim3_art=None; self._anim3=None; self._anim3_bg=None; self._anim3_ax=None
        if redraw: self.cvc.draw_idle()
    def _anim_sched(self,ms=ANIM_MS):
        self._anim_id=self.after(ms,self._anim_tick)
    def _anim_tick(self):
        self._anim_id=None
        if not self._anim_on: return
        try: shown=self.nb.select()==str(self.tc)
        except Exception: shown=False
        ok2,ok3=self._anim_ready()
        if not shown or not (ok2 or ok3):
            self._anim_t=time.time(); self._anim_sched(250); return
        now=time.time(); dt=min(0.1,max(0.,now-(self._anim_t or now))); self._anim_t=now
        try:
            self._anim_step(dt); self._anim_draw()
        except Exception: pass
        self._anim_sched()
    def _anim_step(self,dt):
        sp=float(self.cur_spd.get())
        if self._anim is not None: self._anim.step(dt,sp)
        if self._anim3 is not None: self._anim3.step(dt,sp)
    def _anim_draw(self):
        """One frame: the tails over the kept backgrounds (blitting) - in the
        map and in the 3-D view (projected with the view's present angle)."""
        ok2,ok3=self._anim_ready(); cv=self.cvc
        if ok2:
            seg,f=self._anim.segments()
            col=np.ones((len(f),4)); col[:,3]=0.95*(1.-f)**1.5
            self._anim_art.set_segments(seg); self._anim_art.set_color(col)
            self._anim_art.set_linewidths(0.6+1.6*(1.-f))
            cv.restore_region(self._anim_bg)
            self._anim_ax.draw_artist(self._anim_art); cv.blit(self._anim_ax.bbox)
        if ok3:
            seg,f=self._anim3.segments()
            col=np.ones((len(f),4)); col[:,3]=0.95*(1.-f)**1.5
            a=self._anim3_art; a.set_segments(seg); a.set_color(col); a.set_linewidths(0.7+1.8*(1.-f))
            cv.restore_region(self._anim3_bg)
            a.do_3d_projection(); self._anim3_ax.draw_artist(a); cv.blit(self._anim3_ax.bbox)
    def _anim_on_draw(self,ev):
        """A full redraw (the animated tails are left out of it; after a turn of
        the 3-D view too): keep the map and the 3-D view as the backgrounds."""
        self._anim_bg=self._anim3_bg=None
        if self._anim_ax is not None and self._anim_art is not None:
            try: self._anim_bg=self.cvc.copy_from_bbox(self._anim_ax.bbox)
            except Exception: self._anim_bg=None
        if self._anim3_ax is not None and self._anim3_art is not None:
            try: self._anim3_bg=self.cvc.copy_from_bbox(self._anim3_ax.bbox)
            except Exception: self._anim3_bg=None
    def _anim_build(self,ax,U,V,hx,vy,thr):
        from matplotlib.collections import LineCollection
        self._anim=FlowParticles(U,V,hx,vy,thr=thr if thr>0 else 1e-6,n=self._nparticles())
        self._anim_art=LineCollection([],animated=True,capstyle="round"); ax.add_collection(self._anim_art)
        self._anim_ax=ax; self._anim_bg=None
    def _anim3_build(self,ax,FX,FY,FZ,x,y,z,thr):
        """Particles through the 3-D view: the field of the whole device, the
        speed measured in the drawn box (its aspect: x, z, depth y)."""
        from mpl_toolkits.mplot3d.art3d import Line3DCollection
        try:
            ba=np.asarray(ax.get_box_aspect(),float); box=(ba[0],ba[2],ba[1])
        except Exception: box=None
        self._anim3=FlowParticles3D(FX,FY,FZ,x,y,z,thr=thr if thr>0 else 1e-6,n=self._nparticles(),box=box)
        if self._anim3.empty: self._anim3=None; return
        self._anim3_art=Line3DCollection([],animated=True,capstyle="round")
        ax.add_collection(self._anim3_art,autolim=False)
        self._anim3_ax=ax; self._anim3_bg=None
    def _anim_rebuild(self):
        if self._anim_on: self._debounce('_cur_after_id',self._upd_curr_plot,250)
    def _anim_gif(self,path=None,frames=90,fps=15):
        """Save the animation as a GIF: the in-plane map (with its labels and
        colour bar) and, when it is animated, the 3-D view as it is turned now."""
        if self.sol is None: messagebox.showinfo("Animation","Solve a device first (▶ Run)."); return
        try: from PIL import Image
        except ImportError: messagebox.showerror("Animation","Saving a GIF needs Pillow (pip install pillow)."); return
        if path is None:
            path=filedialog.asksaveasfilename(defaultextension=".gif",filetypes=[("Animated GIF","*.gif")],
                                              initialfile=f"{(self.tname or 'device').replace(' ','_')}_current.gif")
            if not path: return
        was=self._anim_on
        vis=self._vis("tc")
        if "map" not in vis and not ("3d" in vis and self.cur_anim3.get()): self.pv["tc"]["map"].set(True)
        self._anim_on=True
        try:
            self._plot_curr(); self.cvc.draw()
            ok2,ok3=self._anim_ready()
            ok2=ok2 and not self._anim.empty
            if not (ok2 or ok3):
                messagebox.showinfo("Animation","No current to animate (is it below the threshold everywhere?)."); return
            from matplotlib.transforms import Bbox
            r=self.cvc.get_renderer(); bbs=[]
            if ok2:
                bbs.append(self._anim_ax.get_tightbbox(r))
                if self._anim_cax is not None: bbs.append(self._anim_cax.get_tightbbox(r))
            if ok3: bbs.append(self._anim3_ax.get_tightbbox(r))
            bb=Bbox.union(bbs); buf=np.asarray(self.cvc.buffer_rgba()); H,W=buf.shape[:2]
            sc=W/float(self.fc.bbox.width)
            c0,c1=max(0,int(bb.x0*sc)-4),min(W,int(np.ceil(bb.x1*sc))+4)
            r0,r1=max(0,H-int(np.ceil(bb.y1*sc))-4),min(H,H-int(bb.y0*sc)+4)
            for _ in range(30): self._anim_step(1./fps)                 # tails formed
            # one palette (from the first frame) for every frame, no dithering: the map
            # and the colour bar keep exactly their colours - a palette of its own per
            # frame made the static colour scale shimmer and drift
            D=getattr(Image,"Dither",None); nod=D.NONE if D is not None else 0
            out=[]; pal=None
            for k in range(int(frames)):
                self._anim_step(1./fps); self._anim_draw()
                img=Image.fromarray(np.asarray(self.cvc.buffer_rgba())[r0:r1,c0:c1,:3].copy())
                if pal is None: pal=img.quantize(colors=GIF_COLORS)
                out.append(img.quantize(palette=pal,dither=nod))
                if k%15==0: self.sv.set(f"Writing GIF… frame {k}/{frames}"); self.update_idletasks()
            out[0].save(path,save_all=True,append_images=out[1:],duration=int(round(1000/fps)),loop=0,disposal=2)
            self.sv.set(f"Saved the animation ({len(out)} frames) to {path}"); self._log(f"Animation GIF → {path}")
        finally:
            if not was: self._anim_stop(redraw=False); self._plot_curr()
            else: self._anim_t=time.time()

    def _struct_plane(self,ax,hx,vy,own2,regs,alpha):
        """The structure in a solution plane: each node in its region's colour,
        see-through (alpha, or the part's own opacity from Layers…; hidden
        parts left out) - drawn over the |J| map or alone, under the arrows."""
        if own2 is None or not regs: return
        from matplotlib.colors import ListedColormap,BoundaryNorm,to_rgba
        n=len(regs); tab=np.zeros((n+1,4))
        for k,r in enumerate(regs):
            hid,own=self._lay_part("r",k,r)
            if hid: continue
            c=to_rgba(self._reg_color(r)[0]); a=own if own is not None else alpha
            tab[k]=(c[0],c[1],c[2],max(0.,min(1.,a)))
        idx=np.where(np.asarray(own2)>=0,own2,n)
        ax.pcolormesh(hx,vy,idx,cmap=ListedColormap(tab),norm=BoundaryNorm(np.arange(-0.5,n+1.5,1.),n+1),
                      shading="nearest")
    def _plot_prof(self,ax,s,key):
        """'Current under a contact' panel: J through the chosen contact(s)."""
        dev=s.get("dev") or {}; cons=dev.get("cons") or self.cons
        idx=group_of(cons,key) if key else []
        ttl=f"Current through '{key}'"
        pr=contact_profile(s,cons,idx) if idx else None
        if pr is None:
            msg=(f"'{key}' is not a contact of this solution" if not idx else
                 "Box contacts and gates have no face profile -\nuse the line cut instead")
            ax.text(0.5,0.5,msg,transform=ax.transAxes,ha="center",va="center",fontsize=9,color=C["sub"])
            sax(ax,"","",ttl); return
        st=profile_stats(pr); U,Vn=pr["axes"]; parts=pr["parts"]
        sg=1. if st["mean"]>=0 else -1.
        lbl="J into the device (A/cm²)" if sg>0 else "J out of the device (A/cm²)"
        cu,cv=s[U.lower()],s[Vn.lower()]
        nu=len(np.unique(np.concatenate([p[1] for p in parts]))); nv=max(len(p[2]) for p in parts)
        if nu>=4 and nv>=4 and len(cv)>=6:                       # a contact area: map it
            lo=min(float((sg*p[3]).min()) for p in parts); hi=max(float((sg*p[3]).max()) for p in parts)
            if hi<=lo: hi=lo+1e-30
            pc=None
            for lab,u,v,J,w in parts:
                pc=ax.pcolormesh(u,v,(sg*J).T,cmap=cmap_for("flow"),vmin=lo,vmax=hi,shading="nearest")
            ax.get_figure().colorbar(pc,ax=ax,label=lbl,shrink=0.85,pad=0.02)
            ax.set_xlim(cu[0],cu[-1]); ax.set_ylim(cv[0],cv[-1])
            if Vn=="Y": ax.invert_yaxis()
            if 1/3<=(cu[-1]-cu[0])/max(cv[-1]-cv[0],1e-12)<=3: ax.set_aspect("equal",adjustable="box")
            sax(ax,f"{U.lower()} (nm)",f"{Vn.lower()} (nm)",ttl+" - map over the contact")
        else:                                                    # across the contact
            col=C["green"]
            for n,(lab,u,v,J,w) in enumerate(parts):
                ww=w.sum(axis=1); Ju=sg*(J*w).sum(axis=1)/np.where(ww>0,ww,1.)
                ax.plot(u,Ju,color=col,lw=1.8,marker="o",ms=3,label=lab if len(parts)<=4 else (key if n==0 else None))
            ax.axhline(sg*st["mean"],color=C["yellow"],lw=1,ls="--",label=f"mean {sg*st['mean']:.3g} A/cm²")
            ax.axhline(0,color=C["border"],lw=0.5)
            ax.set_xlim(cu[0],cu[-1]); ax.legend(fontsize=7,framealpha=0.85)
            sax(ax,f"{'depth y' if U=='Y' else U.lower()} (nm)",lbl,ttl)
        txt=f"J max / mean = {st['max']/st['mean'] if sg>0 else st['min']/st['mean']:.2f}"
        if st["ce"]:
            c0,e0=st["ce"][0]
            if e0: txt+=f"\ncentre / edge = {c0/e0:.2f}"
        if pr["skipped"]: txt+=f"\n(not shown: {', '.join(pr['skipped'][:3])})"
        ax.text(0.02,0.97,txt,transform=ax.transAxes,va="top",fontsize=8,color=C["yellow"],
                bbox=dict(boxstyle="round,pad=0.35",facecolor=C["panel"],edgecolor=C["border"],alpha=0.9))

    # ─── FIELD & MOBILITY ──────────────────────────────────────
    def _plot_fi(self):
        s=self.sol; fig=self.ff; fig.clear()
        if s is None: self.cvf.draw_idle(); return
        vis=self._vis("tf")
        if not vis: self._no_panels(fig,self.cvf); return
        axs=row_axes(fig,[(k,1.,None) for k in vis],wspace=0.38)
        aE=axs.get("E") or Figure().add_subplot(); aM=axs.get("mu") or Figure().add_subplot()   # hidden: off screen
        aE.set_facecolor(C["bg"]); aM.set_facecolor(C["bg"])
        A,p1,p2=self.fi_axis.get(),self.fi_p1.get(),self.fi_p2.get()
        cx,phi,(an1,av1),(an2,av2)=self._line_cut_at(s["phi"],A,p1,p2)
        mn=self._line_cut_at(s["mn"],A,p1,p2)[1]; mp=self._line_cut_at(s["mp"],A,p1,p2)[1]
        self.fi_lbl1.configure(text=f"{an1} = {av1:.1f} nm"); self.fi_lbl2.configure(text=f"{an2} = {av2:.1f} nm")
        xl=f"{'depth y' if A=='Y' else A.lower()} (nm)"
        own=self._owner(s); regs=(s.get("dev") or {}).get("regs",[])
        ownl=self._line_cut_at(own,A,p1,p2)[1] if own is not None else None
        E=-np.gradient(phi)/(np.gradient(cx)*1e-7)
        if self.fi_show_field.get():
            aE.plot(cx,E,color=C["accent"],lw=2,label=f"E{A.lower()}")
            aE.axhline(0,color=C["border"],lw=0.5)
            aE.fill_between(cx,E,0,where=E>0,color=C["accent"],alpha=0.15)
            aE.fill_between(cx,E,0,where=E<0,color=C["red"],alpha=0.15); aE.legend(fontsize=8)
        else:
            aE.text(0.5,0.5,"E-field hidden",transform=aE.transAxes,ha="center",va="center",fontsize=10,color=C["sub"])
        sax(aE,xl,"E (V/cm)",f"Electric field along {A} ({an1} = {av1:.1f}, {an2} = {av2:.1f} nm)")
        if self.fi_show_mob.get():
            aM.plot(cx,mn,color=C["Ec"],lw=2,label="µn"); aM.plot(cx,mp,color=C["Ev"],lw=2,label="µp"); aM.legend(fontsize=8)
        else:
            aM.text(0.5,0.5,"Mobility hidden",transform=aM.transAxes,ha="center",va="center",fontsize=10,color=C["sub"])
        sax(aM,xl,"µ (cm²/Vs)",f"Carrier mobility along {A}")
        self._ov_line(aE,cx,ownl,regs); self._ov_line(aM,cx,ownl,regs)
        try: fig.tight_layout(pad=1.)
        except Exception: pass
        self.cvf.draw_idle()

    # ─── 3-D SLICER ────────────────────────────────────────────
    def _upd_slice(self,*_):
        s=self.sol
        if s is None: return
        self._hmaps={k:v for k,v in getattr(self,"_hmaps",{}).items() if k.figure is not self.fsl}
        self.sl_hover.config(text="")
        axis=self.sl_axis.get(); qty=self.sl_qty.get()
        Nx,Ny,Nz=s["Nx"],s["Ny"],s["Nz"]
        mx={"X":Nx-1,"Y":Ny-1,"Z":Nz-1}[axis]; self.sl_scale.configure(to=mx)
        pos=max(0,min(int(round(self.sl_pos.get())),mx))
        def qcalc(s,semi):
            if qty=="phi": return s["phi"],cmap_for("phi"),"φ (V)"
            if qty=="log10(n)": return np.log10(s["n"]),cmap_for("n"),"log₁₀ n (cm⁻³)"
            if qty=="log10(p)": return np.log10(s["p"]),cmap_for("p"),"log₁₀ p (cm⁻³)"
            if qty=="Ec": return np.where(semi,s["Ec"],np.nan),cmap_for("Ec"),"Ec (eV)"
            if qty=="Ev": return np.where(semi,s["Ev"],np.nan),cmap_for("Ev"),"Ev (eV)"
            if qty=="Efn": return s["Efn"],cmap_for("Efn"),"Efn (eV)"
            if qty=="Efp": return s["Efp"],cmap_for("Efp"),"Efp (eV)"
            if qty=="log10|J|":
                return (np.where(semi,np.log10(np.sqrt(s["Jx"]**2+s["Jy"]**2+s["Jz"]**2)+1e-30),np.nan),
                        cmap_for("J"),"log₁₀|J| (A/cm²)")
            if qty=="mobility µn": return s["mn"],cmap_for("mob"),"µn (cm²/Vs)"
            if qty=="net doping":
                Nn=s["Nnet"]; return np.where(semi,np.sign(Nn)*np.log10(1.+np.abs(Nn)),np.nan),cmap_for("dop"),"±log₁₀|Nd−Na| (n > 0)"
            if qty=="ionised doping":
                Nn=s.get("Nion",s["Nnet"])
                return (np.where(semi,np.sign(Nn)*np.log10(1.+np.abs(Nn)),np.nan),cmap_for("dop"),
                        "±log₁₀|Nd⁺−Na⁻| (n > 0)"+("" if self.sol.get("models",0)&M_INC else " - incomplete ionisation off"))
            if qty=="log10|J gate|":
                Jg=np.abs(s.get("Jg",np.zeros_like(s["phi"])))
                return (np.where(semi&(Jg>0),np.log10(Jg+1e-300),np.nan),cmap_for("gen"),
                        "log₁₀|J gate tunnelling| (A/cm²)"+("" if self.sol.get("models",0)&M_TUN else " - tunnelling off"))
            if qty=="trap density":
                Nt=np.nan_to_num(s.get("Ntrap",np.zeros_like(s["phi"])))
                return np.where(semi&(Nt>0),np.log10(np.maximum(Nt,1e-30)),np.nan),cmap_for("trap"),"log₁₀ N_trap, all deep levels (cm⁻³)"
            if qty=="trapped charge":
                Qt=np.nan_to_num(s.get("Qtrap",np.zeros_like(s["phi"])))
                return (np.where(semi,np.sign(Qt)*np.log10(1.+np.abs(Qt)),np.nan),cmap_for("dop"),
                        "trapped charge ±log₁₀(1+|ρ/q|) (cm⁻³, + = positive)")
            if qty=="log10 G avalanche":
                G=np.nan_to_num(s.get("Gii",np.zeros_like(s["phi"])))
                return (np.where(semi&(G>0),np.log10(np.maximum(G,1e-300)),np.nan),cmap_for("gen"),
                        "log₁₀ G impact ionisation (cm⁻³s⁻¹)"+("" if self.sol.get("models",0)&M_II else " - avalanche off"))
            if qty=="Λn quantum":
                return (np.where(semi,s.get("Lqn",np.zeros_like(s["phi"])),np.nan),cmap_for("trap"),
                        "Λn quantum potential (eV)"+("" if self.sol.get("models",0)&M_QC else " - MLDA off"))
            Rt=s["R"]
            return np.where(semi,np.where(np.abs(Rt)>1e-30,np.log10(np.abs(Rt)+1e-30),np.nan),np.nan),cmap_for("R"),"log₁₀|R| (cm⁻³s⁻¹)"
        Q3,cmap,lbl=qcalc(s,s["semi"])
        pm=s.get("prism") if s.get("mesh")=="tri" else None
        Qr=qcalc(s["raw"],s["raw"]["semi"])[0] if (pm is not None and "raw" in s) else None
        x,y,z=s["x"],s["y"],s["z"]
        sx,sy,sz=Nx//2,Ny//2,Nz//2
        if axis=="X": sx=pos
        elif axis=="Y": sy=pos
        else: sz=pos
        cval={"X":x[sx],"Y":y[sy],"Z":z[sz]}[axis]
        self.sl_lbl.config(text=f"{axis.lower()} = {cval:.1f} nm  ({pos}/{mx})")
        Zxy=Q3[sz,:,:]; Zxz=Q3[:,sy,:]; Zyz=Q3[:,:,sx]
        fin=Q3[np.isfinite(Q3)]
        vmin,vmax=(float(fin.min()),float(fin.max())) if fin.size else (0.,1.)
        if qty in ("log10|J gate|","log10 G avalanche"): vmin=max(vmin,vmax-8.)          # the top 8 decades
        if vmin==vmax: vmax=vmin+1e-10
        norm=plt.Normalize(vmin,vmax); sm=plt.cm.ScalarMappable(norm=norm,cmap=cmap)
        fig=self.fsl; fig.clear()
        vis=self._vis("ts")
        if not vis: self._no_panels(fig,self.cvsl); return
        flat=[k for k in vis if k!="3d"]; a3=None; A2={}
        if "3d" in vis and flat:
            gs=GridSpec(len(flat),2,figure=fig,width_ratios=[1.35,1.0],hspace=0.55,wspace=0.18)
            a3=fig.add_subplot(gs[:,0],projection="3d")
            for i_,k in enumerate(flat): A2[k]=fig.add_subplot(gs[i_,1])
        elif "3d" in vis: a3=fig.add_subplot(111,projection="3d")
        else:
            gs=GridSpec(1,len(flat),figure=fig,wspace=0.32)
            for i_,k in enumerate(flat): A2[k]=fig.add_subplot(gs[0,i_])
        for a in A2.values(): a.set_facecolor(C["bg"])
        axy,ayz,axz=A2.get("xy"),A2.get("yz"),A2.get("xz")
        if a3 is not None:
            a3.set_facecolor(C["bg"])
            ds=max(1,int((Nx*Ny*Nz/40_000)**0.5)) if Nx*Ny*Nz>200_000 else 1
            xd,yd,zd=x[::ds],y[::ds],z[::ds]
            def rgba(Z):
                c=sm.to_rgba(np.nan_to_num(Z,nan=vmin)); c[...,3]=np.where(np.isfinite(Z),0.9,0.08); return c
            Xg,Yg=np.meshgrid(xd,yd)
            a3.plot_surface(Xg,np.full_like(Xg,z[sz]),-Yg,facecolors=rgba(Zxy[::ds,::ds]),shade=False,
                            rstride=max(1,len(yd)//40),cstride=max(1,len(xd)//40))
            Xg2,Zg2=np.meshgrid(xd,zd)
            a3.plot_surface(Xg2,Zg2,np.full_like(Xg2,-y[sy]),facecolors=rgba(Zxz[::ds,::ds]),shade=False,
                            rstride=max(1,len(zd)//40),cstride=max(1,len(xd)//40))
            Yg3,Zg3=np.meshgrid(yd,zd)
            a3.plot_surface(np.full_like(Yg3,x[sx]),Zg3,-Yg3,facecolors=rgba(Zyz[::ds,::ds]),shade=False,
                            rstride=max(1,len(zd)//40),cstride=max(1,len(yd)//40))
            a3.set_xlim(x[0],x[-1]); a3.set_ylim(z[0],z[-1]); a3.set_zlim(-y[-1],-y[0])
            self._aspect3(a3,x[-1]-x[0],y[-1]-y[0],z[-1]-z[0])
            sax3(a3,"x (nm)","z (nm)","depth y (nm)",f"{lbl}"); _depth_axis(a3)
            fig.colorbar(sm,ax=a3,shrink=0.55,pad=0.06,label=lbl)
        else: fig.colorbar(sm,ax=list(A2.values()),shrink=0.8,pad=0.03,label=lbl)
        own=self._owner(s); dev=s.get("dev") or {}; regs=dev.get("regs",[])
        def pmap(ax,hc,vc,Z,title,xl,yl,hl=None,vl=None,inv=False,o2=None,ovax=None,ovpos=None):
            cuts=[("v",hl),("h",vl)]
            tri_sec=Qr is not None and ovax is not None and ovax[2]=="xyz"[pm.ax]
            if tri_sec:
                # cross-section of a prism mesh: the node values on the triangulation itself
                l=int(np.argmin(np.abs(pm.A-ovpos)))
                vals=Qr[pm.N2*l:pm.N2*(l+1)]
                un="xyz"[pm.iu]
                th=pm.P2[:,0] if ovax[0]==un else pm.P2[:,1]; tv=pm.P2[:,1] if ovax[0]==un else pm.P2[:,0]
                tr=mtri.Triangulation(th,tv,pm.T)
                bad=~np.isfinite(vals)
                tr.set_mask(np.any(bad[pm.T],axis=1))
                ax.tripcolor(tr,np.where(bad,vmin,vals),cmap=cmap,vmin=vmin,vmax=vmax,shading="gouraud")
                ax.set_xlim(hc[0],hc[-1]); ax.set_ylim(vc[0],vc[-1])
                wh=(vc[-1]-vc[0])/max(hc[-1]-hc[0],1e-12)
                if 0.5<=wh<=2.:          # keep a round wire round (true aspect when the section is compact)
                    ax.set_aspect("equal",adjustable="box")
                if inv: ax.invert_yaxis()
                if o2 is not None and dev:
                    hf=np.linspace(hc[0],hc[-1],400); vf=np.linspace(vc[0],vc[-1],400)
                    H2,V2=np.meshgrid(hf,vf)
                    P={ovax[0]:H2,ovax[1]:V2,ovax[2]:np.full_like(H2,ovpos)}
                    o2f=SM.region_index(regs,P["x"],P["y"],P["z"],dev.get("L"))
                    self._ov_plane(ax,hf,vf,o2f,regs,dev.get("cons"),ovax,ovpos,dev.get("L"),cuts)
            else:
                pc=ax.pcolormesh(hc,vc,np.ma.masked_invalid(Z),cmap=cmap,vmin=vmin,vmax=vmax,shading="nearest")
                ax.set_xlim(hc[0],hc[-1]); ax.set_ylim(vc[0],vc[-1])
                if inv: ax.invert_yaxis()
                if o2 is not None:
                    self._ov_plane(ax,hc,vc,o2,regs,dev.get("cons"),ovax,ovpos,dev.get("L"),cuts)
            if hl is not None: ax.axvline(hl,color=C["yellow"],lw=0.9,ls="--",alpha=0.8)
            if vl is not None: ax.axhline(vl,color=C["green"],lw=0.9,ls="--",alpha=0.8)
            ax.set_title(title,fontsize=8,color=C["text"])
            ax.set_xlabel(xl,fontsize=7,color=C["sub"]); ax.set_ylabel(yl,fontsize=7,color=C["sub"])
            ax.tick_params(labelsize=6,colors=C["sub"])
            if ovax is not None: self._reg_hover(ax,hc,vc,Z,lbl,ovax,ovpos)
        if axy is not None:
            pmap(axy,x,y,Zxy,f"XY @ z = {z[sz]:.1f} nm","x (nm)","depth y (nm)",x[sx],y[sy],True,
                 own[sz,:,:] if own is not None else None,("x","y","z"),z[sz])
        if ayz is not None:
            pmap(ayz,z,y,Zyz.T,f"YZ @ x = {x[sx]:.1f} nm","z (nm)","depth y (nm)",z[sz],y[sy],True,
                 own[:,:,sx].T if own is not None else None,("z","y","x"),x[sx])
        if axz is not None:
            pmap(axz,x,z,Zxz,f"XZ @ y = {y[sy]:.1f} nm","x (nm)","z (nm)",x[sx],z[sz],False,
                 own[:,sy,:] if own is not None else None,("x","z","y"),y[sy])
        self._flush_labels(fig)
        self.cvsl.draw_idle()


    # ─── I-V / TRANSFER CURVES ─────────────────────────────────
    def _iv_data(self,live):
        if live:
            recs=self._live; m=getattr(self,"_live_meta",None)
            if not recs or m is None: return None
            V=np.array([r["V"] for r in recs]); o=np.argsort(V,kind="stable")
            if m["Ve"]<m["Vs"]: o=o[::-1]
            R=dict(V=V[o],I=np.array([r["I"] for r in recs])[o],F=np.array([r["F"] for r in recs])[o],
                   conv=np.array([r["conv"] for r in recs],bool)[o],
                   Vf=np.array([np.nan if r["Vf"] is None else r["Vf"] for r in recs],float)[o],
                   Qn=np.array([r.get("Qn",np.nan) for r in recs],float)[o],
                   Qp=np.array([r.get("Qp",np.nan) for r in recs],float)[o])
            return dict(R=R,A=None,cons=m["cons"],groups=m["groups"],tkey=m["tkey"],fkey=m["fkey"],
                        okey=m["okey"],bv=m["bv"],wl=m.get("wl"),models=m.get("models"),tname=self.tname,
                        vapp=m.get("vapp"))
        return self.ivd

    def _iv_prep(self,d):
        """Terminal (net) currents of a sweep record (the last sweep, a live
        one, or a pinned one) and which terminal to show."""
        R=d["R"]; V=R["V"]; I=R["I"]; F=R["F"]; cv=R["conv"]
        groups=d["groups"]
        bcs=d.get("bcs") or [c.bc for c in d["cons"]]
        gI={k:I[:,idx].sum(axis=1) for k,idx in groups}
        gF={k:F[:,idx].sum(axis=1) for k,idx in groups}
        gate={k:all(bcs[c]==2 for c in idx) for k,idx in groups}
        A=d.get("A")
        gA={k:(float(sum(A[c] for c in idx)) if A is not None else 0.) for k,idx in groups}
        tkey,fkey=d["tkey"],d["fkey"]
        cand=[k for k,_ in groups if not gate[k] and k!=fkey]
        okey=d.get("okey")
        if okey in (None,"auto") or okey not in gI:
            okey=auto_out(tkey,fkey,cand,gate,gI,d.get("vapp"),groups)
        # a floating terminal makes a transfer curve (inverter output) - unless
        # the swept terminal's own current is observed (an open-base transistor)
        return dict(V=V,cv=cv,gI=gI,gF=gF,gA=gA,gate=gate,tkey=tkey,fkey=fkey,okey=okey,cand=cand,
                    groups=groups,R=R,models=d.get("models"),bv=d.get("bv",0.),wl=d.get("wl"),
                    tname=d.get("tname",""),vtc=bool(fkey) and okey!=tkey,T=d.get("T"),vapp=d.get("vapp"),
                    cap=d.get("cap"),L=d.get("L"),power=d.get("power") or {},bcs=bcs,cons=d.get("cons"))

    @staticmethod
    def _bjt_roles(P):
        """(base, collector, emitter) when the sweep is a Gummel plot - the
        swept terminal drives the base, the observed one is the collector,
        the emitter is the other carrier terminal with the largest current;
        None for anything else (a gain far above 1e5 is not a BJT either)."""
        t,o=P["tkey"],P["okey"]
        if P["fkey"] or t==o or P["gate"].get(t) or P["gate"].get(o) or t not in P["gI"]: return None
        rest=[k for k in P["cand"] if k not in (t,o)]
        if not rest: return None
        gI=P["gI"]; e=max(rest,key=lambda k:float(np.nanmax(np.abs(gI[k]))) if len(gI[k]) else 0.)
        ok=P["cv"]&(np.abs(gI[t])>0)
        if ok.sum()<3: return None
        b=np.abs(gI[o][ok])/np.abs(gI[t][ok])
        if not (0.3<float(np.nanmedian(b))<1e5): return None
        return t,o,e

    def _bjt_curves(self,P):
        """beta and f_T along a Gummel sweep record (see bjt_gain_ft); the
        stored charge is the base's majority carrier: holes when the
        collector current flows in (NPN), electrons otherwise (PNP)."""
        roles=self._bjt_roles(P)
        if roles is None: return None
        b,c,e=roles; R=P["R"]; Ic=P["gI"][c]
        j=int(np.nanargmax(np.abs(Ic))) if len(Ic) else 0
        npn=Ic[j]>=0
        Q=R.get("Qp" if npn else "Qn")
        g=bjt_gain_ft(P["V"],P["gI"][b],Ic,Q,P["cv"])
        if g is None: return None
        g.update(base=b,coll=c,emit=e,npn=npn,AE=P["gA"].get(e,0.))
        return g

    def _plot_iv(self,live=False):
        if not live: self._ptab_fill()
        d=self._iv_data(live); fig=self.fiv
        pins=[p for p in self.pins if p.get("show",True)]
        have=d is not None and len(d["R"]["V"])>0
        if not have and not pins:
            if not live: self._placeholder(fig,self.cviv,"No sweep yet - set it up in the Sweep page and press ↔ Sweep (F6)")
            return
        P=self._iv_prep(d) if have else None
        if P is not None:                       # only pins of the same swept terminal overlay
            pins=[p for p in pins if p["d"]["tkey"]==P["tkey"]]
        self._pins_drawn=len(pins)
        par=[]
        if P is not None and P["vtc"]:
            fig.clear()
            self._plot_vtc(fig,P,par)
        else:
            vis=self._vis("ti")
            if not vis: self._no_panels(fig,self.cviv); return
            fig.clear()
            self._plot_ivc(fig,P,[p for p in pins if not self._iv_prep(p["d"])["vtc"]],par,vis)
        try: fig.tight_layout(pad=1.)
        except Exception: pass
        self.cviv.draw_idle()
        if not live:
            if P is not None:
                hdr=f"{P['tname'] or self.tname}: sweep of {P['tkey']}"+(f", {P['fkey']} floating" if P["fkey"] else "")
            else: hdr="Pinned sweeps"
            self._settext(self.res_par,hdr+"\n"+("\n".join(par) if par else "(no parameters apply to this sweep)"))
    def _replot_iv(self):
        if self.ivd is not None or self.pins: self._plot_iv()

    def _plot_ivc(self,fig,P,pins,par,vis):
        """I-V panels: linear, semi-log (all terminals), BJT gain and f_T;
        P = the last sweep (None: pinned curves only), pins = pinned sweeps
        drawn over it (dashed, in their own colours)."""
        PP=[(p,self._iv_prep(p["d"])) for p in pins]
        bj=self._bjt_curves(P) if P is not None else None
        bjp=[(p,self._bjt_curves(Q)) for p,Q in PP]
        if "bjt" in vis and bj is None and not any(g is not None for _,g in bjp): vis=[k for k in vis if k!="bjt"]
        hascv=lambda Q: Q is not None and "K" in Q["R"] and Q.get("cap") is not None
        if "cv" in vis and not hascv(P) and not any(hascv(Q) for _,Q in PP): vis=[k for k in vis if k!="cv"]
        if not vis: vis=["lin"]
        axs=row_axes(fig,[(k,1.,None) for k in vis],wspace=0.45)
        for a in axs.values(): a.set_facecolor(C["bg"])
        aL=axs.get("lin") or Figure().add_subplot(); aS=axs.get("log") or Figure().add_subplot()
        aB=axs.get("bjt")
        # common current unit for the linear panel
        mags=[]
        if P is not None and len(P["gI"][P["okey"]]): mags.append(float(np.nanmax(np.abs(P["gI"][P["okey"]]))))
        for _,Q in PP:
            if len(Q["gI"][Q["okey"]]): mags.append(float(np.nanmax(np.abs(Q["gI"][Q["okey"]]))))
        sc,un=_cur_unit(max([m for m in mags if np.isfinite(m)] or [0.]))
        aL.axhline(0,color=C["border"],lw=0.5); aL.axvline(0,color=C["border"],lw=0.5)
        aL._iv_sc=sc
        if P is not None:
            self._iv_main(aL,aS,P,sc,un,par,bj)
        for p,Q in PP:
            Io=Q["gI"][Q["okey"]]; ok=Q["cv"]&np.isfinite(Io)
            if not ok.any(): continue
            lab=f"{p['name']}: I({Q['okey']})"
            aL.plot(Q["V"][ok],Io[ok]/sc,color=p["color"],lw=1.6,ls="--",marker="o",ms=2.5,label=lab)
            a=np.abs(Io); okl=ok&(a>0)&(a>=Q["gF"][Q["okey"]])
            if okl.any(): aS.semilogy(Q["V"][okl],a[okl],color=p["color"],lw=1.6,ls="--",marker="o",ms=2.5,label=lab)
        if P is None and PP:
            Q=PP[0][1]
            sax(aL,f"V({Q['tkey']}) (V)",f"I ({un} per cell)","Pinned sweeps")
            sax(aS,f"V({Q['tkey']}) (V)","|I| (A per cell)","Pinned sweeps (semi-log)")
        if aL.get_legend_handles_labels()[0]: aL.legend(fontsize=7)
        if aS.get_legend_handles_labels()[0]: aS.legend(fontsize=6)
        Aok=getattr(aL,"_iv_Aok",0.)
        if Aok>0 and "lin" in axs:
            a2=aL.twinx(); y0,y1=aL.get_ylim(); a2.set_ylim(y0*sc/(Aok*1e4),y1*sc/(Aok*1e4))
            from matplotlib.ticker import EngFormatter
            a2.yaxis.set_major_formatter(EngFormatter(places=None,sep=" "))
            a2.set_ylabel("J (A/cm²)",fontsize=8,color=C["sub"]); a2.tick_params(labelsize=7,colors=C["sub"])
        if aB is not None: self._plot_bjt_panel(aB,P,bj,bjp)
        if axs.get("cv") is not None: self._plot_cv_panel(axs["cv"],P,PP)
        for p,Q in PP:
            tn=Q["tname"] or ""
            par.append(f"── pinned: {p['name']} - sweep of {Q['tkey']}"+(f" ({tn})" if tn and p["name"] not in tn else "")+" ──")
            self._iv_params(Q,par,None,None,self._bjt_curves(Q))
        n=len(self.pins); sh=len(PP)
        self.iv_pin_lbl.config(text=(f"{n} pinned, {sh} drawn" + ("" if sh==n else
                                     " (hidden, or another swept terminal)")) if n else "")

    def _iv_main(self,aL,aS,P,sc,un,par,bj):
        """The last sweep in detail: the observed terminal on the linear
        panel (converged / below resolution / failed points), every terminal
        on the semi-log one, and the extracted parameters."""
        V,cv,gI,gF,gA,gate=P["V"],P["cv"],P["gI"],P["gF"],P["gA"],P["gate"]
        tkey,okey,cand=P["tkey"],P["okey"],P["cand"]
        Io=gI[okey]; Fo=gF[okey]
        good=cv&(np.abs(Io)>=Fo); low=cv&~(np.abs(Io)>=Fo)
        if good.any(): aL.plot(V[good],Io[good]/sc,color=C["green"],lw=2,marker="o",ms=3.5,label="converged")
        if low.any(): aL.plot(V[low],Io[low]/sc,color=C["sub"],marker="o",mfc="none",ms=4,ls="none",label="below resolution")
        if (~cv).any(): aL.plot(V[~cv],Io[~cv]/sc,color=C["red"],marker="x",ms=6,ls="none",label="not converged")
        sax(aL,f"V({tkey}) (V)",f"I({okey}) ({un} per cell)",f"{okey} current vs {tkey} voltage")
        aL.yaxis.get_major_formatter().set_useOffset(False)
        aL._iv_Aok=gA.get(okey,0.)             # the J axis is added once every curve is drawn
        tun=[k for k in gI if gate.get(k) and len(gI[k]) and np.nanmax(np.abs(gI[k]))>0]
        # the semi-log axis spans the plotted output current and its resolution
        # (+3 decades): a 1e-38 A tunnelling current under a uA drain current
        # would otherwise squeeze the whole subthreshold region into the top
        ao=np.abs(Io); ref=list(ao[good&(ao>0)])+list(np.asarray(gF[okey])[np.asarray(gF[okey])>0])
        ylo=(min(ref)*1e-3) if ref else None
        for n,k in enumerate(cand+[k for k in tun if k not in cand]):
            Ic=np.abs(gI[k]); ok=cv&(Ic>=gF[k])&(Ic>0)
            if ok.any():
                below=ylo is not None and float(Ic[ok].max())<ylo
                aS.semilogy(V[ok],Ic[ok],color=TCOLS[n%len(TCOLS)],lw=2.2 if k==okey else 1.2,
                            ls="--" if k in tun else "-",marker="o" if k==okey else None,ms=3,
                            label=f"|I| {k}"+(" (tunnelling)" if k in tun else "")+
                                  (f" < {ylo:.0e} A, below the axis" if below else ""))
        if np.any(gF[okey]>0):
            aS.semilogy(V,np.maximum(gF[okey],1e-300),color=C["sub"],lw=0.8,ls=":",label=f"resolution ({okey})")
        if ylo is not None and aS.get_ylim()[0]<ylo: aS.set_ylim(bottom=ylo)
        sax(aS,f"V({tkey}) (V)","|I| (A per cell)","All terminals (semi-log)")
        fk=P["fkey"]
        if fk:                                  # an open (floating, I = 0) terminal: its voltage
            Vf=np.asarray(P["R"]["Vf"],float); okf=cv&np.isfinite(Vf)
            if okf.any():
                a3=aS.twinx(); a3.plot(V[okf],Vf[okf],color=C["orange"],lw=1.2,ls="-.",label=f"V({fk}), open")
                a3.set_ylabel(f"V({fk}) - open, I = 0 (V)",fontsize=8,color=C["orange"])
                a3.tick_params(labelsize=7,colors=C["orange"])
        self._iv_params(P,par,aL,aS,bj)

    def _iv_params(self,P,par,aL,aS,bj,vals=None):
        """Parameters extracted from one sweep record: text lines into par,
        the numbers into vals (name -> (value, unit, how to compare: 'd'
        difference, 'p' difference and per cent, 'r' ratio); the parameter
        table) and, with the axes (the last sweep), their markers."""
        V,cv,gI,gF,gA,gate=P["V"],P["cv"],P["gI"],P["gF"],P["gA"],P["gate"]
        tkey,okey,bv,wl=P["tkey"],P["okey"],P["bv"],P["wl"]
        draw=aL is not None
        def put(k,v,u="",c="d",note=""):
            if vals is not None: vals[k]=(v,u,c,note)
        Io=gI[okey]; Fo=gF[okey]; good=cv&(np.abs(Io)>=Fo)
        a=np.abs(Io); okp=good&(a>0)
        box=lambda ax,txt: ax.text(0.03,0.97,txt,transform=ax.transAxes,va="top",fontsize=8,color=C["yellow"],
                                   bbox=dict(boxstyle="round,pad=0.4",facecolor=C["panel"],edgecolor=C["border"],alpha=0.9))
        if gate.get(okey,False) and okp.any():
            j=int(np.argmax(a[okp])); Aa=gA.get(okey,0.)
            Jg=a[okp][j]/(Aa*1e4) if Aa>0 else float("nan")
            par.append(f"Gate tunnelling current |I_G| = {a[okp][j]:.3e} A per cell at V = {V[okp][j]:.3f} V"
                       +(f"  (J_G = {Jg:.3e} A/cm²)" if Jg==Jg else ""))
            put("Gate current |I_G|,max (per cell)",float(a[okp][j]),"A","r")
            if Jg==Jg: put("Gate current density J_G,max",float(Jg),"A/cm²","r")
            if tkey==okey and okp.sum()>=3 and Aa>0:
                o=np.argsort(V[okp]); Vk=V[okp][o]; Jk=a[okp][o]/(Aa*1e4)
                for Vq in (0.5,1.0,-0.5,-1.0):
                    if Vk.min()<=Vq<=Vk.max():
                        Jq=float(10**np.interp(Vq,Vk,np.log10(Jk)))
                        par.append(f"J_G({Vq:+.1f} V) = {Jq:.3e} A/cm²"); put(f"J_G at {Vq:+.1f} V",Jq,"A/cm²","r")
        if gate.get(tkey,False) and not gate.get(okey,False) and okp.sum()>=3:
            n0=len(par)
            Vg=V[okp]; Ia=a[okp]
            sw=subthreshold_swing(Vg,Ia,floor=Fo[okp])
            if sw is not None:
                SS=sw["SS"]; par.append(f"Subthreshold swing SS = {SS:.1f} mV/dec (steepest decade, "
                                        f"{sw['V0']:.3g} … {sw['V1']:.3g} V)")
                put("Subthreshold swing SS",SS,"mV/dec","d")
            # drain-source voltage: observed terminal against the farthest other carrier terminal
            Vds=None; vapp=P.get("vapp")
            if vapp is not None:
                gd=dict(P["groups"])
                vk=lambda k: float(np.mean([vapp[c] for c in gd[k]]))
                oth=[k for k in gd if not gate.get(k,False) and k not in (okey,tkey)]
                if oth:
                    vo=vk(okey); vs=[vk(k) for k in oth]
                    Vds = vo-min(vs) if vo>=min(vs) else vo-max(vs)
            th=threshold_voltage(Vg,Ia,Vds)
            if th is not None:
                Vth=th["Vth"]; edge=th["edge"]
                how=("linear extrapolation at max g_m"+(f", V_DS/2 = {0.5*Vds*1e3:.0f} mV subtracted" if Vds else "")
                     if th["method"]=="lin" else f"saturation, √I_D extrapolation at V_DS = {Vds:.3g} V")
                par.append(f"V_th ({how}) = {Vth:.3f} V"+
                           ("  - still steepening at the sweep end: extend the sweep for a firm value" if edge else ""))
                par.append(f"g_m,max = {th['gm']:.3e} S per cell at V = {th['Vgm']:.3f} V")
                put("V_th (extrapolation)" if th["method"]=="lin" else "V_th (√I_D extrapolation, saturation)",
                    Vth,"V","d","still steepening at the sweep end" if edge else "")
                put("g_m,max (per cell)",th["gm"],"S","r")
                if draw:
                    aL.axvline(Vth,color=C["yellow"],lw=1,ls="--",alpha=0.7)
                    aL.text(Vth,0.98,f" V_th {Vth:.2f} V",color=C["yellow"],fontsize=8,va="top",
                            transform=aL.get_xaxis_transform())
            if wl:
                Icc=1e-7*wl; k=np.where((Ia[:-1]<Icc)&(Ia[1:]>=Icc)|(Ia[:-1]>=Icc)&(Ia[1:]<Icc))[0]
                if len(k):
                    k=k[0]; l0,l1=np.log(Ia[k]),np.log(Ia[k+1])
                    Vcc=Vg[k]+(Vg[k+1]-Vg[k])*(np.log(Icc)-l0)/(l1-l0)
                    par.append(f"V_th (constant current 100 nA x W/L = {Icc:.2e} A) = {Vcc:.3f} V")
                    put("V_th (constant current, 100 nA·W/L)",float(Vcc),"V","d")
            Ion,Ioff=Ia[-1],Ia[0]
            if abs(Vg[0])>abs(Vg[-1]): Ion,Ioff=Ioff,Ion
            par.append(f"I_on = {Ion:.3e} A, I_off = {Ioff:.3e} A per cell"+(f"  (I_on/I_off = {Ion/Ioff:.2e})" if Ioff>0 else ""))
            put("I_on (per cell)",float(Ion),"A","r"); put("I_off (per cell)",float(Ioff),"A","r")
            if Ioff>0: put("I_on / I_off",float(Ion/Ioff),"","r")
            if draw and len(par)>n0: box(aS,"\n".join(p.split("  - ")[0] for p in par[n0:n0+2]))
        Aok_cm2=gA.get(okey,0.)*1e4
        if tkey==okey and Aok_cm2>0 and not gate.get(okey,False):
            J=Io/Aok_cm2
            fwd=good&(J>1e-20)
            dio=diode_ideality(V[fwd],J[fwd],T=P.get("T") or 300.,floor=(Fo/Aok_cm2)[fwd])
            if dio is not None and 0.8<dio["n"]<4.:
                n_id,J0=dio["n"],dio["J0"]
                par.append(f"Diode ideality n = {n_id:.3f}, J0 = {J0:.2e} A/cm² (straight part {dio['V0']:.3g} … "
                           f"{dio['V1']:.3g} V, kT/q at {P.get('T') or 300.:g} K)")
                put("Diode ideality factor n",float(n_id),"","d"); put("Saturation current density J_0",float(J0),"A/cm²","r")
                if draw: box(aS,f"n = {n_id:.3f}\nJ₀ = {J0:.2e} A/cm²")
        # output characteristic of a transistor: Early voltage
        if tkey==okey and not gate.get(okey,False) and len(P["groups"])>=3:
            ev=early_voltage(V,Io,cv)
            if ev is not None and ev["VA"]<1e5:
                par.append(f"Early voltage V_A = {ev['VA']:.3g} V (output conductance g_o = {ev['go']:.3e} S per cell; "
                           f"straight line over {ev['V0']:.3g} … {ev['V1']:.3g} V)")
                put("Early voltage V_A",float(ev["VA"]),"V","p"); put("Output conductance g_o (per cell)",float(ev["go"]),"S","r")
                if draw:
                    xv=np.linspace(V.min(),V.max(),50); sc=getattr(aL,"_iv_sc",None) or 1.
                    aL.plot(xv,(ev["a"]+ev["b"]*xv)/sc,color=C["yellow"],lw=1,ls=":",
                            label=f"V_A = {ev['VA']:.3g} V (line meets I = 0 at -V_A)")
        # breakdown
        mdl=P.get("models")
        aval=mdl is not None and bool(int(mdl)&M_II)
        if Aok_cm2>0 and not gate.get(okey,False) and np.max(np.abs(V))>=3.:
            Ja=np.abs(Io)/Aok_cm2                    # (failed points: their partial state)
            Vbd=None; how=""
            if aval:
                Vbd,how=avalanche_bv(V,Ja,cv,thr=bv,floor=np.asarray(Fo)/Aok_cm2)
                if Vbd is not None:
                    par.append(f"Avalanche breakdown BV = {abs(Vbd):.4g} V ({how}; impact ionisation on)")
                    put("Breakdown voltage BV (avalanche)",float(abs(Vbd)),"V","p")
                else:
                    Vm=float(V[np.argmax(np.abs(V))])
                    par.append(f"No avalanche breakdown up to V = {Vm:.4g} V (impact ionisation on)")
                    put("Breakdown voltage BV (avalanche)",f"> {abs(Vm):.4g} V","V","")
            elif bv>0:
                for k in range(1,len(Ja)):
                    if good[k] and good[k-1] and Ja[k-1]>1e-30 and Ja[k]/Ja[k-1]>10. and Ja[k]>bv: Vbd=V[k]; break
                if Vbd is None:
                    for k in range(len(Ja)):
                        if good[k] and Ja[k]>bv: Vbd=V[k]; break
                if Vbd is not None:
                    par.append(f"Current knee at V = {Vbd:.2f} V (|J| > {bv:g} A/cm²; heuristic - impact ionisation "
                               f"is off: Solver page)")
                    put(f"Current knee (|J| > {bv:g} A/cm², avalanche off)",float(Vbd),"V","p")
            if draw and Vbd is not None:
                for ax in (aL,aS): ax.axvline(Vbd,color="#ff4444",lw=2,ls="--",alpha=0.8)
                aL.text(Vbd,0.98,f" BV {abs(Vbd):.4g} V" if aval else f" knee {Vbd:.3g} V",
                        color="#ff6666",fontsize=8,va="top",transform=aL.get_xaxis_transform())
        # Gummel plot of a BJT: gain and transit frequency
        if bj is not None:
            Ic=bj["Ic"]; beta=bj["beta"]; k=int(np.nanargmax(beta))
            par.append(f"Current gain β = I_C/I_B: {beta[k]:.1f} at most (I_C = {Ic[k]:.3e} A per cell), "
                       f"{beta[-1]:.1f} at I_C = {Ic[-1]:.3e} A")
            put("Current gain β,max",float(beta[k]),"","p"); put("I_C at β,max (per cell)",float(Ic[k]),"A","r")
            hk=np.where((np.arange(len(beta))>k)&(beta<0.5*beta[k]))[0]
            if len(hk):
                par.append(f"β halves (high injection, Kirk effect, series resistance) by I_C = {Ic[hk[0]]:.3e} A")
                put("I_C where β has halved (per cell)",float(Ic[hk[0]]),"A","r")
            fT=bj["fT"]; IcT=bj["IcT"]
            if np.isfinite(fT).any():
                j=int(np.nanargmax(fT)); AE=bj["AE"]
                Jc=f", J_C = {IcT[j]/(AE*1e4):.3e} A/cm² over the {bj['emit']} contact" if AE>0 else ""
                par.append(f"f_T,max = {fT[j]/1e9:.3g} GHz at I_C = {IcT[j]:.3e} A{Jc} (quasi-static ΔI_C / 2π ΔQ)")
                put("Transit frequency f_T,max",float(fT[j]),"Hz","p","still rising at the sweep end" if j==len(fT)-1 else "")
                put("I_C at f_T,max (per cell)",float(IcT[j]),"A","r")
                if AE>0: put("J_C at f_T,max",float(IcT[j]/(AE*1e4)),"A/cm²","r")
                if j<len(fT)-1 and np.nanmin(fT[j:])<0.7*fT[j]:
                    par.append("   past the f_T peak the base widens into the collector (Kirk effect) and "
                               "high injection sets in")
                elif j==len(fT)-1:
                    par.append("   f_T still rising at the sweep end - extend the sweep to see its peak")
        self._iv_params_mos(P,par,aL,put)

    # ── MOSFET on-resistance and capacitances of a sweep record ──
    @staticmethod
    def _cell_area(P):
        """Footprint of the simulated cell (its x-z face, cm2), 0 if unknown."""
        L=P.get("L")
        try: return float(L[0])*float(L[2])*1e-14 if L else 0.
        except Exception: return 0.
    def _cap_scale(self,P):
        """F per cell -> the shown unit: pF of the die (active area set), nF/cm2 of
        the cell footprint, or pF per cell."""
        Afp=self._cell_area(P); ar=float((P.get("power") or {}).get("area",0.) or 0.)
        if Afp>0 and ar>0: return ar*1e-2/Afp*1e12,f"pF, die {ar:g} mm²"
        if Afp>0: return 1e9/Afp,"nF/cm²"
        return 1e12,"pF per cell"
    def _iv_params_mos(self,P,par,aL,put):
        V,cv,gI,gF,gate=P["V"],P["cv"],P["gI"],P["gF"],P["gate"]
        tkey,okey=P["tkey"],P["okey"]; vapp=P.get("vapp"); gd=dict(P["groups"])
        Afp=self._cell_area(P); pw=P.get("power") or {}
        ar=float(pw.get("area",0.) or 0.); rsp=float(pw.get("rsp",0.) or 0.); rpkg=float(pw.get("rpkg",0.) or 0.)
        vk=(lambda k: float(np.mean([vapp[c] for c in gd[k]]))) if vapp else None
        gates=[k for k in gd if gate.get(k)]
        def ron_out(R,how):
            """R_DS(on) per cell (ohm) -> text lines and table entries (specific, die)."""
            par.append(f"R_DS(on) = {R:.4g} Ω per cell ({how})"); put("R_DS(on) (per cell)",float(R),"Ω","r")
            if Afp>0:
                Rsp=R*Afp*1e3                                  # mOhm cm2
                par.append(f"   specific R_on,sp = {Rsp:.4g} mΩ·cm² (cell footprint {Afp*1e8:.4g} µm²)"
                           +(f"; + {rsp:g} outside = {Rsp+rsp:.4g} mΩ·cm²" if rsp>0 else ""))
                put("R_on,sp (cell)",float(Rsp),"mΩ·cm²","r")
                if ar>0:
                    Rd=(Rsp+rsp)/(ar*1e-2)+rpkg                # mOhm
                    par.append(f"   die R_DS(on) = {Rd:.4g} mΩ (active area {ar:g} mm²"+(f", package {rpkg:g} mΩ" if rpkg>0 else "")+")")
                    put("R_DS(on) (die)",float(Rd),"mΩ","r")
        # output curve (drain swept from ~0 with the gate on): slope at V_DS -> 0
        if tkey==okey and gates and not gate.get(tkey) and vk is not None and len(V)>=2:
            src=[k for k in gd if k!=tkey and not gate.get(k)]
            if src:
                V0=float(np.mean([vk(k) for k in src])); Vgs=float(np.mean([vk(k) for k in gates]))-V0
                span=float(np.nanmax(np.abs(V-V0)))
                if abs(Vgs)>=0.1 and span>0 and float(np.nanmin(np.abs(V-V0)))<=0.2*span:
                    r=rdson_lin(V,gI[okey],cv&(np.abs(gI[okey])>=gF[okey]),V0=V0)
                    if r is not None and r[0]>0 and np.isfinite(r[0]):
                        ron_out(r[0],f"slope of the output curve at V_DS → 0, {r[1]} points, V_GS = {Vgs:g} V"
                                     +(f", T = {P['T']:g} K" if P.get("T") else ""))
        # transfer curve at a small drain voltage: V_DS / I_D at the highest gate voltage
        if gate.get(tkey) and not gate.get(okey) and vk is not None:
            src=[k for k in gd if k not in (tkey,okey) and not gate.get(k)]
            ok=cv&(np.abs(gI[okey])>=gF[okey])&(np.abs(gI[okey])>0)
            if src and ok.any():
                Vds=vk(okey)-float(np.mean([vk(k) for k in src]))
                j=int(np.argmax(np.where(ok,np.abs(V),-1.)))
                if 0<abs(Vds)<=2.:
                    ron_out(abs(Vds/gI[okey][j]),f"V_DS / I_D at V_DS = {Vds:g} V, V_G = {V[j]:g} V"
                                                 +(f", T = {P['T']:g} K" if P.get("T") else ""))
        # capacitances (quasi-static C-V)
        R=P["R"]; cap=P.get("cap")
        if "K" not in R or cap is None: return
        cs=cv_curves(cap,R["K"]); ok=cv&np.all(np.isfinite(np.asarray(R["K"]).reshape(len(V),-1)),axis=1) if len(V) else cv
        if not ok.any(): return
        fac,un=self._cap_scale(P)
        meet=np.asarray(R.get("capm",[]),float); rec=np.asarray(R.get("capr",[]),float); neu=np.asarray(R.get("capn",[]),float)
        srcv=None
        if cap.get("kind")=="mos" and vk is not None:
            src=[c for c in cap["groups"][2][1]]; srcv=float(np.mean([vapp[c] for c in src]))
        V0=srcv if srcv is not None else float(V[ok][0])
        o=np.argsort(np.abs(V[ok]-V0)); Vs=V[ok][o]; j0,j1=0,len(Vs)-1
        def at(name,j): return float(cs[name][ok][o][j])
        names=["C_iss","C_oss","C_rss"] if cap.get("kind")=="mos" else ["C"]
        for nm in names:
            a,b=at(nm,j0),at(nm,j1)
            par.append(f"{nm} = {a*fac:.4g} {un} at V = {Vs[j0]:g} V, {b*fac:.4g} {un} at {Vs[j1]:g} V")
            put(f"{nm} at the sweep end",float(b*fac),un,"r"); put(f"{nm} at the sweep start",float(a*fac),un,"r")
        if cap.get("kind")=="mos":
            m=oss_metrics(Vs,cs["C_oss"][ok][o],V0=V0)
            if m is not None and abs(Vs[0]-V0)<=0.02*max(abs(Vs[-1]-V0),1e-9):
                Vr=m["u"][-1]
                par.append(f"Output charge from 0 to {Vr:g} V: Q_oss = {m['Q'][-1]*fac:.4g} {un}·V, "
                           f"E_oss = {m['E'][-1]*fac:.4g} {un}·V², C_o(tr) = {m['Ctr'][-1]*fac:.4g} {un}, "
                           f"C_o(er) = {m['Cer'][-1]*fac:.4g} {un}")
                put("C_o(tr) (same charging time)",float(m["Ctr"][-1]*fac),un,"r")
                put("C_o(er) (same stored energy)",float(m["Cer"][-1]*fac),un,"r")
        bad=int(np.sum(meet[ok]>0)) if len(meet)==len(V) else 0
        q=[]
        if len(rec)==len(V) and np.isfinite(rec[ok]).any(): q.append(f"reciprocity C_gd/C_dg within {np.nanmax(rec[ok]):.1e}")
        if len(neu)==len(V) and np.isfinite(neu[ok]).any(): q.append(f"charge conservation {np.nanmax(neu[ok]):.1e}")
        par.append("   quasi-static capacitances ("+", ".join(q)+")"+
                   (f"; at {bad} points a terminal's domain touches another (a channel is on): the split of "
                    "its charge is approximate" if bad else "; off state everywhere: exact at low frequency"))
    def _plot_cv_panel(self,ax,P,PP):
        """Capacitance-voltage curves of the last sweep and of pinned sweeps (log axis)."""
        cols={"C_iss":"#38bdf8","C_oss":"#4ade80","C_rss":"#f472b6","C":"#38bdf8"}
        un=None; tk_=None
        def draw(Q,style,col=None,pref=""):
            nonlocal un,tk_
            R=Q["R"]; cap=Q.get("cap")
            if "K" not in R or cap is None or not len(Q["V"]): return
            fac,u=self._cap_scale(Q); un=un or u; tk_=tk_ or Q["tkey"]
            for k,y in cv_curves(cap,R["K"]).items():
                if k not in cols: continue
                y=np.abs(np.asarray(y,float))*fac; m=Q["cv"]&np.isfinite(y)&(y>0)
                if m.any(): ax.semilogy(Q["V"][m],y[m],color=col or cols[k],label=pref+k,**style)
        if P is not None: draw(P,dict(lw=2,marker="o",ms=3))
        for p,Q in PP: draw(Q,dict(lw=1.4,ls="--",marker="o",ms=2.5),p["color"],f"{p['name']}: ")
        sax(ax,f"V({tk_ or ''}) (V)",f"C ({un or 'pF'})","Capacitances (quasi-static)")
        if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=7)

    def _plot_bjt_panel(self,ax,P,bj,bjp):
        """β (left axis) and f_T (right axis) against I_C, log scale."""
        a2=ax.twinx(); anyft=False; Ic_all=[]
        def draw(g,col,ls,lab,lw):
            nonlocal anyft
            ok=g["Ic"]>0
            ax.semilogx(g["Ic"][ok],g["beta"][ok],color=col,lw=lw,ls=ls,marker="o",ms=2.5,label=f"β {lab}")
            Ic_all.extend(list(g["Ic"][ok]))
            f=g["fT"]; IT=g["IcT"]; okf=np.isfinite(f)&(f>0)&(IT>0)
            if okf.any():
                anyft=True
                a2.semilogx(IT[okf],f[okf]/1e9,color=col,lw=lw,ls=":" if ls=="-" else "-.",label=f"f_T {lab}")
                j=int(np.nanargmax(np.where(okf,f,-1.)))
                a2.plot([IT[j]],[f[j]/1e9],marker="*",ms=11,color=col,ls="none")
        if bj is not None: draw(bj,C["green"],"-","(last sweep)",2.)
        for p,g in bjp:
            if g is not None: draw(g,p["color"],"--",p["name"],1.5)
        if bj is not None and np.isfinite(bj["fT"]).any():
            j=int(np.nanargmax(bj["fT"]))
            ax.axvline(bj["IcT"][j],color=C["yellow"],lw=1,ls="--",alpha=0.7)
            ax.text(bj["IcT"][j],0.98,f" f_T,max {bj['fT'][j]/1e9:.3g} GHz",color=C["yellow"],fontsize=8,va="top",
                    transform=ax.get_xaxis_transform())
        sax(ax,"I_C (A per cell)","β = I_C / I_B","BJT: gain β (left axis) and f_T (right axis) vs I_C")
        a2.set_ylabel("f_T (GHz, quasi-static)" if anyft else "f_T: no stored-charge data",fontsize=8,color=C["orange"])
        a2.tick_params(labelsize=7,colors=C["orange"])
        if anyft: a2.set_ylim(bottom=0)
        ax.set_ylim(bottom=0)
        h1,l1=ax.get_legend_handles_labels(); h2,l2=a2.get_legend_handles_labels()
        if h1 or h2: ax.legend(h1+h2,l1+l2,fontsize=6,loc="lower left",framealpha=0.85)

    def _vtc_params(self,P,par,vals=None):
        """Inverter parameters of a sweep with a floating output (a voltage
        transfer curve): V_M, gain, V_OH/V_OL, V_IL/V_IH, noise margins and
        the peak supply current - text into par, numbers into vals."""
        def put(k,v,u="",c="d",note=""):
            if vals is not None: vals[k]=(v,u,c,note)
        V,cv,gI,okey=P["V"],P["cv"],P["gI"],P["okey"]
        Vf=np.asarray(P["R"]["Vf"],float)
        ok=cv&np.isfinite(Vf)
        Vi,idx=np.unique(V[ok],return_index=True); Vo=Vf[ok][idx]
        r=dict(Vi=Vi,Vo=Vo,g=None,VM=None,VIL=None,VIH=None)
        if len(Vi)>=3:
            g=np.gradient(Vo,Vi); r["g"]=g
            d_=Vo-Vi; k=np.where(np.diff(np.sign(d_))!=0)[0]
            if len(k):
                k=k[0]; VM=Vi[k]+(Vi[k+1]-Vi[k])*d_[k]/(d_[k]-d_[k+1]); r["VM"]=VM
                par.append(f"Switching threshold V_M = {VM:.3f} V"); put("Switching threshold V_M",float(VM),"V","d")
            gi=int(np.argmax(np.abs(g))); par.append(f"Max |gain| = {abs(g[gi]):.1f} at V_in = {Vi[gi]:.3f} V")
            put("Max |gain| dV_out/dV_in",float(abs(g[gi])),"","p")
            VOH,VOL=(Vo[0],Vo[-1]) if Vo[0]>Vo[-1] else (Vo[-1],Vo[0])
            par.append(f"V_OH = {VOH:.4f} V, V_OL = {VOL:.4f} V")
            put("Output high V_OH",float(VOH),"V","d"); put("Output low V_OL",float(VOL),"V","d")
            c=np.where(np.diff(np.sign(g+1.))!=0)[0]
            if len(c)>=2:
                f=lambda j:Vi[j]+(Vi[j+1]-Vi[j])*(-1.-g[j])/(g[j+1]-g[j])
                VIL,VIH=f(c[0]),f(c[-1]); r["VIL"],r["VIH"]=VIL,VIH
                par.append(f"V_IL = {VIL:.3f} V, V_IH = {VIH:.3f} V (gain = -1)")
                par.append(f"Noise margins NM_L = {VIL-VOL:.3f} V, NM_H = {VOH-VIH:.3f} V")
                put("Input low V_IL (gain = -1)",float(VIL),"V","d"); put("Input high V_IH (gain = -1)",float(VIH),"V","d")
                put("Noise margin NM_L",float(VIL-VOL),"V","d"); put("Noise margin NM_H",float(VOH-VIH),"V","d")
        Ia=np.abs(gI[okey])[cv]
        if len(Ia):
            j=int(np.argmax(Ia)); par.append(f"Peak |I({okey})| = {Ia[j]:.3e} A per cell at V_in = {V[cv][j]:.3f} V")
            put(f"Peak supply current |I| (per cell)",float(Ia[j]),"A","r")
        return r

    def _plot_vtc(self,fig,P,par):
        V,cv,gI,gF,gate=P["V"],P["cv"],P["gI"],P["gF"],P["gate"]
        tkey,fkey,okey=P["tkey"],P["fkey"],P["okey"]
        Vf=np.asarray(P["R"]["Vf"],float)
        gs=GridSpec(1,2,figure=fig,wspace=0.45)
        aT=fig.add_subplot(gs[0]); aI=fig.add_subplot(gs[1])
        aT.set_facecolor(C["bg"]); aI.set_facecolor(C["bg"])
        ok=cv&np.isfinite(Vf)
        r=self._vtc_params(P,par)
        Vi,Vo,g=r["Vi"],r["Vo"],r["g"]
        aT.plot(V[ok],Vf[ok],color=C["green"],lw=2,marker="o",ms=3,label=f"V({fkey})")
        if (~cv).any(): aT.plot(V[~cv],Vf[~cv],color=C["red"],marker="x",ls="none",ms=6,label="not converged")
        if len(V): aT.plot([V.min(),V.max()],[V.min(),V.max()],color=C["sub"],ls=":",lw=1,label="V_out = V_in")
        if g is not None:
            a2=aT.twinx()
            a2.plot(Vi,g,color=C["orange"],lw=1.2,ls="--",label="gain")
            a2.set_ylabel("gain dV_out/dV_in",fontsize=8,color=C["orange"]); a2.tick_params(labelsize=7,colors=C["orange"])
            if r["VM"] is not None:
                VM=r["VM"]
                aT.axvline(VM,color=C["yellow"],lw=1,ls="--",alpha=0.8)
                aT.text(VM,max(Vo),f" V_M = {VM:.3f} V",color=C["yellow"],fontsize=8,va="top")
            if r["VIL"] is not None:
                for vv in (r["VIL"],r["VIH"]): aT.axvline(vv,color=C["sub"],lw=0.8,ls=":")
        aT.legend(fontsize=7,loc="center left")
        sax(aT,f"V({tkey}) (V)",f"V({fkey}) (V)","Voltage transfer curve (output floating, I = 0)")
        for n,k in enumerate([k for k in gI if not gate[k] and k!=fkey]):
            Ic=np.abs(gI[k]); okk=cv&(Ic>=gF[k])&(Ic>0)
            if okk.any():
                aI.semilogy(V[okk],Ic[okk],color=TCOLS[n%len(TCOLS)],lw=2.2 if k==okey else 1.2,
                            marker="o" if k==okey else None,ms=3,label=f"|I| {k}")
        if np.any(gF[okey]>0): aI.semilogy(V,np.maximum(gF[okey],1e-300),color=C["sub"],lw=0.8,ls=":",label="resolution")
        aI.legend(fontsize=7); sax(aI,f"V({tkey}) (V)","|I| (A per cell)","Supply / terminal currents")

    # ─── PARAMETER TABLE ───────────────────────────────────────
    def _sweep_vals(self,d,P=None):
        """The parameter table's numbers for one sweep record (cached on
        pinned records, which never change)."""
        if P is None: P=self._iv_prep(d)
        vals={}; par=[]
        try:
            if P["vtc"]: self._vtc_params(P,par,vals)
            else: self._iv_params(P,par,None,None,self._bjt_curves(P),vals)
        except Exception:
            self._log("parameter table: "+traceback.format_exc().strip().splitlines()[-1])
        Io=np.asarray(P["gI"][P["okey"]],float); ok=P["cv"]&np.isfinite(Io)
        if ok.any():
            j=int(np.where(ok)[0][-1])
            vals[f"|I_out| at the sweep end (per cell)"]=(float(abs(Io[j])),"A","r","")
        return vals,P

    def _ptab_cols(self):
        """[(name, colour, prepared record, values)] of the last sweep and the
        pinned sweeps the table shows."""
        out=[]
        allp=bool(self.ptab_all.get())
        for p in self.pins:
            if not (allp or p.get("show",True)): continue
            if "_vals" not in p: p["_vals"],p["_P"]=self._sweep_vals(p["d"])
            out.append((p["name"],p["color"],p["_P"],p["_vals"]))
        d=self.ivd
        if d is not None and len(d["R"]["V"]):
            if "_ptab" not in d: d["_ptab"]=self._sweep_vals(d)        # (a new sweep is a new record)
            vals,P=d["_ptab"]
            out.append(("Last sweep",C["green"],P,vals))
        return out

    @staticmethod
    def _ptab_fmt(v,u):
        """A table value with an SI prefix where that reads better."""
        if isinstance(v,str): return v
        if v is None or not np.isfinite(v): return "–"
        if u in ("A","S","Hz"):
            a=abs(v)
            if a==0: return f"0 {u}"
            for f_,pre in ((1e12,"T"),(1e9,"G"),(1e6,"M"),(1e3,"k"),(1.,""),(1e-3,"m"),(1e-6,"µ"),(1e-9,"n"),
                           (1e-12,"p"),(1e-15,"f"),(1e-18,"a")):
                if a>=f_*0.99995: return f"{v/f_:.4g} {pre}{u}"
            return f"{v:.3e} {u}"
        if u=="A/cm²": return f"{v:.3e} {u}"
        if u=="V": return f"{v:.4g} V"
        if u: return f"{v:.4g} {u}"
        return f"{v:.4g}"

    @classmethod
    def _ptab_diff(cls,v,r,u,how):
        """The comparison of v with the reference value r: a difference
        (mV for small voltage differences), with per cent, or a ratio."""
        if isinstance(v,str) or isinstance(r,str) or v is None or r is None: return ""
        if not (np.isfinite(v) and np.isfinite(r)) or not how: return ""
        if how=="r":
            if r==0 or v/r<=0: return ""
            q=v/r; return f"×{q:.3g}" if 1e-3<=q<1e4 else f"×{q:.2e}"
        dv=v-r
        if u=="V" and abs(dv)<1.: txt=f"{dv*1e3:+.4g} mV"
        elif u in ("A","S","Hz"): txt=("+" if dv>=0 else "")+cls._ptab_fmt(dv,u)
        elif u: txt=f"{dv:+.4g} {u}"
        else: txt=f"{dv:+.4g}"
        if how=="p" and r!=0: txt+=f" ({100.*dv/abs(r):+.3g}%)"
        return txt

    def _ptab_rows(self):
        """Header, rows of display text and the raw table (for Copy and CSV)."""
        cols=self._ptab_cols()
        names=[c[0] for c in cols]
        ref=self.ptab_ref.get()
        if ref not in names: ref=names[0] if names else ""
        ri=names.index(ref) if ref in names else -1
        mode=self.ptab_mode.get()
        info=[]
        for nm,col,P,vals in cols:
            V=P["V"]; n=len(V); nc=int(np.sum(P["cv"]))
            sw=f"V({P['tkey']}) {V.min():.3g} … {V.max():.3g} V" if n else P["tkey"]
            if P["fkey"]: sw+=f", {P['fkey']} open"
            T=P.get("T"); mdl=P.get("models")
            if mdl is None: ml="-"
            else:                       # relative to the Solver page's defaults: short, and shows what differs
                mdl=int(mdl); mn=self.MODEL_NAMES
                add=[v for b,v in mn.items() if mdl&b and not M_DEFAULT&b]
                rem=[v for b,v in mn.items() if M_DEFAULT&b and not mdl&b]
                if len(rem)>2: ml=", ".join(v for b,v in mn.items() if mdl&b) or "none"
                else: ml="default"+(" + "+", ".join(add) if add else "")+(" − "+", ".join(rem) if rem else "")
            info.append((P["tname"] or "-",sw,P["okey"],"-" if T is None else f"{T:g} K",ml,f"{nc}/{n}"))
        keys=[]
        for _,_,_,vals in cols:
            for k in vals:
                if k not in keys: keys.append(k)
        rows=[]
        for t,lab in enumerate(("Device","Sweep","Observed terminal","Temperature","Physics models","Converged points")):
            rows.append(("info",lab,"",[i[t] for i in info],[i[t] for i in info]))
        for k in keys:
            ent=[c[3].get(k) for c in cols]
            u=next((e[1] for e in ent if e is not None),"")
            how=next((e[2] for e in ent if e is not None and e[2]),"")
            rv=ent[ri][0] if ri>=0 and ent[ri] is not None else None
            disp=[]; raw=[]
            for j,e in enumerate(ent):
                if e is None: disp.append("–"); raw.append(""); continue
                v,_,_,note=e
                txt=self._ptab_fmt(v,u)+(" *" if note else "")
                raw.append(v)
                if j!=ri and mode!="Values":
                    dtx=self._ptab_diff(v,rv,u,how)
                    if mode=="Differences only": txt=dtx or txt
                    elif dtx: txt=f"{txt}   ({dtx})"
                disp.append(txt)
            rows.append(("par",k,u,disp,raw,ent))
        return cols,names,ri,rows

    _PTAB_HELP=("Parameters extracted from each sweep (as in the I-V tab's text), side by side. Differences are "
                "taken against the reference column: voltages in mV or V, currents and frequencies as ratios "
                "(×), gain and breakdown also in per cent. * = see the I-V tab's note (e.g. still rising at the "
                "sweep end). Pin a sweep (I-V tab) to add a column.")
    def _ptab_show(self):
        """Table…: the parameter table where it was last (under the plots by default)."""
        if self._ptab_host=="window": self._ptab_win()
        else: self._ptab_docked()
    def _ptab_clear(self):
        """Take the table out of where it is shown now."""
        if self._ptab_host=="dock":
            for w in self._ptab_dock.winfo_children(): w.destroy()
            try: self.iv_pw.forget(self._ptab_dock)
            except tk.TclError: pass
        top=self._ptab_top
        if top is not None and top.winfo_exists(): top.destroy()
        self._ptab_top=None; self._ptab_host=None; self._ptab_tv=None
    def _ptab_docked(self):
        """The table in the I-V tab, under the plots (a bar between them resizes)."""
        if self._ptab_host=="dock" and self._ptab_tv is not None and self._ptab_tv.winfo_exists():
            self._ptab_fill(); return
        self._ptab_clear()
        self.iv_pw.add(self._ptab_dock,weight=2); self._ptab_host="dock"
        self._ptab_build(self._ptab_dock,docked=True)
        try:                                            # the plots keep about 3/5 of the tab
            self.update_idletasks(); self.iv_pw.sashpos(0,int(0.6*self.iv_pw.winfo_height()))
        except tk.TclError: pass
        self._ptab_fill()
    def _ptab_win(self):
        top=self._ptab_top
        if top is not None and top.winfo_exists():
            top.deiconify(); top.lift(); self._ptab_fill(); return
        self._ptab_clear()
        top=tk.Toplevel(self); top.title("Sweep parameters - last sweep and pinned sweeps"); top.configure(bg=C["panel"])
        top.transient(self); self._ptab_top=top; self._ptab_host="window"
        try: top.geometry(f"1000x520+{self.winfo_rootx()+90}+{self.winfo_rooty()+90}")
        except Exception: pass
        self._ptab_build(top,docked=False)
        self._ptab_fill()
    def _ptab_build(self,top,docked):
        """The table's controls in `top` (the dock under the plots or a window)."""
        if docked:
            hf=tk.Frame(top,bg=C["panel"]); hf.pack(fill=tk.X,padx=8,pady=(4,0))
            lb=tk.Label(hf,text="Sweep parameters",bg=C["panel"],fg=C["accent"],font=self.F["uib"],anchor="w")
            lb.pack(side=tk.LEFT); Tip(lb,self._PTAB_HELP,self.F["small"])
            b=self._btn(hf,"✕",self._ptab_clear,bg=C["border"]); b.pack(side=tk.RIGHT,padx=2)
            Tip(b,"Close the table (Table… opens it again)",self.F["small"])
            b=self._btn(hf,"⇱",self._ptab_win,bg=C["border"]); b.pack(side=tk.RIGHT,padx=2)
            Tip(b,"Move the table into a window of its own",self.F["small"])
        else:
            tk.Label(top,text=self._PTAB_HELP,bg=C["panel"],fg=C["sub"],font=self.F["small"],justify="left",
                     anchor="w",wraplength=960).pack(fill=tk.X,padx=10,pady=(8,2))
        cf=tk.Frame(top,bg=C["panel"]); cf.pack(fill=tk.X,padx=8,pady=2)
        tk.Label(cf,text="Reference",bg=C["panel"],fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT,padx=(2,2))
        self.ptab_rcb=ttk.Combobox(cf,textvariable=self.ptab_ref,values=[],state="readonly",width=28,font=self.F["ui"])
        self.ptab_rcb.pack(side=tk.LEFT,padx=2); self.ptab_rcb.bind("<<ComboboxSelected>>",lambda e:self._ptab_fill())
        tk.Label(cf,text="Show",bg=C["panel"],fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT,padx=(10,2))
        cb=ttk.Combobox(cf,textvariable=self.ptab_mode,values=["Values","Values and differences","Differences only"],
                        state="readonly",width=22,font=self.F["ui"])
        cb.pack(side=tk.LEFT,padx=2); cb.bind("<<ComboboxSelected>>",lambda e:self._ptab_fill())
        self._check(cf,"Hidden pins too",self.ptab_all,self._ptab_fill)
        lf=tk.Frame(top,bg=C["panel"]); lf.pack(fill=tk.BOTH,expand=True,padx=8,pady=2)
        tv=ttk.Treeview(lf,columns=("u",),show="tree headings",height=6 if docked else 16,selectmode="extended")
        vs=ttk.Scrollbar(lf,orient="vertical",command=tv.yview); hs=ttk.Scrollbar(lf,orient="horizontal",command=tv.xview)
        tv.configure(yscrollcommand=vs.set,xscrollcommand=hs.set)
        tv.grid(row=0,column=0,sticky="nsew"); vs.grid(row=0,column=1,sticky="ns"); hs.grid(row=1,column=0,sticky="ew")
        lf.rowconfigure(0,weight=1); lf.columnconfigure(0,weight=1)
        tv.tag_configure("info",foreground=C["sub"]); tv.tag_configure("odd",background=C["oddrow"])
        self._ptab_tv=tv
        bf=tk.Frame(top,bg=C["panel"]); bf.pack(fill=tk.X,padx=8,pady=(4,6 if docked else 8))
        self._btn(bf,"Copy (tab-separated)",self._ptab_copy).pack(side=tk.LEFT,padx=3)
        self._btn(bf,"Export CSV…",self._ptab_csv,bg=C["border"]).pack(side=tk.LEFT,padx=3)
        self._btn(bf,"Pins…",self._pins_win,bg=C["border"]).pack(side=tk.LEFT,padx=3)
        self.ptab_note=tk.Label(bf,text="",bg=C["panel"],fg=C["sub"],font=self.F["small"],anchor="w")
        self.ptab_note.pack(side=tk.LEFT,padx=8,fill=tk.X,expand=True)
        if not docked:
            self._btn(bf,"Close",self._ptab_clear,bg=C["border"]).pack(side=tk.RIGHT,padx=3)
            b=self._btn(bf,"Under the plots",self._ptab_docked,bg=C["border"]); b.pack(side=tk.RIGHT,padx=3)
            Tip(b,"Put the table back in the I-V tab, under the plots",self.F["small"])

    def _ptab_fill(self):
        tv=self._ptab_tv
        if tv is None or not tv.winfo_exists(): return
        cols,names,ri,rows=self._ptab_rows()
        self.ptab_rcb.configure(values=names)
        if names and self.ptab_ref.get() not in names: self.ptab_ref.set(names[ri if ri>=0 else 0])
        ids=[f"c{j}" for j in range(len(cols))]
        tv.configure(columns=["u"]+ids)
        tv.heading("#0",text="Parameter",anchor="w"); tv.column("#0",width=310,minwidth=160,stretch=False)
        tv.heading("u",text="Unit"); tv.column("u",width=62,minwidth=40,anchor="center",stretch=False)
        wid=200 if self.ptab_mode.get()=="Values and differences" else 130
        for j,(nm,col,_,_) in enumerate(cols):
            tv.heading(ids[j],text=("★ " if j==ri else "")+nm)
            tv.column(ids[j],width=wid,minwidth=80,anchor="w",stretch=True)
        for it in tv.get_children(): tv.delete(it)
        k=0
        for row in rows:
            kind,lab,u,disp=row[0],row[1],row[2],row[3]
            tags=("info",) if kind=="info" else (("odd",) if k%2 else ())
            if kind!="info": k+=1
            tv.insert("","end",text=lab,values=[u]+disp,tags=tags)
        npar=sum(1 for r in rows if r[0]=="par")
        if not cols:
            self.ptab_note.config(text="No sweep yet: run one (↔ Sweep, F6) and pin it, or pin several to compare.")
        else:
            self.ptab_note.config(text=f"{len(cols)} sweep{'s' if len(cols)!=1 else ''}, {npar} parameters"
                                       +(f" · reference: {names[ri]}" if ri>=0 and len(cols)>1 else ""))

    def _ptab_table(self):
        """The table as rows of raw values (numbers in base units) with the
        comparison against the reference: for Copy and the CSV file."""
        cols,names,ri,rows=self._ptab_rows()
        hdr=["Parameter","Unit"]+names
        others=[j for j in range(len(names)) if j!=ri] if ri>=0 else []
        hdr+=[f"{names[j]} vs {names[ri]}" for j in others]
        out=[hdr]
        for row in rows:
            if row[0]=="info": out.append([row[1],""]+[str(x) for x in row[4]]+[""]*len(others)); continue
            _,lab,u,disp,raw,ent=row
            line=[lab,u]+[("%.6g"%x if isinstance(x,float) else str(x)) for x in raw]
            rv=ent[ri][0] if ri>=0 and ent[ri] is not None else None
            for j in others:
                e=ent[j]
                line.append(self._ptab_diff(e[0],rv,u,e[2]) if e is not None and rv is not None else "")
            out.append(line)
        return out

    def _ptab_copy(self):
        t=self._ptab_table()
        txt="\n".join("\t".join(str(x) for x in r) for r in t)
        self.clipboard_clear(); self.clipboard_append(txt)
        self.ptab_note.config(text=f"Copied {len(t)-1} rows - paste into a spreadsheet")
    def _ptab_csv(self):
        p=filedialog.asksaveasfilename(defaultextension=".csv",filetypes=[("CSV","*.csv")],parent=self._ptab_top or self,
                                       initialfile="sweep_parameters.csv")
        if not p: return
        import csv
        with open(p,"w",newline="",encoding="utf-8") as f: csv.writer(f).writerows(self._ptab_table())
        self.sv.set(f"Parameter table → {p}"); self._log(f"Parameter table exported to {p}")

    # ─── EXPORT / FILES ────────────────────────────────────────
    def _xcsv(self):
        s=self.sol
        if s is None: messagebox.showinfo("Export","Run a simulation first."); return
        p=filedialog.asksaveasfilename(defaultextension=".csv",filetypes=[("CSV","*.csv")],
                                       initialfile=f"{self.tname or 'device'}_solution.csv".replace(" ","_").replace(":",""))
        if not p: return
        keys=("phi","n","p","Ec","Ev","Efn","Efp","Jx","Jy","Jz","mn","mp","R","Nnet")
        if s.get("mesh")=="tri" and "raw" in s:        # the prism mesh's own nodes
            P=s["prism"].node_xyz(); cols=[P[:,0],P[:,1],P[:,2]]+[s["raw"][k] for k in keys]
        else:
            Z,Y,X=np.meshgrid(s["z"],s["y"],s["x"],indexing="ij")
            cols=[X,Y,Z]+[s[k] for k in keys]
        data=np.column_stack([np.asarray(c).reshape(-1) for c in cols])
        np.savetxt(p,data,delimiter=",",fmt="%.6e",comments="",
                   header="x_nm,y_nm,z_nm,phi_V,n_cm3,p_cm3,Ec_eV,Ev_eV,Efn_eV,Efp_eV,Jx_Acm2,Jy_Acm2,Jz_Acm2,"
                          "mun_cm2Vs,mup_cm2Vs,R_cm3s,Nnet_cm3")
        self.sv.set(f"Solution → {p}"); self._log(f"Solution exported to {p}")
    def _xiv_csv(self):
        d=self.ivd
        if d is None: messagebox.showinfo("Export","Run a sweep first."); return
        p=filedialog.asksaveasfilename(defaultextension=".csv",filetypes=[("CSV","*.csv")],
                                       initialfile=f"{self.tname or 'device'}_sweep.csv".replace(" ","_").replace(":",""))
        if not p: return
        R=d["R"]; labs=d["labels"]
        cols=[R["V"]]; hdr=[f"V_{d['tkey']}_V"]
        if d["fkey"]: cols.append(R["Vf"]); hdr.append(f"V_{d['fkey']}_V")
        cols.append(R["conv"].astype(float)); hdr.append("converged")
        for c,l in enumerate(labs):
            cols.append(R["I"][:,c]); hdr.append(f"I_{l}_A")
        for c,l in enumerate(labs):
            cols.append(R["F"][:,c]); hdr.append(f"floor_{l}_A")
        if "K" in R and d.get("cap"):                       # quasi-static capacitances, F per cell
            for k,y in cv_curves(d["cap"],R["K"]).items():
                cols.append(np.asarray(y,float)); hdr.append(f"{k}_F_per_cell")
        np.savetxt(p,np.column_stack(cols),delimiter=",",fmt="%.8e",comments="",
                   header=",".join(h.replace(",",";") for h in hdr))
        self.sv.set(f"Sweep → {p}"); self._log(f"Sweep exported to {p}")
    def _xplt(self):
        p=filedialog.asksaveasfilename(defaultextension=".png",filetypes=[("PNG","*.png"),("PDF","*.pdf"),("SVG","*.svg")])
        if not p: return
        figs={str(self.td):self.fd,str(self.ts):self.fsl,str(self.tb):self.fb,str(self.tc):self.fc,
              str(self.ti):self.fiv,str(self.tf):self.ff}
        fig=figs.get(self.nb.select())
        if fig is None: messagebox.showinfo("Export","The visible tab has no plot."); return
        fig.savefig(p,dpi=200,bbox_inches="tight",facecolor=C["bg"])
        self.sv.set(f"Plot → {p}")

    def _save_device(self):
        p=filedialog.asksaveasfilename(defaultextension=".json",filetypes=[("SemiSim device","*.json")],
                                       initialfile=f"{self.tname or 'device'}.json".replace(" ","_").replace(":",""))
        if not p: return
        try:
            d=self._device_json()
            with open(p,"w",encoding="utf-8") as f: json.dump(d,f,indent=1)
            self.sv.set(f"Device saved → {p}"); self._log(f"Device saved to {p}")
        except Exception:
            messagebox.showerror("Save device",traceback.format_exc())
    def _device_json(self):
        """The editor's device as the device-file dict (what Save writes)."""
        return dict(format="semisim3d-device",version=2 if self.implants else 1,name=self.tname,
                   **({"desc":self.tdesc} if self.tdesc else {}),
                   Lx=self.Lx.get(),Ly=self.Ly.get(),Lz=self.Lz.get(),Nx=self.Nx.get(),Ny=self.Ny.get(),Nz=self.Nz.get(),
                   graded=self.use_graded.get(),dense_x=self.dense_x,dense_y=self.dense_y,dense_z=self.dense_z,
                   meta=self.tmeta,regs=[obj_dict(r) for r in self.regs],cons=[obj_dict(c) for c in self.cons],
                   sheets=[obj_dict(s) for s in self.sheets],defects=[d.to_dict() for d in self.defects],
                   **({"implants":[obj_dict(im) for im in self.implants]} if self.implants else {}),
                   mesh=dict(type=self.mesh_type.get(),prism_axis=self.prism_ax.get(),amr=self.amr_nodes or {}),
                   sweep=dict(tgt=self._gmap.get(self.iv_tgt.get()),flt=self._gmap.get(self.iv_flt.get()),
                              out=self._gmap.get(self.iv_out.get()),Vs=self.ivS.get(),Ve=self.ivE.get(),
                              N=self.ivN.get(),bv=self.bv_thr.get(),cap=bool(self.iv_cap.get())),
                   power=dict(area=self._fnum(self.pw_area),rsp=self._fnum(self.pw_rsp),rpkg=self._fnum(self.pw_rpkg)),
                   run=self.run_mode.get(),transient=self._tr_settings(strict=False),
                   solver=dict(T=self.T.get(),max_p=self.max_p.get(),max_c=self.max_c.get(),max_g=self.max_g.get(),
                               tol_p=self.tol_p.get(),tol_c=self.tol_c.get(),method=self.dc_method.get(),bgn=self.m_bgn.get(),
                               tau=self.m_tau.get(),vsat=self.m_vsat.get(),qc=self.m_qc.get(),
                               lombardi=self.m_lb.get(),tunnel=self.m_tun.get(),
                               metal_te=self.m_te.get(),metal_tunnel=self.m_sbt.get(),
                               avalanche=self.m_ii.get(),ionisation=self.m_inc.get(),
                               tau0=self.tau0.get(),caxis=self.caxis.get()))
    def _open_device(self):
        if self.busy: return
        p=filedialog.askopenfilename(filetypes=[("SemiSim device","*.json"),("All files","*")])
        if not p: return
        try:
            with open(p,encoding="utf-8") as f: d=json.load(f)
            if not isinstance(d,dict) or d.get("format")!="semisim3d-device": raise ValueError("not a SemiSim 3D device file")
            warn=check_device_json(d)
            regs=[Reg(**r) for r in d["regs"]]; cons=[Con(**c) for c in d["cons"]]
            sheets=[Sheet(**s) for s in d.get("sheets",[])]
            defects=[SD.Defect.from_dict(x) for x in d.get("defects",[])]
            bad=[x.get("kind") for x in d.get("defects",[]) if x.get("kind") not in SD.LIB]
            if bad: raise ValueError(f"unknown defect kind(s): {', '.join(map(str,sorted(set(bad))))}")
        except Exception as e:
            messagebox.showerror("Open device",f"Cannot read {p}:\n{e}"); return
        for w in warn: self._log(f"Open device: {w}")
        self._apply_device_json(d,regs,cons,sheets,defects,src=p)
    # ─── RESULTS FILES (File → Save results / Open results) ─────
    @staticmethod
    def _ivd_info(d):
        """The JSON-able part of a sweep record (the I-V tab's self.ivd)."""
        return _jsonable(dict(A=None if d.get("A") is None else np.asarray(d["A"]),tkey=d.get("tkey"),
                              fkey=d.get("fkey"),okey=d.get("okey"),bv=d.get("bv",0.),wl=d.get("wl"),
                              models=d.get("models"),tname=d.get("tname",""),labels=list(d.get("labels") or []),
                              bcs=list(d.get("bcs") or []),vapp=list(d.get("vapp") or []),Vs=d.get("Vs"),
                              Ve=d.get("Ve"),T=d.get("T"),cap=d.get("cap"),L=d.get("L"),power=d.get("power") or {}))
    def _ivd_from(self,sw,cons):
        """A sweep record (self.ivd form) from a results-file sweep."""
        i=sw["info"]; A=i.get("A")
        cap=i.get("cap")
        if cap: cap=dict(cap,groups=[tuple(g) if isinstance(g,list) and len(g)==2 and isinstance(g[1],list) else g
                                    for g in cap.get("groups") or []])
        return dict(R=sw["R"],A=None if A is None else np.asarray(A,float),cons=cons,groups=con_groups(cons),
                    tkey=i.get("tkey"),fkey=i.get("fkey"),okey=i.get("okey"),bv=i.get("bv",0.),
                    labels=i.get("labels") or [c.label for c in cons],bcs=i.get("bcs") or [c.bc for c in cons],
                    vapp=i.get("vapp") or [c.V for c in cons],tname=i.get("tname",""),wl=i.get("wl"),
                    models=i.get("models"),Vs=i.get("Vs"),Ve=i.get("Ve"),T=i.get("T"),cap=cap,
                    L=tuple(i["L"]) if i.get("L") else None,power=i.get("power") or {})
    def _save_results(self):
        if self.busy: return
        s=self.sol
        if s is None or not getattr(self,"_c_ok",False) or getattr(self,"_c_sol",None) is not s:
            messagebox.showinfo("Save results","Solve the device first (▶ Run, F5, or a sweep): a results file "
                                "holds the solution the solver has now (not a pinned sweep's fields)."); return
        try: t,solver,models,T,graded=self._snapshot()
        except ValueError as e: messagebox.showerror("Save results",str(e)); return
        if device_signature(t,solver,models,T,graded)!=self._c_sig:
            messagebox.showinfo("Save results","The device or the solver settings were changed after the last run. "
                                "Run it again (or undo the change) before saving its results."); return
        trd=self.trd if (self.trd is not None and self.trd.get("sig")==self._c_sig and self.trd["R"].get("snaps")) else None
        if trd is not None and self.run_mode.get()!="transient": trd=None    # (DC mode: the solution and sweeps)
        p=filedialog.asksaveasfilename(defaultextension=".npz",filetypes=[("SemiSim results","*.npz")],
                                       initialfile=f"{self.tname or 'device'}_{'transient' if trd else 'results'}.npz".replace(" ","_").replace(":",""))
        if not p: return
        if trd is not None:
            try:
                tr_results(p,self._device_json(),trd["R"],note=self.tname)
                mb=os.path.getsize(p)/1e6
                self.sv.set(f"Transient saved → {p} ({mb:.1f} MB)"); self._log(f"Transient results saved to {p} ({mb:.1f} MB)")
            except Exception: messagebox.showerror("Save results",traceback.format_exc())
            return
        try:
            ctx=getattr(self,"_sol_ctx",None) or {}
            st=dict(name="solution",label=ctx.get("note") or "solution",Vs=list(s.get("Vs") or []),
                    conv=bool(s.get("conv",True)),vapp=ctx.get("vapp"),flt=ctx.get("flt") or [],Vx=ctx.get("Vx"),
                    state=get_state())
            if st["state"] is None: raise ValueError("the solver core holds no solution")
            sweeps=[]
            if self.ivd is not None and len(self.ivd["R"]["V"]):
                sweeps.append(dict(name="sweep",R=self.ivd["R"],info=self._ivd_info(self.ivd)))
            for pin in self.pins:
                sweeps.append(dict(name=pin["name"],R=pin["d"]["R"],
                                   info=dict(self._ivd_info(pin["d"]),pin=dict(color=pin["color"],show=pin["show"],
                                                                                when=pin["when"]))))
            save_results(p,self._device_json(),[st],sweeps,note=self.tname)
            mb=os.path.getsize(p)/1e6
            self.sv.set(f"Results saved → {p} ({mb:.1f} MB)"); self._log(f"Results saved to {p} ({mb:.1f} MB)")
        except Exception:
            messagebox.showerror("Save results",traceback.format_exc())
    def _open_results(self):
        if self.busy: return
        p=filedialog.askopenfilename(filetypes=[("SemiSim results","*.npz"),("All files","*")])
        if p: self._load_results(p)
    def _load_results(self,p,k=None,on_done=None):
        """Open a results file: the device into the editor, its mesh into the
        core, the stored state onto it - no solving.  k: the state to show
        (default: the file's 'current' one).  A light copy (no stored fields)
        shows its curves and solves that one state."""
        if self.busy: return
        try:
            res=read_results(p); d=res["device"]
            if not isinstance(d,dict) or d.get("format")!="semisim3d-device": raise ValueError("it holds no device")
            if not res["states"]: raise ValueError("it holds no solution")
            warn=check_device_json(d); regs,cons,sheets,defects=self._device_parts(d)
        except Exception as e:
            messagebox.showerror("Open results",f"Cannot read {p}:\n{e}"); return
        for w in warn: self._log(f"Open results: {w}")
        self._apply_device_json(d,regs,cons,sheets,defects,src=p,label=f"results from {os.path.basename(p)}")
        try: t,solver,models,T,graded=self._snapshot()
        except ValueError as e: messagebox.showerror("Open results",str(e)); return
        if k is None:
            ex=res.get("extra") or {}
            k=len(res["states"])-1 if ex.get("tool")=="transient" else int(ex.get("current",0) or 0)
        k=min(max(int(k),0),len(res["states"])-1)
        sig=device_signature(t,solver,models,T,graded)
        job=Job("run",1); job.nthreads=self._nthreads()
        self.sv.set(f"Opening results {os.path.basename(p)}: building the mesh ({self._node_count():,} nodes)…")
        def work(job):
            self._prepare(job,t,solver,models,T,graded,sig,False)
            st=res["states"][k]; solved=False
            if st.get("state") is None:                  # light copy: solve this state (curves come from the file)
                va=[float(v) if v is not None and v==v else c.V for v,c in
                    zip(list(st.get("vapp") or st.get("Vs") or [c.V for c in t["cons"]]),t["cons"])]
                ramp_to(t["cons"],va,st.get("flt") or [],job); s=pull(); solved=True
            else:
                try: s=restore_state(res,k)
                except ValueError as e:
                    self._c_sig=None; return dict(error=str(e))
            self._c_ok=True
            if s is not None:
                s["dev"]=dict(regs=t["regs"],cons=t["cons"],sheets=t.get("sheets",[]),L=(t["Lx"],t["Ly"],t["Lz"]),
                              defects=t.get("defects") or [])
                s["models"]=models
            return dict(s=s,res=res,k=k,p=p,t0=job.t0,cons=t["cons"],solved=solved)
        def done(r):
            self._results_loaded(r)
            if on_done: on_done(r)
        self._start(job,work,done)
    def _results_loaded(self,r):
        if r.get("error"):
            self.sv.set("Results not opened - see the message"); self._log("Open results: "+r["error"])
            messagebox.showerror("Open results",f"Cannot use these results:\n{r['error']}"); return
        res,s,st=r["res"],r["s"],r["res"]["states"][r["k"]]; cons=r["cons"]
        self.sol=s; self._c_sol=s
        self._sol_ctx=dict(vapp=st.get("vapp"),flt=st.get("flt") or [],Vx=st.get("Vx"),note=st.get("label"))
        self._fill_results(s,cons,st.get("vapp"),st.get("flt") or [],st.get("Vx"),note="from a results file")
        if s: self._new_solution_views()
        main=[sw for sw in res["sweeps"] if "pin" not in sw["info"]]
        if main: self.ivd=self._ivd_from(main[0],cons); self.ivd["s"]=s
        for sw in (x for x in res["sweeps"] if "pin" in x["info"]):
            pi=sw["info"]["pin"]; d=self._ivd_from(sw,cons)
            rec=self._pin_record(d,self._unique_pin_name(sw["name"]),color=pi.get("color"))
            rec["show"]=bool(pi.get("show",True)); rec["when"]=pi.get("when",rec["when"]); self.pins.append(rec)
        if any("pin" in sw["info"] for sw in res["sweeps"]): self._pins_fill()
        if self.ivd is not None: self._plot_iv()
        R=tr_from_results(res)
        if R is not None:
            dev=dict(regs=self.regs,cons=cons,sheets=self.sheets,L=(self._fnum(self.Lx),self._fnum(self.Ly),self._fnum(self.Lz)),
                     defects=self.defects)
            self.trd=dict(R=R,cons=cons,labels=[c.label for c in cons],tname=self.tname,dev=dev,models=s.get("models") if s else 0,
                          T=self._fnum(self.T,300.),k=r["k"],device=res["device"],sig=self._c_sig)
            self.run_mode.set("transient"); self._run_mode_changed()
            self._tr_slider_range(); self.tr_scale.set(r["k"]); self.trd["k"]=r["k"]; self._tr_label(r["k"]); self._plot_tr()
        msg=(f"Results opened: {os.path.basename(r['p'])} - {st.get('label') or 'solution'}, computed "
             f"{res.get('created') or '?'} with SemiSim 3D {res.get('program','?')}; "
             +("the file holds no fields (a light copy), so this state was solved now"
               if r.get("solved") else "nothing solved")+f" ({time.time()-r['t0']:.1f} s)")
        self.sv.set(msg); self._log(msg)
        self.cv2.set(f"opened · {len(res['sweeps'])} sweep(s)"); self.nb.select(self.tt if R is not None else self.tb)

    # ─── SHORT-CHANNEL GRID (Analysis → Short-channel effects) ──
    SCE_COL={"planar":"Planar (bulk)","finfet":"FinFET (tri-gate)","gaa":"Gate all around (nanowire)"}
    SCE_GATES={"planar":"one gate, on top","finfet":"gate on 3 sides of an 8 nm fin",
               "gaa":"gate all around an 8 nm wire"}
    SCE_LEGEND={
        "maps":("Maps: a vertical cut along the channel through its middle (x from the gate's source edge), gate off "
                "(V_G = 0), at the V_D chosen below; any quantity of the list, on one colour scale; white lines: "
                "depletion edges (carriers below half the doping)."),
        "curves":("Curves: the transfer curves I_D(V_G) at V_D = 0.05 V (blue) and 0.7 V (red), dotted: V_th at each; "
                  "the shift between them is the DIBL, the slope below V_th the SS.  'curves in one plot': the 0.7 V "
                  "curves of all nine devices together."),
        "depletion":("Depletion & potential: the same cut, gate off.  Colour: electron density; lighter area inside "
                     "white lines: the depletion regions; thin lines: equipotentials every 0.1 V; grey: oxide, light "
                     "grey: gate metal.  Toggle V_D to see the drain's depletion region and field spread towards the "
                     "source."),
        "barrier":("Barrier: the lowest conduction-band edge of every cross-section along the channel - the barrier the "
                   "source electrons must climb; the drain lowers it (DIBL)."),
        "transfer":("Transfer curves: I_D(V_G) at V_D = 0.05 and 0.7 V, with the verdict of each device.")}
    SCE_VERDICT=("Verdict: works = SS ≤ 80 mV/dec and DIBL ≤ 100 mV/V.  λ: natural length (how far the source and "
                 "drain reach into the channel).")
    def _cmp_sce_open(self):
        """Analysis → Short-channel effects: Compare devices with the planar /
        FinFET / GAA grid (its results come with the program)."""
        self._cmp_win()
        p=os.path.join(CMP_EXAMPLES,"short_channel_planar_finfet_gaa.json")
        if self._cmp.get("kind")=="sce": return
        if os.path.isfile(p): self._cmp_example(p)
        elif self._cmp_keep_going(): self._cmp_set(sce_comparison())
    def _sce_badge(self,m):
        v=m.get("verdict","")
        return ("✓ works",C["green"]) if v=="works" else (("✗ "+v) if v else "?",C["red"])
    def _sce_draw_into(self,fig,data,view,vd,keyof=None,sel=None,title=None):
        """The short-channel grid (data: {(arch, L): cell}) in one of its views
        - depletion & potential maps at V_D vd, the barrier along the channel,
        the transfer curves; keyof(arch, L): the comparison cell key of each
        panel (clicks and the selection frame)."""
        fig.clear()
        gs=fig.add_gridspec(3,3,left=0.065,right=0.93 if view=="depletion" else 0.985,top=0.86,bottom=0.06,
                            wspace=0.2,hspace=0.42)
        im=None
        for i,L in enumerate(SCE_L):
            for j,a in enumerate(SCE_ARCH):
                ax=fig.add_subplot(gs[i,j]); c=data.get((a,L)); ax._sce_key=(a,L)
                k=keyof(a,L) if keyof else None
                if k is not None:
                    ax._cmp_key=k
                    for sp in ax.spines.values():
                        sp.set_edgecolor(C["accent"] if k==sel else C["border"]); sp.set_linewidth(2.2 if k==sel else 0.8)
                lam=sce_lambda(a)
                if j==0: ax.annotate(f"L = {L:g} nm",xy=(-0.2,0.5),xycoords="axes fraction",rotation=90,
                                     ha="center",va="center",fontsize=11,color=C["text"],fontweight="bold")
                if i==0:
                    ax.annotate(self.SCE_COL[a],xy=(0.5,1.3),xycoords="axes fraction",ha="center",va="bottom",
                                fontsize=11.5,color=C["text"],fontweight="bold")
                    ax.annotate(f"{self.SCE_GATES[a]} · λ ≈ {lam:.1f} nm",xy=(0.5,1.17),xycoords="axes fraction",
                                ha="center",va="bottom",fontsize=9,color=C["sub"])
                if c is None:
                    ax.set_xticks([]); ax.set_yticks([])
                    ax.text(0.5,0.5,f"L/λ = {L/lam:.1f}\nnot computed yet\n▶ Run missing",ha="center",va="center",
                            transform=ax.transAxes,color=C["sub"],fontsize=9)
                    continue
                m=c["metrics"]; lab,col=self._sce_badge(m)
                def f0(v): return f"{v:.0f}" if isinstance(v,(int,float)) and v==v else "–"
                ax.set_title(f"L/λ = {L/lam:.1f}   SS {f0(m.get('SS'))} mV/dec · DIBL {f0(m.get('DIBL'))} mV/V",
                             fontsize=8,color=C["sub"],loc="left",pad=3)
                ax.text(0.985,0.965,lab,transform=ax.transAxes,ha="right",va="top",fontsize=8.5,color=col,
                        fontweight="bold",zorder=20,bbox=dict(boxstyle="round,pad=0.25",facecolor=C["panel"],
                                                              edgecolor=col,alpha=0.85))
                try:
                    if view=="depletion": im=self._sce_map(ax,c,vd,xlabel=(i==2)) or im
                    elif view=="barrier": self._sce_barrier(ax,c,legend=(i==0 and j==0),xlabel=(i==2))
                    else: self._sce_iv(ax,c,legend=(i==0 and j==0),xlabel=(i==2))
                except Exception as e:
                    ax.text(0.5,0.5,f"cannot draw: {e}",ha="center",va="center",transform=ax.transAxes,color=C["red"],fontsize=8)
        if view=="depletion" and im is not None:
            cax=fig.add_axes([0.945,0.25,0.012,0.5]); cb=fig.colorbar(im,cax=cax)
            cb.set_label("log10 electron density (cm⁻³)",color=C["text"],fontsize=9)
            cb.ax.tick_params(colors=C["sub"],labelsize=8)
        ttl={"depletion":f"Gate off (V_G = 0), V_D = {SCE_VDD if vd=='hi' else SCE_VDL:g} V: depletion regions and "
                         f"the drain's field",
             "barrier":"The source barrier along the channel at low and high V_D (gate off)",
             "transfer":"Transfer curves I_D(V_G) at V_D = 0.05 and 0.7 V"}[view]
        fig.suptitle((title+"   ·   " if title else "")+ttl+"   ·   rows: shorter channels   ·   columns: more gate "
                     "around the silicon",color=C["text"],fontsize=10.5 if title else 11,y=0.99)
    def _sce_map(self,ax,c,vd,xlabel=True):
        from matplotlib.colors import ListedColormap
        from matplotlib.patches import Rectangle
        k=c["cuts"][vd]; m=c["sce"]; X=np.asarray(k["x"],float)-m["g0"]; Y=np.asarray(k["y"],float)
        kind=np.asarray(k["kind"]); L=m["L"]
        bgk=np.ma.masked_where(kind==0,kind.astype(float))
        ax.pcolormesh(X,Y,bgk,cmap=ListedColormap([C["ins"],C["metal"]]),vmin=1,vmax=2,shading="nearest")
        lgn=np.ma.masked_invalid(np.asarray(k["lgn"],float))
        im=ax.pcolormesh(X,Y,lgn,cmap=cmap_for("sce"),vmin=10.,vmax=20.,shading="nearest")
        with np.errstate(all="ignore"):
            car=np.log10(10.**np.asarray(k["lgn"],float)+10.**np.nan_to_num(np.asarray(k["lgp"],float),nan=-300.))
            lr=car-np.log10(np.abs(np.asarray(k["Nnet"],float)))
        lr=np.where(kind==0,lr,np.nan)
        if np.isfinite(lr).any() and np.nanmin(lr)<np.log10(0.5):
            ax.contourf(X,Y,np.nan_to_num(lr,nan=9.),levels=[-400.,np.log10(0.5)],colors=["white"],alpha=0.11)
            if np.log10(0.5)<np.nanmax(lr):
                ax.contour(X,Y,lr,levels=[np.log10(0.5)],colors="white",linewidths=1.4,linestyles="solid")
        phi=np.asarray(k["phi"],float)
        if np.isfinite(phi).any():
            lv=np.arange(np.floor(np.nanmin(phi)*10)/10,np.nanmax(phi)+0.1,0.1)
            if len(lv)>1: ax.contour(X,Y,phi,levels=lv,colors="#cbd5e1",linewidths=0.5,alpha=0.55,linestyles="solid")
        if m.get("gate_bar"):
            y0,y1=m["gate_bar"]; ax.add_patch(Rectangle((0,y0),L,y1-y0,color=C["metal"],zorder=5))
            ax.text(L/2,(y0+y1)/2,"gate",ha="center",va="center",fontsize=7,color=text_on(C["metal"]),zorder=6)
        if m.get("side_gate"):
            y0,y1=m["side_gate"]
            ax.add_patch(Rectangle((0,y0),L,y1-y0,fill=False,ec=C["metal"],lw=0.8,ls="--",zorder=5))
            ax.text(L/2,y1+1.5,"side gates (in front, behind)",ha="center",va="top",fontsize=6.5,color="#cbd5e1",zorder=6)
        ax.set_xlim(X.min(),X.max()); y0,y1=m.get("ylim",(Y.min(),Y.max())); ax.set_ylim(y1,y0)
        if xlabel: ax.set_xlabel("x from the gate's source edge (nm)",fontsize=7.5,labelpad=1)
        ax.set_ylabel("depth (nm)" if m.get("arch")!="gaa" else "y (nm)",fontsize=7.5,labelpad=1)
        ax.tick_params(labelsize=7)
        return im
    def _sce_barrier(self,ax,c,legend=False,xlabel=True):
        m=c["sce"]; L=m["L"]; ax.axvspan(0,L,color=C["border"],alpha=0.6,lw=0)
        top={}
        for tag,col,lab in (("lo",SCE_LINE["lo"],f"V_D = {SCE_VDL:g} V"),("hi",SCE_LINE["hi"],f"V_D = {SCE_VDD:g} V")):
            k=c["cuts"][tag]; X=np.asarray(k["x"],float)-m["g0"]
            E=np.asarray(k["ecmin"],float)-(float(np.asarray(k["efs"]).ravel()[0]) if "efs" in k else 0.)
            ax.plot(X,E,color=col,lw=1.6,label=lab)
            g=(X>=-0.5)&(X<=L+0.5)&np.isfinite(E)
            if g.any(): top[tag]=float(np.max(E[g]))
        if len(top)==2:
            ax.text(0.02,0.04,f"barrier lowered by {1e3*(top['lo']-top['hi']):.0f} meV",transform=ax.transAxes,
                    color=C["yellow"],fontsize=8)
        if "efs" in c["cuts"]["lo"]: ax.set_ylim(-1.1,0.8)          # the same scale in every panel
        ax.set_ylabel("lowest E_c − E_F,source (eV)" if "efs" in c["cuts"]["lo"] else "lowest E_c (eV)",
                      fontsize=7.5,labelpad=1)
        ax.tick_params(labelsize=7)
        if xlabel: ax.set_xlabel("x from the gate's source edge (nm)",fontsize=7.5,labelpad=1)
        if legend: ax.legend(fontsize=7,loc="lower left",bbox_to_anchor=(0.0,0.12),framealpha=0.6)
    def _sce_iv(self,ax,c,legend=False,xlabel=True):
        m=c["sce"]; me=c["metrics"]; W=m.get("W",1.)*1e-3
        for tag,col,lab,vk in (("lo",SCE_LINE["lo"],f"V_D = {SCE_VDL:g} V","Vth_lo"),("hi",SCE_LINE["hi"],f"V_D = {SCE_VDD:g} V","Vth_hi")):
            if tag not in c["curves"]: continue
            V,I=c["curves"][tag]
            ax.semilogy(V,np.maximum(I/W,1e-16),color=col,marker=".",ms=3,lw=1.3,label=lab)
            v=me.get(vk)
            if v is not None and v==v: ax.axvline(v,color=col,ls=":",lw=0.9)
        if me.get("Icrit"): ax.axhline(me["Icrit"]/W,color=C["sub"],ls="--",lw=0.7)
        ax.set_ylim(1e-12,1e-2); ax.set_xlim(0,SCE_VDD)
        if xlabel: ax.set_xlabel("V_G (V)",fontsize=7.5,labelpad=1)
        ax.set_ylabel("I_D (A/µm)",fontsize=7.5,labelpad=1)
        ax.tick_params(labelsize=7)
        if legend: ax.legend(fontsize=7,loc="lower right",framealpha=0.6)
    # ─── COMPARISON GRID (Analysis → Compare devices) ──────────
    CMP_COLS=[("cell","Cell",230),("sweep","Sweep / source",170),("pts","Points",60),("BV","BV (V)",70),
              ("Vlast","V reached (V)",100),("Jlast","J at the end (A/cm²)",140),("Ronsp","R_on,sp (mΩ·cm²)",125),
              ("Vth","V_th (V)",70),("SS","SS (mV/dec)",95),("eta","η",60),("IRM","I_RM (A)",75),("trr","t_rr",80),
              ("Qrr","Q_rr (µC)",80),("Emax","E_max (MV/cm)",110),("dt","Time (s)",70),("state","Results",260)]
    def _cmp_default_dir(self):
        return self._load_settings().get("cmp_dir") or os.path.join(os.path.expanduser("~"),"SemiSim3D","comparisons")
    def _cmp_win(self):
        top=getattr(self,"_cmp_top",None)
        if top is not None and top.winfo_exists():
            top.deiconify(); top.lift(); return
        top=tk.Toplevel(self); top.configure(bg=C["panel"]); self._cmp_top=top
        try:
            W=min(1500,int(self.winfo_screenwidth()*0.9)); H=min(1020,int(self.winfo_screenheight()*0.9))
            top.geometry(f"{W}x{H}+{max(0,self.winfo_rootx()+60)}+{max(0,self.winfo_rooty()+20)}")
        except Exception: pass
        if not hasattr(self,"_cmp"):
            self._cmp=cmp_new(); self._cmp["_path"]=None; self._cmp_data={}; self._cmp_sel=None; self._cmp_dirty=False
            self.cmp_view=tk.StringVar(value="maps"); self.cmp_qty=tk.StringVar(value=CMP_QTY[0][1])
            self.cmp_pt=tk.IntVar(value=CMP_STORE-1); self.cmp_same=tk.BooleanVar(value=True)
            self.cmp_eq=tk.BooleanVar(value=True); self.cmp_overlay=tk.BooleanVar(value=False)
            self.cmp_log=tk.BooleanVar(value=True); self.cmp_title=tk.StringVar(value=self._cmp["title"])
            self.cmp_title.trace_add("write",lambda *a:self._cmp_title_changed())
        pn=dict(bg=C["panel"])
        r1=tk.Frame(top,**pn); r1.pack(fill=tk.X,padx=8,pady=(6,2))
        self._btn(r1,"New",self._cmp_new_ask,bg=C["border"]).pack(side=tk.LEFT,padx=2)
        self._btn(r1,"Open…",self._cmp_open,bg=C["border"]).pack(side=tk.LEFT,padx=2)
        self._btn(r1,"Save",self._cmp_save,bg=C["border"]).pack(side=tk.LEFT,padx=2)
        self._btn(r1,"Save as…",self._cmp_save_as,bg=C["border"]).pack(side=tk.LEFT,padx=2)
        mb=ttk.Menubutton(r1,text="Examples ▾",style="TMenubutton"); mb.pack(side=tk.LEFT,padx=6)
        em=tk.Menu(mb,tearoff=0,bg=C["panel"],fg=C["text"],activebackground=C["accent"],activeforeground="white",
                   font=self.F["ui"])
        for p in sorted(glob_files(CMP_EXAMPLES,".json")):
            try: ttl=cmp_load(p)["title"]
            except Exception: continue
            em.add_command(label=ttl,command=lambda p=p:self._cmp_example(p))
        if em.index("end") is None: em.add_command(label="(no examples found)",state="disabled")
        mb["menu"]=em
        tk.Label(r1,text="Title",**pn,fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT,padx=(10,2))
        tk.Entry(r1,textvariable=self.cmp_title,width=44,bg=C["field"],fg=C["text"],insertbackground=C["text"],
                 relief="flat",font=self.F["ui"]).pack(side=tk.LEFT,padx=2)
        self._btn(r1,"How? (help)",lambda:self._help("Comparing devices"),bg=C["border"]).pack(side=tk.RIGHT,padx=2)
        r2=tk.Frame(top,**pn); r2.pack(fill=tk.X,padx=8,pady=2)
        tk.Label(r2,text="Rows",**pn,fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT)
        self._btn(r2,"−",lambda:self._cmp_size(-1,0),bg=C["border"]).pack(side=tk.LEFT,padx=1)
        self._btn(r2,"+",lambda:self._cmp_size(1,0),bg=C["border"]).pack(side=tk.LEFT,padx=1)
        tk.Label(r2,text="  Columns",**pn,fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT)
        self._btn(r2,"−",lambda:self._cmp_size(0,-1),bg=C["border"]).pack(side=tk.LEFT,padx=1)
        self._btn(r2,"+",lambda:self._cmp_size(0,1),bg=C["border"]).pack(side=tk.LEFT,padx=1)
        self._btn(r2,"Put the editor's device here",self._cmp_put_editor).pack(side=tk.LEFT,padx=(12,2))
        self._btn(r2,"Load into the editor",self._cmp_to_editor,bg=C["border"]).pack(side=tk.LEFT,padx=2)
        self._btn(r2,"Rename…",self._cmp_rename,bg=C["border"]).pack(side=tk.LEFT,padx=2)
        self._btn(r2,"Clear",self._cmp_clear,bg=C["border"]).pack(side=tk.LEFT,padx=2)
        self._btn(r2,"Fill a row / column…",self._cmp_fill_win,bg="#7a3fc4").pack(side=tk.LEFT,padx=(12,2))
        self._btn(r2,"Same sweep for all",self._cmp_same_sweep,bg=C["border"]).pack(side=tk.LEFT,padx=2)
        r3=tk.Frame(top,**pn); r3.pack(fill=tk.X,padx=8,pady=2)
        self._btn(r3,"▶ Run missing",lambda:self._cmp_run("missing"),bg=C["green"],fg="#03130a").pack(side=tk.LEFT,padx=2)
        self._btn(r3,"Run all again",lambda:self._cmp_run("all"),bg=C["border"]).pack(side=tk.LEFT,padx=2)
        self._btn(r3,"Run this cell",lambda:self._cmp_run("sel"),bg=C["border"]).pack(side=tk.LEFT,padx=2)
        self._btn(r3,"■ Stop",self._stop,bg=C["border"]).pack(side=tk.LEFT,padx=2)
        self._btn(r3,"Open this cell in the main window",self._cmp_open_cell,bg=C["border"]).pack(side=tk.LEFT,padx=(12,2))
        self._cmp_sel_lbl=tk.Label(r3,text="",**pn,fg=C["accent"],font=self.F["uib"],anchor="w")
        self._cmp_sel_lbl.pack(side=tk.LEFT,padx=10)
        self._cmp_status=tk.Label(top,text="",**pn,fg=C["yellow"],font=self.F["small"],anchor="w",justify="left")
        self._cmp_status.pack(fill=tk.X,padx=10)
        self._cmp_status.bind("<Configure>",lambda e:self._cmp_status.config(wraplength=max(300,e.width-16)))
        r4p=tk.Frame(top,**pn); r4p.pack(fill=tk.X,padx=8,pady=(2,2))
        r4=tk.Frame(r4p,**pn); r4.pack(fill=tk.X); self._cmp_bar_std=r4
        rs=tk.Frame(r4p,**pn); self._cmp_bar_sce=rs                 # the short-channel grid's extras
        if not hasattr(self,"cmp_sce_vd"):
            self.cmp_sce_vd=tk.StringVar(value="hi"); self.cmp_sce_fine=tk.BooleanVar(value=False)
        tk.Label(rs,text="Short-channel grid:   maps at V_D =",**pn,fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT)
        for v,lab in (("lo",f"{SCE_VDL:g} V"),("hi",f"{SCE_VDD:g} V")):
            tk.Radiobutton(rs,text=lab,variable=self.cmp_sce_vd,value=v,command=self._cmp_draw,**pn,fg=C["text"],
                           selectcolor=C["field"],activebackground=C["panel"],activeforeground=C["text"],
                           font=self.F["ui"]).pack(side=tk.LEFT,padx=2)
        cb=self._check(rs,"Fine mesh (2.5-3× the nodes)",self.cmp_sce_fine,self._cmp_reload)
        Tip(cb,"The nine devices solved on a finer mesh, into their own files (the release's come with the\n"
               "program for both meshes).",self.F["small"])
        self._btn(rs,"Why? (help)",lambda:self._help("Short-channel effects"),bg=C["border"]).pack(side=tk.LEFT,padx=(12,2))
        tk.Label(r4,text="Show",**pn,fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT)
        self._cmp_sce_rb=[]
        for v,lab in (("maps","Maps"),("curves","Curves (I-V / I(t))"),("depletion","Depletion & potential"),
                      ("barrier","Barrier along the channel"),("transfer","Transfer curves")):
            rb=tk.Radiobutton(r4,text=lab,variable=self.cmp_view,value=v,command=self._cmp_view_changed,**pn,fg=C["text"],
                              selectcolor=C["field"],activebackground=C["panel"],activeforeground=C["text"],
                              font=self.F["ui"])
            rb.pack(side=tk.LEFT,padx=3)
            if v in ("depletion","barrier","transfer"): self._cmp_sce_rb.append(rb)
        cb=ttk.Combobox(r4,textvariable=self.cmp_qty,values=[q[1] for q in CMP_QTY],state="readonly",width=30,
                        font=self.F["ui"]); cb.pack(side=tk.LEFT,padx=(8,2)); self._cmp_qty_cb=cb
        cb.bind("<<ComboboxSelected>>",lambda e:self._cmp_draw())
        self._cmp_pt_hdr=tk.Label(r4,text="  at point",**pn,fg=C["sub"],font=self.F["ui"]); self._cmp_pt_hdr.pack(side=tk.LEFT)
        sc=ttk.Scale(r4,from_=0,to=CMP_STORE-1,orient="horizontal",length=140,
                     command=lambda v:self._cmp_pt_moved(v)); sc.set(self.cmp_pt.get()); sc.pack(side=tk.LEFT,padx=2)
        self._cmp_pt_scale=sc
        self._cmp_pt_lbl=tk.Label(r4,text="",**pn,fg=C["text"],font=self.F["small"],width=16,anchor="w")
        self._cmp_pt_lbl.pack(side=tk.LEFT)
        self._check(r4,"same colour scale",self.cmp_same,self._cmp_draw)
        self._check(r4,"equipotentials",self.cmp_eq,self._cmp_draw)
        self._check(r4,"curves in one plot",self.cmp_overlay,self._cmp_draw)
        self._check(r4,"log |I|",self.cmp_log,self._cmp_draw)
        self._btn(r4,"CSV…",self._cmp_csv,bg=C["border"]).pack(side=tk.RIGHT,padx=2)
        self._btn(r4,"GIF…",self._cmp_gif,bg=C["border"]).pack(side=tk.RIGHT,padx=2)
        self._btn(r4,"PNG…",self._cmp_png,bg=C["border"]).pack(side=tk.RIGHT,padx=2)
        pw=ttk.PanedWindow(top,orient=tk.VERTICAL); pw.pack(fill=tk.BOTH,expand=True,padx=4,pady=(2,6))
        fr=tk.Frame(pw,bg=C["bg"]); tf=tk.Frame(pw,**pn)
        pw.add(fr,weight=5); pw.add(tf,weight=1)
        self._cmp_fig=Figure(figsize=(12,7),facecolor=C["bg"])
        self._cmp_cv=FigureCanvasTkAgg(self._cmp_fig,master=fr); self._cmp_cv.get_tk_widget().pack(fill=tk.BOTH,expand=True)
        self._cmp_cv.mpl_connect("button_press_event",self._cmp_click)
        self._cmp_cv.mpl_connect("pick_event",self._cmp_pick)
        cols=[c for c,_,_ in self.CMP_COLS]
        tv=ttk.Treeview(tf,columns=cols,show="headings",height=5,selectmode="browse")
        for c,lab,w in self.CMP_COLS:
            tv.heading(c,text=lab); tv.column(c,width=w,minwidth=40,anchor="w" if c in ("cell","sweep","state") else "center",
                                              stretch=c=="state")
        vs=ttk.Scrollbar(tf,orient="vertical",command=tv.yview); hs=ttk.Scrollbar(tf,orient="horizontal",command=tv.xview)
        tv.configure(yscrollcommand=vs.set,xscrollcommand=hs.set)
        tv.grid(row=0,column=0,sticky="nsew"); vs.grid(row=0,column=1,sticky="ns"); hs.grid(row=1,column=0,sticky="ew")
        tf.rowconfigure(0,weight=1); tf.columnconfigure(0,weight=1)
        tv.bind("<<TreeviewSelect>>",lambda e:self._cmp_tv_sel())
        self._cmp_tv=tv
        top.protocol("WM_DELETE_WINDOW",self._cmp_close)
        self._cmp_titlebar(); self._cmp_reload()
    # ── file
    def _cmp_titlebar(self):
        p=self._cmp.get("_path")
        if getattr(self,"_cmp_top",None) is not None and self._cmp_top.winfo_exists():
            self._cmp_top.title(f"Compare devices - {self._cmp['title']}"+(f"  ({p})" if p else "  (not saved yet)")
                                +(" *" if self._cmp_dirty else ""))
    def _cmp_changed(self):
        self._cmp_dirty=True; self._cmp_titlebar()
    def _cmp_title_changed(self):
        v=self.cmp_title.get().strip()
        if v and v!=self._cmp["title"]: self._cmp["title"]=v; self._cmp_changed(); self._debounce("_cmp_ttl_id",self._cmp_draw,500)
    def _cmp_keep_going(self):
        """True if there is nothing unsaved, or the user lets it go (or saves it)."""
        if not self._cmp_dirty or not self._cmp["cells"]: return True
        a=messagebox.askyesnocancel("Compare devices",f"Save the changes to '{self._cmp['title']}' first?",
                                    parent=self._cmp_top)
        if a is None: return False
        return self._cmp_save() if a else True
    def _cmp_close(self):
        if self._cmp_keep_going(): self._cmp_top.destroy()
    def _cmp_set(self,cmp,path=None):
        cmp["_path"]=path; self._cmp=cmp; self._cmp_data={}; self._cmp_sel=None; self._cmp_dirty=False
        self.cmp_title.set(cmp["title"]); self._cmp_titlebar(); self._cmp_reload()
    def _cmp_new_ask(self):
        if self.busy or not self._cmp_keep_going(): return
        self._cmp_set(cmp_new())
    def _cmp_open(self):
        if self.busy or not self._cmp_keep_going(): return
        d=self._cmp_default_dir()
        p=filedialog.askopenfilename(parent=self._cmp_top,initialdir=d if os.path.isdir(d) else os.path.expanduser("~"),
                                     filetypes=[("SemiSim comparison","*.json"),("All files","*")],
                                     title="Open a comparison")
        if not p: return
        try: cmp=cmp_load(p)
        except ValueError as e: messagebox.showerror("Open comparison",str(e),parent=self._cmp_top); return
        self._settings_put(cmp_dir=os.path.dirname(p)); self._cmp_set(cmp,p)
    def _cmp_example(self,p):
        if self.busy or not self._cmp_keep_going(): return
        try: cmp=cmp_load(p)
        except ValueError as e: messagebox.showerror("Example",str(e),parent=self._cmp_top); return
        self._cmp_set(cmp,None)
        if cmp.get("kind")=="sce": return                 # (its reload said what is shown)
        self._cmp_msg(f"Example '{cmp['title']}' - "+("its results come with the program (shown where they match); "
                      if cmp.get("bundled") else "")+"▶ Run missing computes the rest (it asks where to save first).")
    def _cmp_save(self):
        p=self._cmp.get("_path")
        if not p: return self._cmp_save_as()
        try: cmp_save(p,self._cmp)
        except Exception as e: messagebox.showerror("Save comparison",str(e),parent=self._cmp_top); return False
        self._cmp_dirty=False; self._cmp_titlebar(); return True
    def _cmp_save_as(self):
        d=self._cmp_default_dir()
        try: os.makedirs(d,exist_ok=True)
        except OSError: d=os.path.expanduser("~")
        nm="".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in self._cmp["title"]).strip().replace(" ","_") or "comparison"
        p=filedialog.asksaveasfilename(parent=self._cmp_top,initialdir=d,initialfile=nm+".json",defaultextension=".json",
                                       filetypes=[("SemiSim comparison","*.json")],title="Save the comparison as")
        if not p: return False
        old=self._cmp.get("_path"); self._cmp["_path"]=p
        if not self._cmp_save(): self._cmp["_path"]=old; return False
        self._settings_put(cmp_dir=os.path.dirname(p))
        self._cmp_msg(f"Saved {p}; results go to {cmp_results_dir(p)}"); self._cmp_reload(); return True
    # ── table editing
    def _cmp_size(self,dr,dc):
        if self.busy or self._cmp_sce_fixed(): return
        nr,nc=len(self._cmp["rows"])+dr,len(self._cmp["cols"])+dc
        if not (1<=nr<=CMP_MAX and 1<=nc<=CMP_MAX): return
        lost=[c["name"] for k,c in self._cmp["cells"].items() if cmp_rc(k)[0]>=nr or cmp_rc(k)[1]>=nc]
        if lost and not messagebox.askyesno("Compare devices","Remove "+", ".join(lost)+"?",parent=self._cmp_top): return
        cmp_resize(self._cmp,nr,nc)
        if self._cmp_sel and self._cmp_sel not in [cmp_key(r,c) for r in range(nr) for c in range(nc)]: self._cmp_sel=None
        self._cmp_changed(); self._cmp_reload()
    def _cmp_target(self,empty_ok=True):
        """The selected cell's key; without a selection the first empty cell is chosen."""
        if self._cmp_sel is None and empty_ok:
            for r in range(len(self._cmp["rows"])):
                for c in range(len(self._cmp["cols"])):
                    if cmp_key(r,c) not in self._cmp["cells"]: self._cmp_select(cmp_key(r,c)); return self._cmp_sel
        return self._cmp_sel
    def _cmp_sce_fixed(self):
        if self._cmp_is_sce():
            messagebox.showinfo("Compare devices","The short-channel grid keeps its nine devices (its own views need them). "
                                "'New' starts a comparison of your own - put the editor's devices into it.",parent=self._cmp_top)
            return True
        return False
    def _cmp_put_editor(self):
        if self.busy or self._cmp_sce_fixed(): return
        k=self._cmp_target()
        if k is None: messagebox.showinfo("Compare devices","Click a cell first.",parent=self._cmp_top); return
        try: self._snapshot()
        except ValueError as e: messagebox.showerror("Compare devices",str(e),parent=self._cmp_top); return
        js=json.loads(json.dumps(self._device_json()))
        if not (js.get("sweep") or {}).get("tgt"):
            messagebox.showinfo("Compare devices","Set up the sweep of this device on the Sweep page first (the swept "
                                "terminal and its range): every cell runs its own sweep.",parent=self._cmp_top); return
        r,c=cmp_rc(k); cell=cmp_put(self._cmp,r,c,js,self.tname)
        self._cmp_changed(); self._cmp_reload()
        sw=js["sweep"]; self._cmp_msg(f"Cell {r+1},{c+1} = '{cell['name']}' (sweep {sw.get('tgt')} {float(sw.get('Vs',0)):g} → "
                                      f"{float(sw.get('Ve',0)):g} V, {sw.get('N')} points)")
    def _cmp_to_editor(self):
        cell=self._cmp["cells"].get(self._cmp_sel or "")
        if cell is None or self.busy: return
        js=copy.deepcopy(cell["device"])
        try: check_device_json(js); parts=self._device_parts(js)
        except Exception as e: messagebox.showerror("Compare devices",str(e),parent=self._cmp_top); return
        self._apply_device_json(js,*parts,src=cell["name"],label=f"comparison cell '{cell['name']}'")
        self.sv.set(f"Comparison cell '{cell['name']}' is in the editor - change it and press 'Put the editor's "
                    f"device here' to store it back"); self.lift()
    def _cmp_rename(self,key=None):
        from tkinter import simpledialog
        key=key or self._cmp_sel; cell=self._cmp["cells"].get(key or "")
        if cell is None: return
        v=simpledialog.askstring("Rename cell","Name of the cell:",initialvalue=cell["name"],parent=self._cmp_top)
        if v and v.strip(): cell["name"]=v.strip(); self._cmp_changed(); self._cmp_draw(); self._cmp_table()
    def _cmp_clear(self):
        k=self._cmp_sel
        if not k or k not in self._cmp["cells"] or self.busy or self._cmp_sce_fixed(): return
        if not messagebox.askyesno("Compare devices",f"Remove '{self._cmp['cells'][k]['name']}' from the table?",
                                   parent=self._cmp_top): return
        del self._cmp["cells"][k]; self._cmp_data.pop(k,None); self._cmp_changed(); self._cmp_draw(); self._cmp_table()
    def _cmp_header(self,which,i):
        from tkinter import simpledialog
        lst=self._cmp["rows" if which=="row" else "cols"]
        v=simpledialog.askstring("Rename",f"Name of {which} {i+1}:",initialvalue=lst[i],parent=self._cmp_top)
        if v and v.strip(): lst[i]=v.strip(); self._cmp_changed(); self._cmp_draw()
    def _cmp_fill_win(self):
        if self._cmp_sce_fixed(): return
        k=self._cmp_sel; cell=self._cmp["cells"].get(k or "")
        if cell is None or self.busy:
            messagebox.showinfo("Fill","Click a cell that holds a device: it is the starting point, and the cells to "
                                "its right (or below it) get its device with one thing changed.",parent=self._cmp_top); return
        r,c=cmp_rc(k); dev=cell["device"]
        top=tk.Toplevel(self._cmp_top); top.title("Fill a row or a column"); top.configure(bg=C["panel"])
        top.transient(self._cmp_top)
        pn=dict(bg=C["panel"])
        tk.Label(top,text=f"From cell {r+1},{c+1}: '{cell['name']}'.  The first value replaces this cell, the next ones go "
                          f"to the cells after it; every one is a copy of this device with one thing changed.",
                 **pn,fg=C["sub"],font=self.F["small"],wraplength=520,justify="left").pack(fill=tk.X,padx=10,pady=(8,4))
        g=tk.Frame(top,**pn); g.pack(fill=tk.X,padx=10,pady=4)
        dirv=tk.StringVar(value="row")
        tk.Label(g,text="Direction",**pn,fg=C["sub"],font=self.F["ui"]).grid(row=0,column=0,sticky="w",pady=2)
        f=tk.Frame(g,**pn); f.grid(row=0,column=1,sticky="w")
        for v,lab in (("row","along the row (to the right)"),("col","down the column")):
            tk.Radiobutton(f,text=lab,variable=dirv,value=v,**pn,fg=C["text"],selectcolor=C["field"],
                           activebackground=C["panel"],font=self.F["ui"]).pack(side=tk.LEFT,padx=2)
        kinds=[lab for _,lab in CMP_VARY]; kv=tk.StringVar(value=kinds[0])
        tk.Label(g,text="Change",**pn,fg=C["sub"],font=self.F["ui"]).grid(row=1,column=0,sticky="w",pady=2)
        kcb=ttk.Combobox(g,textvariable=kv,values=kinds,state="readonly",width=42,font=self.F["ui"]); kcb.grid(row=1,column=1,sticky="w")
        tk.Label(g,text="Which",**pn,fg=C["sub"],font=self.F["ui"]).grid(row=2,column=0,sticky="w",pady=2)
        tv=tk.StringVar(); tcb=ttk.Combobox(g,textvariable=tv,values=[],state="readonly",width=52,font=self.F["ui"])
        tcb.grid(row=2,column=1,sticky="w")
        tk.Label(g,text="Values",**pn,fg=C["sub"],font=self.F["ui"]).grid(row=3,column=0,sticky="w",pady=2)
        vv=tk.StringVar(); tk.Entry(g,textvariable=vv,width=44,bg=C["field"],fg=C["text"],insertbackground=C["text"],
                                    relief="flat",font=self.F["mono"]).grid(row=3,column=1,sticky="w")
        hint=tk.Label(g,text="",**pn,fg=C["sub"],font=self.F["small"]); hint.grid(row=4,column=1,sticky="w")
        hv=tk.BooleanVar(value=True)
        tk.Checkbutton(g,text="name the columns / rows after the values",variable=hv,**pn,fg=C["text"],
                       selectcolor=C["field"],activebackground=C["panel"],font=self.F["ui"]).grid(row=5,column=1,sticky="w",pady=2)
        regs=cmp_regions(dev); semi=[(i,tx) for i,tx in regs if dev["regs"][i].get("mat") not in INSULATORS]
        mats=sorted({rg.get("mat") for rg in dev["regs"]})
        def kind_of(): return CMP_VARY[kinds.index(kv.get())][0]
        def upd(_=None):
            kd=kind_of()
            if kd=="doping": opts=[tx for _,tx in semi]; hint.config(text="e.g. 1e15, 3e15, 1e16 (cm⁻³)")
            elif kd=="material": opts=[tx for _,tx in regs]; hint.config(text="e.g. Si, 4H-SiC, GaN")
            elif kd=="allmat": opts=mats; hint.config(text="e.g. Si, 4H-SiC, GaN  (every region of the chosen material)")
            elif kd=="T": opts=[]; hint.config(text="e.g. 300, 375, 450 (K)")
            elif kd=="f": opts=[]; hint.config(text="e.g. 1e3, 1e5, 1e6 (Hz) - the cell's transient source")
            elif kd=="tau": opts=[]; hint.config(text="e.g. 1e-7, 1e-6, 1e-5 (s) - the background SRH lifetime")
            else: opts=[]; hint.config(text="e.g. -200, -1500, -1500 (V): each cell's own sweep range")
            tcb.configure(values=opts,state="readonly" if opts else "disabled"); tv.set(opts[0] if opts else "")
        kcb.bind("<<ComboboxSelected>>",upd); upd()
        def go():
            kd=kind_of()
            try:
                vals,labs=cmp_parse_values(kd,vv.get())
                if kd=="doping": tgt=semi[[tx for _,tx in semi].index(tv.get())][0]
                elif kd=="material": tgt=regs[[tx for _,tx in regs].index(tv.get())][0]
                elif kd=="allmat": tgt=tv.get()
                else: tgt=None
                cmp_fill(self._cmp,r,c,dirv.get(),kd,tgt,vals,labs,name_headers=hv.get())
            except (ValueError,IndexError) as e:
                messagebox.showerror("Fill",str(e) or "choose what to change",parent=top); return
            top.destroy(); self._cmp_changed(); self._cmp_reload()
            self._cmp_msg(f"Filled {len(vals)} cell(s) from '{cell['name']}' - ▶ Run missing computes them")
        bf=tk.Frame(top,**pn); bf.pack(fill=tk.X,padx=10,pady=(4,10))
        self._btn(bf,"Fill",go,bg=C["green"],fg="#03130a").pack(side=tk.RIGHT,padx=3)
        self._btn(bf,"Cancel",top.destroy,bg=C["border"]).pack(side=tk.RIGHT,padx=3)
    def _cmp_same_sweep(self):
        if self._cmp_sce_fixed(): return
        k=self._cmp_sel; cell=self._cmp["cells"].get(k or "")
        if cell is None or self.busy:
            messagebox.showinfo("Same sweep","Click the cell whose sweep the others should get.",parent=self._cmp_top); return
        sw=cell["device"].get("sweep") or {}
        if not messagebox.askyesno("Same sweep",f"Give every other cell the sweep of '{cell['name']}': {sw.get('tgt')} "
                                   f"{float(sw.get('Vs',0)):g} → {float(sw.get('Ve',0)):g} V, {sw.get('N')} points"
                                   f"{', BV knee '+format(float(sw.get('bv') or 0),'g')+' A/cm²' if sw.get('bv') else ''}? "
                                   f"(Cells without a terminal '{sw.get('tgt')}' keep their own.)",parent=self._cmp_top): return
        done,skip=cmp_copy_sweep(self._cmp,k)
        self._cmp_changed(); self._cmp_reload()
        self._cmp_msg(f"Sweep copied to {len(done)} cell(s)"+(f"; kept their own (no terminal '{sw.get('tgt')}'): "
                      +", ".join(skip) if skip else ""))
    # ── selection, clicks
    def _cmp_select(self,key):
        self._cmp_sel=key; cell=self._cmp["cells"].get(key or "")
        if key is None: txt=""
        else:
            r,c=cmp_rc(key); txt=f"cell {r+1},{c+1}: "+(cell["name"] if cell else "(empty)")
        try: self._cmp_sel_lbl.config(text=txt)
        except Exception: pass
        try:
            if key in self._cmp_tv.get_children() and key not in self._cmp_tv.selection(): self._cmp_tv.selection_set(key)
        except Exception: pass
    def _cmp_tv_sel(self):
        s=self._cmp_tv.selection()
        if s and s[0]!=self._cmp_sel: self._cmp_select(s[0]); self._cmp_draw()
    def _cmp_click(self,ev):
        key=getattr(ev.inaxes,"_cmp_key",None) if ev.inaxes is not None else None
        if key is None: return
        self._cmp_select(key); self._cmp_draw()
        if ev.button!=1 or ev.dblclick:
            cell=self._cmp["cells"].get(key); d=self._cmp_data.get(key)
            m=tk.Menu(self._cmp_top,tearoff=0,bg=C["panel"],fg=C["text"],activebackground=C["accent"],
                      activeforeground="white",font=self.F["ui"])
            m.add_command(label="Put the editor's device here",command=self._cmp_put_editor)
            if cell is not None:
                m.add_command(label="Load into the editor",command=self._cmp_to_editor)
                if d is not None and not d.get("stale"):
                    m.add_command(label="Open in the main window"+(" (fields solved first: light copy)" if d.get("light") else ""),
                                  command=self._cmp_open_cell)
                m.add_command(label="Run this cell",command=lambda:self._cmp_run("sel"))
                m.add_command(label="Fill a row / column from here…",command=self._cmp_fill_win)
                m.add_command(label="Rename…",command=self._cmp_rename)
                m.add_separator(); m.add_command(label="Clear",command=self._cmp_clear)
            w=self._cmp_cv.get_tk_widget()
            try: m.tk_popup(w.winfo_rootx()+int(ev.x),w.winfo_rooty()+int(w.winfo_height()-ev.y))
            finally: m.grab_release()
    def _cmp_pick(self,ev):
        h=getattr(ev.artist,"_cmp_hdr",None)
        if h is not None: self.after(10,lambda:self._cmp_header(*h))
    def _cmp_pt_moved(self,v):
        k=int(round(float(v)))
        if k!=self.cmp_pt.get(): self.cmp_pt.set(k); self._debounce("_cmp_pt_id",self._cmp_draw,80)
    def _cmp_msg(self,txt):
        try: self._cmp_status.config(text=txt)
        except Exception: pass
    # ── results
    def _cmp_folder(self):
        p=self._cmp.get("_path"); return cmp_results_dir(p) if p else None
    def _cmp_bundled(self):
        b=self._cmp.get("bundled")
        if not b: return None
        f=os.path.join(CMP_EXAMPLES,str(b)); return f if os.path.isdir(f) else None
    def _cmp_read(self,p):
        """A cell's results (cached while the file does not change)."""
        mt=os.path.getmtime(p); cache=self.__dict__.setdefault("_cmp_cache",{})
        hit=cache.get(p)
        if hit is None or hit[0]!=mt: hit=(mt,cmp_load_cell(p)); cache[p]=hit
        return dict(hit[1]) if hit[1] is not None else None
    def _cmp_is_sce(self): return self._cmp.get("kind")=="sce"
    def _cmp_bars(self):
        """The short-channel grid's own views (radio buttons next to Maps and
        Curves) and its extras bar: shown only while that grid is loaded."""
        sce=self._cmp_is_sce()
        try:
            for rb in self._cmp_sce_rb:
                if sce: rb.pack(side=tk.LEFT,padx=3,before=self._cmp_qty_cb)
                else: rb.pack_forget()
            if sce:
                self._cmp_bar_sce.pack(fill=tk.X,pady=(2,0))
                for w in (self._cmp_pt_hdr,self._cmp_pt_scale,self._cmp_pt_lbl): w.pack_forget()
            else:
                if not self._cmp_pt_hdr.winfo_manager():
                    self._cmp_pt_hdr.pack(side=tk.LEFT,after=self._cmp_qty_cb)
                    self._cmp_pt_scale.pack(side=tk.LEFT,padx=2,after=self._cmp_pt_hdr)
                    self._cmp_pt_lbl.pack(side=tk.LEFT,after=self._cmp_pt_scale)
                self._cmp_bar_sce.pack_forget()
                if self.cmp_view.get() in ("depletion","barrier","transfer"): self.cmp_view.set("maps")
        except Exception: pass
    def _cmp_sce_reload(self):
        """The short-channel grid's cells: the comparison's folder first, then
        the results that come with the program (the chosen mesh)."""
        fine=bool(self.cmp_sce_fine.get()); folder=self._cmp_folder(); self._cmp_sce={}; self._cmp_data={}
        bad=[]; nb=0; prog=set()
        for a in SCE_ARCH:
            for L in SCE_L:
                k=sce_cmp_key(self._cmp,a,L)
                if k is None: continue
                for f,bund in ((folder,False),(SCE_BUNDLED,True)):
                    if not f: continue
                    p=sce_cell_path(f,a,L,fine)
                    if not os.path.isfile(p): continue
                    try: c=sce_load_cell(p)
                    except Exception as e: bad.append(f"{os.path.basename(p)} ({e})"); continue
                    if c is None: continue
                    c["bundled"]=bund; self._cmp_sce[(a,L)]=c; self._cmp_data[k]=sce_cmp_panel(c)
                    if bund: nb+=1; prog.add(c.get("program","?"))
                    break
        n=len(self._cmp_sce); mesh="fine" if fine else "normal"
        msg=(f"{n} of 9 cells ({mesh} mesh)"+(f"; {nb} come with the program (SemiSim {', '.join(sorted(prog))})" if nb else "")
             +("" if n==9 else " - ▶ Run missing computes the rest (all nine take minutes on the normal mesh, about "
                               "four times as long on the fine one)")+"   ·   click a panel: open that device in the main window")
        if bad: msg+="\nUnreadable: "+", ".join(bad)
        self._cmp_sce_note=msg; self._cmp_sce_legend()
        self._cmp_select(self._cmp_sel); self._cmp_draw(); self._cmp_table()
    def _cmp_sce_legend(self):
        v=self.cmp_view.get()
        self._cmp_msg(getattr(self,"_cmp_sce_note","")+"\n"+self.SCE_LEGEND.get(v,"")+"  "+self.SCE_VERDICT)
    def _cmp_view_changed(self):
        if self._cmp_is_sce(): self._cmp_sce_legend()
        self._cmp_draw()
    def _cmp_reload(self):
        """Read every cell's results file: the comparison's own folder first,
        then the results that come with an example; a result whose device
        was changed since is kept but marked stale."""
        self._cmp_bars()
        if self._cmp_is_sce(): return self._cmp_sce_reload()
        self._cmp_data={}; folder=self._cmp_folder(); bfold=self._cmp_bundled(); bad=[]
        for k,cell in self._cmp["cells"].items():
            for f,bund in ((folder,False),(bfold,True)):
                if not f: continue
                p=cmp_cell_path(f,cell)
                if not os.path.isfile(p): continue
                try: d=self._cmp_read(p)
                except Exception as e: bad.append(f"{os.path.basename(p)} ({e})"); continue
                if d is None: continue
                d["bundled"]=bund; d["stale"]=d.get("dhash")!=cmp_device_hash(cell["device"])
                if bund and d["stale"]: continue
                self._cmp_data[k]=d; break
        n=len(self._cmp["cells"]); ok=sum(1 for d in self._cmp_data.values() if not d["stale"])
        st=sum(1 for d in self._cmp_data.values() if d["stale"]); nb=sum(1 for d in self._cmp_data.values() if d["bundled"])
        txt=(f"{n} device(s) in {len(self._cmp['rows'])} × {len(self._cmp['cols'])} cells; {ok} computed"
             +(f" ({nb} come with the program)" if nb else "")+(f", {st} changed since computed" if st else "")
             +("" if ok==n else " - ▶ Run missing computes the rest")
             +("   ·   not saved yet: Run asks where" if not self._cmp.get("_path") else ""))
        if not n: txt=("Empty table.  Load a device in the main window (template, your edits), set up its sweep on the Sweep "
                       "page, click a cell here and press 'Put the editor's device here'.  'Fill a row / column…' then makes "
                       "variants (doping, material, temperature, sweep end).  Or open one of the Examples.")
        if bad: txt+="\nUnreadable: "+", ".join(bad)
        self._cmp_msg(txt); self._cmp_select(self._cmp_sel); self._cmp_draw(); self._cmp_table()
    def _cmp_run(self,mode):
        """Compute cells: 'missing' (no up-to-date result), 'all' or 'sel' (the selected one)."""
        if self.busy: return
        if self._cmp_is_sce(): return self._cmp_sce_run(mode)
        cells=self._cmp["cells"]
        if not cells: messagebox.showinfo("Compare devices","Put devices into the cells first.",parent=self._cmp_top); return
        order=[cmp_key(r,c) for r in range(len(self._cmp["rows"])) for c in range(len(self._cmp["cols"]))]
        if mode=="sel": keys=[self._cmp_sel] if self._cmp_sel in cells else []
        elif mode=="all": keys=[k for k in order if k in cells]
        else: keys=[k for k in order if k in cells and (k not in self._cmp_data or self._cmp_data[k]["stale"])]
        if not keys:
            self._cmp_msg("Nothing to compute: every cell has its results ('Run all again' computes them anew)."
                          if mode=="missing" else "Click a cell that holds a device first."); return
        if not self._cmp.get("_path"):
            messagebox.showinfo("Compare devices","Save the comparison first: its results go into a folder next to it.",
                                parent=self._cmp_top)
            if not self._cmp_save_as(): return
        elif self._cmp_dirty: self._cmp_save()
        folder=self._cmp_folder(); plane,pos=self._cmp.get("plane","auto"),float(self._cmp.get("pos",0.5))
        todo={k:copy.deepcopy(cells[k]) for k in keys}
        job=Job("sweep",len(keys)); job.nthreads=self._nthreads()
        self._c_sig=None; self._c_ok=False; self._c_sol=None            # the core will hold the cells' devices
        self._log(f"Comparison '{self._cmp['title']}': computing {len(keys)} cell(s) → {folder}")
        self._cmp_msg(f"Computing {len(keys)} cell(s)… each is saved as soon as it is done (Stop keeps the finished ones)")
        def work(job):
            done=[]; errs=[]
            for i,k in enumerate(keys):
                if job.stop: break
                cell=todo[k]; job.tag=f"cell {i+1}/{len(keys)} {cell['name']} · "
                try: c=cmp_run_cell(cell,folder,plane,pos,job,job.nthreads)
                except Exception as e:
                    errs.append(f"{cell['name']}: {e}"); continue
                if c is None: break
                self._q.put(("call",lambda k=k,c=c:self._cmp_cell_done(k,c)))
                done.append(k)
            return dict(done=done,errs=errs,stopped=job.stop,n=len(keys),t0=job.t0)
        self._start(job,work,self._cmp_run_done)
    def _cmp_sce_run(self,mode):
        """Compute short-channel cells (the gate-off states and the transfer
        curves at both V_D) into the comparison's folder."""
        fine=bool(self.cmp_sce_fine.get())
        keyed={sce_cmp_key(self._cmp,a,L):(a,L) for a in SCE_ARCH for L in SCE_L}
        if mode=="sel": cells=[keyed[self._cmp_sel]] if self._cmp_sel in keyed else []
        elif mode=="all": cells=[(a,L) for L in SCE_L for a in SCE_ARCH]
        else: cells=[(a,L) for L in SCE_L for a in SCE_ARCH if (a,L) not in getattr(self,"_cmp_sce",{})]
        if not cells:
            self._cmp_msg("All nine cells are shown - 'Run all again' computes them anew on this computer."
                          if mode=="missing" else "Click a cell first."); return
        if not self._cmp.get("_path"):
            messagebox.showinfo("Compare devices","Save the comparison first: its results go into a folder next to it.",
                                parent=self._cmp_top)
            if not self._cmp_save_as(): return
        folder=self._cmp_folder()
        try: os.makedirs(folder,exist_ok=True)
        except OSError as e: messagebox.showerror("Compare devices",f"Cannot use the folder {folder}:\n{e}",parent=self._cmp_top); return
        job=Job("sweep",len(cells)); job.nthreads=self._nthreads()
        self._c_sig=None; self._c_ok=False; self._c_sol=None
        self._log(f"Short-channel grid: computing {len(cells)} cell(s), {'fine' if fine else 'normal'} mesh → {folder}")
        self._cmp_msg(f"Computing {len(cells)} cell(s)… each is saved as soon as it is done (Stop keeps the finished ones)")
        def work(job):
            done=[]
            for i,(a,L) in enumerate(cells):
                if job.stop: break
                job.tag=f"cell {i+1}/{len(cells)} {SCE_NAMES[(a,L)]} · "
                c=sce_run_cell(a,L,folder=folder,fine=fine,job=job,nthreads=job.nthreads)
                if c is None: break
                self._q.put(("call",lambda c=c:self._cmp_sce_done(c)))
                done.append((a,L))
            return dict(done=done,errs=[],stopped=job.stop,n=len(cells),t0=job.t0)
        self._start(job,work,self._cmp_run_done)
    def _cmp_sce_done(self,c):
        m=c["metrics"]
        self._log(f"Short-channel grid: {c['name']}: {m['verdict']}, SS {m['SS']:.0f} mV/dec, "
                  f"DIBL {m['DIBL']:.0f} mV/V, I_off {m['Ioff']:.1e} A/µm ({c['dt']:.0f} s)")
        if getattr(self,"_cmp_top",None) is not None and self._cmp_top.winfo_exists(): self._cmp_sce_reload()
    def _cmp_cell_done(self,k,c):
        cell=self._cmp["cells"].get(k)
        if cell is None or cell["id"]!=c["id"]: return
        c["bundled"]=False; c["stale"]=c["dhash"]!=cmp_device_hash(cell["device"]); self._cmp_data[k]=c
        m=c["metrics"]
        self._log(f"Comparison: {c['name']}: {self._cmp_summary(m)} ({c['dt']:.0f} s)")
        if getattr(self,"_cmp_top",None) is not None and self._cmp_top.winfo_exists(): self._cmp_draw(); self._cmp_table()
    def _cmp_run_done(self,r):
        dt=time.time()-r["t0"]
        txt=f"{len(r['done'])} of {r['n']} cell(s) computed in {dt/60:.1f} min"+(" - stopped" if r["stopped"] else "")
        if r["errs"]: txt+="\nNot computed: "+"; ".join(r["errs"])
        self.sv.set("Comparison: "+txt.split("\n")[0]); self._cmp_msg(txt)
        if r["errs"]: self._log("Comparison: "+"; ".join(r["errs"]))
    def _cmp_open_cell(self):
        d=self._cmp_data.get(self._cmp_sel or "")
        if self._cmp_is_sce():
            if d is None or self.busy or not d.get("path"):
                messagebox.showinfo("Compare devices","Click a computed cell first.",parent=self._cmp_top); return
            self._load_results(d["path"]); self.lift(); return
        if d is None or self.busy:
            messagebox.showinfo("Compare devices","Click a computed cell first.",parent=self._cmp_top); return
        self._load_results(d["path"]); self.lift()
    # ── numbers
    @staticmethod
    def _cmp_summary(m):
        f=lambda v,fmt: (format(v,fmt) if isinstance(v,(int,float)) and v==v else "–")
        if m.get("kind")=="transient": return tr_summary(m,tiny=True)
        if m.get("kind")=="sce": return f"{m.get('verdict','?')}: SS {f(m.get('SS'),'.0f')} mV/dec, DIBL {f(m.get('DIBL'),'.0f')} mV/V"
        if m.get("kind")=="transfer": return f"V_th {f(m.get('Vth'),'.3g')} V, SS {f(m.get('SS'),'.0f')} mV/dec"
        if "BV" in m: return f"BV {f(m['BV'],'.4g')} V, E_max {f(m.get('Emax'),'.3g')} MV/cm"
        if "BV_stall" in m: return f"BV ≈ {f(m['BV_stall'],'.4g')} V (solver stall), E_max {f(m.get('Emax'),'.3g')} MV/cm"
        if "BV_above" in m: return f"BV > {f(m['BV_above'],'.4g')} V, E_max {f(m.get('Emax'),'.3g')} MV/cm"
        if "Ronsp" in m: return f"R_on,sp {f(m['Ronsp'],'.4g')} mΩ·cm²"
        return f"{m.get('conv','?')}/{m.get('npts','?')} points, E_max {f(m.get('Emax'),'.3g')} MV/cm"
    def _cmp_rows(self):
        out=[]
        f=lambda v,fmt: (format(v,fmt) if isinstance(v,(int,float)) and v==v else "–")
        if self._cmp_is_sce():
            for r in range(len(self._cmp["rows"])):
                for c in range(len(self._cmp["cols"])):
                    k=cmp_key(r,c); cell=self._cmp["cells"].get(k)
                    if cell is None: continue
                    d=self._cmp_data.get(k); swt=f"Gate 0 → {SCE_VDD:g} V at V_D {SCE_VDL:g} / {SCE_VDD:g} V"
                    if d is None: out.append((k,[cell["name"],swt]+["–"]*13+["not computed"])); continue
                    m=d["metrics"]
                    st=(f"{m.get('verdict','?')}, DIBL {f(m.get('DIBL'),'.0f')} mV/V, I_off {f(m.get('Ioff'),'.1e')} A/µm · "
                        +("comes with the program" if d["bundled"] else f"computed {d.get('created','?')}")
                        +f" (SemiSim {d.get('program','?')})")
                    out.append((k,[cell["name"],swt,"2 sweeps","–","–","–","–",f(m.get("Vth"),".3g"),f(m.get("SS"),".1f"),
                                   "–","–","–","–","–",f(m.get("dt"),".0f"),st]))
            return out
        for r in range(len(self._cmp["rows"])):
            for c in range(len(self._cmp["cols"])):
                k=cmp_key(r,c); cell=self._cmp["cells"].get(k)
                if cell is None: continue
                sw=cell["device"].get("sweep") or {}; d=self._cmp_data.get(k)
                swt=f"{sw.get('tgt')} {float(sw.get('Vs',0)):g} → {float(sw.get('Ve',0)):g} V"
                if cell["device"].get("run")=="transient": swt=tr_source_text(cell["device"].get("transient"))
                if d is None: out.append((k,[cell["name"],swt]+["–"]*13+["not computed"])); continue
                m=d["metrics"]
                bv=(f(m.get("BV"),".4g") if "BV" in m else ("≈ "+f(m["BV_stall"],".4g")+" stall") if "BV_stall" in m
                    else (("> "+f(m["BV_above"],".4g")) if "BV_above" in m else "–"))
                st=("changed since computed - run again" if d["stale"] else
                    ("comes with the program" if d["bundled"] else f"computed {d.get('created','?')}")
                    +f" (SemiSim {d.get('program','?')})")
                pts=f"{m.get('conv','?')}/{m.get('npts','?')}" if m.get("kind")!="transient" else f"{m.get('npts','?')} steps"
                out.append((k,[cell["name"],swt,pts,bv,f(m.get("Vlast"),".4g"),
                               f(m.get("Jlast"),".3g"),f(m.get("Ronsp"),".4g"),f(m.get("Vth"),".3g"),f(m.get("SS"),".1f"),
                               f(m.get("eta"),".3f"),f(m.get("IRM"),".3g"),fmt_time(m["trr"]) if "trr" in m else "–",
                               f(m["Qrr"]*1e6 if "Qrr" in m else None,".3g"),
                               f(m.get("Emax"),".3g"),f(m.get("dt"),".0f"),st]))
        return out
    def _cmp_table(self):
        tv=getattr(self,"_cmp_tv",None)
        if tv is None: return
        try: tv.delete(*tv.get_children())
        except Exception: return
        rows=self._cmp_rows()
        for k,vals in rows: tv.insert("","end",iid=k,values=vals)
        if self._cmp_sel in tv.get_children(): tv.selection_set(self._cmp_sel)
        cols=[c for c,_,_ in self.CMP_COLS]; keep={"cell","sweep","pts","dt","state"}
        used=[c for i,c in enumerate(cols) if c in keep or any(v[i] not in ("–","") for _,v in rows)]
        try: tv.configure(displaycolumns=used if any(m for m in self._cmp_data.values()) else cols)
        except Exception: pass
    def _cmp_csv(self):
        import csv
        p=filedialog.asksaveasfilename(parent=self._cmp_top,defaultextension=".csv",filetypes=[("CSV","*.csv")],
                                       initialfile="comparison.csv")
        if not p: return
        try:
            with open(p,"w",newline="",encoding="utf-8") as f:
                w=csv.writer(f); w.writerow(["row","column"]+[lab for _,lab,_ in self.CMP_COLS])
                for k,vals in self._cmp_rows():
                    r,c=cmp_rc(k); w.writerow([self._cmp["rows"][r],self._cmp["cols"][c]]+vals)
            self._cmp_msg(f"Saved {p}")
        except Exception as e: messagebox.showerror("CSV",str(e),parent=self._cmp_top)
    # ── drawing
    def _cmp_qkey(self):
        lab=self.cmp_qty.get()
        return next((k for k,l,_ in CMP_QTY if l==lab),"E")
    @staticmethod
    def _cmp_pidx(d,k):
        n=len(d["cuts"]); return 0 if n<=1 else int(round(min(max(k,0),CMP_STORE-1)/(CMP_STORE-1)*(n-1)))
    def _cmp_cut(self,d,k):
        """Which stored cut a map shows: the point slider's, or for a short-
        channel panel the V_D chosen on its bar."""
        if d.get("sce_c") is not None:
            return min(len(d["cuts"])-1,0 if self.cmp_sce_vd.get()=="lo" else 1)
        return self._cmp_pidx(d,k)
    def _cmp_field(self,d,q,k):
        st=d["static"]
        if q=="dop": return np.asarray(st.get("dop"),float)
        if not d["cuts"]: return None
        c=d["cuts"][self._cmp_cut(d,k)]; a=c.get(q)
        return None if a is None else np.asarray(a,float)
    def _cmp_scale(self,q,k):
        """One colour range for every cell (the same scale), from all their maps."""
        vals=[]
        for d in self._cmp_data.values():
            if d.get("stale"): continue
            a=self._cmp_field(d,q,k)
            if a is not None and np.isfinite(a).any(): vals.append(a[np.isfinite(a)])
        if not vals: return None
        v=np.concatenate(vals); hi=float(np.max(v)); lo=float(np.min(v))
        if q=="E": return 0.,max(hi,1e-6)
        if q in ("lgn","lgp"): return max(lo,hi-16.),hi
        if q=="gen": return max(lo,hi-10.),hi
        if q=="dop": m=float(np.max(np.abs(v))) or 1.; return -m,m
        return lo,(hi if hi>lo else lo+1e-9)
    def _cmp_draw(self):
        if getattr(self,"_cmp_top",None) is None or not self._cmp_top.winfo_exists(): return
        if self._cmp_is_sce() and self.cmp_view.get() in ("depletion","barrier","transfer"):
            self._sce_draw_into(self._cmp_fig,getattr(self,"_cmp_sce",{}),self.cmp_view.get(),self.cmp_sce_vd.get(),
                                keyof=lambda a,L:sce_cmp_key(self._cmp,a,L),sel=self._cmp_sel,title=self._cmp["title"])
            self._cmp_cv.draw_idle(); return
        fig=self._cmp_fig; fig.clear(); cmp=self._cmp; nr,nc=len(cmp["rows"]),len(cmp["cols"])
        view=self.cmp_view.get(); q=self._cmp_qkey(); kp=int(self.cmp_pt.get())
        if any(d.get("tr") is not None for d in self._cmp_data.values()):      # snapshots over the last period
            self._cmp_pt_lbl.config(text="end of the period" if kp>=CMP_STORE-1 else ("start of the period" if kp==0
                                    else f"{kp}/{CMP_STORE-1} of the period"))
        else:
            self._cmp_pt_lbl.config(text="last converged" if kp>=CMP_STORE-1 else ("first point" if kp==0 else
                                    f"point {kp+1} of {CMP_STORE}"))
        if view=="curves" and self.cmp_overlay.get():
            self._cmp_overlay(fig); self._cmp_cv.draw_idle(); return
        maps=view=="maps"
        gs=fig.add_gridspec(nr,nc,left=0.075,right=0.915 if maps else 0.985,top=0.86 if nr<4 else 0.89,bottom=0.075,
                            wspace=0.3,hspace=0.55 if nr<4 else 0.7)
        sc=self._cmp_scale(q,kp) if (maps and self.cmp_same.get()) else None
        im=None; qlab,qunit=next(((l,u) for k,l,u in CMP_QTY if k==q),("",""))
        for r in range(nr):
            for c in range(nc):
                k=cmp_key(r,c); ax=fig.add_subplot(gs[r,c]); ax._cmp_key=k
                if r==0:
                    t=ax.annotate(cmp["cols"][c],xy=(0.5,1.0),xycoords="axes fraction",xytext=(0,27),
                                  textcoords="offset points",ha="center",va="bottom",fontsize=10.5,color=C["text"],
                                  fontweight="bold",picker=True)
                    t._cmp_hdr=("column",c)
                if c==0:
                    t=ax.annotate(cmp["rows"][r],xy=(0.,0.5),xycoords="axes fraction",xytext=(-50,0),
                                  textcoords="offset points",rotation=90,ha="center",va="center",fontsize=10.5,
                                  color=C["text"],fontweight="bold",picker=True)
                    t._cmp_hdr=("row",r)
                cell=cmp["cells"].get(k); d=self._cmp_data.get(k)
                for sp in ax.spines.values():
                    sp.set_edgecolor(C["accent"] if k==self._cmp_sel else C["border"])
                    sp.set_linewidth(2.2 if k==self._cmp_sel else 0.8)
                if cell is None or d is None:
                    ax.set_xticks([]); ax.set_yticks([])
                    msg=("empty\nclick, then 'Put the\neditor's device here'" if cell is None else
                         f"{cell['name']}\nnot computed\n▶ Run missing")
                    ax.text(0.5,0.5,msg,ha="center",va="center",transform=ax.transAxes,color=C["sub"],fontsize=8.5)
                    continue
                m=d["metrics"]
                try:
                    if maps: im=self._cmp_map(ax,d,q,kp,sc,xlabel=(r==nr-1)) or im
                    else: self._cmp_iv(ax,d,xlabel=(r==nr-1))
                except Exception as e:
                    ax.text(0.5,0.5,f"cannot draw: {e}",ha="center",va="center",transform=ax.transAxes,color=C["red"],fontsize=8)
                Vp=d["points"][self._cmp_cut(d,kp)] if (maps and d["points"]) else None
                nm=cell["name"]; nm=nm if len(nm)<=46 else "…"+nm[-45:]
                at="" if Vp is None else (f" · map at t = {fmt_time(Vp)}" if d.get("tr") is not None else
                                          f" · map at V_D = {Vp:.4g} V" if d.get("sce_c") is not None else f" · map at {Vp:.4g} V")
                ttl=f"{nm}{at}\n{self._cmp_summary(m)}"
                ax.set_title(ttl,fontsize=7.5,color=C["sub"],loc="left",pad=3)
                if d.get("stale"):
                    ax.text(0.5,0.5,"changed since computed\n▶ Run missing",ha="center",va="center",transform=ax.transAxes,
                            color=C["yellow"],fontsize=9,fontweight="bold",zorder=30,
                            bbox=dict(boxstyle="round,pad=0.3",facecolor=C["panel"],edgecolor=C["yellow"],alpha=0.85))
        if maps and im is not None:
            cax=fig.add_axes([0.93,0.25,0.012,0.5]); cb=fig.colorbar(im,cax=cax)
            cb.set_label(f"{qlab} ({qunit})",color=C["text"],fontsize=9); cb.ax.tick_params(colors=C["sub"],labelsize=8)
        sub=(f"{qlab} - {'same colour scale for all' if sc else 'own colour scale per cell'}; white lines: depletion "
             f"edges, dashed: junctions" if maps else "I-V curve of every cell (its own sweep), or I(t) of a transient; "
             "BV / V_th / I_RM marked, grey dots: below the solver's resolution")
        fig.suptitle(f"{cmp['title']}   ·   {sub}",color=C["text"],fontsize=10.5,y=0.985)
        self._cmp_cv.draw_idle()
    def _cmp_map(self,ax,d,q,kp,sc,xlabel=True):
        from matplotlib.colors import ListedColormap
        st=d["static"]; h=np.asarray(st["h"],float); v=np.asarray(st["v"],float)
        span=max(np.ptp(h),np.ptp(v)); um=span>2000.; f=1e-3 if um else 1.
        H,Vv=h*f,v*f; kind=np.asarray(st["kind"])
        bgk=np.ma.masked_where(kind==0,kind.astype(float))
        ax.pcolormesh(H,Vv,bgk,cmap=ListedColormap([C["ins"],C["metal"]]),vmin=1,vmax=2,shading="nearest")
        Q=self._cmp_field(d,q,kp)
        cm={"E":"E","phi":"phi","lgn":"sce","lgp":"sce","dop":"dop","gen":"gen"}[q]
        vmin,vmax=sc if sc else (None,None)
        if Q is not None and sc is None and np.isfinite(Q).any():
            a=Q[np.isfinite(Q)]; vmin,vmax=float(a.min()),float(a.max())
            if q=="E": vmin=0.
            elif q in ("lgn","lgp"): vmin=max(vmin,vmax-16.)
            elif q=="gen": vmin=max(vmin,vmax-10.)
            elif q=="dop": mm=max(abs(vmin),abs(vmax)) or 1.; vmin,vmax=-mm,mm
            if vmax<=vmin: vmax=vmin+1e-9
        im=None
        if Q is not None:
            im=ax.pcolormesh(H,Vv,np.ma.masked_invalid(Q),cmap=cmap_for(cm),vmin=vmin,vmax=vmax,shading="nearest")
        cut=d["cuts"][self._cmp_cut(d,kp)] if d["cuts"] else None
        Nn=np.asarray(st.get("Nnet"),float)
        with np.errstate(all="ignore"):
            if cut is not None:
                car=np.log10(10.**np.nan_to_num(np.asarray(cut["lgn"],float),nan=-300.)+
                             10.**np.nan_to_num(np.asarray(cut["lgp"],float),nan=-300.))
                lr=np.where(kind==0,car-np.log10(np.abs(Nn)),np.nan)
                if np.isfinite(lr).any() and np.nanmin(lr)<np.log10(0.5)<np.nanmax(lr):
                    ax.contour(H,Vv,lr,levels=[np.log10(0.5)],colors=C["outline"],linewidths=1.1,linestyles="solid")
            if np.isfinite(Nn).any() and np.nanmin(Nn)<0<np.nanmax(Nn):
                ax.contour(H,Vv,np.where(kind==0,np.sign(Nn),np.nan),levels=[0.],colors=C["outline"],linewidths=0.8,
                           linestyles="dashed",alpha=0.8)
            if self.cmp_eq.get() and cut is not None:
                phi=np.asarray(cut["phi"],float)
                if np.isfinite(phi).any() and np.nanmax(phi)>np.nanmin(phi):
                    lv=np.linspace(np.nanmin(phi),np.nanmax(phi),14)[1:-1]
                    ax.contour(H,Vv,phi,levels=lv,colors="#cbd5e1",linewidths=0.45,alpha=0.55,linestyles="solid")
        ax.set_xlim(H.min(),H.max())
        if d["plane"] in ("xy","yz"): ax.set_ylim(Vv.max(),Vv.min())          # y = depth, down
        else: ax.set_ylim(Vv.min(),Vv.max())
        un="µm" if um else "nm"; hn,vn={"xy":("x","y"),"xz":("x","z"),"yz":("z","y")}[d["plane"]]
        if xlabel: ax.set_xlabel(f"{hn} ({un})",fontsize=7.5,labelpad=1)
        ax.set_ylabel(f"{vn} ({un})"+(" depth" if vn=="y" else ""),fontsize=7.5,labelpad=1)
        ax.tick_params(labelsize=7)
        return im
    def _cmp_curve(self,d):
        """(V, |current|, its resolution floor, unit label, converged mask,
        resolved mask: converged and above the floor) of a cell's observed terminal."""
        R=d["R"]; m=d["metrics"]; info=d["info"]; okey=m.get("okey")
        V=np.asarray(R["V"],float); I=np.asarray(R["I"],float); cv=np.asarray(R["conv"],bool)
        gd=dict(d["groups"]); idx=gd.get(okey) or [0]
        Io=np.abs(I[:,idx].sum(axis=1)) if I.ndim==2 and len(V) else np.zeros(len(V))
        F=np.asarray(R.get("F",np.zeros_like(I)),float)
        Fo=np.abs(F[:,idx].sum(axis=1)) if F.shape==I.shape and len(V) else np.zeros(len(V))
        res=cv&(Io>=Fo)
        A=info.get("A") or []; a=float(sum(A[c] for c in idx)) if A else 0.
        if a>0: return V,Io/(a*1e4),Fo/(a*1e4),f"|J_{okey}| (A/cm²)",cv,res
        return V,Io,Fo,f"|I_{okey}| (A per cell)",cv,res
    @staticmethod
    def _cmp_short(m):
        f=lambda v,fmt: (format(v,fmt) if isinstance(v,(int,float)) and v==v else "–")
        if m.get("kind")=="transient": return tr_summary(m,short=True)
        if m.get("kind")=="sce": return f"SS {f(m.get('SS'),'.0f')}, DIBL {f(m.get('DIBL'),'.0f')}"
        if "BV" in m: return f"BV {f(m['BV'],'.4g')} V"
        if "BV_stall" in m: return f"BV ≈ {f(m['BV_stall'],'.4g')} V"
        if "Ronsp" in m: return f"R_on,sp {f(m['Ronsp'],'.3g')} mΩ·cm²"
        if m.get("Vth") is not None: return f"V_th {f(m['Vth'],'.3g')} V"
        return ""
    def _cmp_tr_curve(self,ax,d,xlabel=True,col=None,label=None):
        """A transient cell's current into its driven terminal against time (die values)."""
        tr=d["tr"]; m=d["metrics"]; t=np.asarray(tr["t"],float)
        I=np.asarray(tr["I"],float); tg=[c for c in tr.get("tgt") or [0] if I.ndim==2 and c<I.shape[1]] or [0]
        I=I[:,tg].sum(axis=1)*float(tr.get("m",1.)) if I.ndim==2 else I
        T=wave_period((tr.get("s") or {}).get("wave") or {})
        tss=m.get("t_ss")
        if tss is not None and len(t):              # stabilized cycles: only those (the start-up is in the cell's file)
            k=t>=float(tss)-1e-12*float(t[-1]); t,I=t[k]-float(tss),I[k]
        if T: tu,tf="periods",T                    # periodic: t / T - cells of other frequencies line up
        else:
            span=float(t[-1]-t[0]) if len(t) else 1.; tu,tf="s",1.
            for u,f_ in (("s",1.),("ms",1e-3),("µs",1e-6),("ns",1e-9)):
                if span>=f_*0.999: tu,tf=u,f_; break
        col=col or C["accent"]
        ax.plot(t/tf,I,color=col,lw=1.2,label=label); ax.axhline(0,color=C["sub"],lw=0.5)
        if label is None and "IRM" in m: ax.axhline(m["IRM"],color=C["red"],ls=":",lw=0.9)
        if label is None:
            if xlabel: ax.set_xlabel(("t / T (periods)"+(", stabilized" if tss is not None else "")) if tu=="periods"
                                     else f"t ({tu})",fontsize=7.5,labelpad=1)
            ax.set_ylabel("I (A)" if float(tr.get("m",1.))!=1. else "I (A per cell)",fontsize=7.5,labelpad=1)
            ax.tick_params(labelsize=7); ax.grid(True,lw=0.3,ls="--")
        return tu
    def _cmp_iv(self,ax,d,xlabel=True,col=None,label=None):
        if d.get("tr") is not None: return self._cmp_tr_curve(ax,d,xlabel,col,label)
        if d.get("sce_c") is not None: self._sce_iv(ax,d["sce_c"],legend=False,xlabel=xlabel); return "V_G"
        V,Y,Ff,ylab,cv,res=self._cmp_curve(d); m=d["metrics"]; info=d["info"]
        col=col or C["accent"]; logy=self.cmp_log.get() and m.get("kind")!="output"
        if logy:
            ax.plot(V[res&(Y>0)],Y[res&(Y>0)],color=col,marker=".",ms=3,lw=1.3,label=label)
            low=cv&~res&(Ff>0)                         # below the solver's resolution: drawn at the floor
            if low.any(): ax.plot(V[low],Ff[low],".",color=C["sub"],ms=2.5,alpha=0.6)
        else: ax.plot(V[cv],Y[cv],color=col,marker=".",ms=3,lw=1.3,label=label)
        bad=~cv
        if bad.any(): ax.plot(V[bad],np.where(Y[bad]>0,Y[bad],np.maximum(Ff[bad],1e-30)) if logy else Y[bad],
                              "x",color=C["red"],ms=4)
        if logy and ((res&(Y>0)).any() or (cv&(Ff>0)).any()): ax.set_yscale("log")
        if label is None and len(V)>1 and np.ptp(V)>0:
            pad=0.02*np.ptp(V); ax.set_xlim(V.min()-pad,V.max()+pad)
        bvv=m.get("BV",m.get("BV_stall"))
        if bvv is not None:
            sgn=-1. if (len(V) and np.nanmean(V)<0) else 1.
            ax.axvline(sgn*bvv,color=C["red"],ls="--" if "BV" in m else ":",lw=1.1,alpha=0.85)
            if label is None: ax.text(sgn*bvv,0.97,f" BV {'' if 'BV' in m else '≈ '}{bvv:.4g} V",color=C["red"],
                                      fontsize=7,va="top",transform=ax.get_xaxis_transform())
        if m.get("Vth") is not None and m["Vth"]==m["Vth"]: ax.axvline(m["Vth"],color=C["yellow"],ls=":",lw=1)
        if label is None:
            if xlabel: ax.set_xlabel(f"V_{info.get('tkey','')} (V)",fontsize=7.5,labelpad=1)
            ax.set_ylabel(ylab,fontsize=7.5,labelpad=1); ax.tick_params(labelsize=7); ax.grid(True,lw=0.3,ls="--")
    def _cmp_overlay(self,fig):
        ax=fig.add_subplot(111); fig.subplots_adjust(left=0.08,right=0.75,top=0.9,bottom=0.1); ylab=None; n=0
        for r in range(len(self._cmp["rows"])):
            for c in range(len(self._cmp["cols"])):
                k=cmp_key(r,c); d=self._cmp_data.get(k); cell=self._cmp["cells"].get(k)
                if d is None or cell is None or d.get("stale"): continue
                col=TCOLS[n%len(TCOLS)]; n+=1
                s=self._cmp_short(d["metrics"]); nm=cell["name"]; nm=nm if len(nm)<=40 else "…"+nm[-39:]
                if d.get("sce_c") is not None:              # colour: architecture (column), line: length (row)
                    sc=d["sce_c"]; V,I=sc["curves"].get("hi",(np.zeros(0),np.zeros(0))); W=sc["sce"].get("W",1.)*1e-3
                    ax.semilogy(V,np.maximum(np.asarray(I,float)/W,1e-16),color=TCOLS[c%len(TCOLS)],
                                ls=("-","--",":")[r%3],lw=1.5,label=nm+(f"  ({s})" if s else ""))
                    ylab=f"I_D (A/µm) at V_D = {SCE_VDD:g} V"; self._cmp_xl="V_G (V)"; continue
                tu=self._cmp_iv(ax,d,col=col,label=nm+(f"  ({s})" if s else ""))
                if d.get("tr") is not None:
                    ylab=ylab or "I (A)"; xl="t / T (periods)" if tu=="periods" else f"t ({tu})"
                else: ylab=ylab or self._cmp_curve(d)[3]; xl="swept voltage (V)"
                self._cmp_xl=xl
        if not n:
            ax.text(0.5,0.5,"nothing computed yet - ▶ Run missing",ha="center",va="center",transform=ax.transAxes,color=C["sub"])
            return
        ax.set_xlabel(getattr(self,"_cmp_xl","swept voltage (V)"),fontsize=9); ax.set_ylabel(ylab or "",fontsize=9); ax.grid(True,lw=0.3,ls="--")
        ax.legend(fontsize=7.5,loc="upper left",bbox_to_anchor=(1.01,1.0),framealpha=0.7)
        what=(f"the transfer curves at V_D = {SCE_VDD:g} V of all nine (colour: architecture, line: channel length)"
              if self._cmp_is_sce() else "all cells in one plot (dashed: BV; grey dots: below the solver's resolution)")
        fig.suptitle(f"{self._cmp['title']}   ·   {what}",color=C["text"],fontsize=10.5)
    def _cmp_png(self):
        p=filedialog.asksaveasfilename(parent=self._cmp_top,defaultextension=".png",
                                       filetypes=[("PNG","*.png"),("PDF","*.pdf"),("SVG","*.svg")],
                                       initialfile=(f"short_channel_{self.cmp_view.get()}.png" if self._cmp_is_sce()
                                                    else f"comparison_{self.cmp_view.get()}.png"))
        if not p: return
        try: self._cmp_fig.savefig(p,dpi=150,facecolor=C["bg"]); self._cmp_msg(f"Saved {p}")
        except Exception as e: messagebox.showerror("Export",str(e),parent=self._cmp_top)
    def _cmp_gif(self):
        try: from PIL import Image
        except Exception: messagebox.showerror("Export GIF","Needs Pillow (pip install pillow).",parent=self._cmp_top); return
        if self._cmp_is_sce():
            p=filedialog.asksaveasfilename(parent=self._cmp_top,defaultextension=".gif",filetypes=[("Animated GIF","*.gif")],
                                           initialfile="short_channel_"+("maps" if self.cmp_view.get()=="maps" else "depletion")+".gif")
            if not p: return
            keepv,keep=self.cmp_view.get(),self.cmp_sce_vd.get(); frames=[]
            try:
                self.cmp_view.set("maps" if keepv=="maps" else "depletion")     # V_D low ↔ high
                for vd in ("lo","hi"):
                    self.cmp_sce_vd.set(vd); self._cmp_draw(); self._cmp_cv.draw()
                    frames.append(Image.fromarray(np.asarray(self._cmp_cv.buffer_rgba())[:,:,:3].copy()))
                frames[0].save(p,save_all=True,append_images=frames[1:],duration=1400,loop=0)
                self._cmp_msg(f"Saved {p} (V_D = {SCE_VDL:g} V ↔ {SCE_VDD:g} V)")
            except Exception as e: messagebox.showerror("Export GIF",str(e),parent=self._cmp_top)
            finally:
                self.cmp_view.set(keepv); self.cmp_sce_vd.set(keep); self._cmp_draw()
            return
        p=filedialog.asksaveasfilename(parent=self._cmp_top,defaultextension=".gif",filetypes=[("Animated GIF","*.gif")],
                                       initialfile="comparison_maps.gif")
        if not p: return
        keepv,keepk=self.cmp_view.get(),self.cmp_pt.get(); frames=[]
        try:
            self.cmp_view.set("maps")
            for k in range(CMP_STORE):
                self.cmp_pt.set(k); self._cmp_draw(); self._cmp_cv.draw()
                frames.append(Image.fromarray(np.asarray(self._cmp_cv.buffer_rgba())[:,:,:3].copy()))
            frames[0].save(p,save_all=True,append_images=frames[1:],duration=[700]*(len(frames)-1)+[2000],loop=0)
            self._cmp_msg(f"Saved {p} ({len(frames)} frames: the sweep from its first to its last converged point)")
        except Exception as e: messagebox.showerror("Export GIF",str(e),parent=self._cmp_top)
        finally:
            self.cmp_view.set(keepv); self.cmp_pt.set(keepk); self._cmp_draw()
    def _device_parts(self,d):
        """Regions, contacts, sheets and defects of a device-file dict."""
        regs=[Reg(**r) for r in d["regs"]]; cons=[Con(**c) for c in d["cons"]]
        sheets=[Sheet(**s) for s in d.get("sheets",[])]
        defects=[SD.Defect.from_dict(x) for x in d.get("defects",[])]
        return regs,cons,sheets,defects
    def _apply_device_json(self,d,regs,cons,sheets,defects,src="",label=None):
        """Put a device-file dict into the editor (Open device, A/B 'Load')."""
        p=src
        self.tname=d.get("name") or os.path.basename(p); self.tmeta=copy.deepcopy(d.get("meta") or {})
        self.tdesc=str(d.get("desc") or "")
        for v,k in ((self.Lx,"Lx"),(self.Ly,"Ly"),(self.Lz,"Lz"),(self.Nx,"Nx"),(self.Ny,"Ny"),(self.Nz,"Nz")): v.set(d[k])
        self.use_graded.set(d.get("graded",True))
        ms=d.get("mesh") or {}
        self.mesh_type.set(ms.get("type","rect")); self.prism_ax.set(ms.get("prism_axis","auto"))
        self.amr_nodes={k:[float(v) for v in vals] for k,vals in (ms.get("amr") or {}).items() if k in ("x","y","z")}
        self._amr_label()
        self.dense_x,self.dense_y,self.dense_z=d.get("dense_x",[]),d.get("dense_y",[]),d.get("dense_z",[])
        self.regs,self.cons,self.sheets,self.defects=regs,cons,sheets,defects
        self.implants=[Implant(**x) for x in (d.get("implants") or [])]
        sw=d.get("sweep",{})
        self.ivS.set(sw.get("Vs",0.)); self.ivE.set(sw.get("Ve",1.)); self.ivN.set(sw.get("N",11)); self.bv_thr.set(sw.get("bv",0.))
        self.iv_cap.set(bool(sw.get("cap",False)))
        pw=d.get("power") or {}
        self.pw_area.set(float(pw.get("area",0.) or 0.)); self.pw_rsp.set(float(pw.get("rsp",0.) or 0.))
        self.pw_rpkg.set(float(pw.get("rpkg",0.) or 0.))
        so=d.get("solver",{})
        for v,k in ((self.T,"T"),(self.max_p,"max_p"),(self.max_c,"max_c"),(self.max_g,"max_g"),
                    (self.tol_p,"tol_p"),(self.tol_c,"tol_c"),(self.m_bgn,"bgn"),(self.m_tau,"tau"),(self.m_vsat,"vsat"),
                    (self.m_qc,"qc"),(self.m_lb,"lombardi"),(self.m_tun,"tunnel"),
                    (self.m_te,"metal_te"),(self.m_sbt,"metal_tunnel"),(self.m_ii,"avalanche"),
                    (self.m_inc,"ionisation")):
            v.set(so[k] if k in so else (False if k in ("qc","lombardi","tunnel","avalanche") else
                                         True if k in ("metal_te","metal_tunnel","ionisation") else v.get()))
        self.tau0.set(str(so.get("tau0","") or ""))
        self.caxis.set(caxis_of(so))
        self.dc_method.set(dc_method((0,)*7+(so.get("method","auto"),)))
        self._refresh_groups(tgt=sw.get("tgt"),flt=sw.get("flt") or "(none)",out=sw.get("out") or "auto")
        trs=d.get("transient") or {}
        self._tr_apply(dict(trs,tgt=trs.get("tgt") or sw.get("tgt")))
        self.run_mode.set(d.get("run","sweep") if d.get("run") in ("sweep","transient") else "sweep"); self._run_mode_changed()
        self.trd=None; self._plot_tr()
        self._rfr(redraw=False); self._rfi(redraw=False); self._rfc(redraw=False); self._rfd(redraw=False); self._show_sheets()
        self._def_centre(); self._def_sc_whole()
        self.t_name.config(text=self.tname); self.t_cat.config(text=label or f"from {os.path.basename(p)}")
        self.t_doc.configure(state="normal"); self.t_doc.delete("1.0","end")
        base=self.tname.split(" [")[0]
        self.t_doc.insert("end",template_doc(base) if base in TEMPLATES else
                          (self.tdesc+f"\n\n(loaded from {p})" if self.tdesc else f"Device loaded from {p}"))
        self.t_doc.configure(state="disabled"); self.tmpl_btn.config(text=self.tname[:30])
        self.sol=None; self.ivd=None; self._clear_solution_plots(); self._fill_results(None)
        self._fresh_cuts=True
        view=self.tmeta.get("view")
        if view: self.sec_plane.set(view[0]); self._sec_range(view[1])
        else: self._sec_range(None)
        self._mesh_update()
        if label is None: self.sv.set(f"Opened {p}"); self._log(f"Device opened from {p}")

    # ─── HELP / ABOUT / TEMPLATE BROWSER ───────────────────────
    def _text_window(self,title,w=900,h=640):
        top=tk.Toplevel(self); top.title(title); top.configure(bg=C["panel"])
        sw,sh=self.winfo_screenwidth(),self.winfo_screenheight()
        W,H=min(w,sw-60),min(h,sh-100)
        top.geometry(f"{W}x{H}+{self.winfo_rootx()+40}+{self.winfo_rooty()+30}")
        top.minsize(420,300); top.transient(self)
        top.bind("<Escape>",lambda e:top.destroy())
        return top
    def _styled_text(self,parent):
        fr=tk.Frame(parent,bg=C["panel"])
        t=tk.Text(fr,wrap="word",bg=C["field"],fg=C["text"],relief="flat",font=self.F["ui"],padx=14,pady=10,
                  highlightthickness=0,spacing1=2,spacing3=2,insertbackground=C["text"])
        vs=ttk.Scrollbar(fr,orient="vertical",command=t.yview); t.configure(yscrollcommand=vs.set)
        t.pack(side=tk.LEFT,fill=tk.BOTH,expand=True); vs.pack(side=tk.RIGHT,fill=tk.Y)
        t.tag_configure("h1",font=self.F["big"],foreground=C["accent"],spacing1=10,spacing3=6)
        t.tag_configure("h2",font=self.F["head"],foreground=C["yellow"],spacing1=8,spacing3=3)
        t.tag_configure("bullet",lmargin1=10,lmargin2=30)
        t.tag_configure("bullet2",lmargin1=10,lmargin2=52)
        t.tag_configure("code",font=self.F["mono"],foreground=C["code"])
        t.tag_configure("pre",font=self.F["mono"],foreground=C["pre"],lmargin1=16,lmargin2=16)
        t.tag_configure("hit",background=C["hitbg"],foreground=C["hitfg"])
        return fr,t

    def _help(self,topic=None):
        if self._helpwin is not None and self._helpwin.winfo_exists():
            self._helpwin.deiconify(); self._helpwin.lift()
            if topic: self._help_goto(topic)
            return
        top=self._text_window(f"SemiSim 3D {VERSION} - Help",980,700); self._helpwin=top
        bar=tk.Frame(top,bg=C["panel"]); bar.pack(fill=tk.X,padx=6,pady=4)
        tk.Label(bar,text="Find",bg=C["panel"],fg=C["sub"],font=self.F["ui"]).pack(side=tk.LEFT,padx=4)
        q=tk.StringVar(); e=tk.Entry(bar,textvariable=q,bg=C["field"],fg=C["text"],insertbackground=C["text"],
                                     relief="flat",font=self.F["ui"],width=28)
        e.pack(side=tk.LEFT,padx=4)
        pw=ttk.PanedWindow(top,orient=tk.HORIZONTAL); pw.pack(fill=tk.BOTH,expand=True,padx=6,pady=(0,6))
        lf=tk.Frame(pw,bg=C["panel"])
        lb=tk.Listbox(lf,bg=C["field"],fg=C["text"],selectbackground=C["accent"],relief="flat",font=self.F["ui"],
                      activestyle="none",highlightthickness=0,width=24)
        lb.pack(fill=tk.BOTH,expand=True)
        fr,t=self._styled_text(pw)
        pw.add(lf,weight=0); pw.add(fr,weight=1)
        self._help_marks=[]
        for k,(title,body) in enumerate(help_topics()):
            mk=f"topic{k}"; t.mark_set(mk,"end-1c"); t.mark_gravity(mk,"left")
            self._help_marks.append((title,mk)); lb.insert("end",title)
            render_markup(t,body); t.insert("end","\n")
        t.configure(state="disabled"); self._help_text=t; self._help_list=lb
        lb.bind("<<ListboxSelect>>",lambda _:(lb.curselection() and t.yview(self._help_marks[lb.curselection()[0]][1])))
        state={"last":"1.0"}
        def find(_=None):
            t.tag_remove("hit","1.0","end"); s=q.get().strip()
            if not s: return
            idx="1.0"; first=None
            while True:
                idx=t.search(s,idx,nocase=True,stopindex="end")
                if not idx: break
                end=f"{idx}+{len(s)}c"; t.tag_add("hit",idx,end); first=first or idx; idx=end
            nxt=t.search(s,state["last"],nocase=True,stopindex="end") or first
            if nxt: t.see(nxt); state["last"]=f"{nxt}+{len(s)}c"
        e.bind("<Return>",find)
        self._btn(bar,"Find next",find,bg=C["border"]).pack(side=tk.LEFT,padx=4)
        self._btn(bar,"Close",top.destroy,bg=C["border"]).pack(side=tk.RIGHT,padx=4)
        if topic: self._help_goto(topic)
    def _help_goto(self,topic):
        for k,(title,mk) in enumerate(self._help_marks):
            if title==topic:
                self._help_text.yview(mk); self._help_list.selection_clear(0,"end"); self._help_list.selection_set(k)

    @staticmethod
    def _core_info():
        st=semibuild.read_stamp()
        if not st or os.environ.get("SEMISIM_SO"): return ""
        return (f" (built with {os.path.basename(st.get('cc','?'))}, "
                f"{'OpenMP' if st.get('openmp') else 'single-threaded: no OpenMP'}"
                f"{', tuned for this CPU' if st.get('native') else ''})")

    def _about(self):
        top=self._text_window(f"About SemiSim 3D {VERSION}",720,560)
        fr,t=self._styled_text(top); fr.pack(fill=tk.BOTH,expand=True,padx=6,pady=6)
        body=f"""
# SemiSim 3D {VERSION}
3-D drift-diffusion semiconductor device simulator: a C core (OpenMP) with a Python/Tk interface.
## Status: test version
- first public version, still being tested: the physics is checked against textbook theory (validate.py), not yet against measurements - check important results independently
- project page: https://github.com/kotmariusz/Semiconductor_devices_simulator
- MIT License: free to use, copy, change and share for any purpose; keep the copyright notice; no warranty
- sources of the models and parameters: Help → Sources (docs/SOURCES.md)
## This session
- core library: `{_SO}`{self._core_info()}
- Python {platform.python_version()}, Tcl/Tk {self.tk.call("info","patchlevel")} ({self.tk.call("tk","windowingsystem")}), NumPy {np.__version__}, Matplotlib {matplotlib.__version__}
- OpenMP threads: {os.environ.get('OMP_NUM_THREADS','?')} (of {self.ncpu} available)
- memory: about {BYTES_PER_NODE} bytes per mesh node; Anderson depth {api_aa() or '-'}
- settings file: `{SETTINGS_FILE}`
## Transport core
- box method on rectangular (tensor) meshes or triangular-prism meshes (Delaunay cross-section x 1-D grid)
- Newton-Poisson (multigrid CG) + Scharfetter-Gummel continuity (multigrid BiCGSTAB)
- Gummel map on (ψ, φn, φp) with Anderson mixing, floating-region balance
- adaptive bias continuation with a sweep predictor, adaptive mesh refinement (rectangular mesh)
- cooperative stop, Kirchhoff-exact terminal currents with resolution floor
## Physics
- heterojunctions, oxide gates (tox, Nox, layer stacks), SiO2/Al2O3/HfO2/Si3N4, buried electrodes, interface sheet charge
- metal contacts: measured/pinned Schottky barriers, thermionic emission with image-force lowering, barrier tunnelling
- Masetti (Si) / Caughey-Thomas (other materials) mobility with material temperature exponents, velocity saturation with Canali's temperature laws (Si), Lombardi surface mobility, SRH τ(N) + Auger + radiative, Klaassen band-gap narrowing, impact ionisation
- defects: deep levels (SRH + trapped charge), interface traps, fixed charge, voids and particles, dislocations, radiation damage
- quantum confinement (MLDA), gate tunnelling (Tsu-Esaki/WKB: direct + Fowler-Nordheim)
## Not modelled
- band-to-band tunnelling, optical generation, subband quantisation, incomplete ionisation, Fermi-Dirac statistics
- negative differential mobility (GaAs, InP, GaN), thermionic heterointerfaces, ballistic transport, self-heating, transient trapping
## Build
- the core is built from `semiconductor_3d.c` on the first start (and after an update of it) by `semibuild.py`: gcc or clang, -O3 -ffast-math, OpenMP (on macOS through Homebrew's libomp); `python3 semibuild.py` rebuilds it by hand
- `semimesh.py` (the triangular-prism mesher), `semidefects.py` (defects) and `semibuild.py` must sit next to main.py
"""
        render_markup(t,body); t.configure(state="disabled")

    def _browse_templates(self):
        if self._browser is not None and self._browser.winfo_exists():
            self._browser.deiconify(); self._browser.lift(); return
        top=self._text_window("Device template library",1000,640); self._browser=top
        pw=ttk.PanedWindow(top,orient=tk.HORIZONTAL); pw.pack(fill=tk.BOTH,expand=True,padx=6,pady=6)
        lf=tk.Frame(pw,bg=C["panel"])
        tv=ttk.Treeview(lf,show="tree",selectmode="browse")
        vs=ttk.Scrollbar(lf,orient="vertical",command=tv.yview); tv.configure(yscrollcommand=vs.set)
        tv.pack(side=tk.LEFT,fill=tk.BOTH,expand=True); vs.pack(side=tk.RIGHT,fill=tk.Y)
        tv.column("#0",width=300)
        for cat,names in template_groups():
            p=tv.insert("","end",text=cat,open=True)
            for n in names: tv.insert(p,"end",text=n,values=(n,))
        rf=tk.Frame(pw,bg=C["panel"])
        fr,t=self._styled_text(rf); fr.pack(fill=tk.BOTH,expand=True)
        bb=tk.Frame(rf,bg=C["panel"]); bb.pack(fill=tk.X,pady=4)
        sel={"n":None}
        def show(_=None):
            it=tv.selection()
            if not it: return
            v=tv.item(it[0],"values")
            if not v: return
            n=v[0]; sel["n"]=n
            t.configure(state="normal"); t.delete("1.0","end")
            t.insert("end",n+"\n","h1"); t.insert("end",template_doc(n)); t.configure(state="disabled")
        def load(_=None):
            if sel["n"]: self._load(sel["n"])
        tv.bind("<<TreeviewSelect>>",show); tv.bind("<Double-1>",load)
        self._btn(bb,"Load this device",load,bg="#0a8f5a",font=self.F["uib"]).pack(side=tk.LEFT,padx=6)
        self._btn(bb,"Close",top.destroy,bg=C["border"]).pack(side=tk.RIGHT,padx=6)
        pw.add(lf,weight=0); pw.add(rf,weight=1)


if __name__=="__main__":
    App().mainloop()
