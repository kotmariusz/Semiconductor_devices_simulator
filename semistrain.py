"""SemiSim 3D 0.3.1 - mechanical stress in a device and what it does to silicon.

Strain engineering: a SiGe source/drain (its larger lattice squeezes the
channel along it), a stress liner over the transistor (a tensile nitride for
n-FETs, a compressive one for p-FETs), the gate stack and the spacers.  This
module

  * solves linear elasticity on the device's tensor mesh, extended upwards
    through the process layers above the silicon surface (Layer: the gate
    stack, spacers, liners - mechanical only, not simulated electrically):
    eight-node brick elements, cubic silicon (and SiGe) turned to the device's
    axes, isotropic films; the loads are eigenstrains - the SiGe lattice
    mismatch and each film's intrinsic stress; a matrix-free conjugate-gradient
    solve with numpy only;
  * turns the stress at the silicon nodes into the low-field mobility factor
    along each axis (piezoresistance, Smith 1954, saturating at high stress)
    and the band-edge shifts (deformation potentials: the Delta valleys of the
    conduction band, the split heavy/light-hole bands);
  * or takes a typed stress (the same uniform sigma_xx, sigma_yy, sigma_zz in
    every silicon node) instead of the computed one.

Axes: x = the channel ([110] on a (001) wafer), y = depth ([001]), z = across
the channel ([1-10]) - the orientation of planar CMOS.

Sources: elastic constants Hopcroft, Nix and Kenny 2010 (Si), McSkimin 1953
(Ge; Vegard between); lattice constant of SiGe Dismukes, Ekstrom and Paff 1964;
piezoresistance Smith 1954; deformation potentials Van de Walle and Martin
1986, Laude, Pollak and Cardona 1971, Fischetti and Laux 1996; SiGe valence-band
offset People and Bean 1986; saturation of the mobility gain Thompson et al.
2004/2006.
"""
import math
import numpy as np

KB_EV = 8.617333262e-5
# cubic elastic constants (GPa): C11, C12, C44
C_SI = (165.7, 63.9, 79.6)
C_GE = (128.5, 48.3, 66.8)
# isotropic films and the rest: (Young's modulus GPa, Poisson ratio)
ISO = {"SiO2": (70., 0.17), "Si3N4": (220., 0.27), "poly-Si": (160., 0.22), "HfO2": (250., 0.30),
       "Al2O3": (300., 0.24), "TiN": (450., 0.25), "W": (410., 0.28), "Metal (incl.)": (200., 0.30),
       "Void": (0., 0.)}
LAYER_MATS = ("Si3N4", "SiO2", "poly-Si", "HfO2", "Al2O3", "TiN", "W")
A_SI = 5.431                                        # Angstrom
# piezoresistance of silicon (1e-11 / Pa): pi11, pi12, pi44 (Smith 1954)
PI_N = (-102.2, 53.4, -13.6)
PI_P = (6.6, -1.1, 138.1)
# the largest gain (factor - 1) and the lowest factor of the low-field mobility
SAT_GAIN = {"n": 0.8, "p": 2.0}
SAT_LOSS = 0.6
# deformation potentials (eV)
XI_D, XI_U = 1.13, 9.16                             # Delta valleys (Van de Walle and Martin 1986)
A_V, B_V, D_V = 2.46, -2.10, -4.85                  # valence band (Van de Walle 1989; Laude et al. 1971)
DEV_SIGE = 0.74                                     # dEv per Ge fraction, SiGe on Si (eV)


class Layer:
    """A process layer above the silicon surface (y = 0): the gate stack, a
    spacer, a stress liner.  Mechanical only - it stresses the silicon but
    is not part of the electrical mesh.  x0..x1, z0..z1 (nm) on the surface,
    h0..h1 (nm) its bottom and top above it; stress: the film's intrinsic
    stress (GPa, + tensile) as deposited."""
    def __init__(self, mat="Si3N4", x0=0., x1=100., z0=0., z1=1e9, h0=0., h1=50., stress=0., label=""):
        self.mat = mat if mat in ISO else "Si3N4"
        self.x0, self.x1, self.z0, self.z1 = float(x0), float(x1), float(z0), float(z1)
        self.h0, self.h1 = float(h0), float(h1)
        self.stress = float(stress or 0.)
        self.label = label or f"{self.mat} {self.h1 - self.h0:g} nm" + (f" {self.stress:+g} GPa" if self.stress else "")

    def to_dict(self):
        return dict(vars(self))


def layers_from(lst):
    out = []
    for q in lst or []:
        out.append(q if isinstance(q, Layer) else Layer(**q))
    return out


# ── elastic matrices ──────────────────────────────────────────────────────
def _cubic(c11, c12, c44):
    D = np.zeros((6, 6))
    D[:3, :3] = c12
    for i in range(3):
        D[i, i] = c11
    D[3, 3] = D[4, 4] = D[5, 5] = c44
    return D


def _iso(E, nu):
    if E <= 0.:
        return np.zeros((6, 6))
    lam = E * nu / ((1 + nu) * (1 - 2 * nu)); mu = E / (2 * (1 + nu))
    D = np.full((3, 3), lam) + 2 * mu * np.eye(3)
    out = np.zeros((6, 6)); out[:3, :3] = D
    out[3, 3] = out[4, 4] = out[5, 5] = mu
    return out


_VO = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]       # Voigt order: xx yy zz yz xz xy


def _to4(D):
    """6x6 Voigt stiffness (engineering shear) -> C[i,j,k,l]."""
    C = np.zeros((3, 3, 3, 3))
    for I, (i, j) in enumerate(_VO):
        for J, (k, l) in enumerate(_VO):
            v = D[I, J]
            for a, b in ((i, j), (j, i)):
                for c, d in ((k, l), (l, k)):
                    C[a, b, c, d] = v
    return C


def _to6(C):
    D = np.zeros((6, 6))
    for I, (i, j) in enumerate(_VO):
        for J, (k, l) in enumerate(_VO):
            D[I, J] = C[i, j, k, l]
    return D


# device axes in crystal coordinates: x = [110], y = [001], z = [1-10]
_R = np.array([[1., 1., 0.], [0., 0., 1.], [1., -1., 0.]]) / np.array([[math.sqrt(2)], [1.], [math.sqrt(2)]])


def cubic_device(c11, c12, c44):
    """Cubic stiffness turned into the device's axes (C4: 3x3x3x3, GPa)."""
    C = _to4(_cubic(c11, c12, c44))
    return np.einsum("ai,bj,ck,dl,ijkl->abcd", _R, _R, _R, _R, C)


def sige_C(x):
    return tuple(a + (b - a) * x for a, b in zip(C_SI, C_GE))


def sige_mismatch(x):
    """(a(SiGe) - a(Si)) / a(Si): a = 5.431 + 0.20 x + 0.027 x^2 Angstrom (Dismukes et al. 1964)."""
    return (0.20 * x + 0.027 * x * x) / A_SI


# ── the mechanical mesh and the solve ────────────────────────────────────
def _jpq():
    """J[p,q][a,b] = integral over the unit cube of dN_a/dxi_p dN_b/dxi_q
    (trilinear shape functions, corners a = bx + 2 by + 4 bz)."""
    g = np.array([0.5 - 0.5 / math.sqrt(3), 0.5 + 0.5 / math.sqrt(3)])
    corners = [(a & 1, (a >> 1) & 1, (a >> 2) & 1) for a in range(8)]
    J = np.zeros((3, 3, 8, 8))
    for gx in g:
        for gy in g:
            for gz in g:
                xi = (gx, gy, gz); dN = np.zeros((8, 3))
                for a, b in enumerate(corners):
                    f = [xi[k] if b[k] else 1 - xi[k] for k in range(3)]
                    for p in range(3):
                        d = 1. if b[p] else -1.
                        dN[a, p] = d * np.prod([f[k] for k in range(3) if k != p])
                J += 0.125 * np.einsum("ap,bq->pqab", dN, dN)
    return J, corners


_J, _CORNERS = _jpq()


def stress_solve(xl, yl, zl, emat, mats, bc_bottom=True, tol=1e-8, maxit=20000, log=None):
    """Linear elasticity on a tensor grid (nm).  emat[l,j,i] (cells): an index
    into mats = [(C4 (GPa), eigenstrain 3x3)]; -1 = empty.  Returns
    (u (Nz,Ny,Nx,3) nm, cell stress (cells, 6) GPa in Voigt order, iterations,
    relative residual).  Boundary conditions: u_x = 0 on the x faces, u_z = 0
    on the z faces (the device repeats mirrored / plane strain), u_y = 0 at
    the bottom; the top free."""
    xl, yl, zl = (np.asarray(v, float) for v in (xl, yl, zl))
    Nx, Ny, Nz = len(xl), len(yl), len(zl)
    hx, hy, hz = np.diff(xl), np.diff(yl), np.diff(zl)
    nid = np.arange(Nx * Ny * Nz).reshape(Nz, Ny, Nx)
    E = (Nz - 1) * (Ny - 1) * (Nx - 1)
    L, Jj, I = np.meshgrid(np.arange(Nz - 1), np.arange(Ny - 1), np.arange(Nx - 1), indexing="ij")
    L, Jj, I = L.ravel(), Jj.ravel(), I.ravel()
    conn = np.stack([nid[L + bz, Jj + by, I + bx] for bx, by, bz in _CORNERS], 1)     # (E, 8)
    dof = (conn[:, :, None] * 3 + np.arange(3)[None, None, :]).reshape(E, 24)
    h = np.stack([hx[I], hy[Jj], hz[L]], 1)
    V = h.prod(1)
    S = (V[:, None, None] / (h[:, :, None] * h[:, None, :])).reshape(E, 9)            # vol / (h_p h_q)
    em = np.asarray(emat).ravel()
    ndof = 3 * Nx * Ny * Nz
    groups = []
    f = np.zeros(ndof)
    sgn = np.array([[1. if b[p] else -1. for p in range(3)] for b in _CORNERS]) * 0.25   # integral dN_a/dxi_p
    for m, (C4, eig) in enumerate(mats):
        sel = np.where(em == m)[0]
        if not len(sel) or not np.any(C4):
            continue
        T = np.zeros((3, 3, 24, 24))
        for p in range(3):
            for q in range(3):
                T[p, q] = np.kron(_J[p, q], C4[:, p, :, q])
        Tc = T.reshape(9, 24, 24).transpose(1, 0, 2).reshape(24, 9 * 24)
        groups.append((sel, Tc, T.reshape(9, 24, 24)))
        sig0 = np.einsum("ijkl,kl->ij", C4, np.asarray(eig, float))                  # sigma* = C : eps*
        if np.any(sig0):
            # f_(a,i) = sum_p sigma*_ip V/h_p * sgn(a,p)
            fe = np.einsum("ip,ap,ep->eai", sig0, sgn, V[sel, None] / h[sel])
            np.add.at(f, dof[sel].ravel(), fe.reshape(-1))
    # the diagonal (Jacobi) and the fixed dofs
    diag = np.zeros(ndof)
    for sel, Tc, T9 in groups:
        dd = np.einsum("ep,pkk->ek", S[sel], T9)
        np.add.at(diag, dof[sel].ravel(), dd.ravel())
    fixed = np.zeros(ndof, bool)
    nodes = nid
    fixed[(nodes[:, :, 0].ravel()) * 3 + 0] = True; fixed[(nodes[:, :, -1].ravel()) * 3 + 0] = True
    fixed[(nodes[0].ravel()) * 3 + 2] = True; fixed[(nodes[-1].ravel()) * 3 + 2] = True
    if bc_bottom:
        fixed[(nodes[:, -1, :].ravel()) * 3 + 1] = True
    fixed |= diag <= 1e-12 * max(float(diag.max()), 1e-30)          # nodes in empty space only
    free = ~fixed
    f[fixed] = 0.

    def Kmul(u):
        out = np.zeros(ndof)
        for sel, Tc, T9 in groups:
            Ue = u[dof[sel]]
            Z = (Ue @ Tc).reshape(len(sel), 9, 24)
            Y = np.einsum("ep,epj->ej", S[sel], Z)
            out += np.bincount(dof[sel].ravel(), weights=Y.ravel(), minlength=ndof)
        out[fixed] = 0.
        return out
    Minv = np.where(free & (diag > 0), 1. / np.where(diag > 0, diag, 1.), 0.)
    u = np.zeros(ndof); r = f.copy(); z = Minv * r; pvec = z.copy(); rz = r @ z
    b = math.sqrt(f @ f) or 1.
    it = 0; res = math.sqrt(r @ r) / b
    while it < maxit and res > tol:
        Ap = Kmul(pvec); a = rz / (pvec @ Ap)
        u += a * pvec; r -= a * Ap
        it += 1
        res = math.sqrt(r @ r) / b
        if res <= tol:
            break
        z = Minv * r; rz2 = r @ z
        pvec = z + (rz2 / rz) * pvec; rz = rz2
        if log and it % 500 == 0:
            log(f"stress: {it} iterations, residual {res:.1e}")
    # cell stresses at the centres
    U = u.reshape(Nz, Ny, Nx, 3)
    Ue = u[dof].reshape(E, 8, 3)
    grad = np.einsum("eai,ap,ep->eip", Ue, sgn, 1. / h)          # du_i/dx_p at the centre
    eps = 0.5 * (grad + grad.transpose(0, 2, 1))
    sig = np.zeros((E, 6))
    for m, (C4, eig) in enumerate(mats):
        sel = np.where(em == m)[0]
        if not len(sel):
            continue
        s3 = np.einsum("ijkl,ekl->eij", C4, eps[sel] - np.asarray(eig, float)[None])
        sig[sel] = np.stack([s3[:, i, j] for i, j in _VO], 1)
    return U, sig, it, res


def mech_grid(t, xs, ys, zs, layers):
    """The mechanical mesh: the electrical lines (nm) and, above the surface,
    lines through every layer (y < 0); a device uniform along z gets one
    element across it (plane strain)."""
    xs = np.asarray(xs, float) * 1e9; ys = np.asarray(ys, float) * 1e9; zs = np.asarray(zs, float) * 1e9
    up = sorted({0.} | {-l.h0 for l in layers} | {-l.h1 for l in layers})
    top = up[0]
    yu = []
    for a, b in zip(up[:-1], up[1:]):                 # 3+ lines per layer, about 5 nm apart
        n = max(2, int(math.ceil((b - a) / 5.)))
        yu.extend(np.linspace(a, b, n + 1)[:-1])
    yl = np.array(sorted(set(np.round(np.r_[yu, ys], 9))))
    zuni = all(r.z0 <= zs[0] + 1e-6 and r.z1 >= zs[-1] - 1e-6 and getattr(r, "shape", None) is None
               for r in t["regs"]) and all(l.z0 <= zs[0] + 1e-6 and l.z1 >= zs[-1] - 1e-6 for l in layers)
    zl = np.array([zs[0], zs[-1]]) if zuni else zs
    return xs, yl, zl, zuni, top


def device_stress(t, xs, ys, zs, log=None):
    """Stress (GPa, Voigt xx yy zz yz xz xy) at the electrical nodes of a
    tensor-mesh device (Nz, Ny, Nx, 6) and the solve's details - or None
    when nothing stresses it.  Typed stress: t['strain'] = {'typed': [sxx,
    syy, szz]} (GPa) in every semiconductor node."""
    import semimesh as SM
    st = t.get("strain") or {}
    regs = t["regs"]
    Nx, Ny, Nz = len(xs), len(ys), len(zs)
    if st.get("typed") is not None:
        s = np.zeros((Nz, Ny, Nx, 6)); s[..., :3] = np.asarray(st["typed"], float)[:3]
        return s, dict(kind="typed", typed=list(map(float, st["typed"][:3])))
    if st.get("on") is False:
        return None
    layers = layers_from(t.get("layers"))
    sige = any(getattr(r, "xge", 0.) > 0. for r in regs)
    if not (sige or any(l.stress for l in layers) or (layers and sige)):
        return None
    xl, yl, zl, zuni, top = mech_grid(t, xs, ys, zs, layers)
    Lx, Ly, Lz = t["Lx"], t["Ly"], t["Lz"]
    cx, cy, cz = 0.5 * (xl[1:] + xl[:-1]), 0.5 * (yl[1:] + yl[:-1]), 0.5 * (zl[1:] + zl[:-1])
    Zc, Yc, Xc = np.meshgrid(cz, cy, cx, indexing="ij")
    own = SM.region_index(regs, Xc, np.where(Yc >= 0, Yc, -1.), Zc, (Lx, Ly, Lz))
    own = np.where(Yc >= 0, own, -1)
    mats = []; semi = []; emat = np.full(own.shape, -1, int)
    from main import INSULATORS
    for k, r in enumerate(regs):
        sel = own == k
        if not sel.any():
            continue
        if r.mat in INSULATORS:
            C4 = _to4(_iso(*ISO.get(r.mat, (150., 0.25)))); eig = np.zeros((3, 3))
        elif r.mat in ("Si",):
            x = float(getattr(r, "xge", 0.) or 0.)
            C4 = cubic_device(*sige_C(x)); eig = np.eye(3) * sige_mismatch(x)
        else:
            C4 = _to4(_iso(150., 0.25)); eig = np.zeros((3, 3))
        emat[sel] = len(mats); mats.append((C4, eig)); semi.append(r.mat not in INSULATORS)
    for l in layers:                                   # later layers win, like regions
        sel = (Yc < 0) & (Yc >= -l.h1) & (Yc <= -l.h0) & (Xc >= l.x0) & (Xc <= l.x1) & (Zc >= l.z0) & (Zc <= l.z1)
        if not sel.any():
            continue
        E_, nu = ISO.get(l.mat, (150., 0.25))
        C4 = _to4(_iso(E_, nu))
        eps0 = -l.stress * (1 - nu) / E_ if E_ > 0 else 0.      # a biaxially clamped film holds `stress`
        emat[sel] = len(mats); mats.append((C4, np.eye(3) * eps0)); semi.append(False)
    U, sig, it, res = stress_solve(xl, yl, zl, emat, mats, log=log)
    # nodal stress of the silicon: the average over the semiconductor cells around a node
    Nzm, Nym, Nxm = len(zl), len(yl), len(xl)
    is_semi = np.array(semi + [False], bool)
    cw = np.where(emat >= 0, is_semi[np.maximum(emat, 0)], False).astype(float)
    acc = np.zeros((Nzm, Nym, Nxm, 6)); w = np.zeros((Nzm, Nym, Nxm))
    S6 = sig.reshape(Nzm - 1, Nym - 1, Nxm - 1, 6) * cw[..., None]
    for bx, by, bz in _CORNERS:
        acc[bz:Nzm - 1 + bz, by:Nym - 1 + by, bx:Nxm - 1 + bx] += S6
        w[bz:Nzm - 1 + bz, by:Nym - 1 + by, bx:Nxm - 1 + bx] += cw
    nod = acc / np.maximum(w, 1e-30)[..., None]
    jj = np.searchsorted(yl, np.asarray(ys) * 1e9 - 1e-7)
    nod = nod[:, jj, :, :]
    if zuni:
        nod = np.repeat(nod[:1], Nz, axis=0)
    info = dict(kind="computed", iterations=int(it), residual=float(res), layers=len(layers),
                mesh=(len(xl), len(yl), len(zl)), plane_strain=bool(zuni))
    return nod, info


# ── what the stress does ─────────────────────────────────────────────────
def _pi_dir(pi):
    p11, p12, p44 = pi
    pl = 0.5 * (p11 + p12 + p44); pt = 0.5 * (p11 + p12 - p44)
    # rows: transport along x, y, z; columns: sigma_xx, sigma_yy, sigma_zz
    return np.array([[pl, p12, pt], [p12, p11, p12], [pt, p12, pl]]) * 1e-11 * 1e9     # per GPa


def _sat(d, kind):
    g = SAT_GAIN[kind]
    return np.where(d >= 0., 1. + g * np.tanh(d / g), 1. - SAT_LOSS * np.tanh(-d / SAT_LOSS))


def mobility_factors(sig):
    """Low-field mobility factors (6, ...): n along x, y, z, then p, from the
    normal stresses (GPa) - linear piezoresistance, saturating."""
    s3 = np.stack([sig[..., 0], sig[..., 1], sig[..., 2]], -1)
    out = []
    for pi, kind in ((PI_N, "n"), (PI_P, "p")):
        P = _pi_dir(pi)
        d = -np.einsum("ak,...k->a...", P, s3)
        out.extend(_sat(d[a], kind) for a in range(3))
    return np.stack(out, 0)


def compliance(C4):
    D = _to6(C4)
    # engineering shear: strain_voigt = S . sigma_voigt with gamma = 2 eps for shears
    Sv = np.linalg.inv(D)
    return Sv


def band_shifts(sig, T=300., xge=None):
    """(dEc, dEv) eV from the stress (GPa) of silicon nodes (deformation
    potentials, Boltzmann averages over the valleys / the two top hole
    bands).  xge: Ge fraction per node (SiGe: its valence-band offset
    instead, the strain already part of it)."""
    S = np.linalg.inv(_to6(cubic_device(*C_SI)))
    ev = np.einsum("ij,...j->...i", S, sig)                       # Voigt strain (engineering shear)
    e = np.zeros(sig.shape[:-1] + (3, 3))
    for I, (i, j) in enumerate(_VO):
        v = ev[..., I] * (0.5 if i != j else 1.)
        e[..., i, j] = v; e[..., j, i] = v
    ec = np.einsum("ai,bj,...ij->...ab", _R.T, _R.T, e)          # crystal axes
    tr = ec[..., 0, 0] + ec[..., 1, 1] + ec[..., 2, 2]
    kT = KB_EV * T
    dv = [XI_D * tr + XI_U * ec[..., i, i] for i in range(3)]
    m = np.minimum(np.minimum(dv[0], dv[1]), dv[2])
    dEc = m - kT * np.log(sum(np.exp(-(v - m) / kT) for v in dv) / 3.)
    dlt = np.sqrt(0.5 * B_V ** 2 * ((ec[..., 0, 0] - ec[..., 1, 1]) ** 2 + (ec[..., 1, 1] - ec[..., 2, 2]) ** 2
                                    + (ec[..., 2, 2] - ec[..., 0, 0]) ** 2)
                  + D_V ** 2 * (ec[..., 0, 1] ** 2 + ec[..., 1, 2] ** 2 + ec[..., 0, 2] ** 2))
    dEv = A_V * tr + dlt + kT * np.log(0.5 * (1. + np.exp(-2. * dlt / kT)))
    if xge is not None:
        xg = np.asarray(xge, float)
        dEc = np.where(xg > 0, 0., dEc); dEv = np.where(xg > 0, DEV_SIGE * xg, dEv)
    return dEc, dEv


def node_xge(t, xs, ys, zs):
    """Ge fraction per electrical node (Nz, Ny, Nx)."""
    import main as M
    own = M.owner_grid(t["regs"], xs, ys, zs)
    xg = np.zeros(own.shape)
    for k, r in enumerate(t["regs"]):
        x = float(getattr(r, "xge", 0.) or 0.)
        if x > 0.:
            xg[own == k] = x
    return xg, own


def strain_effects(t, xs, ys, zs, T=300., log=None):
    """Everything the core needs: dict(sig (Nz,Ny,Nx,6) GPa, fmu (6,Nz,Ny,Nx),
    dEc, dEv (eV), info) or None (no stress and no SiGe)."""
    xg, own = node_xge(t, xs, ys, zs)
    r = device_stress(t, xs, ys, zs, log=log)
    if r is None and not (xg > 0).any():
        return None
    import main as M
    kind = np.zeros(own.shape, bool)
    for k, rg in enumerate(t["regs"]):
        if rg.mat not in M.INSULATORS:
            kind |= own == k
    if r is None:
        sig = np.zeros(own.shape + (6,)); info = dict(kind="SiGe only")
    else:
        sig, info = r
    sig = np.where(kind[..., None], np.nan_to_num(sig), 0.)
    fmu = mobility_factors(sig)
    fmu = np.where((xg > 0)[None], 1., fmu)
    dEc, dEv = band_shifts(sig, T, xg)
    dEc = np.where(kind, dEc, 0.); dEv = np.where(kind, dEv, 0.)
    return dict(sig=sig, fmu=fmu, dEc=dEc, dEv=dEv, info=info, xge=xg)
