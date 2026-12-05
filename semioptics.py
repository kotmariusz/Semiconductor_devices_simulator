"""Light for SemiSim 3D: the absorption of the semiconductors, the AM1.5G
spectrum and the optical generation of a device lit through one face.

The generation is Beer-Lambert absorption along the light's axis: the light
enters through one face of the domain (front reflectance R, contacts on that
face shading what lies under them unless the light is set to pass them),
insulators are transparent, and every photon absorbed in a semiconductor makes
one electron-hole pair (no free-carrier absorption, no multiple reflections,
no interference).  On the tensor mesh the photons absorbed in each node's
control volume along the axis are counted exactly, so the generation adds up
to the photons the semiconductor absorbs.

Data (300 K):
  Si   M. A. Green, Sol. Energ. Mat. Sol. Cells 92, 1305 (2008), 250-1450 nm
  GaAs D. E. Aspnes, S. M. Kelso, R. A. Logan, R. Bhat, J. Appl. Phys. 60,
       754 (1986) to 827 nm; K. Papatryfonos et al., AIP Adv. 11, 025327
       (2021) at the band edge, 838-939 nm
  Ge   T. N. Nunley et al., J. Vac. Sci. Technol. B 34, 061205 (2016),
       280-1950 nm (resampled to 10 nm)
  (all via the refractiveindex.info database, CC0; alpha = 4 pi k / lambda)
  AM1.5G: ASTM G173-03 global tilt spectrum (SMARTS 2.9.2, NREL), 1000 W/m2,
       as distributed with pvlib; photon flux in 10 nm bins, 280-2000 nm
       (963 W/m2 of the 1000 lie in this range).
Other semiconductors have no absorption data here and stay dark."""
import numpy as np

H = 6.62607015e-34; C0 = 2.99792458e8; QE = 1.602176634e-19

_ALPHA_TXT = {
    "Si": """
        250.0:1.842e+06 260.0:1.974e+06 270.0:2.178e+06 280.0:2.373e+06 290.0:2.291e+06 300.0:1.774e+06
        310.0:1.459e+06 320.0:1.297e+06 330.0:1.18e+06 340.0:1.1e+06 350.0:1.055e+06 360.0:1.035e+06
        370.0:7.373e+05 380.0:3.128e+05 390.0:1.434e+05 400.0:9.299e+04 410.0:6.957e+04 420.0:5.266e+04
        430.0:4.033e+04 440.0:3.056e+04 450.0:2.41e+04 460.0:1.95e+04 470.0:1.66e+04 480.0:1.44e+04
        490.0:1.26e+04 500.0:1.11e+04 510.0:9700 520.0:8800 530.0:7850 540.0:7050 550.0:6390 560.0:5780
        570.0:5320 580.0:4880 590.0:4490 600.0:4175 610.0:3800 620.0:3520 630.0:3280 640.0:3030 650.0:2790
        660.0:2570 670.0:2390 680.0:2200 690.0:2040 700.0:1890 710.0:1780 720.0:1680 730.0:1540 740.0:1420
        750.0:1310 760.0:1190 770.0:1100 780.0:1030 790.0:928 800.0:850 810.0:775 820.0:707 830.0:647
        840.0:590 850.0:534 860.0:479 870.0:431 880.0:383 890.0:343 900.0:303 910.0:271 920.0:240 930.0:209
        940.0:183 950.0:156 960.0:134 970.0:113 980.0:96 990.0:79 1000.0:64 1010.0:51.1 1020.0:39.9
        1030.0:30.2 1040.0:22.6 1050.0:16.3 1060.0:11.1 1070.0:8 1080.0:6.2 1090.0:4.7 1100.0:3.5 1110.0:2.7
        1120.0:2 1130.0:1.5 1140.0:1 1150.0:0.68 1160.0:0.42 1170.0:0.22 1180.0:0.065 1190.0:0.036
        1200.0:0.022 1210.0:0.013 1220.0:0.0082 1230.0:0.0047 1240.0:0.0024 1250.0:0.001 1260.0:0.00036
        1270.0:0.0002 1280.0:0.00012 1290.0:7.1e-05 1300.0:4.5e-05 1310.0:2.7e-05 1320.0:1.6e-05 1330.0:8e-06
        1340.0:3.5e-06 1350.0:1.7e-06 1360.0:9.5e-07 1370.0:6e-07 1380.0:3.8e-07 1390.0:2.3e-07 1400.0:1.4e-07
        1410.0:8.5e-08 1420.0:5e-08 1430.0:2.5e-08 1440.0:1.8e-08 1450.0:1.2e-08""",
    "GaAs": """
        206.6:1.504e+06 210.1:1.529e+06 213.8:1.543e+06 217.5:1.566e+06 221.4:1.598e+06 225.4:1.637e+06
        229.6:1.685e+06 233.9:1.749e+06 238.4:1.836e+06 243.1:1.962e+06 248.0:2.069e+06 253.0:2.01e+06
        258.3:1.834e+06 263.8:1.644e+06 269.5:1.478e+06 275.5:1.331e+06 281.8:1.143e+06 288.3:9.851e+05
        295.2:8.808e+05 302.4:8.182e+05 310.0:7.783e+05 317.9:7.526e+05 326.3:7.352e+05 335.1:7.241e+05
        344.4:7.17e+05 354.2:7.142e+05 364.7:7.153e+05 375.7:7.231e+05 387.5:7.42e+05 399.9:6.744e+05
        413.3:5.923e+05 427.5:5.059e+05 442.8:2.812e+05 459.2:1.905e+05 476.9:1.42e+05 495.9:1.118e+05
        516.6:9.025e+04 539.1:7.459e+04 563.6:6.154e+04 590.4:5.108e+04 619.9:4.277e+04 652.5:3.447e+04
        688.8:2.755e+04 729.3:1.93e+04 774.9:1.476e+04 826.6:1.216e+04 837.8:7513 849.3:3717 861.1:1670
        873.2:877.9 885.7:574.6 898.5:28.31 911.7:13.39 925.3:0.8329 939.3:0""",
    "Ge": """
        280.0:2.046e+06 290.0:1.91e+06 300.0:1.552e+06 310.0:1.351e+06 320.0:1.213e+06 330.0:1.107e+06
        340.0:1.025e+06 350.0:9.611e+05 360.0:9.071e+05 370.0:8.491e+05 380.0:7.895e+05 390.0:7.352e+05
        400.0:6.84e+05 410.0:6.479e+05 420.0:6.274e+05 430.0:6.165e+05 440.0:6.106e+05 450.0:6.065e+05
        460.0:6.03e+05 470.0:5.998e+05 480.0:5.964e+05 490.0:5.934e+05 500.0:5.915e+05 510.0:5.897e+05
        520.0:5.825e+05 530.0:5.61e+05 540.0:5.242e+05 550.0:4.836e+05 560.0:4.535e+05 570.0:4.349e+05
        580.0:4.047e+05 590.0:3.423e+05 600.0:2.725e+05 610.0:2.19e+05 620.0:1.811e+05 630.0:1.539e+05
        640.0:1.336e+05 650.0:1.181e+05 660.0:1.062e+05 670.0:9.65e+04 680.0:8.847e+04 690.0:8.164e+04
        700.0:7.569e+04 710.0:7.048e+04 720.0:6.582e+04 730.0:6.171e+04 740.0:5.803e+04 750.0:5.476e+04
        760.0:5.182e+04 770.0:4.917e+04 780.0:4.678e+04 790.0:4.461e+04 800.0:4.262e+04 810.0:4.082e+04
        820.0:3.916e+04 830.0:3.762e+04 840.0:3.618e+04 850.0:3.485e+04 860.0:3.362e+04 870.0:3.244e+04
        880.0:3.135e+04 890.0:3.031e+04 900.0:2.933e+04 910.0:2.839e+04 920.0:2.75e+04 930.0:2.664e+04
        940.0:2.583e+04 950.0:2.505e+04 960.0:2.43e+04 970.0:2.358e+04 980.0:2.288e+04 990.0:2.221e+04
        1000.0:2.156e+04 1010.0:2.093e+04 1020.0:2.032e+04 1030.0:1.973e+04 1040.0:1.916e+04 1050.0:1.862e+04
        1060.0:1.808e+04 1070.0:1.756e+04 1080.0:1.704e+04 1090.0:1.655e+04 1100.0:1.601e+04 1110.0:1.546e+04
        1120.0:1.486e+04 1130.0:1.421e+04 1140.0:1.36e+04 1150.0:1.309e+04 1160.0:1.266e+04 1170.0:1.228e+04
        1180.0:1.193e+04 1190.0:1.159e+04 1200.0:1.127e+04 1210.0:1.097e+04 1220.0:1.067e+04 1230.0:1.037e+04
        1240.0:1.008e+04 1250.0:9791 1260.0:9519 1270.0:9254 1280.0:8997 1290.0:8753 1300.0:8501 1310.0:8258
        1320.0:8024 1330.0:7793 1340.0:7573 1350.0:7358 1360.0:7136 1370.0:6934 1380.0:6737 1390.0:6536
        1400.0:6345 1410.0:6160 1420.0:5977 1430.0:5803 1440.0:5635 1450.0:5470 1460.0:5309 1470.0:5151
        1480.0:4998 1490.0:4852 1500.0:4692 1510.0:4526 1520.0:4162 1530.0:3782 1540.0:2810 1550.0:2042
        1560.0:1084 1570.0:583.3 1580.0:356.6 1590.0:218 1600.0:180.5 1610.0:149.5 1620.0:130.8 1630.0:114.4
        1640.0:100.1 1650.0:87.53 1660.0:76.11 1670.0:66.03 1680.0:57.22 1690.0:49.55 1700.0:42.89
        1710.0:37.06 1720.0:32.02 1730.0:27.49 1740.0:23.56 1750.0:20.18 1760.0:17.26 1770.0:14.76 1780.0:12.6
        1790.0:10.75 1800.0:9.154 1810.0:7.752 1820.0:6.565 1830.0:5.573 1840.0:4.737 1850.0:4.026
        1860.0:3.398 1870.0:2.866 1880.0:2.416 1890.0:2.022 1900.0:1.692 1910.0:1.418 1920.0:1.191
        1930.0:1.001 1940.0:0.8407 1950.0:0.7052""",
}

# AM1.5G (ASTM G173-03, global tilt, 1000 W/m2): photons per m2 and s in each
# 10 nm bin from 280 to 2000 nm, and the power in it (W/m2)
AM15_EDGES = np.arange(280., 2001., 10.)
AM15_PHI = np.array([float(x) for x in """
        4.298e+09 2.232e+15 2.924e+17 2.118e+18 5.18e+18 7.272e+18 8.303e+18 9.457e+18 1.174e+19 1.285e+19
        1.227e+19 1.496e+19 2.354e+19 2.51e+19 2.54e+19 2.629e+19 3.213e+19 3.537e+19 3.648e+19 3.777e+19
        3.734e+19 3.909e+19 3.92e+19 3.865e+19 4.045e+19 4.17e+19 4.19e+19 4.267e+19 4.284e+19 4.298e+19
        4.39e+19 4.354e+19 4.492e+19 4.504e+19 4.464e+19 4.58e+19 4.609e+19 4.487e+19 4.711e+19 4.773e+19
        4.402e+19 4.455e+19 4.605e+19 4.303e+19 3.969e+19 4.394e+19 4.639e+19 4.479e+19 2.773e+19 4.58e+19
        4.54e+19 4.374e+19 4.357e+19 3.797e+19 3.785e+19 4.061e+19 4.236e+19 4.116e+19 4.169e+19 4.183e+19
        4.123e+19 3.558e+19 3.222e+19 3.046e+19 3.202e+19 1.284e+19 1.595e+19 1.721e+19 2.547e+19 3.071e+19
        3.542e+19 3.73e+19 3.656e+19 3.635e+19 3.58e+19 3.543e+19 3.488e+19 3.422e+19 3.324e+19 3.289e+19
        3.173e+19 2.951e+19 2.557e+19 1.394e+19 6.618e+18 1.041e+19 1.086e+19 1.508e+19 2.321e+19 2.598e+19
        2.493e+19 2.678e+19 2.619e+19 2.729e+19 2.815e+19 2.892e+19 2.875e+19 2.803e+19 2.403e+19 2.655e+19
        2.675e+19 2.595e+19 2.321e+19 2.034e+19 1.748e+19 1.207e+19 6.028e+18 9.978e+16 1.651e+14 1.478e+16
        7.56e+15 2.065e+16 6.844e+16 6.845e+17 1.883e+18 2.268e+18 3.897e+18 6.749e+18 6.266e+18 5.898e+18
        8.753e+18 1.465e+19 1.691e+19 1.929e+19 2.068e+19 2.097e+19 2.112e+19 2.101e+19 2.068e+19 1.876e+19
        1.98e+19 2.003e+19 1.855e+19 1.911e+19 1.958e+19 1.896e+19 1.82e+19 1.839e+19 1.793e+19 1.801e+19
        1.744e+19 1.734e+19 1.691e+19 1.628e+19 1.557e+19 1.453e+19 1.413e+19 1.395e+19 1.26e+19 1.054e+19
        7.713e+18 4.844e+18 1.615e+18 3.933e+17 8.128e+16 4.178e+14 3.623e+14 3.441e+14 1.058e+15 1.834e+15
        9.228e+15 1.151e+16 6.017e+14 1.241e+16 6.967e+16 2.686e+17 1.022e+18 1.445e+18 3.164e+18 6.466e+18
        8.176e+18 7.182e+18""".split()])
AM15_P = np.array([float(x) for x in """
        2.947e-09 0.001484 0.189 1.332 3.16 4.312 4.781 5.294 6.384 6.807 6.327 7.517 11.55 12.01 11.88 12
        14.34 15.44 15.59 15.79 15.3 15.69 15.42 14.91 15.3 15.48 15.27 15.27 15.06 14.85 14.91 14.54 14.75
        14.55 14.19 14.33 14.2 13.61 14.07 14.05 12.77 12.73 12.97 11.96 10.87 11.87 12.37 11.79 7.19 11.74
        11.49 10.93 10.75 9.258 9.113 9.66 9.958 9.563 9.575 9.497 9.254 7.901 7.072 6.613 6.878 2.729 3.353
        3.579 5.241 6.257 7.142 7.448 7.226 7.115 6.939 6.8 6.631 6.444 6.201 6.078 5.81 5.354 4.598 2.485
        1.169 1.822 1.885 2.593 3.957 4.391 4.179 4.453 4.317 4.462 4.565 4.651 4.588 4.437 3.774 4.136 4.134
        3.98 3.533 3.073 2.621 1.796 0.8915 0.01467 2.402e-05 0.002132 0.001082 0.002938 0.009676 0.09605
        0.2624 0.314 0.5354 0.9208 0.8499 0.7939 1.171 1.947 2.232 2.529 2.694 2.714 2.715 2.684 2.625 2.366
        2.481 2.495 2.296 2.35 2.393 2.304 2.198 2.207 2.14 2.135 2.056 2.032 1.971 1.885 1.793 1.663 1.609
        1.579 1.418 1.18 0.8584 0.5365 0.1779 0.0431 0.008854 4.526e-05 3.898e-05 3.68e-05 0.0001128 0.0001938
        0.0009715 0.001208 6.26e-05 0.001284 0.007189 0.02755 0.1043 0.1468 0.3197 0.6502 0.8181 0.7154""".split()])

LIGHT_DEFAULT = dict(on=False, spectrum="AM1.5G", suns=1.0, wl=850.0, P=10.0, face="y-", R=0.0, shade=True)
FACES = ("x-", "x+", "y-", "y+", "z-", "z+")
OPAQUE = {"Metal (incl.)"}           # absorbs all the light that reaches it (no pairs)
_ALPHA = {}


def has_data(mat):
    """Whether material mat absorbs here (Si, GaAs, Ge)."""
    return mat in _ALPHA_TXT


def _table(mat):
    if mat not in _ALPHA:
        pairs = [p.split(":") for p in _ALPHA_TXT[mat].split()]
        _ALPHA[mat] = (np.array([float(a) for a, _ in pairs]), np.array([float(b) for _, b in pairs]))
    return _ALPHA[mat]


def alpha(mat, wl_nm):
    """Absorption coefficient (1/cm) of material mat at the wavelengths wl_nm
    (nm): the table interpolated in log(alpha); 0 past its long end (the gap)
    and for a material without data; the first value below its short end."""
    wl = np.atleast_1d(np.asarray(wl_nm, float))
    if mat not in _ALPHA_TXT:
        return np.zeros_like(wl)
    w, a = _table(mat)
    pos = a > 0
    wp, lp = w[pos], np.log(a[pos])
    out = np.exp(np.interp(wl, wp, lp, left=lp[0], right=lp[-1]))
    out[wl > wp[-1]] = 0.
    return out


def light_settings(d=None):
    """A complete light settings dict (device file 'light' block): on, spectrum
    ('AM1.5G' or 'mono'), suns (AM1.5G: 1 sun = 1000 W/m^2), wl (nm) and P
    (W/m^2) of monochromatic light, face (where it enters: 'y-' = through the
    face at y = 0, travelling +y), R (front reflectance, 0-1), shade (contacts
    on that face shade what lies under them)."""
    s = dict(LIGHT_DEFAULT)
    if d:
        s.update({k: v for k, v in dict(d).items() if k in LIGHT_DEFAULT})
    s["on"] = bool(s["on"])
    s["spectrum"] = "mono" if str(s["spectrum"]).strip().lower().startswith("mono") else "AM1.5G"
    for k in ("suns", "wl", "P", "R"):
        s[k] = float(s[k])
    s["suns"] = max(s["suns"], 0.); s["P"] = max(s["P"], 0.); s["wl"] = max(s["wl"], 1.)
    s["R"] = min(max(s["R"], 0.), 1.)
    s["face"] = str(s["face"]) if str(s["face"]) in FACES else "y-"
    s["shade"] = bool(s["shade"])
    return s


def spectrum(L):
    """(wavelengths nm, photon flux per bin m^-2 s^-1, incident power W/m^2) of
    light settings L (before the reflection)."""
    if L["spectrum"] == "mono":
        return (np.array([L["wl"]]), np.array([L["P"] * L["wl"] * 1e-9 / (H * C0)]), L["P"])
    return 0.5 * (AM15_EDGES[:-1] + AM15_EDGES[1:]), AM15_PHI * L["suns"], 1000. * L["suns"]


def describe(L):
    if not L.get("on"):
        return "dark"
    face = {"x-": "x = 0", "x+": "x = Lx", "y-": "y = 0", "y+": "y = Ly", "z-": "z = 0", "z+": "z = Lz"}[L["face"]]
    src = (f"AM1.5G {L['suns']:g} sun{'s' if L['suns'] != 1 else ''}" if L["spectrum"] != "mono"
           else f"{L['wl']:g} nm, {L['P']:g} W/m²")
    return f"{src} through the face at {face}" + (f", R {L['R'] * 100:g} %" if L["R"] > 0 else "")


def column_generation(dist, a, phi):
    """Generation (m^-3 s^-1) of the nodes of one column along the light:
    dist (m) their distances from the lit face (ascending, the first on the
    face), a (n, nbin) absorption coefficients (1/m), phi (nbin) the photon
    flux that enters (m^-2 s^-1).  Each node's control length runs half-way
    to its neighbours (the core's control volumes); the photons absorbed in
    it, divided by that length."""
    x = np.asarray(dist, float); n = len(x)
    b = np.empty(n + 1); b[0] = x[0]; b[-1] = x[-1]
    if n > 1:
        b[1:-1] = 0.5 * (x[1:] + x[:-1])
    d = np.diff(b)
    tau = np.cumsum(np.vstack([np.zeros((1, a.shape[1])), a * d[:, None]]), axis=0)
    T = np.exp(-tau)
    absorbed = (T[:-1] - T[1:]) @ phi
    return np.where(d > 0, absorbed / np.where(d > 0, d, 1.), 0.)


def tensor_generation(L, xs, ys, zs, names, shaded=None):
    """Optical generation (m^-3 s^-1, shape (Nz, Ny, Nx)) of light settings L
    on a tensor grid (node lines xs, ys, zs in m; names: the material of every
    node, (Nz, Ny, Nx)); shaded: True on the columns under a contact on the lit
    face.  Also returns info: P_in (W/m^2), phi_in (photons m^-2 s^-1 entering
    after the reflection), lit (unshaded fraction of the face), wl, phi."""
    wl, phi, Pin = spectrum(L)
    phi_in = phi * (1. - L["R"])
    names = np.asarray(names, dtype=object)
    uniq, inv = np.unique(names.ravel().astype(str), return_inverse=True)
    A = np.zeros((len(uniq), len(wl)))
    for k, m in enumerate(uniq):
        A[k] = 1e9 if m in OPAQUE else alpha(m, wl) * 100.          # 1/m
    idx = inv.reshape(names.shape)
    ax = "xyz".index(L["face"][0]); flip = L["face"][1] == "+"
    c = np.asarray([xs, ys, zs][ax], float)
    dist = (c[-1] - c)[::-1] if flip else c - c[0]
    mv = np.moveaxis(idx, 2 - ax, -1)
    if flip:
        mv = mv[..., ::-1]
    rows = mv.reshape(-1, mv.shape[-1])
    pat, pinv = np.unique(rows, axis=0, return_inverse=True)
    Gp = np.array([column_generation(dist, A[p], phi_in) for p in pat])
    G = Gp[np.asarray(pinv).ravel()].reshape(mv.shape)
    if flip:
        G = G[..., ::-1]
    G = np.moveaxis(G, -1, 2 - ax)
    lit = 1.
    if shaded is not None and np.any(shaded):
        G = np.where(shaded, 0., G)
        lat = np.moveaxis(np.asarray(shaded), 2 - ax, -1)[..., 0]
        cw = [np.diff(np.concatenate([[v[0]], 0.5 * (v[1:] + v[:-1]), [v[-1]]])) for v in (xs, ys, zs)]
        wa, wb = [cw[i] for i in range(3) if i != ax][::-1]          # lateral widths, in the array's order
        Wt = np.outer(wa, wb)
        lit = float(np.sum(Wt * ~lat) / np.sum(Wt)) if np.sum(Wt) > 0 else 1.
    return G, dict(P_in=Pin, phi_in=float(np.sum(phi_in)), lit=lit, wl=wl, phi=phi_in)


def face_area(L, Lnm):
    """Area (m^2) of the lit face of a domain Lnm = (Lx, Ly, Lz) nm."""
    ax = "xyz".index(L["face"][0])
    a, b = [float(Lnm[i]) for i in range(3) if i != ax]
    return a * b * 1e-18
