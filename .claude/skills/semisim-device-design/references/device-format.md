# SemiSim 3D device file (`format: semisim3d-device`)

What File → Save device writes and File → Open device / `semiagent.py` read. JSON; lengths
in **nm**, doping in **cm⁻³**, voltages in **V**. `main.check_device_json()` validates a file
(it raises on the first bad field) - `semiagent.py check` runs it first. Prefer `new` /
`derive` to writing this by hand; edit by path (`derive --set path=value`).

## Top level

| Key | Meaning |
|---|---|
| `format`, `version` | `"semisim3d-device"`; version 2 only when there are `implants` |
| `name` | shown as the device name |
| `desc` | optional description text, shown on the Device page (semiagent writes the design numbers here) |
| `Lx, Ly, Lz` | domain size (nm). **y is depth: the top surface is y = 0** in every template |
| `Nx, Ny, Nz` | base node counts per axis (≥ 2; 3 on an axis = a 2-D/1-D section) |
| `graded` | true: nodes concentrate at junctions/interfaces (8× density), boundary layers at gates and metal faces |
| `dense_x/y/z` | extra positions (nm) to refine around (junction planes are found automatically) |
| `meta` | `wl` (W/L for constant-current V_th = 100 nA·W/L), `nodes`/`clear` (fixed node positions, e.g. both faces of a thin oxide), `refine`, `view`, `ivnet`, `ivfloat`, `ivout`, `extrude` |
| `regs` | regions (below); **later regions override earlier ones** where they overlap |
| `cons` | contacts (below), at most 32 |
| `sheets` | fixed interface sheet charges (q/cm²), e.g. the AlGaN/GaN polarisation |
| `implants` | graded doping profiles added to the regions' doping |
| `defects` | traps, inclusions, dislocations, radiation damage (library presets) |
| `mesh` | `type`: `rect` (graded tensor) or `tri` (triangular prisms, round/sloped outlines); `prism_axis`; `amr`: lines added by adaptive refinement |
| `sweep` | the ↔ Sweep page (below) |
| `power` | die scaling: `area` (active area mm²), `rsp` (series resistance outside the cell, mΩ·cm²), `rpkg` (mΩ) |
| `solver` | temperature, iteration limits, tolerances, model switches (below) |
| `run` | what ▶ Run does: `"sweep"` (bias point and sweep), `"transient"`, `"ac"` (small-signal AC) |
| `transient` | the Transient page: `tgt`, `wave` (`kind` sine/square/pulse/step/triangle/dc/pwl, `v0`, `v1`, `f`, `duty`, `tr`, `tf`, `td`, `tw`, `pts`), `circ` (`kind` V/I, `R`, `L`, load `C` with `Rp` across it), `netlist` (text; replaces `circ`), `periods` or `t_end`, `rtol`, `steady` (stabilized cycles: `on`, `tol`, `max`, `out`), `light` (a light pulse: `td`, `tr`, `tw`, `tf`) |
| `light` | illumination (Solver page): `on`, `spectrum` (`AM1.5G` or `mono`), `suns`, `wl` (nm), `P` (W/m²), `face` (`y-` = top), `R` (front reflectance), `shade` (contacts on the lit face block light) |
| `ac` | small-signal AC: `inp`, `out` (terminals; `"(none: one-port)"` for a one-port), `f0`, `f1` (Hz), `ppd` (points per decade) |
| `agent` | written by semiagent: family, parameters, design numbers, edits (the GUI ignores it) |

## Region (`regs[i]`)

```json
{"mat": "Si", "x0": 0, "y0": 0, "z0": 0, "x1": 200, "y1": 1000, "z1": 200,
 "dtype": "n", "doping": 1e16, "label": "n drift", "shape": null}
```
- `mat`: Si, Ge, GaAs, InP, 4H-SiC, GaN, AlGaAs (x = 0.3), AlGaN (x = 0.25); insulators
  SiO2, Al2O3, HfO2, Si3N4, Void, `Metal (incl.)`. At most 16 materials per device
  (gate-stack layers count).
- `dtype` n / p (`i` for insulators); `doping` ≤ 1e11 counts as undoped.
- Points in no region are the first region's material, undoped: make region 0 the
  background (the whole box) and put smaller regions after it.
- `shape` (optional): a cross-section outline normal to `axis` that cuts the box (round
  fins, nanowires, sloped trenches) - `{"axis": "x", "pts": [[u, v], ...], "radii": [...],
  "hole": false}`; use the `tri` mesh for it.

## Contact (`cons[i]`)

```json
{"face": 2, "i0p": 0.0, "i1p": 0.18, "j0p": 0.0, "j1p": 1.0, "bc": 0, "V": 0.0,
 "pm": 4.05, "tox": 10.0, "nox": 0.0, "stack": null, "metal": "", "net": "",
 "label": "Source", "k0p": 0.0, "k1p": 1.0, "shape": null}
```
- `face`: 0 x-min, 1 x-max, 2 y-min (top), 3 y-max (bottom), 4 z-min, 5 z-max, 6 box
  (buried electrode: a gate in meshed oxide, or a buried ohmic contact).
- Extent on the face as **fractions 0…1** of the domain: `i0p..i1p`, `j0p..j1p` along the
  face's two axes in x-y-z order (face 0/1: y then z; face 2/3: x then z; face 4/5: x then y);
  a box also `k0p..k1p` along z (box: i→x, j→y, k→z).
- `bc`: 0 Ohmic, 1 Schottky, 2 Gate. A face gate (bc 2 on faces 0-5) is an oxide boundary
  condition: `tox` (nm, SiO2) or `stack` = `[["SiO2", 0.5], ["HfO2", 2.5]]` semiconductor
  side first (EOT from it); `nox` fixed oxide charge (q/cm²); `pm` work function (eV).
- `metal`: a key of the metal table (Al, Ti, Ag, Cr, W, Mo, Cu, Au, Pd, Ni, Pt, TiN, TaN,
  TiSi2, CoSi2, NiSi, PtSi, ErSi2, `n+ poly-Si` 4.05 eV, `p+ poly-Si` 5.17 eV) or "" (ideal /
  `pm`). On a semiconductor face a metal makes a *physical* contact (thermionic emission,
  image force, barrier tunnelling): it is ohmic only on ≳1e19-1e20 cm⁻³; on light doping it
  rectifies. A gate with a metal takes its work function.
- `net`: contacts with the same net name are one terminal (one voltage, swept together,
  currents summed) - the sides of a FinFET gate, NMOS+PMOS gates of an inverter.

## Doping profile (`implants[i]`)

```json
{"dtype": "p", "peak": 8e17, "face": "y0", "a0": 0, "a1": 650, "b0": 0, "b1": 1e9,
 "kind": "gauss", "Lv": 570, "Rp": 0, "lat": 0.8, "label": "p-body (diffused)"}
```
`kind` gauss: N = peak·exp(−((d−Rp)/Lv)²); erfc: N = peak·erfc(d/Lv); `face` y0 (top), y1,
x0, x1, z0, z1; mask window `a0..a1`, `b0..b1` (nm) along the face's two axes; `lat` lateral
spread under a mask edge as a fraction of Lv (0.7-0.85 Si diffusion; 0 SiC implants).

## Sweep (`sweep`)

`tgt` swept terminal (contact label or net), `Vs`, `Ve`, `N` points (≤ 2000), `flt` a
terminal solved for zero current at every point (inverter output, open base) or null,
`out` observed terminal ("auto"), `bv` current density (A/cm²) that defines BV (0 = runaway),
`cap` true = capacitance matrix at every point (C-V; MOSFET set C_iss/C_oss/C_rss): quasi-static,
or with `capf` (Hz, 0 = quasi-static) from small-signal AC at that frequency (a high-frequency C-V).
`drive` (absent = "voltage"): "current" - a current source on `tgt`, its voltage solved; it
follows the voltage from `Vs` until the current reaches `I0`, then steps the current to `I1`
(A per simulated cell, log steps) - snapback; "load line" - a source `Vs` → `Ve` behind `R`
(Ω per cell); "arc length" - the curve itself from `Vs` towards `Ve` until |I| reaches `I1`,
through folds in voltage and current. These need the coupled Newton and take no `flt`/`cap`.
Non-swept contacts stay at their `V`. ▶ Run solves the contacts' `V` (the bias point).

## Solver (`solver`)

`T` (K), `max_p`, `max_c`, `max_g` (iteration limits), `tol_p`, `tol_c` (1e-8, 1e-6),
switches `bgn`, `tau` (lifetime vs doping), `vsat`, `qc`, `lombardi`, `tunnel`, `metal_te`,
`metal_tunnel`, `avalanche`, `ionisation`, `btbt`, `trapdyn` (deep levels fill and empty at
their own rates in transients and AC), `fermi_dirac` (0.3.0); `tau0` background SRH lifetime
("" = material default, `1e-7` s, `none`); `caxis` x | y | z | off (4H-SiC c-axis, default
y); `method` auto | newton | gummel; `selfheat` (0.3.0): `{"on": true, "sinks": {"Drain": 0}}`
- the heat-sink contacts with their R_th to the ambient in K cm²/W (0 = held at the
ambient), optional `Tamb` (K, default `T`) and `feedback` (default true).

## Results file (`.npz`)

`main.save_results` / `read_results`: the device, the mesh fingerprint, solved states
(potential and quasi-Fermi levels of every node + contact voltages) and sweeps (run_sweep
arrays: `V`, `I` [points × contacts, A per cell, into the device], `F` resolution floors,
`conv`, `Qn`, `Qp`, `K` capacitance matrices). Open with File → Open results.

## Comparison file (`format: semisim3d-comparison`)

Rows × columns (≤ 6 × 6) of whole device files (`cells["r,c"].device`), results in
`<name>_results/cell_<id>.npz`. `semiagent.py grid` writes one; `grid-run` solves it.
