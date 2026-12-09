# SemiSim 3D agent toolkit and AI assistant

`semiagent.py` is a set of tools that does without the window what the editor, ▶ Run and
↔ Sweep do, and checks the physics before and after a run. It is written for an AI
assistant (every command has a `--json` output), and it is just as usable by hand. On top
of it the repository carries a Claude agent and a skill, so Claude can design, check, run,
debug and judge devices for you.

> **Status: new and experimental, like the rest of SemiSim 3D 0.2.x.** The checks are
> estimates from closed-form theory; the simulations are checked against textbook theory,
> not against measurements of real devices.

## Quick start

In a terminal in the program's folder (Windows: `py` instead of `python3`):

```bash
python3 semiagent.py info                                    # program, core, threads
python3 semiagent.py templates --search "power mosfet"       # the template library
python3 semiagent.py new pn --Na 1e17 --Nd 1e16 --bias 0.5 -o pn.json --check
python3 semiagent.py run pn.json --out pn_run --assess       # solve, then judge
```

Open `pn.json` with File → Open device (its description, with the design numbers, is on
the Device page) or `pn_run/results.npz` with File → Open results (fields and curves
without solving).

## Commands

| Command | What it does | Writes |
|---|---|---|
| `info` | version, core library, CPU threads, free memory | - |
| `templates [--search W] [--group G]` | the template library with short descriptions | - |
| `show DEVICE` | regions, contacts (EOT, metals, barriers), profiles, mesh size, models, sweep | - |
| `families [NAME]` | the parametric families and their parameters | - |
| `new FAMILY --param value … -o FILE [--check]` | a complete device from a few numbers | device `.json` |
| `derive DEVICE --set PATH=VALUE … -o FILE` | a template / file with edits | device `.json` |
| `check DEVICE` | the physics before a run (nothing is solved); exit code 1 on errors | - |
| `run DEVICE [--out DIR] [--amr] [--cap [--cap-f HZ]] [--selfheat SINKS] [--no-sweep] [--threads N] [--method M] [--assess]` | bias point + sweep; `--cap-f`: the C-V's capacitances from small-signal AC at that frequency (a high-frequency C-V); `--selfheat "Drain=0"`: the self-heated bias point (heat map, T_max, R_th, the current at the device temperature) | `device.json`, `results.npz`, `sweep.csv`, `iv.png`, `params.json`, `summary.txt` |
| `ac DEVICE [--in T] [--out-terminal T\|none] [--f0 --f1 --ppd] [--bias T=V] [--sweep T:V0:V1:N]` | small-signal AC at the bias (or along a bias sweep): Y(f), f_T, f_max, g_m, g_ds, C_in, C_rss; a one-port's C(f), G(f) | `ac.csv`, `ac.png`, `params.json` |
| `assess RUN_DIR or results.npz` | the results against theory and typical values | - |
| `diagnose DEVICE [--sweep] [--budget S] [--method M]` | why it does not converge; a remedy that works | - |
| `grid DEVICE --vary PATH=v1,v2 [--vary2 …] [--auto-bv] -o FILE [--run]` | a comparison grid; `--auto-bv` makes every cell a breakdown sweep (reverse, to 1.15 × its own estimated BV, avalanche on) | comparison `.json` (+ `_results/`) |
| `grid-run FILE [--force] [--method M]` | solve a grid's missing cells (overnight runs) | `_results/cell_*.npz` |
| `tune DEVICE --vary PATH=LO:HI[:log] --target "METRIC=V" [--target "M>=V"] [--minimize M] [--set PATH=V] [--budget N] [-o DIR]` | search device parameters for targets: a root search (one parameter, one `=` target), golden section or Nelder-Mead otherwise; every run kept; best.json |
| `calibrate DEVICE --data v_i.csv --fit PATH=LO:HI[:log] [--terminal T] [--scale log|lin]` | fit parameters to a measured I-V (Levenberg-Marquardt on log|I|): values, standard errors, fitted.json |
| `transient DEVICE [--shape … --freq … --R … --L … --C … --Rload … --stabilize --netlist FILE --light-pulse "td,tr,tw,tf" --tau … --area …] [-o DIR] [--assess]` | time-domain run (the core's transient solver): reverse recovery, switching, rectification, stabilized cycles, the device in a circuit netlist, a photodiode's response to a light pulse | `results.npz`, `transient.csv`, `transient.png`, `device.json`, `params.json` |
| `waveform DEVICE --terminal T --shape sine …` | quasi-static response to V(t) (a quick sketch) | `waveform.csv`, `.png`, `.json` |
| `cut DEVICE [--path 'x,y,z; x,y,z; …'] [--name P] [--straight] [--bias T=V,…] [--out FILE.csv]` | the bias point sampled along a path (a smooth curve through the points, or straight segments; default: the device's saved path): the bands, densities, net doping, \|E\|, the field along the path and the critical field, per sample's region; the field-line breakdown estimate | `*_cut.csv` |
| `hot DEVICE [--bias T=V,…] [--gate G] [--drain D] [--age T1,T2,…] [--monitor VD,VG0,VG1,N] [--forward] [--K K] [--n N] [--out FILE.csv]` | hot carriers of a planar MOSFET: the lucky-electron gate current, the substrate-current estimate; with `--age`, ageing at that bias (interface traps at the drain end, the monitor curve again after each time: ΔV_th, Δg_m, the lifetime) | `FILE.csv` (with `--age`) |

`DEVICE` is a device file (`.json`), a results file (`.npz`), a run folder or a template
name (exact or a unique part of it: `"IRLZ44N), diffused"`).

`--method auto|newton|gummel` (run, diagnose, grid-run, transient) overrides the device's
solver (`solver.method`, default `auto`: the coupled Newton method where a direct solver fits
the mesh, the Gummel loop where it fails and on large 3-D meshes; see the manual, How the core
works). `run` reports which one solved the bias point (`Newton` / `Gummel` iterations), and
every sweep point records it (`dcm` in the results: 1 Newton, 2 Gummel, 4 Gummel after Newton
failed).

### Families (`new`)

| Family | Builds | Design rules |
|---|---|---|
| `pn` | abrupt p-n diode in any material, 1-D column, anode on top | layer thicknesses leave room for the depletion at the largest reverse bias; `--bias` sets ▶ Run's voltage; `--sweep iv/forward/reverse/breakdown` (breakdown: impact ionisation on, sweep to 1.15 × BV) |
| `pin` | p⁺ / drift / n⁺ power diode | `--bv 600` picks the drift doping (ionisation integral) and thickness (non-punch-through, +10 %) |
| `schottky` | metal on n or p layer, ohmic back | barrier from the metal table or the Cowley-Sze pinning model |
| `moscap` | MOS capacitor, any stack and metal | gate sweep from V_FB − 1.5 V to V_th + 1.5 V with C-V on |
| `nmos`, `pmos` | planar bulk MOSFET, 2-D section | body doping for a target V_th (`--vth`); MLDA for thin oxides, Lombardi on, tunnelling below 2 nm EOT; description gives λ and L/λ |
| `npn`, `pnp` | vertical BJT with extrinsic base | Gummel or output sweep; design estimates of β and the Kirk current |
| `resistor` | uniform bar | analytic R = L/(qµNA) and the velocity-saturation field |

### Editing by path (`derive`, `grid`)

`regs[1].doping=2e17`, `regs[n drift].doping=…` (a label, or a unique part of it),
`regs[*].mat=4H-SiC` (every semiconductor region), `cons[Gate].V=1.2`,
`cons[Gate].stack=SiO2 0.5, HfO2 2`, `cons[Gate].metal=TiN`, `implants[0].peak=5e17`,
`sweep.Ve=-600`, `sweep.N=121`, `sweep.cap=true`, `solver.avalanche=true`, `solver.btbt=true`
(band-to-band tunnelling), `solver.T=400`, `solver.tau0=1e-7`, `Nx=80`, `light.on=true`,
`light.spectrum=mono`, `light.wl=850`, `light.P=10` (W/m²), `light.suns=1`, `light.face=y-`,
`light.R=0.03`, `light.shade=false`, `solver.trapdyn=true` (trap dynamics in transients),
`sweep.drive=current` with `sweep.I0=1e-12`, `sweep.I1=3e-5` (a current source on the swept
terminal, A per cell: snapback), `sweep.drive="load line"` with `sweep.R=1e6` (Ω per cell),
`sweep.drive="arc length"` with `sweep.I1=…` (the curve itself, through folds in V and I).
Shortcuts: `--bias "Gate=1,Drain=0.05"`,
`--sweep "tgt=Gate,Vs=0,Ve=1.2,N=49"`, `--material Si=4H-SiC`, `--scale-mesh 1.5`.

## What `check` computes

From the device file alone (no solving), with the solver's own material parameters:

- **Doping islands**: connected n- and p-type parts of the semiconductor, which contacts
  touch them, which gates sit over them; islands with no contact (they float - the
  open-base case that slows or stalls the Gummel loop when they block).
- **Junctions**: for every touching n/p pair, along a line through it (both orientations
  when the junction has two large faces): V_bi, the depletion width at 0 V and at the
  largest reverse voltage the bias point and the sweep apply, the peak field, punch-through
  (the depletion reaches the next junction at another potential), reach-through (it reaches
  a contact), pinch-off (a neck between two layers at the same potential, e.g. a JFET neck
  or a JBS gap), and the avalanche breakdown voltage by the ionisation integral - against
  those voltages and the impact-ionisation switch; the band-to-band tunnelling current of
  the local model on the same field (inside the energy window between the two sides'
  quasi-Fermi levels) and the voltage where it reaches 1 A/cm² - a warning when it matters
  and the `btbt` switch is off, and which mechanism comes first. Mesh lines across each
  depletion layer.
- **Light** (a `light` block that is on): the share of the entering photons the
  semiconductor absorbs and the photocurrent that makes at most (q × pairs made per area of
  the lit face); warnings when contacts shade the whole face or nothing on the path absorbs
  (only Si, GaAs and Ge have absorption data).
- **Gates** (oxide boundary conditions): V_FB, long-channel V_th, maximum depletion, the
  oxide field over the bias conditions, the channel length and natural length λ (L/λ),
  whether the gate sweep reaches V_th; model advice (MLDA, Lombardi, tunnelling).
- **Deep levels** (Defects): each level's thermal emission rates e_n = σ_n v_th N_c
  exp(−E/kT), e_p and emission time at the device's temperature (`deep_levels` in the
  facts); in a transient, a note when a level is slower than a hundredth of the run and
  `trapdyn` is off (it would lag in reality), or its emission times when it is on; a note
  when `trapdyn` is on without deep levels or outside a transient.
- **Contacts**: metal "ohmic" contacts on light doping (they rectify), Schottky contacts on
  heavy doping (they tunnel), contacts touching no semiconductor, shorts.
- **Mesh and cost**: node count and memory; **sweep**: terminal, range and steps.

Levels: ✖ error (cannot run, or meaningless), ⚠ warning (likely a wrong or misleading
result), ℹ note, ✔ passed. The same check is in the program: Analysis → Check the device's
physics….

## What `assess` compares

Convergence of the bias point and every sweep point; then, depending on the sweep: diode
ideality and J₀ against Shockley's theory for that structure (neutral widths, the core's
mobility, lifetimes and band-gap narrowing); Schottky barrier from J₀ against the metal's;
BV against the 1-D ionisation integral; R_on,sp against the material's unipolar limit at
that BV; MOSFET subthreshold swing against 59.5 mV/dec·(1 + C_dep/C_ox) and the thermionic
limit, V_th against the long-channel value, field-effect mobility against the universal
curve, I_on/I_off; β, collector ideality, f_T and the Kirk current of a BJT; C_max against
C_ox. Under light: J_sc, V_oc, FF and the efficiency (AM1.5G), the fill factor against
Green's closed form for an ideal diode with that V_oc, the share of the pairs made that the
contacts collect; a photodiode's responsivity and external quantum efficiency (monochromatic
light). With a current, load-line or arc-length sweep (`sweep.drive`): snapback - the
trigger point (V_t1, I_t1) and the holding point (V_h, I_h). It ends with the
mesh-confidence advice.

## Time domain: `transient`

`transient DEVICE` runs the device's Transient settings (Sweep page → Transient, the
`transient` block of a device file; the `Transient: …` templates have them) or a source
given on the command line: `--terminal`, `--shape sine|square|pulse|step|triangle|dc|pwl`,
`--low/--high` (V; A for a current source), `--freq`, `--duty`, `--rise/--fall/--delay/--width`,
`--pwl "t,v; t,v"`, `--circuit RL|V|I`, `--R`/`--L` (die values), a load capacitor in series
with the terminal `--C` (F, die; starts discharged) with `--Rload` across it (Ω, die),
`--periods` or `--t-end`, `--rtol` (local error per step, 1e-3), and two device edits: `--tau`
(SRH lifetime of every semiconductor, s) and `--area` (die area, mm²).

`--stabilize` (a periodic source) runs cycle after cycle until a cycle repeats the one before -
the state at the cycle end (every contact's current and charge, the terminal and load
voltages, the stored electron and hole charge) changes by less than `--cycle-tol` (1e-3,
relative to each quantity's peak or swing over the cycle), and so does the distance to the
periodic state estimated from how fast those changes shrink - or `--max-cycles` (100) have run;
then it records `--record-cycles` (1) more, and the numbers, plot and files are of those. A load
capacitor's slow charge-up is extrapolated to its limit (Aitken, from its voltage at the cycle
ends) and the next cycles verify it; `--no-accel` cycles plainly. Keep `--cycle-tol` ≥ `--rtol`. The core integrates the drift-diffusion
equations in time (BDF1/BDF2 with error-controlled steps, the displacement current at the
contacts, the circuit in the same Newton system for quasi-1-D devices; a 2-D/3-D mesh takes
minutes). It writes `results.npz` (File → Open results: the Transient tab and its time
slider), `transient.csv` (t, source, terminal voltage and currents, stored electron and hole
charge), `transient.png` and `params.json` with the numbers: I_RM, t_rr (IEC 60747-2),
Q_rr, softness, I_F and di/dt at the turn-off, the stored plasma then; for a periodic source
η = (Q_f − Q_r)/(Q_f + Q_r) and the mean power over the last period; with a load capacitor
V_load, the ripple, the power into the load (the csv gains `V_load`); stabilized: after how many
cycles, the last change and the distance estimate (`params.json` → `transient.stats.steady`).

`assess RUN_DIR` (or `transient … --assess`) judges a transient: Q_rr against the plasma the
run itself stored at the zero crossing, the stored plasma against charge control (τ_HL·I_F;
emitter recombination when it is much less), I_RM against di/dt·t_a (a di/dt-controlled
recovery), Kingston's storage time for an abrupt switch-off, the softness, the half period
against the lifetime for a rectifier (with the remedies: a shorter lifetime, a Schottky
diode), the t_rr classes of real diodes; stabilized cycles (stable or not, and what to change),
the ripple against the capacitor's charge balance (I_load·T + Q_rr)/C, the load's share of
the power, and a load voltage still drifting (the start-up: `--stabilize`). A gate-driven MOSFET or
IGBT in a netlist (switching times, a double pulse, a gate charge) has no diode-recovery numbers
or checks - its current goes to zero because the channel turns off (since 0.2.10; `assess` skips
them for 0.2.9 results too): `assess` reports the switching numbers (`physics.switching`) and
judges the drain's voltage peak against the device's breakdown estimate (the 1-D ionisation
integral of its blocking junction): `physics.overshoot` below it, `physics.overshoot_bv` close
to or above it - a warning with impact ionisation off, when the simulated device blocks a
voltage a real one would avalanche at. `derive` edits the transient settings with
paths such as `transient.wave.f=1e6`, `transient.circ.R=5`; `grid DEVICE --vary
"transient.wave.f=1e3,1e5,1e6" --vary2 "solver.tau0=1e-7,1e-6,1e-5"` makes the frequency ×
lifetime grid of the Compare devices example.

**Stabilized cycles of a netlist.** `--stabilize` works with a netlist when one of its sources or
switches is periodic (the longest period counts): the cycles are compared end to end and the slow
states (inductor currents, capacitor voltages, a motor's speed) extrapolated; `--max-cycles`,
`--record-cycles`, `--no-accel` as for the built-in circuit.

**A light pulse: `--light-pulse "delay, rise, width, fall[, frequency]"`** (seconds, Hz)
switches the device's light (its `light` block, on) during the run - dark, then on for the
width, then dark again; the terminal is usually held (`--shape dc --high -5 --circuit V`).
The metrics give the photocurrent, its 10-90 % rise after the light's rise, its fall, and
the share of the pairs the pulse made that the contacts collected (`coll`).

**A circuit: `--netlist FILE`.** The device's terminals in a SPICE-like circuit (die values,
node 0 ground): `R`, `C`/`L` (`ic=`), `V`/`I` sources (`pulse(v0 v1 td tr tf pw [per])`,
`sin(off ampl f [td])`, `step(v0 v1 td [ramp])`, `pwl(t v …)`, a constant), `D` (compact
diode: `is= n= cj= tt=`), `S` (switch: `ctrl=wave ron= roff=`), `E`/`F` (controlled
sources), `M` (DC motor: `r= l= e=`, or `k= j= b= tl= w0=` for the speed), and the line
`device Anode=sw Cathode=dc` (terminal names or nets of the device). Up to four circuit nodes
carry device terminals (nodes held by ideal sources do not count); the coupled Newton must fit
the mesh. `--terminal` picks the terminal whose current the numbers (I_RM, t_rr, Q_rr) and the
plot use (default: the first in the device line); `--t-end` or `--periods` (of the netlist's
periodic sources) sets the length; `--stabilize` with a periodic source. The csv gains every node voltage `V(node)`
and element current `I(name)`; `params.json` → `transient.metrics` the energy of every element
over the run (`E_name`, J, negative = delivered), the energy balance `Ebal` (Tellegen: ~0),
with a periodic source the mean power `P_name` and every inductor's `Imean_L`/`ripple_L` over
the last period, and the device's recovery energy `Erec`. Templates: `Circuit: double-pulse
test, PiN as the DUT`, `Circuit: PWM motor drive, PiN freewheeling`. Write a netlist file for
the double-pulse test of a diode:

```
Vdc   dc 0   400
Lload dc sw  100u
Ls    sw s1  100n
S1    s1 0   ctrl=pwl(0 0 0.1u 0 1.1u 1 2.6u 1 3.6u 0 5u 0 6u 1 6.5u 1 7.5u 0)
Rs    sw sn  10
Cs    sn dc  4.7n
device Anode=sw Cathode=dc
```

## Time-varying inputs, quasi-static (`waveform`)

`waveform` applies V(t) - `sine`, `square`, `pulse`, `triangle` or `pwl "t:v,…"` - to one
terminal and solves the steady state at every time point (each continuing from the last).
The terminal current is I(t) = I_DC(V(t)) + dQ/dt, with the terminal charges of the
program's charge partition: the **quasi-static** large-signal picture. It reports the
device's response times and the frequency up to which the picture holds:

- a forward-biased junction stores minority charge for ~τ (Si µs): ~1/(2π·10·τ);
- a MOS capacitor's inversion layer forms by thermal generation in ~2τN/nᵢ (seconds in
  good Si) - above ~1-100 Hz a real capacitor follows the high-frequency C-V
  (`run --cap --cap-f 1e6`, since 0.3.0), not the quasi-static one;
- majority-carrier devices are limited by transit and dielectric relaxation (GHz).

It cannot show diode reverse recovery, transit-time delay or any non-quasi-static
effect - use `transient` for those.
Outputs: `waveform.csv` (V, DC current, charge, total current and the DC current's
resolution floor of every terminal),
`waveform.png` (input, current, I-V loop), `waveform.json` (harmonics, phase to V, THD,
energy per cycle, validity).

## Using it with Claude

- **Claude Code** in this repository: the agent `.claude/agents/semisim-device-engineer.md`
  preloads the skill `.claude/skills/semisim-device-design` (workflow, file format, physics
  rules, debugging). Ask for it by name, e.g. *"Use the semisim-device-engineer agent to
  design a 1.2 kV 4H-SiC PiN diode, find its breakdown voltage and compare it with silicon."*
- **Claude apps**: the same skill can be added to your account; Claude then needs the
  program's folder (a connected folder, or a clone of the repository).

The agent works in its own folder, runs `check` before every run, reports numbers with
their theory comparison and caveats, and never changes the program's source.

## New in 0.3.0: AC, Fermi-Dirac, self-heating

- `ac NMOS` solves the bias point, then the device's linearised equations at every frequency
  (the gate is the input and the drain the output by default; `--out-terminal none` gives a
  one-port). `params.json` holds every point's `fT_Hz`, `fmax_Hz`, `gm_S`, `gds_S`, `Cin_F`,
  `Crss_F` (one-port: `C_lowf_F` and C(f), G(f)) and `ac_ok`. With `solver.trapdyn` on, deep
  levels answer at their own rates (C and G disperse; the conductance peak sits at ω = 2 e_n).
- `solver.fermi_dirac = true` switches Fermi-Dirac statistics on. `check` reports
  `stats.degenerate` (with the suggestion) when it is off and a gated or floating layer is
  degenerate, and `stats.fd_bgn` when it is on together with band-gap narrowing.
- `solver.selfheat = {"on": true, "sinks": {"Drain": 0}, "Tamb": null, "feedback": true}`
  (R_th in K cm^2/W per contact; 0 holds it at the ambient; `Tamb` null = `solver.T`), or
  `run --selfheat "Drain=0"`. The bias point's `self_heating` in `params.json`: `P_VI`,
  `P_joule`, `P_rec` (their sum is `P_VI` to 1e-6), `Tmax`, `T_dev`, `Rth` (K/W per cell),
  `its`, `gain` (the thermal loop gain dT_out/dT_in of the last two passes: below 1 the point
  is stable, negative when the current falls as the device heats; null after one pass),
  `P_iso` (the isothermal power), `sink_Rth`, `runaway` (with `runaway_why`: above T_amb +
  600 K, or three passes in a row each heating the device more than the one before), `ok`
  (false, with `why`, when the heated bias point or the heat map did not converge or the
  temperature did not settle - its numbers are then not to be quoted). The templates
  `Self-heating: ...` are ready-made cases (a MOSFET, a PiN, an NPN stable and in runaway, an
  SOI LDMOS). `check` errors: `selfheat.nosink`, `selfheat.sink` (a name that is no
  contact); `selfheat.phase1` says what the model does not do.

## New in 0.3.1: paths, implants, strain, hot carriers

- `cut "PN Diode" --path "10,20,100; 500,120,100; 990,180,100"` solves the bias point and samples
  it along a Catmull-Rom curve through the points (`--straight`: segments); without `--path` it
  uses the first path saved with the device (`--name` picks another). JSON: `samples`,
  `length_nm`, `Ec_min_eV`/`Ec_max_eV`, the breakdown estimate.
- Device files: `implants[]` take `species`, `energy` (keV), `dose` (cm^-2), `tilt`, `rot`,
  `nrot` (1, 2, 4), `masks` ([a0, a1, b0, b1, h] nm), `sig_l`, `ann_T` (°C), `ann_t` (s), `ann_f`;
  `regs[].xge` (Ge fraction of a Si region); `layers[]` (`mat` of Si3N4, SiO2, poly-Si, HfO2,
  Al2O3, TiN, W; `x0, x1, z0, z1, h0, h1` nm with h above the surface; `stress` GPa, + tensile);
  `strain` ({"on": true, "typed": null} computed, {"typed": [sxx, syy, szz]}, {"on": false}).
  `derive` edits them by path (`implants.0.dose=6e13`, `layers.3.stress=2.0`).
- `hot "65nm NMOS (halo, LDD, spacers)" --bias Drain=1.5` reports `Ig_A`, `ID_A`, `Isub_est_A`,
  `Isub_bulk_A` (with impact ionisation on), `Em_Vcm`, `x_Em_nm`, `dV_max`, `below_barrier`.
  `--age 100,1000,1e4` adds `Vth0_V`, `gm0_S`, `rows` (`t_s`, `Nit_max_cm2`, `dVth_V`, `dgm_rel`),
  `lifetime_s` (50 mV) and `lifetime_gm_s` (10 %); the monitor reads the curve with source and
  drain swapped unless `--forward`.
- The six `65nm …` templates and the halo grid (`data/comparisons/halo_vth_rolloff_65nm.json`,
  results included; `grid-run` recomputes it).

## For developers

`semiagent.py` uses only GUI-independent functions of `main.py` (`template_device_json`,
`device_from_json`, `setup_device`, `run_point`, `run_sweep`, `run_transient_dev`,
`cmp_run_cell`, the extraction functions, `save_results`, `tr_results`) and mirrors the core's material table
(`mat_init`). `tests/test_agent.py` (about a minute) checks the mirror against the core
(n_i, E_g, mobility through solved resistors), the breakdown calculator against the bundled
comparison results, the check on every template, every family (check, run, assess), derive,
results files, grids, the waveform, the transient (reverse recovery, the circuit equation,
rectification against frequency) and the command line. Change `MATERIALS` in
semiagent.py together with `mat_init()`.

## Tune and calibrate

`tune` runs the device (`run`: bias point and sweep) once per evaluation, each derived with the
`--vary` values (and the fixed `--set` edits) in its own folder `eval01/ …`, and reads the metrics from
the run's params (a bare name is looked up in `metrics`: `BV`, `Vth`, `SS`, `beta_max`, `VA`, …; a
dotted path reaches anything: `metrics.extras.bjt.fT_max_Hz`). One parameter and one `=` target: the
range's ends must bracket the target, then secant steps safeguarded by bisection (Illinois); a run whose
metric falls outside the bracket's values is not trusted (a noisy metric). Otherwise a penalty objective:
the targets' relative violations squared × 100, plus the metric to minimize (or minus the one to
maximize) - golden section for one parameter, Nelder-Mead in the unit cube (log axes where asked) for
more. Resolution: a metric read from a sweep is only as fine as the sweep (`--set sweep.N=241` for a
breakdown voltage). Example - the drift doping of a 300 V PiN for BV = 200 V (6 runs, 1.385e15 cm⁻³):

```
python3 semiagent.py new pin --bv 300 -o pin.json
python3 semiagent.py tune pin.json --vary "regs[0].doping=8e14:4e15:log" --target "BV=200" --set sweep.N=241
```

`calibrate` sweeps the terminal over the data's voltages for every trial and compares log|I| (or I with
`--scale lin`); the parameters move in their ranges' unit coordinates (log where asked), the Jacobian by
differences; it refuses fewer points than parameters and warns when JᵀJ is ill-conditioned (the data do
not decide the parameters separately). The data file: two columns, V and I (A for the die; a header line
is skipped).

