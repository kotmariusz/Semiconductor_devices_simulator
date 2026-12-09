---
name: semisim-device-design
description: Design, simulate, check and debug semiconductor devices with SemiSim 3D (the kotmariusz/Semiconductor_devices_simulator repo, semiagent.py). Use when asked to create a device or template (diode, Zener, MOSFET, BJT, power device, Schottky, MOS capacitor, solar cell, photodiode...), check a device's physics before a run, run devices without the GUI, judge results against theory and real devices, find out why a device does not converge, build comparison grids, tune parameters for a target or fit them to measured data, simulate in time (reverse recovery, switching, gate charge, a rectifier against frequency, a circuit netlist, a light pulse), or find a device's small-signal AC response (f_T, f_max, a high-frequency C-V) or how hot its bias point runs (self-heating).
---

# SemiSim 3D device engineering

SemiSim 3D is a 3-D drift-diffusion simulator (C core + Python/Tk GUI). `semiagent.py`
in the repository root is your toolbox: it builds device files, checks their physics
before anything is solved, runs them without a window, judges the results, diagnoses
convergence problems, makes comparison grids and runs devices in time (`transient`). Use it
instead of writing device JSON or physics formulas by hand: it uses the solver's own
material parameters, so its numbers and the simulation agree (tests/test_agent.py).

## Setup (once per session)

```bash
cd <repo>                       # the folder with main.py and semiagent.py
python3 semiagent.py info       # version, core, CPU threads (builds the core on first use)
```
- Needs Python 3.8+ with tkinter, numpy, matplotlib (`bash install.sh`; Windows: `install.bat`,
  then `py` instead of `python3`). No display is needed.
- If the repo is missing: `git clone https://github.com/kotmariusz/Semiconductor_devices_simulator`.
- Every command takes `--json`; read that output rather than scraping text.
- One solver process at a time: two at once on a 2-core laptop oversubscribe OpenMP and
  stall. Long runs: `--threads N`, and run them in the background.

## The workflow

1. **Understand the goal.** Device class, material, ratings (voltage, current, V_th...),
   what the user wants to learn (an I-V curve, breakdown, a comparison, a trend). Ask only
   when a wrong guess is expensive; otherwise state your reading and proceed.
2. **Start from the closest thing that already works.**
   - `python3 semiagent.py templates --search "<words>"` - 97 tested templates (diodes,
     a Zener, BJTs, MOSFETs, FinFET/GAA, CMOS, 65 nm planar CMOS from process implants with
     halo and strain, JFET, HEMTs, VDMOS/LDMOS/trench/superjunction/IGBT, SiC/GaN power, solar
     cells and photodiodes under light, LEDs, defects, circuits, self-heating); `show "<name>"` explains one: what it is (Device), what Run and Sweep do,
     where to look, the numbers to expect, what to try, its limits and sources.
   - `python3 semiagent.py families` - parametric generators: `pn`, `pin`, `schottky`,
     `moscap`, `nmos`, `pmos`, `npn`, `pnp`, `resistor`; `families <name>` lists parameters.
   - Family when the device is textbook-simple and you need its numbers to be yours;
     template (+ `derive`) when the structure is complex (power, multi-gate, HEMT, BJT layouts).
3. **Create the device file.**
   - `new pn --Na 1e17 --Nd 1e16 --bias 0.5 --sweep forward -o pn.json`
   - `new pin --mat 4H-SiC --bv 1200 -o sic_pin.json` (drift chosen for the BV)
   - `new nmos --L 65 --stack "SiO2 0.5, HfO2 2" --vth 0.35 -o n65.json` (body doping set for
     the V_th; a midgap metal such as `--metal TiN` would need a light body, and a planar
     gate then loses control - `check` reports L/λ)
   - `derive "RW: Si MOSFET 55V (IRLZ44N)" --set "regs[n epi (55V)].doping=5e15" --sweep "tgt=Drain,Vs=0,Ve=80,N=81" --set solver.avalanche=true -o blocking.json`
   - Paths: `regs[i|label].field`, `cons[label].V|metal|stack|tox`, `implants[i].peak`,
     `sweep.tgt|Vs|Ve|N|cap|flt|out|drive|I0|I1|R`, `solver.T|avalanche|btbt|trapdyn|qc|lombardi|tunnel|tau0|...`,
     `light.on|spectrum|suns|wl|P|face|R|shade`,
     `Nx|Ny|Nz|Lx...`, `regs[*].mat=4H-SiC` (all semiconductor regions). `--bias "Gate=1,Drain=0.05"`,
     `--scale-mesh 1.5`, `--material Si=4H-SiC`. Format details: [references/device-format.md](references/device-format.md).
4. **Check the physics before running:** `python3 semiagent.py check dev.json`. It gives
   each junction's built-in voltage, depletion at the bias and sweep voltages, punch- and
   reach-through, the avalanche BV (1-D ionisation integral, the core's coefficients) against
   the voltages and the impact-ionisation switch; each face gate's V_FB, V_th, oxide field,
   natural length λ and L/λ; rectifying "ohmic" metal contacts; floating regions; mesh lines
   across each junction; sweep range and steps. Fix every **error**. For each **warning**,
   fix it or say in your answer why it is acceptable here. The same check is in the GUI
   (Analysis → Check the device's physics…).
5. **Run:** `python3 semiagent.py run dev.json --out dev_run [--amr] [--assess]` - bias
   point + sweep. Writes `results.npz` (GUI: File → Open results), `sweep.csv`, `iv.png`,
   `params.json` (V_th, SS, I_on/I_off, BV, R_on,sp, diode n and J₀, β, f_T, V_A, C-V...).
6. **Judge:** `python3 semiagent.py assess dev_run` - Shockley J₀ and ideality, BV vs the
   ionisation integral, SS vs 59.5·(1+C_d/C_ox) mV/dec and the thermionic limit, V_th vs the
   long-channel value, field-effect mobility vs the universal curve, C_max vs C_ox, R_on,sp
   vs the material's unipolar limit, β/f_T/Kirk. Rules of thumb and typical values of real
   devices: [references/physics-rules.md](references/physics-rules.md).
7. **Iterate:** change one thing at a time with `derive`; for a trend use a grid:
   `grid dev.json --vary "regs[1].doping=1e15,3e15,1e16" [--vary2 "regs[*].mat=Si,4H-SiC"] --auto-bv -o g.json --run`
   (opens in Analysis → Compare devices). `--auto-bv` makes every cell a breakdown sweep
   (reverse, to 1.15 × its own estimated BV, avalanche on). Cells keep the base device's
   thicknesses: design the base for the cell with the highest BV, or the others reach
   through and their BV hardly changes. Confirm any key number on a finer mesh
   (`derive dev.json --scale-mesh 1.5`, or `run --amr`): >2-3 % change means the mesh sets it.
8. **If it does not converge:** `python3 semiagent.py diagnose dev.json [--sweep]` tries one
   remedy at a time and names the one that works. Playbook and known solver limits:
   [references/debugging.md](references/debugging.md).

## Reporting to the user

- Give numbers with units and their basis: "BV = 52 V (simulated; 1-D estimate 51.7 V)".
  Currents are **per simulated cell**: quote densities (A/cm², or A/µm of width for MOSFETs:
  I / Lz) and say how to scale to a die (Sweep page → Power device: active area).
- Say what the toolkit's estimates are: depletion approximation, 1-D ionisation integral,
  long-channel MOS formulas - guides, not truth. The simulation is checked against textbook
  theory (validate.py), not against measurements; real parts add edge termination,
  packaging, self-heating and process spread. Never present a result as measured data.
- Name the files you made and how to open them: device `.json` → File → Open device (its
  description shows on the Device page); `results.npz` → File → Open results (fields and
  curves without solving); a grid `.json` → Analysis → Compare devices.
- Mention every check warning you left in place, and the next experiment worth running.

## Modelling choices (Solver page / `solver.*`)

| Switch | Use it for | Leave it off when |
|---|---|---|
| `avalanche` (impact ionisation) | any breakdown question, blocking sweeps near BV | normal operation far below BV (slower, needless) |
| `btbt` (band-to-band tunnelling) | Zener diodes (with `avalanche`: a 5 V Zener has both), heavily doped junctions above ~0.7 MV/cm, GIDL, tunnel FETs; `check` says when it matters | fields below ~0.5 MV/cm (no effect) |
| `qc` (MLDA quantum confinement) | EOT < ~3 nm or body ≥ 5e17: V_th, C_inv | thick oxides, power devices |
| `lombardi` (surface mobility) | every MOSFET channel (Si, 4H-SiC channel model) | no gate |
| `tunnel` (gate tunnelling) | EOT < ~2 nm, Fowler-Nordheim studies | thick oxides (zero leakage is fine) |
| `ionisation` (incomplete, 4H-SiC) | p-type SiC (Al ~few % ionised) | Si/GaN (no data; no effect) |
| `metal_te`, `metal_tunnel` | real metal contacts (Schottky, ohmic on n⁺) | ideal contacts wanted |
| `trapdyn` (trap dynamics) | transients with deep levels slower than the run (DLTS, current collapse, recovery after a stress); `check` lists each level's emission time | steady states (no effect), fast levels |
| `fermi_dirac` (Fermi-Dirac statistics, 0.3.0) | degenerate layers that matter: a gated or floating n++/p++ layer, a degenerate BJT base or emitter, GaAs above ~4e17, HEMT channels, strong inversion; `check` suggests it (`stats.degenerate`) | non-degenerate devices (no effect); with `bgn` on it double-counts part of the degeneracy (`stats.fd_bgn`) |
| `selfheat` (`{"on": true, "sinks": {"Drain": 0}}`, or `run --selfheat "Drain=0"`; 0.3.0, phase 1) | how hot the bias point runs: T_max, R_th, the current at the heated temperature (lumped feedback) | sweeps and transients (isothermal anyway); a tiny cell with a package-sized R_th per area runs away - the cell's power density is not the die's |
| `tau0` (background lifetime) | leakage below the resolution floor, floating regions | default material lifetimes |
| temperature `T` | 250-450 K is the fitted range | - |

The program models: drift-diffusion, Boltzmann statistics, SRH/Auger/radiative, band-gap
narrowing, Masetti/Caughey-Thomas mobility with velocity saturation, MLDA, Lombardi,
gate and metal-contact tunnelling, impact ionisation (local), incomplete ionisation (SiC),
traps/defects, doping profiles, GaN polarisation sheets, band-to-band tunnelling (local Hurkx,
generation only), light (Beer-Lambert, AM1.5G or one wavelength; Si, GaAs, Ge absorb),
transients (one driven terminal: source + series R, L, a load capacitor with its resistor,
stabilized cycles; or a circuit netlist with up to four device nodes: R, L, C, sources,
diodes, switches, a DC motor; a light pulse), small-signal AC (`ac`: Y(f), f_T, f_max, C(f);
`run --cap --cap-f 1e6`: a high-frequency C-V; trap dynamics give C and G dispersion),
Fermi-Dirac statistics (switch) and self-heating of the bias point (phase 1: heat map + one
device temperature). Not modelled: a temperature map inside the electrical models and
thermal transients, ballistic transport, field plates, light trapping and reflections inside
the device, forward (Esaki) tunnel currents.

Sweeps can drive the terminal by a current (`sweep.drive=current`, `I0`, `I1` in A per cell),
through a load line (`drive="load line"`, `R`) or along the curve (`drive="arc length"`,
`I1`): snapback, a thyristor's breakover - `run` reports the trigger and holding points.
They need the coupled Newton (box mesh, 1-D/2-D or small 3-D).

## Light: solar cells and photodiodes

A device file's `light` block (GUI: Solver page → Light) lights it through one face:
`derive dev.json --set light.on=true --set light.spectrum=mono --set light.wl=850 --set
light.P=10` (W/m²; AM1.5G: `light.suns=1`); `light.face=y-` is the top, `light.R` the front
reflectance, `light.shade=false` makes contacts on that face transparent (a 1-D slice's full
contact would otherwise block everything - `check` warns). `check` says what share of the
photons the semiconductor absorbs and the photocurrent that allows; `run` + `assess` give
J_sc, V_oc, FF and the efficiency (per lit-face area) against Green's fill factor and the
share of pairs collected, or a photodiode's responsivity and EQE. A photodiode's speed:
`transient pd.json --terminal Anode --shape dc --high -5 --circuit V --t-end 3e-9
--light-pulse "1e-10, 1e-11, 1e-9, 1e-11"` (rise, fall, collected charge).

## Tune and calibrate

`tune dev.json --vary "regs[0].doping=8e14:4e15:log" --target "BV=200" [--budget 12]` finds
parameters for targets (`=`, `>=`, `<=`; several `--vary`; `--minimize`/`--maximize` any
number in params.json, e.g. `eta`); every run keeps its folder, `tune.csv` lists them.
`calibrate dev.json --data iv.csv --fit "solver.tau0=1e-8:1e-4:log" [--terminal Anode]`
fits parameters to a measured I-V (two columns V, I) with standard errors; it refuses data
that cannot decide them. Both use the full simulation: budget a few runs per parameter.

## Time domain (switching, reverse recovery, sinusoids, pulses)

`python3 semiagent.py transient "PiN reverse recovery" --assess` runs a device's Transient
settings (the `Transient: …` templates have them), or a source you give:
`transient dev.json --terminal Anode --shape sine --low -100 --high 100 --freq 1e5 --R 10
--periods 3 [--tau 1e-6] [--area 10]` (also `square`, `pulse`, `step` with `--rise`,
`triangle`, `dc`, `pwl "t,v; t,v"`; `--circuit I` for a current source in amperes). The
core's transient solver (BDF2, error-controlled steps, displacement current; the circuit
R, L in the same Newton system) gives I(t), V(t) and the stored charge; params.json has
I_RM, t_rr (IEC 60747-2), Q_rr, softness, di/dt and, for a periodic source, η and the mean
power. R, L and currents are die values when the device has `power.area`. Quasi-1-D
devices (one cell across in two directions) take seconds; a 2-D/3-D mesh takes minutes -
keep transient devices 1-D when the physics allows. `assess` checks Q_rr against the stored
plasma, I_RM against di/dt·t_a, Kingston's storage time for an abrupt switch, and the half
period against the lifetime. A frequency × lifetime grid: `grid dev.json --vary
"transient.wave.f=1e3,1e5,1e6" --vary2 "solver.tau0=1e-7,1e-6,1e-5" --run`.

A device in a real circuit - a double-pulse test, a motor drive, a gate driver, a rectifier
with its load: `transient dev.json --netlist circuit.cir [--t-end 8e-6 | --periods 10]
[--terminal Anode]`. The netlist is SPICE-like, die values, node 0 ground: `R`, `C`/`L`
(`ic=`), `V`/`I` (`pulse(v0 v1 td tr tf pw [per])`, `sin(off ampl f)`, `step`, `pwl`), `D`
(`is= n= cj= tt=`), `S` (`ctrl=wave ron= roff=`: closed at 1), `E`/`F`, `M` (DC motor `r= l=
e=`, or `k= j= b= tl= w0=` with its speed), and `device Anode=sw Cathode=dc`. params.json
gains the energy of every element (`E_name`), the balance `Ebal` (~0), with a periodic source
`P_name` and `Imean_L`/`ripple_L`, and `Erec`; a gate-driven MOSFET/IGBT gets its switching
numbers (t_d(on), t_r, E_on, t_d(off), t_f, E_off) and, with a current source into the gate,
the gate charge (Q_g, Q_gs, Q_gd, the plateau). Templates `Circuit: double-pulse test, PiN as
the DUT`, `Circuit: PWM motor drive, PiN freewheeling`, `Circuit: switching times / gate
charge / double-pulse test, Si power MOSFET` (the 2-D MOSFET double pulse takes about six
minutes: RC snubbers damp its ringing). A gate-driven switch gets no diode-recovery numbers;
`assess` judges its V_DS peak against the breakdown (`physics.overshoot_bv`). Limits: the coupled Newton must fit
(1-D, 2-D), at most four device nodes; `--stabilize` with a periodic source. Ideal switches with fast ramps and a
loop inductance give large overshoots - give them ramps (the switch's di/dt) or a snubber.
For the steady periodic response (after a capacitor has charged, stored charge has built up)
add `--stabilize`: it runs until a cycle repeats the one before (`--cycle-tol`, 1e-3, not
below `--rtol`; `--max-cycles` 100) and reports that cycle - check `stable` in the metrics
before quoting numbers. `--C 5e-6 --Rload 200` puts a smoothing capacitor with its load in
series with the terminal (die values; it starts discharged; its slow charge-up is
extrapolated and verified, `--no-accel` to cycle plainly): V_load, ripple, P_load; `assess`
checks the ripple against (I_load·T + Q_rr)/C. Template: `Transient: Si PiN half-wave
rectifier with capacitor`.

`waveform` (`--terminal Anode --shape sine --amplitude 0.7 --freq 50`) is the older
**quasi-static** sketch: a steady-state solve per time point, I(t) = I_DC(V(t)) + dQ/dt,
with the frequency up to which that holds for this device. It has no reverse recovery or
transit-time delay - use `transient` for those.

## Small-signal AC and self-heating

`ac dev.json [--in Gate] [--out-terminal Drain|none] [--f0 1e3 --f1 1e12 --ppd 4]
[--bias "Gate=1.2,Drain=1"] [--sweep Gate:0.4:1.2:9]` solves the bias point, then the
device's linearised equations at every frequency: Y(f), the current gain |h21| and Mason's
U, f_T (|h21| = 1) and f_max (U = 1; extrapolated at -20 dB/dec when outside the range, and
marked so), g_m, g_ds, C_in, C_rss (`ac.csv`, `ac.png`, params.json; `ac_ok` false: some
frequencies did not converge). `--out-terminal none` gives a one-port's C(f) and G(f): a
MOS capacitor, a junction, a deep level (with `solver.trapdyn` on its conductance peaks at
ω = 2 e_n). `--sweep` gives f_T against bias. A high-frequency C-V: `run dev.json --cap
--cap-f 1e6` (the quasi-static `--cap` lets the inversion layer follow, which a 1 MHz meter
never sees). Rectangular mesh only, and the numbers are the intrinsic cell's: no pad
capacitances or lead inductances.

`run dev.json --selfheat "Drain=0"` (or `solver.selfheat`; the R_th of each heat-sink
contact in K cm²/W, 0 holds it at the ambient) solves the bias point, the heat map of its
Joule and recombination heat, and the bias point again at the device temperature (lumped
feedback). params.json `self_heating`: `P_VI`, `Tmax`, `T_dev`, `Rth` (K/W per cell),
`gain` (the thermal loop gain: below 1 stable, negative when the current falls as it heats),
`P_iso` (the isothermal power), `runaway` (with `runaway_why`), and `ok` - false, with `why`,
when a solve did not converge or the temperature did not settle: don't quote its numbers
then. The `Self-heating: ...` templates are worked cases (MOSFET, PiN, NPN stable and in
runaway, SOI LDMOS). The sweep after it runs at the ambient (isothermal). The cell is a slice of
the die: lateral spreading and the package belong in the sinks' R_th, and a tiny cell
given a die's R_th per area runs too hot (its power density is the cell's, not that of a
die with space between its devices). Phase 1 has no thermal transients (Z_th).

## Process implants, strain, hot carriers, paths (0.3.1)

- Planar MOSFETs from their process: `implants[]` by recipe (`species`, `energy` keV, `dose`,
  `tilt`, `nrot`, `masks` [a0,a1,b0,b1,h] for the gate stack, `ann_T`/`ann_t`); start from the
  `65nm …` templates. The range table is approximate (~15-20 %): when the user has SRIM or
  measured numbers, type the profile by `peak`, `Rp`, `Lv` instead. Recipe implants are capped
  at the active limit (As 3e20, B 2e20). A mask that should span the whole width must reach the
  cell's edge (0 … beyond Lz).
- Strain: `layers[]` (films above y = 0, `stress` GPa + tensile) and `regs[].xge` (SiGe).
  Keep SiGe inside the p+ source/drain - at the channel its band step cuts the current.
  `strain: {"typed": [sxx, syy, szz]}` overrides the elastic solve. Expect +5-20 % on-current,
  more in the linear region (velocity saturation takes part of the gain).
- Hot carriers: `semiagent.py hot DEVICE --bias Drain=V [--age t1,t2,...]`. Quote I_g / I_D and
  I_sub / I_D from it, not the solver's avalanche current in channels below ~100 nm (the local
  model overrates it). Ageing's K and n are placeholders until fitted to measured ΔV_th; say so.
- Bands or fields along a curve: `semiagent.py cut DEVICE --path 'x,y,z; ...'` (nm) -> CSV.

## Habits that prevent wrong answers

- Run `check` before every new device and after every structural `derive`.
- Read the sweep's `kind` and `okey` (the observed terminal) in params.json before quoting
  V_th/SS/BV/R_on - a quantity extracted from the wrong curve type is meaningless.
- Currents below `floor` (the resolution) are noise; the plots mark them.
- A breakdown sweep needs impact ionisation on, steps ≤ BV/40, and an end beyond ~1.1·BV;
  in 4H-SiC/GaN breakdown may show only as a solver stall (`BV_stall`).
- Don't change several things between two runs you compare.
- Keep files you make in a folder of their own; don't overwrite the user's files.
