---
name: semisim-device-design
description: Design, simulate, check and debug semiconductor devices with SemiSim 3D (the kotmariusz/Semiconductor_devices_simulator repo, semiagent.py). Use when asked to create a device or template (diode, MOSFET, BJT, power device, Schottky, MOS capacitor...), check a device's physics before a run, run devices without the GUI, judge results against theory and real devices, find out why a device does not converge, build comparison grids, or simulate in time (reverse recovery, switching, a rectifier against frequency, sinusoidal or pulsed voltages).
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
   - `python3 semiagent.py templates --search "<words>"` - 65 tested templates (diodes,
     BJTs, MOSFETs, FinFET/GAA, CMOS, JFET, HEMTs, VDMOS/LDMOS/trench/superjunction/IGBT,
     SiC/GaN power, solar, LEDs, photodiodes, defects); `show "<name>"` explains one.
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
     `sweep.tgt|Vs|Ve|N|cap|flt|out`, `solver.T|avalanche|qc|lombardi|tunnel|tau0|...`,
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
| `qc` (MLDA quantum confinement) | EOT < ~3 nm or body ≥ 5e17: V_th, C_inv | thick oxides, power devices |
| `lombardi` (surface mobility) | every MOSFET channel (Si, 4H-SiC channel model) | no gate |
| `tunnel` (gate tunnelling) | EOT < ~2 nm, Fowler-Nordheim studies | thick oxides (zero leakage is fine) |
| `ionisation` (incomplete, 4H-SiC) | p-type SiC (Al ~few % ionised) | Si/GaN (no data; no effect) |
| `metal_te`, `metal_tunnel` | real metal contacts (Schottky, ohmic on n⁺) | ideal contacts wanted |
| `tau0` (background lifetime) | leakage below the resolution floor, floating regions | default material lifetimes |
| temperature `T` | 250-450 K is the fitted range | - |

The program models: drift-diffusion, Boltzmann statistics, SRH/Auger/radiative, band-gap
narrowing, Masetti/Caughey-Thomas mobility with velocity saturation, MLDA, Lombardi,
gate and metal-contact tunnelling, impact ionisation (local), incomplete ionisation (SiC),
traps/defects, doping profiles, GaN polarisation sheets, transients (one driven terminal:
source + series R, L, a load capacitor with its resistor, stabilized cycles; or a circuit
netlist with up to four device nodes: R, L, C, sources, diodes, switches, a DC motor). Not modelled: small-signal AC, band-to-band tunnelling (no Zener/GIDL), optical generation (cells and photodiodes are dark),
self-heating, Fermi-Dirac statistics, ballistic transport, field plates.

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
`P_name` and `Imean_L`/`ripple_L`, and `Erec`. Templates `Circuit: double-pulse test, PiN as
the DUT`, `Circuit: PWM motor drive, PiN freewheeling`. Limits: the coupled Newton must fit
(1-D, 2-D), at most four device nodes, no `--stabilize`. Ideal switches with fast ramps and a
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

## Habits that prevent wrong answers

- Run `check` before every new device and after every structural `derive`.
- Read the sweep's `kind` and `okey` (the observed terminal) in params.json before quoting
  V_th/SS/BV/R_on - a quantity extracted from the wrong curve type is meaningless.
- Currents below `floor` (the resolution) are noise; the plots mark them.
- A breakdown sweep needs impact ionisation on, steps ≤ BV/40, and an end beyond ~1.1·BV;
  in 4H-SiC/GaN breakdown may show only as a solver stall (`BV_stall`).
- Don't change several things between two runs you compare.
- Keep files you make in a folder of their own; don't overwrite the user's files.
