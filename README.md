# SemiSim 3D — semiconductor device simulator (v0.3.1)

A 3-D drift-diffusion simulator for semiconductor devices with a desktop
interface: build a device from blocks of material and doping, solve it, and
look at its bands, fields, current flow (flowlines, particles animated in
the map and in 3-D)
and I-V curves, extract MOSFET on-resistance and capacitances - and compare
designs side by side, curves and a table of their parameters. A C core (OpenMP) does the numerics; the interface is
Python/Tk. 97 ready-made devices are included: diodes, BJTs (among them
comb-emitter power transistors, the lateral PNP of an LDO regulator, and
small sections that show the Kirk effect, emitter current crowding, the
Early effect, avalanche breakdown and snapback), MOSFETs, FinFETs, a CMOS inverter,
JFETs, GaN HEMTs, Si and SiC power devices, solar cells, LEDs and
photodiodes. New in 0.3.1: maps you can zoom with contour lines on all of them, the electric field on planes and each material's critical field, bands, field and current along a path you draw (straight or curved), a breakdown estimate from one solution; process implants (ion, energy, dose, a tilted beam in rotations shadowed by the gate, an anneal); strain from SiGe and stressed layers through an elastic solver (piezoresistive mobility, band shifts); hot carriers (the lucky-electron gate current and hot-carrier ageing); and six 65 nm planar CMOS templates built from their process, with a halo V_th roll-off grid. In 0.3.0: small-signal AC - the admittance matrix Y(f) at a
bias point, f_T and f_max of a transistor, C(f) and G(f), with traps that
answer at their own rates (admittance spectroscopy) - and high-frequency C-V
(an MOS capacitor's inversion layer no longer follows at 1 MHz); Fermi-Dirac
statistics for degenerate layers; and self-heating of the bias point (the
lattice heat equation on the device's mesh with heat-sink contacts: T_max,
R_th and the current at the heated temperature, with five templates from a
power MOSFET that heats to 384 K to an NPN in thermal runaway) - each a
switch, off by default, so earlier results do not move. Every template's
description now has the same parts (what it is, what Run and Sweep do,
where to look, the numbers to expect, what to try, its limits and sources),
and a run that does not converge is shown in red over the plots, with the
voltage it reached and what to try. In 0.2.10: the MOSFET double-pulse template runs in minutes
(snubbers, the real die's gate charge) and switching runs are judged as
switching. New in 0.2.9: circuit netlists - the device as a multi-port in
a SPICE-like circuit (R, L, C, sources, diodes, switches, controlled sources,
a DC motor; up to four device nodes solved together with the device in the
coupled Newton), with a double-pulse test, a PWM motor drive and MOSFET
switching times and gate charge as templates, and stabilized cycles for
circuits; band-to-band tunnelling (Zener breakdown: a 5.1 V Zener that meets
the 1N4733A data sheet, its temperature coefficient included); light
(AM1.5G or one wavelength, absorption of Si, GaAs and Ge: a solar cell's
J_sc, V_oc, fill factor and efficiency, a photodiode's responsivity and its
response to a light pulse); trap dynamics in transients (deep levels that
fill and empty at their own rates: DLTS, current collapse); sweeps driven by a
current, through a load line or along the curve itself (arc length), which
trace snapback; `tune` and `calibrate` in the agent toolkit
(parameters for a target, or fitted to a measured I-V); and a BJT design
grid that shows how a bipolar transistor's designs fight emitter crowding,
the Kirk effect, the Early effect and breakdown against speed. In 0.2.8: a coupled Newton solver with its own sparse
direct solver for 2-D devices - DC sweeps of the 2-D power templates run
5-25× faster than before and transients ~15× faster, with more accurate
results (the Gummel loop stays as an option and as the fallback); the sweep
parameters table docked under the I-V plots. In 0.2.7: transient (time-domain) simulation - a source
(sine, square, pulse, step, piecewise linear) drives one terminal through a
series R and L, and the device is solved in time: reverse recovery of a power
diode (I_RM, t_rr, Q_rr), switching, the frequency at which a PiN rectifier
stops rectifying because its stored charge cannot leave in time, and a
rectifier charging a smoothing capacitor run to its periodic state; an
agent toolkit (`semiagent.py`) that designs, checks, runs and judges devices
from the command line, with a physics check before every run. In 0.2.6: a
short-channel-effects grid (planar, FinFET and gate-all-around at three gate
lengths), comparison grids you build yourself (up to 6 × 6 devices side by
side as field maps, curves and a table), results files, a light theme and
adjustable plot colours. Since 0.2.5 it runs natively on Windows.

> **v0.3.1 is an early public version and still a test version.** Its results
> can be wrong - see [Status](#status).

![FinFET with a tapered, rounded fin on the triangular-prism mesh](docs/screenshots/finfet_structure.png)

**Short-channel effects** (Analysis → Short-channel effects, in Compare devices): planar, FinFET and gate-all-around n-FETs at
L = 100, 30 and 12 nm, gate off at V_D = 0.7 V. The drain's depletion region and field (white lines,
equipotentials) reach the source in the short planar device - electrons leak through its body - while the fin
and, at 12 nm, only the wire with the gate all around keep a gate-controlled barrier.

![Short-channel grid: planar, FinFET and GAA at three gate lengths](docs/screenshots/short_channel_grid.png)

**Compare devices** (Analysis → Compare devices): a grid you fill yourself - here the example that comes with
the program: Si VDMOS cells with three drift dopings and a superjunction MOSFET, blocking (top: the field at
breakdown, BV 156 / 86 / 44 / 762 V) and conducting (bottom: R_on,sp 70 / 2.9 / 0.76 / 17 mΩ·cm²). Another
example puts one p⁺n diode in Si, 4H-SiC and GaN (BV 53 / 931 / 1022 V at 1e16 cm⁻³).

![Comparison grid: VDMOS drift doping and a superjunction MOSFET, field maps at breakdown and in the on-state](docs/screenshots/compare_mosfet_doping.png)

**Transient** (Sweep page → Transient): a 600 V Si PiN rectifier on a ±100 V sine through 10 Ω at 1 kHz,
100 kHz and 1 MHz, with carrier lifetimes of 100 ns, 1 µs and 10 µs (Compare devices → Examples). While
it conducts, the diode fills with an electron-hole plasma; when the voltage reverses that charge has to
leave before the junction can block. Once the half period nears the lifetime it cannot leave in time and
the diode conducts backwards through much of the reverse half-wave - the rectification η drops to
0.78 / 0.27 / 0.09 at 1 MHz. Each cell is run until its cycles repeat (Stabilized cycles).

![Transient: PiN rectifier, frequency × lifetime - the current over the stabilized period of each cell](docs/screenshots/transient_rectifier_grid.png)

The reverse recovery of the same diode switched off from 10 A at −52 A/µs: I_RM −11.1 A, t_rr 615 ns,
Q_rr 3.44 µC (IEC 60747-2). The time slider puts any moment into the other tabs - here the plasma being
swept out of the n⁻ region.

![Transient tab: reverse recovery of a PiN diode, voltages, current, stored charge and the carriers along the device](docs/screenshots/transient_reverse_recovery.png)

Stabilized cycles: the same diode as a half-wave rectifier charging a 5 µF smoothing capacitor with a
200 Ω load. The run goes on until a cycle repeats the one before; the capacitor's slow charge-up is
extrapolated (▼) and verified, so it is stable after 15 cycles instead of 77 - V_load 79.0 V, ripple
0.92 V. The numbers and the maps come from the shaded stabilized cycle.

![Transient tab: stabilized cycles of a PiN half-wave rectifier with a smoothing capacitor, the load voltage with its extrapolations and the shaded stabilized cycle](docs/screenshots/transient_stabilized_cycles.png)

**Circuits** (Sweep page → Transient → circuit netlist): the device as a multi-port in a SPICE-like
circuit, solved together with it. A double-pulse test with the PiN as the freewheeling diode: the
first pulse builds the load current, the second turns the switch on into the conducting diode -
I_RM −42.7 A, t_rr 197 ns, Q_rr 4.3 µC.

![Circuit netlist: double-pulse test of a PiN diode - node voltages, the device's and the circuit's currents](docs/screenshots/circuit_double_pulse.png)

**Small-signal AC** (Sweep page → Small-signal AC): the NMOS template driven at its gate, the drain as
the output. The current gain |h21| and Mason's unilateral gain U fall through 1 at f_T = 28.4 GHz and
f_max = 110 GHz; next to them the capacitances Im Y/ω and the conductances Re Y against frequency.

![AC tab: NMOS from gate to drain - |h21| and U with f_T and f_max, the capacitances and the conductances against frequency](docs/screenshots/ac_nmos.png)

**Self-heating** (Solver page → Self-heating of the bias point; five templates under Devices →
Self-heating): the IRLZ44N-like power MOSFET cell on at V_GS = 10 V, V_DS = 1 V, its drain (the back of the
die) on a heat sink of 0.2 K·cm²/W. The heat equation on the device's mesh and the device solved again at
its temperature settle at 384 K, hottest at the top of the cell; the current is 31 % below the isothermal
solve, because the mobility falls as the device heats.

![Self-heating: lattice temperature of the IRLZ44N-like cell in the 3D Slicer, with the self-heating switch and the heat sink on the Solver page](docs/screenshots/selfheat_irlz44n.png)

**A run that fails shows in red**: the PN Diode with impact ionisation on, asked for −25 V. Past its 20.8 V
breakdown a fixed voltage has no steady state; the strip over the plots says which voltage was reached,
why, and offers `Trace breakdown`, a current-driven sweep through the knee. The status bar turns red and
the plots carry a `NOT converged` badge.

![A failed run: the red strip over the plots with the voltage reached and the Trace breakdown button, a NOT converged badge on the band diagram, the red status bar](docs/screenshots/failed_run.png)

**BJT design** (Analysis → BJT design): four effects that limit a bipolar transistor, each with a plain
design and two ways to fight it - emitter fingers and ballast against current crowding, a selectively
implanted collector against the Kirk effect, a light collector against the Early effect, a stepped
collector for breakdown against speed.

![BJT design grid: emitter crowding, Kirk effect, Early effect and breakdown vs speed, three designs each](docs/screenshots/bjt_design_grid.png)

| Electron flow in a 55 V VDMOS cell: the map, with equal-current flowlines | … and through the 3-D view |
|---|---|
| ![Animated electron flow in a 55 V VDMOS cell: particles move along equal-current flowlines from the channels through the JFET neck and fan out into the drift region](docs/screenshots/vdmos_flow_2d.gif) | ![Animated electron flow through the 3-D view of the same VDMOS cell: particles funnel through the JFET neck between the see-through p-bodies and spread down to the substrate](docs/screenshots/vdmos_flow_3d.gif) |

| | |
|---|---|
| ![Current flow in an n-JFET](docs/screenshots/jfet_current.png) | ![CMOS inverter transfer curve](docs/screenshots/cmos_transfer.png) |
| ![Electron density in a gate-all-around nanowire FET](docs/screenshots/gaa_slicer.png) | ![A diode with a metal particle, a void and a dislocation](docs/screenshots/defects_structure.png) |
| ![Comb (interdigitated) emitter of the MJ21193-like power PNP, top view](docs/screenshots/comb_bjt_structure.png) | ![Lateral PNP of an LDO regulator going into dropout: collector, base and substrate currents](docs/screenshots/ldo_dropout.png) |
| ![A/B compare: Gummel plots, gain and f_T of an NPN with a 1e16 and a 1e17 collector (Kirk effect)](docs/screenshots/kirk_ab_iv.png) | ![Emitter current crowding: current density map and the current under a 20 um emitter](docs/screenshots/crowding_current.png) |
| ![Current arrows through a FinFET with the device structure drawn see-through around them](docs/screenshots/current_structure.png) | ![Parameter table: V_th, SS and I_on/I_off of an NMOS at 300, 350 and 400 K with their differences](docs/screenshots/param_table.png) |
| ![Quasi-static capacitances C_iss, C_oss and C_rss of the 55 V VDMOS cell against the drain voltage](docs/screenshots/vdmos_cv.png) | ![The light theme (Options → Theme): band diagram of a p-n diode](docs/screenshots/light_theme.png) |

The screenshots are made by `tools/screenshots.py` (it drives the program
and grabs its window), so they show the current version.

## How it works

SemiSim 3D solves the drift-diffusion equations - Poisson's equation for the
potential and the continuity equations of electrons and holes - on a 3-D
mesh by the box method, with Scharfetter-Gummel fluxes along the mesh edges,
a coupled Newton method with the program's own sparse direct solver (nested
dissection, multifrontal LU) where it fits the mesh, a Gummel iteration
accelerated by Anderson mixing with multigrid-preconditioned Krylov solvers
elsewhere, and BDF time stepping for transients.
[docs/PHYSICS.md](docs/PHYSICS.md) goes through it step by step with the
equations and animations, and shows how `validate.py` checks each part.

| The current along a mesh edge (Scharfetter-Gummel) | A p-n junction from reverse to forward bias, solved by the core |
|---|---|
| ![The density between two mesh nodes for a growing potential drop: linear interpolation against the exponential Scharfetter-Gummel profile](docs/anim/sg_flux.gif) | ![A Si p-n junction from -2 V to +0.75 V: band diagram with the quasi-Fermi levels, carrier densities and the current, every frame a solve of the core](docs/anim/pn_bias.gif) |

## Install

**Windows (native, new in 0.2.5 - tried on few computers so far)**

1. Install Python 3.9+ (64-bit) from [python.org](https://www.python.org/downloads/windows/)
   with "Add python.exe to PATH" ticked.
2. Download `SemiSim3D-<version>-windows-x64.zip` from the
   [Releases](https://github.com/kotmariusz/Semiconductor_devices_simulator/releases)
   page (it contains a ready-made solver core, so no C compiler is needed) and
   unzip it.
3. Double-click `install.bat` (no administrator rights needed).
4. Start SemiSim 3D from the Start menu or the Desktop shortcut.

From a source checkout (`git clone`, or Code → Download ZIP) `install.bat`
builds the core itself and needs a C compiler first:
`winget install BrechtSanders.WinLibs.POSIX.UCRT` (then a new terminal).
Details and troubleshooting: [docs/MANUAL.md](docs/MANUAL.md#windows-native).

**Windows (WSL2) and Linux** - in an Ubuntu / WSL terminal:

```bash
sudo apt update && sudo apt install -y git
git clone https://github.com/kotmariusz/Semiconductor_devices_simulator.git
cd Semiconductor_devices_simulator
bash install.sh
```

**macOS** - first `xcode-select --install` and Python from
[python.org](https://www.python.org/downloads/macos/) (or Homebrew), then in
Terminal:

```bash
git clone https://github.com/kotmariusz/Semiconductor_devices_simulator.git
cd Semiconductor_devices_simulator
bash install.sh
```

`install.sh` installs what is missing, builds the solver and runs a short
self-test. Start the program with `semisim3d` (in a new terminal) or
`python3 main.py`; on macOS also by double-clicking `SemiSim3D.command`.
Update with `git pull`. Details: [docs/MANUAL.md](docs/MANUAL.md#install).

## First steps

1. Pick a device in the `Device ▾` menu.
2. `▶ Run` (F5) solves it - look at the Bands, Current and Field tabs.
3. `↔ Sweep` (F6) runs an I-V sweep; `■ Stop` (Esc) stops. Sweep page →
   `Transient` runs the device in time instead (a source through R and L on
   one terminal; try the `Transient: …` templates).
4. Change regions, contacts or defects in the editor and run again.
5. File → Save results keeps the solution and the sweeps; File → Open results
   shows them again later without solving.
6. Analysis → Compare devices: put devices (or variants of one) into a grid,
   ▶ Run missing, compare maps, curves and numbers; Examples ▾ has four ready
   ones (with the short-channel grid and the PiN rectifier against frequency).
7. Options → Theme (dark / light) and Options → Plot colours.
8. Analysis → Check the device's physics: depletion, punch-through, breakdown
   voltage, threshold, contacts and mesh, estimated before you run.

Without the window, or with an AI assistant: `python3 semiagent.py` makes
devices from a few numbers (`new pin --bv 600`), checks, runs and judges them
against theory, also in time (`transient "PiN reverse recovery" --assess`;
[docs/AGENT.md](docs/AGENT.md)).

F1 opens the help. F11 fills the screen (on WSL use it instead of the
maximise button). On a Mac, ⌘R runs and ⌘. stops.

## Status

- The physics is checked against textbook theory (`validate.py`, 439
  checks), not yet against measurements of real devices.
- 0.3.1's process models are first versions: the implant range table is
  approximate (~15-20 %; type a profile by its peak and depth for exact
  numbers), strain is elastic and plane-strain in a 2-D section, the
  hot-carrier gate current and ageing are the lucky-electron picture with
  a damage law whose K and n you should fit, and the solver's local-field
  avalanche model overrates impact ionisation in channels below ~100 nm
  (the hot-carrier window's energy-capped estimate is the better number
  there).
- Results can be wrong; self-heating is a lumped estimate (a heat map and
  one device temperature fed back, not a temperature that varies across
  the device in the electrical models), band-to-band
  tunnelling is a local model, light is absorbed in one pass (no
  reflections inside the device or light trapping), transients put the
  device into a circuit of at most four
  device nodes (one simulated device) and are fast for 1-D and 2-D devices,
  avalanche breakdown is a local-field model,
  f_T in sweeps and the default capacitances are quasi-static estimates
  (the small-signal AC analysis gives them at any frequency), and the SiC MOSFET
  channel model is checked against typical NO-annealed devices, not fitted
  to a process ([Limitations](docs/MANUAL.md#limitations)). Check anything important
  independently.
- `RW:` devices follow the class and ratings of real parts, not their dies.
- macOS support is new and lightly tested.
- IGBT forward blocking does not converge yet (the open-base case); the
  IGBT on-state and MOSFET blocking sweeps work.

Problems and ideas:
[Issues](https://github.com/kotmariusz/Semiconductor_devices_simulator/issues)
(attach the saved device and the output of `python3 semibuild.py --check`).

## Documentation

- [docs/MANUAL.md](docs/MANUAL.md) - user manual (also Help, F1)
- [docs/PHYSICS.md](docs/PHYSICS.md) - how it works: the equations, the numerics and the checks, with animations
- [docs/SOURCES.md](docs/SOURCES.md) - all sources: models, parameters, devices, tests, software
- [docs/AGENT.md](docs/AGENT.md) - the agent toolkit (`semiagent.py`) and the Claude agent and skill
- [CHANGELOG.md](CHANGELOG.md) - versions
- [CITATION.cff](CITATION.cff) - how to cite SemiSim 3D
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) - the licences of the runtime libraries in the Windows core and of the packages the program uses

## Licence

[MIT](LICENSE): free to use, copy, change and share for any purpose, as long
as the copyright and licence notice stay with it. No warranty.

Part numbers and company names in the device templates only identify the
parts the templates are modelled on; they belong to their owners, who are not
connected with this project. The ready-made Windows core in the release zip
contains runtime libraries of the MinGW-w64 compiler under their own
permissive licences: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## How it was made

Much of the code and documentation was written with the help of an AI
assistant (Claude, by Anthropic). The physics is checked by `validate.py`
against the theory listed in [docs/SOURCES.md](docs/SOURCES.md) - not against
measurements of real devices (see [Status](#status)).

## Citing

If you use SemiSim 3D in your work, please cite it: see [CITATION.cff](CITATION.cff)
or "Cite this repository" on the GitHub page.
