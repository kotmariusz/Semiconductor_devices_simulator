# SemiSim 3D 0.3.0 — user manual

The long form of the program's Help (F1). Short version: [README](../README.md);
the physics and the numerics, illustrated: [PHYSICS](PHYSICS.md); every
reference: [SOURCES](SOURCES.md).

**Status.** 0.3.0 is an early public version and it is still being tested. The
physics is checked against textbook theory (see Validation), not yet against
measurements of real devices; the effects under Limitations are not modelled.
Check important results independently. Free to use, copy, change and share
under the MIT License ([LICENSE](../LICENSE)); no warranty.

SemiSim 3D solves Poisson's equation and the electron and hole continuity
equations (drift-diffusion, box method, Scharfetter-Gummel fluxes) in 3-D. A
device is built from blocks of material and doping - boxes, or boxes cut to a
round or sloped outline - on one of two meshes: a graded rectangular grid
(refined at junctions, gates and interfaces, and on request adapted to the
solution), or triangular prisms (`semimesh.py`) that follow round and sloped
interfaces. The core (`semiconductor_3d.c`, OpenMP) returns bands, quasi-Fermi
levels, fields, currents, mobilities, recombination and trapped charge; the
interface (`main.py`, Python/Tk) builds the device, runs bias points and sweeps
and draws the results. The 91 templates range from textbook diodes to FinFETs,
a CMOS inverter, SiC/GaN power devices, comb-emitter power BJTs and parts
modelled on real components (device class only - not their real dies).

## Install

### Windows (native)

New in 0.2.5 and tried on few computers so far (WSL2, below, is the tried way).

1. Python 3.9 or newer, 64-bit, from
   [python.org](https://www.python.org/downloads/windows/) - in its installer
   tick "Add python.exe to PATH" and keep "tcl/tk and IDLE" ticked. Python
   from the Microsoft Store works too.
2. The program: from the GitHub Releases page the zip
   `SemiSim3D-<version>-windows-x64.zip`, which contains a ready-made solver
   core (`semiconductor_core.dll`), so no C compiler is needed. Unzip it
   anywhere you can write (spaces and Polish letters in the path are fine).
3. Double-click `install.bat`. It runs `install_win.py`: a private Python
   environment `.venv` with NumPy and Matplotlib, the core (kept from the
   zip, or built), a self-test of a few seconds, the launchers `SemiSim3D.bat`
   and `SemiSim3D (console).bat` in the folder, and shortcuts in the Start
   menu and on the Desktop. No administrator rights. Options (from a
   terminal): `py install_win.py --no-shortcuts`, `--portable`. Started with
   another Python (Spyder's or Anaconda's, from its console), `install_win.py`
   works too, but `.venv` then depends on that Python and an update of it can
   break SemiSim 3D. Run later with a different Python, it makes `.venv` anew
   from that one.
4. Start: Start menu → SemiSim 3D.

From a source checkout (git clone, or Code → Download ZIP on GitHub) there is
no ready-made core: `install.bat` builds it, which needs a MinGW-w64 C
compiler first - `winget install BrechtSanders.WinLibs.POSIX.UCRT` (then open
a new terminal), or MSYS2's `mingw-w64-ucrt-x86_64-gcc` (found in
`C:\msys64\ucrt64\bin` without a PATH change). `py semibuild.py --check` shows
which compilers were found and why one was not used (an MSYS/Cygwin gcc, a
32-bit one or MSVC's clang cannot build the core). A core for Windows can also
be built from Linux or WSL: `python3 semibuild.py --cross
x86_64-w64-mingw32-gcc-posix -o dist/semiconductor_core.dll` (Ubuntu: `sudo apt
install gcc-mingw-w64-x86-64-posix`); copy it and its `.core_build.json` next
to `main.py`.

Troubleshooting:

* "Windows protected your PC" when starting `install.bat` from a downloaded
  zip: More info → Run anyway (the files are not signed).
* The first start after an update can take a few seconds longer while the
  antivirus checks the new core.
* If the window does not open, start `SemiSim3D (console).bat` to see the
  message; without a console SemiSim writes its messages to
  `%LOCALAPPDATA%\SemiSim3D\semisim.log`.
* "the core ... is in use": close the other SemiSim 3D windows (a running
  core cannot be replaced) and start again.
* "SEMISIM_SO points to a solver core of another version": the variable
  `SEMISIM_SO` (a core to load instead of the built one, for testing) is still
  set; remove it.
* Remove it: delete the folder and the two `SemiSim 3D` shortcuts; settings
  are in `%USERPROFILE%\.semisim3d.json`.
* Threads: `py tests\bench_threads.py` times a sweep with 1, 2, 4, …
  threads (a few minutes); please send its table if "all" is clearly slower
  than the best.

### Windows (WSL2) and Linux

In a terminal:

```bash
git clone https://github.com/kotmariusz/Semiconductor_devices_simulator.git
cd Semiconductor_devices_simulator
bash install.sh
```

macOS: first `xcode-select --install` (the compiler) and Python from
[python.org](https://www.python.org/downloads/macos/) or Homebrew, then the
same three commands in Terminal.

`install.sh` installs what is missing (Python 3.8+ with Tk 8.6+, NumPy,
Matplotlib, a C compiler - on Linux from the distribution, with sudo; on macOS
in a virtual environment `.venv`, plus Homebrew's `libomp` for multi-core
solving), builds the solver core (`semibuild.py`), runs a short self-test and
adds the command `semisim3d` - on Linux also a menu entry (on WSL2 in the
Windows Start menu), on macOS `SemiSim3D.command` to double-click. Options:
`PYTHON=/path/to/python3`, `SEMISIM_VENV=1` (Linux: pip instead of system
packages), `NO_OPENMP=1` (macOS: no libomp).

Start: `semisim3d`, or `python3 main.py` in the folder. Update: `git pull` -
the core rebuilds itself on the next start.

By hand: `python3 -m pip install -r requirements.txt`, `python3 semibuild.py`
(`--portable` for any CPU of this kind, `--check` to see the compiler and
OpenMP in use), `python3 main.py`.

Notes: on Windows use the native install (above) or WSL2. macOS's own
`/usr/bin/python3` (Tk 8.5) does not work; Tk 9 needs Matplotlib 3.10+. Without
OpenMP the core runs on one core. The solver uses all cores (on Apple silicon
the performance cores); Solver page → CPU threads. A core built for one CPU
should not be copied to another computer (`main.py` rebuilds it when needed).

## Using the GUI

The window adapts to the screen: 1280×720 and larger work, and the layout is
remembered between sessions (in `~/.semisim3d.json`). F11 (View → Fill the
screen / restore) makes the window as large as the screen and back; View →
Reset window size brings back the default.

**WSL2 (WSLg) and maximised windows.** WSLg sends the mouse clicks of a
maximised Linux window to the wrong place: after the maximise button the
buttons stop responding, while a drag on a plot still turns the 3-D view.
A normal window as large as the screen does not have the problem, so on WSL
SemiSim turns a maximise (the button, a double click on the title bar,
Win+↑) into F11: the window is un-maximised and given the same rectangle.
View → `WSL: turn maximise into fill screen` switches this off.

```
┌ File  Devices  Run  View  Help ──────────────────────────────────────────────┐
│ ☰  Device [CMOS Inverter ▾]  ▶ Run  ↔ Sweep  ■ Stop  [████░░] point 7/26…   ? │
├──────────── editor (drawer) ───────┬── plots ─────────────────────────────────┤
│ Device│Regions│Contacts│Defects│   │ Structure│3D Slicer│Bands│Current│I-V│… │
│ Solver│Sweep                       │                                          │
│  (every page scrolls both ways;    │   (matplotlib toolbar under every plot)  │
│   wheel / Shift+wheel)             │                                          │
└────────────────────────────────────┴──────────────────────────────────────────┘
```

**Toolbar**

* `☰` (Ctrl+E; ⌘E on a Mac) hides the editor so the plots get the whole window. Drag the
  divider to resize the editor.
* `Device ▾` opens the template library by category. Help → Template library
  shows the full description of each device.
* `▶ Run` (F5) solves at the contact voltages. `↔ Sweep` (F6) runs the sweep.
  `■ Stop` (Esc) stops within one Gummel iteration and keeps the last
  converged bias point.
* A run that fails is hard to miss: the status bar turns red and a red strip
  above the plots says which voltage was asked for, which was reached (the
  last solved state - what every tab then shows), the likely reason and
  what to try; the solution plots carry a red `NOT converged` badge. With
  impact ionisation on, a contact that stops short is most likely in
  avalanche breakdown, where a fixed voltage has no steady state: the
  strip's `Trace breakdown` button runs a current-driven sweep through it.
  A sweep whose last points failed, a transient that stopped early and a
  stopped run show the strip in amber or red too; ✕ closes it.

  ![A failed run: the PN Diode asked for −25 V with impact ionisation on - the red strip, the NOT converged badge, the red status bar](screenshots/failed_run.png)
* The progress bar tracks the bias ramp or the sweep points. Beside it are
  the continuation step, the Gummel iteration and the residual.

**Editor pages**

* `Device`: the template description, domain, base mesh, the mesh type
  (`Rectangular` or `Triangular (prisms)`, with the prism axis), adaptive
  mesh refinement and the final mesh statistics.
* `Regions`: the regions table and, below it, the doping profiles
  (implants and diffusions: Gaussian or erfc through a mask window on a
  face, with lateral spread under the mask edges) that are added to the
  regions' doping; the mesh refines at the junctions they make.
* `Regions` and `Contacts`: scrollable tables. Select a row to edit it. A
  contact can be made of a metal (`Metal`; see below).
* `Defects`: the defect table, the defect form (library preset, shape, size,
  density, levels) and random scatter (see Defects).
* `Solver`: temperature, physical models (band-gap narrowing, τ(N), velocity
  saturation, quantum confinement, Lombardi surface mobility, gate
  tunnelling, metal-contact thermionic emission and barrier tunnelling,
  impact ionisation, band-to-band tunnelling, incomplete ionisation of 4H-SiC
  dopants), the light (see Light), the background SRH lifetime, the 4H-SiC c-axis
  (mobility anisotropy; y = the wafer normal), iteration limits,
  tolerances and CPU threads. Each template sets the model switches it was
  designed with.
* `Sweep`: the swept terminal, range and points, a floating terminal and the
  plotted current.

**Plot tabs**

* Structure (3-D view plus an XY/YZ/XZ cross-section with the real mesh -
  grid lines, or the triangles of a prism mesh; outlines drawn as they are;
  defects filled where the plane cuts them and dotted otherwise; hover to
  read the region and defect under the cursor), 3-D Slicer, Bands, Current,
  I-V, and Field & Mobility.
* `Results`: every terminal's applied and solved voltage, current, current
  density and resolution, the parameters extracted from the last sweep, and a
  run log.
* `Current`: the number boxes next to `2-D arrows` and `3-D arrows` set how
  many current arrows are drawn - in the in-plane map the arrows across it
  (4-120, the rows follow the map's shape), in the 3-D field the arrows along
  x (2-40; depth y gets 3/4 and z 5/8 of them, never more than the mesh
  lines along an axis, at most 4000 arrows). The current is interpolated
  between the mesh nodes, so the count is not limited by the mesh; denser
  arrows are drawn shorter and thinner. Arrow length is log-scaled, so weak
  and strong currents both show.
* `Current` → `Show`: `current J` (the total, conventional current),
  `electron flow` (where the electrons go, −J_n: in an n-channel MOSFET from
  the source through the channel to the drain) or `hole flow` (J_p). The line
  cut, map, arrows, flowlines and particles all follow it.
* `Current` → `Hide below`: no arrows, flowlines or particles where the
  current density is below this fraction of its maximum (in the map's plane;
  in the device for the 3-D arrows), so leakage paths disappear and the main
  path stands out. `log |J|` colours the map on a log scale.
* `Current` → `Flowlines`: lines that each carry the same share of the
  in-plane current - contours of the stream function, built from the
  finite-volume face currents of the solution, so they are exact in a 2-D
  device (the current between two lines equals the drain current divided by
  their number to the solver's round-off). They crowd in a channel or a
  JFET neck and fan out where the current spreads. In a VDMOS cell the
  electrons leave the two channels, squeeze through the JFET region between
  the p-bodies and spread at about 45° into the drift region - a reversed
  funnel. When current leaves the plane (3-D devices) evenly spaced
  streamlines are drawn instead, and the note in the corner says so.
* `Current` → `▶ Animate`: particles flow along the current in the in-plane
  map and, with `3-D` ticked, through the 3-D view along the current of the
  whole device (drag to turn the view while it runs; untick `3-D arrows` to
  see the particles alone). They start where the current is (probability
  ∝ |J|); their speed grows with log |J|, so the fast channel and the slow
  spreading region both show. `Particles` sets their number, `Speed` the
  pace, `Hide below` keeps them out of the leakage. `GIF…` saves the
  animation - the map and the 3-D view as it is turned - as an animated GIF.

  ![VDMOS electron flow in the map: flowlines and particles](screenshots/vdmos_flow_2d.gif)
  ![VDMOS electron flow through the 3-D view](screenshots/vdmos_flow_3d.gif)
* `Current` → `Map` puts the device structure under the arrows of the
  in-plane map: `|J|` (the current density, as before), `structure` (the
  region colours) or `|J| + structure` (both, the structure see-through on
  top). `Structure in 3-D` draws the regions and contacts around the 3-D
  arrows; the defects of the solved device are drawn there too (markers,
  lines and planes, counted in the title; `Layers…` → `Defects` hides them).
  The `Opacity` slider next to them sets how see-through that
  structure is; parts hidden in `Layers…` stay hidden there, and a part given
  its own opacity in `Layers…` keeps it.
* `Panels ▾` (every plot tab) hides and shows the tab's panels; the panels
  left share the room. `Layers…` (Structure and Current tabs) hides parts of
  the 3-D view and sets the opacity of each part
  (see [BJT effects, breakdown and comparing designs](#bjt-effects-breakdown-and-comparing-designs)).
* `Current` → `Contact` adds the panel `Current under a contact`; the I-V tab
  has `Pin sweep`, `Pins…`, `A/B compare…` and `Table…` (the parameters of
  the last and the pinned sweeps side by side), and a BJT panel (gain and f_T
  against I_C) for Gummel sweeps.
* Region labels sit where they fit and never cover each other, the line cuts
  mark the regions they cross in a strip above the curves, and the semi-log
  I-V panel spans the currents that matter (a curve far below them is listed
  as "below the axis" instead of squeezing the plot).

**Settings and shortcuts**

* Text size: View → Text size, or Ctrl + / Ctrl − / Ctrl 0 (⌘ on a Mac). Plot
  labels scale too.
* Keys: F1 help, F5 run, F6 sweep, Esc stop, F11 fill the screen, Ctrl+E
  editor, Ctrl+O / Ctrl+S open / save the device, Ctrl+Q quit. On a Mac the
  Ctrl shortcuts use ⌘, and since F5 needs the fn key there, ⌘R runs and ⌘.
  stops.
* Help (F1) is a scrollable manual with a topic list and search.
* File → Save/Open device stores the whole editor state as JSON (defects and
  the adaptive mesh lines included). Export solution/sweep CSV and the
  visible plot (PNG/PDF/SVG) are also in the File menu.
* Analysis → `Capacitances at this bias…` and `On-resistance by region…`
  work on the present solution (see [MOSFET: R_DS(on),
  capacitances](#mosfet-r_dson-capacitances)); `Short-channel effects…`, `BJT design…` and
  `Compare devices…` open the grids (see below).
* Options → `Theme` (dark / light) and `Plot colours…` (see [Themes and plot
  colours](#themes-and-plot-colours)).

**Gate stacks.** A gate on a semiconductor face takes an optional layer
stack in the Contacts page, semiconductor side first, in nm:
`SiO2 0.5, HfO2 2.5`. The gate capacitance then uses the stack's EOT, and
gate tunnelling sees every layer. A box gate (a metal electrode inside
meshed insulator regions) needs no stack.

**Nets.** Contacts with the same `Net` name are wired together outside the
simulated cell: the NMOS and PMOS gates of an inverter, the three sides of a
FinFET gate, a source tied to the substrate. A net carries one voltage, is
swept as one terminal, and its currents are summed in the plots.

**Floating terminal (I = 0).** In the Sweep page any contact or net can be
floating: at every point its voltage is solved so that its total current is
zero (a bracketed secant on the continued solution). This turns a sweep into
a transfer curve (the inverter's unloaded output). With `Adaptive
refinement`, steep parts of the curve get extra points automatically.

**Extracted parameters** (I-V and Results tabs): diode ideality and J₀ (a
straight line through the steepest-ideal part of ln J spanning two decades,
with kT/q at the sweep's temperature); for gate sweeps SS (the steepest
decade above the resolution floor), V_th (at |V_DS| ≤ 0.1 V the tangent at
maximum g_m minus V_DS/2, in saturation the √I_D extrapolation - Ortiz-Conde
et al. 2002 - plus constant current 100 nA·W/L where the template gives
W/L) and I_on/I_off; for gate-current
sweeps the peak J_G and J_G at ±0.5 and ±1 V; for transfer curves V_M, the
maximum gain, V_OH/V_OL, V_IL/V_IH, the noise margins and the peak supply
current; for output curves the Early voltage; for Gummel plots of a BJT the
current gain and f_T,max (f_T = ΔI_C / 2πΔQ between neighbouring points, at
their logarithmic-mean I_C); the avalanche breakdown voltage when impact
ionisation is on (a heuristic current knee otherwise). Pinned sweeps get the
same list.

**Open terminal.** A floating terminal whose own swept terminal is the one
observed (`Plot current of` = the swept terminal) is drawn as an I-V curve,
not a transfer curve, with the open terminal's voltage on the semi-log
panel's right axis: the open base of a BV_CEO measurement.

## Contact metals

Contacts page → `Metal`: Al, Ti, Ag, Cr, W, Mo, Cu, Au, Pd, Ni, Pt, TiN, TaN,
TiSi2, CoSi2, NiSi, PtSi, ErSi2, n⁺/p⁺ poly-Si, or `(ideal / custom φm)`.
The line under the field shows the barrier the metal forms on the
semiconductor under the contact and its source:

* **measured** barrier heights on n-type Si, GaAs, 4H-SiC and GaN (Sze & Ng;
  the SiC/GaN contact literature), e.g. Al/n-Si 0.72 eV, Ti/n-Si 0.50,
  PtSi/n-Si 0.84, Ni/4H-SiC 1.5 eV;
* the **Cowley-Sze pinning model** for any other pair:
  φBn = S(φm − χ) + (1 − S)φpin (Si S = 0.27, φpin 0.80 eV; GaAs strongly
  pinned, S ≈ 0.07; SiC and GaN S ≈ 0.4).

The hole barrier is Eg − φBn. On a semiconductor face both `Ohmic` and
`Schottky` contacts with a metal become physical metal contacts (Solver page,
two switches, on by default):

* **Thermionic emission** with the Richardson velocity v = A**T²/(qN_c,v)
  against the density in equilibrium with the metal, over a barrier lowered
  by the **image force** - flat up to x_m = Δφ/2F, −q/16πεx beyond - which is
  part of the band the carriers drift and diffuse in, screened by the free
  carriers (Debye length). Together this is Crowell-Sze
  thermionic-emission-diffusion; reverse currents keep rising with voltage as
  on real diodes.
* **Tunnelling through the barrier** (field and thermionic-field emission):
  Tsu-Esaki current with WKB transmission through the band along the contact
  normal, injected where the carriers leave the barrier. It makes a metal on
  heavily doped silicon ohmic: ρc ≈ 1e-7…1e-6 Ω·cm² on 1e20 cm⁻³.

A `Gate` with a metal takes the metal's work function. A Box contact keeps
an ideal ohmic contact (Ohmic) or the fixed barrier (Schottky). Real barriers
vary by ±0.1 eV with surface preparation: type φm to override.

## Defects

The `Defects` page puts defects into any device. A defect is a physical
effect from the library (literature values, every number editable) placed in
a shape.

**What a defect does**

* **Deep levels (traps):** SRH recombination through the level (any energy,
  its own capture cross sections, thermal velocities from the effective
  masses) and the charge it holds: an acceptor is negative when it holds an
  electron, a donor positive when empty. The occupancy follows the local
  electron and hole densities (steady state) and enters Poisson's equation -
  traps compensate doping, deplete regions and shift thresholds. A neutral
  level only recombines.
* **Interface traps, D_it** (cm⁻²eV⁻¹): a constant density across the gap at
  the semiconductor/insulator interfaces inside the shape and under face
  gates, as 24 levels (acceptor-like above midgap, donor-like below).
* **Fixed charge:** at interfaces (q/cm², oxide charge) or in a volume.
* **Inclusions:** the shape becomes another material - a void (ε = 1), SiO2
  (oxide precipitate) or a metal particle (ε → ∞, a floating equipotential) -
  with interface states on its surface. A metal particle's states pin the
  Fermi level at its Schottky barrier on that semiconductor: it depletes its
  surroundings like a floating Schottky contact and recombines like one.
* **Extended defects:** dislocations (states per cm of line), stacking
  faults and grain boundaries (states per cm², or a D_it band).
* **Radiation damage:** neutron fluence (the three-level Perugia model for
  p-type FZ Si, level densities η·Φ) and total ionizing dose (oxide charge +
  D_it).

**Library (26 presets)**

| Category | Presets |
|---|---|
| Voids & inclusions | void, oxide precipitate (SiO2), metal/silicide particle (any metal), Cu3Si precipitate, COP (crystal-originated void), micropipe (4H-SiC) |
| Point defects & contamination | custom deep trap, interstitial iron Fe_i (Ev + 0.38 eV), FeB pair (Ec − 0.23), gold (Ec − 0.55 / Ev + 0.35), platinum (Ec − 0.23 / Ev + 0.32) |
| Radiation damage | neutron fluence (Perugia), ionizing dose |
| Interfaces | Si/SiO2 D_it, 4H-SiC/SiO2 (D_it + near-interface acceptor traps), oxide fixed charge, volume charge |
| Extended defects | dislocation (Si), threading dislocation (GaN), stacking fault (4H-SiC), grain boundary (poly-Si) |
| SiC · GaN · GaAs | Z1/2, EH6/7 (SiC lifetime killers), C_N and Fe_Ga (semi-insulating GaN buffers), EL2 (GaAs) |

The description under the selection gives each value and its source.
Measured capture cross sections scatter by up to 10× (more for Pt): treat
them as starting points.

**Placement.** Shapes: sphere (diameter), box (dx, dy, dz), cylinder
(diameter, length along its axis, 0 = through the device), slab (thickness
along its normal axis, widths, 0 = across), everywhere (the whole host
material). `Host` limits a defect to one semiconductor. Manual: fill the form
and `+ Add`. Random: `Random scatter` places copies of the form's defect at
random centres in a box - a number, or a density (per cm³ of the box; per cm²
for lines through the device, e.g. a threading-dislocation density) - with a
seed (same seed, same layout) and a size spread; the copies form a group that
`Remove group` deletes at once.

**Exactness on any mesh.** The number of states is exact whatever the mesh:
deep levels in a shape smaller than the cells are spread over the nearest
nodes, a dislocation over the nearest row, and interface states carry the
true surface area of the shape (the cell faces around a meshed sphere add up
to ~1.5× its area). An inclusion replaces whole control volumes, so the
graded mesh is made denser through the first 40 inclusions, lines and planes
(boxes get exact faces); one smaller than the cells around it acts through
its surface states only, and the Defects page says so after a run.

**Background lifetime.** Solver page → `Background SRH τ0`: the lifetime of
the built-in midgap recombination (empty = material default, Si 10 µs; `1e-3`
= float-zone silicon; `none` = only the defects recombine).

**Seeing them.** The Structure tab draws every defect; solution maps outline
the ones the plane cuts (with `Regions` on); 3D Slicer quantities `trap
density` and `trapped charge`.

## Adaptive mesh refinement

Device page → `Refine the mesh to the solution on ▶ Run` (rectangular mesh).
After the solve, every node is checked along each axis: how far the
electrostatic potential, the band edges the carriers move in (with
band-gap narrowing and the quantum-confinement potential) and the
quasi-Fermi potentials of the carriers that matter there bend away from the
straight line through the two neighbours, in kT/q. Where that exceeds the
threshold (default 1 kT/q) the mesh does not resolve the solution - an
unresolved depletion edge, an inversion layer, current crowding - and the
interval is split into √(deviation/threshold) parts. The device is solved
again from the old solution interpolated onto the new mesh (from equilibrium
if that fails to converge), for up to `Passes` rounds or until the node
budget (`Max nodes ×` the unrefined count) is used; the largest deviations
are refined first. Uniform fields and resistors need no refinement and get
none. The added lines stay for sweeps and later runs until `Clear
refinement` or another template, and are saved with the device.

How it does (validate.py section 16, and a survey of the templates at their
default bias against meshes 2.5× finer in x and y):

| Device | Default mesh | After refinement (3 passes, ≤ 2× nodes) |
|---|---|---|
| p⁺/n diode on a coarse uniform mesh (15 nodes / 10 µm), I(0.5 V) | +3.0 % | +0.04 % (36 lines) |
| the same at 0.7 V | +3.6 % | +0.11 % |
| n-JFET template, drain current | +7.6 % | +0.9 % |
| NMOS template, linear region (V_G 1.5 V, V_D 50 mV) | +0.37 % | −0.06 % |
| PN Diode (+0.15 %) and Schottky (+0.5 %) templates | resolved | no lines added |
| PIN diode at 0.8 V (high injection) | −2.1 % | not flagged: no lines added |

It is not a cure-all: the subthreshold current of a short MOSFET with
quantum confinement depends on where the MLDA potential ends at the gate edge
(a model discontinuity no mesh resolves), and a few templates moved by a
similar small amount in the other direction (BJT −0.8 → +1.6 %). Compare
with a uniformly finer mesh when it matters.

## BJT effects, breakdown and comparing designs

**Impact ionisation (avalanche breakdown).** Solver page → `Impact
ionisation (avalanche breakdown)`. Carriers accelerated by a high field
create electron-hole pairs at G = (α_n|J_n| + α_p|J_p|)/q, with the
Chynoweth law α = γ a exp(−(γ b/F)^m), F the field along each carrier's
current and γ = tanh(ħω/2kT₀)/tanh(ħω/2kT) the optical-phonon temperature
factor (ħω = 63 meV, T₀ = 300 K), so breakdown voltages rise with
temperature. Coefficients: Si van Overstraeten - de Man (holes in two field
ranges split at 4e5 V/cm), GaAs Bulman et al., 4H-SiC Hatakeyama et al.
(along the c axis), GaN Ji et al.; Ge, InP and the alloys have none. The
generation is a source in both continuity equations, updated every Gummel
iteration, and enters the balance of floating regions. The 3D Slicer
quantity `log10 G avalanche` shows where the pairs are made.

Close to breakdown the multiplication grows without bound (~10-50) and the
Gummel iteration, which solves the equations one after the other, stops
converging. The I-V tab reports BV where 1/I, extrapolated from the last
converged points, reaches zero (1/I falls to zero at breakdown, for a
junction and for an open-base transistor alike) - or, with `BV knee` > 0,
where the current density reaches that value. Past breakdown the current is
held back only by the series resistance and the space charge of the
avalanche carriers; the solver may converge again on that high-current
branch (a jump in the curve). With impact ionisation on, a sweep ends after
two failed points in a row. Checked in validate.py section 17.

**Current drive, load lines and arc length (snapback).** Sweep page →
`Drive` (device files `sweep.drive`, `I0`, `I1`, `R`). `current`: a
current source on the swept terminal; its voltage becomes one more unknown
of the coupled Newton (the circuit equation G V + I = S with G = 0). The
terminal first follows its voltage, from `Start`, until its current reaches
`I start`; then the current steps to `I end` (log steps). `load line`: a
source from Start to End behind `Load R` (V + R I = V_source). `arc length`:
the curve itself, from Start towards End until the current reaches `I end`,
by pseudo-arc-length continuation (Keller 1977) - each point predicted along
the curve's tangent and corrected on the line through it perpendicular to
the tangent (in V over a tenth of the window against asinh(I/I₀), I₀ a
thousand current floors), which is a load line, or a voltage step where the
curve is flat; it goes through folds in voltage and in current alike.
Currents and R are per simulated cell. A current sweep goes through snapback,
where the voltage falls while the current rises - avalanche carriers turning
on a bipolar path, a thyristor's breakover - which a voltage sweep jumps over
or cannot converge on; the I-V tab reports the trigger point (V_t1, I_t1)
and the holding point (V_h, I_h). In these solves the avalanche
generation's derivatives with respect to the fields and currents are in the
Newton Jacobian (without them it is a lagged source, the current does not
see the voltage through it, and a current-driven point at breakdown cannot
be found); voltage sweeps keep it lagged. The template `Snapback: NPN, base
shorted to emitter (current drive)` (the BV_CES transistor above) triggers
at 34.3 V (0.23 µA per cell), the voltage sweep's breakdown, and holds at
31.9 V (5.9 µA): with the base contact 0.5 µm from the emitter the base
resistance is low and the snapback shallow. Checked in validate.py section
37.

**Band-to-band tunnelling (Zener breakdown).** Solver page → `Band-to-band
tunnelling`. In a field above ~0.7 MV/cm (silicon) an electron tunnels from
the valence band straight into the conduction band: Zener breakdown of
heavily doped junctions, the gate-induced drain leakage (GIDL) of MOSFETs,
the on-current of tunnel FETs. Local model of Hurkx, Klaassen and Knuvers
(1992): G = A (F/1 V/cm)^P exp(−B/F) D with the field F at the node; silicon
A = 4e14 cm⁻³s⁻¹, B = 1.9e7 V/cm × (E_g(T)/E_g(300 K))^1.5, P = 2.5; the other
semiconductors scale B with their gap as E_g^1.5 (an estimate) and use P = 2
for a direct gap. D is the occupation of the path's two ends: the electron
leaves the valence band at x − l/2 and arrives in the conduction band at
x + l/2 (l = E_g/qF along the field) at the energy of the node's mid-gap, each
band filled to its own quasi-Fermi level at that end. With flat quasi-Fermi
levels this is Hurkx's (n_i² − np)/((n+n_i)(p+n_i)) - nothing in equilibrium,
generation only where the mid-gap lies between the two quasi-Fermi levels.
At a large reverse current the drifting carriers raise np far above n_i² at
the node, where Hurkx's factor would turn into a recombination and stop the
current near q n_i v_sat (~0.03 A/cm²); at the path's ends the bands are still
empty and full, and D stays at 1. Generation only (negative D, an Esaki
diode's forward tunnel current, is cut to zero); it shares the generation
map with avalanche. The gap shrinks with temperature, so a Zener voltage
falls as the device warms while an avalanche voltage rises: the template `RW:
Si Zener 5.1V (1N4733A)` (p+ 1e20 / n 1.6e18, 0.25 mm², both models on)
gives 5.12 V at 49 mA, +0.022 %/K, Z_ZT 4.7 Ω and Z_ZK 370 Ω against the data
sheet's 5.1 V ± 5 %, −0.01…+0.04 %/K, ≤ 7 Ω and ≤ 550 Ω - a 5 V Zener is where
the two temperature coefficients nearly cancel. Checked in validate.py
section 33.

**Light.** Solver page → `Light`: AM1.5G (ASTM G173-03 global tilt, 1000 W/m²
per sun) or monochromatic light (wavelength, W/m²) entering through one face
of the domain (`y-` = the top), with a front reflectance; contacts on that
face shade what lies under them (switch it off for a transparent electrode).
Every photon the semiconductor absorbs (Beer-Lambert along the light, no
reflections inside, no interference or light trapping) makes one
electron-hole pair; insulators are transparent, a metal inclusion is
opaque. Absorption of Si (Green 2008), GaAs (Aspnes et al. 1986; Papatryfonos
et al. 2021 at the band edge) and Ge (Nunley et al. 2016), via the
refractiveindex.info database; other materials stay dark. On the box mesh
the photons absorbed in each node's control volume are counted exactly. A
sweep under light gives the photocurrent and, for a solar cell, J_sc (per
area of the lit face, the shaded part included), V_oc, the maximum power
point, the fill factor and the efficiency (I-V tab); `Light pulse` on the
Transient page switches the light during a run (a photodiode's response:
the photocurrent's rise and fall times and the share of the pairs made that
the contacts collected); the 3D Slicer shows `log10 G light`. The
solar-cell and photodiode templates have it on. Checked in validate.py
section 34.

**Trap dynamics.** Solver page → `Trap dynamics in transients` (off by
default; device files `solver.trapdyn`). In a transient every deep level of
the Defects page - interface traps included - fills and empties at its own
pace, df/dt = c_n n (1 − f) − e_n f − c_p p f + e_p (1 − f), with c = σ v_th
and the emission rates of detailed balance, e_n = σ_n v_th N_c exp(−(E_c −
E_T)/kT): an electron trap 0.4 eV below E_c (σ = 1e-15 cm²) in silicon
empties in 8 µs at 300 K. Off, and in every steady state, the occupancy
follows the local n and p at once (the steady state), as before. The
occupancy is integrated with the transient's own BDF formula; per node it is
a closed form of that node's n and p, so it enters Poisson's equation (the
trapped charge) and the continuity equations (the capture rates U_n, U_p,
equal to the SRH rate in a steady state) without new unknowns, in the
coupled Newton and the Gummel loop alike, and the step control watches it
(relative to the smaller of f and 1 − f, so an emptying level keeps its time
constant). Uses: DLTS emission transients, slow recovery after a stress
(current collapse, dynamic R_on), threshold drift while switching,
hysteresis. The agent's check lists each level's emission time and notes a
level slower than the transient when the switch is off. Checked in
validate.py section 36: after a filling pulse the trap in the middle of a
p+/n diode's depletion layer empties at e_n + e_p within 0.2 % at 280, 300
and 320 K; their Arrhenius plot returns E_a = 0.400 eV and σ_n within 0.2 %
(Lang 1974; the classic ln(e/T²) plot gives 0.402 eV, as silicon's N_c v_th
goes as T^2.08); the reverse current's tail decays at e_n within 0.5 %; the
occupancy ends at the steady state (3e-10); the Gummel loop agrees to 1e-4.

**Gain and f_T (BJT panel).** Every sweep point stores the electron and hole
charge in the device. For a Gummel sweep - the base swept, the collector
observed, V_CE held - the I-V tab's third panel draws β = I_C/I_B and the
quasi-static f_T = g_m / (2π C_in) against I_C, with g_m = dI_C/dV_BE and
C_in = dQ/dV_BE (Q: the charge of the base's majority carrier, holes for an
NPN): the charge-control estimate of where |h21| falls to 1. It contains the
emitter and collector depletion charges and the stored minority charge -
including the charge in the collector once the base pushes into it at high
current (the Kirk effect), which is what makes f_T fall past its peak. It
leaves out the non-quasi-static phase delay and every parasitic outside the
simulated cell (pads, interconnect, base resistance beyond the cell).

**Early voltage.** For output curves (collector or drain swept and observed,
three or more terminals) the flat part of the curve - after the saturation
knee, before any breakdown upturn - is fitted with a straight line: V_A =
I/g_o − V, where the dotted line meets I = 0 at −V_A (for a MOSFET, 1/λ).

**Current crowding.** Current tab → `Contact`: the panel `Current under a
contact` shows the current density through the chosen contact or net, node
by node - a profile across it in 2-D sections, a map over it in 3-D devices -
with the ratios J max/mean and centre/edge. Face contacts only.

**Comparing designs.**

* `Pin sweep` (I-V tab) keeps the last sweep as a reference curve. Later
  sweeps of the same swept terminal are drawn over it, dashed in the pin's
  colour, on the linear, semi-log and BJT panels, and its parameters are
  listed under those of the last sweep.
* `Pins…` shows or hides each pin (click `Shown`), renames it (double-click),
  changes its colour, removes it, exports all pins to CSV, and puts the
  fields of a pin's last bias point in the solution tabs (`Show fields`).
* `Table…` (I-V tab) lists the parameters of the shown pins and the last
  sweep side by side, one column each, in a pane under the plots (drag the
  divider; `⇱` moves it into a window of its own, `✕` closes it): the device, the sweep, the
  temperature and physics models (`default` = the Solver page's default
  switches, then `+` and `−` what differs), then every parameter the I-V tab
  extracts
  - V_th (max-g_m and constant-current), SS, g_m,max, I_on, I_off and their
  ratio; diode n and J_0; V_A and g_o; BV; β,max, f_T,max and the currents
  where they occur; V_M, V_OH/V_OL, V_IL/V_IH and the noise margins of an
  inverter - and the output current at the end of each sweep. Pick the
  `Reference` column; the other columns show their difference from it:
  voltages in mV or V (V_th, SS, V_M, n), currents and frequencies as ratios
  (×), gain, f_T, V_A and BV also in per cent. `Show` switches between values,
  values with differences and differences only; `Hidden pins too` adds the
  hidden pins. `Copy` puts the table on the clipboard tab-separated (paste it
  into a spreadsheet), `Export CSV…` writes it with the numbers in base
  units (V, A, S, Hz). A `*` marks a value with a note in the I-V tab (V_th
  or f_T still rising at the sweep end). The table follows every new sweep
  and pin.
* `A/B compare…` captures two designs and runs the Sweep page's sweep on both,
  one after the other. A design is the whole editor state - structure, mesh,
  contact voltages, physics switches, temperature and an open (floating)
  terminal - as it is when you press `Capture the editor's device`; `Load
  into the editor` brings it back. The templates of the `BJT effects &
  breakdown` group have variant pairs: choose one under `Variants`, press
  `→ A`, choose the other, `→ B`, then `▶ Run A and B`. Both results become
  pins (A blue, B pink); older pins are hidden. B can differ from A in
  anything: a doping, a finger layout, one physics switch, the temperature.

**Visibility.** `Panels ▾` on every plot tab hides panels so the others get
the room: the Structure tab's 3-D view, cross-section and legend; the 3D
Slicer's 3-D view and its three planes; the band diagram and ribbon; the five
Current panels; E-field and mobility; the three I-V panels. `Layers…` (on
the Structure and Current tabs) lists every region, contact and the defects
with its opacity. Click `Shown` to hide or show a part. Select one or more
parts (Ctrl or Shift for several) and move `Opacity of the selected parts` to
give them their own opacity, e.g. a see-through substrate under an opaque
channel; `Auto` hands them back to the sliders for all regions and all
contacts. `See-through contacts` sets the contacts to 0.15, `Insulators in
3-D` draws the oxides too, and `Apply to the cross-section too` uses the same
choices in the Structure tab's section. The Current tab's structure overlay
(`Map`, `Structure in 3-D`) follows the same list: hidden parts stay hidden,
the others take the tab's own `Opacity` unless they have one of their own.

**The demonstration templates** (group `BJT effects & breakdown (A/B
variants)`, 2-D sections, seconds per bias point):

| Template | Variants (A/B) | Sweep | What to look at |
|---|---|---|---|
| BJT effects: Kirk effect (f_T vs I_C) | collector 1e16 / 1e17 cm⁻³ | Base 0.6 → 1.1 V at V_CE = 2 V | f_T peaks at 6.3 GHz near 1.2e-5 A per cell (6.7e3 A/cm² over the emitter) with the light collector, 11.5 GHz near 1.6e-5 A with the heavy one; β 36 / 60 at low current |
| BJT effects: emitter current crowding | one 20 µm emitter / four 5 µm fingers | Base 0.6 → 0.98 V at V_CE = 2 V | Current tab, `Contact` = Emitter: at 0.98 V the middle of the wide emitter carries 1.4 % of its edge current density; the fingers deliver 3.5× its collector current for the same V_BE |
| BJT effects: Early effect (output curve) | base 5e16 / 2e17 cm⁻³ | Collector 0 → 5 V at V_BE = 0.75 V | V_A = 5.6 V (light base) / 42 V (heavy base, lower β) |
| Avalanche: Si p+n diode breakdown | impact ionisation on / off | Anode 0 → −56 V | BV ≈ 52 V (ionisation integral 51.9 V, Baliga 53.4 V); with impact ionisation off no breakdown at all |
| Avalanche: NPN BV_CBO, BV_CES, BV_CEO | base shorted to the emitter / base open / emitter left out (pick two) | Collector 0 → 60 V | BV_CBO ≈ 56 V > BV_CES ≈ 34 V (the avalanche holes flowing to the base contact turn the emitter edge on) > BV_CEO ≈ 21 V (open base: M = 1 + 1/β; Miller's BV_CBO/β^(1/4) gives 22 V) |
| Snapback: NPN, base shorted to emitter (current drive) | - | Collector current 1 pA → 30 µA per cell (Drive = current) | the voltage triggers at 34.3 V (0.23 µA, the voltage sweep's breakdown) and snaps back to 31.9 V (5.9 µA), then rises again; Drive = arc length traces the same curve from 0 V |

## MOSFET: R_DS(on), capacitances

**R_DS(on).** Sweep the drain from 0 V with the gate held on: the I-V tab
gives R_DS(on) from the slope of the output curve at V_DS → 0, per simulated
cell, specific (mΩ·cm², times the cell footprint - the x-z face of the cell)
and, when the Sweep page has an active area, for the die (with the series
resistance outside the cell and the package added). A gate sweep at a small
V_DS gives V_DS/I_D at its highest gate voltage. For the temperature
coefficient sweep at 298 K and 423 K (Solver page), pin both and read the
ratio in `Table…`. Analysis → `On-resistance by region…` splits the
dissipated power of the present solution over the regions,
P_i = ∫ (J_n·∇E_Fn + J_p·∇E_Fp) dV, and gives each region's share of the
on-resistance R_i = P_i/I² - channel (in the p-body), JFET and drift region,
substrate - with the total checked against Σ V·I.

**Power device (Sweep page).** `Active area` (mm²) scales R_DS(on) and the
capacitances from the cell to the die. `Series outside` (mΩ·cm²) adds what
the mesh leaves out - a substrate is ρ·t: 4H-SiC 20 mΩ·cm × 350 µm =
0.70 mΩ·cm², about as much as the drift region of a 1.2 kV cell; Si
2 mΩ·cm × 100 µm = 0.02 mΩ·cm² - plus contact resistivity. `Package` (mΩ)
adds bond wires and leads (TO-220/TO-247: about 0.5-2 mΩ).

**Capacitances.** `Capacitances (C-V)` on the Sweep page adds, at every
point, the capacitance matrix C_ij = dQ_i/dV_j: each terminal is moved by a
few mV and re-solved (2-4 extra solves per point) - quasi-static; with `at f
(Hz)` above 0 the matrix comes from small-signal AC at that frequency instead
(a high-frequency C-V, see Small-signal AC). A terminal's
charge is Gauss's law around its part of the device - its contact nodes and
the semiconductor of the same majority carrier connected to them (the n-drift
region belongs to the drain, a p-body tied to the source to the source); a
gate's charge is the flux through its oxide; an inversion layer with no
source of its own (a MOS capacitor) belongs to the bulk that feeds it. With a
gate and a swept drain the terminals are gate (all gate contacts), drain and
source (the rest), which gives the datasheet curves: C_iss = dQ_G/dV_G,
C_oss = dQ_D/dV_D, C_rss = −dQ_G/dV_D. Sweep the drain from 0 V with the gate
at 0 V. From 0 V the I-V tab also gives Q_oss, E_oss and the effective output
capacitances C_o(tr) = Q_oss/V and C_o(er) = 2 E_oss/V². Otherwise the swept
terminal is taken against all the others: C(V) of a diode or a MOS capacitor
(the low-frequency curve). Analysis → `Capacitances at this bias…` gives the
full matrix at the present solution.

The method is exact at low frequency in the off state, where no DC current
joins two terminals: it is then reciprocal (C_gd = C_dg) and conserves charge,
and the I-V tab reports both errors. With a channel on, its charge is split
between source and drain where their regions meet (an approximation, flagged).
This is the low-frequency picture. The high-frequency MOS curve comes from
small-signal AC (`at f (Hz)` above 0, since 0.3.0), and the switching gate
charge from a transient with a current into the gate (the template `Circuit:
gate charge, Si power MOSFET`, since 0.2.9).

**Gate oxide field.** The Results tab title shows the largest field in the
insulators and where it is - a design limit of SiC trench MOSFETs (about
3-4 MV/cm long term).

**SiC interface traps.** Defects → `Interface traps 4H-SiC/SiO2: band tail`:
acceptor states rising exponentially towards E_c,
D_it(E) = D_edge exp(−(E_c − E)/E_t), with D_edge = 5.7e13 cm⁻²eV⁻¹ (the
D_it field) and E_t = 67 meV (Potbhare et al.). They hold a large part of the
channel charge near threshold, and with the surface-mobility switch on their
charge also scatters the channel electrons (Coulomb scattering). These are
values of older oxides; the SiC MOSFET templates use D_edge = 1.5e13
(NO-annealed).

## Results files: compute once, look later

File → **Save results as…** writes the device together with its solution to
one `.npz` file: the device file, the solver state of every node (potential
and both quasi-Fermi levels) with the contact voltages it solves, the last
sweep and the pinned sweeps. File → **Open results…** rebuilds the mesh from
the device, checks it against the fingerprint stored in the file and puts the
solution back: every tab shows it, the I-V tab its sweeps, and ▶ Run
continues from it. Nothing is solved again - opening takes seconds, however
long the run was.

That is the way to use a computer that would otherwise sit idle: load a
device, make the mesh fine, start the sweep in the evening, and save the
results when it is done (Save results needs the solution the solver holds
now, so it refuses after the device was edited - run again first). The
short-channel grid (below) saves its cells by itself.

- The mesh must come out exactly the same: a results file from a version
  whose mesher differs is refused with a message rather than placed on the
  wrong nodes.
- A file is written to `<name>.part` first and renamed when complete, so a
  crash or power cut never leaves half a file.
- The file opens in Python too: `numpy.load(path)` gives the arrays (`st0__psi`,
  `sw0__V`, `sw0__I`, …); the description (device, mesh, contact voltages,
  sweep settings) is the JSON in the `results_json` entry
  (`json.loads(bytes(z["results_json"]))`).
- Sizes: about 50 bytes per node and state (compressed), e.g. 0.3-1.3 MB for
  the grid's cells.
- A **light copy** (`main.results_light_copy`) keeps the device, the sweeps
  and the tools' data (the grids' maps and numbers) without the solver state
  - a tenth of the size or less. The results that come with the program are
  light copies; opening one shows its curves and solves the stored state
  (ramping the contact voltages), which takes seconds to minutes.

## Short-channel effects: planar, FinFET, GAA

Analysis → **Short-channel effects** opens a 3×3 grid in the Compare devices
window (it is also one of its Examples). Rows are gate lengths (100, 30,
12 nm); columns are the three ways to put a gate on silicon:

| Column | Device | Natural length λ |
|---|---|---|
| Planar (bulk) | one gate on top of a 1e18 p-body; n+ source/drain 20 nm deep | ≈ 10 nm (single-gate λ with the 35 nm depletion depth for the film) |
| FinFET (tri-gate) | 8 nm wide, 35 nm tall undoped fin, gate on top and both sidewalls, punch-through stopper below | ≈ 4.3 nm (t_eff/π, double gate) |
| Gate all around | 8 nm undoped round nanowire, gate on every side | ≈ 2.8 nm (d_eff/4.81) |

All nine (`SCE …` templates) share the gate stack (0.5 nm SiO2 + 2.5 nm HfO2,
EOT 0.94 nm), abrupt n+ source/drain at the gate edges and V_DD = 0.7 V;
quantum confinement (MLDA) and surface mobility are on, gate tunnelling off.

**The grid comes computed**: the nine cells on both meshes, computed for this
release, ship with the program (`data/short_channel`, 18 light copies,
1.2 MB) and show as soon as the grid opens. **▶ Run missing** (or **Run this
cell**) computes cells on your computer: each gate-off (V_G = 0) at
V_D = 0.05 and 0.7 V and its transfer curve 0 → 0.7 V at both - all nine take
some minutes on two cores. The grid asks where to save itself first; each cell
is saved as a results file in its folder as soon as it is done, and your own
files take the place of the bundled ones; Stop keeps the finished cells.
**Open this cell in the main window** opens a device with its two transfer
curves (a bundled light copy has its fields solved first). **Fine mesh**
shows the nine on 2.5-3× the nodes (computing them takes about four times as
long). On the fine mesh the verdicts are the same, SS
changes by less than 0.5 % and DIBL by up to 6 % (planar, 30 nm: 296 → 313
mV/V): the grid is converged in its mesh.

Besides the views every comparison has - **Maps** (any quantity of the same
cut at the V_D chosen on the grid's bar, one colour scale for all nine) and
**Curves** (the transfer curves; **curves in one plot** puts the nine 0.7 V
curves together, colour by architecture, line by length) - the grid has three
of its own:

- **Depletion & potential** - a vertical cut along the channel through its
  middle, gate off. Colour: electron density; white line: edge of the
  depletion regions (carriers below half the doping); thin lines:
  equipotentials every 0.1 V. Switch V_D (or export the GIF): in the short
  planar device the drain's depletion region spreads under the gate and
  meets the source's below the surface, where the gate has least control,
  and electrons flow there (punch-through).
- **Barrier along the channel** - the lowest conduction-band edge of every
  cross-section, relative to the source Fermi level: the barrier electrons
  must climb along the leakiest path. The panels print how much the drain
  lowers it (DIBL).
- **Transfer curves** - I_D(V_G) at both drain voltages, per µm of gate
  width, with V_th (constant current 100 nA × W/L).

| L | Planar | FinFET | GAA |
|---|---|---|---|
| 100 nm | works: SS 68 mV/dec, DIBL 23 mV/V | works: 60, 4 | works: 60, 3 |
| 30 nm | short-channel effects: SS 107, DIBL 296, I_off 2.7 µA/µm | works: 63, 20 | works: 60, 6 |
| 12 nm | no gate control (I_off ≈ I_on) | short-channel effects: SS 104, DIBL 224 | works: 73, 67 |

(works: SS ≤ 80 mV/dec and DIBL ≤ 100 mV/V.) Each column works down to
about 4-7 λ and fails at about 3 λ, in line with Yan, Ourmazd and Lee's
L ≈ 5-10 λ for reasonable subthreshold behaviour. Not modelled: ballistic
transport and source-drain tunnelling (important below ~10 nm), the wire's
subband quantisation beyond the MLDA correction, and the halos, extensions
and strain that real planar devices used to push their limit down; the
on-currents are drift-diffusion estimates.

## BJT design: crowding, Kirk, Early, breakdown

Analysis → **BJT design** opens a 4×3 grid in the Compare devices window (also
one of its Examples): each row is an effect that limits a bipolar transistor,
the first column a plain design that suffers from it and the other two the
ways designers fight it. The twelve devices are the `BJT design: …` templates
(vertical silicon npn, 2-D cross-sections). The grid computed for this release
comes with the program (`data/bjt_design`, 12 light copies, 0.2 MB); ▶ Run
missing / Run all again computes the cells on your computer (all twelve about
eight minutes on two cores, most of it the breakdown row). Two views:
**Characteristics** (each row's own measurement) and **Inside the devices**
(a map of the inside); ★ marks the best design of each row.

![BJT design grid](screenshots/bjt_design_grid.png)

| Effect (figure of merit) | Plain | Fix 1 | Fix 2 |
|---|---|---|---|
| Emitter crowding (J centre / J edge) | one 20 µm emitter: 0.014 | four 5 µm fingers: 0.17 | fingers + 0.5 µm emitter ballast: 0.69 |
| Kirk effect (peak f_T) | collector 1e16: 6.3 GHz | collector 1e17: 11.5 GHz | selectively implanted collector 3e17: 13.6 GHz |
| Early effect (V_A · β) | base 5e16: 5.6 V, β 88 (496 V) | base 2e17: 42 V, β 16 (652 V) | collector 1e15, base 8e16: 24 V, β 39 (951 V) |
| Breakdown vs speed (f_T · BV_CEO) | thin heavy collector: 12.5 GHz, 3.5 V (44 GHz·V) | thick light: 5.5 GHz, 21.5 V (118 GHz·V) | stepped: 6.3 GHz, 18.2 V (115 GHz·V) |

The maps show the current density under the emitters (crowding), the hole
density at the highest current - the base pushed into the collector (Kirk) -
and the electric field at V_CE = 5 V (Early) and just before breakdown. Help →
*BJT design* explains every design; validation section 28 checks the trends
against the theory (Kirk current q·v_sat·N_C, V_A rising faster than the base
doping, f_T·BV_CEO below silicon's Johnson limit ≈ 480 GHz·V). Not modelled:
self-heating, SiGe grading, polysilicon emitters, metal parasitics.

## Comparing devices: your own grid

Analysis → **Compare devices** opens a table of up to 6 × 6 devices that you
fill yourself - the short-channel grid for any devices: doping variants of a
power MOSFET, an IGBT next to VDMOS transistors, one structure in Si, 4H-SiC
and GaN, one device at several temperatures.

**Cells.** Every cell is a whole device file: structure, mesh, physics
models, temperature and its own sweep (the Sweep page). Set a device up in
the main window (a template or your edits) with its sweep, click a cell and
press **Put the editor's device here**. For a blocking voltage sweep the
drain (collector, cathode) from 0 V to beyond the expected breakdown, the
gate at 0 V, impact ionisation on (Solver page). **Load into the editor**
brings a cell's device back to change it; put it back the same way.

**Fill a row / column…** makes variants of the selected cell: the doping of
a region (`1e15, 3e15, 1e16`), the material of a region or of every region of
one material (`Si, 4H-SiC, GaN`), the temperature (`300, 375, 450`), the
sweep's end voltage (a wide-gap device needs a longer sweep), the carrier
lifetime τ0 (`1e-7, 1e-6, 1e-5`) or, for a device in Transient mode, the
source frequency (`1e3, 1e5, 1e6`). The first value
replaces the selected cell, the next ones go to its right (or below it), and
the headers take the values. **Same sweep for all** copies the selected
cell's sweep to every cell that has a terminal of that name. Click a header
to rename it; right-click (or double-click) a cell for its menu. **Save**
writes the comparison as a `.json` file.

**Running.** **▶ Run missing** solves every cell without up-to-date results -
a cell changed after its run counts as missing - as the Sweep button would
(with impact ionisation on, a sweep stops after two failed points in a row:
breakdown). Each cell is saved as soon as it is done, as a results file in
`<name>_results/` next to the `.json`, so the table opens instantly next
time and a long run can be stopped and continued, or left running overnight.

**What it shows.**

- **Maps** - a cut through each device across its thinnest direction (the
  cross-section of a quasi-2-D device) at one of up to nine points of its
  sweep (the slider: first … last converged point; **GIF…** animates the
  sweep): the electric field |E|, the potential, the electron and hole
  densities, the net doping or the avalanche generation, with the depletion
  edges (white), the junctions (dashed) and equipotentials. **same colour
  scale** draws every cell on one scale - the fair comparison.
- **I-V curves** - each cell's observed current density over its sweep, BV
  and V_th marked; **curves in one plot** overlays them.
- **The table** - BV, the voltage reached and the current density there,
  R_on,sp of an output curve, V_th and SS of a transfer curve, the peak field
  in the semiconductor at the last converged point and the run time (CSV…).
  BV follows the I-V tab's rules; "≈ … stall" means the solver could not
  pass that voltage while the current was still below its resolution: in a
  wide-gap material at room temperature there are almost no carriers to
  multiply, so the avalanche shows only as the stall - refine the sweep
  there to confirm.
- **Open this cell in the main window** opens its results file (the last
  converged point) in every tab.
- **Time-domain cells** - a device whose Sweep page is in Transient mode is
  run in time (see *Transient*): its maps are moments of the last period of
  the source, Curves shows I(t) over that period (t/T, so different
  frequencies line up), and the table has η, I_RM, t_rr and Q_rr. With
  Stabilized cycles on, the cell keeps only the stabilized period.

The table shows only the columns some cell fills.

**Examples** (Examples ▾), computed for this release:

| Example | Result |
|---|---|
| One p⁺n diode (1 µm p⁺, 4 µm drift) in Si, 4H-SiC and GaN, N_D = 1e16 and 1e17 cm⁻³ | BV 53 / 931 / 1022 V and 14 / 304 / 333 V; peak field 0.40 / 2.7 / 2.95 MV/cm at 1e16 |
| Si VDMOS with a 2e15, 5e15 and 1.5e16 cm⁻³ drift region and a 600 V superjunction MOSFET: blocking (gate 0 V) and on-state (gate 10 V) | BV 156 / 86 / 44 / 762 V; R_on,sp 70 / 2.9 / 0.76 / 17 mΩ·cm² (at 2e15 the p-bodies pinch the JFET neck) |
| A 600 V Si PiN rectifier (10 mm², ±100 V sine through 10 Ω) at 1 kHz, 100 kHz and 1 MHz with lifetimes of 100 ns, 1 µs and 10 µs, each run to its stabilized cycle | η = 1.000 / 1.000 / 0.999 at 1 kHz, 0.995 / 0.893 / 0.687 at 100 kHz, 0.776 / 0.270 / 0.094 at 1 MHz - the diode stops rectifying once the half period nears the lifetime; stable after 3 cycles, 6 at 1 MHz with τ = 10 µs (the plasma builds up over several periods: after 3 periods η was still 0.098) |
| The short-channel grid (above) | planar, FinFET, GAA at 100, 30, 12 nm |

IGBT forward blocking does not converge yet: the n⁻ base floats between two
junctions with almost no current (the open-base case) and the Gummel
iteration stalls below 1 V. The `RW: SiC MOSFET 900V` template was built for
the on-state: its p-body is only 0.5 µm of 1e17 cm⁻³ under the source, so in
blocking it punches through at about 75 V.

## Transient: switching and frequency response in time

Sweep page → **Transient** (in place of *I-V sweep*) solves the device in
time. One terminal - a contact or a net - follows a source; every other
contact keeps its Contacts-page voltage. **⏱ Run transient** (F6) puts the
result in the Transient tab.

- **Source**: sine, square wave (duty, edge time), pulse (width, rise, fall;
  frequency 0 = a single pulse), step (ramped over the rise time; 0 = a jump),
  triangle, constant, piecewise linear (`t,V; t,V; …`).
- **Circuit**: a voltage source with a series R and L (R limits the forward
  current and sets di/dt at turn-off; L gives the inductive turn-off of a
  double-pulse test), a voltage source directly on the terminal, or a
  current source (the waveform in amperes). A **load capacitor** (Load C) in
  series with the terminal, with a resistor across it (R across C; 0 =
  none): a rectifier's smoothing capacitor and its load. It starts
  discharged. With Power device → **Active area** the cell is scaled to the
  die: currents, R, L, C and the load resistor are die values.
- **Run length**: periods of a periodic source, an end time, or
  **Stabilized cycles** (below). **Accuracy**: the local error allowed per
  step (1e-3; 1e-4 for precise waveforms).

**Stabilized cycles.** A circuit switched on needs a few cycles - or many -
before each cycle repeats the one before: a capacitor charges, stored charge
builds up. With a periodic source, *Stabilized cycles* runs cycle after cycle
until that start-up is over, then records the chosen number of cycles
(*Record*); the numbers, the time slider and the maps come from those. A
cycle counts as repeated when the state at its end - every contact's current
and charge, the terminal and load voltages, the charge stored in the device -
differs from the state at its start by less than the *Tolerance* (each
relative to its peak, or swing, over the cycle), and so does the distance to
the periodic state estimated from how fast those changes shrink, so a slow
approach is not mistaken for the end. The cycle ends are exact solution
points (the steps land there), so the comparison does not depend on where the
steps fall in between. *At most* caps the cycles; the summary says *NOT
stable* if they run out. A load capacitor's charge-up can take hundreds of
periods (R·C of its load): when its voltage at the cycle ends approaches the
limit geometrically (three changes, one ratio), the search jumps it there
(Aitken's extrapolation) and the following cycles verify the jump - the ▼
marks on the load curve. What comes before the shaded stabilized cycles is
then the search, not the physical start-up (switch the option off and run
the periods to watch that); *only the stabilized cycles* in the Transient tab
hides it. Keep the tolerance at or above the accuracy: two cycles never
repeat closer than the step control's own noise.

![Stabilized cycles: a PiN half-wave rectifier charging 5 µF ∥ 200 Ω](screenshots/transient_stabilized_cycles.png)

**How it is solved.** The drift-diffusion equations with the time
derivatives of both carrier densities and the displacement current at the
contacts, implicit in time: backward Euler for the first steps and after
every corner of the source, then second-order BDF with variable steps. The
local truncation error of each step (Milne's estimate from the predictor)
sets the next one, and steps land on the source's corners. The run starts
from the DC state at the source's value at t = 0 (with a series R or L, the
circuit's own DC point). The time levels are solved by a coupled Newton
method on the potential and both densities with the circuit equation in the
same system wherever a direct solver fits the mesh (Solver page: `auto`): a
device one cell across in two directions (the PiN templates, any 1-D stack)
in seconds, a 2-D device - one that is the same along z, as the templates are
- in about a minute (the VDMOS gate ramp below: 58 s for 276 steps, where
the Gummel loop needs ~20 minutes); a large 3-D mesh, a prism mesh or the
solver `gummel` uses the Gummel loop - many minutes (the Transient form says
which).

**What it shows.** The source and terminal voltages, the current into the
driven terminal, the charge stored in the device and the carriers along it.
The **time slider** picks one of 60 stored moments; **Show in all tabs** puts
it into Bands, the 3D Slicer, Current and Field (watch the plasma being swept
out); **GIF…** animates the run; File → **Save results** keeps it. The
numbers: the reverse recovery of the last turn-off - I_RM, t_rr (IEC 60747-2:
from the zero crossing to where the line through 90 % and 25 % of I_RM
reaches zero), Q_rr (until the current is back within 10 % of I_RM), the
softness t_b/t_a - and, for a periodic source over the last period, the
rectification η = (Q_f − Q_r)/(Q_f + Q_r) and the mean power; with a load
capacitor its mean voltage V_load, the ripple (peak to peak) and the power
into the load resistor; with stabilized cycles, after how many cycles the run
was stable.

| Template | Result |
|---|---|
| `Transient: Si PiN reverse recovery (t_rr)` - 600 V PiN, 10 mm², τ = 1 µs; 10 A, then the source ramps to −300 V (−52 A/µs) | I_RM −11.1 A, t_rr 615 ns, Q_rr 3.44 µC, softness 1.8 |
| `Transient: Si PiN rectifier vs frequency` - the same diode on a ±100 V sine through 10 Ω | 100 kHz: η = 0.894, I_RM −3.2 A, 4.5 W; change the frequency or τ0 (Solver page) |
| `Transient: Si PiN half-wave rectifier with capacitor` - the same diode on a ±100 V, 100 kHz sine through 5 Ω into 5 µF ∥ 200 Ω, stabilized cycles | stable after 15 cycles (3 jumps of the capacitor's voltage; plain cycling: 77): V_load 79.0 V, ripple 0.92 V, 31 W into the load, 1.84 W in the diode; each turn-off's Q_rr (1.39 µC) is drawn back out of the capacitor |

**Why a rectifier stops rectifying.** While the PiN diode conducts, its n⁻
region fills with an electron-hole plasma of about lifetime × current. When
the voltage reverses the junction cannot block until that charge is gone:
it flows back as reverse current (and recombines). With a half period long
against the lifetime that is a short spike at each turn-off; once the half
period nears the lifetime, the diode conducts backwards for much of every
reverse half-wave and η falls towards 0 - the Compare devices example
(above) shows it. Fast-recovery diodes shorten the lifetime (platinum, gold,
electron irradiation) at the cost of a higher forward voltage; Schottky
diodes store no minority charge.

Validation (section 26): a constant source keeps the DC state, Kirchhoff
with the displacement current, charge conservation during a reverse ramp,
observed order of accuracy 1 (backward Euler) and 2 (BDF2), and Kingston's
storage time of a long-base diode, erf √(t_s/τ) = I_F/(I_F + I_R), within 3 %
for I_R/I_F = 0.3, 1 and 3.

The run is isothermal: self-heating (since 0.3.0, Solver page) heats the bias
point only. Several terminals in a real circuit: the circuit netlist (next
section).

## Circuit netlist: the device in a circuit, several terminals

Sweep page → Transient → Circuit **circuit netlist (several terminals)**
puts the device into a circuit written as a SPICE-like netlist (Presets ▾:
a double-pulse test, a PWM motor drive, a motor with its speed, the series
R-L circuit, a rectifier with an RC load; `semiagent.py transient DEVICE
--netlist FILE`). All values are die values; node 0 is ground; numbers take
SPICE suffixes (100n, 4.7k, 2.2u); `*` and `;` start comments.

| Line | Element |
|---|---|
| `Rname a b value` · `Cname a b value [ic=V]` · `Lname a b value [ic=A]` | resistor, capacitor, inductor (ic: start value) |
| `Vname + - value\|wave` · `Iname + - value\|wave` | voltage, current source (A from + through it to -); waves `pulse(v0 v1 td tr tf pw [per])`, `sin(off ampl f [td])`, `step(v0 v1 td [ramp])`, `pwl(t1 v1 ...)` |
| `Dname a k [is= n= cj= tt=]` | compact diode (Shockley, junction capacitance, diffusion charge) |
| `Sname a b ctrl=wave [ron= roff=]` | switch: closed at 1, open at 0; its resistance moves logarithmically in between |
| `Ename + - c+ c- gain` · `Fname + - Vname gain` | voltage-controlled voltage source, current-controlled current source |
| `Mname + - r= l= e=` or `r= l= k= j= [b= tl= w0=]` | DC motor: armature R, L and a constant back-EMF, or the EMF k·ω with J dω/dt = k·i − b·ω − T_load (speed: node M.w) |
| `device Terminal=node ...` | where the device's terminals sit (others keep their Contacts-page voltage) |

**How it is solved.** Every circuit node with device terminals is a port (up
to four). At every time level the circuit - L and C by the device's own BDF
formula, diodes linearised - is reduced to its Norton equivalent at the
ports, G·V + I = S, and the core solves the port voltages together with the
device in its coupled Newton (one more column of the bordered system per
port); a node held by ideal voltage sources simply holds its terminals.
Diodes are iterated (each pass a device solve from the last). The step
control watches the device and the circuit's own states. The run starts
from the circuit's operating point at t = 0, or from initial conditions
(ic=, i0=, w0=).

**Results.** The Transient tab plots the node voltages, the device's
current and the inductor and switch currents; the numbers include the
energy of every element over the run (E_name, negative = delivered), with a
periodic source the mean power of every element and the inductors' mean
current and ripple over the last period, the energy balance (Tellegen) and
the device's recovery energy.

![Double-pulse test](screenshots/circuit_double_pulse.png)

| Template | Result |
|---|---|
| `Circuit: double-pulse test, PiN as the DUT` - 400 V, 100 µH load, the PiN freewheeling, a switch with 1 µs ramps, 100 nH stray, RC snubber | ~9.5 A at the second turn-on: I_RM −42.7 A at 184 A/µs, t_rr 197 ns, Q_rr 4.3 µC (91 % of the stored plasma), E_rec 0.63 mJ |
| `Circuit: PWM motor drive, PiN freewheeling` - 48 V, 20 kHz, 50 % into R 0.5 Ω, L 200 µH, EMF 20 V | motor current 7.2 A mean, 3.0 A ripple; 5.1 W in the diode, 2.3 W in the switch (its turn-on into the diode's recovery) |

Validation (section 29): the netlist reproduces the built-in series-R
circuit to 1e-9; the resistance split between anode and cathode (two ports)
and a resistor across the device (coupled ports) give the same current as
their one-port equivalents (to 1e-6); the energy balance holds to 1e-10 in
smooth runs; the motor's ripple and mean current follow the buck-converter
formulas (3 %), the mechanical model's steady speed (k·i = b·ω + T_load,
1e-3), the double pulse's di/dt = V/L.

Limits: at most four device nodes (not counting held ones); the coupled
Newton must fit the mesh (quasi-1-D and 2-D devices); one simulated device
per circuit. Stabilized cycles work with a netlist that has a periodic source
or switch: the cycles are compared end to end and the circuit's slow states
(inductor currents, capacitor voltages, a motor's speed) extrapolated - the
motor drive settles in 11 cycles instead of 76 (validation section 31).

## Switching and gate charge

A MOSFET or IGBT with its gate on a circuit node (a driver through R_G, or a
current source) and its drain on the power circuit is a two-port device in a
circuit netlist; the device line's terminal names (Gate…, Drain…/Collector…,
Source…/Emitter…) tell the program the roles, and the transient gains:

- **switching numbers** for every turn-off and turn-on of the gate drive:
  t_d(off), t_f, E_off (∫V_DS·I_D from 10 % of the V_DS swing to 2 % of the
  current), the V_DS peak, dv/dt; t_d(on), t_r, E_on (from 10 % of the current
  to 2 % of the V_DS swing), the current peak (diode recovery), di/dt. The
  Transient tab draws V_DS and V_GS with the E_on/E_off windows shaded.
- **the gate-charge curve** when a current source feeds the gate (JESD24-2
  style): V_GS against Q_G = ∫I_G dt, Q_gs, Q_gd, the Miller plateau V_pl
  (V_GS as V_DS passes half its swing) and Q_g.

Such a run carries no diode-recovery numbers (I_RM, t_rr, Q_rr, softness,
E_rec - since 0.2.10): the device's current goes to zero because its channel
turns off, not by a reverse recovery. `semiagent.py assess` reports the
switching numbers and judges the drain's voltage peak against the device's
breakdown estimate - a warning when the peak passes it with impact
ionisation off (the simulated device then blocks a voltage a real one would
avalanche at).

| Template | Result |
|---|---|
| `Circuit: switching times, Si power MOSFET` - the IRLZ44N datasheet's resistive-load test (28 V, 25 A, R_G 3.4 Ω, 0/5 V), ~4 min | t_d(on) 1.8 ns, t_r 0.75 ns, t_d(off) 2.2 ns, t_f 1.4 ns (datasheet 11 / 84 / 26 / 15 ns: the cell's gate-drain overlap is smaller than the real die's) |
| `Circuit: gate charge, Si power MOSFET` - 1 mA into the gate, 20 A clamped at 28 V, ~2 min | plateau 3.1 V, Q_gs 2.2 nC, Q_gd 0.9 nC (datasheet: Q_gs 8.6 nC, Q_gd 25 nC max) |
| `Circuit: double-pulse test, Si power MOSFET` - 20 A at 28 V, R_G 10 Ω, 5 nH stray, compact freewheeling diode; external C_GS 1 nF and C_GD 150 pF (gate charge the cell lacks), RC snubbers across the MOSFET and the diode; ~6 min | E_off 7.7 µJ, t_d(off) 14 ns, t_f 23 ns (the snubbers take up to 4 A while V_DS rises; the commutation itself ~7 ns), V_DS peak 42 V (breakdown ~62 V); E_on 7.5 µJ, t_d(on) 14 ns, t_r 10 ns, I_D peak 41 A (the diode's recovery) |

Validation (section 30, a small NMOS so that it is fast): the gate charge
below the threshold equals the DC states' charge difference (exact), the
Miller plateau sits at the DC characteristics' V_GS for the load current
(1 %; 2.6 % in a double pulse through 2 MΩ), the gate port's current equals
R_G's, and the energy balances (1e-9).

## Small-signal AC and high-frequency C-V

Sweep page → mode `Small-signal AC`, then `∿ Run AC` (F6). The device is solved at the
voltages of the Contacts page; then a small sinusoidal voltage on the input terminal is
followed at every frequency from f0 to f1 (points per decade). The result is the
admittance matrix Y(f) - the AC current of every terminal for 1 V on each - and the AC tab
draws it in three panels: the gains (for a two-port, input and output set: the
short-circuit current gain |h21| and Mason's unilateral gain U, with f_T at |h21| = 1 and
f_max at U = 1; for a one-port, |Z|), the capacitances C = Im Y/ω and the conductances
G = Re Y. g_m, g_ds, C_gg, C_gd, C_in and C_rss are in the line above the plots; the CSV
and the results file keep every frequency. The other terminals are tied together as the
common one (the plot's title names them).

![AC tab: the NMOS template from gate to drain - |h21| and U with f_T and f_max, the capacitances and the conductances against frequency](screenshots/ac_nmos.png)

The device's DC equations are linearised at the bias point, (J + jωC) δx = b (Laux 1985).
Every model that the Newton solver lags - field-dependent mobility, tunnelling, the metal
contacts, avalanche - enters J exactly, through a sparse finite-difference matrix of its
own, so a low-frequency admittance equals the DC conductance (validate.py section 38:
1e-4). The complex systems are solved by GMRES with the sparse direct solver's complex
factors, which serve many frequencies. 25 frequencies of the 3-D NMOS take about 40 s.
Rectangular mesh only.

With trap dynamics on (Solver page), deep levels and interface traps answer at their own
capture and emission rates: the capacitance steps down and a conductance peak G_p/ω
appears around the emission rate - admittance spectroscopy and the conductance method
(section 38 finds the peak at ω = 2 e_n of a junction, as Losee 1975). Off, they follow
the voltage instantly.

**High-frequency C-V.** In the Sweep page, `Capacitances (C-V)` with `at f (Hz)` set (for
example 1e6) takes the capacitance matrix of every point from small-signal AC at that
frequency instead of from the change of charge between DC solutions. An MOS capacitor's
inversion layer is fed by generation only and cannot follow at 1 MHz: in inversion C stays
at C_ox in series with the depletion layer (the classic high-frequency curve), while the
quasi-static curve returns to C_ox. Empty or 0: quasi-static, as before. Agent:
`semiagent.py ac DEVICE`, `run DEVICE --cap --cap-f 1e6`.

## Fermi-Dirac statistics

Solver page → `Fermi-Dirac statistics` (device files: `solver.fermi_dirac`; off by default,
as before 0.3.0). The densities become n = N_c F_1/2(η_n), p = N_v F_1/2(η_p): above about
N_c (Si 2.9e19 cm⁻³, GaAs 4.7e17 cm⁻³) Boltzmann statistics put too many carriers into a
band. A degenerate n++/n junction then gets its exact built-in potential (section 39), a
degenerate base injects fewer minority carriers at a given voltage (the GaAs HBT template's
collector current falls by 70 %), and a strongly inverted channel holds a little less
charge (the NMOS template's I_D moves by 0.2 %).

F_1/2, its derivative and its inverse come from a table with Hermite interpolation
(relative error ~1e-14). The degeneracy is a factor γ = F_1/2(η)/e^η of the effective
densities of states: in the Scharfetter-Gummel flux it acts as a band parameter (the
generalised Einstein relation); the Poisson, equilibrium and metal-contact equations use the
exact densities; the Newton Jacobian has the derivatives. With band-gap narrowing on too,
the physics check says so: Slotboom's band-gap narrowing was fitted with Boltzmann
statistics, so part of the degeneracy is then counted twice.

## Self-heating (phase 1)

Solver page → `Self-heating of the bias point (Run)` and `Heat sinks` - the contacts on a
heat sink, each with its thermal resistance per area to the ambient in K·cm²/W: `Drain=0`
holds the drain at the ambient, `Drain=0.5, Gate=20` adds a package and a weak path through
the gate. The ambient is the Solver page's temperature. Device files:
`solver.selfheat = {"on": true, "sinks": {"Drain": 0}}`; agent: `run DEVICE --selfheat
"Drain=0"`.

![Self-heating: the template Self-heating: Si power MOSFET on-state (IRLZ44N) - the cell at V_GS = 10 V, V_DS = 1 V with its drain on 0.2 K·cm²/W settles at 384 K; the lattice temperature in the 3D Slicer](screenshots/selfheat_irlz44n.png)

After the bias point converges, the lattice heat equation −∇·(κ(T)∇T) = H is solved on the
device's mesh. H is the Joule heat of the electron and hole currents along their quasi-Fermi
levels plus the recombination heat q·U·(φ_p − φ_n): together exactly the power ΣV·I that the
contacts deliver (Wachutka 1990, without the Peltier and Thomson terms). Heat leaves through
the sinks only; every other boundary is adiabatic. κ(T) = κ_300 (T/300)^−α: Si 148 W/m·K,
α 1.3 (Glassbrenner & Slack 1964); Ge 60; GaAs 55; InP 68; 4H-SiC 370 (c axis); GaN 130;
the alloys 11-20; SiO2 1.4; thin Al2O3, HfO2 and Si3N4 films 1.8, 1.0 and 3.0; metal 237.

Then the whole device is solved again at the ambient plus the power-weighted mean
temperature rise until that temperature settles - usually 2-4 solves. This is a lumped
feedback: every electrical model sees one device temperature, not yet the map itself. Above
T_amb + 600 K the run stops as a thermal runaway. The results log gives P, T_max, the device
temperature and R_th = (T_max − T_amb)/P per simulated cell, and the Results tab a line
with the device temperature, the hottest node, the power and its change against the
isothermal solve, and the thermal loop gain (how much a degree more at the input of a pass
heats the output: below 1 the bias point is stable; negative when the current falls as the
device heats). Three passes in a row that each heat the device more than the one before are
a thermal runaway too (a red strip over the plots). The map is in the 3D Slicer (quantity
`lattice T`).

The templates under Devices → `Self-heating (bias point)` show the main cases: a power
MOSFET whose current falls as it heats (IRLZ44N-like cell, 384 K, −31 %), a PiN diode whose
current rises at a fixed forward voltage (319 K, +36 %), an NPN at a fixed V_BE on a good
heat sink (stable, 303 K) and on a poor one (thermal runaway), and an SOI LDMOS whose buried
oxide holds most of its 88 K rise.

The simulated cell is a slice of the die: lateral heat spreading across the die and the
package are not in it - they belong in the sink's R_th. A tiny cell with a die's R_th per
area runs too hot: its power density is that of the cell, not of a die with space between
its devices. Sweeps, transients and snapback stay isothermal. Phase 2 (not yet): the
temperature map inside the electrical models, thermal transients (Z_th), the coupled
electro-thermal Newton for thermal runaway and current hogging.

## Fields, contour lines and paths (0.3.1)

- **Zoom**: the coloured bars that mark face contacts on the maps stay
  inside the plot when you zoom (they are clipped with it); zoomed away from
  an edge they are not drawn.
- **Field & Mobility tab**: the *Map* box picks the in-plane map beside the
  line plot - |E|, log10|E|, E / E_crit (the field as a share of each
  material's critical field) or the mobilities; *Arrows* and *Field lines*
  draw the field's direction; *Components* adds E_x, E_y, E_z to the line
  plot and *Critical field* the dashed critical field of the materials along
  the line. The field is taken per material, so an oxide shows its own
  field. Hover reads the value under the mouse.
- **Lines** (a menu on the Structure, Bands, Current and Field tabs and the
  3D Slicer): junctions (N_net = 0, dashed), depletion edges (where
  n + p = |N_net| / 2), equipotentials (a step you choose) and iso-lines of
  the quantity shown.
- **3D Slicer**: |E|, log10|E|, E_x, E_y, E_z, E / E_crit; with strain the
  stresses σxx, σyy, σzz, the mobility factors and the band shifts.
- **Paths**: on the Bands, Current or Field tab pick *Path* as the cut;
  click points on the path map (the plane you choose: XY, XZ or YZ) or type
  them (*Points…*). *Smooth* runs a Catmull-Rom curve through the points,
  otherwise straight segments. The line plot is then along the path's
  length: the bands, J along the path, E along the path. Paths are saved
  with the device (*File → Save device*); `semiagent.py cut` does the same
  without the window.
- **Structure tab**: *doping* draws the net doping (implants included) with
  the junctions; hover reads it.
- **Results tab**: one line on the field - the peak field, where, its share
  of the critical field, the ionisation integral along its field line (1 =
  avalanche breakdown) and a breakdown estimate from this solution alone.
  On the PN Diode solved at 5 V reverse it says about 19.7 V; the full
  avalanche sweep gives 20.8 V.

## Process implants, layers and strain (0.3.1)

- **Implants by recipe** (Regions page → Implants): leave the peak and
  depth empty and give the ion (B, BF2, In, P, As, Sb), the energy (keV) and
  the dose (cm⁻², all rotations together); the range table gives the depth
  and straggles (approximate, within ~15-20 %: for exact numbers type the
  peak, depth and straggle instead). *Tilt* and *rotation* (azimuth on the
  face) tilt the beam, *n* = 1, 2 or 4 rotations share the dose; *Masks*
  are boxes on the face, `a0,a1,b0,b1,h; ...` (nm, h the height) - the gate
  stack shadows a tilted beam over h·tan(tilt). A mask edge on or beyond
  the cell's edge is no edge (the gate runs on). *Anneal* (°C, s, factor)
  diffuses every profile (2Dt added to its variances). Recipe implants of
  one ion are capped at its active limit (As 3e20, B 2e20, P 5e20, Sb 1e20,
  In 8e17 cm⁻³). The table's *Process* column shows the recipe.
- **SiGe**: a Si region with a *Ge fraction* (0-1) - its valence band rises
  by 0.74 x eV and its lattice is larger. Keep a SiGe source/drain inside its
  p+ region: SiGe touching the channel puts the band step on the holes'
  path and cuts the current (by about ten times in a test with the SiGe at
  the gate edge).
- **Layers** (Regions page, under the regions): films above the silicon
  (y < 0, heights measured up from the surface) - nitride liners, spacers,
  the poly gate - each with its intrinsic stress (GPa, + tensile). They are
  mechanical only: not meshed for the electrical solve, drawn hatched on the
  Structure tab and in 3-D.
- **Strain** (the row under the layers): *computed* - an elastic solve of
  the silicon, SiGe and layers (about a second for a 2-D section; plane
  strain when the device is uniform along z); *typed* - σxx, σyy, σzz in
  every silicon node; *off*. The stress sets each axis' mobility
  (piezoresistance, saturating) and shifts the band edges; the solution
  carries the stresses for the Slicer.

## Hot carriers (0.3.1)

*Analysis → Hot carriers: gate current and ageing…* works on a planar
MOSFET with its gate on the top face.

- *Gate current at this bias*: from the solution on screen, the
  lucky-electron gate current and its density along the channel, the
  heating field, the barrier at the interface (lowered by the oxide field),
  the substrate-current estimate (and the bulk contact's current when
  impact ionisation is on). When the drain voltage is below the barrier
  (3.2 eV for electrons) only the energy tail beyond it is injected; gate
  tunnelling, if on, is then usually far larger.
- *Run ageing*: the stress bias (V_G, V_D), the stress times, the monitor
  transfer curve (V_D, V_G range, points; *Reverse monitor* swaps source and
  drain, so damage at the stressed drain moves V_th), the damage law's K and
  n and the lifetime criteria. The interface traps it predicts go under the
  gate as interface-trap defects and the monitor curve is solved again
  after each time: ΔV_th, Δg_m, N_it, the lifetime on the fitted power law.
  K = 4e11 and n = 0.5 are typical, not your process: fit them to measured
  ΔV_th. `semiagent.py hot DEVICE [--age …]` runs both without the window.
- The solver's own impact ionisation is a local-field model: in channels
  below ~100 nm it overrates the substrate current (the 65 nm NMOS at
  1.5 V: I_sub / I_D ≈ 0.16 against ~5e-6 from the energy-capped estimate).

## 65 nm planar CMOS (0.3.1)

Six templates built from their process - halo (B for the NMOS, P for the
PMOS, 30° in four rotations, shadowed by the 100 nm gate stack), extensions,
nitride spacers (35 nm NMOS, 45 nm PMOS), deep source/drain, a spike anneal,
1.9 nm SiON, L = 45 nm, 1.2 V:

| Template | Numbers (V_D = 1.2 V; V_th at 0.05 V, max g_m) | A/B variant |
|---|---|---|
| 65nm NMOS (halo, LDD, spacers) | 517 µA/µm on, 1.2 nA/µm off, V_th 0.37 V, SS 86 mV/dec, DIBL 51 mV/V | without the halo: V_th 0.04 V, 41 µA/µm off |
| 65nm PMOS (halo, LDD, spacers) | 356 µA/µm on, 24 nA/µm off, \|V_th\| 0.25 V, DIBL 72 mV/V | without the halo: \|V_th\| 0.05 V |
| 65nm CMOS inverter | V_M 0.60 V, gain ~11, supply peak 97 µA/µm | dual stress liners + eSiGe |
| 65nm NMOS, tensile nitride liner | +1.5 GPa liner: σxx +0.32 GPa in the channel, μn ×1.16, 542 µA/µm (+5 %), linear current +13 % | no liner |
| 65nm PMOS, embedded SiGe source/drain | Si0.75Ge0.25: σxx −0.35 GPa, μp ×1.26, 421 µA/µm (+18 %), linear +35 % | plain Si |
| 65nm CMOS inverter, dual stress liners + eSiGe | V_M 0.61 V, supply peak 104 µA/µm | plain |

*Analysis → Halo: V_th roll-off (65 nm NMOS)* opens the NMOS at L = 30,
45, 65, 90 and 130 nm with and without its halo in Compare devices
(results included): with the halo V_th rises from 0.29 to 0.40 V as the gate
shortens (the halo pockets take a larger share of a shorter channel: the
reverse short-channel effect); without it V_th falls from 0.12 V to 0 V.

## Agent toolkit: design, check, run and judge devices without the window

`semiagent.py` (next to `main.py`) does from a terminal what the editor, ▶ Run
and ↔ Sweep do, and checks the physics before and after a run. It is written
for an AI assistant - every command has `--json` - and works just as well by
hand. Full reference: [AGENT.md](AGENT.md).

```bash
python3 semiagent.py templates --search "power mosfet"    # the library
python3 semiagent.py new pin --bv 600 -o pin600.json --check
python3 semiagent.py run pin600.json --out pin600 --assess
python3 semiagent.py derive "PN Diode" --set "regs[*].mat=4H-SiC" -o pn_sic.json
python3 semiagent.py new pn --mat 4H-SiC --Na 1e19 --Nd 1e16 --sweep breakdown -o pn.json
python3 semiagent.py grid pn.json --vary "regs[1].doping=1e16,3e16,1e17" --auto-bv -o g.json --run
```

The last two make a 4H-SiC diode thick enough to block its own breakdown
voltage and a grid of three drift dopings, each swept to 1.15 × its own
estimated BV (1951, 789 and 298 V) - open `g.json` in Analysis → Compare
devices. A grid keeps the base device's thicknesses, so design the base for
the cell with the highest BV.

- **Families** (`new`): `pn`, `pin` (from a target BV), `schottky`, `moscap`,
  `nmos`/`pmos` (from a target V_th), `npn`/`pnp`, `resistor`. Each device file
  carries a description with its design numbers, shown on the Device page.
- **Check** (`check`, and in the program Analysis → Check the device's
  physics…): doping islands and what touches them, every junction's depletion
  at the voltages the bias point and the sweep apply, punch-through,
  reach-through and pinch-off, the avalanche breakdown voltage (ionisation
  integral with the core's coefficients) against those voltages and the
  impact-ionisation switch, MOS V_FB/V_th, oxide field and natural length,
  contacts that would rectify, floating regions, the mesh across each
  depletion layer, the sweep's range and steps.
- **Run and assess** (`run --assess`, `assess`): the results file (File → Open
  results), a CSV, a plot and the extracted numbers, compared with theory for
  that very device (Shockley J₀ and ideality, BV, R_on,sp against the
  material's unipolar limit, subthreshold swing, V_th, field-effect mobility,
  β, f_T, C_ox) and with typical values of real devices.
- **Diagnose** (`diagnose`): tries one remedy at a time (smaller steps, gates
  first, one model off, looser tolerance, finer mesh, shorter lifetime) and
  reports the first that converges.
- **Tune** (`tune`): searches device parameters for targets - `--vary
  "regs[0].doping=8e14:4e15:log" --target "BV=200"` finds a 300 V PiN's drift
  doping for 200 V in 6 runs (a root search; golden section or Nelder-Mead on
  a penalty objective with several parameters, `>=`/`<=` targets, `--minimize`).
- **Calibrate** (`calibrate`): fits parameters to a measured I-V (two columns,
  V and I) by Levenberg-Marquardt on log|I|, with standard errors - a diode's
  lifetime comes back from its own I-V to 4e-5.
- **Transient** (`transient`): a device's Transient settings, or a source given
  on the command line (`--shape sine --freq 1e6 --R 10 --tau 1e-7`), run in
  time into a results file, CSV, plot and its numbers; `assess` compares Q_rr
  with the plasma stored at the zero crossing, I_RM with di/dt·t_a, the
  storage time of an abrupt switch with Kingston's, the half period with the
  lifetime, and t_rr with the classes of real diodes.
- **Waveform** (`waveform`): the quasi-static sketch of a time-varying voltage
  - a sequence of steady states, I(t) = I_DC(V(t)) + dQ/dt - with the
  frequency up to which that picture holds for the device. No reverse
  recovery or transit-time delay: that is what `transient` is for.

The checks are estimates from closed-form theory with the core's own material
parameters - a guide for setting up a run and reading its results, not a
replacement for either. `python3 tests/test_agent.py` (about a minute and a
half) checks the toolkit against the core. For Claude, the repository includes an agent
(`.claude/agents/semisim-device-engineer.md`) and a skill
(`.claude/skills/semisim-device-design`).

## Themes and plot colours

**Options → Theme**: Dark (the default) or Light. The switch is immediate in
every open window, the plots and their toolbars, and it is kept for the next
start. **Options → Plot colours…**: the colour map of every kind of map
(potential, carriers, band edges, quasi-Fermi levels, current, mobility,
doping and charge, avalanche and tunnelling, traps, recombination, the
Current tab, the comparison grid's field and the grids' carrier maps - any
matplotlib map name can be typed), the curve palette (SemiSim bright,
colour-blind safe Okabe-Ito, Tableau 10, Classic matplotlib or your own:
click a colour to change it), the band edges, the short-channel grid's two
V_D curves and the material colours of the structure views. Everything is
drawn at once and kept in the settings file (`~/.semisim3d.json`); the theme
sets the defaults and your choices override them.

## Validation

`python3 validate.py` runs 439 checks against closed-form theory (about 34 min
on two cores); `--templates` adds section 9: all 536 checks in about 38 min.
`python tests/check_release.py` runs the release checks on your computer
(sections 42-43, every section's first checks, the agent and platform tests,
the GUI smoke test's main steps, the 65 nm templates' numbers; about 25 min,
`--full` about 1.5 h) and writes one short report, `check_release_output.txt`.
Each check prints PASS/FAIL with its tolerance, and the script doubles as an
example of driving the core without the interface. The references are in
[SOURCES](SOURCES.md).

| § | Test | Result |
|---|---|---|
| 1 | Si p-n junction in equilibrium: built-in potential, np = nᵢ² | exact (1e-11 V, 1e-14) |
| 2 | Abrupt junction, 1–60 V: depletion width vs depletion approximation | within 0.05 % |
| 3 | Long-base p⁺/n diode vs Shockley theory, 0.45–0.55 V | within 0.5 % |
| 4 | 4H-SiC blocking junction to 2 kV: peak field | within 0.34 % |
| 5 | AlGaAs/GaAs and AlGaN/GaN heterojunctions: Vbi, ΔE_c = Δχ | exact |
| 6 | MOS capacitor: flat band, ψₛ(V_T) = 2φ_F, inversion charge | 0.06 mV; dQ/dV = 0.96 C_ox |
| 7 | Long-channel NMOS, linear region: I_D vs μQ_inv V_DS/L | +1.25 % |
| 8 | 2-D BJT (band-gap narrowing, τ(N)): base current vs Gummel number | within 0.45 % |
| 9 | (`--templates`) all 97 templates converge at their default bias | all converge |
| 10 | CMOS inverter, FinFET | V_T ±0.48 vs ±0.46 V; V_M 1.14 V; SS 67 mV/dec, DIBL 28 mV/V |
| 11 | Gate tunnelling: Tsu-Esaki kernel, thin SiO2, high-k, Fowler-Nordheim | kernel 0.01 %; 81 A/cm² at 1 V (1.2 nm); FN slope 2.25e10 V/m |
| 12 | MLDA quantum confinement, Lombardi mobility | ΔV_th +57 mV, centroid 0.82 nm; universal curve within 18 % |
| 13 | Prism mesh vs rectangular mesh; round MOS capacitor vs radial Poisson-Boltzmann | 1e-5 (all nodes), within 1 % (thinned); 1–4 mV |
| 14 | Schottky diodes vs Crowell-Sze; contact resistivity vs Tsu-Esaki; Al ohmic on n⁺, rectifying on n⁻ | within 0.22 %; within 0.3–5 % over 8 decades |
| 15 | Defects: compensation, trap-limited lifetime, D_it swing, oxide charge, void, metal particle, numbers of states | exact … 1.25 % |
| 16 | Adaptive refinement vs finer meshes; sweep predictor | coarse diode 3.0 % → 0.04 %; same currents, 671 vs 829 iterations |
| 17 | Avalanche breakdown of Si p⁺/n junctions vs the ionisation integral and Baliga; 400 K; stored charge; short-base diode transit time; Early voltage and f_T extraction | BV within 0.2 % of the ionisation integral (1e16, 1e17 cm⁻³, 400 K), 3 % under Baliga; BV ×1.21 at 400 K; charge sums exact; transit time −3 %; V_A, f_T, β within 0.03 % |
| 18 | Material parameters and analysis: Si mobility vs Masetti (1e15–1e20, 300 and 400 K), 4H-SiC holes vs Schaffer, nᵢ and V_bi at 250/400 K, the 32-contact limit, NaN from bad getter indices, ideality factor (n = 1 and 1.7, series resistance, 250–400 K), V_th (linear and saturation), SS above a noisy floor | mobility exact; n within 0.15 %; V_th exact; SS 0.0003 % |
| 19 | MOSFET analysis: junction capacitance vs the depletion formula (0–10 V), MOS capacitor C/C_ox vs the exact low-frequency curve (accumulation to inversion), oxide field vs Gauss, C_o(tr)/C_o(er) of an analytic C(V), R_DS(on) slope and Joule shares of a resistor bar, VDMOS flowlines (stream function × width = drain current), VDMOS off-state capacitances (reciprocity, charge conservation), particles in a rotation and 3-D particles in a helix, SiC D_it band tail | C within 0.03 %; MOS C within 0.03 %; reciprocity 1e-6; flowlines exact (5e-8); Joule shares within 1.1 % |
| 20 | 4H-SiC c-axis anisotropy: n- and p-SiC bars along and across the c-axis, the c-axis on x and off, prism mesh, 10 µm drift layer | R ratios 0.83 / 1.15 exact (1e-6); R_on,sp 0.93 → 0.77 mΩ·cm² |
| 21 | 4H-SiC channel mobility: Coulomb term vs Uhnevionak's Eq. 26, interface charge N_C (oxide charge, fixed charge on oxide nodes, trapped charge), field-effect mobility of a long-channel NMOS, temperature, the 900 V template as a die | formula 1e-15; N_C exact; peak µ_FE 34.5 (measured 30-40), 12 at 1 MV/cm (10-20); I(400 K)/I(300 K) 1.8 at N_A 5e17; die 65 mΩ, ×1.47 at 150 °C (datasheet ×1.38) |
| 22 | Incomplete ionisation: neutral p-SiC (Al) and n-SiC (N, two sites) at 300/450 K vs closed-form neutrality, a p-SiC resistor, the section-4 junction at 1 kV, Si unchanged | 1e-15; R exact; field within 0.12 %; Si bit-identical |
| 23 | Doping profiles: Gaussian node values (both meshes), junction depth, dose, mask edge (peak/2, lateral junction), sheet resistance, the profile-free path, the diffused IRLZ44N-like cell | node values 2e-16; junctions within 0.1 nm; dose −0.37 %; R_sh +0.5 %; V_GS(th) 1.32 V (datasheet 1.0-2.0) |
| 24 | Results files and the short-channel grid: a template's device file builds the same mesh (tensor and prism), save → open → the solution (potential, current, sweep bit for bit), a differing mesh refused; five grid cells (planar 100/30, FinFET 30/12, GAA 12 nm) | resolve moves ψ by 7e-12 V in 2 Gummel iterations; verdicts as expected; DIBL planar/FinFET at 30 nm ×15, FinFET/GAA at 12 nm ×3.3 |
| 25 | Comparison grid and the bundled results: the 18 bundled short-channel cells (verdicts, light copies, fine vs normal mesh), Fill (doping along a row, Si → GaN), comparison files, a Si p⁺n diode's BV vs Baliga, the same diode in GaN, saved cells, stale results, light copies, theme colours | all 18 verdicts; SS fine/normal +0.1 %; BV 52.7 V vs 53.4 V (−1.4 %), E_max 0.40 MV/cm; GaN/Si BV ×19 |
| 26 | Transient: a constant source keeps the DC state; Kirchhoff on each contact's own flux with the displacement current; the charge through the anode during a reverse ramp against the hole charge the junction gives up; observed order of accuracy with fixed steps; Kingston's storage time of a long-base p⁺n diode (τ = 100 µs, I_R/I_F = 0.3, 1, 3); the PiN rectifier's η against frequency; the reverse-recovery template; stabilized cycles with a load capacitor: R_s + C ∥ R_p on a resistor (a Si bar, v_sat off) against the exact phasor solution, a slow mode (τ = 5 periods) found by the extrapolated search against plain cycling and the exact mean, the load on the Gummel path against the Newton path, the PiN rectifier into 1 µF ∥ 200 Ω by both searches; six moments of the reverse recovery put back into the core (the time slider) against their stored hole charge | DC 2e-8; Kirchhoff ≤ 3e-6 of the peak (median 1e-10); charge 1e-4; order 0.99 (backward Euler), 2.01 (BDF2); Kingston +1.1 / +0.9 / +2.7 %; η 1.000 / 0.895 / 0.270 at 1 kHz / 100 kHz / 1 MHz; phasor amplitude 2e-5, phase 5e-4°; mean V_C 1e-6 (7 cycles against 46), plain cycling's distance 8.6e-5 (tolerance 1e-4); Gummel = Newton to 6e-8; rectifier V_load 4e-5, ripple 3e-4 (12 cycles against 22); time slider 6e-14 |
| 27 | Coupled Newton (ψ, n, p) with the own sparse direct solver: the banded, sparse and one-z-layer paths agree, Newton = the Gummel loop at tight tolerances, the Jacobian (mobility derivatives) against the residual change, an open-base transistor, a 2-D transient | currents within 1e-9 between paths, 1e-6 against Gummel |
| 28 | BJT design grid: emitter crowding (one emitter / fingers / ballast), the Kirk effect against q·v_sat·N_C, V_A against the base doping and its price in β, f_T·BV_CEO against silicon's Johnson limit, the bundled results reproduced | centre/edge 0.014 < 0.17 < 0.69; f_T peak 6.3 < 11.5 < 13.6 GHz, light collector at 0.42 J_K; V_A ×7.5 for ×4 doping; 44 / 118 / 115 GHz·V (limit ~480); bundled cells exact |
| 29 | Circuit netlists: the netlist = the built-in series-R circuit, two ports (R split) and coupled ports (R across the device) = their one-port equivalents, an inductor against the built-in L, energy balance (Tellegen), a PWM motor drive's mean current and ripple, a motor's steady speed (mechanical model), a double-pulse test | 1e-9; 2e-7; 7e-7; I_RM, Q_rr 0.1 %; balance 1e-10; mean −1…+2 %, ripple 0.2 %; speed 1e-11; di/dt exact, Q_rr 91 % of the stored plasma |
| 30 | Switching with a gate driver (gate and drain both in the circuit): a MOSFET's gate charge and a double pulse against its DC characteristics, energy balance | Q_G = the DC states' difference (1e-6); Miller plateau −1.0 % (gate charge), −2.6 % (double pulse); E_on, E_off > 0; balance 1e-10 |
| 31 | Stabilized cycles of a netlist (a PWM motor drive) against plain cycling | mean current 2e-5, ripple 1e-6, diode power 2e-5; 11 cycles instead of 76 |
| 32 | The agent's `tune` (a PiN's drift doping for BV = 200 V) and `calibrate` (a diode's lifetime from its own I-V) | 198.4 V (−0.8 %), −0.17 % against the ionisation integral; τ recovered to 1e-6 |
| 33 | Band-to-band tunnelling: equilibrium, a uniform field against the closed form, the temperature coefficient of a tunnelling and an avalanche diode | 2e-16; +0.9 % at 2 V, ≤ 0.001 % at 4–8 V; −0.66 mV/K and +10.7 mV/K |
| 34 | Light: the generation against Beer-Lambert, a photodiode's photocurrent, a light pulse's charge, a solar cell's J_sc, V_oc and fill factor | exact (1e-9); −0.05 %; +0.8 %; −0.5 %; 1.1 mV; +0.002 |
| 35 | Terminal currents by weight functions: one current whatever the path to the bias point, the current inside the depletion region, a reverse leakage's floor | spread 2.5e-7 (contact flux 4e-5); 1e-7; floor 2e-6 of 2e-19 A |
| 36 | Trap dynamics: a mid-depletion trap after a filling pulse at 280/300/320 K, Arrhenius plot, the reverse current's DLTS tail, the slow limit, the Gummel path, steady states unchanged | e_n within 0.2 %; E_a 0.400 eV, σ_n +0.2 %; tail +0.5 %; 3e-10; 1e-4; exact |
| 37 | DC current drive and load lines against voltage-driven points; snapback of the BV_CES transistor by current and by arc length | 1e-8 V; V + RI = V_s to the current's floor; trigger +1 % of the voltage sweep's breakdown; traced back 2.5e-4, arc length 1e-3 |
| 38 | Small-signal AC: a long p⁺/n diode's admittance (G0 √(1 + jωτ) coth), the DC limit, Kirchhoff, reverse C against the quasi-static C and the depletion formula; MOS capacitor at 1 MHz (depletion, inversion against C_ox in series with ε/W, C_min, flatness, LF back near C_ox); NMOS g_m, g_ds, f_T, C_gg, C_gd; a deep level's admittance spectroscopy | DC limit 1e-4; Re Y within 1 %; Kirchhoff 1e-4; C_min within 3 %; f_T within 25 % of g_m/2πC_gg; G_p/ω peak at ω = 2.00 e_n |
| 39 | Fermi-Dirac statistics: F_1/2 and its derivative against quadrature, the inverse, Joyce-Dixon, the non-degenerate limit, an n++/n junction's built-in potential, a degenerate bar's current | 2e-14; 8e-15 kT; 4e-5; 6 µV; exact (1e-4 V); 1e-6 |
| 40 | Self-heating: a bar's uniform Joule heating against the exact parabola, a slab's R_th, a heat sink's R_th, κ(T) against the Kirchhoff-transform solution, κ → ∞, the energy balance of a diode and an NMOS, the feedback | 2e-11; exact; 1e-6; 3e-6; 1.5e-7 K; 1e-9; the heated I_D = the isothermal I_D at T_dev (1e-6) |
| 41 | Regressions of the 0.3.0 final round: the 4H-SiC PiN template swept from −1200 V into forward bias (no false convergence), the 1N4148 template's sweep to −113 V with impact ionisation, the self-heating templates' device temperatures and the runaway, runs back from past breakdown (the PN Diode from a failed −25 V to −5 V) and from a snapback's high-current branch (to 0 V) | every point converged (41 and 58 points); J(+4 V) 2.708e5 A/cm² (−0.001 %), rising from 2.5 V; leakage at −1200 V 9e-9 A/cm²; T_dev 384.3, 319.1, 303.2, 388.5 K (the descriptions' values), runaway reported; −5 V and 0 V reached |
| 42 | Fields, paths, implants (0.3.1): a p-n junction's peak field against the depletion approximation, the breakdown estimate from one solution, a straight path cut against the nodal values, implant dose with tilt, rotations and an anneal, a gate's shadow, the active limit, an open mask edge | −6.9 % (tol 25 %); 19.7 V (simulated 20.8 V); 2e-15 eV; dose within 0.7 %; 0.2 % of the dose in the shadow, 100 % beyond; 3e20 |
| 43 | Strain, hot carriers, 65 nm (0.3.1): a SiGe film's biaxial stress, piezoresistance at 100 MPa, the damage law and V_th extraction, the 65 nm NMOS / PMOS numbers, halo, liner and eSiGe, the energy-capped substrate current | σxx −1.621 GPa (exact), μ within 0.003 %; V_th 0.36 V, 517 µA/µm, halo +0.32 V, liner +4.7 %, eSiGe +18 %; I_sub/I_D 4.6e-6 |

## Device templates

The default bias is what **Run** solves; the sweep is what **Sweep** runs.
Currents are per simulated cell. Positive current flows into the device
through that terminal. y is depth: the top surface is y = 0 in every template.

| Template | What it shows | Default bias | Sweep |
|---|---|---|---|
| PN Diode | Textbook Si p-n diode (1e17 / 1e17, 500 nm each side; avalanche BV 20.8 V with impact ionisation on) | Anode 0.6 V: forward, current flows | Anode −0.8…+0.8 V |
| PIN Diode, GaAs LED | Textbook diodes | 0 V | Anode −1…+1 V, forward positive |
| Schottky | W/n-Si diode (W contact metal: φB 0.67 eV) | 0 V | Metal −1.5…+0.7 V |
| **Metal contacts: ohmic vs Schottky (Al)** | Two aluminium contacts on n-Si: on an n⁺ implant (1e20) electrons tunnel through the 3 nm barrier - ohmic; on the n⁻ layer (2e16) only thermionic emission is left - a Schottky diode | 0 V | Right contact −2…+0.5 V: 4 nA at +0.3 V (ideality 1.04), −0.06 pA at −0.3 V, rectification 6e4 |
| NPN / PNP BJT | Vertical BJT with p⁺ extrinsic base | V_BE 0.7, V_CE 2 V | Base (Gummel plot of all terminals) |
| **Lateral PNP (bipolar IC)** | Junction-isolated lateral PNP (µA741-style): emitter and collector ring side by side in the n-epi, 2 µm lateral base, n⁺ buried layer against the parasitic vertical PNP | V_EB 0.7, collector −2 V, substrate −5 V | Emitter 0.3…0.8 V: β 40-50 falling to ~30 at high injection, substrate current ~2 % of I_C (~14 % without the buried layer) |
| **SOI lateral NPN** | Symmetric lateral NPN in a 60 nm SOI film (IBM-style CMOS-compatible bipolar), 100 nm base contacted through a p⁺ poly extrinsic base | V_CE 1 V | V_BE 0.5…1.0 V: ideal collector current, β 16-17 |
| NMOS / PMOS | 7 nm oxide MOSFETs, L = 320 nm, V_th ≈ 0.6 / −0.52 V; MLDA + Lombardi on | V_GS = V_DS = ±1.5 V | Drain 0…±3 V |
| **CMOS Inverter (0.25um)** | Twin-well NMOS + PMOS with STI; gates on net `Vin`, drains on net `Out` | Vin 0 V, Out floating | Vin 0…2.5 V with Out floating: transfer curve, gain ≈ 21, V_M ≈ 1.06 V |
| **65nm NMOS / PMOS / CMOS inverter**, tensile-liner NMOS, eSiGe PMOS, strained inverter (0.3.1) | 65 nm planar CMOS from its process implants (halo, extensions, spacers, deep S/D, spike anneal), 1.9 nm SiON, L = 45 nm; strain from liners and SiGe (see *65 nm planar CMOS*) | V_G = V_D = ±1.2 V; inverters V_in = 0 | Transfer curve at V_D = ±1.2 V; inverters V_in 0…1.2 V, Out floating |
| **FinFET (bulk tri-gate)** | 22 nm class: 10 nm fin, L_g 30 nm, 0.5 nm SiO2 + 2.5 nm HfO2, metal gate on three sides | V_G = V_D = 0.8 V | Gate 0…0.8 V: SS 67 mV/dec, I_on 48 µA/fin, I_on/I_off 3e6 |
| **FinFET (tapered, rounded fin)** | The same FinFET with a tapered fin and rounded corners, on the triangular mesh | V_G = V_D = 0.8 V | Gate 0…0.8 V |
| **GAA nanowire FET (round)** | 10 nm Si wire, gate all round, triangular mesh | V_G = V_D = 0.7 V | Gate 0…0.7 V: SS ≈ 65 mV/dec |
| **SCE planar / FinFET / GAA, L = 100, 30, 12 nm** | The nine devices of the short-channel grid (Analysis → Short-channel effects): bulk planar, 8 nm tri-gate fin, 8 nm gate-all-around wire, same EOT 0.94 nm stack | V_G = V_D = 0.7 V | Gate 0…0.7 V (V_D = 0.05 V for DIBL) - see *Short-channel effects* |
| Gate leakage: 1.2nm SiO2 / HfO2 high-k NMOS, Fowler-Nordheim: 8nm SiO2 MOS | Gate tunnelling demonstrators | V_G 1 V | Gate current sweeps |
| **Defects: leaky p-n junction (particle, void, dislocation)** | 3-D p⁺/n diode of float-zone quality with a NiSi precipitate in the depletion region, a void and a decorated dislocation | 0 V | Anode −2…+0.6 V: leakage −1.4e-14 A from the precipitate alone; I(0.3 V) ×1900 (particle), ×12 (void), ×7 (dislocation) |
| **Defects: NMOS after irradiation (oxide charge + D_it)** | The NMOS after a total ionizing dose: +5e11 q/cm² oxide charge, D_it 5e11 cm⁻²eV⁻¹ | V_G 1.5, V_D 0.05 V | Gate 0…1.5 V: V_th 0.574 → 0.501 V, SS 83.9 → 92.9 mV/dec, I_off ×18 |
| VDMOS, LDMOS | Power MOSFETs | V_GS 10 / 5 V, V_DS 5 / 15 V | Drain output curve |
| IGBT | Planar field-stop IGBT (600 V class) | V_GE 15, V_CE 2 V | Collector 0…5 V |
| GaAs HBT | Vertical AlGaAs/GaAs HBT | V_BE 1.35, V_CE 2 V | Collector output curve |
| Si Solar, 4H-SiC PiN | 3 µm Si cell under AM1.5G (J_sc 17.8 mA/cm², V_oc 0.51 V, FF 81 %, η 7.3 %); kV blocking | 0 V | Forward / reverse |
| SiC JBS Diode | 4H-SiC JBS: Ti Schottky segments (1.1 eV) between ohmic p⁺ stripes | 0 V | −1200…+2 V |
| GaN HEMT | AlGaN/GaN polarisation 2DEG, Schottky gate | V_D 5 V | Drain 0…10 V |
| n-JFET | 0.8 µm channel between tied p⁺ gates | V_GS −0.5, V_DS 3 V | Drain 0…5 V |
| SiC / Si Trench MOS | Trench MOSFETs | on-state | Drain output curve |
| RW: 1N4148, 1N5819 (Mo barrier, φB 0.68 eV), 1N4733A, C4D | Rectifiers, Schottky, Zener (tunnelling + avalanche: 5.12 V at 49 mA, +0.022 %/K), SiC JBS (ideal Schottky contacts) | 0 V | Reverse to rating … forward (1N4148: +1…−113 V, just below its avalanche knee) |
| RW: BPW34, Ge 1550 nm photodiodes | PIN photodiodes under 1 mW/cm² at 850 / 1550 nm (0.55 / 0.83 A/W) | reverse bias | Anode sweep |
| RW: AlGaAs IR LED, PERC cell | DH emitter, thin-wafer PERC cell under AM1.5G (32.3 mA/cm², 0.60 V, 83 %, 15.9 %) | 0 V | Forward positive |
| RW: BC547 | Small-signal NPN | V_BE 0.7, V_CE 3 V | Base |
| **RW: PNP / NPN power BJT 250 V (MJ21193 / MJ21194)** | Audio power transistors with a comb emitter: a 3-D section (0.28 × 0.20 mm) of interleaved emitter and base-contact fingers on bus bars, 7 µm base, 30 µm collector drift (5e14); the section plane opens as a top view of the two combs | V_BE ∓0.75, V_CE ∓5 V (PNP negative) | Base ∓0.45…−0.85 / +0.80 V: hFE 44 (PNP) / 56 (NPN), falling at high current as the collector goes into quasi-saturation (PNP 17 at ~17 A, NPN 46 at ~33 A for a 5 × 5 mm die, ×450 the section). Heavy: ~30 s per point |
| **RW: Lateral PNP LDO 1 A (LM2940)** | One round-emitter cell (simulated as a quarter, triangular mesh) of the lateral PNP pass transistor of a bipolar LDO: 12.7 µm p emitter, 5 µm lateral base in 3e15 n-epi, p collector ring, n⁺ buried layer, base contact through an n⁺ sinker | V_EB 0.85, V_EC 2 V, substrate −5 V: 2.8 mA per emitter at β 25 | Collector: V_EC 2 → 0.05 V (dropout). Below ~0.2 V the transistor saturates: I_C −60 % at 0.05 V, base current ×4, substrate current ×10 |
| RW: IRLZ44N, superjunction 600 V, SiC 900 V (C3M) | Power MOSFETs in the on-state; the SiC part with its channel model (NO-annealed band-tail traps) and a die scaling (65 mΩ at 25 °C) | V_DS 1–2 V | Drain output curve |
| RW: IRLZ44N, diffused | The 55 V cell with diffused, self-aligned p-body and n+ source (doping profiles): channel ~0.55 µm, V_GS(th) ~1.3 V; A/B twin of the box version | V_GS 5 V, V_DS 2 V | Drain output curve |
| RW: IGBT 1200 V (IKW40N120) | Field-stop trench IGBT with a transparent collector | V_GE 15, V_CE 1.5 V | Collector 0…1.8 V |
| RW: GaN RF HEMT 28 V, GaN HEMT 650 V (GS66508) | RF HEMT; e-mode p-GaN gate | V_D 28 / 1 V | Drain / gate |
| RW: Thyristor 800 V (BT151) | 4-layer pnpn; latching near V_G ≈ 0.65 V | V_AK 2 V | Gate 0…1 V |
| **Transient: Si PiN reverse recovery (t_rr)** | 600 V PiN diode (10 mm², τ = 1 µs), Sweep page in Transient mode: 10 A, then the source ramps to −300 V through 1.9 Ω | Source 20 V | Transient: I_RM −11.1 A, t_rr 615 ns, Q_rr 3.44 µC - see *Transient* |
| **Transient: Si PiN rectifier vs frequency** | The same diode on a ±100 V sine through 10 Ω | - | Transient (3 periods of 100 kHz): η = 0.894 |
| **Transient: Si PiN half-wave rectifier with capacitor** | The same diode on a ±100 V, 100 kHz sine through 5 Ω into 5 µF ∥ 200 Ω, stabilized cycles | - | Stable after 15 cycles: V_load 79.0 V, ripple 0.92 V |
| **Circuit: double-pulse test, PiN as the DUT** | The same diode in a circuit netlist: 400 V, 100 µH load, a switch with 1 µs ramps, 100 nH stray, RC snubber | - | ~9.5 A at the second turn-on: I_RM −42.7 A at 184 A/µs, t_rr 197 ns, Q_rr 4.3 µC - see *Circuit netlist* |
| **Circuit: PWM motor drive, PiN freewheeling** | The same diode freewheeling a DC motor (R 0.5 Ω, L 200 µH, EMF 20 V) switched from 48 V at 20 kHz | - | Motor current 7.2 A mean, 3.0 A ripple |
| **Self-heating: …** (5) | Power MOSFET on-state (IRLZ44N-like), PiN at high forward current, NPN at a fixed V_BE on a good and on a poor heat sink, SOI LDMOS hot spot - see *Self-heating* | Run: the self-heated bias point | Isothermal output or Gummel curve |
| **BJT design: …** (12) | The devices of the BJT design grid (Analysis → BJT design): emitter crowding, Kirk effect, Early effect, breakdown vs speed - a plain design and two fixes each | V_CE 2 V | Gummel plot, output curve or open-base sweep - see *BJT design* |

Every template's description (Device page, Help → Template library,
`semiagent.py show`) has the same parts: a first line, then `Device` (what
it is made of), `Run` (what Run and Sweep do), `Look at` (the tabs that show
the point), `Expect` (the numbers this version gives), `Variants` (the A/B
templates), `Try` (one or two changes worth making), `Limits` (what the
model leaves out, and every warning of the physics check left in place) and
`Sources`.

For the blocking state of a power switch, set its gate to 0 V and sweep the
drain or collector to the rated voltage. The field distribution and E_max are
meaningful; switch on impact ionisation (Solver page) for the breakdown
voltage itself.

The group `BJT effects & breakdown (A/B variants)` - Kirk effect, emitter
current crowding, Early effect, Si avalanche diode, NPN BV_CBO / BV_CES / BV_CEO,
snapback - is
described in [BJT effects, breakdown and comparing designs](#bjt-effects-breakdown-and-comparing-designs).

## How the core works

The equations, the box method, the Scharfetter-Gummel flux, the solvers and
the time stepping, with pictures and animations: [PHYSICS.md](PHYSICS.md).
In short:

* **Meshes.** Every equation is assembled with the box method: 7-point
  stencils on the rectangular mesh, a general CSR graph (edge lengths, dual
  face areas, node volumes) on a prism mesh. The same Scharfetter-Gummel,
  Poisson, MLDA, Lombardi, tunnelling, metal-contact and trap code runs on
  both.
* **Poisson.** Damped Newton with line search; CG with a symmetric
  aggregation-multigrid preconditioner. Trapped charge and its derivative
  enter the Newton step.
* **Continuity.** Scharfetter–Gummel fluxes with band-modified potentials
  (heterojunctions, band-gap narrowing, quantum confinement, image-force
  band), solved in scaled form so densities spanning 40+ decades keep uniform
  relative accuracy; BiCGSTAB with a Petrov–Galerkin aggregation multigrid.
* **Coupling.** Solver page → `Solver`. `auto` (the default since 0.2.8):
  Newton's method on all three equations at once, on (ψ, n, p) of every
  node, wherever a direct solver fits the mesh - a quasi-1-D device (banded
  LU), a device that is the same along z, as the 2-D templates are (one
  z-layer's 2-D system is solved and its update applies to every layer; the
  check is made on the assembled equations, every iteration), or a small 3-D
  mesh. The sparse solver is the program's own: nested dissection of the
  grid (George 1973) and a multifrontal LU with partial pivoting in the
  fronts (Duff & Reid 1983). Steps are damped by Deuflhard's natural
  monotonicity test; near the solution the velocity-saturation mobility's
  dependence on the fields is in the Jacobian (quadratic convergence in a
  saturated channel), avalanche, tunnelling and the metal contacts are
  re-evaluated every iteration; the factorisation is reused while the
  updates shrink fast. A step where Newton fails is retried shorter, then by
  the Gummel loop. `gummel`: a Gummel map on (ψ, φₙ, φₚ) with Anderson
  acceleration (depth 12) - the only coupling up to 0.2.7, and still the
  solver of large 3-D meshes and prism meshes. `newton`: Newton only (a
  failure stops the solve). On the 2-D power templates `auto` runs DC sweeps
  5-25× and transients ~15× faster than the Gummel loop, and its result is
  the more accurate one: Newton's error falls quadratically, so its last
  update bounds it, while the Gummel loop stops on small updates of a linear
  iteration (IGBT on-state at the default tolerances: 3e-6 off for the
  Gummel loop, 4e-10 for Newton, from a solution at 1000× tighter
  tolerances).
* **Continuation.** Adaptive voltage steps; inside a ramp each step starts
  from the extrapolation of the last two. Steps that converge slowly (more
  than 25 iterations) are followed by 2.2× longer ones: there the iteration
  count is set by the Gummel contraction rate, not by the step length, so
  fewer, longer steps are cheaper (−24 % iterations over the default solves
  of the 47 templates of v0.1; e.g. the GaN RF HEMT 2.2× and the Si trench MOSFET 3.7×
  faster). MOS gates are ramped before the drain or collector.
* **Sweep predictor.** When a solve continues the previous bias change in the
  same direction - the next point of a sweep, or the secant steps of a
  floating terminal - it starts from the secant extrapolation (or
  interpolation) of the states before and after the previous solve instead of
  from the old state: an O(ΔV²) instead of O(ΔV) start, 20–30 % fewer Gummel
  iterations on typical sweeps and about half on the IGBT output curve, with
  the same results to ~1e-5.
* **Metal contacts.** Per contact node, the thermionic-emission exchange with
  the metal (Richardson velocity against the density in equilibrium with
  the metal) is implicit in the continuity matrix. The image-force barrier is
  a band modification (flat to x_m, then −q/16πεx, screened by the local
  Debye length) on the carrier pushed away by the field. Tunnelling: per
  contact-node column (60 nm along the normal), the Tsu-Esaki current with
  WKB transmission through the actual band, deposited at the classical
  turning point (linearly between the two nodes around it). A velocity-
  saturation taper switches saturation off for motion across the barrier.
* **Deep levels.** Every trap species is a level (type, energy, σₙ, σₚ); a
  node carries any number of species with their densities. SRH through each
  level with n₁ and p₁ from its energy (relative to Ec, Ev or midgap),
  occupancy f = (cₙn + cₚp₁)/(cₙ(n+n₁) + cₚ(p+p₁)), charge −N_t f (acceptor)
  or +N_t (1−f) (donor), and the derivatives for Poisson's Newton step and the
  continuity matrices. Ohmic contacts use the neutral potential including
  the trapped charge.
* **Adaptive mesh refinement** (Python, `amr_run`): the indicator described
  above, new mesh lines, the old solution moved onto the new mesh by
  tri-linear interpolation (`api3_get_state` / `api3_set_state`), and a
  resolve without a bias ramp.
* **Impact ionisation.** At every semiconductor node G = (α_n|J_n| +
  α_p|J_p|)/q with the node currents from the face fluxes and F = |E·J|/|J|
  (the field along each current), updated every Gummel iteration as an
  explicit source of both continuity equations and of the floating-region
  balance; Chynoweth α with the optical-phonon temperature factor.
* **Band-to-band tunnelling** adds to the same generation: the field factor
  at the node, the quasi-Fermi levels of the path's two ends interpolated
  (tri-linearly, semiconductor nodes only) at x ∓ (E_g/2F) u on the box mesh,
  from the local gradients on a prism mesh.
* **Light.** `api3_set_gopt` takes the generation at full light per node
  (computed in `semioptics.py`) and returns the pairs made per second;
  `api3_set_light` scales it (a transient's light pulse). It is a fixed
  source in the same generation array, left out of the avalanche
  convergence test.
* **Trap dynamics** (model bit 11): every trap entry keeps its occupancy at
  the held time levels; at the new level f = (dt (c_n n + e_p) − a₁ f₀ −
  a₂ f₁)/(a₀ + dt S), S = c_n n + e_n + c_p p + e_p - the BDF formula, local
  per node - with its n and p derivatives in the node's Poisson and
  continuity rows (`trap_dyn`, both solver paths); the accepted level's f is
  kept (`trap_push`), and its error, relative to min(f, 1 − f) (floor
  0.01), joins the step control's.
* **DC with a circuit.** `api3_dc_circuit(drv, G, S)` solves the device with
  the terminal's voltage as an unknown and G V + I = S (the transient's
  bordered Newton, DC): current sources (G = 0), load lines, and the
  perpendicular lines of arc-length continuation (`run_sweep_circuit`,
  `run_sweep_arclength`). There the avalanche generation's derivatives
  (`ii_node_d`: α(F)|J| per node, through the face fluxes of the node and
  its six neighbours and the field along J) are in the Jacobian, and the
  terminal's voltage counts as converged to the resolution its current's
  floor allows.
* **Stored charge.** `api3_carrier_sums` returns Σn dV and Σp dV; every sweep
  point records them (the quasi-static f_T).
* **Transient.** The time derivatives of the carrier densities by BDF1/BDF2
  on variable steps (a storage term in every box but the contact nodes'),
  Poisson at every instant, and a terminal current made of the conduction
  current and the displacement current dQ/dt of the electrode's charge
  (Gauss's law, the same BDF formula, so Kirchhoff holds at every step).
  The step follows the local truncation error (Milne's device, `rtol`);
  BDF1 for the steps after a corner of the input. A time level is one
  nonlinear solve: Newton on all of (ψ, n, p) with a banded LU on
  quasi-1-D and small 2-D meshes - the driven terminal's circuit (series
  R-L, a current source, a load C ∥ R_p) one more unknown - and elsewhere the
  Gummel loop with the storage terms (the circuit by a secant on the
  terminal's voltage). Traps and dopant ionisation are quasi-static. A
  moment put back from the time slider or a results file keeps its own
  quasi-Fermi potentials, also where a stored plasma's lie outside the
  terminals' voltages.
* **Stabilized cycles.** Cycle after cycle until the state at a cycle's end
  (currents and charges of the contacts, terminal and load voltages, the
  stored electron and hole charge) repeats the one at its start, and so does
  the estimated distance d ρ/(1−ρ) to the periodic state; a load capacitor's
  voltage at the cycle ends is extrapolated to its limit (Aitken's Δ²) when
  its changes shrink geometrically, and the cycles after the jump verify it.
* **Maximum principle, floating regions, mobility, recombination, MLDA,
  Lombardi, gate tunnelling, stop/progress, terminal currents:**
  quasi-Fermi potentials clamped to the span of the terminal voltages, a
  balance step for floating quasi-neutral regions, Masetti (Si) and
  Caughey-Thomas (other materials) mobility with velocity saturation,
  incomplete ionisation (4H-SiC: N_D⁺, N_A⁻ from Boltzmann occupancy of the
  dopant levels in Poisson's equation, the neutral contact values and the
  start, their ψ-derivatives in the Newton matrix), the
  4H-SiC channel model (Lombardi terms with Uhnevionak's parameters plus
  Coulomb scattering on the interface charge N_C of the nearest interface
  node - fixed charge plus the charged trap states there, per interface area
  - with n from the reference quasi-Fermi potentials) (4H-SiC:
  the low-field mobility of edges along the c-axis scaled by μ∥/μ⊥, on the
  prism mesh the tensor projected on each edge), SRH τ(N) + Auger + radiative, Klaassen BGN, MLDA
  per-valley DOS cut at interfaces, Lombardi surface mobility, Tsu-Esaki/WKB
  gate tunnelling, cooperative stop, Kirchhoff-exact terminal currents with
  a round-off resolution floor.
* **Terminal currents by weight functions** (steady states): for a weight
  w that is 1 on a contact's nodes and 0 on every other contact's, the
  contact's current is Σ over the edges of J_ab (w_a − w_b) (minus the gate
  tunnelling injected at interface nodes, weighted by w) - exact for a state
  that conserves the total current at every node. The w used solves
  ∇·(σ∇w) = 0 with σ ∝ n + p, so it is flat in the quasi-neutral contact
  regions, where the edge fluxes are small differences of huge drift and
  diffusion terms, and falls across depleted regions, where few carriers
  carry the current accurately (one PCG solve per carrier contact, the
  Poisson multigrid). A terminal takes this current where it agrees with the
  contact-face flux within that one's floor, and keeps the contact flux
  (its floor raised to the disagreement) where it does not - under strong
  generation (light) the solver's residuals at interior nodes outweigh the
  contact region's round-off. With impact ionisation or band-to-band
  tunnelling on, the contact fluxes stay (near breakdown the tiny floors held
  an open-base transistor's floating base to a balance its solve could not
  meet). `SEMISIM_WCUR=0` switches it off.

## Limitations

* **Impact ionisation is local** (the field at each node - no dead space, no
  energy relaxation): high-field regions shorter than ~100 nm break down at
  too low a voltage. Near breakdown the Gummel iteration fails, so the
  breakdown voltage comes from the current's runaway; snapback is traced by
  driving the terminal with a current or along the curve (Sweep page →
  `Drive`), but isothermally - no second (thermal) breakdown, no avalanche
  ruggedness. The runaway shows only
  when the leakage it multiplies lies above the current resolution: in very
  small cells with long lifetimes, shorten the background lifetime (Solver
  page, τ0) - it raises the leakage, not the breakdown voltage. No
  coefficients for Ge, InP and the alloys. Off by default (Solver page).
* **The silicon ionisation coefficients** are fitted for 1.75–6e5 V/cm: an
  abrupt Si junction at 1e17 cm⁻³ breaks down at 14 V here against about 11 V
  in the classical curves (Sze & Gibbons); at 1e16 cm⁻³ the 52 V agree with
  the literature.
* **Band-to-band tunnelling is local** (the generation sits at each node's
  field, not spread along the path) and generation only (no forward tunnel
  current: an Esaki diode has no peak and valley), without phonon- or
  trap-assisted tunnelling; silicon's parameters are measured, the other
  materials' scaled from them. With avalanche on, the local ionisation model
  (no dead space) multiplies too much in junctions thinner than ~50 nm, so a
  2-3 V Zener's temperature coefficient comes out near −0.03 %/K where real
  ones show −0.05 to −0.08 %/K.
* **A fixed voltage at the avalanche knee does not converge**: the
  generation is lagged in both solvers, so where the multiplication runs
  away (M → ∞) they stall - a voltage step past the knee lands on the
  space-charge-limited branch. Breakdown sweeps end a few volts below the
  knee (the 1N4148 template) or drive a current (the PN Diode's `Trace
  breakdown`).
* **Metal contacts on SiC JBS diodes**: with thermionic emission and barrier
  tunnelling on, the C4D template's reverse sweep stalls near −3.6 V, so the
  template uses ideal Schottky contacts (to be fixed in 0.3.1).
* **Currents near avalanche** are converged to their resolution floor; when
  the multiplied current is below ~1e-16 A per cell it can still move by a
  few per cent between solves (the floor in the results says by how much).
* **Fermi-Dirac statistics are a switch (off by default); incomplete ionisation in 4H-SiC only.**
  Off, degenerate n++/p++ layers, GaAs above ~4e17 cm⁻³ and HEMT channels are
  approximate; on, the degeneracy is a factor of the densities of states (no band
  non-parabolicity), double-counted in part with band-gap narrowing, and a large
  degenerate device solved by the Gummel loop alone can stall (the LM2940 template
  at ~40 mV). Incomplete ionisation (Solver page, on
  by default) covers 4H-SiC (N on its two sites, Al) in steady state; there
  is no Mott transition, so n+/p+ SiC stays partly ionised. p-GaN (Mg) and
  the other materials are fully ionised (p-GaN is far too conductive).
* **No negative differential mobility.** GaAs and InP electrons saturate
  smoothly at v_sat (no transferred-electron peak, no Gunn effect): short
  GaAs/InP channels carry 2–3× too little current near the peak field.
* **Temperature.** Silicon's saturation velocity follows Canali et al.; the
  other materials keep their 300 K saturation velocity, and the SiC and GaN
  Auger and ionisation coefficients do not depend on temperature. Silicon's
  nᵢ is 1.07e10 cm⁻³ at 300 K (Green's densities of states), 11 % above the
  modern 9.65e9: saturation currents are ~23 % higher.
* **Small-signal AC** (since 0.3.0) runs on the rectangular mesh only and has no
  parasitics outside the simulated cell (pads, leads). The I-V tab's f_T of a BJT sweep
  is still the quasi-static charge-control estimate; the AC tab's is the real one.
* **Light is Beer-Lambert along one axis:** no reflections inside the device,
  no interference or light trapping (texture, back reflector), no
  free-carrier absorption, one pair per photon; absorption data for Si, GaAs
  and Ge only (other materials stay dark); AM1.5G's photons beyond 2000 nm are
  left out.
* **Quantum confinement is MLDA only** (no subband energies); heterostructure
  2DEGs stay classical. MLDA ends abruptly where a face gate ends, which makes
  subthreshold currents of short MOSFETs mesh-sensitive (refine uniformly to
  check; adaptive refinement does not fix a model discontinuity).
* **Gate tunnelling:** no image-force lowering in the oxide, no trap-assisted
  tunnelling, no valence-electron tunnelling.
* **Metal contacts:** one barrier height per metal/semiconductor pair (real
  barriers vary by ±0.1 eV with preparation - override with φm); no
  interfacial layer, no thermionic emission at heterointerfaces (an abrupt
  HBT therefore has a low β).
* **Defects:** trap dynamics in transients and small-signal AC (steady states and
  the quasi-static C-V keep the steady-state occupancy); no field-enhanced emission (Poole-Frenkel,
  trap-assisted tunnelling); a metal particle carries no current through
  itself (one spanning a junction does not short it); dislocations are not
  conducting pipes. Capture cross sections are literature values with large
  scatter.
* **Drift-diffusion transport.** No ballistic transport, strain or
  remote-phonon scattering; Lombardi has Si parameters, and 4H-SiC
  electron parameters with Coulomb scattering (see below).
* **Self-heating is phase 1** (since 0.3.0): the bias point only, one device
  temperature for the electrical models, no Peltier/Thomson heat, no thermal
  transients, rectangular mesh only; the package and the die's lateral spreading
  belong in the sink's R_th.
* **Not modelled:** field plates. Sweeps and transients are isothermal; a circuit netlist holds one simulated device on at most
  four circuit nodes; a large 3-D mesh or a prism mesh runs on the
  Gummel loop (minutes to hours); hard switching of a 2-D device takes minutes - hours if the circuit
  rings undamped (give the stray inductance a snubber: the time steps follow every cycle). The C-V sweep's
  quasi-static capacitances (no frequency set) split a conducting channel's charge between
  source and drain approximately; set a frequency for the small-signal values.
* **SiC MOSFET channels.** The surface model (the Lombardi switch: surface
  phonons, roughness and Coulomb scattering on the interface charge) is
  checked against measured field-effect mobilities of NO-annealed Si-face
  devices (peak 30-40, 10-20 cm²/Vs at 1 MV/cm), not fitted to a process:
  roughness and Coulomb parameters vary between oxides (the thesis's 25.5 nm
  set gives about 3× the mobility). The Coulomb term needs the interface
  charge in the device (band-tail traps on the Defects page, oxide charge)
  and sees the nearest interface only. Hole channels and other crystal
  faces ((11-20) trench sidewalls conduct about 2× better) have no
  parameters of their own.
* **Anisotropic mobility: 4H-SiC's low-field mobility only.** Electrons are
  1/0.83 = 1.20× faster along the c-axis, holes 1/1.15 = 0.87× (Burin et al.
  2024; the material data are the in-plane values, and the maps show them).
  Velocity saturation and impact ionisation stay isotropic, GaN and the
  other materials are isotropic, and the c-axis lies along x, y or z (no
  4° off-cut).
* **Doping profiles are analytic.** Gaussian or erfc profiles through a
  rectangular mask window on one face of the domain, added to the uniformly
  doped regions: no process simulation (no segregation at oxides, no
  oxidation-enhanced or concentration-dependent diffusion, no channelling
  tails).
* **Adaptive mesh refinement** works on the rectangular mesh only; a new line
  runs through the whole device. It resolves what the indicator sees
  (space charge, band bending, quasi-Fermi curvature); quantities that hinge
  on something else are not improved.
* **Low-current accuracy.** Since 0.2.9 steady-state currents come from
  weight functions (How the core works): a forward diode's current at
  4e-4 A/cm² is the same to 2e-7 whatever bias path led there (the flux
  through the contact faces, used before, varied by 3e-5), and a reverse
  leakage of 1e-19 A per cell carries a floor of 2e-6 of it (before: a
  quarter). Under strong light the contact flux is kept where the two
  disagree; transients use the contact fluxes plus the displacement
  current. Currents near the resolution floor are good to about 0.1–1 %,
  and below it they are noise (the GUI marks them).
* **Limits.** At most 32 contacts and 16 different materials (gate-stack and
  defect materials count); more gives an error.
* **Speed.** With the coupled Newton method (`auto`) the 2-D templates
  solve in seconds: the 1200 V IGBT's bias point in ~18 s and its output
  sweep to 4 V (41 points) in 27 s; the trench MOSFETs and the superjunction
  converge over whole output curves (Si trench to 10 V, SiC trench and the
  superjunction to 15 V: 30-40 points in ~16 s). The Gummel loop (`gummel`,
  large 3-D meshes, prism meshes) is slow under strong high-level injection
  (the 1200 V IGBT 2–3 min at its default bias on two cores) and stops
  converging in a few high-current regimes (the 1200 V IGBT near
  V_CE ≈ 2 V; trench MOSFETs at full gate drive beyond V_DS ≈ 3–7 V; the
  superjunction beyond V_DS ≈ 5 V); there the SiC MOSFET templates' output
  sweeps (channel model with trapped interface charge) take several minutes.
* **Memory.** About 760 bytes per node (a prism mesh about 30 % more). The GUI
  refuses meshes larger than 80 % of the free RAM.
* **Triangular mesh.** A 2-D triangulation extruded along one axis, not a
  general tetrahedral mesh.
