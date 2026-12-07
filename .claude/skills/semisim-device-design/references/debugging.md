# Debugging SemiSim 3D runs

Start with `python3 semiagent.py diagnose DEVICE [--sweep]`: it runs the physics check,
then the bias point as it is, then one remedy at a time (smaller steps, gates first, each
model switched off in turn, looser tolerances, a 1.5× finer mesh, τ0 = 1e-7 s) and names
the first that works, with the `derive` command that applies it. Then read this table.

## Symptoms

| Symptom | Likely cause | What to do |
|---|---|---|
| Bias point NOT CONVERGED, large forward bias or gate + drain both high | one continuation from equilibrium is too far | sweep up to it (the sweep's continuation predictor converges), or `diagnose` (small steps / gates first) |
| Sweep stops after two failed points with impact ionisation on | avalanche breakdown reached - expected | read BV in params.json (`BV`, `BV_how`); steps ≤ BV/40 for a clean value |
| Wide-gap (SiC/GaN) blocking sweep stalls, current still below the floor | breakdown shows only as a stall (no carriers to multiply) | `BV_stall` in params.json; refine the steps there; a shorter `tau0` lifts the leakage above the floor |
| Points fail at high current (> ~1e3 A/cm²) | strong high injection: Gummel converges slowly | stop the sweep earlier or use smaller steps; accept fewer points there |
| Isolated failed points in a smooth curve | step too large for the continuation | more points |
| IGBT / thyristor forward blocking, open base (BV_CEO) does not converge | a floating region between two blocking junctions with almost no current (the open-base case): the Gummel loop stalls and the coupled Newton's Jacobian is nearly singular there | `check` flags it; try `tau0=1e-7`, small steps; take the blocking voltage from the same drift region in a diode or a MOSFET; contacting the region gives the field picture |
| `RW: SiC MOSFET 900V (C3M)` blocking fails near 75 V | built for the on-state: its thin p-body punches through | use a deeper / heavier p-well variant for blocking |
| Short MOSFET subthreshold current changes with the mesh | MLDA (quantum confinement) ends abruptly at the gate edge | refine uniformly (`--scale-mesh`), compare; adaptive refinement cannot fix a model discontinuity |
| Currents look like noise | below the resolution floor (`floor` columns) | larger cell (Lz), shorter `tau0` for leakage, or read densities only where resolved |
| "Ohmic" metal contact rectifies | metal on lightly doped semiconductor with the metal-contact model on | n⁺/p⁺ (≥1e20) layer under it, or an ideal contact (no metal) |
| BV far above the 1-D estimate | a coarse step read a stall as breakdown | finer steps near BV |
| BV 10-50 % below the 1-D estimate | junction curvature at edges, a narrow region, the mesh | expected for unterminated planar junctions; refine to confirm |
| Very slow run | node count (check reports it); prism meshes ~30 % more memory | coarser 2-D section first; never two solver processes at once on 2 cores |
| Transient stops with step failures | a source edge or a switch too abrupt for the step control; an undamped LC rings | a gentler edge (`--rise`), a looser `--rtol`; give the stray inductance a snubber |
| `ac_ok` false, or AC refused | a frequency did not converge; a prism (triangular) mesh | read the converged frequencies only; AC needs the rectangular mesh |
| `self_heating.ok` false (`why` says which solve) | the bias point at the heated temperature, or the heat map, did not converge | make the isothermal bias point converge first (`diagnose`); a T_dev far above 450 K is outside the models' fitted range - check the sinks' R_th |
| `self_heating.runaway` true | the device temperature passed T_amb + 600 K, or three passes in a row each heated it more (`runaway_why`; loop gain above 1) | a real runaway, or a tiny cell given a die's R_th per area: check the sinks |
| Results file will not open | the mesh built from the device differs from the one solved (an edit after the run) | re-run, or reopen the device that made it |

## Mesh confidence

Key numbers must not move by more than a few % on a finer mesh. `derive DEV --scale-mesh 1.5`
then `run` and compare params.json, or `run --amr` (adaptive refinement on the rectangular
mesh: splits intervals where potentials bend by more than kT/q). `check` warns when a
junction has ≤ 1 mesh line across its zero-bias depletion layer.

## Known limits of the program (Help → Limitations)

- Impact ionisation is local (no dead space): high-field regions shorter than ~100 nm
  break down too early. Snapback is traced by a current-driven or arc-length sweep, but
  isothermally: no second (thermal) breakdown.
- Band-to-band tunnelling is local and generation only (no Esaki peak and valley); with
  avalanche on, junctions thinner than ~50 nm multiply too much.
- Fermi-Dirac statistics (switch, 0.3.0): no non-parabolicity, incomplete ionisation stays
  Boltzmann; with band-gap narrowing on, part of the degeneracy is counted twice.
- Self-heating is phase 1 (0.3.0): the bias point only, one device temperature for the
  electrical models, no thermal transients (Z_th), rectangular mesh only; sweeps and
  transients stay isothermal.
- Small-signal AC: rectangular mesh only; no parasitics outside the simulated cell.
- Light: Beer-Lambert along one axis, no reflections or light trapping inside the device;
  absorption data for Si, GaAs and Ge only.
- Traps: their dynamics show in transients and AC (`trapdyn`); steady states and the
  quasi-static C-V keep the steady occupancy; no field-enhanced emission; capture cross
  sections have ~10× literature scatter.
- Transients: isothermal; a circuit netlist needs the coupled Newton (quasi-1-D, 2-D) and
  holds at most four device nodes; a large 3-D mesh runs on the Gummel loop (minutes).
- MLDA only (no subbands), drift-diffusion only (no ballistic transport), no field plates.
- Adaptive refinement: rectangular mesh only. Prism mesh: no face-current flowlines.
- Low currents are good to ~0.1-1 % near the resolution floor; below it they are noise.
- Memory ~760 bytes per node; the GUI refuses meshes above 80 % of free RAM.
