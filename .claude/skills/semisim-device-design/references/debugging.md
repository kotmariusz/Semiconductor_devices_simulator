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
| IGBT / thyristor forward blocking, open base (BV_CEO) does not converge | a floating region between two blocking junctions (the open-base case) - a known limit of the Gummel loop | `check` flags it; try `tau0=1e-7`, small steps; contacting the region gives the field picture; a coupled Newton solver is planned |
| `RW: SiC MOSFET 900V (C3M)` blocking fails near 75 V | built for the on-state: its thin p-body punches through | use a deeper / heavier p-well variant for blocking |
| Short MOSFET subthreshold current changes with the mesh | MLDA (quantum confinement) ends abruptly at the gate edge | refine uniformly (`--scale-mesh`), compare; adaptive refinement cannot fix a model discontinuity |
| Currents look like noise | below the resolution floor (`floor` columns) | larger cell (Lz), shorter `tau0` for leakage, or read densities only where resolved |
| "Ohmic" metal contact rectifies | metal on lightly doped semiconductor with the metal-contact model on | n⁺/p⁺ (≥1e20) layer under it, or an ideal contact (no metal) |
| BV far above the 1-D estimate | a coarse step read a stall as breakdown | finer steps near BV |
| BV 10-50 % below the 1-D estimate | junction curvature at edges, a narrow region, the mesh | expected for unterminated planar junctions; refine to confirm |
| Very slow run | node count (check reports it); prism meshes ~30 % more memory | coarser 2-D section first; never two solver processes at once on 2 cores |
| Results file will not open | the mesh built from the device differs from the one solved (an edit after the run) | re-run, or reopen the device that made it |

## Mesh confidence

Key numbers must not move by more than a few % on a finer mesh. `derive DEV --scale-mesh 1.5`
then `run` and compare params.json, or `run --amr` (adaptive refinement on the rectangular
mesh: splits intervals where potentials bend by more than kT/q). `check` warns when a
junction has ≤ 1 mesh line across its zero-bias depletion layer.

## Known limits of the program (Help → Limitations)

- Impact ionisation is local (no dead space): high-field regions shorter than ~100 nm
  break down too early; snapback and second breakdown are out of reach.
- No band-to-band tunnelling (Zener, GIDL), no optical generation, no self-heating, no
  small-signal AC (f_T is quasi-static), Boltzmann statistics, MLDA only (no subbands),
  drift-diffusion only (no ballistic transport), no field plates.
- Traps are steady state (no current collapse or hysteresis); capture cross sections have
  ~10× literature scatter.
- Transients: one driven terminal (source + series R, L, or a current source), isothermal;
  a 2-D/3-D mesh runs on the Gummel loop (minutes) - a transient that stops with step
  failures needs a looser `--rtol` or a gentler source edge (`--rise`).
- Adaptive refinement: rectangular mesh only. Prism mesh: no face-current flowlines.
- Low currents are good to ~0.1-1 % near the resolution floor; below it they are noise.
- Memory ~760 bytes per node; the GUI refuses meshes above 80 % of free RAM.
