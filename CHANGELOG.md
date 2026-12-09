# Changelog

## 0.3.1 (2026-12-09) - plots you can zoom; fields on planes and along paths; process implants, strain and hot carriers; 65 nm planar CMOS

- Plots: the face-contact bars on the maps stay inside the plot after a zoom
  (up to 0.3.0 they were drawn unclipped and floated over or under the next
  plot). The electric field is computed per material (an oxide keeps its own
  field, eps_Si/eps_ox times the silicon's) and every material's critical
  field is known: from the ionisation integral of the solver's own
  coefficients for the semiconductors (it depends on the doping), from
  McPherson's thermochemical field for the insulators.
- Field & Mobility tab: an in-plane map (|E|, log10|E|, E / E_crit, the
  mobilities) with arrows and field lines, the field's components and the
  dashed critical field on the line plot; the 3D Slicer shows |E|, its
  components and E / E_crit.
- Contour lines on every map (the Lines menu): junctions, depletion edges
  (n + p = |N_net| / 2), equipotentials, iso-lines of the quantity shown -
  on the Structure, Current, Field, Bands and Slicer maps.
- Cuts along a path: the Bands, Current and Field tabs take a path you click
  on a map (or type, Points…) - straight segments or a smooth Catmull-Rom
  curve through the points - and plot along its length; the path is saved
  with the device. `semiagent.py cut DEVICE --path 'x,y,z; ...'` writes the
  bands, densities and the field along a path to a CSV.
- Structure tab: the net doping as a map (implants included) with the
  junction lines; hover reads the doping. Results tab: one line with the peak
  field, its share of the critical field, the ionisation integral along its
  field line and a breakdown estimate from that one solution (the line's
  field scaled like an abrupt junction's depletion layer: 19.7 V from 5 V
  reverse on the PN Diode, 20.8 V simulated).
- Process implants (Regions page → Implants; device files: `implants[]`
  with `species, energy, dose, tilt, rot, nrot, masks, sig_l, ann_T, ann_t,
  ann_f`): an ion (B, BF2, In, P, As, Sb), its energy and dose give the
  projected range and straggles (a range table, approximate: within ~15-20 %
  of SRIM - type the profile by its peak and depth for exact numbers); the
  beam tilts (a tilted ion that stops at depth d entered d tan(tilt) back),
  turns in 1, 2 or 4 rotations, and is shadowed by mask boxes such as the
  gate stack (h tan(tilt)) - a halo reaches under the gate edge, the far
  side stays in the gate's shadow. An anneal adds 2 D t to every variance
  (Fair's diffusivities) with a reflecting surface; recipe implants of one
  species are capped at its electrically active limit (As 3e20, B 2e20,
  P 5e20, Sb 1e20, In 8e17 cm-3). A mask edge on the cell boundary is open
  (the gate runs on).
- Strain: process layers above the silicon (Regions page → Layers: nitride
  liners, spacers, the poly gate; mechanical only) and SiGe regions (a Si
  region with a Ge fraction: its valence-band offset 0.74 x eV and its
  lattice mismatch). An elastic solver (cubic Si rotated to the device's
  [110] channel, isotropic films, plane strain for a 2-D section; about a
  second) gives the stress at every node; typed stress (σxx, σyy, σzz) is
  the override. The stress sets each axis' low-field mobility
  (piezoresistance, Smith 1954, saturating: x1.8 electrons, x3 holes at
  most) and shifts the bands (deformation potentials: the six Δ valleys,
  the two top valence bands, Boltzmann averages). The 3D Slicer shows the
  stresses, the mobility factors and the band shifts.
- Hot carriers (Analysis → Hot carriers: gate current and ageing;
  `semiagent.py hot DEVICE [--age T1,T2,..]`): the lucky-electron gate
  current (Tam, Ko and Hu 1984: image-force and oxide-field lowered
  barrier, the energy-relaxation length, redirection, the oxide's
  scattering) over the channel, with the carriers' energy relaxing along
  it and capped at the potential drop they crossed; a substrate-current
  estimate; hot-carrier ageing (Hu et al. 1985: interface traps
  dN_it = K [t I_D/W exp(-3.7 eV / q λ E)]^n placed under the gate, the
  monitor transfer curve solved again after each stress time; ΔV_th, Δg_m
  and the lifetime to 50 mV / 10 %). K and n are process numbers: fit them
  to your measurements.
- Six 65 nm planar CMOS templates built from their process (halo B or P
  tilted 30° in four rotations, extensions, spacers, deep source/drain,
  one spike anneal): NMOS (517 uA/um, V_th 0.37 V, DIBL 51 mV/V), PMOS
  (356 uA/um), a CMOS inverter (V_M 0.60 V), an NMOS under a tensile
  nitride liner (+5 % on-current), a PMOS with embedded SiGe (+18 %) and the
  inverter with dual stress liners and eSiGe - each with an A/B variant
  (without the halo, the liner, the SiGe, the strain). Analysis → Halo: V_th
  roll-off - the NMOS at five gate lengths with and without its halo (the
  reverse short-channel effect: V_th 0.29 → 0.40 V from 130 to 30 nm with
  the halo, 0.12 → 0 V without), results included.
- Fixed: the Layers page's strain row could not be laid out (Tk refused to
  mix grid and pack).
- validate.py sections 42 (fields, paths, implants) and 43 (strain, hot
  carriers, the 65 nm templates): 439 checks in 42 sections, 536 with the
  templates; the GUI smoke test and the agent test cover the new parts.

## 0.3.0 (2026-12-07) - small-signal AC and high-frequency C-V; Fermi-Dirac statistics; self-heating (phase 1); failed runs plain to see

- Small-signal AC (Sweep page → `Small-signal AC`, the AC tab; device files:
  `ac`; `semiagent.py ac DEVICE --in T [--out-terminal T] --f0 --f1 --ppd [--sweep T:V0:V1:N]`): the
  admittance matrix Y(f) of the device at its DC bias, from the coupled
  Newton system linearised at the steady state, (J + jωC) δx = b (the
  sinusoidal steady-state analysis of Laux 1985). Every model the Newton
  Jacobian lags (field-dependent mobility, tunnelling, the metal contacts,
  avalanche) enters through an exact sparse finite-difference matrix of its
  own (coloured columns), so the small-signal equations are the derivative
  of the DC equations; GMRES with a complex direct preconditioner (the
  program's sparse LU with six real unknowns per node) converges in 4-7
  iterations up to 1 THz. Factors are reused across frequencies, the setup
  across calls. From Y: f_T (|h21| = 1), f_max (Mason's U = 1), g_m, g_ds,
  C_gg, C_gd, C_in, C_rss and C(f), G(f) of a one-port. About 1.6 s per
  frequency on the 3-D NMOS template. With trap dynamics on, the deep levels
  answer at their own rates: C and G disperse with frequency (admittance
  spectroscopy, the conductance method).
- High-frequency C-V: a sweep's `Capacitances (C-V)` takes `at f (Hz)` (device
  files: `sweep.capf`; `semiagent.py run --cap --cap-f HZ`): the capacitance
  matrix at every point from small-signal AC at that frequency instead of
  quasi-statically - an MOS capacitor's inversion layer no longer follows
  at 1 MHz, so C stays at its minimum (C_ox in series with the depletion
  layer) in inversion. The C-V panel's title (and the agent's `iv.png`)
  names the frequency.
- Fermi-Dirac statistics (Solver page; `solver.fermi_dirac`; off by
  default): n = N_c F_1/2(η), p likewise. F_1/2, its derivative and its
  inverse from a table with Hermite interpolation (relative error ~1e-14
  against quadrature on η = −10…20). The degeneracy enters as a factor
  γ = F_1/2(η)/e^η of the effective densities of states: the
  Scharfetter-Gummel flux carries it as a band parameter (the generalised
  Einstein relation), the Poisson, equilibrium and metal-contact
  equations use the exact densities, and the Newton Jacobian has the
  derivatives. An n++/n junction's built-in potential is exact; degenerate
  templates move by 0.1-1 % (the NMOS's I_D +0.2 %, the GaAs HBT's
  collector current −70 %: its p+ base is degenerate, so fewer electrons are injected at a given V_BE). `check`
  suggests it for degenerate gated or floating layers (`stats.degenerate`)
  and says when band-gap narrowing is on too (`stats.fd_bgn`: Slotboom's
  model was fitted with Boltzmann statistics, so part of the degeneracy is
  counted twice).
- Self-heating, phase 1 (Solver page → `Self-heating of the bias point`,
  heat sinks `contact = R_th`; `solver.selfheat`; `semiagent.py run
  --selfheat "Drain=0"`; off by default): after the bias point converges
  the lattice heat equation is solved on the device's mesh - Joule heat of
  the electron and hole currents along their quasi-Fermi levels and
  recombination heat q·U·(φ_p − φ_n), together exactly ΣV·I (Wachutka
  1990 without the Peltier and Thomson terms); heat leaves through the
  contacts named as sinks (R_th per area to the ambient, 0 = held at it),
  adiabatic elsewhere; κ(T) = κ_300 (T/300)^−α per material (Si 148 W/m·K,
  α 1.3: Glassbrenner & Slack). Then the device is solved again at the
  ambient plus the power-weighted mean temperature rise until that settles
  (a lumped feedback: one temperature for every electrical model). The
  map: 3D Slicer → `lattice T`; the results give P, T_max, the device
  temperature and R_th = (T_max − T_amb)/P, and say when the heated bias
  point or the heat map did not converge (agent: `ok`, `why`). Sweeps and transients stay
  isothermal; a temperature map inside the electrical models, thermal
  transients (Z_th) and the coupled electro-thermal Newton are phase 2.
- A Newton fix that matters with the new models: on a device that is the
  same along z, the quasi-Fermi levels were rebuilt from the previous
  iteration's before the layers were made equal, which could undo a carrier
  update and stall Newton (seen with Fermi-Dirac statistics on); a failed
  step's restore now resets the degeneracy factors too.
- `validate.py`: section 38 (small-signal AC: a long diode's admittance,
  the DC limit, Kirchhoff, MOS high-frequency C-V, an NMOS's g_m, g_ds, f_T,
  capacitances, and a deep level's admittance spectroscopy: C(f) and the
  G_p/ω peak at ω = 2 e_n), 39 (Fermi-Dirac: F_1/2 against quadrature and
  Joyce-Dixon, the non-degenerate limit, an n++/n junction's built-in
  potential, a degenerate bar), 40 (self-heating: uniform heating of a bar
  against the exact parabola, a slab's thermal resistance, a heat sink's
  R_th, κ(T) against the Kirchhoff-transform solution, κ → ∞, the energy
  balance of a diode and an NMOS, the feedback). `tests/test_agent.py`
  sections 14-16, and GUI smoke steps for the AC tab, the high-frequency
  C-V and Fermi-Dirac with self-heating.
- Sweep page → Transient: the light pulse's row lay on top of the circuit
  netlist's editor (both on one grid row since 0.2.9); it now sits below the
  editor, which has scroll bars for long lines and long netlists, and the
  summary line under it wraps.
- The editor drawer keeps to its width: on a 1366-pixel-wide screen it cut
  off `Small-signal AC`, several Solver-page switches (Fermi-Dirac, trap
  dynamics, surface mobility), the heat-sink and c-axis notes and the
  Transient form's right-hand fields. Long check boxes and the notes beside
  fields now wrap, the Sweep page's three modes go to a second row when
  they do not fit, and the fields of a form get narrower together when the
  drawer is narrow (back to their width when it is wide again). The
  Transient form's fields are 9 characters wide (were 11); two long section
  titles are shorter (`Regions (later rows override)`, `Doping profiles
  (implants, diffusions)`).
- Compare devices: the plots took the `figure.dpi` of a matplotlibrc (some
  set-ups use 200), so their text came out twice as large and covered the
  panels; they now draw at 100 dpi like the main window's plots.
  `tools/screenshots.py` ignores a matplotlibrc, so the pictures show
  matplotlib's own fonts.
- File → Export visible plot works on the Transient tab (since 0.2.7 it
  said the tab had no plot) and the new AC tab.
- Failed runs are plain to see. A bias point that does not converge turns
  the status bar red and opens a red strip above the plots: the voltage
  asked for, the voltage reached (the last solved state, which every tab
  shows), the likely reason and what to try; the solution plots carry a red
  `NOT converged` badge and the Results title turns red. With impact
  ionisation or band-to-band tunnelling on, a contact that stops short is
  most likely in breakdown, where a fixed voltage has no steady state: the
  strip's `Trace breakdown` button sets up and runs a current-driven sweep
  through it. A sweep whose last points failed (with impact ionisation on:
  the breakdown), a sweep with no converged point, a transient whose time
  steps failed and a small-signal AC run without a result get the strip too;
  a stopped run is amber. A thermal runaway is a red strip instead of a
  pop-up. The colour goes with the next status message.
- Solver: a failed continuation keeps only a fully solved state. Its last
  sub-step had been solved to the looser middle tolerance; near and past
  breakdown such a state can pass for converged with its avalanche current
  orders of magnitude off (the Newton update is tiny along the nearly
  singular direction): the PN Diode asked for −20 V reported −17.2 V
  reached, past its 16.2 V breakdown, with the current of 16.2 V. With
  impact ionisation or band-to-band tunnelling on, a step towards breakdown
  (one that widens the span of the terminals' voltages) now solves every
  sub-step to the full tolerance; a step back keeps the looser sub-steps,
  which can cross a fold (a snapback's high-current branch ends at its
  holding point: from there back to 0 V a sub-step has to jump to the
  low-current branch). After a failed continuation the kept sub-step is
  solved fully, or the solver goes back to the last state that was (at
  worst the start).
- Solver: a false convergence on the way back from kV blocking. The 4H-SiC
  PiN swept from −1200 V into forward bias "converged" with hole densities
  of 1e59: each step's start clamped the quasi-Fermi levels to the step's
  own voltages, so a level left at the bias the step comes back from landed
  far from the potential of a depletion layer the step had not moved yet,
  the density overflowed, the Poisson solve's line search collapsed (λ ~
  1e-12) and passed its step-size test on round-off, and the Gummel loop
  took the state for converged. Now the clamp spans the start's voltages and
  the step's, a Poisson step without real descent counts as converged only
  at the residual tolerance, and the Gummel loop accepts only states whose
  Poisson solve converged (and stops when it fails with nothing moving). The
  region shift at a step's start (each contact's region moved with its
  voltage) took the doping for the majority density: p⁺ 4H-SiC has ~6 % of
  its acceptors ionised, so its regions never moved; it compares with the
  ionised doping now.
- Templates: the PN Diode's sides are 500 nm (were 200 nm: the depletion
  layer reached both contacts at 5.4 V reverse); with impact ionisation on
  it breaks down at 20.8 V (ionisation integral 20.7 V). The 1N4148's drift
  is 3e15 cm⁻³ × 7 µm (4.3e15 × 6 µm put its avalanche BV at 90.5 V, below
  the 100 V rating), and its sweep, +1 V to −113 V with impact ionisation
  on, ends before the breakdown knee (~118 V). The C4D's Schottky segments
  are ideal contacts: with thermionic emission and barrier tunnelling its
  reverse sweep stalls near −3.6 V (a solver limit, for 0.3.1); its full
  sweep, −1400 to +2 V, takes about 30 minutes on four cores.
- Five self-heating templates (Devices → Self-heating (bias point)): the
  IRLZ44N-like cell on at V_GS 10 V, V_DS 1 V on a heat sink of 0.2 K·cm²/W
  (384 K; the current 31 % below the isothermal solve); a 600 V PiN at 0.9 V
  forward (319 K; the current 36 % above it: a hotter diode conducts more at
  a fixed voltage below ~1.14 V); an NPN at a fixed V_BE on a good heat sink
  (303 K, stable) and on a poor one (thermal runaway); an SOI LDMOS whose
  buried oxide holds 86 K of its 88 K rise. Run solves the self-heated bias
  point; sweeps stay isothermal. Device files made from them keep their heat
  sinks.
- Self-heating: the feedback reports its thermal loop gain (dT_out/dT_in
  over the last two passes: below 1 the bias point is stable, negative when
  the current falls as the device heats), stops a runaway when three passes
  in a row each heat the device more than the one before (not only above
  T_amb + 600 K), and takes the secant step when the loop gain is negative
  (no swinging back and forth); up to 30 passes (were 12). The Results tab
  has a self-heating line (device temperature, hottest node, the power and
  its change against the isothermal solve, the sinks, the loop gain); the
  agent prints the same and adds `gain`, `P_iso` and `runaway_why` to
  params.json.
- Template descriptions: all 91 follow one layout - a first line, then
  Device, Run, Look at, Expect (numbers from runs of this version), Variants
  (the A/B templates), Try, Limits (every `check` warning left in place, and
  why) and Sources - in 600-1200 characters. The Device page and Help →
  Template library show the labels in bold; the old descriptions' longer
  design notes stay in the code as comments.
- Agent: `templates` printed each template's whole description as its first
  line (it split at a literal backslash-n); it prints the first line again.
- `validate.py`: section 41 (the 4H-SiC PiN template from −1200 V back into
  forward bias: every point converged, J(+4 V) as before, a forward current
  that rises with every step; the 1N4148 sweep; the device temperatures of
  the self-heating templates and the runaway; runs back from breakdown: the
  PN Diode from a failed −25 V to −5 V, the snapback transistor from the
  top of its current sweep to 0 V). `tests/gui_smoke.py` shows a
  failed run (the strip, Trace breakdown, a thermal runaway);
  `tests/test_agent.py` checks every description's parts and the listing.
- Known limits: with Fermi-Dirac on, 57 of the 58 templates checked
  converge at their bias; the Si lateral PNP LDO (LM2940), solved by the
  Gummel loop, stalls at about 40 mV.

## 0.2.10 (2026-12-05) - the MOSFET double-pulse template in minutes (snubbers, the real die's gate charge); switching runs judged as switching

- `Circuit: double-pulse test, Si power MOSFET`, as run on a laptop: it
  stopped at 136 of 400 ns after 163 minutes, its drain overshooting to
  103 V - past the 55 V device's breakdown, with impact ionisation off -
  and ringing at ~100 MHz all the way; the report judged the MOSFET's
  turn-off as a diode's reverse recovery. Now:
  - RC snubbers across the MOSFET (3.3 Ω, 1 nF) and the freewheeling diode
    (4.7 Ω, 680 pF) damp the ringing of the 5 nH stray inductance with the
    MOSFET's output capacitance (after the turn-off) and with the diode's
    junction capacitance (after its recovery). Undamped, the time steps
    follow every cycle for hundreds of nanoseconds;
  - external C_GS 1 nF and C_GD 150 pF make up gate charge the simulated
    cell lacks (sized for R_DS(on), it has less gate-drain overlap than the
    real die: C_iss 1700 pF, C_rss 150 pF at 25 V). The turn-off's di/dt
    falls from 14.7 to at most 2.6 A/ns and the V_DS peak from 103 V to
    42 V, below the breakdown estimate of ~62 V;
  - the second turn-on at 100 ns instead of 250, the run 200 ns instead
    of 400: 401 steps, about 6 minutes on two cores. E_off 7.7 µJ,
    t_d(off) 14 ns, t_f 23 ns (the snubbers take up to 4 A while V_DS
    rises, so I_D passes 90 % before the commutation, which itself takes
    ~7 ns); E_on 7.5 µJ, t_d(on) 14 ns, t_r 10 ns, I_D peak 41 A with the
    diode's recovery.
- Switching runs judged as switching: the current of a gate-driven MOSFET
  or IGBT in a netlist goes to zero because its channel turns off, not by
  a diode's reverse recovery. Such a run (switching times or a gate
  charge) no longer carries the recovery numbers (I_RM, t_rr, Q_rr, t_a,
  t_b, softness, the stored charge, E_rec); the Transient tab and the
  comparison cells draw no I_RM line for it; `semiagent.py transient`
  prints the turn-off and the turn-on on lines of their own, with the
  current and the voltage switched. `assess` skips the recovery checks
  (`physics.qrr_charge`, `storage`, `ta`, `triangle`, `softness`,
  `kingston`, `typical.trr`) for it - results of 0.2.9 too - and reports
  the switching numbers (`physics.switching`) and the drain's voltage peak
  against the device's breakdown estimate (`physics.overshoot`; a warning,
  `physics.overshoot_bv`, when the peak passes it with impact ionisation
  off: the simulated device then blocks a voltage a real one would
  avalanche at).
- `assess` of a netlist run no longer calls the circuit "one source with a
  series R and L".
- `tests/test_agent.py` section 13: an NMOS double pulse from the command
  line (no recovery numbers, the switching assessment) and a 0.2.9 run of
  the MOSFET double pulse (no recovery checks, its 103 V peak flagged).

## 0.2.9 (2026-12-05) - circuit netlists (several terminals, a double-pulse test, a motor drive); the BJT design grid; switching and gate charge; band-to-band tunnelling; light; trap dynamics; current drive and snapback

- Circuit netlists (Sweep page → Transient → Circuit `circuit netlist
  (several terminals)`; device files: `transient.circ.kind = "net"` and
  `transient.netlist`; `semiagent.py transient --netlist FILE`): the
  device in a SPICE-like circuit of resistors, capacitors, inductors (with
  initial conditions), voltage and current sources (pulse, sine, step,
  PWL), a compact diode (Shockley, junction capacitance, diffusion charge),
  time-controlled switches, controlled sources (E, F) and a DC motor
  (armature R, L and a constant back-EMF, or the EMF from a mechanical
  model with inertia, friction and load torque). Values are die values.
  Every circuit node with device terminals on it is a port - up to four;
  the circuit is reduced to its Norton equivalent at the ports at every
  time level (its L and C by the device's own BDF formula) and the core
  solves the port voltages together with the device in the coupled Newton
  (new `api3_tr_ports`, tr_solve mode 4; the bordered system gets one
  column per port). Nodes held by ideal sources hold their terminals.
  Diodes are iterated outside the core; the step control also watches the
  circuit's capacitor voltages, inductor currents and diode charges. The
  run starts from the circuit's operating point (pseudo-transient) or from
  initial conditions. Presets: a double-pulse test, a PWM motor drive, a
  motor with its speed, the series R-L circuit, a rectifier with an RC load.
- Results: every node voltage and element current (results files, CSV,
  the Transient tab: node voltages, the device's current with the
  inductor and switch currents), the energy absorbed by every element over
  the run, the mean power and the inductor ripple over the last period,
  the energy balance (Tellegen) and the device's recovery energy E_rec.
- Templates: `Circuit: double-pulse test, PiN as the DUT` (400 V, ~10 A,
  the PiN freewheeling a 100 µH load: I_RM, t_rr, Q_rr under the switch's
  di/dt) and `Circuit: PWM motor drive, PiN freewheeling` (48 V, 20 kHz
  into R-L-EMF).
- Analysis → BJT design (also Compare devices → Examples): a 4×3 grid of
  twelve new `BJT design: …` templates - emitter crowding (one wide
  emitter / fingers / fingers with emitter ballast), the Kirk effect
  (collector 1e16 / 1e17 / a selectively implanted collector), the Early
  effect (light base / heavy base / light collector) and breakdown against
  speed (thin heavy / thick light / stepped collector, f_T·BV_CEO), each
  with its own measurement (`Characteristics`) and a map of the inside
  (`Inside the devices`), the best of each row marked. The grid computed
  for this release comes with the program (data/bjt_design, light copies).
- Validation: section 28 (the BJT grid's trends against theory: the Kirk
  current q·v_sat·N_C, V_A against the base doping, the Johnson limit; the
  bundled results reproduced) and section 29 (circuits: the netlist equals
  the built-in circuit to 1e-9, two ports and coupled ports equal their
  one-port equivalents, the energy balance, a motor drive's ripple and
  mean current, the steady speed of the mechanical model, a double-pulse
  test).
- Switching and gate charge (0.3 plan B2, C3): a gate-driven MOSFET or
  IGBT in a netlist is a two-port device (gate and drain both on circuit
  nodes). Switching numbers for every turn-off and turn-on (t_d(off), t_f,
  E_off, V_DS peak, dv/dt; t_d(on), t_r, E_on, current peak, di/dt) and,
  with a current source into the gate, the gate-charge curve (Q_gs, Q_gd,
  Miller plateau, Q_g); the Transient tab draws them. Templates: switching
  times (the IRLZ44N datasheet's resistive test), gate charge and a double
  pulse of the Si power MOSFET; presets for all three. Help → Switching
  and gate charge; validation section 30.
- Stabilized cycles for netlists (0.3 plan C4): with a periodic source or
  switch, a netlist run compares its cycles end to end (the circuit's
  inductor currents and capacitor voltages, the device's currents) and
  stops when they repeat; the slow states are extrapolated by reduced-rank
  extrapolation (a vector Aitken over the modes the cycles show) and set,
  the next cycles verifying it. A PWM motor drive settles in 11 cycles
  instead of 76 (validation section 31).
- Agent: `tune` (search device parameters for targets - `--vary
  path=lo:hi[:log]`, `--target "BV=200"`, `>=`, `<=`, `--minimize` /
  `--maximize`; a root search for one parameter and one '=' target,
  golden section or Nelder-Mead on a penalty objective otherwise; noisy
  metrics are not trusted; every run in its own folder, tune.csv,
  best.json) and `calibrate` (fit parameters to a measured I-V: bounded
  Levenberg-Marquardt on log|I|, standard errors, a warning when the
  data do not decide the parameters). Validation section 32: a PiN's
  drift doping for BV = 200 V (0.2 % off the ionisation integral), a
  diode's lifetime from its I-V (4e-5).
- The circuit's operating point at t = 0 is now found with the device's
  own DC solver (Newton on the port voltages, the device's conductances by
  differences or Broyden updates), with the circuit's inductors shorted
  and capacitors open (or held at their initial conditions); the
  pseudo-transient remains the fallback. Diodes are iterated only while
  their linearisation's current error matters; a series resistance of a
  compact diode (rs=) is now honoured.
- Band-to-band tunnelling (0.3 plan D3; Solver page → `Band-to-band
  tunnelling`, device files `solver.btbt`, core model bit 10): the local
  model of Hurkx, Klaassen and Knuvers (silicon A = 4e14 cm⁻³s⁻¹, B = 1.9e7
  V/cm × (E_g(T)/E_g(300 K))^1.5, P = 2.5; the other semiconductors scale B
  with their gap) for Zener breakdown, GIDL and tunnel FETs. The occupation
  factor is taken at the two ends of the tunnelling path (the quasi-Fermi
  levels interpolated at x ∓ E_g/2F along the field): Hurkx's factor with
  flat quasi-Fermi levels - nothing in equilibrium, generation only inside
  the energy window - which, unlike Hurkx's own, stays at 1 in a junction
  carrying a large reverse current (where n p > n_i² at the node; Hurkx's
  would stop the current near q n_i v_sat). Generation only (no forward
  Esaki current). It shares the generation map with avalanche, and sweeps
  stop at breakdown as with avalanche. The template `RW: Si Zener 5.1V
  (1N4733A)` is rebuilt for it (p+ 1e20 / n 1.6e18, 0.25 mm², both
  mechanisms): 5.12 V at 49 mA, +0.022 %/K, Z_ZT 4.7 Ω, Z_ZK 370 Ω against
  the data sheet's 5.1 V ± 5 %, −0.01…+0.04 %/K, ≤ 7 Ω, ≤ 550 Ω. The
  agent's check estimates the tunnelling current on the 1-D field and
  warns when it matters with the model off. Validation section 33: nothing
  in equilibrium; 30 nm of i-Si against the closed form (field factor ×
  energy window) within 0.001 % from 0.18 to 135 A/cm²; the temperature
  coefficient of a 2.4 V tunnelling diode (negative) and an 8.3 V
  avalanche diode (positive).
- Light (0.3 plan D5; Solver page → `Light`, device files `light`; new
  `semioptics.py`): AM1.5G (ASTM G173-03, 1000 W/m² per sun) or
  monochromatic light entering through one face, front reflectance,
  contacts shading what lies under them (or not); Beer-Lambert absorption
  with the data of Si (Green 2008), GaAs (Aspnes 1986, Papatryfonos 2021)
  and Ge (Nunley 2016), every absorbed photon one pair, the photons of each
  node's control volume counted exactly. Core: `api3_set_gopt`,
  `api3_set_light`, `api3_light_pairs` (a fixed source in the generation
  array). The I-V tab gives J_sc, V_oc, the maximum power point, FF and the
  efficiency; the Transient page's `Light pulse` (and `semiagent.py
  transient --light-pulse`) switches the light during a run - the
  photocurrent's rise and fall times and the share of the pairs collected;
  the 3D Slicer shows `log10 G light`. The solar-cell and photodiode
  templates have it on (Si Solar 3 µm: 17.8 mA/cm², 0.51 V, 81 %, 7.3 %;
  PERC 60 µm: 32.3 mA/cm², 0.60 V, 83 %, 15.9 %; BPW34 at 850 nm: 0.55 A/W;
  Ge at 1550 nm: 0.83 A/W). Agent: the check estimates the light absorbed,
  run/assess report the solar numbers, the fill factor against Green's
  closed form and the share of pairs collected. Validation section 34: the
  generation against Beer-Lambert (1e-6), a photodiode's photocurrent and a
  silicon cell's J_sc against short-layer collection (0.05 %, 0.5 %), a
  light pulse's charge, V_oc and FF against their closed forms from the
  cell's own dark I-V.
- Terminal currents by weight functions (0.3 plan A3, review item B4): in a
  steady state every carrier terminal's current is Σ over the edges of
  J_ab (w_a − w_b), w = 1 on its nodes and 0 on the other terminals', and
  ∇·(σ∇w) = 0 (σ ∝ n + p) in between - exact for a converged state and
  blind to the round-off of heavily doped contact regions (one PCG solve per
  terminal with the Poisson multigrid; gate tunnelling at interface nodes
  included). It is reported where it agrees with the contact-face flux
  within that one's floor; elsewhere (strong light) the contact flux stays,
  its floor raised to the disagreement. A diode's current at 4e-4 A/cm² is
  now the same to 2e-7 over six bias paths (3e-5 before); a reverse leakage
  of 2e-19 A per cell has a floor of 2e-6 of it (before 0.23); the floors
  of the templates' sweeps fall 100-30000×. Sweeps take 5-25 % longer.
  Not with impact ionisation or band-to-band tunnelling on (their tiny
  floors held an open-base transistor's floating base to a balance its
  solve could not meet: BV_CEO 2.2 V instead of 3.5 V).
  `SEMISIM_WCUR=0` switches it off. Validation section 35.
- Trap dynamics (0.3 plan D4; Solver page → `Trap dynamics in transients`,
  device files `solver.trapdyn`, core model bit 11; off by default): in a
  transient every deep level (Defects page, interface traps included)
  fills and empties at its own capture and emission rates, df/dt = c_n n
  (1 − f) − e_n f − c_p p f + e_p (1 − f), e = σ v_th N exp(−E/kT) by
  detailed balance. The occupancy follows the transient's BDF formula,
  local per node, so it enters Poisson's equation and the continuity
  equations (capture rates U_n, U_p) without new unknowns - coupled Newton
  and Gummel loop alike - and the step control watches it (relative to
  min(f, 1 − f)). Steady states are unchanged. The agent's check lists
  every deep level's emission rates and time, and notes a level slower than
  the transient when the switch is off. Validation section 36: after a
  filling pulse a p+/n diode's mid-depletion trap empties at e_n + e_p
  within 0.2 % at 280, 300 and 320 K, the Arrhenius plot returns E_a and
  σ_n (Lang 1974), the reverse current's DLTS tail decays at e_n within
  0.5 %, the occupancy ends at the steady state, Gummel = Newton.
- DC current drive, load lines and arc length (0.3 plan B4; Sweep page →
  `Drive`, device files `sweep.drive` = "current" | "load line" | "arc
  length" with `I0`, `I1`, `R`): the swept terminal's voltage becomes an
  unknown of the coupled Newton with the circuit equation G V + I = S (new
  `api3_dc_circuit`): a current source (it first follows the voltage from
  V start until the current reaches I start, then steps the current, log
  steps), a source behind a resistor, or pseudo-arc-length continuation
  (Keller 1977) that follows the curve itself through folds in voltage and
  current (a load line perpendicular to the tangent at every step, voltage
  steps where the curve is flat). Snapback is traced instead of jumped
  over; the I-V tab and `assess` report the trigger point (V_t1, I_t1) and
  the holding point (V_h, I_h). In these solves the avalanche generation's
  exact derivatives (fields and currents of the node and its six
  neighbours) are in the Newton Jacobian - without them a current-driven
  point at breakdown cannot be found; voltage sweeps keep it lagged (with
  it they would accept states ever closer to breakdown that are not
  solutions). Template `Snapback: NPN, base shorted to emitter (current
  drive)`: 34.3 V at 0.23 µA per cell (the voltage sweep's breakdown), back
  to 31.9 V at 5.9 µA. Validation section 37: a current source and a load
  line reproduce a voltage-driven point to 1e-8 V, the trigger equals the
  voltage sweep's breakdown within 1 %, the curve traced back down and by
  arc length is the same (2e-3).
- Breakdown from a jump in the current: every converged point now takes part,
  those whose current lies below its resolution too (counted from 4 of
  their floors). Before, a stretch of such points (macOS: 21-28 V of a
  3e16 cm⁻³ diode in the comparison grid) made the jump start at the last
  resolved point: BV 20 V instead of ~28 V.
- `tools/run_dpt_mosfet.sh`: runs the slow 2-D template `Circuit:
  double-pulse test, Si power MOSFET` (tens of minutes) on Linux or WSL and
  keeps the numbers, waveforms, results file, log and timing in
  `dpt_mosfet_run/`.
- `tests/gui_smoke.py`: `SEMISIM_SMOKE_ONLY=text` runs only the steps
  whose name contains the text (`a|b` for several); errors are reported
  with the step they came from. New steps: light on a solar cell, the
  Zener's breakdown, a gate charge in a netlist, the snapback template
  (current drive, arc length, a load line), the trap-dynamics switch.
  `tests/test_agent.py` section 12: tune and calibrate from the command
  line, light (check, run, assess, a light pulse), tunnelling in the check,
  a netlist with stabilized cycles, deep-level emission rates and the
  trap-dynamics notes, snapback points.

## 0.2.8 (2026-12-04) - coupled Newton for 2-D devices with the program's own sparse direct solver; parameter table under the plots; PI step control

- New solver choice, Solver page → `Solver` (device files: `solver.method`;
  `semiagent.py run/diagnose/grid-run/transient --method`): `auto` (the
  default) solves Poisson and both continuity equations together by
  Newton's method on (ψ, n, p) wherever a direct solver fits the mesh, and
  uses the Gummel loop where Newton fails at a short bias step and on large
  3-D and prism meshes; `newton` alone; `gummel` alone (as up to 0.2.7).
  Steady states and transients alike - before, only quasi-1-D transients
  had Newton.
- The direct solver is the program's own (no new dependency): nested
  dissection of the grid (George 1973) and a multifrontal LU with partial
  pivoting inside the fronts (Duff & Reid 1983), perturbed tiny pivots with
  iterative refinement; the banded LU stays for quasi-1-D devices. A device
  that is the same along z - a 2-D cross-section extruded along z, as the
  templates are - is solved on one z-layer: the core checks the assembled
  equations of every layer against the middle one's (every iteration) and
  gives every layer the same update; a whole 3-D mesh is factorised when it
  is small enough (20 Gflop, 1.5 GB by default; `SEMISIM_NW_FLOPS`,
  `SEMISIM_NW_MEM`).
- Newton details: scaled rows and columns; Deuflhard damping; near the
  solution the velocity-saturation mobility's derivatives are in the
  Jacobian (a GaN HEMT in saturation: 4-6 iterations instead of 40 at a
  contraction of 0.75); the factorisation is reused while the updates
  shrink threefold, and a steady state ends with a fresh step (residual at
  round-off); a state whose residual is at round-off is accepted (floating
  regions turn round-off into large updates); hopeless steps (damped to a
  few per cent, or stalled) stop early. DC continuation: 0.3 V first steps
  (the whole step after a sweep predictor), the next step from the
  predictor's error; a failed step is shortened, then left to the Gummel
  loop, and after two such failures in a row the next six steps go to the
  Gummel loop directly.
- Speed (2 cores, `tools/bench.py`): VDMOS output sweep 202 s → 7.7 s,
  transfer sweep 91 s → 16 s, GaN HEMT output 99 s → 13 s, IGBT on-state
  167 s → 10 s; VDMOS gate turn-off (20 ns) 58 s where the Gummel loop had
  done 9 ns after 560 s; IGBT turn-off with its tail (1 µs) 84 s where the
  Gummel loop gave up at 0.31 µs. The 68 templates at their default bias:
  496 s → 213 s (a few small easy devices are slower: the CMOS inverter
  1.6 → 4.3 s). The currents agree within 4e-5 - the Gummel loop's own error
  at its default tolerances: on the IGBT's on-state Newton is 4e-10 off a
  1000× tighter solution, the Gummel loop 3e-6.
- Sweep results record which solver solved each point (`dcm`: 1 Newton,
  2 Gummel, 4 Gummel after Newton failed); `semiagent.py run` reports
  Newton and Gummel iterations and the solver.
- Transient step size: PI control (Gustafsson 1994) - the last two error
  estimates set the next step, no growth right after a rejection. The PiN
  rectifier with a smoothing capacitor (stabilized cycles): 345 rejected
  steps instead of 1974, 21 s instead of 29 s, the same result within the
  step tolerance. `SEMISIM_STEPCTL=elementary` restores the old rule.
- I-V tab: `Table…` opens the parameter table in a pane under the plots
  (drag the divider; `⇱` puts it in a window of its own, `✕` closes it) -
  the values no longer cover the curves.
- `validate.py --quick`: the first two checks of every section (~2 min);
  section 27: the banded and the sparse LU, one z-layer and the whole mesh,
  Newton and the Gummel loop at tight tolerances agree; the Jacobian holds
  the mobility's derivative; Newton converges at a floating region's
  equilibrium; a 2-D transient by Newton settles on the DC solution. CI: the
  quick battery on every push, selected sections on a tag; the release step
  updates an existing release instead of failing.
- `tools/bench.py`: timing of the 2-D power-device sweeps and transients
  (`--method`, `--compare` against an earlier run).
- A compiler without OpenMP (Apple clang without Homebrew's libomp) builds
  the core single-threaded again; the new sparse solver had needed OpenMP.
- `semiagent.py waveform`: `waveform.csv` also gives each terminal's DC
  current resolution floor (`I_floor`). The agent tests judge the
  waveform's Kirchhoff sum by it instead of a fixed 1e-4 of the peak
  current, which round-off on macOS arm64 exceeded.
- Breakdown read as a solver stall: when the last steps of a reverse sweep
  could not move past the last solved voltage at all, the result said
  `BV > V` instead of `BV ≈ V (solver stall)` - the GaN diode of
  validation section 25 on some computers.
- Breakdown read from a tenfold current rise: the rise now counts from at
  least 4 current floors. Just above the floor, Newton's leakage below
  breakdown is still round-off; with clang (macOS) the 1e16 Si diode read
  about 41 V instead of 52 V.
- Still open: IGBT forward blocking does not converge with either solver
  (the floating n⁻ base); the help says so.

## 0.2.7 (2026-12-03) - transient (time-domain) simulation, stabilized cycles; agent toolkit; physics check before a run

- Transient simulation: Sweep page → `Transient` solves a device in time.
  One terminal (a contact or a net) follows a source - sine, square wave,
  pulse, step, triangle, constant or piecewise linear - through a series R
  and L, directly, or as a current source; the other contacts keep their
  voltages. The core integrates both continuity equations with their time
  derivatives and the displacement current at the contacts: backward Euler
  after every corner of the source, then variable-step BDF2, the step set by
  the local truncation error (Milne's estimate, `Accuracy`), steps landing
  on the source's corners; the run starts from the DC point (with R or L,
  the circuit's own). A device one cell across in two directions is solved
  by a coupled Newton method on potential and both densities with the
  circuit equation bordered into the same banded system (seconds); 2-D and
  3-D meshes by the Gummel loop (minutes). With Power device → Active area
  the cell is scaled to the die (currents, R and L are die values).
- Transient tab: source and terminal voltages, the current into the driven
  terminal, the charge stored in the device and the carriers along it; a
  time slider puts any of 60 stored moments into every other tab (`Show in
  all tabs`), GIF… animates the run, File → Save results keeps it. The
  numbers: reverse recovery of the last turn-off (I_RM, t_rr by IEC
  60747-2 - the line through 90 % and 25 % of I_RM - Q_rr, softness
  t_b/t_a) and, for a periodic source over the last period, the
  rectification η = (Q_f − Q_r)/(Q_f + Q_r) and the mean power. Device
  files carry the transient settings (`run`, `transient`).
- Templates `Transient: Si PiN rectifier vs frequency` (600 V, 10 mm²,
  τ = 1 µs, ±100 V sine through 10 Ω: at 100 kHz η = 0.895, I_RM −3.2 A)
  and `Transient: Si PiN reverse recovery (t_rr)` (10 A, then −52 A/µs to
  −300 V: I_RM −11.1 A, t_rr 615 ns, Q_rr 3.44 µC, softness 1.8).
- A load capacitor in the transient circuit: `Load C` in series with the
  driven terminal and `R across C` (its load), both die values; it starts
  discharged and is integrated with the device (the same BDF companion
  model, inside the coupled Newton system or the Gummel path's circuit
  iteration). The Transient tab draws its voltage; the numbers gain V_load,
  the ripple and the power into the load.
- Stabilized cycles (Sweep page → Transient, a periodic source): the run
  goes on cycle after cycle until a cycle repeats the one before - the state
  at the cycle end (every contact's current and charge, the terminal and
  load voltages, the stored electron and hole charge, exact at the cycle
  ends where the steps land) changes by less than `Tolerance`, and so does
  the distance to the periodic state estimated from how fast the changes
  shrink - or `At most` cycles have run; then `Record` cycles are kept and
  the numbers, the time slider and the maps come from them. A load
  capacitor's slow charge-up (R·C of its load, often hundreds of periods)
  is extrapolated to its limit from its voltage at the cycle ends (Aitken,
  when three changes share one ratio) and verified by the following
  cycles. The Transient tab shades the stabilized cycles, marks the
  extrapolations (▼) and has `only the stabilized cycles`; Compare devices
  keeps only the stabilized period of such a cell. New template
  `Transient: Si PiN half-wave rectifier with capacitor` (±100 V, 100 kHz,
  5 Ω into 5 µF ∥ 200 Ω): stable after 15 cycles where plain cycling needs
  84 - V_load 78.9 V, ripple 0.92 V, part of it each turn-off's Q_rr drawn
  back out of the capacitor. `semiagent.py transient --C --Rload
  --stabilize --cycle-tol --max-cycles --record-cycles --no-accel`; `assess`
  judges the stabilization, the ripple against (I_load·T + Q_rr)/C, the
  load's share of the power and a load voltage still drifting.
  validate.py section 26: R_s + C ∥ R_p on a resistor reaches the exact
  phasor solution (amplitude 2e-5, phase 5e-4°), a slow mode found by the
  extrapolation against plain cycling and the exact mean (7 cycles against
  46), the load on the Gummel path against the Newton path, the PiN
  rectifier into 1 µF by both searches (V_load within 4e-5).
- Moments put back into the core - the time slider's `Show in all tabs`, a
  transient's results file, the maps of a transient cell in Compare devices
  - were clamped to the span of the terminals' voltages at that moment. A
  plasma stored in the forward half-wave keeps quasi-Fermi potentials
  outside that span after the terminals reverse, so its holes were cut away:
  during a reverse recovery Bands and the 3D Slicer showed the n⁻ region
  nearly empty where it still held a few 10¹⁶ cm⁻³ (the Transient tab's own
  plot was right). A restored state now keeps its own quasi-Fermi range;
  validate.py section 26 checks that six moments of the recovery put back
  keep their stored hole charge (to 6e-14). The bundled `PiN rectifier:
  frequency × lifetime` results were computed again.
- Compare devices runs cells in Transient mode (maps at moments of the last
  period, I(t) over it, columns η, I_RM, t_rr, Q_rr), `Fill a row / column`
  varies the source frequency and the lifetime τ0, and a new example comes
  computed: `PiN rectifier: frequency × lifetime` - at 1 kHz all rectify, at
  1 MHz η falls to 0.78 / 0.27 / 0.09 for τ = 100 ns / 1 µs / 10 µs: the
  diode cannot block while the plasma stored in the forward half-wave is
  swept out. Each cell runs to its stabilized cycle (at 1 MHz with
  τ = 10 µs the plasma builds up over 6 periods). Help topic `Transient`.
- The short-channel grid is one of the Compare devices examples (Analysis →
  Short-channel effects opens it there): the comparison views - maps of any
  quantity on one colour scale, the transfer curves, all nine in one plot -
  next to its own three (depletion & potential, barrier along the channel,
  transfer curves with the verdicts); the separate window is gone. The
  comparison table shows only the columns some cell fills; the status line
  wraps.
- The `PN Diode` template starts at 0.6 V forward (current flows when it
  opens).
- validate.py section 26 (26 checks with those below, 1.5 min): a constant source keeps the DC
  state (to 2e-8), Kirchhoff on each contact's own flux with the
  displacement current, the charge through the anode during a reverse ramp
  equals the hole charge the junction gives up (1e-4), observed order of
  accuracy 1.0 (backward Euler) and 2.0 (BDF2), Kingston's storage time of
  a long-base diode for I_R/I_F = 0.3, 1, 3 (within 3 %), the rectifier's η
  against frequency, the reverse-recovery template.
- `semiagent.py transient` runs a device's transient (or one given on the
  command line: `--shape sine --freq 1e6 --R 10 --tau 1e-7`) into a results
  file, CSV, plot and its numbers; `assess` judges it (Q_rr against the
  plasma stored at the zero crossing, I_RM against di/dt·t_a, Kingston's
  storage time for an abrupt switch, the half period against the lifetime,
  typical t_rr of diode classes); `derive` edits the transient settings
  (`transient.wave.f=1e6`), `grid` runs time-domain cells.
- `semiagent.py`: the program without its window, for an AI assistant or a
  terminal (every command has `--json`; reference in docs/AGENT.md).
  `templates`, `show`, `families` and `new` (complete devices from a few
  numbers: p-n, PiN from a target breakdown voltage, Schottky, MOS capacitor,
  n/p-MOSFET from a target V_th, NPN/PNP, resistor - each with a description
  of its design numbers), `derive` (a template or file with edits by path:
  `regs[*].mat=4H-SiC`, `cons[Gate].stack=SiO2 0.5, HfO2 2`), `check`, `run`
  (bias point and sweep → results file, CSV, plot, extracted numbers),
  `assess`, `diagnose`, `grid` / `grid-run` (comparison grids for Analysis →
  Compare devices, `--auto-bv` sweeps each cell past its breakdown voltage)
  and `waveform` (quasi-static).
- Analysis → Check the device's physics…: before a run, from the device
  alone - doping islands and what touches them, the depletion of every
  junction at the voltages the bias point and the sweep apply, punch-through,
  reach-through and pinch-off, the avalanche breakdown voltage (ionisation
  integral with the core's coefficients) against those voltages and the
  impact-ionisation switch, MOS V_FB, V_th, oxide field and natural length,
  metal contacts that would rectify, floating regions, mesh lines across each
  depletion layer, the sweep's range and steps. On the 68 templates it finds
  no errors.
- `assess` compares a run with theory for that device: diode ideality and J₀
  (Shockley, short/long diode with the core's lifetimes and band-gap
  narrowing; PN Diode template 1.05× theory, n = 1.01), BV against the
  ionisation integral, R_on,sp against the material's unipolar limit,
  subthreshold swing, V_th and field-effect mobility of a MOSFET (NMOS: SS
  81 vs 80.5 mV/dec, V_th 0.457 vs 0.450 V), β, f_T and the Kirk current of a
  BJT, C_max against C_ox.
- `waveform`: a sine, square, pulse, triangle or piecewise-linear voltage on
  one terminal, solved as a sequence of steady states with
  I(t) = I_DC(V(t)) + dQ/dt from the terminal charges; harmonics, phase,
  energy per cycle and the frequency up to which this quasi-static picture
  holds for the device (`transient` is the full time-domain solution).
- Device files can carry a description (`desc`), shown on the Device page
  and kept when saved.
- For Claude: an agent (`.claude/agents/semisim-device-engineer.md`) and a
  skill (`.claude/skills/semisim-device-design`) with the workflow, the file
  format, physics rules and debugging advice. Help topic `Agent toolkit`.
- `tests/test_agent.py` (about a minute and a half; also in CI): the
  toolkit's material table against the core, the breakdown calculator
  against the bundled comparison results, the check on every template, every
  family (check, run, assess), derive, results files, grids, the waveform,
  the transient (reverse recovery, the circuit equation, rectification
  against frequency) and the command line. The GUI smoke test runs the
  short-channel grid in Compare devices, a transient (slider, every tab,
  GIF, results file) and the rectifier example.
- I-V tab, parameter table and comparison cells: with the observed terminal
  left on `auto`, a transfer curve was shown on the source or the drain by
  round-off (their currents are equal and opposite, so a pinned sweep could
  come out negative); equal currents now go to the terminal farther from
  0 V - the drain.
- docs/PHYSICS.md: how the simulator works - the drift-diffusion equations
  and the models in them, the box method, the Scharfetter-Gummel flux, the
  Gummel map with Anderson acceleration and the linear solvers, continuation,
  BDF time stepping with the circuit and stabilized cycles, the numbers
  taken from a solution, the checks and where each part is in the code -
  with five animations (`docs/anim/`: three Manim schematics, and a p-n
  junction from reverse to forward bias and a PiN diode's reverse recovery
  computed by the core; `docs/anim/make_gifs.py` makes them again). The
  README has a `How it works` section; the manual's `How the core works`
  covers the transient and links the page.
- Screenshots: the README's window pictures were from 0.2 to 0.2.6 (no
  Transient tab, older menus) - all fourteen made again with this version by
  `tools/screenshots.py`, which drives the program under a virtual or real
  display and grabs its window (`--list`, one name or all).
- THIRD_PARTY_NOTICES.md: the licences of the MinGW-w64 runtime libraries
  linked into the ready-made Windows core (zip), of the Python packages the
  program uses and of the tools behind the documentation's pictures; the
  README's licence section points to it. Sources: Aitken's Δ² and Skelboe's
  extrapolation of periodic steady states (stabilized cycles), the
  capacitor-input rectifier (Mohan, Undeland and Robbins), Pillow, MinGW-w64,
  Manim. CITATION.cff and the manual's title brought to 0.2.7.

## 0.2.6 (2026-11-29) - short-channel effects grid; comparison grids of your own; results files; themes and plot colours

- Analysis → Short-channel effects: a 3×3 grid of planar (bulk), FinFET
  (tri-gate, 8 nm fin) and gate-all-around (8 nm nanowire) n-FETs at
  L = 100, 30 and 12 nm, all with the same gate stack (EOT 0.94 nm),
  abrupt n+ source/drain and V_DD = 0.7 V - the nine `SCE …` templates.
  The grid computed for this release on both meshes comes with the program
  (18 light copies, 1.2 MB) and shows at once; ▶ Run missing computes cells
  on your computer (each gate-off at V_D = 0.05 and 0.7 V, and its transfer
  curve at both; some minutes for all nine on two cores), and your own
  results take the place of the bundled ones. `Fine mesh`: 2.5-3× the nodes,
  the same verdicts, SS within 0.5 %, DIBL within 6 %. Three views: vertical
  cuts along the channel with the electron density, the edges of the
  depletion regions and equipotentials (the drain's depletion region and
  field reaching the source); the lowest conduction-band edge along the
  channel (the source barrier and how much the drain lowers it); the
  transfer curves. Every panel gives L/λ (natural length), SS, DIBL and a
  verdict (works: SS ≤ 80 mV/dec and DIBL ≤ 100 mV/V). Result: planar works
  at 100 nm and fails at 30 nm (DIBL 296 mV/V, SS 107) and 12 nm (no gate
  control); the FinFET works down to 30 nm and fails at 12 nm (DIBL 224,
  SS 104); gate-all-around still works at 12 nm (DIBL 67, SS 73). Click a
  panel to open that device in the main window or to compute it. PNG export,
  and a GIF that switches V_D. Help topic `Short-channel effects` explains
  why.
- Analysis → Compare devices: a table of up to 6 × 6 devices that you fill
  yourself. Every cell is a whole device file - structure, mesh, models,
  temperature and its own sweep - put in from the editor (`Put the editor's
  device here`) or made from another cell with `Fill a row / column…`: the
  doping of a region, the material of a region or of every region of one
  material (Si → 4H-SiC → GaN), the temperature or the sweep's end voltage.
  `Same sweep for all` copies a sweep to every cell with that terminal.
  ▶ Run missing solves each cell as the Sweep button would and saves it as a
  results file next to the comparison (`<name>.json` + `<name>_results/`), so
  a long comparison can be stopped, continued or left running overnight and
  opens instantly later; a cell changed after its run is marked and counts as
  missing. Views: maps of a cut through every device (field |E|, potential,
  electron and hole densities, net doping, avalanche generation; depletion
  edges, junctions, equipotentials; one colour scale for all) at up to nine
  points of its sweep (GIF export animates the sweep), the I-V curves with BV
  and V_th (each in its panel or all in one plot), and a table of BV, the
  voltage reached, the current density there, R_on,sp, V_th, SS, the peak
  field and the run time (CSV). Any cell opens in the main window. Two
  examples, computed (their results come with the program): one p+n diode in
  Si, 4H-SiC and GaN at two drift dopings (BV 53 / 931 / 1022 V at 1e16 cm⁻³,
  14 / 304 / 333 V at 1e17), and the blocking voltage and on-resistance of
  Si VDMOS cells with three drift dopings next to a superjunction MOSFET (BV
  156 / 86 / 44 / 762 V, R_on,sp 70 / 2.9 / 0.76 / 17 mΩ·cm²). Help topic
  `Comparing devices`. Not yet: IGBT forward blocking does not converge (the
  open-base case), and the `RW: SiC MOSFET 900V` template, built for the
  on-state, punches through its thin p-body at about 75 V in blocking.
- File → Save results / Open results: one .npz file with the device, the
  solver state of every node and the contact voltages it solves, the last
  sweep and the pinned sweeps. Opening it rebuilds the mesh from the device
  (checked against the file's fingerprint) and puts the solution back -
  every tab, and a Run continues from it - without solving. Both grids keep
  one such file per cell. Written to a temporary file first, so a crash never
  leaves half a file. A light copy (`results_light_copy`: device, sweeps and
  maps without the solver state) opens with its curves and solves its state.
- Options → Theme: Dark (as before) or Light, switched at once in every open
  window, the plots and their toolbars. Options → Plot colours…: the colour
  map of every kind of map, the curve palette (SemiSim bright, colour-blind
  safe Okabe-Ito, Tableau 10, Classic matplotlib, or your own colours), the
  band edges, the short-channel grid's V_D curves and the material colours.
  Both are kept in the settings file. Help topic `Themes and plot colours`.
- The settings file keeps every key it holds when the program writes it.
- The core computes the terminal currents and current densities of a state
  that is set (api3_set_state), as at the end of a solve.
- Validation: section 24 (results files, short-channel grid) and section 25
  (comparison grid: variants, Si vs GaN breakdown, saved cells, stale results,
  light copies; the bundled grid; theme colours): 315 checks (250 without the
  templates).

## 0.2.5 (2026-11-17) - native Windows; SiC channel, ionisation and anisotropy; doping profiles

- Native Windows: `install.bat` (runs `install_win.py`) checks Python, makes a
  private environment, keeps the ready-made solver core of a release zip or
  builds one with a MinGW-w64 gcc (UCRT; statically linked, so it needs only
  Windows' own DLLs), runs a self-test and puts SemiSim 3D in the Start menu
  and on the Desktop. The program runs under `pythonw` without a console
  (messages go to `%LOCALAPPDATA%\SemiSim3D\semisim.log`), is DPI-aware and
  reads its environment knobs through the Windows API. `semibuild.py`
  rejects compilers that cannot build a usable core (MSYS/Cygwin, 32-bit,
  ARM, MSVC) with a hint, hashes the source independently of line endings,
  and can cross-build the Windows core on Linux (`--cross`). GitHub Actions
  test Ubuntu, macOS and Windows and attach a Windows zip with the core to a
  release on every `v*` tag; `tests/test_platform.py` checks the build rules
  of all three systems. The installer also works from an IDE's console
  (Spyder): it shows the output of the programs it starts, does not pass on
  the IDE's Python variables or `SEMISIM_SO`, and makes `.venv` anew when it
  is run with another Python than the one `.venv` was made from.
- 4H-SiC MOSFET channels: the surface-mobility switch (Lombardi) now works for
  4H-SiC electrons - surface phonons and roughness with the parameters of
  Uhnevionak (2015) plus Coulomb scattering on the interface charge: the
  oxide and fixed charge and the charge trapped in interface states at the
  nearest SiC/oxide interface, updated as the traps fill, screened by the
  channel electrons. A long-channel NMOS with NO-annealed band-tail traps
  peaks at a field-effect mobility of ~34 cm²/Vs and gives ~12 at 1 MV/cm
  (measured 30-40 and 10-20), and its current rises with temperature above
  threshold at N_A = 5e17. The SiC MOSFET templates use it with NO-annealed
  band-tail traps (D_edge 1.5e13); the 900 V template also has a die scaling
  (3.3 mm², 350 µm substrate): 65 mΩ at 25 °C, ~1.5x at 150 °C (datasheet
  1.38x). Templates can now carry the Sweep page's die values. The SiC
  MOSFET output sweeps now take several minutes (small steps towards
  saturation).
- 4H-SiC c-axis anisotropy: electrons move 1.20x faster along the c-axis,
  holes 0.87x (Burin et al. 2024); the c-axis is a Solver-page option
  (default y, the wafer normal), saved with the device. Vertical drift
  regions have ~17 % less resistance; mobility maps show the in-plane value.
- Incomplete ionisation (Solver page, on by default; 4H-SiC): nitrogen on its
  hexagonal and cubic sites and aluminium with doping-dependent level depths
  (Burin et al.'s compilation). At 300 K ~6 % of 1e18 cm⁻³ Al is ionised (25 %
  at 450 K), so p-type SiC is far less conductive than its doping; depletion
  ionises every dopant, so blocking fields do not change. The 3D Slicer has
  an 'ionised doping' map. Other materials stay fully ionised.
- Doping profiles (Regions page): implants and diffusions added to the
  regions - Gaussian (range, straggle) or erfc through a mask window on a
  face, spreading sideways under the mask edges. The mesh refines at the
  junctions they make; the Structure tab draws the junctions and the mask
  windows. New template 'RW: Si MOSFET 55V (IRLZ44N), diffused' (self-aligned
  p-body and n+ source, channel ~0.55 µm, V_GS(th) ~1.3 V at 250 µA per die,
  datasheet 1.0-2.0 V), an A/B twin of the box version. Device files with
  profiles are version 2.
- Solver: a floating region must be quasi-neutral before and after a
  continuity solve (nodes that a depletion edge swings across are no longer
  rescaled as floating blocks), and with incomplete ionisation the solver's
  quasi-neutral tests use the neutral majority density - SiC diodes reach
  1.2-1.4 kV from equilibrium in one ramp.
- Validation: sections 20-23 (anisotropy, SiC channel mobility, incomplete
  ionisation, doping profiles): 276 checks (220 without the templates).

## 0.2.4 (2026-11-15) - defects in the 3-D current view, steady GIFs

- Current tab: the 3-D view shows the defects of the solved device (voids
  and particles as markers, dislocations as lines, planes; their number in
  the title; `Layers…` → `Defects` hides them) - before, only the Structure
  tab drew them, so a defect could not be found in the current view.
- GIF export: one colour palette for all the frames, no dithering. Each frame
  had its own palette, so the static colour scale and map shimmered and
  drifted from frame to frame; now only the particles move (and the files
  are smaller). The README GIFs are remade with it.
- README: the still picture of the VDMOS flow is gone (the GIFs show it).
- GUI smoke test: the GIF frames share one palette; the defect template
  shows its three defects in the 3-D current view.

## 0.2.3 (2026-11-15) - the current animated in 3-D

- Current tab: `▶ Animate` with `3-D` ticked also animates the 3-D view -
  particles travel through the device along the 3-D current (the field of
  the whole device, not one plane), started with probability ∝ |J| and
  moving at a speed that grows with log |J|, measured in the drawn box so a
  thin device does not slow them. The view can be turned while it runs (the
  frame is projected at the present angle over the kept background), and
  untick `3-D arrows` to see the particles alone. `GIF…` saves the 3-D view
  too, as it is turned. The map and the 3-D view can run together or alone.
- README and manual: animated GIFs of the electron flow in the 55 V VDMOS
  cell - the map with its flowlines, and the 3-D view.
- Validation: 3-D particles in a helical field keep their distance from the
  axis (5.5e-4 after a quarter turn, in a flattened view box) and move with
  the drift: 240 checks (185 without the templates).

## 0.2.2 (2026-11-15) - current flow pictures, R_DS(on), capacitances

- Current tab: `Show` picks the total current J, the electron flow (−J_n,
  where the electrons go) or the hole flow; `Hide below` drops arrows,
  flowlines and particles where |J| is under a fraction of its maximum
  (leakage paths vanish); `log |J|` colours the map on a log scale.
- Flowlines: lines that each carry the same share of the in-plane current -
  contours of a stream function built from the finite-volume face currents
  of the solution, exact in a 2-D device (path-independent to round-off);
  in a VDMOS cell they show the electrons squeezing through the JFET neck
  and fanning out at about 45° into the drift region. Where current leaves
  the plane (3-D devices) evenly spaced streamlines are drawn and labelled.
- `▶ Animate`: particles flow along the current of the in-plane map, started
  with probability ∝ |J| and moving at a speed that grows with log |J|;
  `Particles`, `Speed`, and `GIF…` saves the animated map.
- R_DS(on): the I-V tab extracts it from an output curve (slope at
  V_DS → 0) or a transfer curve taken at a small V_DS - per simulated cell,
  specific (mΩ·cm², cell footprint) and, with the new `Power device` section
  of the Sweep page (active area, series resistance outside the mesh,
  package), for the die. Analysis → `On-resistance by region…` splits the
  dissipated power J·∇E_F over the regions (channel, JFET, drift,
  substrate) and gives each one's share R_i = P_i/I².
- Capacitances: `Capacitances (quasi-static C-V)` on the Sweep page adds the
  capacitance matrix C_ij = dQ_i/dV_j at every point (each terminal moved by
  a few mV and re-solved). A terminal's charge is Gauss's law around its part
  of the device (its contacts and the semiconductor of the same majority
  carrier connected to them), so no large node charges cancel. A MOSFET
  drain sweep gives the datasheet curves C_iss, C_oss, C_rss (new C-V panel,
  log axis) and Q_oss, E_oss, C_o(tr), C_o(er); a diode or MOS capacitor
  gives C(V). Exact at low frequency in the off state (reciprocity and
  charge conservation are reported, ~1e-6); approximate when a channel
  joins two terminals (flagged). Analysis → `Capacitances at this bias…`
  gives the full matrix. CSV export includes the curves.
- Results: the largest field in the insulators (a gate oxide) and where it
  is - the design limit of SiC trench MOSFETs.
- Defects: `Interface traps 4H-SiC/SiO2: band tail`, acceptor states rising
  exponentially towards E_c (Potbhare et al. 2006/2008: D_edge 5.7e13
  cm⁻²eV⁻¹, E_t 67 meV).
- Limitations documented: the Lombardi surface mobility is silicon only (a
  4H-SiC channel keeps its bulk mobility, so SiC channel resistance comes
  out several times too low), no c-axis mobility anisotropy, uniform
  doping only, capacitances quasi-static (no AC solver, no switching gate
  charge).
- Device files keep the C-V option and the power-device settings (checked
  when a file is opened).
- Validation: section 19 (25 checks: junction and MOS capacitance against
  the depletion formula and the exact low-frequency curve, Gauss oxide
  field, reciprocity and charge conservation of a VDMOS, C_o(tr)/C_o(er),
  R_DS(on) slope and Joule shares of a resistor bar, VDMOS flowlines against
  the drain current, particle tracking, the SiC band tail): 238 checks (183
  without the templates).

## 0.2.1 (2026-11-10) - fixes from the physics and code review

- Material parameters: silicon low-field mobility is now Masetti et al.
  1983 (it mixed Masetti's and Arora's parameters: electrons were 6–14 % too
  high at 1e16–1e17 cm⁻³, 50 % at 1e20); silicon saturation velocity and β
  follow Canali's temperature laws (v_sat,n 22 % lower at 400 K); every
  material has its own mobility temperature exponents (silicon's were used
  for all); GaAs and InP electron mobility from Sotoodeh et al. 2000.
- 4H-SiC: radiative coefficient 1.5e-12 cm³/s (it was 1e5 too small), hole
  mobility N_ref 1.76e19 cm⁻³ (it was 7.5x too small: holes 17–25 % too slow
  at 1e18–1e19), electron affinity 3.7 eV (SiC/SiO₂ offset 2.75 eV).
- Si radiative coefficient 4.73e-15 cm³/s (Trupke 2003); the neutron-damage
  (Perugia) traps take the cross-sections of the cited paper; AlGaN bowing
  cited to the right paper.
- Avalanche: a bias point counts as converged only when the impact-
  ionisation generation has settled (its total and the extrapolated rest of
  the multiplication series) or lies below the current resolution; currents
  just below breakdown crept up by 15–25 % on re-solving, now by a few per
  cent at most, and that remaining uncertainty is added to the resolution
  floor. The breakdown voltages are unchanged.
- I-V analysis: the diode ideality uses kT/q at the sweep's temperature and
  fits the straightest two decades (no series-resistance roll-off); V_th
  subtracts V_DS/2 in the linear region and uses √I_D in saturation; SS is
  the steepest decade above the resolution floor; f_T is taken per interval
  at the right collector current (the Kirk peak sat at the wrong current on
  coarse sweeps); the extraction functions are module-level and tested.
- Results: the convergence flag belongs to the solution shown (pinned and
  A/B results showed the last solve's), and the Kirchhoff line checks the
  contacts' own fluxes (it was zero by construction).
- Robustness: more than 32 contacts or 16 materials is an error (they were
  dropped silently); device files are checked before they are applied (a bad
  file leaves the editor unchanged and names the field); Run refuses
  non-positive sizes, inverted regions and temperatures outside 20–2000 K;
  the core's grid and node getters return NaN for a bad index instead of
  crashing.
- Help and manual: limitations (Boltzmann statistics, full ionisation, no
  negative differential mobility, breakdown above the ionisation data's
  field range, low-current accuracy, limits) and the About text updated.
- Validation: section 18 (25 checks: mobility tables, temperature, limits,
  the extraction functions on exact curves) and a coarse-sweep f_T check:
  213 checks (158 without the templates).

## 0.2 (2026-11-09) - still a test version

- Three new templates:
  - `RW: Si PNP power BJT 250V (MJ21193)` and `RW: Si NPN power BJT 250V
    (MJ21194)`: a 3-D section of a vertical power transistor with a comb
    (interdigitated) emitter - emitter and base-contact fingers joined by
    bus bars; shows current crowding, high injection and quasi-saturation,
    with hFE inside the datasheet limits.
  - `RW: Si lateral PNP LDO 1A (LM2940)`: one round-emitter cell of the
    lateral PNP pass transistor of a bipolar LDO regulator, on the
    triangular mesh; its sweep shows dropout (saturation, rising base and
    substrate current).
- MIT licence ([LICENSE](LICENSE)) and a citation file
  ([CITATION.cff](CITATION.cff)); a note on trademarks and part numbers.
- Sources: the datasheets and patents behind the new templates, Hauser,
  Kirk and Webster for the effects they show, five citations that were
  missing (Ibbetson, Vegard, Fang-Howard, Dowell-Jarratt,
  Sutherland-Hodgman) and updated company names; the Lombardi
  surface-mobility parameters are traced to Lombardi et al. (1988), with an
  open-access paper that lists them.
- Impact ionisation (avalanche breakdown) in the core: Chynoweth law with
  the van Overstraeten - de Man coefficients for Si (GaAs, 4H-SiC and GaN
  from the literature), an optical-phonon temperature factor, F along the
  current; Solver page switch, `log10 G avalanche` in the 3D Slicer, and an
  avalanche breakdown voltage in the I-V tab instead of the old heuristic
  knee (kept for runs with the model off).
- BJT analysis in the I-V tab: every sweep point stores the device's
  electron and hole charge; Gummel sweeps get a third panel with the current
  gain and the quasi-static f_T against I_C (Kirk effect: the fall past the
  f_T peak); output curves get the Early voltage.
- Current tab: `Contact` and the panel 'Current under a contact' - the
  current density through a contact node by node (emitter current
  crowding), with max/mean and centre/edge ratios.
- Comparing designs: `Pin sweep` and `Pins…` (reference curves drawn under
  later sweeps, with their own parameters; show/hide, rename, colour,
  remove, CSV, show the fields of a pin) and `A/B compare…` (capture two
  designs - whole editor state - or two variants of a template, run the
  same sweep on both).
- Visibility: `Panels ▾` on every plot tab hides panels (the rest get the
  room); `Layers…` (Structure and Current tabs) hides regions, contacts and
  defects in the 3-D view (optionally in the section), sets the opacity of
  each part - or of all regions and all contacts (see-through contacts) -
  and can show the insulators in 3-D.
- Current tab: the device structure under the current arrows - `Map`:
  `|J|`, `structure` or `|J| + structure` in the in-plane map, `Structure in
  3-D` around the 3-D arrows, with its own `Opacity` slider (parts hidden or
  given an opacity in `Layers…` keep it).
- I-V tab `Table…`: the parameters of the last sweep and the pinned sweeps
  side by side (V_th, SS, I_on/I_off, n, J_0, V_A, BV, β, f_T, V_M, noise
  margins …) with the temperature and physics models of each, differences
  from a chosen reference column (mV, ×, %), copy as tab-separated text,
  CSV export.
- Five templates with A/B variants (55 in all), group `BJT effects &
  breakdown`: Kirk effect (collector 1e16 / 1e17), emitter current crowding
  (one 20 um emitter / four 5 um fingers), Early effect (base 5e16 / 2e17),
  Si p+n avalanche diode (impact ionisation on / off), NPN BV_CBO / BV_CES /
  BV_CEO.
- A floating terminal whose swept terminal is the one observed (the open
  base of BV_CEO) is plotted as an I-V curve with the open terminal's
  voltage. With impact ionisation on, sweeps end after two failed points in
  a row.
- Device files remember the impact-ionisation switch; the old files open as
  before.
- Validation: section 17 (avalanche breakdown against the ionisation
  integral and Baliga's closed form, its temperature dependence, the stored
  charge, the transit time of a short-base diode, the Early-voltage and f_T
  extraction); section 9 covers the 55 templates (187 checks with
  `--templates`).

## 0.1 (2026-10-08) - first public version (test version)

The first public release. SemiSim 3D was developed privately before this
(internal versions 7.x); 0.1 starts the public numbering.

- 3-D drift-diffusion core in C with OpenMP: box method on graded
  rectangular meshes or triangular prisms, Scharfetter-Gummel fluxes,
  Newton-Poisson with multigrid CG, BiCGSTAB with aggregation multigrid, a
  Gummel map with Anderson acceleration, adaptive bias continuation with a
  sweep predictor, adaptive mesh refinement.
- Physics: heterojunctions, band-gap narrowing, doping- and field-dependent
  mobility with surface mobility, SRH/Auger/radiative recombination, quantum
  confinement (MLDA), gate tunnelling, metal contacts with real barrier
  heights, GaN polarisation, defects (deep levels, interface traps, voids,
  particles, dislocations, radiation damage).
- Python/Tk interface: device editor, 47 templates, bias points and sweeps,
  nets and floating terminals, 3-D structure and solution views, I-V
  analysis, help with the full manual.
- Linux, WSL2 and macOS: `install.sh`, automatic build of the core
  (`semibuild.py`), CI on Ubuntu and macOS.
- Validation: `validate.py`, 167 checks against closed-form theory (47 templates).

Known gaps: see Limitations in [docs/MANUAL.md](docs/MANUAL.md#limitations).
