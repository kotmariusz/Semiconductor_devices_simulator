# How SemiSim 3D works: the physics and the numerics

This page explains what the simulator computes and how it gets there: the
equations, how they are put on a mesh, how the system is solved, how time
enters, what numbers are taken from a solution, and how all of it is
checked. It is written for a reader who knows a little semiconductor physics
and wants to see inside. The compact list of what the core implements is in
the manual ([How the core works](MANUAL.md#how-the-core-works)), what it
does not model under [Limitations](MANUAL.md#limitations), and every model's
source in [SOURCES](SOURCES.md).

The two animations computed by the simulator show converged solutions of
the core, frame by frame; the three drawn with Manim are schematics. How to
make them again: [the animations](#9-the-animations-on-this-page).

1. [The model: drift-diffusion](#1-the-model-drift-diffusion)
2. [From equations to numbers: the box method](#2-from-equations-to-numbers-the-box-method)
3. [The current along an edge: Scharfetter-Gummel](#3-the-current-along-an-edge-scharfetter-gummel)
4. [Solving the nonlinear system](#4-solving-the-nonlinear-system)
5. [Time: transient simulation](#5-time-transient-simulation)
6. [Numbers from a solution](#6-numbers-from-a-solution)
7. [How it is checked](#7-how-it-is-checked)
8. [Where it is in the code](#8-where-it-is-in-the-code)
9. [The animations on this page](#9-the-animations-on-this-page)

## 1. The model: drift-diffusion

Every point of a semiconductor carries three unknowns: the electrostatic
potential $`\psi`$ and the quasi-Fermi potentials $`\varphi_n`$,
$`\varphi_p`$ of the electrons and holes. Three equations tie them together.

**Poisson's equation**: the potential follows the charge,

```math
\nabla\cdot\left(\varepsilon\,\nabla\psi\right) = -q\left(p - n + N_D^+ - N_A^-\right) - \rho_\text{traps} - \rho_\text{fixed}
```

**Continuity**: carriers are conserved, apart from generation $`G`$ and
recombination $`R`$,

```math
\frac{\partial n}{\partial t} = \frac{1}{q}\,\nabla\cdot\mathbf J_n + G - R,
\qquad
\frac{\partial p}{\partial t} = -\frac{1}{q}\,\nabla\cdot\mathbf J_p + G - R
```

**Drift-diffusion currents**: drift in the field plus diffusion down the
density gradient (Einstein's relation $`D = \mu\,kT/q`$), which together
make the current flow down the gradient of the quasi-Fermi potential,

```math
\mathbf J_n = q\mu_n n\,\mathbf E + qD_n\nabla n = -q\mu_n n\,\nabla\varphi_n,
\qquad
\mathbf J_p = q\mu_p p\,\mathbf E - qD_p\nabla p = -q\mu_p p\,\nabla\varphi_p
```

**Carrier densities** (Boltzmann statistics) close the system: with
$`V_T = kT/q`$ and the band edges $`E_c = -q\psi - \chi`$,
$`E_v = E_c - E_g`$,

```math
n = N_c \exp\!\left(\frac{-q\varphi_n - E_c}{kT}\right),
\qquad
p = N_v \exp\!\left(\frac{E_v + q\varphi_p}{kT}\right)
```

Everything else the program models enters these four lines as a
coefficient or a source:

| Effect | Model (sources in [SOURCES](SOURCES.md)) | Enters as |
|---|---|---|
| Mobility | Masetti (Si), Caughey-Thomas/Arora (other materials), velocity saturation per edge; Lombardi surface mobility; 4H-SiC c-axis anisotropy | $`\mu_n`$, $`\mu_p`$ |
| Recombination | SRH with doping-dependent lifetimes, Auger, radiative; SRH through every deep level | $`R`$ |
| Avalanche | Chynoweth law, $`G = (\alpha_n\lvert J_n\rvert + \alpha_p\lvert J_p\rvert)/q`$ | $`G`$ |
| Heterojunctions, band-gap narrowing, quantum confinement (MLDA), image force | the band edges and densities of states of each node | $`E_c`$, $`E_v`$, $`N_c`$, $`N_v`$ |
| Incomplete ionisation (4H-SiC) | Boltzmann occupancy of the dopant levels | $`N_D^+`$, $`N_A^-`$ |
| Traps, interface states, oxide charge | occupancy from SRH statistics | $`\rho_\text{traps}`$, $`\rho_\text{fixed}`$, $`R`$ |
| Ohmic contacts | $`\varphi_n = \varphi_p = V`$, $`\psi`$ from charge neutrality | boundary values |
| MOS gates | the oxide as a capacitor $`C_\text{ox}(V_G' - \psi_s)`$, or a meshed insulator | boundary flux |
| Schottky contacts, gate oxides | thermionic emission; Tsu-Esaki/WKB tunnelling | contact currents |

An applied voltage is a quasi-Fermi potential: an ohmic terminal at $`V`$
pins both $`\varphi_n`$ and $`\varphi_p`$ to $`V`$ at its nodes. The
potential is measured from the intrinsic level of the first semiconductor.

## 2. From equations to numbers: the box method

![Box method: a graded mesh, one node's box, the fluxes through its faces and the balance they make](anim/box_method.gif)

The device is covered by a mesh: a graded rectangular grid (fine where
junctions, gates and interfaces are, coarse elsewhere, and on request refined
where the solution bends), or triangular prisms that follow round and sloped
outlines (a 2-D Delaunay triangulation extruded along one axis). Each node
$`k`$ owns a box: on the rectangular grid the cell between the mid-planes to
its neighbours, on the prism mesh the Voronoi cell of the triangulation. Each
equation is integrated over the box, and Gauss's theorem turns the divergence
into a sum of fluxes through the faces:

```math
\sum_{b} A_{kb}\,F_{kb} = V_k\,S_k
```

with $`A_{kb}`$ the area of the face between node $`k`$ and its neighbour
$`b`$, $`h_{kb}`$ their distance and $`V_k`$ the box's volume. For
Poisson's equation the flux is the electric displacement through the face
and the source is the charge:

```math
\sum_b \frac{A_{kb}}{h_{kb}}\,\varepsilon_{kb}\left(\psi_b - \psi_k\right) + V_k\,\rho_k = 0
```

($`\varepsilon_{kb}`$ the harmonic mean of the two sides), and for the
electrons

```math
\sum_b A_{kb}\,J_{n,kb} = q\,V_k\left(R_k - G_k + \frac{\partial n_k}{\partial t}\right)
```

What leaves box $`k`$ through a face enters its neighbour, so charge and
carriers are conserved exactly, whatever the mesh. That is why the terminal
currents of a solution add up to zero (Kirchhoff) to round-off, and why a
terminal's current can be taken as the flux out of its contact nodes. A free
surface is a face through which nothing flows; an interface between two
materials is a face with a material on each side.

## 3. The current along an edge: Scharfetter-Gummel

![Scharfetter-Gummel: the density between two nodes, linear interpolation against the exponential profile, for a growing potential drop](anim/sg_flux.gif)

The flux through a face needs the current density on the edge between two
nodes. The densities change by orders of magnitude over a few nanometres, so
a linear interpolation between the nodes is badly wrong: on any practical
mesh it gives oscillating, even negative densities. Scharfetter and Gummel
solved the 1-D drift-diffusion equation exactly along the edge, for a
constant field and a constant current between the two nodes. The density
between them is then an exponential, and the current

```math
J_{n,ab} = \frac{q\,\mu_n V_T}{h}\Big[\,n_b\,B(\Delta) - n_a\,B(-\Delta)\,\Big],
\qquad
\Delta = \frac{\psi_b - \psi_a}{V_T},
\qquad
B(x) = \frac{x}{e^{x} - 1}
```

(the hole current the same with the roles of $`a`$ and $`b`$ swapped). With
no field it is plain diffusion, $`J \propto n_b - n_a`$; with a strong
field one of the two Bernoulli weights vanishes and the density of the
upstream node is carried along (upwinding). The densities stay positive and
the flux is exact for the exponential profiles a junction has, whatever the
mesh spacing.

In the core $`\Delta`$ also carries the band edges' change along the edge
(heterojunctions, band-gap narrowing, quantum confinement, the image-force
barrier), so a graded band is part of the same formula. The mobility is
taken per edge: the low-field value of the two nodes, reduced by velocity
saturation in the field that drives the carriers along that edge.

## 4. Solving the nonlinear system

With three unknowns per node, a 100,000-node device is a nonlinear system
of 300,000 equations. The core has two ways to solve it: **Newton's method
on all equations at once** where a direct linear solver fits the mesh (the
default, `auto`, since 0.2.8), and the **Gummel map** - one equation at a
time, the others held, repeated until nothing changes, and accelerated -
for everything else (large 3-D meshes, prism meshes) and as the fallback.

### The coupled Newton method

The unknowns are $`\psi`$, $`n`$ and $`p`$ of every node, and every
iteration solves the linearised system

```math
J(x_k)\,\Delta x = -F(x_k), \qquad x_{k+1} = x_k + \lambda_k\,\Delta x
```

where $`F`$ is the box-method residual of the three equations (section 2)
and $`J`$ its Jacobian: a 3 × 3 block for every node and each of its six
neighbours - the derivatives of the Scharfetter-Gummel fluxes, of the
recombination, of trapped and ionised charge. The rows are scaled by their
largest entry and the columns by $`V_T`$ for $`\psi`$ and by the
densities for $`n`$, $`p`$, so that 40 decades of density look alike to the
solver. The step length $`\lambda_k`$ comes from Deuflhard's natural
monotonicity test: a step is cut back until the next simplified Newton
correction (the same factors, the new residual) has shrunk.

* **The linear solver** is the program's own. A device one cell across in
  two directions gives a banded matrix (LAPACK-style banded LU). Otherwise
  the grid is ordered by **nested dissection** (George 1973): the box is cut
  in two by a plane of nodes across its longest side, the halves are cut the
  same way down to boxes of 16 nodes, and the planes are numbered last. The
  factorisation is **multifrontal** (Duff and Reid 1983): every box and
  every cutting plane is a small dense matrix (a front) that receives the
  updates of its children, is factorised with partial pivoting among its own
  rows, and passes its Schur complement to its parent. Fill stays in the
  fronts: for a 2-D layer of 4,000 nodes one factorisation is ~2·10⁸
  operations and 14 MB, ~30 ms.
* **2-D devices.** A device built as a 2-D cross-section extruded along z
  has the same equations in every z-layer once its state is the same in
  every layer. The core checks this on the assembled system (every row,
  scaled, against the middle layer's - with the z-couplings, which cancel,
  folded in), solves the middle layer's 2-D system and gives every layer the
  same update. A 3-D factorisation of the same mesh would cost ~50× more.
* **Lagged terms.** Mobility, avalanche generation, tunnelling and the
  metal-contact exchange are re-evaluated at every iteration from the
  current state. The velocity-saturation mobility of each edge depends on
  the quasi-Fermi potential and $`\psi`$ at its two nodes only; near the
  solution its derivatives join the Jacobian - without them a saturated
  channel converges linearly (a GaN HEMT at 0.75 per iteration, 40
  iterations; with them in 4-6). Far from the solution they are left out:
  the lagged iteration is the more robust there.
* **Reused factors.** While the updates shrink at least threefold per
  iteration, the next one reuses the last factorisation (a simplified
  Newton step costs a solve, ~10 % of a factorisation); the final step of a
  steady state is always a fresh one, which takes the residual to round-off.
* **Convergence.** The update must fall below the tolerance (1e-8 V by
  default) and the terminal currents must have settled. A state whose
  scaled residual is at round-off is accepted whatever the update says: in
  a floating region (no contact to its majority carriers) the Jacobian is
  nearly singular and round-off alone produces updates of 10⁻⁴ V.
* **Continuation and fallback.** As for the Gummel loop below, a bias is
  reached in steps, the next from the extrapolation of the last two; the
  step grows by the square root of the target over the first Newton update
  (the predictor's error). A Newton step that is damped to a few per cent
  three times, or stalls, fails early; the bias step is shortened, and
  where it still fails the Gummel loop takes over from the step's start.

Newton's error falls quadratically, so its last update bounds it; the
Gummel loop converges linearly and stops when its updates are small, which
can leave it short of the solution by more than the update suggests. On
the IGBT template's on-state at 4.4 V, both at their default tolerances
against a solution 1000× tighter: Newton 4·10⁻¹⁰, the Gummel loop 3·10⁻⁶.

| benchmark (2 cores) | Gummel loop | coupled Newton |
|---|---|---|
| VDMOS output sweep, 21 points (14,608 nodes) | 202 s | 7.7 s |
| VDMOS transfer sweep, 21 points | 91 s | 16 s |
| GaN HEMT output sweep, 21 points (8,976 nodes) | 99 s | 13 s |
| IGBT on-state sweep, 26 points (19,776 nodes) | 167 s | 10 s |
| VDMOS gate turn-off transient, 20 ns | > 560 s (stopped at 9 of 20 ns) | 58 s |
| IGBT turn-off transient with tail, 1 µs | gave up at 0.31 µs after 420 s | 84 s |

(`tools/bench.py`; the currents agree within 4·10⁻⁵, the Gummel loop's own
error.)

### The Gummel map

```mermaid
flowchart LR
    X["state x = (ψ, φn, φp)"] --> M["mobility, recombination<br/>and band data from x"]
    M --> N["electron continuity<br/>(linear at fixed ψ)"]
    M --> P["hole continuity<br/>(linear at fixed ψ)"]
    N --> S["Poisson at the new φn, φp<br/>(Newton)"]
    P --> S
    S --> G["g(x) = (ψ*, φn*, φp*)"]
    G --> A["Anderson mixing of<br/>the last ≤ 12 iterates"]
    A --> C{"converged?"}
    C -- no --> X
    C -- yes --> R["bands, fields, currents"]
```

* **Continuity** is linear in the densities once the potential is fixed:
  one sparse linear system per carrier. The densities span 40 decades and
  more (10¹⁹ cm⁻³ in a contact region, far below 1 cm⁻³ in a depleted
  one), so the system is
  solved for the density divided by a per-node scale, with each row scaled
  too: the linear solver's tolerance then means the same relative accuracy
  for every node. Solver: BiCGSTAB, preconditioned with an algebraic
  multigrid built by aggregation (its prolongation weighted with the
  Slotboom factors, so that the coarse levels see the exponential
  densities).
* **Poisson** at fixed quasi-Fermi potentials is nonlinear (the densities
  depend exponentially on $`\psi`$): Newton's method with a backtracking line
  search; each Newton step is a symmetric positive definite system, solved
  by conjugate gradients with an aggregation multigrid preconditioner.
  Trapped charge and its derivative enter the Newton step.
* **Anderson acceleration** treats one sweep through the equations as a
  fixed-point map $`x \mapsto g(x)`$ on the whole state and combines the
  last iterates (up to 12) into the next one, the way a secant method
  would. A plain Gummel loop converges slowly under strong injection, where
  the equations are strongly coupled; Anderson mixing makes it practical.
* **The maximum principle**: in a steady state no quasi-Fermi potential can
  lie outside the range of the terminal voltages, so the iterates are
  clamped to it. A continuation step's start is clamped to the range of its
  own voltages and the target's together: clamped to the target's alone, a
  level left at the bias the step comes from can land far from the
  potential of a depletion layer the step has not moved yet, and the
  density overflows (seen on a 4H-SiC PiN on its way back from −1200 V).
* **Continuation**: a bias is reached in steps, each starting from the
  extrapolation of the previous ones; gates are ramped before drains, and
  a sweep's next point starts from the secant prediction through the last
  two. A failed step is retried shorter; where the iteration count is set by
  the Gummel contraction rather than by the step length, fewer and longer
  steps are taken. Steps on the way are solved to a looser tolerance (they
  only have to lead to the target), except on the way towards breakdown
  (a step that widens the span of the terminals' voltages) with impact
  ionisation or band-to-band tunnelling on: near breakdown a loosely solved
  state can pass for converged with its current orders of magnitude off.
  On the way back they stay loose, so a step can cross a fold (from a
  snapback's high-current branch, which ends at the holding point, back to
  the low-current branch). When a bias cannot be reached, the solve keeps
  the last state solved to the full tolerance - its last step, solved
  fully once more, or an earlier one - and reports the voltage it reached.
* **Terminal currents** are the flux balance of each contact's nodes.
  They add up to zero over all terminals; each terminal reports the better
  resolved of its own flux and minus the sum of the others, with a
  round-off resolution floor (currents below it are marked as noise).

Each frame below is one converged solve of this loop: a 1-D silicon p-n
junction (10¹⁷ cm⁻³ on both sides) with the anode stepped from −2 V to
+0.75 V. In reverse the space-charge region widens and empties; forward,
the quasi-Fermi levels split by $`qV`$ across the junction
($`np = n_i^2 e^{qV/kT}`$, the law of the junction), the minority carriers
are injected and the current rises exponentially.

![A Si p-n junction from -2 V to +0.75 V: bands and quasi-Fermi levels, electron and hole densities, the current](anim/pn_bias.gif)

## 5. Time: transient simulation

In a transient the time derivatives in the continuity equations are kept.
They are replaced by backward differentiation formulas (BDF): with the step
$`h`$ and the ratio $`\omega = h/h_\text{prev}`$ of the step to the one
before, the second-order formula on a variable step is

```math
\left.\frac{\partial n}{\partial t}\right|_{t+h} \approx \frac{1}{h}\left[\frac{1+2\omega}{1+\omega}\,n(t+h) - (1+\omega)\,n(t) + \frac{\omega^2}{1+\omega}\,n(t-h_\text{prev})\right]
```

(BDF1, backward Euler, for the steps after a corner of the input). Every
time level is then a nonlinear solve like a steady state, with a storage
term in every box. Poisson's equation holds at every instant: the field
follows the charge at once, and the current through a terminal is its
conduction current plus the displacement current, the time derivative of
its electrode's charge (by Gauss's law, with the same BDF formula, so the
terminal currents still add up to zero at every step).

```mermaid
flowchart TD
    H["held levels: the last two accepted states"] --> Q["predict the new level<br/>(polynomial through the held levels)"]
    Q --> L["solve the new level: Poisson + continuity<br/>with the BDF storage terms and the circuit"]
    L --> E{"local error ≤ rtol?"}
    E -- yes --> K["accept; the error sets the next step"]
    E -- no --> J["reject; shorter step"]
    J --> L
    K --> H
```

* **Step size.** The local truncation error is estimated from the
  difference between the new level and the polynomial extrapolation of the
  held levels (Milne's device); the step is accepted when it is below
  `rtol` and the next step follows from it. The observed order of accuracy
  is checked: 0.99 for backward Euler and 2.01 for BDF2 (validate.py
  section 26).
* **Solver.** Wherever the coupled Newton method of section 4 fits the mesh
  (a quasi-1-D device, a 2-D device, a small 3-D mesh), a time level is
  solved by it, the storage terms added to the Jacobian's diagonal;
  mobility, avalanche, tunnelling and the metal-contact exchange are
  re-evaluated at every iteration but held in the Jacobian. Large 3-D meshes
  use the Gummel loop of section 4 with the storage terms in (slower:
  minutes to hours).
* **The circuit.** One terminal is driven by a source through a series
  $`R`$ and $`L`$, or by a current source; optionally a load capacitor
  $`C`$ (with a resistor across it) in series. In the Newton path the
  circuit adds one unknown, the terminal voltage, and one equation, solved
  together with the device; in the Gummel path a secant iteration finds the
  terminal voltage that satisfies the circuit. A circuit netlist (since
  0.2.9: R, L, C, sources, compact diodes, switches, a DC motor) is reduced
  at every time level to its Norton equivalent at up to four device ports,
  $`G V + I = S`$, and the port voltages join the coupled Newton system -
  one bordered column per port.
* Dopant ionisation stays in equilibrium with the carriers at every
  instant. Deep traps do too, unless trap dynamics is on (since 0.2.9):
  then every level's occupancy $`f`$ is a state of its own, filled and
  emptied at its capture and emission rates by the same BDF formula,
  $`\partial f/\partial t = c_n n (1-f) + e_p (1-f) - (e_n + c_p p) f`$,
  with its derivatives in the Newton rows of its node.

The animation is the template `Transient: Si PiN reverse recovery (t_rr)`:
a 600 V diode carries 10 A, then the source swings to −300 V. The current
falls through zero, but the electron-hole plasma stored in the n⁻ region
(a few 10¹⁶ cm⁻³, hundreds of times its doping) keeps the diode conducting
backwards until it is swept out from the anode side and recombines; then the
junction blocks and the current dies away. The run keeps the solved state at
evenly spaced moments, and each frame puts one of them back into the core.

![Reverse recovery of a Si PiN diode: the current and voltage, and the stored electron-hole plasma swept out of the drift region](anim/reverse_recovery.gif)

### Stabilized cycles

![Stabilized cycles: cycle-end values approaching the periodic state, and the extrapolated jump to their limit](anim/stabilized_cycles.gif)

With a periodic source the interesting answer is usually the periodic state
reached after the start-up has died away. With **Stabilized cycles** on, the
run goes on cycle after cycle until a cycle repeats the one before: the
state at the end of a cycle - every contact's current and charge, the
terminal and load voltages, the stored electron and hole charge - must
differ from the state at its start by less than the tolerance (each
relative to its peak or swing over the cycle), and so must the estimated distance
to the periodic state. When the changes shrink geometrically with ratio
$`\rho`$, the remaining distance is about $`d\,\rho/(1-\rho)`$ for a last
change $`d`$.

A smoothing capacitor makes this slow: it charges by a small fraction per
cycle (a 5 µF capacitor with 200 Ω across it takes about 80 cycles). Its
voltage at the cycle ends then approaches its limit geometrically, and
Aitken's $`\Delta^2`$ extrapolation jumps there,

```math
V_\infty \approx V_k - \frac{(V_k - V_{k-1})^2}{V_k - 2V_{k-1} + V_{k-2}}
```

once four cycle ends since the last jump shrink consistently: the ratios
$`r`$ of the last two changes lie between 0.3 and 0.999 and agree to within
$`(1-r)/4`$. The cycles after the jump verify it: the run only stops when a whole cycle
repeats. The capacitor template is stable after about 15 cycles instead of
77; validate.py compares the extrapolated search with plain cycling and
with the exact phasor solution of an RC circuit around a resistor bar.

### Small-signal AC (0.3.0)

At a steady state $`x_0`$ the device equations are $`F(x_0) = 0`$, and a
small voltage $`\delta V\,e^{j\omega t}`$ on one terminal moves the state by
$`\delta x\,e^{j\omega t}`$ with

```math
\left(J + j\omega\,C\right)\delta x = -\frac{\partial F}{\partial V}\,\delta V,
```

$`J`$ the Jacobian of the steady state and $`C`$ the storage matrix of the
transient (the time derivatives of the charges) - the sinusoidal
steady-state analysis of Laux (1985). The terms the Newton iteration lags
(field-dependent mobility, tunnelling, the metal contacts, avalanche) are
added to $`J`$ exactly, as a sparse matrix of finite differences with
coloured columns, so at $`\omega \to 0`$ the admittance is the DC
conductance. The complex system is solved by GMRES, preconditioned by the
complex factors of the program's own sparse direct solver (six real unknowns
per node), which serve many frequencies. The terminal currents of every
port give the admittance matrix $`Y(\omega)`$; from it $`f_T`$ ($`|h_{21}| = 1`$),
$`f_\text{max}`$ (Mason's $`U = 1`$) and $`C(\omega) = \text{Im}\,Y/\omega`$.

### Fermi-Dirac statistics (0.3.0)

With the switch on, $`n = N_c F_{1/2}(\eta_n)`$. It is written as
Boltzmann's density times a degeneracy factor,

```math
n = N_c\,e^{\eta_n}\,\gamma_n, \qquad \gamma_n = \frac{F_{1/2}(\eta_n)}{e^{\eta_n}} \le 1,
```

and $`\ln\gamma_n`$ joins the band parameters that the Scharfetter-Gummel
flux already carries (band-gap narrowing, quantum potential): an exact
equilibrium and the generalised Einstein relation follow. The Poisson,
equilibrium and metal-contact equations use the exact densities, and the
Newton Jacobian has $`\partial\ln\gamma/\partial n`$.

### Self-heating (0.3.0, phase 1)

After a bias point the lattice temperature solves
$`-\nabla\cdot(\kappa(T)\nabla T) = H`$ on the same mesh (the box method,
Picard iterations for $`\kappa(T)`$). Every edge's heat is its current times
the drop of its quasi-Fermi potential, and every node adds the recombination
heat:

```math
H = \sum_\text{edges} \tfrac12\left[I_n(\varphi_{n,a}-\varphi_{n,b}) + I_p(\varphi_{p,a}-\varphi_{p,b})\right] + q\,U\,(\varphi_p - \varphi_n)\,\Delta V ,
```

which sums exactly to $`\sum V_c I_c`$ (Wachutka 1990, without the Peltier
and Thomson terms). The device is then solved again at the ambient plus the
power-weighted mean rise until that temperature settles.

### Fields, critical fields and breakdown from one solution (0.3.1)

The field $`\mathbf E = -\nabla\psi`$ is differenced only between nodes of
one material (one-sided at a material boundary), so an oxide keeps its own
field. Each semiconductor node's critical field is the peak field of a
one-sided abrupt junction on its doping at breakdown, where the ionisation
integral (the solver's impact-ionisation coefficients) reaches one; an
insulator's is its dielectric strength (McPherson 2003). The Results tab follows the field line
through the peak field, integrates the ionisation along it and estimates the
breakdown voltage by scaling that line's field like an abrupt junction's
depletion layer ($`E \to kE(x/k)`$, the drop $`\to k^2`$ times) until the
integral is one.

### Process implants (0.3.1)

A recipe (ion, energy $`E`$, dose $`\Phi`$) takes the projected range
$`R_p`$, its straggle $`\Delta R_p`$ and the lateral straggle
$`\Delta R_\perp`$ from a range table (interpolated in $`\log E`$;
approximate, within ~15-20 % of SRIM; BF2 is boron at 11/49 of the energy).
A beam tilted by $`\theta`$ stops at the depth $`R_p\cos\theta`$ with the
vertical variance $`(\Delta R_p\cos\theta)^2 + (\Delta R_\perp\sin\theta)^2`$;
an ion found at depth $`d`$ entered the surface $`d\tan\theta`$ back along
the beam, so the mask window and each mask box (height $`h`$, shadow
$`h\tan\theta`$) are applied at the entry point with Gaussian edges of the
lateral straggle (products of error functions). Rotations (1, 2 or 4) share
the dose. An anneal at $`T`$ for $`t`$ adds $`2Dt`$ to every variance
(Fair's intrinsic diffusivities, an enhancement factor for transient
enhanced diffusion) and reflects the profile at the surface (an image
term); as implanted, the Gaussian is renormalised so that the whole dose
stays in the silicon. Recipe implants of one species add up and are capped
at the species' electrically active concentration.

### Strain (0.3.1)

Linear elasticity on a tensor grid of hexahedra (trilinear, $`2\times2\times2`$
Gauss points), the silicon and SiGe cubic with the crystal rotated into the
device's axes ($`x = [110]`$, $`y = [001]`$, $`z = [1\bar10]`$), the films
isotropic. The loads are eigenstrains: a SiGe region's lattice mismatch
$`(0.20x + 0.027x^2)/5.431`$ (Dismukes 1964) and a film's intrinsic stress
$`\sigma_0`$ ($`\varepsilon_0 = -\sigma_0(1-2\nu)/E`$, isotropic). Symmetry
planes at the $`x`$ and $`z`$ faces (the device repeats mirrored), the bottom
held; a device uniform along $`z`$ is solved in plane strain. Matrix-free
conjugate gradients with a Jacobi preconditioner, the element matrices
summed per material as Kronecker products. The stress at the nodes sets

- each axis' low-field mobility by piezoresistance,
  $`\mu_i/\mu_{i,0} = 1 - \sum_j \pi_{ij}\sigma_{jj}`$ with Smith's
  coefficients rotated to $`[110]`$, saturating (at most ×1.8 for
  electrons, ×3 for holes, at least ×0.4);
- the band edges by deformation potentials: the six $`\Delta`$ valleys
  shift by $`\Xi_d\,\mathrm{tr}\,\varepsilon + \Xi_u\varepsilon_{ii}`$ and
  $`E_c`$ moves by their Boltzmann average; the two top valence bands by
  $`a_v\,\mathrm{tr}\,\varepsilon \pm \sqrt{b^2/2\,\sum(\varepsilon_{ii}-\varepsilon_{jj})^2 + d^2\sum\varepsilon_{ij}^2}`$,
  $`E_v`$ their average. A SiGe node takes its valence-band offset
  $`0.74x`$ eV instead. The shifts enter the core as changes of the band
  parameters, so the densities, the barriers and the currents see them.

### Hot carriers (0.3.1)

The lucky-electron gate current (Tam, Ko and Hu 1984) over the
semiconductor under a top-face gate:

```math
I_g = W \iint \frac{|J|}{\lambda_r}\, e^{-\Phi_b/w}\, e^{-y/\lambda}\, P_\text{ox}\, F_V \,dx\,dy ,
```

with $`\lambda = 9.2`$ nm, $`\lambda_r = 61.6`$ nm,
$`\Phi_b = 3.2 - \beta\sqrt{E_\text{ox}} - \alpha E_\text{ox}^{2/3}`$ eV where
the oxide field attracts the carrier (plus the oxide drop where it repels
it), $`P_\text{ox} = e^{-y_0/3.2\,\text{nm}}`$. The mean energy $`w`$ relaxes
along the channel, $`dw/dx = qE_J - w/\lambda`$ ($`E_J`$ the field along the
current where it accelerates the carrier), and is capped at the potential
drop crossed since the source barrier; $`F_V`$ lets only a 0.1 eV tail
beyond that drop over the barrier. Holes: $`\Phi_b = 4.6`$ eV,
$`\lambda = 5`$ nm (assumed). The substrate current estimate is Hu's
$`I_\text{sub} = 2 I_D (\lambda E_m/\Phi_i) e^{-\Phi_i/\lambda E_m}`$,
$`\Phi_i = 1.3`$ eV, with the same cap. Ageing: interface traps
$`\Delta N_{it} = K[t\,(I_D/W)\,e^{-3.7\,\text{eV}/w}]^n`$ (Hu et al. 1985)
along the channel become interface-trap defects under the gate (a constant
$`D_{it} = \Delta N_{it}/1.12`$ eV across the gap, acceptor-like above
midgap); the monitor transfer curve is solved again after each stress time.

## 6. Numbers from a solution

| Number | How it is computed |
|---|---|
| Band diagram, fields, densities | directly from $`\psi`$, $`\varphi_n`$, $`\varphi_p`$ at the nodes |
| Terminal current | flux balance of the contact nodes (above), per simulated cell; × cells per die for power devices |
| Threshold voltage | maximum-$`g_m`$ linear extrapolation, constant current (100 nA·W/L), or $`\sqrt{I_D}`$ extrapolation in saturation |
| Subthreshold swing | the steepest decade of the transfer curve above the current floor |
| Capacitances | quasi-static: the electrode charges (Gauss's law) of two solves at $`V \pm \delta V`$, as a matrix; or at a frequency: $`\text{Im}\,Y/\omega`$ from small-signal AC |
| Transit frequency $`f_T`$ | AC tab: where $`|h_{21}| = 1`$; I-V tab (BJT sweeps): quasi-static, $`g_m / (2\pi\,C_\text{in})`$ with $`C_\text{in}`$ from the stored charge |
| Breakdown voltage | where the current runs away with impact ionisation on; from one solution: the field-line estimate (above) |
| $`R_\text{DS(on)}`$, $`R_\text{on,sp}`$ | 1 / slope of the output curve near $`V_{DS} = 0`$; times the cell's area |
| $`t_\text{rr}`$, $`Q_\text{rr}`$, $`I_\text{RM}`$ | IEC 60747-2: from the zero crossing to where the line through 90 % and 25 % of $`I_\text{RM}`$ reaches zero |
| Rectification $`\eta`$, ripple, load voltage | over the last (stabilized) period |

Details and the exact rules: the manual's sections on the I-V tab, the
parameter table and the Transient tab.

## 7. How it is checked

`python3 validate.py` runs the core against closed-form theory and exact
solutions: 413 checks in 40 sections (about 32 minutes on two cores);
`--templates` adds section 9, every one of the 91 templates at its default
bias: 504 checks. Each check prints its value, the reference and the
tolerance. Some of them:

| Check | Agreement |
|---|---|
| Built-in potential of a p-n junction, $`np = n_i^2`$ in equilibrium | exact (1e-11 V, 1e-14) |
| Depletion width of an abrupt junction, 1-60 V, against the depletion approximation | within 0.05 % |
| Long-base diode current against Shockley's theory | within 0.5 % |
| Schottky diodes against Crowell-Sze thermionic emission | within 0.22 % |
| Prism mesh against the rectangular mesh (same device) | 1e-5 at every node |
| Avalanche breakdown against the ionisation integral | within 0.2 % |
| BDF1 / BDF2: observed order of accuracy | 0.99 / 2.01 |
| Diode storage time against Kingston's formula | within 3 % |
| Stabilized cycles of an RC load against the phasor solution | 2e-5 |
| Long-diode admittance $`G_0\sqrt{1+j\omega\tau}\coth(W/L^*)`$ (small-signal AC) | within 1 % |
| A deep level's conductance peak against $`\omega = 2e_n`$ (Losee) | 2.00 $`e_n`$ |
| Degenerate n++/n built-in potential (Fermi-Dirac) | exact (1e-4 V) |
| Uniform Joule heating of a bar against the parabola; $`\kappa(T)`$ by the Kirchhoff transform | 2e-11; 3e-6 |

The full table with every section and its result is in the manual
([Validation](MANUAL.md#validation)), the references in
[SOURCES](SOURCES.md#validation-references-validatepy). The checks compare
the program with theory, not with measurements of real devices: that is the
largest open point (see [Status](../README.md#status)).

## 8. Where it is in the code

| Part | Where |
|---|---|
| Rectangular graded mesh | `graded_grid` in `main.py` |
| Triangular-prism mesh (Delaunay, Voronoi boxes) | `semimesh.py` |
| Material data, models | `mat_init` and the model functions in `semiconductor_3d.c` |
| Box method, Scharfetter-Gummel flux | `face_flux`, `cont_assemble`, `poisson_eval` in `semiconductor_3d.c` |
| Newton for Poisson, CG, BiCGSTAB, multigrid | `poisson_newton`, `pcg`, `bicgstab_core` |
| Coupled Newton: Jacobian, damping, factor reuse | `nw_assemble`, `nw_solve`, `dc_step` in `semiconductor_3d.c` |
| Sparse direct solver: nested dissection, multifrontal LU, z-layer reduction | `sp_analyse`, `sp_factor`, `sp_solve`, `nw_zcheck` |
| Gummel map with Anderson acceleration | `gummel` |
| Continuation, terminal currents | `cont_path`, `report_currents` |
| Transient: storage terms, BDF, coupled Newton, circuit | `api3_tr_*`, `nw_solve` in `semiconductor_3d.c` |
| Transient driver: steps, error control, stabilized cycles | `run_transient` in `main.py` |
| Sweeps, adaptive refinement | `run_sweep`, `amr_run` in `main.py` |
| Numbers from solutions | `cmp_metrics`, `tr_metrics`, `cap_matrix` in `main.py` |
| Checks | `validate.py` |
| Command-line toolkit | `semiagent.py` ([AGENT](AGENT.md)) |

## 9. The animations on this page

All five are made for this page by the scripts in [`anim/`](anim/):

* `box_method.gif`, `sg_flux.gif`, `stabilized_cycles.gif` - schematics
  drawn with [Manim Community](https://www.manim.community/) (MIT licence)
  from `anim/scenes.py`; the stabilized-cycles numbers are illustrative
  (a ratio of 0.93), the formulas are the core's.
* `pn_bias.gif` (`anim/pn_bias.py`) and `reverse_recovery.gif`
  (`anim/reverse_recovery.py`) - computed by SemiSim 3D's core and drawn
  with Matplotlib; they need only the program itself.

```bash
python3 docs/anim/make_gifs.py --all          # all five (the Manim ones need manim, LaTeX and ffmpeg)
python3 docs/anim/make_gifs.py pn_bias reverse_recovery
```

Manim needs its own installation (`pip install manim`, with LaTeX for the
formulas; see its documentation); it is used only to make these pictures
and is not needed to run SemiSim 3D.
