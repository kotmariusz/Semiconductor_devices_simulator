# Physics rules of thumb and typical values

Numbers marked *(core)* were computed with semiagent.py from the solver's own parameters
(300 K) - the simulation should agree with them. Others are textbook values (Sze & Ng,
*Physics of Semiconductor Devices*; Taur & Ning, *Fundamentals of Modern VLSI Devices*;
Baliga, *Fundamentals of Power Semiconductor Devices*; Kimoto & Cooper, *Fundamentals of
Silicon Carbide Technology*). Everything in docs/SOURCES.md.

## Materials (core, 300 K)

| | E_g eV | ε_r | n_i cm⁻³ | µ_n / µ_p at 1e15 | v_sat,n cm/s | default τ |
|---|---|---|---|---|---|---|
| Si | 1.125 | 11.7 | 1.07e10 | 1359 / 461 | 1.07e7 | 10 µs (÷(1+N/1e16)) |
| Ge | 0.662 | 16.2 | 2.2e13 | 3685 / 1694 | 6e6 | 1 ms |
| GaAs | 1.422 | 12.9 | 2.2e6 | 7921 / 363 | 7.7e6 | 1 ns |
| 4H-SiC | 3.228 | 9.7 | 1.6e-8 | 915 / 120 (⊥c) | 2.2e7 | 1 µs / 0.1 µs |
| GaN | 3.435 | 8.9 | 1.5e-10 | 1189 / 30 | 2.5e7 | 10 ns |

Si n_i: the core uses Green's N_c/N_v (1.07e10); the modern value is 9.65e9, so saturation
currents read ~23 % high. Silicon mobility is Masetti; 4H-SiC conducts ~20 % better along c.

## p-n junctions

- V_bi = (kT/q) ln(N_A N_D / n_i²): Si ~0.7-1.0 V, 4H-SiC ~2.9-3.1 V, GaN ~3.2 V.
- Depletion (one-sided): W = √(2ε(V_bi + V_R − 2kT/q)/(qN)); E_max = qNW/ε.
  Si 1e16: 0.33 µm at 0 V, 1.18 µm at 10 V, 2.56 µm at 50 V *(core)*.
- Avalanche breakdown, abrupt one-sided, long drift (BV / depletion at BV / E_max) *(core)*:

| N (cm⁻³) | 1e14 | 1e15 | 1e16 | 1e17 |
|---|---|---|---|---|
| Si | 1402 V / 135 µm / 0.21 MV/cm | 251 V / 18 µm / 0.28 | 51.7 V / 2.6 µm / 0.40 | 14.0 V / 0.44 µm / 0.68 |
| 4H-SiC | ~99 kV / 1 mm / 1.9 | 13.6 kV / 121 µm / 2.3 | 1951 V / 14.5 µm / 2.7 | 298 V / 1.8 µm / 3.3 |
| GaN | ~98 kV / 1 mm / 2.0 | 14.2 kV / 118 µm / 2.4 | 2128 V / 14.5 µm / 2.9 | 334 V / 1.8 µm / 3.7 |
| GaAs | 1914 V / 165 µm / 0.23 | 295 V / 21 µm / 0.29 | 53.3 V / 2.8 µm / 0.39 | 12.8 V / 0.45 µm / 0.63 |

  Above ~6e5 V/cm (Si ≥ 1e17) the van Overstraeten-de Man fit is extrapolated (classical
  Si 1e17: ~11 V); real Si junctions near 1e17-1e18 add band-to-band (Zener) tunnelling,
  which is not modelled. Punch-through designs (drift thinner than W at BV, n⁺ behind it)
  trade a little BV for a much thinner drift. Unterminated planar junction edges
  (cylindrical/spherical curvature) break down 10-50 % lower than the 1-D value.
- Diode current: J₀ = q n_ie² [D_n/(N_A L_n,eff) + D_p/(N_D L_p,eff)], L_eff = neutral
  width (short diode) or diffusion length; n = 1 diffusion, → 2 recombination in the
  depletion layer, > 2 series resistance / high injection. Real Si diodes: n = 1-2.
- Schottky: J = A**T² exp(−φ_B/kT)(e^{qV/nkT} − 1); A** n-Si 112, p-Si 32, n-4H-SiC 146,
  n-GaN 26 A/cm²K² *(core)*; image-force lowering 20-80 meV; n ≈ 1.01-1.1.
  Barrier on n-Si: W 0.67, Al 0.72, Ti 0.50, PtSi 0.84 eV; on 4H-SiC: Ti 1.1, Ni 1.5 eV.

## MOS

- V_FB = φ_m − (χ + E_g/2 + (kT/2q)ln(N_c/N_v) ± φ_F) − Q_ox/C_ox, φ_F = (kT/q) ln(N/n_i);
  V_th = V_FB + 2φ_F + √(2ε_s q N_A 2φ_F)/C_ox (n-channel; mirror for p).
  Quantum confinement adds +30…+100 mV at EOT ≲ 3 nm; short channels lower V_th.
  n⁺ poly on p-Si, EOT 2 nm: V_th ≈ −0.05 / +0.05 / +0.24 V at 1e17 / 3e17 / 1e18 *(core)*.
- C_ox = ε_ox/EOT = 3.45 µF/cm² divided by EOT in nm (690 nF/cm² at 5 nm).
- Subthreshold swing SS = ln10·(kT/q)(1 + C_dep/C_ox) ≥ **59.5 mV/dec at 300 K** - below
  that is impossible for a MOSFET (a numerical artefact). Good long channels 65-80 mV/dec.
- Natural length: planar bulk λ ≈ √((ε_Si/ε_ox)·EOT·W_dep); double gate (fin) t_eff/π;
  gate-all-around d_eff/4.81, t_eff = t_Si + 2(ε_Si/ε_ox)EOT (Yan 1992; Oh 2000). The
  program's short-channel grid: devices work down to ~4-7 λ and fail at ~3 λ
  (works = SS ≤ 80 mV/dec and DIBL ≤ 100 mV/V).
- Oxide fields: SiO2 breaks down near 10 MV/cm (thin oxides: ~2 V across them); > 5 MV/cm
  degrades reliability; Fowler-Nordheim current rises steeply above ~6-8 MV/cm; direct
  tunnelling is large below ~2 nm EOT (tens of A/cm² at 1 V through 1.2 nm SiO2; the
  program gives 81 A/cm²).
- Inversion mobility (universal curve, Takagi 1994): Si electrons ~200-450 cm²/Vs at
  moderate fields, holes ~50-150; 4H-SiC channels 20-40 cm²/Vs (NO-annealed).
- Logic switch: I_on/I_off ≥ 1e5-1e6.

## Bipolar

- β ≈ (D_nB N_E W_E)/(D_pE N_B W_B) × e^{−ΔE_g/kT} (band-gap narrowing in a ≥1e19 emitter
  cuts it several-fold). 2-D sections lose extra base current to the base contact.
  Typical Si: small-signal 50-300 (BC547 hFE 110-800 by group), power 15-100.
- Base transit τ_B = W_B²/(2D_n); f_T peaks then falls past the Kirk current
  J_K ≈ q v_sat N_C (Si 1e16 collector: ~1.7e4 A/cm²).
- Early voltage: tens of V; BV_CEO ≈ BV_CBO/β^{1/n}, n ≈ 4 for Si (Miller).

## Power devices

- Ideal 1-D drift (non-punch-through) R_on,sp vs BV *(core)*:

| BV | 100 V | 600 V | 1200 V | 3300 V |
|---|---|---|---|---|
| Si | 0.78 mΩ·cm² | 74 | 410 | 4700 |
| 4H-SiC | 0.0020 | 0.084 | 0.38 | 3.5 |
| GaN | 0.0024 | 0.055 | 0.23 | 2.2 |

  (Baliga's Si fit 5.93e-9·BV^2.5 Ω·cm² gives 0.59 / 52 / 296 / 3700 - a softer ionisation
  model.) Real unipolar devices sit 2-10× above the limit (channel, JFET neck, substrate);
  only charge compensation (superjunction) gets below it.
- Thick-oxide power gates: V_th 1-4 V (logic-level 1-2.5 V), 4H-SiC 2-4 V at 25 °C falling
  with temperature; Si MOSFET R_DS(on) rises ~1.5-2× from 25 to 150 °C.

## Time scales (quasi-static limits)

- Dielectric relaxation ε/(qµN): fs-ps. Transit L/v_sat: ps-ns.
- Stored charge of a forward-biased junction: minority lifetime (Si µs, GaAs ns).
- MOS capacitor inversion layer formed by generation: ~2τN/n_i - seconds in good Si, which
  is why C-V meters show the high-frequency curve above ~1-100 Hz.
