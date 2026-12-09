/*
 * semiconductor_3d.c - SemiSim 3D 0.1 core: 3D drift-diffusion on non-uniform
 * tensor grids and triangular-prism meshes (box method)
 *
 * Transport core:
 *   Poisson     : damped Newton with backtracking line search; each linear
 *                 step by PCG preconditioned with a symmetric aggregation
 *                 multigrid V-cycle (chunked D-ILU smoother, dense coarsest).
 *   Continuity  : finite-volume Scharfetter-Gummel for n and p with band-
 *                 modified potentials, solved scaled (u = c/s, row scale
 *                 1/(a_kk s_k)) so densities spanning 40+ decades get uniform
 *                 RELATIVE accuracy; right-preconditioned BiCGSTAB with a
 *                 Petrov-Galerkin aggregation multigrid (Slotboom-weighted
 *                 prolongation), ILU-only fallback.  A block-balance step
 *                 pins floating majority regions (thyristor n- base, ...).
 *   Coupling    : Gummel map on the full state (psi, phi_n, phi_p) with
 *                 Anderson acceleration (depth <= 12, RAM-aware), inexact
 *                 inner solves, quasi-Fermi potentials clamped to the span of
 *                 the terminal voltages (maximum principle).
 *   Mobility    : Masetti (Si) / Caughey-Thomas-Arora low-field + Caughey-Thomas velocity saturation per
 *                 edge, driven by the harmonic mean of the quasi-Fermi and
 *                 electrostatic potential drops (zero at equilibrium).
 *   Continuation: adaptive steps, linear extrapolation, region-shift
 *                 predictor on the first step, MOS gates ramped first.
 *   Boundaries  : true finite-volume half cells (zero-flux Neumann) on free
 *                 surfaces; harmonic-mean face permittivity.
 *   Heterojn.   : Anderson rule (dEc = -d(chi)); per-material effective
 *                 densities enter Poisson and the SG band potentials.
 *   Gates       : oxide Robin condition C_ox (V_G' - phi_s) on a face, or a
 *                 buried metal electrode inside an insulator region.
 *   Currents    : terminal current = flux balance of the contact nodes (sums
 *                 to zero over all terminals); each terminal reports the
 *                 better resolved of its own flux and minus the sum of the
 *                 others, with a round-off resolution floor.
 *
 * Gauge: phi = 0 at the intrinsic level of the reference material (mats[0],
 * or the first semiconductor added). Applied voltages are quasi-Fermi
 * potentials: at an ohmic terminal phi_n = phi_p = V.
 * Build: python3 semibuild.py (or gcc -O3 -march=native -ffast-math
 *        -fno-finite-math-only -fopenmp -shared -fPIC -o semiconductor_core.so
 *        semiconductor_3d.c -lm); -fno-finite-math-only keeps the NaN guards
 *        of the solver alive.  Sources of the models: docs/SOURCES.md.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifndef _WIN32
#include <unistd.h>
#else
/* the two Win32 calls the core needs, declared here: <windows.h> would
   redefine names this file uses (near, far) */
typedef struct { unsigned long dwLength, dwMemoryLoad;
                 unsigned long long ullTotalPhys, ullAvailPhys, ullTotalPageFile, ullAvailPageFile,
                                    ullTotalVirtual, ullAvailVirtual, ullAvailExtendedVirtual; } SemiMemStat;
__declspec(dllimport) int __stdcall GlobalMemoryStatusEx(SemiMemStat *st);
__declspec(dllimport) unsigned long __stdcall GetEnvironmentVariableA(const char *name, char *buf, unsigned long n);
#endif

/* Physical RAM in bytes, 0 when unknown (sizes the Anderson history). */
static double phys_ram_bytes(void){
#if defined(_WIN32)
    SemiMemStat st; memset(&st,0,sizeof st); st.dwLength=(unsigned long)sizeof st;
    return GlobalMemoryStatusEx(&st) ? (double)st.ullTotalPhys : 0.;
#elif defined(_SC_PHYS_PAGES)
    long pg=sysconf(_SC_PHYS_PAGES), ps=sysconf(_SC_PAGE_SIZE);
    return (pg>0 && ps>0) ? (double)pg*(double)ps : 0.;
#else
    return 0.;
#endif
}

/* An environment variable (tuning knobs, SEMISIM_*).  On Windows it is read
   from the process environment itself: a core linked to another C runtime
   than Python's would not see os.environ changes through getenv(). */
static const char *env_get(const char *name){
#ifdef _WIN32
    static char buf[16][256]; static int slot=0;
    char *b=buf[slot]; slot=(slot+1)%16;
    unsigned long n=GetEnvironmentVariableA(name,b,(unsigned long)sizeof buf[0]);
    return (n>0 && n<sizeof buf[0]) ? b : NULL;
#else
    return getenv(name);
#endif
}

#ifdef _OPENMP
#include <omp.h>
static inline double wtime(void){ return omp_get_wtime(); }
#else
#include <time.h>
static inline double wtime(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+1e-9*t.tv_nsec; }
static inline int omp_in_parallel(void){ return 0; }   /* single-threaded build (no OpenMP in the compiler) */
#endif

#define Q      1.602176634e-19
#define KB     1.380649e-23
#define EPS0   8.8541878128e-12
#define EPS_OX (3.9*EPS0)
#define HBAR   1.054571817e-34
#define M0     9.1093837015e-31
#define HPLANCK 6.62607015e-34

#define NM_MAX  16
#define NC_MAX  32
/* Carrier exponent clamp: n,p in [1e-100, 1e65] m^-3. The floor is far below
   any physically relevant density (ni of AlGaN is ~1e-8 m^-3) and keeps every
   ratio used by the scaled solvers finite. */
#define LN_MIN  (-230.0)
#define LN_MAX  150.0
#define NFLOOR  1e-100
#define PAR_MIN 16384     /* below this many nodes loops run serially */

/* size_t index arithmetic: no 32-bit overflow on very large grids */
#define IDX(i,j,l,Nx,Ny)  ((size_t)(l)*(size_t)(Nx)*(size_t)(Ny)+(size_t)(j)*(size_t)(Nx)+(size_t)(i))

enum { K_SEMI=0, K_INS=1, K_METAL=2 };

/* face-mobility storage: double by default. float halves the memory of these
   6 arrays but its 6e-8 rounding, re-applied every Gummel iteration in
   velocity-saturated channels, leaves a ~1e-8 V noise floor on phi_n. */
#define AA_MAX 12          /* max Anderson depth (memory: 24 B/node per level) */
#ifdef SEMISIM_FLOAT_MU
typedef float mu_t;
#else
typedef double mu_t;
#endif
typedef struct {
    int    id, insulator;
    double T,VT,Eg,chi,eps_r,Nc,Nv,ni;
    double mu_n_max,mu_p_max,mu_n_min,mu_p_min;
    double Nref_n,Nref_p,alpha_n,alpha_p;
    /* temperature exponents of the low-field mobility, (T/300)^x applied to
       mu_min, mu_max (electrons, holes), N_ref and alpha */
    double mt_min,mt_max_n,mt_max_p,mt_Nref,mt_alpha;
    /* Masetti et al. 1983 doping dependence (mas_on = 1; silicon), per carrier
       (0 n, 1 p): mu = mu_min1 exp(-Pc/N) + (mu_L - mu_min2)/(1+(N/Cr)^a)
       - mu_1/(1+(Cs/N)^b), mu_L = mu_max (T/300)^mt_max (m^2/Vs, m^-3)     */
    int    mas_on;
    double mas_min1[2],mas_min2[2],mas_mu1[2],mas_Pc[2],mas_Cr[2],mas_Cs[2],mas_a[2],mas_b[2];
    double vsat_n,vsat_p,beta_n,beta_p;
    double tau_n0,tau_p0,Cn,Cp,Brad;
    double tau_Nref;              /* SRH lifetime doping dependence (0: off)  */
    double bgn_E,bgn_N,bgn_C;     /* band-gap narrowing (Klaassen form; 0: off) */
    /* quantum confinement (MLDA): confinement masses (m0) and weights of up
       to two carrier populations (e.g. Si Delta-2 / Delta-4 valleys)      */
    double mq_e1,mq_e2,wq_e1, mq_h1,mq_h2,wq_h1;
    /* gate tunnelling: supply mass of the semiconductor side (m0); for an
       insulator the tunnelling masses of electrons / holes in it (m0); for
       a semiconductor the masses tunnelling through a metal-contact
       (Schottky) barrier in it (m0)                                         */
    double ms_e,ms_h, mt_e,mt_h;
    /* metal contacts: effective Richardson constants A** (A/m^2 K^2) of
       electrons / holes (thermionic emission and barrier tunnelling)        */
    double rich_n,rich_p;
    /* mobility anisotropy of a hexagonal crystal: mu along the c-axis /
       mu across it, electrons and holes (0 = isotropic; the low-field
       parameters above are the across-c values; the c-axis is Dev.caxis)  */
    double ani_n, ani_p;
    /* Lombardi surface mobility (cm units, Sentaurus form); lb_on: bit 0
       electrons, bit 1 holes (0 = off).  lbE: the roughness term F^3/eta
       (V^2/(cm s); 0 = none, as in Si) */
    int    lb_on;
    double lbB_n,lbC_n,lbL_n,lbD_n, lbB_p,lbC_p,lbL_p,lbD_p, lbE_n,lbE_p;
    /* Coulomb scattering of electrons on the interface charge, in the
       Matthiessen sum of the Lombardi terms (Uhnevionak 2015 form, cm
       units): mu_C = mu1 (T/300) {1 + [n/(n_tr(N_A) (N_C/N0)^e1)]^nu} /
       ((N_C/N0)^e2 f(F)), f = 1 - exp(-(F/E0)^gam); lbc_on = 0: off */
    int    lbc_on;
    double lbc_mu1, lbc_nu, lbc_N0, lbc_e1, lbc_e2, lbc_E0, lbc_gam;
    /* incomplete ionisation (models bit 9; Boltzmann statistics): donors on
       up to two lattice sites (weights ion_w), level dE = dE0 - alpha N^(1/3)
       below Ec (eV; alpha in eV m; clamped at 0), degeneracy g; acceptors one
       level above Ev.  N_D+ = N_D sum_s w_s / (1 + g_D n/N_c e^(dE_s/kT)),
       N_A- = N_A / (1 + g_A p/N_v e^(dE_A/kT)).  ion_on = 0: fully ionised */
    int    ion_on;
    double ion_w[2], ion_Ed[2], ion_ad[2], ion_gd, ion_Ea, ion_aa, ion_ga;
    /* impact ionisation (avalanche), Chynoweth law per carrier (0 n, 1 p):
         alpha(F) = g a exp(-(g b / F)^m),   F = field along the current,
       a (1/m) and b (V/m) below / above the field E0 (V/m), exponent m; the
       temperature factor g = tanh(hw/2kT0)/tanh(hw/2kT), T0 = 300 K, from
       the optical-phonon energy hw (eV; 0: g = 1).  ii_on = 0: no data.    */
    int    ii_on;
    double ii_a[2][2], ii_b[2][2], ii_E0[2], ii_m[2], ii_hw, ii_g;
    /* band-to-band tunnelling, the local Hurkx model (models bit 10):
         G = A (F / 1 V/cm)^P exp(-B/F) D   (cm^-3 s^-1, F in V/cm),
       D = f_v(x1) - f_c(x2), the occupations at the two ends of the
       tunnelling path (length l = Eg/qF along the field) - see btbt_D.
       bt_A = 0: none (an insulator)                                      */
    double bt_A, bt_B, bt_P;
    /* Derived at solve time relative to the reference material:
         n = exp(lnc + (phi - phi_n)/VT),  p = exp(lnv + (phi_p - phi)/VT)
       For the reference material lnc = lnv = ln(ni). */
    double lnc, lnv;
} Mat;

#define TUN_MAXL 6              /* max layers of a tunnelling path          */
typedef struct {
    int    face,i0,i1,j0,j1,bc;   /* face 0..5 = domain faces; 6 = volume box */
    int    k0,k1;                 /* third index range, box contacts only     */
    double V,phi_m;
    double tox, qox;              /* gate oxide thickness (m), fixed charge (C/m^2) */
    double Vprev;                 /* terminal voltage of the last solution    */
    double I, A;                  /* terminal current (A, into device), area (m^2) */
    double In, Iflr;              /* electron component; resolution floor (A) */
    double Iraw;                  /* direct contact flux (I may be the Kirchhoff complement) */
    /* gate stack of a face (Robin) gate for tunnelling: layers from the
       semiconductor surface to the metal (material index, thickness m) */
    int    snl, smat[TUN_MAXL]; double st[TUN_MAXL];
    int    ntp;                   /* tunnelling paths ending on this contact  */
    int    te;                    /* metal contact with thermionic emission (+
                                     image force, barrier tunnelling): its
                                     semiconductor nodes keep psi fixed but
                                     solve for n, p (set by prepare)          */
} Con;

typedef struct { double *c,*xm,*xp,*ym,*yp,*zm,*zp; } Sten;

/* One multigrid level: 7-point stencil on an (Nx,Ny,Nz) tensor grid.
   Level 0 aliases the device matrix; coarse levels own their arrays. */
#define MAXLEV 24
typedef struct {
    int Nx,Ny,Nz; size_t N;
    int cx,cy,cz;                 /* coarsened along x/y/z towards next level */
    Sten A; double *ilu;
    double *x,*b,*r;
    double *pw;                   /* prolongation weight of each node to its parent */
    double *ph;                   /* reference quasi-Fermi level / VT (coarse)       */
    double *LU; int *piv; int own; /* coarsest level: dense LU */
    /* graph (CSR) levels, unstructured mode: pattern with the reverse entry of
       every entry, off-diagonal values, diagonal; towards the next level the
       aggregate of every node, its member lists and the entry map */
    int *rp,*cj,*rv; int nnz;
    double *va,*dg;
    int *agg,*mrp,*mem,*emap;
    double *wg;                   /* geometric coupling of every entry (aggregation strength) */
} Lev;

#define TSP_MAX 512
typedef struct { int type, ref; double E, sn, sp; } TrapSp;
typedef struct {
    int Nx,Ny,Nz;
    double *xs,*ys,*zs;
    double *Lx,*Ly,*Lz;           /* finite-volume lengths (half cells on faces) */

    int           *mat_idx;
    unsigned char *kind;          /* K_SEMI / K_INS / K_METAL                  */
    int           *con_mask;      /* Dirichlet terminal id+1 (ohmic/Schottky/metal) */
    int           *gate_mask;     /* Robin gate id+1 (face gate on semiconductor) */
    Mat    mats[NM_MAX]; int n_mats;
    double *Nd,*Na,*Nf,*eps;      /* Nf: fixed charge density (m^-3, signed)  */
    double *bgn;                  /* band-gap narrowing, half gap / VT         */
    /* quantum confinement: ln of the MLDA density factor (<= 0), electrons /
       holes; qd = distance (m) of the node to the nearest semiconductor/
       insulator interface (1 m = none within reach)                       */
    double *qcn,*qcp,*qd;
    /* Fermi-Dirac statistics (models bit 4096): ln of the degeneracy factor
       gamma = F_1/2(eta) / exp(eta) of electrons / holes at the present
       densities (0: Boltzmann); a lagged quantity like the mobility */
    double *fdn,*fdp;
    double *fdd;                  /* (2 per node) d(ln gamma_n)/dn, d(ln gamma_p)/dp: the Newton Jacobian's part */
    double *tk,*tg;               /* tunnelling sink of the carrier being solved:
                                     rate = tk*c - tg (m^3/s, 1/s); after a
                                     solve tg holds the display J_tun (A/m^2) */
    double *phi,*phi_n,*phi_p,*n,*p;
    double *Jx,*Jy,*Jz,*mu_n,*mu_p,*R_tot;
    double *gii;                  /* generation of the node (1/s): impact ionisation,
                                     band-to-band tunnelling and light (gopt) */
    double *gopt;                 /* optical generation of the node at full light (1/s) */
    double  gopt_s;               /* the light's level now (0: dark; a transient's pulse) */
    double  gopt_sum;             /* sum of gopt_s*gopt (what gii holds of light) */
    int     gopt_on;              /* a profile was set */
    mu_t   *fmu[6];               /* face mobility (k,k+e_ax): [0-2] n x,y,z; [3-5] p */

    /* solver work space */
    Sten   A;
    double *ilu, *wk[7];
    double *h1[3], *h2[3];        /* continuation: last converged / previous */
    double *e2[3];                /* sweep predictor: the state the last solve started from */
    double *hv[3];                /* continuation: the last state solved to the full tolerance */
    double Ve1[NC_MAX], Ve2[NC_MAX]; /* ... the voltages after / before the last solve */
    int    e_n;                   /* completed solves in that history (0..2) */
    double *sc, *rhs, *sol;
    double *dsc;                  /* continuity row scale D_a = diag*s_a      */
    double *xsave;                /* Krylov initial-guess backup              */
    /* Anderson history of the full Gummel state x=(psi,phi_n,phi_p), 3N long:
       differences in float (relative precision is all AA needs), the last
       residual/image in double; Gram matrix of the differences cached. */
    float  *aa_dF[AA_MAX], *aa_dG[AA_MAX];
    double *aa_f, *aa_g, aa_gram[AA_MAX][AA_MAX];
    int    aa_m, aa_n, aa_pos, aa_have;   /* allocated depth, filled, next slot */
    const double *mg_w;           /* MG level-0 restriction weights (or NULL) */
    int    mg_qsign;              /* 0: plain aggregation; +1 electrons; -1 holes */

    Lev    lev[MAXLEV]; int nlev; /* multigrid hierarchy (level 0 = A) */

    /* Robin (oxide) gate entries: node, boundary area, contact id */
    size_t *rob_k; double *rob_A; int *rob_c; int n_rob;

    Con    cons[NC_MAX]; int n_cons;
    /* gate tunnelling paths (semiconductor node -> gate metal): node, area,
       gate contact, direction towards the gate, layers (count, material,
       thickness), injection rates G_e,G_h (1/s); the supply column of each
       path (nodes inward from the interface: node, cell length, spacing to
       the next, sink coefficients K_e,K_h in m^3/s: sink = sum K c - G)    */
    size_t *tp_k; double *tp_A; int *tp_c, *tp_dir, *tp_nl, *tp_m; double *tp_t; int n_tp, cap_tp;
    double *tp_G; int *tp_c0, *tp_cn;
    size_t *col_k; double *col_l, *col_h, *col_K; int n_col, cap_col;
    double Cref;                  /* intrinsic work function of reference (eV) */
    int    ref_mat;

    int    max_iter_p,max_iter_c,max_gummel;
    double tol_p,tol_c,omega_p,omega_c;
    int    converged,conv_iter; double conv_res;
    int    allocated, have_solution, dirty, verbose;
    double vlo, vhi;              /* carrier-terminal voltage span at current stage */
    long   pcg_its, bicg_its, newton_its, gummel_its; /* diagnostics */
    long   nw_its;                 /* coupled-Newton iterations (DC and transient) */
    int    dc_used;                /* what solved the last DC step: 1 Newton, 2 Gummel, 4 Gummel after Newton failed */
    int    dc_nwits;               /* its Newton iterations */
    double dc_w1;                  /* its first Newton update (max |d psi|/V_T, |d c|/charge scale): the predictor's error */
    int    nw_fails, nw_skip;      /* DC steps in a row where Newton failed and the Gummel loop did not; steps left to the Gummel loop */
    double t_pois, t_cont, t_mob, t_cur, t_aa, t_mg;   /* wall-time profile (s) */
    double pcg_rtol, ntol_fac, bicg_rtol;   /* inexact inner-solve controls */
    double ii_err;                /* impact ionisation: estimated remaining change of the generated
                                     current at the last accepted Gummel iterate (A) */
    double cont_atol_f;                     /* factor on CONT_ATOL (lowered when a metal-contact current stalls) */
    int    nthreads;
    int    caxis;                 /* the c-axis of hexagonal materials (mobility
                                     anisotropy): 0 x, 1 y (default: the wafer
                                     normal of a vertical device), 2 z, -1 off */
    int    models;                /* bit0 BGN, bit1 tau(N), bit2 v-sat, bit3 MLDA
                                     quantum confinement, bit4 Lombardi surface
                                     mobility, bit5 gate tunnelling, bit6/7
                                     metal contacts, bit8 impact ionisation  */
    /* unstructured (graph) mesh, unstr = 1: nodes 0..N-1 (Nx = N, Ny = Nz =
       1); neighbours from a symmetric CSR graph carrying the box-method
       geometry: per directed edge the neighbour, reverse edge, undirected id,
       length (m) and dual face area (m^2); per node the control volume (m^3)
       and position (m).  Matrix off-diagonals live per directed edge (gval),
       edge mobilities per undirected edge (gmu). */
    int    unstr;
    int    *grp, *gcol, *grev, *gue; int nE, nUE;
    double *gh, *ga, *gvol, *gpos, *gval;
    mu_t   *gmu[2];
    double *glsq;                 /* 6 per node: inverse least-squares gradient matrix */
    double *ggrad;                /* 3 per node: potential gradient (work)             */
    double *gwall;                /* 6 per node: two interface walls (distance, cell range a..b) */
    int    cnn[NC_MAX]; int *cnodes[NC_MAX]; double *careas[NC_MAX];  /* contact node lists */
    /* metal (thermionic-emission) contacts: one entry per semiconductor node
       of such a contact - node, boundary area, contact, and its column of
       nodes inward along the contact normal (first = the node itself, with
       the distance of each from the interface); per entry the exchange with
       the metal of the last update, sink K (m^3/s) and source G (1/s) for
       electrons and holes, and the image-force lowering (V); per column node
       the barrier-tunnelling exchange (sink K, source G; e, h), the image-
       force band lowering (units of VT; e, h) and whether it is the first
       column entry of its node.  imgn/imgp (per node, allocated with metal
       contacts): the image-force lowering currently added to qcn/qcp.     */
    size_t *te_k; double *te_A; int *te_c, *te_c0, *te_cn; int n_te, cap_te;
    double *te_K, *te_G, *te_dphi;
    size_t *tc_k; double *tc_s, *tc_K, *tc_G, *tc_I; char *tc_first; int n_tc, cap_tc;
    double *imgn, *imgp; size_t img_N; float *te_vw; signed char *te_ax;
    /* deep-level traps (defects).  Species: type -1 acceptor (negative when
       occupied by an electron), +1 donor (positive when empty), 0 neutral
       recombination centre; level E (eV) below the local Ec (ref 0), above
       the local Ev (ref 1) or above the intrinsic level (ref 2); capture
       cross sections sn, sp (m^2).  Entries are added as (node, species,
       density m^-3) and compiled by prepare() into a per-node list (CSR)
       with the capture coefficients c = sigma v_th of the node's material. */
    TrapSp tsp[TSP_MAX]; int n_tsp;
    int *trq_k, *trq_s; double *trq_N; int n_trq, cap_trq;
    int *tr_rp, *tr_s; double *tr_N, *tr_cn, *tr_cp; int n_tr;
    /* Coulomb scattering on interface charge (models bit 4, materials with
       lbc_on): interface entries - semiconductor nodes at an insulator or
       under a face gate: node, interface area (m^2), fixed charge there
       (elementary charges, magnitudes summed) and N_C (m^-2: fixed plus
       trapped, updated with the mobility); qi: per node the nearest entry
       within COUL_REACH (-1: none) */
    int lbc, n_if; size_t *if_k; double *if_A, *if_Qf, *if_NC; int *qi;
    /* incomplete ionisation (models bit 9, a material with ion_on): per node
       N_c/g_D e^(-dE/kT) of the two donor sites and N_v/g_A e^(-dE_A/kT)
       (m^-3; 0 = fully ionised), and the majority density of the node when
       neutral (m^-3: the doping scale of the solver's heuristics); NULL:
       every dopant ionised */
    double *ion;
    /* transient (api3_tr_*): time derivative of the carrier densities on the
       semiconductor nodes that are not contact nodes, by backward
       differentiation, dc/dt = (a0 c + a1 c_0 + a2 c_1)/dt with c_0, c_1 the
       last two accepted time levels (BDF1: 1, -1, 0; BDF2 with the step
       ratio w = dt/h_0: (1+2w)/(1+w), -(1+w), w^2/(1+w)).  Held levels
       (newest first): psi, phi_n, phi_p, n, p, their time, the step that led
       to each, the contact voltages and electrode charges.  tr_on = 0:
       steady state (the storage terms are off). */
    int    tr_on, tr_nh;           /* storage terms on; levels held (1..3) */
    double tr_dt, tr_a[3];         /* step and coefficients of the present solve */
    double tr_lo, tr_hi;           /* quasi-Fermi range of the levels used (clamp, V) */
    double tr_t[3], tr_h[3], tr_V[3][NC_MAX], tr_Q[3][NC_MAX], tr_I[3][NC_MAX];
    double *tr_x[3][5];
    double *trf[4];                /* trap dynamics (models bit 11): the occupancy of every
                                      trap entry at the held levels 0, 1, 2 (as tr_x); 3 scratch */
    int     trf_n;                 /* entries allocated (tr_rp[N]) */
    double tr_Qn[NC_MAX], tr_Cab[NC_MAX];  /* electrode charge of the present state, its coupling (F) */
    double tr_Ic[NC_MAX], tr_Id[NC_MAX];   /* conduction and displacement current of the last solve (A) */
    double tr_Sfl;                 /* density floor of the error norm (m^-3) */
    double tr_Cl, tr_Rl;           /* transient load: C (F) in series with the driven terminal, Rp (ohm) across it */
    double tr_Vo[3], tr_Vo_new;    /* the load's voltage at the held levels and at the last solve (V) */
    /* 0.3.1 strain and SiGe (api3_set_strain; NULL = none): the band-edge
       shifts as ln density factors, stn = -dEc/VT, stp = +dEv/VT (added to
       qcn / qcp, which the MLDA rebuilds on top of them), and the low-field
       mobility factors of the faces (k, k+e_ax), 6 per node (n x,y,z; p x,y,z;
       tensor meshes only) */
    double *stn, *stp;
    float  *smu;
} Dev;

static Dev gdev;

/* Shockley-Read-Hall statistics of the trap entries of node k at densities
   n, p: recombination R (m^-3 s^-1) with dR/dn, dR/dp, and the trapped
   charge rho (elementary charges per m^3) with d rho/d psi at fixed
   quasi-Fermi levels.  Steady-state occupancy of each level:
       f = (cn n + cp p1)/(cn (n + n1) + cp (p + p1)),
   n1 = Nc exp(-(Ec - Et)/kT), p1 = ni^2/n1 at the local band edges
   (band-gap narrowing and quantum corrections included), so that the
   equilibrium is exact (n p = ni^2 -> R = 0). */
static inline double nikf(const Dev *d, size_t k);
static inline void trap_eval(const Dev *d, size_t k, double n, double p,
                             double *R, double *dRn, double *dRp, double *rho, double *drho){
    *R=*dRn=*dRp=*rho=*drho=0.;
    if(!d->tr_rp) return;
    int q0=d->tr_rp[k], q1=d->tr_rp[k+1]; if(q0>=q1) return;
    const Mat *m=&d->mats[d->mat_idx[k]]; double VT=m->VT, ni=nikf(d,k), ni2=ni*ni;
    for(int q=q0;q<q1;q++){
        const TrapSp *s=&d->tsp[d->tr_s[q]];
        double n1,p1;
        if(s->ref==0){ n1=m->Nc*exp(-s->E/VT); p1=ni2/n1; }
        else if(s->ref==1){ p1=m->Nv*exp(-s->E/VT); n1=ni2/p1; }
        else { n1=ni*exp(s->E/VT); p1=ni*exp(-s->E/VT); }
        double cn=d->tr_cn[q], cp=d->tr_cp[q], Nt=d->tr_N[q];
        double den=cn*(n+n1)+cp*(p+p1)+1e-300, np_=n*p-ni2, A=Nt*cn*cp;
        *R  +=A*np_/den;
        *dRn+=A*(p*den-np_*cn)/(den*den);
        *dRp+=A*(n*den-np_*cp)/(den*den);
        if(s->type){
            double num=cn*n+cp*p1, f=num/den;
            double df=(cn*n*den-num*(cn*n-cp*p))/(VT*den*den);    /* df/dpsi >= 0 */
            *rho += s->type<0 ? -Nt*f : Nt*(1.-f);
            *drho-= Nt*df;
        }
    }
}
/* charged trap states of node k (m^-3, all signs counted): occupied
   acceptors plus empty donors - the scattering centres of the trapped charge */
static double trap_abs(const Dev *d, size_t k, double n, double p){
    if(!d->tr_rp) return 0.;
    int q0=d->tr_rp[k], q1=d->tr_rp[k+1]; if(q0>=q1) return 0.;
    const Mat *m=&d->mats[d->mat_idx[k]]; double VT=m->VT, ni=nikf(d,k), ni2=ni*ni, sum=0.;
    for(int q=q0;q<q1;q++){
        const TrapSp *s=&d->tsp[d->tr_s[q]];
        if(!s->type) continue;
        double n1,p1;
        if(s->ref==0){ n1=m->Nc*exp(-s->E/VT); p1=ni2/n1; }
        else if(s->ref==1){ p1=m->Nv*exp(-s->E/VT); n1=ni2/p1; }
        else { n1=ni*exp(s->E/VT); p1=ni*exp(-s->E/VT); }
        double cn=d->tr_cn[q], cp=d->tr_cp[q], Nt=d->tr_N[q];
        double f=(cn*n+cp*p1)/(cn*(n+n1)+cp*(p+p1)+1e-300);
        sum += s->type<0 ? Nt*f : Nt*(1.-f);
    }
    return sum;
}

/* ------------------------------------------------------------ materials */
static void mat_init(Mat *m, int id, double T){
    memset(m,0,sizeof(*m));
    m->id=id; m->T=T; m->VT=KB*T/Q; m->insulator=0;
    double tr=T/300.;
    /* low-field mobility temperature exponents: Arora 1982 form unless a
       material sets its own below */
    m->mt_min=-0.57; m->mt_max_n=-2.33; m->mt_max_p=-2.23; m->mt_Nref=2.4; m->mt_alpha=-0.146;
    switch(id){
    case 0: /* Si */
        m->Eg=1.170-4.73e-4*T*T/(T+636.); m->chi=4.05; m->eps_r=11.7;
        m->Nc=2.86e25*pow(T/300.,1.58); m->Nv=3.10e25*pow(T/300.,1.85);
        /* low-field mobility: Masetti, Severi & Solmi 1983 (arsenic set for
           electrons, boron set for holes; the Sentaurus defaults), lattice
           term 1417 / 470.5 cm^2/Vs scaled by (T/300)^-2.5 / ^-2.2 */
        m->mas_on=1; m->mt_max_n=-2.5; m->mt_max_p=-2.2;
        m->mu_n_max=0.1417; m->mu_p_max=0.04705; m->mu_n_min=0.00522; m->mu_p_min=0.00449;
        m->mas_min1[0]=0.00522; m->mas_min2[0]=0.00522; m->mas_mu1[0]=0.00434; m->mas_Pc[0]=0.;
        m->mas_Cr[0]=9.68e22; m->mas_Cs[0]=3.43e26; m->mas_a[0]=0.680; m->mas_b[0]=2.0;
        m->mas_min1[1]=0.00449; m->mas_min2[1]=0.;      m->mas_mu1[1]=0.00290; m->mas_Pc[1]=9.23e22;
        m->mas_Cr[1]=2.23e23; m->mas_Cs[1]=6.10e26; m->mas_a[1]=0.719; m->mas_b[1]=2.0;
        m->Nref_n=9.68e22; m->Nref_p=2.23e23; m->alpha_n=0.680; m->alpha_p=0.719;
        /* Caughey-Thomas with Canali et al. 1975 temperature laws:
           v_sat 1.07e7 (T/300)^-0.87 / 8.37e6 (T/300)^-0.52 cm/s,
           beta 1.109 (T/300)^0.66 / 1.213 (T/300)^0.17 */
        m->vsat_n=1.07e5*pow(tr,-0.87); m->vsat_p=8.37e4*pow(tr,-0.52);
        m->beta_n=1.109*pow(tr,0.66); m->beta_p=1.213*pow(tr,0.17);
        /* radiative: Trupke et al. 2003, 4.73e-15 cm^3/s */
        m->tau_n0=1e-5; m->tau_p0=1e-5; m->Cn=2.8e-43; m->Cp=9.9e-44; m->Brad=4.73e-21;
        m->tau_Nref=1e22;                           /* Scharfetter, 1e16 cm^-3 */
        m->bgn_E=6.92e-3; m->bgn_N=1.3e23; m->bgn_C=0.5;  /* Klaassen 1992 */
        /* MLDA, (100) interface: every valley keeps its Boltzmann share of
           the density of states and its own confinement mass - electrons in
           the 2 Delta-2 valleys (m_l = 0.916, 1/3) and the 4 Delta-4 valleys
           (m_t = 0.19, 2/3); holes heavy (m_z ~0.29, 0.84) and light (~0.20) */
        m->mq_e1=0.916; m->mq_e2=0.19; m->wq_e1=1./3.; m->mq_h1=0.29; m->mq_h2=0.20; m->wq_h1=0.84;
        m->ms_e=0.50; m->ms_h=0.50;
        /* metal contacts: A** 112 / 32 A/cm^2K^2 (Crowell; Andrews-Lepselter),
           barrier tunnelling masses 0.26 / 0.39 (Chang-Sze, Yu) */
        m->rich_n=1.12e6; m->rich_p=3.2e5; m->mt_e=0.26; m->mt_h=0.39;
        /* Lombardi (1988) as parameterised in Sentaurus: B/F + C N^l / F^(1/3); delta/F^2 */
        m->lb_on=3;
        m->lbB_n=4.75e7; m->lbC_n=580.;  m->lbL_n=0.125;  m->lbD_n=5.82e14;
        m->lbB_p=9.925e6; m->lbC_p=2947.; m->lbL_p=0.0317; m->lbD_p=2.0546e14;
        /* impact ionisation: van Overstraeten & de Man 1970 - electrons
           7.03e5 /cm, 1.231e6 V/cm; holes 1.582e6 /cm, 2.036e6 V/cm below
           4e5 V/cm and 6.71e5 /cm, 1.693e6 V/cm above; optical phonon
           0.063 eV for the temperature dependence */
        m->ii_on=1; m->ii_hw=0.063; m->ii_m[0]=m->ii_m[1]=1.;
        m->ii_a[0][0]=m->ii_a[0][1]=7.03e7;  m->ii_b[0][0]=m->ii_b[0][1]=1.231e8; m->ii_E0[0]=4e7;
        m->ii_a[1][0]=1.582e8; m->ii_b[1][0]=2.036e8; m->ii_a[1][1]=6.71e7; m->ii_b[1][1]=1.693e8; m->ii_E0[1]=4e7;
        break;
    case 1: /* Ge: Nc 1.04e19, Nv 6.0e18 cm^-3 (Sze; Ioffe NSM) -> ni 2.2e13 cm^-3 at 300 K
               (earlier internal versions had Nv 10x too large: ni 3x too high) */
        m->Eg=0.742-4.77e-4*T*T/(T+235.); m->chi=4.00; m->eps_r=16.2;
        m->Nc=1.04e25*pow(T/300.,1.5); m->Nv=6.0e24*pow(T/300.,1.5);
        m->mu_n_max=0.39; m->mu_p_max=0.19; m->mu_n_min=0.040; m->mu_p_min=0.020;
        m->Nref_n=1.30e23; m->Nref_p=1.00e23; m->alpha_n=0.56; m->alpha_p=0.43;
        m->mt_min=0.; m->mt_max_n=-1.66; m->mt_max_p=-2.33; m->mt_Nref=0.; m->mt_alpha=0.;   /* lattice T^-1.66 / T^-2.33 */
        m->vsat_n=6e4; m->vsat_p=5.4e4; m->beta_n=1.; m->beta_p=1.;
        m->tau_n0=1e-3; m->tau_p0=1e-3; m->Cn=1e-42; m->Cp=1e-42; m->Brad=6.4e-20;
        m->rich_n=1.43e6; m->rich_p=4.1e5; m->mt_e=0.12; m->mt_h=0.28; break;
    case 2: /* GaAs */
        m->Eg=1.519-5.405e-4*T*T/(T+204.); m->chi=4.07; m->eps_r=12.9;
        m->Nc=4.37e23*pow(T/300.,1.5); m->Nv=8.68e24*pow(T/300.,1.5);
        /* electrons: Sotoodeh, Khalid & Rezazadeh 2000 (9400, 500, 6.0e16, 0.394;
           mu_max (300/T)^2.1, N_ref (T/300)^3.0) */
        m->mu_n_max=0.94; m->mu_p_max=0.040; m->mu_n_min=0.050; m->mu_p_min=0.0020;
        m->Nref_n=6.0e22; m->Nref_p=2.75e23; m->alpha_n=0.394; m->alpha_p=0.394;
        m->mt_min=0.; m->mt_max_n=-2.1; m->mt_max_p=-2.1; m->mt_Nref=3.0; m->mt_alpha=0.;
        m->vsat_n=7.7e4; m->vsat_p=7.7e4; m->beta_n=1.; m->beta_p=1.;
        m->tau_n0=1e-9; m->tau_p0=1e-9; m->Cn=1e-43; m->Cp=1e-43; m->Brad=1.5e-16;
        m->rich_n=8.16e4; m->rich_p=7.44e5; m->mt_e=0.067; m->mt_h=0.45;
        /* impact ionisation: Bulman et al. 1983 (as tabulated by Quay 2001) -
           electrons 2.99e5 /cm, 6.848e5 V/cm, m 1.6; holes 2.215e5 /cm,
           6.57e5 V/cm, m 1.75 */
        m->ii_on=1; m->ii_E0[0]=m->ii_E0[1]=1e30;
        m->ii_a[0][0]=m->ii_a[0][1]=2.99e7;  m->ii_b[0][0]=m->ii_b[0][1]=6.848e7; m->ii_m[0]=1.6;
        m->ii_a[1][0]=m->ii_a[1][1]=2.215e7; m->ii_b[1][0]=m->ii_b[1][1]=6.57e7;  m->ii_m[1]=1.75;
        break;
    case 3: /* InP: Eg(T) Vurgaftman, Meyer & Ram-Mohan 2001 -> 1.353 eV at 300 K
               (earlier internal versions used the 300 K gap as Eg(0)) */
        m->Eg=1.4236-3.63e-4*T*T/(T+162.); m->chi=4.38; m->eps_r=12.5;
        m->Nc=5.7e23*pow(T/300.,1.5); m->Nv=1.1e25*pow(T/300.,1.5);
        /* electrons: Sotoodeh et al. 2000 (5200, 400, 3.0e17, 0.47; (300/T)^2.0, (T/300)^3.25) */
        m->mu_n_max=0.52; m->mu_p_max=0.015; m->mu_n_min=0.040; m->mu_p_min=0.0010;
        m->Nref_n=3.00e23; m->Nref_p=4.90e23; m->alpha_n=0.47; m->alpha_p=0.40;
        m->mt_min=0.; m->mt_max_n=-2.0; m->mt_max_p=-2.0; m->mt_Nref=3.25; m->mt_alpha=0.;
        m->vsat_n=1e5; m->vsat_p=5e4; m->beta_n=1.; m->beta_p=1.;
        m->tau_n0=1e-8; m->tau_p0=1e-8; m->Cn=1e-43; m->Cp=1e-43; m->Brad=8.5e-17;
        m->rich_n=9.6e4; m->rich_p=7.2e5; m->mt_e=0.08; m->mt_h=0.60; break;
    case 4: /* 4H-SiC */
        /* chi 3.7 eV: SiC/SiO2 conduction-band offset 2.75 eV (Afanas'ev et al. 1996: 2.7-2.8) */
        m->Eg=3.265-6.5e-4*T*T/(T+1300.); m->chi=3.7; m->eps_r=9.7;
        m->Nc=1.73e25*pow(T/300.,1.5); m->Nv=2.64e25*pow(T/300.,1.5);
        /* electrons Roschke & Schwierz 2001; holes Schaffer et al. 1994
           (124, 15.9, 1.76e19, 0.34); mu_max (T/300)^-2.40 / ^-2.15, mu_min ^-0.5 */
        m->mu_n_max=0.095; m->mu_p_max=0.0124; m->mu_n_min=0.0040; m->mu_p_min=0.00159;
        m->Nref_n=1.94e23; m->Nref_p=1.76e25; m->alpha_n=0.61; m->alpha_p=0.34;
        m->mt_min=-0.5; m->mt_max_n=-2.40; m->mt_max_p=-2.15; m->mt_Nref=0.; m->mt_alpha=0.;
        m->vsat_n=2.2e5; m->vsat_p=1.6e5; m->beta_n=1.2; m->beta_p=1.;
        m->tau_n0=1e-6; m->tau_p0=1e-7; m->Cn=5e-44; m->Cp=2e-44; m->Brad=1.5e-18;   /* Galeckas 1997: B 1.5e-12 cm^3/s */
        m->rich_n=1.46e6; m->rich_p=9.6e5; m->mt_e=0.33; m->mt_h=0.80;
        /* impact ionisation along <0001> (vertical devices): Hatakeyama et
           al. 2004 - electrons 1.76e8 /cm, 3.30e7 V/cm; holes 3.41e8 /cm,
           2.50e7 V/cm */
        m->ii_on=1; m->ii_E0[0]=m->ii_E0[1]=1e30; m->ii_m[0]=m->ii_m[1]=1.;
        m->ii_a[0][0]=m->ii_a[0][1]=1.76e10; m->ii_b[0][0]=m->ii_b[0][1]=3.30e9;
        m->ii_a[1][0]=m->ii_a[1][1]=3.41e10; m->ii_b[1][0]=m->ii_b[1][1]=2.50e9;
        /* inversion-channel mobility at oxide interfaces (Lombardi bit,
           electrons only - no hole parameters): surface phonons B 1e6 cm/s,
           C 3.23e6 K cm/s (V/cm)^-2/3 (1.077e4 with T/300), exponent 0.0284;
           roughness delta 1.7e13 cm^2/Vs, eta 1.7e29 V^2/(cm s) - Uhnevionak,
           PhD thesis FAU Erlangen 2015, Tables 6-7 (IEEE TED 62, 2562, 2015),
           the set of its 34 nm oxide (N_A 5e17) device: with it a long-
           channel NMOS reaches the measured 30-40 cm^2/Vs peak and 10-20 at
           1 MV/cm (validate.py section 21); the thesis's 25.5 nm set (delta
           1.6e14, eta 1.6e30, lightly doped Hall samples) leaves it at 100+.
           Coulomb scattering on the interface charge: the same thesis's form
           (Eqs. 26-28) with n_trans of its Table 5 and Sentaurus-style
           values (mu1 40 cm^2/Vs, nu 1.5, N0 1e11 cm^-2, e1 1, e2 0.5, E0
           2e5 V/cm, gam 2) - checked, not fitted, against measured channel
           mobilities (section 21) */
        m->lb_on=1;
        m->lbB_n=1e6; m->lbC_n=1.077e4; m->lbL_n=0.0284; m->lbD_n=1.7e13; m->lbE_n=1.7e29;
        m->lbc_on=1; m->lbc_mu1=40.; m->lbc_nu=1.5; m->lbc_N0=1e11; m->lbc_e1=1.; m->lbc_e2=0.5;
        m->lbc_E0=2e5; m->lbc_gam=2.;
        /* incomplete ionisation: nitrogen on hexagonal and cubic sites (1:1),
           70.9 and 123.7 meV, alpha 3.38e-8 and 4.65e-8 eV cm (Kagamihara et
           al.), g_D 2; aluminium 225 meV, alpha 3.2e-8 eV cm, g_A 4 (the
           centre of the values compiled by Burin et al., arXiv:2410.06798) */
        m->ion_on=1; m->ion_w[0]=m->ion_w[1]=0.5;
        m->ion_Ed[0]=0.0709; m->ion_ad[0]=3.38e-10; m->ion_Ed[1]=0.1237; m->ion_ad[1]=4.65e-10; m->ion_gd=2.;
        m->ion_Ea=0.225; m->ion_aa=3.2e-10; m->ion_ga=4.;
        /* c-axis anisotropy (Burin et al., TCAD parameters for 4H-SiC: a
           review, arXiv:2410.06798): mu_perp/mu_par = 0.83 +- 0.07 for
           electrons (faster along c), 1.15 +- 0.04 for holes */
        m->ani_n=1./0.83; m->ani_p=1./1.15;
        break;
    case 5: /* GaN */
        m->Eg=3.507-9.09e-4*T*T/(T+830.); m->chi=4.1; m->eps_r=8.9;
        m->Nc=2.3e24*pow(T/300.,1.5); m->Nv=4.6e25*pow(T/300.,1.5);
        m->mu_n_max=0.120; m->mu_p_max=0.0030; m->mu_n_min=0.0055; m->mu_p_min=0.00030;
        m->Nref_n=1.00e23; m->Nref_p=3.00e23; m->alpha_n=1.0; m->alpha_p=2.0;
        m->mt_min=-1.02; m->mt_max_n=-3.84; m->mt_max_p=-3.84; m->mt_Nref=0.; m->mt_alpha=0.;   /* Farahmand 2001 exponents */
        m->vsat_n=2.5e5; m->vsat_p=2e5; m->beta_n=1.; m->beta_p=1.;
        m->tau_n0=1e-8; m->tau_p0=1e-8; m->Cn=1e-43; m->Cp=1e-43; m->Brad=1.1e-16;
        m->rich_n=2.64e5; m->rich_p=9.6e5; m->mt_e=0.22; m->mt_h=0.80;
        /* impact ionisation: Ji, Ercan & Chowdhury 2019 (homojunctions) -
           electrons 2.11e9 /cm, 3.689e7 V/cm; holes 4.39e6 /cm, 1.8e7 V/cm */
        m->ii_on=1; m->ii_E0[0]=m->ii_E0[1]=1e30; m->ii_m[0]=m->ii_m[1]=1.;
        m->ii_a[0][0]=m->ii_a[0][1]=2.11e11; m->ii_b[0][0]=m->ii_b[0][1]=3.689e9;
        m->ii_a[1][0]=m->ii_a[1][1]=4.39e8;  m->ii_b[1][0]=m->ii_b[1][1]=1.8e9;
        break;
    case 6: /* Al(x)Ga(1-x)As, x=0.3: Eg(300K)=1.424+1.247x=1.798 eV (direct);
               band offsets dEc:dEv = 65:35 vs GaAs -> dEc=0.243 eV, chi=3.827 */
        m->Eg=1.882-5.58e-4*T*T/(T+295.); m->chi=3.827; m->eps_r=12.24;
        m->Nc=7.2e23*pow(T/300.,1.5); m->Nv=1.05e25*pow(T/300.,1.5);
        m->mu_n_max=0.35; m->mu_p_max=0.025; m->mu_n_min=0.020; m->mu_p_min=0.0015;
        m->Nref_n=6.00e22; m->Nref_p=1.00e23; m->alpha_n=0.394; m->alpha_p=0.394;
        m->mt_min=0.; m->mt_max_n=-2.1; m->mt_max_p=-2.1; m->mt_Nref=3.0; m->mt_alpha=0.;   /* as GaAs */
        m->vsat_n=6e4; m->vsat_p=5e4; m->beta_n=1.; m->beta_p=1.;
        m->tau_n0=1e-9; m->tau_p0=1e-9; m->Cn=1e-43; m->Cp=1e-43; m->Brad=5e-17;
        m->rich_n=1.08e5; m->rich_p=6.6e5; m->mt_e=0.092; m->mt_h=0.50; break;
    case 7: /* Al(x)Ga(1-x)N, x=0.25 - HEMT barrier.
               Eg: Vegard + bowing b=1.0 eV (Vurgaftman, Meyer & Ram-Mohan 2001; their
               2003 nitride update recommends 0.7 eV) -> 3.92 eV @300K
               dEc = 0.7*dEg vs GaN -> chi = 4.10-0.34 = 3.76 eV */
        m->Eg=3.990-9.09e-4*T*T/(T+830.); m->chi=3.76; m->eps_r=8.8;
        m->Nc=3.2e24*pow(T/300.,1.5); m->Nv=4.6e25*pow(T/300.,1.5);
        m->mu_n_max=0.030; m->mu_p_max=0.0010; m->mu_n_min=0.0030; m->mu_p_min=0.00020;
        m->Nref_n=1.00e23; m->Nref_p=3.00e23; m->alpha_n=1.0; m->alpha_p=2.0;
        m->mt_min=-1.02; m->mt_max_n=-3.84; m->mt_max_p=-3.84; m->mt_Nref=0.; m->mt_alpha=0.;   /* as GaN */
        m->vsat_n=1.5e5; m->vsat_p=1e5; m->beta_n=1.; m->beta_p=1.;
        m->tau_n0=1e-9; m->tau_p0=1e-9; m->Cn=1e-43; m->Cp=1e-43; m->Brad=1e-16;
        m->rich_n=3.0e5; m->rich_p=9.6e5; m->mt_e=0.25; m->mt_h=1.0; break;
    /* Insulators: chi sets the band offsets to the semiconductors (SiO2/Si:
       dEc 3.10, dEv 4.78 eV); mt_* are the tunnelling masses in the layer. */
    case 8: /* SiO2 (insulator) */
        m->insulator=1; m->Eg=9.0; m->chi=0.95; m->eps_r=3.9; m->mt_e=0.42; m->mt_h=0.33; break;
    case 9: /* Al2O3 (insulator, ALD): dEc(Si) 2.7 eV */
        m->insulator=1; m->Eg=6.8; m->chi=1.35; m->eps_r=9.0; m->mt_e=0.35; m->mt_h=0.35; break;
    case 10: /* HfO2 (high-k): k 22, Eg 5.8 eV, dEc(Si) 1.5 eV, dEv(Si) ~3.2 eV */
        m->insulator=1; m->Eg=5.8; m->chi=2.55; m->eps_r=22.0; m->mt_e=0.18; m->mt_h=0.20; break;
    case 11: /* Si3N4: k 7.5, Eg 5.1 eV, dEc(Si) 2.0 eV */
        m->insulator=1; m->Eg=5.1; m->chi=2.05; m->eps_r=7.5; m->mt_e=0.50; m->mt_h=0.50; break;
    case 12: /* Void (defects): vacuum, no carriers; a huge barrier for tunnelling */
        m->insulator=1; m->Eg=10.; m->chi=0.; m->eps_r=1.0; m->mt_e=1.; m->mt_h=1.; break;
    case 13: /* Metal inclusion (defects): a floating, uncharged conductor -
                eps -> infinity makes it an equipotential with zero net charge;
                its Schottky pinning comes from the surface states the host
                gets (see semidefects.py) */
        m->insulator=1; m->Eg=10.; m->chi=0.; m->eps_r=1.0e3; m->mt_e=1.; m->mt_h=1.; break;
    default:
        fprintf(stderr,"semisim: WARNING unknown material id %d, using Si\n",id);
        mat_init(m,0,T); return;
    }
    if(!m->insulator && !(m->mq_e1>0.)){    /* generic: DOS-like single masses */
        static const double me[8]={0.916,0.082,0.067,0.08,0.37,0.20,0.09,0.23};
        static const double mh[8]={0.29, 0.28, 0.50, 0.60,1.00,1.00,0.55,1.00};
        m->mq_e1=m->mq_e2=me[id]; m->wq_e1=1.; m->mq_h1=m->mq_h2=mh[id]; m->wq_h1=1.;
        m->ms_e=me[id]<0.5?me[id]:0.5; m->ms_h=0.5;
    }
    m->ni = m->insulator ? 0. : sqrt(m->Nc*m->Nv)*exp(-m->Eg/(2.*m->VT));
    m->ii_g = m->ii_hw>0. ? tanh(m->ii_hw/(2.*KB*300./Q))/tanh(m->ii_hw/(2.*m->VT)) : 1.;
    /* band-to-band tunnelling: silicon A 4e14 cm^-3 s^-1, B 1.9e7 V/cm, P 2.5
       (Hurkx, Klaassen & Knuvers 1992); the other semiconductors: B scaled
       with the gap as Eg^1.5 (Kane's exponent) from silicon's 1.1245 eV,
       P 2 for a direct gap (GaAs, InP, GaN, AlGaAs x 0.3, AlGaN), 2.5 for an
       indirect one (Si, Ge, SiC) - an estimate, not a fit */
    if(!m->insulator){
        int direct = (id==2 || id==3 || id==5 || id==6 || id==7);
        m->bt_A=4e14; m->bt_P = direct ? 2.0 : 2.5;
        m->bt_B=1.9e7*pow(m->Eg/1.1245,1.5);
    }
}
/* Band-to-band tunnelling: the field factor A F^P exp(-B/F) (pairs / s / m^3)
   at the field F (V/m); 0 where it cannot matter */
static inline double btbt_F(const Mat *m, double F){
    if(!(m->bt_A>0.)) return 0.;
    double Fc=F*1e-2;                                  /* V/cm */
    if(!(Fc>1e4)) return 0.;
    double e=m->bt_B/Fc; if(e>700.) return 0.;
    return 1e6*m->bt_A*pow(Fc,m->bt_P)*exp(-e);
}
/* The occupation factor D = f_v(x1) - f_c(x2): an electron leaves the valence
   band at x1 = x - (l/2) u and arrives in the conduction band at x2 = x + (l/2) u
   (u the unit vector up the potential, l = Eg/F the path), at the energy of
   the node's mid-gap.  The valence band at x1 is filled to the holes' quasi-
   Fermi level there, the conduction band at x2 to the electrons':
       f_v = 1/(1 + (p/ni) exp(dp)),  dp = (phi_p(x1) - phi_p(x))/VT,
       f_c = 1/(1 + (ni/n) exp(dn)),  dn = (phi_n(x2) - phi_n(x))/VT,
   n, p, ni at the node.  With flat quasi-Fermi levels (dp = dn = 0) this is
   Hurkx's (ni^2 - np)/((n+ni)(p+ni)): zero in equilibrium, and only where
   the node's mid-gap lies between the two quasi-Fermi levels (the energy
   window of a reverse-biased junction).  In a junction carrying a large
   reverse current the drifting carriers raise n p above ni^2 at the node -
   Hurkx's factor would turn the generation into a recombination there - but
   their quasi-Fermi levels drop with the potential, and at the path's ends
   the bands are still empty / full: D stays at 1.  Negative D (forward bias:
   the tunnel current of an Esaki diode) is cut to 0 - the generation is
   lagged, a sink would not be.                                              */
static inline double btbt_D(double n, double p, double ni, double dn, double dp){
    double a=log(fmax(p,1e-300)/ni)+dp, b=log(ni/fmax(n,1e-300))+dn;
    double fv = a>0. ? exp(-a)/(1.+exp(-a)) : 1./(1.+exp(a));
    double fc = b>0. ? exp(-b)/(1.+exp(-b)) : 1./(1.+exp(b));
    double D=fv-fc;
    return D>1. ? 1. : D<0. ? 0. : D;       /* generation only: no forward (Esaki) tunnel current */
}

/* Band offsets: pick the reference (first semiconductor), then give every
   semiconductor its effective ln(Nc), ln(Nv) in the common gauge. */
static void mat_prepare(Dev *d){
    d->ref_mat=0;
    for(int i=0;i<d->n_mats;i++) if(!d->mats[i].insulator){ d->ref_mat=i; break; }
    const Mat *r=&d->mats[d->ref_mat];
    d->Cref = r->insulator ? 4.6 : r->chi + 0.5*r->Eg + 0.5*r->VT*log(r->Nc/r->Nv);
    for(int i=0;i<d->n_mats;i++){
        Mat *m=&d->mats[i];
        if(m->insulator){ m->lnc=m->lnv=-1e300; continue; }
        m->lnc = log(m->Nc) + (m->chi - d->Cref)/m->VT;
        m->lnv = log(m->Nv) + (d->Cref - m->chi - m->Eg)/m->VT;
    }
}

/* Arora / Caughey-Thomas low-field mobility + Caughey-Thomas saturation.
   E is the DRIVING field for that carrier (|grad phi_n| or |grad phi_p|). */
static double mob_low(const Mat *m, double Ntot, int hole){
    if(Ntot<1.)Ntot=1.;
    double tr=m->T/300.;
    if(m->mas_on){                      /* Masetti 1983 */
        int c=hole?1:0;
        double muL=(hole?m->mu_p_max:m->mu_n_max)*pow(tr,hole?m->mt_max_p:m->mt_max_n);
        double mu=m->mas_min1[c]*exp(-m->mas_Pc[c]/Ntot)
                 +(muL-m->mas_min2[c])/(1.+pow(Ntot/m->mas_Cr[c],m->mas_a[c]))
                 -m->mas_mu1[c]/(1.+pow(m->mas_Cs[c]/Ntot,m->mas_b[c]));
        return mu>1e-6 ? mu : 1e-6;
    }
    double mumin = (hole?m->mu_p_min:m->mu_n_min)*pow(tr,m->mt_min);
    double mumax = (hole?m->mu_p_max:m->mu_n_max)*pow(tr,hole?m->mt_max_p:m->mt_max_n);
    double Nref  = (hole?m->Nref_p:m->Nref_n)*pow(tr,m->mt_Nref);
    double alpha = (hole?m->alpha_p:m->alpha_n)*pow(tr,m->mt_alpha);
    if(mumax<mumin) mumax=mumin;
    return mumin + (mumax-mumin)/(1.+pow(Ntot/Nref,alpha));
}
static double mob_hf(double mu0, double E, double vsat, double beta){
    double r=mu0*fabs(E)/vsat;
    if(r<1e-12) return mu0;
    return mu0/pow(1.+pow(r,beta),1./beta);
}
/* its derivative d mu / d|E| (the coupled Newton's Jacobian) */
static double mob_hf_dE(double mu0, double E, double vsat, double beta){
    double r=mu0*fabs(E)/vsat;
    if(r<1e-12) return 0.;
    double rb=pow(r,beta);
    return -mu0*(mu0/vsat)*rb/r*pow(1.+rb,-1./beta-1.);
}

static inline double B(double x){                 /* Bernoulli x/(e^x-1) */
    if(fabs(x)<1e-6) return 1.-x/2.+x*x/12.;
    if(x> 700.) return 0.;
    if(x<-700.) return -x;
    return x/expm1(x);
}
/* d B(x)/dx */
static inline double dB(double x){
    if(fabs(x)<1e-4) return -0.5+x/6.;
    if(x>700.) return 0.;
    if(x<-700.) return -1.;
    double b=B(x); return b*(1.-b-x)/x;
}

static inline double clampe(double e){ return e<LN_MIN?LN_MIN:(e>LN_MAX?LN_MAX:e); }
/* ------------------------------------------------ Fermi-Dirac integrals
   F(eta) = F_1/2(eta) = 2/sqrt(pi) int_0^inf sqrt(x) / (1 + exp(x - eta)) dx
   (normalised: F -> exp(eta) for eta -> -inf) and its derivative F_-1/2.
   eta < -1: the alternating series sum (-1)^(k+1) exp(k eta) / k^1.5;
   -1 <= eta <= 80: a table (step 1/64) from quadrature (Simpson, x = t^2,
   8000 panels), cubic Hermite between its points; above: the Sommerfeld
   expansion.  Relative error below 1e-10 everywhere (validate.py section
   39 against an independent quadrature).  Blakemore 1982; Fukushima 2015. */
#define FD_LO (-1.0)
#define FD_HI 80.0
#define FD_DH (1.0/64.0)
#define FD_NT ((int)((FD_HI-FD_LO)/FD_DH)+1)
static int g_fd_frozen = 0;     /* (small-signal AC: the factors stay at the steady state's; their derivatives are in J) */
static double *g_fdtab = NULL;                /* F, F' at the table points */
static void fd_quad(double eta, double *F, double *dF){
    const int M=8000; const double tm=sqrt(fmax(eta,0.)+50.), h=tm/M;
    double s1=0., s2=0.;
    for(int i=0;i<=M;i++){
        double t=i*h, x=t*t-eta, fe = x>700. ? 0. : 1./(1.+exp(x));
        double w = (i==0||i==M) ? 1. : (i&1) ? 4. : 2.;
        s1+=w*2.*t*t*fe; s2+=w*2.*fe;
    }
    *F=s1*h/3.*2./sqrt(M_PI); *dF=s2*h/3./sqrt(M_PI);
}
static int fd_init(void){
    if(g_fdtab) return 1;
    double *t=(double*)malloc(2*(size_t)FD_NT*sizeof(double));
    if(!t) return 0;
    #pragma omp parallel for schedule(static)
    for(int i=0;i<FD_NT;i++) fd_quad(FD_LO+i*FD_DH,&t[2*i],&t[2*i+1]);
    g_fdtab=t;
    return 1;
}
static double fd_F12(double eta, double *dF){
    if(eta<FD_LO){
        double e=exp(eta), ek=e, s=0., sd=0.;
        for(int k=1;k<200;k++){
            double sg = (k&1) ? 1. : -1., kk=(double)k;
            s+=sg*ek/(kk*sqrt(kk)); sd+=sg*ek/sqrt(kk);
            ek*=e; if(ek<1e-18*s) break;
        }
        if(dF) *dF=sd;
        return s;
    }
    if(eta>FD_HI || !g_fdtab){
        if(eta>FD_HI){
            double a=4./(3.*sqrt(M_PI))*eta*sqrt(eta), i2=1./(eta*eta), P=M_PI*M_PI;
            double c=1.+P/8.*i2+7.*P*P/640.*i2*i2;
            if(dF) *dF=2./sqrt(M_PI)*sqrt(eta)*(1.-P/24.*i2-7.*P*P/384.*i2*i2);
            return a*c;
        }
        double F,D; fd_quad(eta,&F,&D); if(dF) *dF=D; return F;
    }
    double u=(eta-FD_LO)/FD_DH; int i=(int)u; if(i>FD_NT-2) i=FD_NT-2; if(i<0) i=0;
    double x=u-i, h=FD_DH, f0=g_fdtab[2*i], d0=g_fdtab[2*i+1], f1=g_fdtab[2*i+2], d1=g_fdtab[2*i+3];
    double x2=x*x, x3=x2*x;
    double h00=2*x3-3*x2+1, h10=x3-2*x2+x, h01=-2*x3+3*x2, h11=x3-x2;
    if(dF){
        double g00=(6*x2-6*x)/h, g10=3*x2-4*x+1, g01=(-6*x2+6*x)/h, g11=3*x2-2*x;
        *dF=g00*f0+g10*d0+g01*f1+g11*d1;
    }
    return h00*f0+h10*h*d0+h01*f1+h11*h*d1;
}
/* eta with F_1/2(eta) = u (u > 0): Newton on ln F from a Joyce-Dixon /
   Sommerfeld start */
static double fd_inv(double u){
    double eta;
    if(u<=0.) return -745.;
    if(u<1e-8) return log(u)+u/sqrt(8.);
    if(u<8.) eta=log(u)+0.353553390593*u-4.95009e-3*u*u+1.48386e-4*u*u*u-4.42563e-6*u*u*u*u;
    else eta=pow(0.75*sqrt(M_PI)*u,2./3.);
    for(int it=0;it<40;it++){
        double D, F=fd_F12(eta,&D), st=(log(F)-log(u))*F/D;
        eta-=st; if(fabs(st)<1e-14*(1.+fabs(eta))) break;
    }
    return eta;
}
/* ln gamma = ln F_1/2(eta) - eta of the density ratio u = n / N_c (0 for u -> 0) */
static double fd_lngam(double u){
    if(!(u>0.)) return 0.;
    if(u<1e-8) return -u/sqrt(8.);
    return log(u)-fd_inv(u);
}

static inline double n_of(const Mat *m, double phi, double phin){
    return exp(clampe(m->lnc+(phi-phin)/m->VT));
}
static inline double p_of(const Mat *m, double phi, double phip){
    return exp(clampe(m->lnv+(phip-phi)/m->VT));
}

/* SRH (midgap trap) + Auger + radiative; derivatives for linearisation */
static inline void recomb(const Mat *m, double ni, double tf, double n, double p,
                          double *R, double *dRn, double *dRp){
    double ni2=ni*ni, np=n*p-ni2;
    double den=tf*(m->tau_p0*(n+ni)+m->tau_n0*(p+ni))+1e-300;
    double Rs=np/den;
    double dsn=(p*den-np*tf*m->tau_p0)/(den*den);
    double dsp=(n*den-np*tf*m->tau_n0)/(den*den);
    double Au=m->Cn*n+m->Cp*p;
    *R  = Rs + Au*np + m->Brad*np;
    *dRn= dsn + m->Cn*np + Au*p + m->Brad*p;
    *dRp= dsp + m->Cp*np + Au*n + m->Brad*n;
}

/* ----------------------------------------------------------- geometry */
static inline double fv_len(const double *c, int i, int N){
    if(N<2) return 1.;
    if(i==0)   return 0.5*(c[1]-c[0]);
    if(i==N-1) return 0.5*(c[N-1]-c[N-2]);
    return 0.5*(c[i+1]-c[i-1]);
}

/* Neighbour enumeration: 6 directions, returns 0 if outside the domain.
   dir: 0 x-,1 x+,2 y-,3 y+,4 z-,5 z+.  h = node spacing, area = face area. */
static inline int nbr(const Dev *d, int i, int j, int l, int dir,
                      size_t *kn, double *h, double *area){
    int Nx=d->Nx,Ny=d->Ny,Nz=d->Nz;
    switch(dir){
    case 0: if(i==0)    return 0; *kn=IDX(i-1,j,l,Nx,Ny); *h=d->xs[i]-d->xs[i-1]; *area=d->Ly[j]*d->Lz[l]; return 1;
    case 1: if(i==Nx-1) return 0; *kn=IDX(i+1,j,l,Nx,Ny); *h=d->xs[i+1]-d->xs[i]; *area=d->Ly[j]*d->Lz[l]; return 1;
    case 2: if(j==0)    return 0; *kn=IDX(i,j-1,l,Nx,Ny); *h=d->ys[j]-d->ys[j-1]; *area=d->Lx[i]*d->Lz[l]; return 1;
    case 3: if(j==Ny-1) return 0; *kn=IDX(i,j+1,l,Nx,Ny); *h=d->ys[j+1]-d->ys[j]; *area=d->Lx[i]*d->Lz[l]; return 1;
    case 4: if(l==0)    return 0; *kn=IDX(i,j,l-1,Nx,Ny); *h=d->zs[l]-d->zs[l-1]; *area=d->Lx[i]*d->Ly[j]; return 1;
    default:if(l==Nz-1) return 0; *kn=IDX(i,j,l+1,Nx,Ny); *h=d->zs[l+1]-d->zs[l]; *area=d->Lx[i]*d->Ly[j]; return 1;
    }
}
static inline double volume(const Dev *d, int i, int j, int l){
    return d->Lx[i]*d->Ly[j]*d->Lz[l];
}
static inline void unidx(const Dev *d, size_t k, int *i, int *j, int *l){
    size_t NxNy=(size_t)d->Nx*(size_t)d->Ny;
    *l=(int)(k/NxNy); size_t r=k-(size_t)(*l)*NxNy;
    *j=(int)(r/(size_t)d->Nx); *i=(int)(r-(size_t)(*j)*(size_t)d->Nx);
}

/* ------------------------------------------------ node-level band data
   Effective densities include band-gap narrowing, split symmetrically
   (Ec down, Ev up by dEg/2): ln Nc_eff = lnc + bgn, ln Nv_eff = lnv + bgn. */
static inline const Mat *MK(const Dev *d, size_t k){ return &d->mats[d->mat_idx[k]]; }
/* ln of the effective densities of states at node k: material + band-gap
   narrowing + quantum-confinement factor (electrons qcn, holes qcp) */
static inline double lncK(const Dev *d, size_t k){ return MK(d,k)->lnc+d->bgn[k]+d->qcn[k]+d->fdn[k]; }
static inline double lnvK(const Dev *d, size_t k){ return MK(d,k)->lnv+d->bgn[k]+d->qcp[k]+d->fdp[k]; }
static inline double niK (const Dev *d, size_t k){ return MK(d,k)->ni*exp(d->bgn[k]+0.5*(d->qcn[k]+d->qcp[k]+d->fdn[k]+d->fdp[k])); }
static inline double nK(const Dev *d, size_t k, double psi, double qn){
    const Mat *m=MK(d,k); return exp(clampe(m->lnc+d->bgn[k]+d->qcn[k]+d->fdn[k]+(psi-qn)/m->VT));
}
static inline double pK(const Dev *d, size_t k, double psi, double qp){
    const Mat *m=MK(d,k); return exp(clampe(m->lnv+d->bgn[k]+d->qcp[k]+d->fdp[k]+(qp-psi)/m->VT));
}
/* band-potential differences of an edge a->b (units of VT): electrons
   D = dpsi/VT + d(ln Nc_eff), holes D = dpsi/VT - d(ln Nv_eff) */
static inline double dlnc(const Dev *d, size_t a, size_t b){ return lncK(d,b)-lncK(d,a); }
static inline double dlnv(const Dev *d, size_t a, size_t b){ return lnvK(d,b)-lnvK(d,a); }
/* Incomplete ionisation: the ionised donor and acceptor densities of node k
   at carrier densities n, p (m^-3), and their derivatives with respect to
   psi at fixed quasi-Fermi potentials (dn/dpsi = n/VT, dp/dpsi = -p/VT):
   dNp <= 0, dNm >= 0, so both deepen the Poisson diagonal.  The level
   follows the local band edge (band-gap narrowing, image-force lowering). */
#define ION_W 4                            /* doubles per node in Dev.ion */
static inline int ion_node(const Dev *d, size_t k){
    return d->ion && ((d->ion[ION_W*k]>0. && d->Nd[k]>0.) || (d->ion[ION_W*k+2]>0. && d->Na[k]>0.));
}
static inline void ion_eval(const Dev *d, size_t k, double n, double p,
                            double *Np, double *dNp, double *Nm, double *dNm){
    double Nd=d->Nd[k], Na=d->Na[k];
    *Np=Nd; *Nm=Na; *dNp=*dNm=0.;
    if(!d->ion) return;
    const double *x=d->ion+ION_W*k; const Mat *m=MK(d,k); double VT=m->VT;
    if(Nd>0. && x[0]>0.){
        double e=d->bgn[k]+d->qcn[k]+d->fdn[k], ne= e!=0. ? n*exp(-e) : n;
        double a=ne/x[0], f=m->ion_w[0]/(1.+a), df=-m->ion_w[0]*a/((1.+a)*(1.+a));
        if(m->ion_w[1]>0. && x[1]>0.){
            double b=ne/x[1]; f+=m->ion_w[1]/(1.+b); df-=m->ion_w[1]*b/((1.+b)*(1.+b));
        }
        *Np=Nd*f; *dNp=Nd*df/VT;
    }
    if(Na>0. && x[2]>0.){
        double e=d->bgn[k]+d->qcp[k]+d->fdp[k], pe= e!=0. ? p*exp(-e) : p;
        double c=pe/x[2];
        *Nm=Na/(1.+c); *dNm=Na*c/((1.+c)*(1.+c)*VT);
    }
}
/* The doping scale of the solver's heuristics (quasi-neutral majority
   tests, the neutral-region predictor): |Nd - Na|, or with incomplete
   ionisation the node's majority density when neutral - a fixed property
   of the node, not of the iterate (a test against the ionised doping of
   the current densities lets half-depleted nodes pass as neutral) */
static inline double dnet_ion(const Dev *d, size_t k){
    if(!ion_node(d,k)) return fabs(d->Nd[k]-d->Na[k]);
    return d->ion[ION_W*k+3];
}
static inline double tauf(const Dev *d, size_t k){
    const Mat *m=MK(d,k);
    if(!(d->models&2) || !(m->tau_Nref>0.)) return 1.;
    return 1./(1.+(d->Nd[k]+d->Na[k])/m->tau_Nref);
}
/* 1 if the carrier densities of node k are fixed (a contact node, except the
   semiconductor nodes of a thermionic-emission metal contact, which solve
   for n and p with an exchange to the metal); psi is fixed on every contact
   node (con_mask) */
static inline int car_fix(const Dev *d, size_t k){
    int c=d->con_mask[k]; if(!c) return 0;
    return !(d->cons[c-1].te && d->kind[k]==K_SEMI);
}
/* edge a-b touches a node of a thermionic-emission metal contact */
/* Weight of velocity saturation on an edge (1 = full).  Next to a metal
   contact (te_vw, per node, with the axis te_ax of the contact normal) it is
   0 for motion ACROSS the barrier region and rises smoothly to 1 over the
   second half of the contact column: carriers emitted over or tunnelling
   through the barrier are hot and nearly ballistic there, a local
   field-dependent mobility is not physical, and its lagged update does not
   converge (a saturated drift region fed by emission is a neutral mode of the
   Gummel map - an abrupt switch-on of saturation is one as well).  Motion
   along the contact (a channel under a Schottky gate) keeps full saturation:
   the weight is 1 - (1 - w) cos^2 of the angle between edge and normal.
   TE_COLVS = 0: only the first edge of a metal-contact node is exempt. */
static int TE_COLVS = 1;
static inline double te_node_w(const Dev *d, size_t k, const double *t, int ax){
    double w=d->te_vw[k]; if(w>=1.) return 1.;
    int a=d->te_ax[k]; double c2 = t ? t[a]*t[a] : (a==ax ? 1. : 0.);
    return 1.-(1.-w)*c2;
}
/* t: unit edge direction (graph mesh) or NULL with the edge axis ax (tensor) */
static inline double te_vsat_w(const Dev *d, size_t a, size_t b, const double *t, int ax){
    if(!d->te_vw) return 1.;
    return 0.5*(te_node_w(d,a,t,ax)+te_node_w(d,b,t,ax));
}
static inline void recombK(const Dev *d, size_t k, double *R, double *dRn, double *dRp){
    recomb(MK(d,k),niK(d,k),tauf(d,k),d->n[k],d->p[k],R,dRn,dRp);
    if(d->fdd){                     /* Fermi-Dirac: n_i^2 = n p in equilibrium moves with gamma_n gamma_p */
        const Mat *m=MK(d,k); double ni=niK(d,k), n=d->n[k], p=d->p[k];
        double den=tauf(d,k)*(m->tau_p0*(n+ni)+m->tau_n0*(p+ni))+1e-300;
        double c=-ni*ni*(1./den+m->Cn*n+m->Cp*p+m->Brad);
        *dRn+=c*d->fdd[2*k]; *dRp+=c*d->fdd[2*k+1];
    }
    if(d->tr_rp && d->tr_rp[k]<d->tr_rp[k+1]){
        double r,a,b,c,e; trap_eval(d,k,d->n[k],d->p[k],&r,&a,&b,&c,&e);
        *R+=r; *dRn+=a; *dRp+=b;
    }
}
/* the same at given densities n, p */
static inline void recombKnp(const Dev *d, size_t k, double n, double p, double *R, double *dRn, double *dRp){
    recomb(MK(d,k),niK(d,k),tauf(d,k),n,p,R,dRn,dRp);
    if(d->tr_rp && d->tr_rp[k]<d->tr_rp[k+1]){
        double r,a,b,c,e; trap_eval(d,k,n,p,&r,&a,&b,&c,&e);
        *R+=r; *dRn+=a; *dRp+=b;
    }
}
static inline double nikf(const Dev *d, size_t k){ return niK(d,k); }
/* ---- Trap dynamics in transients (models bit 11).
   Every trap level of every node fills and empties at its own rates,
       df/dt = c_n n (1 - f) - e_n f - c_p p f + e_p (1 - f),
   e_n = c_n n_1, e_p = c_p p_1 (detailed balance).  With the transient's BDF
   formula the occupancy at the new level is a local function of that node's
   n and p, f = (dt (c_n n + e_p) - a1 f_0 - a2 f_1) / (a0 + dt S),
   S = c_n n + e_n + c_p p + e_p, so it enters the node's rows directly (the
   coupled Newton and the Gummel maps alike): the
   electron equation loses U_n = N_t (c_n n (1 - f) - e_n f), the hole
   equation U_p = N_t (c_p p f - e_p (1 - f)) - U_n - U_p = N_t df/dt, the
   carriers held in the traps - and Poisson sees the charge of that f.  No
   new unknowns; DC solves keep the steady-state occupancy (the limit of
   long steps).  The occupancy of the accepted level is stored (trap_push). */
static inline int trap_dyn_on(const Dev *d){
    return (d->models&2048) && d->tr_on && d->tr_rp && d->trf[0] && d->trf_n>0;
}
static inline void trap_coef(const Dev *d, size_t k, int q, double *cn, double *cp, double *en, double *ep){
    const Mat *m=&d->mats[d->mat_idx[k]]; double VT=m->VT, ni=nikf(d,k), ni2=ni*ni;
    const TrapSp *s=&d->tsp[d->tr_s[q]]; double n1,p1;
    if(s->ref==0){ n1=m->Nc*exp(-s->E/VT); p1=ni2/n1; }
    else if(s->ref==1){ p1=m->Nv*exp(-s->E/VT); n1=ni2/p1; }
    else { n1=ni*exp(s->E/VT); p1=ni*exp(-s->E/VT); }
    *cn=d->tr_cn[q]; *cp=d->tr_cp[q]; *en=*cn*n1; *ep=*cp*p1;
}
static inline double trap_f_new(const Dev *d, int q, double cn, double cp, double en, double ep,
                                double n, double p, double *dfn, double *dfp){
    const double a0=d->tr_a[0], a1=d->tr_a[1], a2=d->tr_a[2], dt=d->tr_dt;
    const double S=cn*n+en+cp*p+ep, den=a0+dt*S;
    const double f=(dt*(cn*n+ep)-a1*d->trf[0][q]-(a2!=0.?a2*d->trf[1][q]:0.))/den;
    *dfn=dt*cn*(1.-f)/den; *dfp=-dt*cp*f/den;
    return f;
}
/* node k at densities n, p: the capture rates U_n, U_p (m^-3 s^-1) and the
   trapped charge rho (m^-3, signed), each with its n and p derivatives */
static void trap_dyn(const Dev *d, size_t k, double n, double p, double *U, double *rho){
    for(int q=0;q<9;q++) U[q]=0.;
    rho[0]=rho[1]=rho[2]=0.;
    int q0=d->tr_rp[k], q1=d->tr_rp[k+1];
    for(int q=q0;q<q1;q++){
        double cn,cp,en,ep,fn_,fp_; trap_coef(d,k,q,&cn,&cp,&en,&ep);
        const double Nt=d->tr_N[q], f=trap_f_new(d,q,cn,cp,en,ep,n,p,&fn_,&fp_);
        U[0]+=Nt*(cn*n*(1.-f)-en*f); U[1]+=Nt*(cn*(1.-f)-(cn*n+en)*fn_); U[2]-=Nt*(cn*n+en)*fp_;
        U[3]+=Nt*(cp*p*f-ep*(1.-f)); U[4]+=Nt*(cp*p+ep)*fn_;               U[5]+=Nt*(cp*f+(cp*p+ep)*fp_);
        const TrapSp *s=&d->tsp[d->tr_s[q]];
        if(s->type){ rho[0]+= s->type<0 ? -Nt*f : Nt*(1.-f); rho[1]-=Nt*fn_; rho[2]-=Nt*fp_; }
    }
}
/* the recombination of node k at densities n, p for the electron (hole = 0)
   or hole (hole = 1) equation: with trap dynamics the traps' capture rate of
   that carrier (U_n, U_p) replaces their steady-state SRH rate */
static inline void recombKc(const Dev *d, size_t k, int hole, double n, double p, double *R, double *dRn, double *dRp){
    if(!(trap_dyn_on(d) && d->tr_rp[k]<d->tr_rp[k+1])){ recombKnp(d,k,n,p,R,dRn,dRp); return; }
    recomb(MK(d,k),niK(d,k),tauf(d,k),n,p,R,dRn,dRp);
    double U[9],rh[3]; trap_dyn(d,k,n,p,U,rh);
    const double *u=U+(hole?3:0);
    *R+=u[0]; *dRn+=u[1]; *dRp+=u[2];
}
/* the trapped charge (m^-3) of node k at n, p, with d rho / d psi at fixed
   quasi-Fermi potentials (VT: thermal voltage) */
static inline void trap_rho_psi(const Dev *d, size_t k, double n, double p, double VT, double *rho, double *drho){
    if(trap_dyn_on(d)){ double U[9],rh[3]; trap_dyn(d,k,n,p,U,rh); *rho=rh[0]; *drho=(rh[1]*n-rh[2]*p)/VT; return; }
    double r,a,b; trap_eval(d,k,n,p,&r,&a,&b,rho,drho);
}
/* the trapped charge of node k in its present state (a transient with trap
   dynamics: the occupancy of the newest held level) */
static double trap_rho_now(const Dev *d, size_t k){
    if(trap_dyn_on(d)){
        double s=0.;
        for(int q=d->tr_rp[k];q<d->tr_rp[k+1];q++){
            const TrapSp *t=&d->tsp[d->tr_s[q]]; if(!t->type) continue;
            double f=d->trf[0][q]; s += t->type<0 ? -d->tr_N[q]*f : d->tr_N[q]*(1.-f);
        }
        return s;
    }
    double r,a,b,rho,drho; trap_eval(d,k,d->n[k],d->p[k],&r,&a,&b,&rho,&drho); return rho;
}
/* the net recombination of node k for display: with trap dynamics the mean
   of the electron and hole rates */
static inline double recomb_show(const Dev *d, size_t k){
    double R,a,b; recombK(d,k,&R,&a,&b);
    if(trap_dyn_on(d) && d->tr_rp[k]<d->tr_rp[k+1]){
        double Rn,Rp; recombKc(d,k,0,d->n[k],d->p[k],&Rn,&a,&b); recombKc(d,k,1,d->n[k],d->p[k],&Rp,&a,&b);
        R=0.5*(Rn+Rp);
    }
    return R;
}
static double bgn_half(const Mat *m, double N){       /* dEg/(2 VT) */
    if(!(m->bgn_E>0.) || N<1.) return 0.;
    double L=log(N/m->bgn_N);
    return 0.5*m->bgn_E*(L+sqrt(L*L+m->bgn_C))/m->VT;
}

/* ----------------------------------------------------------- allocation */
#define NODE_D(d) { &d->Nd,&d->Na,&d->Nf,&d->eps,&d->bgn,&d->qcn,&d->qcp,&d->qd,&d->fdn,&d->fdp,&d->tk,&d->tg, \
    &d->phi,&d->phi_n,&d->phi_p,&d->n,&d->p, \
    &d->Jx,&d->Jy,&d->Jz,&d->mu_n,&d->mu_p,&d->R_tot,&d->gii,&d->gopt, \
    &d->A.c,&d->A.xm,&d->A.xp,&d->A.ym,&d->A.yp,&d->A.zm,&d->A.zp,&d->ilu, \
    &d->wk[0],&d->wk[1],&d->wk[2],&d->wk[3],&d->wk[4],&d->wk[5],&d->wk[6], \
    &d->h1[0],&d->h1[1],&d->h1[2],&d->h2[0],&d->h2[1],&d->h2[2], \
    &d->e2[0],&d->e2[1],&d->e2[2],&d->hv[0],&d->hv[1],&d->hv[2], \
    &d->sc,&d->rhs,&d->sol,&d->dsc,&d->xsave }
#define N_NODE_D 57

static void mg_free(Dev *d);
static int  mg_alloc(Dev *d);
static void tun_free(Dev *d){
    free(d->tp_k); free(d->tp_A); free(d->tp_c); free(d->tp_dir); free(d->tp_nl); free(d->tp_m);
    free(d->tp_t); free(d->tp_G); free(d->tp_c0); free(d->tp_cn);
    free(d->col_k); free(d->col_l); free(d->col_h); free(d->col_K);
    d->tp_k=NULL; d->tp_A=d->tp_t=d->tp_G=NULL; d->tp_c=d->tp_dir=d->tp_nl=d->tp_m=d->tp_c0=d->tp_cn=NULL;
    d->col_k=NULL; d->col_l=d->col_h=d->col_K=NULL;
    d->n_tp=d->cap_tp=d->n_col=d->cap_col=0;
}

static void traps_free(Dev *d, int entries){
    free(d->tr_rp); free(d->tr_s); free(d->tr_N); free(d->tr_cn); free(d->tr_cp);
    d->tr_rp=NULL; d->tr_s=NULL; d->tr_N=d->tr_cn=d->tr_cp=NULL; d->n_tr=0;
    if(entries){
        free(d->trq_k); free(d->trq_s); free(d->trq_N);
        d->trq_k=d->trq_s=NULL; d->trq_N=NULL; d->n_trq=d->cap_trq=0; d->n_tsp=0;
    }
}
static void te_free(Dev *d){
    free(d->te_k); free(d->te_A); free(d->te_c); free(d->te_c0); free(d->te_cn);
    free(d->te_K); free(d->te_G); free(d->te_dphi);
    free(d->tc_k); free(d->tc_s); free(d->tc_K); free(d->tc_G); free(d->tc_I); free(d->tc_first);
    free(d->imgn); free(d->imgp); free(d->te_vw); free(d->te_ax); d->te_vw=NULL; d->te_ax=NULL;
    d->te_k=NULL; d->te_A=NULL; d->te_c=d->te_c0=d->te_cn=NULL; d->te_K=d->te_G=d->te_dphi=NULL;
    d->tc_k=NULL; d->tc_s=d->tc_K=d->tc_G=d->tc_I=NULL; d->tc_first=NULL;
    d->imgn=d->imgp=NULL; d->img_N=0;
    d->n_te=d->cap_te=d->n_tc=d->cap_tc=0;
}

static void aa_free(Dev *d){
    for(int i=0;i<AA_MAX;i++){ free(d->aa_dF[i]); free(d->aa_dG[i]); d->aa_dF[i]=d->aa_dG[i]=NULL; }
    free(d->aa_f); free(d->aa_g); d->aa_f=d->aa_g=NULL; d->aa_m=0;
}
/* Anderson history for a 3N state; degrade the depth if memory is short. */
static int aa_alloc(Dev *d, size_t N, int want){
    aa_free(d);
    size_t L=3*N;
    d->aa_f=malloc(L*sizeof(double)); d->aa_g=malloc(L*sizeof(double));
    if(!d->aa_f||!d->aa_g){ aa_free(d); return 0; }
    for(int m=want; m>=2; m=(m>4? m-4 : m-2)){
        int ok=1;
        for(int i=0;i<m;i++){
            d->aa_dF[i]=malloc(L*sizeof(float)); d->aa_dG[i]=malloc(L*sizeof(float));
            if(!d->aa_dF[i]||!d->aa_dG[i]){ ok=0; break; }
        }
        if(ok){ d->aa_m=m; return 1; }
        for(int i=0;i<AA_MAX;i++){ free(d->aa_dF[i]); free(d->aa_dG[i]); d->aa_dF[i]=d->aa_dG[i]=NULL; }
    }
    d->aa_m=0; return 1;            /* plain Gummel still works */
}

static void gfree(Dev *d){
    free(d->grp); free(d->gcol); free(d->grev); free(d->gue); free(d->gh); free(d->ga);
    free(d->gvol); free(d->gpos); free(d->gval); free(d->gmu[0]); free(d->gmu[1]);
    free(d->glsq); free(d->ggrad); free(d->gwall);
    d->grp=d->gcol=d->grev=d->gue=NULL; d->gh=d->ga=d->gvol=d->gpos=d->gval=NULL;
    d->gmu[0]=d->gmu[1]=NULL; d->glsq=d->ggrad=d->gwall=NULL;
    for(int c=0;c<NC_MAX;c++){ free(d->cnodes[c]); free(d->careas[c]); d->cnodes[c]=NULL; d->careas[c]=NULL; d->cnn[c]=0; }
    d->unstr=0; d->nE=d->nUE=0;
}

static void coul_free(Dev *d);
static void nw_free(void);
static void tr_free(Dev *d){
    for(int a=0;a<3;a++) for(int b=0;b<5;b++){ free(d->tr_x[a][b]); d->tr_x[a][b]=NULL; }
    for(int a=0;a<4;a++){ free(d->trf[a]); d->trf[a]=NULL; }
    d->trf_n=0; d->tr_on=0; d->tr_nh=0;
}
static void free_dev(Dev *d){
    tr_free(d); nw_free(); d->nw_fails=d->nw_skip=0;
    mg_free(d);
    aa_free(d);
    gfree(d);
    double **pp[N_NODE_D]=NODE_D(d);
    for(int q=0;q<N_NODE_D;q++){ free(*pp[q]); *pp[q]=NULL; }
    free(d->xs); free(d->ys); free(d->zs); free(d->Lx); free(d->Ly); free(d->Lz);
    free(d->mat_idx); free(d->kind); free(d->con_mask); free(d->gate_mask);
    free(d->rob_k); free(d->rob_A); free(d->rob_c);
    tun_free(d);
    te_free(d);
    traps_free(d,1);
    coul_free(d);
    free(d->ion); d->ion=NULL;
    free(d->fdd); d->fdd=NULL;
    for(int q=0;q<6;q++){ free(d->fmu[q]); d->fmu[q]=NULL; }
    free(d->stn); free(d->stp); free(d->smu); d->stn=d->stp=NULL; d->smu=NULL;
    d->xs=d->ys=d->zs=d->Lx=d->Ly=d->Lz=NULL;
    d->mat_idx=d->con_mask=d->gate_mask=NULL; d->kind=NULL;
    d->rob_k=NULL; d->rob_A=NULL; d->rob_c=NULL; d->n_rob=0;
    d->allocated=0; d->have_solution=0;
}

static int alloc_dev(Dev *d, int Nx, int Ny, int Nz){
    free_dev(d);
    if(Nx<2||Ny<2||Nz<2) return 0;
    size_t N=(size_t)Nx*(size_t)Ny*(size_t)Nz;
    if(N>2000000000ULL) return 0;
    int ok=1;
    double **pp[N_NODE_D]=NODE_D(d);
    for(int q=0;q<N_NODE_D;q++){ *pp[q]=calloc(N,sizeof(double)); if(!*pp[q]) ok=0; }
    d->xs=calloc(Nx,sizeof(double)); d->Lx=calloc(Nx,sizeof(double));
    d->ys=calloc(Ny,sizeof(double)); d->Ly=calloc(Ny,sizeof(double));
    d->zs=calloc(Nz,sizeof(double)); d->Lz=calloc(Nz,sizeof(double));
    d->mat_idx=calloc(N,sizeof(int)); d->con_mask=calloc(N,sizeof(int));
    d->gate_mask=calloc(N,sizeof(int)); d->kind=calloc(N,1);
    for(int q=0;q<6;q++){ d->fmu[q]=calloc(N,sizeof(mu_t)); if(!d->fmu[q]) ok=0; }
    if(!d->xs||!d->ys||!d->zs||!d->Lx||!d->Ly||!d->Lz||!d->mat_idx||!d->con_mask
       ||!d->gate_mask||!d->kind) ok=0;
    if(!ok){ free_dev(d); return 0; }
    d->Nx=Nx; d->Ny=Ny; d->Nz=Nz; d->allocated=1; d->have_solution=0; d->dirty=1;
    for(size_t k=0;k<N;k++) d->qd[k]=1.;     /* no interface nearby */
    if(!mg_alloc(d)){ free_dev(d); return 0; }
    /* Anderson depth: AA_MAX unless physical RAM is short (the history is an
       accelerator only: 24 B/node per level) */
    int want=AA_MAX;
    { double ram=phys_ram_bytes();
      if(ram>0.){
          double base=(double)N*(N_NODE_D*8.+6.*sizeof(mu_t)+13.+16.+48.);
          int fit=(int)floor((0.75*ram-base)/((double)N*24.));
          if(fit<want) want=fit;
      } }
    if(!aa_alloc(d,N,want)){ free_dev(d); return 0; }
    return 1;
}

static inline size_t NN(const Dev *d){ return (size_t)d->Nx*(size_t)d->Ny*(size_t)d->Nz; }

static int gmg_alloc(Dev *d);
static void g_lsq_setup(Dev *d);
/* Unstructured device: N nodes, E directed edges (symmetric CSR: rp, cj),
   per directed edge the length h (m) and the dual face area ar (m^2), per
   node the control volume (m^3) and position pos (3N, m).  Nx = N, Ny = Nz
   = 1, so every node-wise loop of the tensor code still applies. */
static int alloc_dev_graph(Dev *d, int N, int E, const int *rp, const int *cj, const double *h,
                           const double *ar, const double *vol, const double *pos){
    free_dev(d);
    if(N<2||E<1||rp[0]!=0||rp[N]!=E) return 0;
    int ok=1;
    double **pp[N_NODE_D]=NODE_D(d);
    for(int q=0;q<N_NODE_D;q++){ *pp[q]=calloc((size_t)N,sizeof(double)); if(!*pp[q]) ok=0; }
    d->xs=calloc((size_t)N,sizeof(double)); d->Lx=calloc((size_t)N,sizeof(double));
    d->ys=calloc(1,sizeof(double)); d->Ly=calloc(1,sizeof(double));
    d->zs=calloc(1,sizeof(double)); d->Lz=calloc(1,sizeof(double));
    d->mat_idx=calloc((size_t)N,sizeof(int)); d->con_mask=calloc((size_t)N,sizeof(int));
    d->gate_mask=calloc((size_t)N,sizeof(int)); d->kind=calloc((size_t)N,1);
    for(int q=0;q<6;q++){ d->fmu[q]=calloc(1,sizeof(mu_t)); if(!d->fmu[q]) ok=0; }
    d->grp=malloc((size_t)(N+1)*sizeof(int)); d->gcol=malloc((size_t)E*sizeof(int));
    d->grev=malloc((size_t)E*sizeof(int)); d->gue=malloc((size_t)E*sizeof(int));
    d->gh=malloc((size_t)E*8); d->ga=malloc((size_t)E*8); d->gval=calloc((size_t)E,8);
    d->gvol=malloc((size_t)N*8); d->gpos=malloc((size_t)3*N*8);
    d->glsq=calloc((size_t)6*N,8); d->ggrad=calloc((size_t)3*N,8); d->gwall=malloc((size_t)6*N*8);
    if(!d->xs||!d->ys||!d->zs||!d->Lx||!d->Ly||!d->Lz||!d->mat_idx||!d->con_mask||!d->gate_mask||!d->kind
       ||!d->grp||!d->gcol||!d->grev||!d->gue||!d->gh||!d->ga||!d->gval||!d->gvol||!d->gpos
       ||!d->glsq||!d->ggrad||!d->gwall) ok=0;
    if(!ok){ free_dev(d); return 0; }
    memcpy(d->grp,rp,(size_t)(N+1)*sizeof(int)); memcpy(d->gcol,cj,(size_t)E*sizeof(int));
    memcpy(d->gh,h,(size_t)E*8); memcpy(d->ga,ar,(size_t)E*8);
    memcpy(d->gvol,vol,(size_t)N*8); memcpy(d->gpos,pos,(size_t)3*N*8);
    for(int k=0;k<N;k++){
        if(rp[k+1]<rp[k] || !(vol[k]>0.)) ok=0;
        for(int e=rp[k];e<rp[k+1] && ok;e++){
            if(cj[e]<0||cj[e]>=N||cj[e]==k||!(h[e]>0.)||!(ar[e]>=0.)) ok=0;
        }
    }
    /* reverse edges and undirected ids */
    int nue=0;
    for(int k=0;k<N && ok;k++) for(int e=rp[k];e<rp[k+1];e++){
        int j=cj[e], r=-1;
        for(int t=rp[j];t<rp[j+1];t++) if(cj[t]==k){ r=t; break; }
        if(r<0){ ok=0; break; }
        d->grev[e]=r;
        if(k<j) d->gue[e]=nue++;
    }
    if(ok) for(int k=0;k<N;k++) for(int e=rp[k];e<rp[k+1];e++) if(cj[e]<k) d->gue[e]=d->gue[d->grev[e]];
    if(!ok){ free_dev(d); return 0; }
    d->nE=E; d->nUE=nue;
    d->gmu[0]=calloc((size_t)(nue>0?nue:1),sizeof(mu_t)); d->gmu[1]=calloc((size_t)(nue>0?nue:1),sizeof(mu_t));
    if(!d->gmu[0]||!d->gmu[1]){ free_dev(d); return 0; }
    for(int k=0;k<N;k++){ d->xs[k]=pos[3*k]; d->Lx[k]=vol[k]; }
    d->ys[0]=d->zs[0]=0.; d->Ly[0]=d->Lz[0]=1.;
    d->Nx=N; d->Ny=1; d->Nz=1; d->unstr=1; d->allocated=1; d->have_solution=0; d->dirty=1;
    for(int k=0;k<N;k++){ d->qd[k]=1.; for(int q=0;q<6;q++) d->gwall[6*k+q]=1.; }
    if(!gmg_alloc(d)){ free_dev(d); return 0; }
    int want=AA_MAX;
    { double ram=phys_ram_bytes();
      if(ram>0.){
          double base=(double)N*(N_NODE_D*8.+13.+16.+48.+120.)+(double)E*40.;
          int fit=(int)floor((0.75*ram-base)/((double)N*24.));
          if(fit<want) want=fit;
      } }
    if(!aa_alloc(d,(size_t)N,want)){ free_dev(d); return 0; }
    return 1;
}

/* ------------------------------------------------------- device setup */
/* Iterate over the nodes of contact c: calls body with (i,j,l,k, boundary area).
   Face contacts use the v6 index convention; face 6 is a volume box. */
#define FOR_CON_NODES(d,cn,...) do{ \
    int _Nx=(d)->Nx,_Ny=(d)->Ny,_Nz=(d)->Nz; \
    int _ia=0,_ib=_Nx-1,_ja=0,_jb=_Ny-1,_la=0,_lb=_Nz-1; \
    switch((cn)->face){ \
    case 0: _ia=_ib=0;       _ja=(cn)->i0;_jb=(cn)->i1;_la=(cn)->j0;_lb=(cn)->j1; break; \
    case 1: _ia=_ib=_Nx-1;   _ja=(cn)->i0;_jb=(cn)->i1;_la=(cn)->j0;_lb=(cn)->j1; break; \
    case 2: _ja=_jb=0;       _ia=(cn)->i0;_ib=(cn)->i1;_la=(cn)->j0;_lb=(cn)->j1; break; \
    case 3: _ja=_jb=_Ny-1;   _ia=(cn)->i0;_ib=(cn)->i1;_la=(cn)->j0;_lb=(cn)->j1; break; \
    case 4: _la=_lb=0;       _ia=(cn)->i0;_ib=(cn)->i1;_ja=(cn)->j0;_jb=(cn)->j1; break; \
    case 5: _la=_lb=_Nz-1;   _ia=(cn)->i0;_ib=(cn)->i1;_ja=(cn)->j0;_jb=(cn)->j1; break; \
    default: _ia=(cn)->i0;_ib=(cn)->i1;_ja=(cn)->j0;_jb=(cn)->j1;_la=(cn)->k0;_lb=(cn)->k1; \
    } \
    if(_ia<0)_ia=0; if(_ja<0)_ja=0; if(_la<0)_la=0; \
    if(_ib>_Nx-1)_ib=_Nx-1; if(_jb>_Ny-1)_jb=_Ny-1; if(_lb>_Nz-1)_lb=_Nz-1; \
    for(int l=_la;l<=_lb;l++) for(int j=_ja;j<=_jb;j++) for(int i=_ia;i<=_ib;i++){ \
        size_t k=IDX(i,j,l,_Nx,_Ny); \
        double area = ((cn)->face<=1) ? (d)->Ly[j]*(d)->Lz[l] : \
                      ((cn)->face<=3) ? (d)->Lx[i]*(d)->Lz[l] : \
                      ((cn)->face<=5) ? (d)->Lx[i]*(d)->Ly[j] : 0.; \
        (void)area; __VA_ARGS__ \
    } }while(0)

/* MLDA (modified local-density approximation, Paasch & Uebensee 1982) for
   Boltzmann carriers: in front of a hard wall the density of a population
   with confinement mass m falls off as 1 - exp(-(z/lambda)^2),
   lambda = hbar/sqrt(2 m kT) (1.27 nm for Si electrons, m_l = 0.916).
   The factor is averaged over the node's cell, z in [a,b] from the wall;
   up to two populations (weights w, 1-w). */
static double mlda_pop(double a, double b, double lam){
    double u=a/lam, v=b/lam;
    if(v<0.05){                                   /* series: no cancellation */
        double d=v-u; if(d<1e-12) return u*u;
        return ((v*v*v-u*u*u)/3.-(pow(v,5)-pow(u,5))/10.+(pow(v,7)-pow(u,7))/42.)/d;
    }
    if(v-u<1e-9*v) return 1.-exp(-u*u);
    return 1.-0.5*sqrt(M_PI)*(erf(v)-erf(u))/(v-u);
}
static double mlda_factor(const Mat *m, double a, double b, int hole){
    double kT=KB*m->T, m1=hole?m->mq_h1:m->mq_e1, m2=hole?m->mq_h2:m->mq_e2, w=hole?m->wq_h1:m->wq_e1;
    if(!(m1>0.)) return 1.;
    if(a<0.) a=0.; if(b<a) b=a;
    double f=w*mlda_pop(a,b,HBAR/sqrt(2.*m1*M0*kT));
    if(w<1. && m2>0.) f+=(1.-w)*mlda_pop(a,b,HBAR/sqrt(2.*m2*M0*kT));
    return f;
}

/* Interfaces on the tensor mesh.  Along each axis every semiconductor node
   finds the nearest wall on either side within its contiguous run of
   semiconductor nodes: a semiconductor-insulator node pair (wall at the
   midpoint - the box-method interface) or a Robin gate on the domain face
   (wall at the node).  qd = distance to the nearest wall (Lombardi); with
   MLDA on, qcn/qcp = sum over the walls of ln(cell-averaged factor), i.e.
   the product of the single-wall factors (exact for a rectangular corner
   with Boltzmann statistics). */
#define WALL_REACH 40e-9                          /* factor = 1 beyond this */
static void walls_tensor(Dev *d, int qc){
    const int Nx=d->Nx,Ny=d->Ny,Nz=d->Nz; size_t N=NN(d);
    for(size_t k=0;k<N;k++){ d->qd[k]=1.; d->qcn[k]=d->stn?d->stn[k]:0.; d->qcp[k]=d->stp?d->stp[k]:0.; }
    for(int ax=0;ax<3;ax++){
        int n = ax==0?Nx:(ax==1?Ny:Nz);
        const double *c = ax==0?d->xs:(ax==1?d->ys:d->zs);
        size_t st = ax==0?1:(ax==1?(size_t)Nx:(size_t)Nx*Ny);
        int n1 = ax==0?Ny:Nx, n2 = ax==2?Ny:Nz;       /* the two other axes */
        #pragma omp parallel for collapse(2) schedule(static) if(N>PAR_MIN)
        for(int b=0;b<n2;b++) for(int a=0;a<n1;a++){
            size_t k0 = ax==0 ? IDX(0,a,b,Nx,Ny) : (ax==1 ? IDX(a,0,b,Nx,Ny) : IDX(a,b,0,Nx,Ny));
            for(int side=0;side<2;side++){            /* 0: wall on the low side, 1: high side */
                double w=0.; int have=0;
                for(int t=0;t<n;t++){
                    int q = side? n-1-t : t;
                    size_t k=k0+(size_t)q*st;
                    if(d->kind[k]!=K_SEMI){ have=0; continue; }
                    int qp = side? q+1 : q-1;         /* the neighbour we came from */
                    if(qp<0||qp>=n){
                        int g=d->gate_mask[k]; have=0;
                        if(g){ int f=d->cons[g-1].face; if(f/2==ax && (f%2)==side){ w=c[q]; have=1; } }
                    } else {
                        size_t kp=k0+(size_t)qp*st;
                        if(d->kind[kp]==K_INS){ w=0.5*(c[q]+c[qp]); have=1; }
                        else if(d->kind[kp]!=K_SEMI) have=0;
                    }
                    if(!have) continue;
                    double lo = q>0 ? 0.5*(c[q-1]+c[q]) : c[q];
                    double hi = q<n-1 ? 0.5*(c[q]+c[q+1]) : c[q];
                    double za = side? w-hi : lo-w, zb = side? w-lo : hi-w, zn=fabs(c[q]-w);
                    if(za<0.) za=0.;
                    if(zn<d->qd[k]) d->qd[k]=zn;
                    if(qc && za<WALL_REACH){
                        const Mat *m=MK(d,k);
                        d->qcn[k]+=log(fmax(mlda_factor(m,za,zb,0),1e-30));
                        d->qcp[k]+=log(fmax(mlda_factor(m,za,zb,1),1e-30));
                    }
                }
            }
        }
    }
    for(size_t k=0;k<N;k++){                      /* keep the exponents sane */
        if(d->qcn[k]<-60.) d->qcn[k]=-60.;
        if(d->qcp[k]<-60.) d->qcp[k]=-60.;
    }
}

/* Gate tunnelling paths on the tensor mesh.  From every semiconductor node
   (not a contact) with an insulator neighbour, march straight through the
   insulator; the path counts if it ends on the metal of a gate (bc 2
   Dirichlet node) - a semiconductor, another contact, the domain edge,
   more than TUN_LMAX of insulator or more than TUN_MAXL layers discard it.
   Layers: the semiconductor half cell (node -> interface midpoint), then
   one layer per run of equal insulator material, the last ending on the
   metal node (the electrostatic metal surface of the box method).  A Robin
   gate adds one path per gate node with the contact's stack.  Each path
   also gets its supply column: the semiconductor nodes inward from the
   interface over TUN_COL (stops at contacts and non-semiconductors). */
#define TUN_LMAX 30e-9
#define TUN_COL  5e-9
static int tun_col_push(Dev *d, size_t k, double l, double h){
    if(d->n_col>=d->cap_col){
        int cap = d->cap_col ? 2*d->cap_col : 8192;
        size_t *nk=realloc(d->col_k,cap*sizeof(size_t)); if(!nk) return 0; d->col_k=nk;
        double *nl=realloc(d->col_l,cap*sizeof(double)); if(!nl) return 0; d->col_l=nl;
        double *nh=realloc(d->col_h,cap*sizeof(double)); if(!nh) return 0; d->col_h=nh;
        double *nK=realloc(d->col_K,(size_t)cap*2*sizeof(double)); if(!nK) return 0; d->col_K=nK;
        d->cap_col=cap;
    }
    int q=d->n_col++;
    d->col_k[q]=k; d->col_l[q]=l; d->col_h[q]=h; d->col_K[2*q]=d->col_K[2*q+1]=0.;
    return 1;
}
static int tun_push(Dev *d, size_t k, double A, int c, int dir, int nl, const int *m, const double *t){
    if(d->n_tp>=d->cap_tp){
        int cap = d->cap_tp ? 2*d->cap_tp : 1024;
        size_t *nk=realloc(d->tp_k,cap*sizeof(size_t)); if(!nk) return 0; d->tp_k=nk;
        double *nA=realloc(d->tp_A,cap*sizeof(double)); if(!nA) return 0; d->tp_A=nA;
        int *nc=realloc(d->tp_c,cap*sizeof(int)); if(!nc) return 0; d->tp_c=nc;
        int *nd=realloc(d->tp_dir,cap*sizeof(int)); if(!nd) return 0; d->tp_dir=nd;
        int *nn=realloc(d->tp_nl,cap*sizeof(int)); if(!nn) return 0; d->tp_nl=nn;
        int *nm=realloc(d->tp_m,(size_t)cap*TUN_MAXL*sizeof(int)); if(!nm) return 0; d->tp_m=nm;
        double *nt=realloc(d->tp_t,(size_t)cap*TUN_MAXL*sizeof(double)); if(!nt) return 0; d->tp_t=nt;
        double *nG=realloc(d->tp_G,(size_t)cap*2*sizeof(double)); if(!nG) return 0; d->tp_G=nG;
        int *n0=realloc(d->tp_c0,cap*sizeof(int)); if(!n0) return 0; d->tp_c0=n0;
        int *n1=realloc(d->tp_cn,cap*sizeof(int)); if(!n1) return 0; d->tp_cn=n1;
        d->cap_tp=cap;
    }
    int p=d->n_tp;
    d->tp_k[p]=k; d->tp_A[p]=A; d->tp_c[p]=c; d->tp_dir[p]=dir; d->tp_nl[p]=nl;
    for(int i=0;i<TUN_MAXL;i++){ d->tp_m[p*TUN_MAXL+i]= i<nl?m[i]:0; d->tp_t[p*TUN_MAXL+i]= i<nl?t[i]:0.; }
    d->tp_G[2*p]=d->tp_G[2*p+1]=0.;
    /* supply column, inward (direction dir^1) */
    d->tp_c0[p]=d->n_col; int cnt=0;
    if(dir>=0){ int i,j,l; unidx(d,k,&i,&j,&l); size_t cur=k; double depth=0.; int in=dir^1, ax=dir/2;
      for(;;){
          int ii,jj,ll; unidx(d,cur,&ii,&jj,&ll);
          double L = ax==0? d->Lx[ii] : (ax==1? d->Ly[jj] : d->Lz[ll]);
          size_t kn; double h,ar; int more=nbr(d,ii,jj,ll,in,&kn,&h,&ar);
          if(!more || d->kind[kn]!=K_SEMI || d->con_mask[kn]) more=0;
          if(!tun_col_push(d,cur,L,more?h:0.)) return 0;
          cnt++; depth+=L;
          if(!more || depth>=TUN_COL) break;
          cur=kn;
      }
      (void)i; (void)j; (void)l; }
    d->tp_cn[p]=cnt;
    d->n_tp++;
    d->cons[c].ntp++;
    return 1;
}
static void tun_build(Dev *d){
    d->n_tp=0; d->n_col=0;
    for(int c=0;c<d->n_cons;c++) d->cons[c].ntp=0;
    if(!(d->models&32)) return;
    const int Nx=d->Nx,Ny=d->Ny,Nz=d->Nz;
    for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++) for(int i=0;i<Nx;i++){
        size_t k=IDX(i,j,l,Nx,Ny);
        if(d->kind[k]!=K_SEMI || d->con_mask[k]) continue;
        for(int dir=0;dir<6;dir++){
            size_t kb; double h,ar;
            if(!nbr(d,i,j,l,dir,&kb,&h,&ar) || d->kind[kb]!=K_INS || d->con_mask[kb]) continue;
            int m[TUN_MAXL]; double t[TUN_MAXL]; int nl=1, ok=0;
            m[0]=d->mat_idx[k]; t[0]=0.5*h;                /* semiconductor half cell */
            double tins=0., hin=h; size_t cur=kb; int ci,cj,cl; unidx(d,cur,&ci,&cj,&cl);
            for(int guard=0;guard<100000;guard++){
                size_t kn; double h2,ar2;
                if(!nbr(d,ci,cj,cl,dir,&kn,&h2,&ar2)) break;              /* domain edge */
                int mi=d->mat_idx[cur];
                int end = d->kind[kn]==K_METAL && d->con_mask[kn] && d->cons[d->con_mask[kn]-1].bc==2;
                double seg = 0.5*hin + (end ? h2 : 0.5*h2);  /* midpoint..midpoint (or ..metal) */
                if(nl>1 && m[nl-1]==mi) t[nl-1]+=seg;
                else { if(nl>=TUN_MAXL) break; m[nl]=mi; t[nl]=seg; nl++; }
                tins+=seg; if(tins>TUN_LMAX) break;
                if(end){ ok=d->con_mask[kn]; break; }
                if(d->kind[kn]!=K_INS || d->con_mask[kn]) break;
                cur=kn; hin=h2; unidx(d,cur,&ci,&cj,&cl);
            }
            if(ok && !tun_push(d,k,ar,ok-1,dir,nl,m,t)) return;
        }
    }
    for(int r=0;r<d->n_rob;r++){
        int c=d->rob_c[r]; const Con *cn=&d->cons[c];
        if(cn->snl<1) continue;
        if(!tun_push(d,d->rob_k[r],d->rob_A[r],c,cn->face,cn->snl,cn->smat,cn->st)) return;
    }
    if(d->verbose) fprintf(stderr,"semisim: %d tunnelling paths, %d column nodes\n",d->n_tp,d->n_col);
}

/* ---------------------------------------------- unstructured counterparts */
/* MLDA walls and interface distances supplied by the host: gwall holds per
   node two walls (distance of the node, range a..b of its cell; 1 = none) */
static void walls_graph(Dev *d, int qc){
    size_t N=NN(d);
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++){
        d->qd[k]=1.; d->qcn[k]=d->stn?d->stn[k]:0.; d->qcp[k]=d->stp?d->stp[k]:0.;
        if(d->kind[k]!=K_SEMI) continue;
        const Mat *m=MK(d,k);
        for(int w=0;w<2;w++){
            const double *g=d->gwall+6*k+3*w;
            if(!(g[0]<0.5)) continue;
            if(g[0]<d->qd[k]) d->qd[k]=g[0];
            if(qc && g[1]<WALL_REACH){
                d->qcn[k]+=log(fmax(mlda_factor(m,g[1],g[2],0),1e-30));
                d->qcp[k]+=log(fmax(mlda_factor(m,g[1],g[2],1),1e-30));
            }
        }
        if(d->qcn[k]<-60.) d->qcn[k]=-60.;
        if(d->qcp[k]<-60.) d->qcp[k]=-60.;
    }
}
static inline double g_proj(const Dev *d, size_t a, size_t b, const double *u){
    return (d->gpos[3*b]-d->gpos[3*a])*u[0]+(d->gpos[3*b+1]-d->gpos[3*a+1])*u[1]+(d->gpos[3*b+2]-d->gpos[3*a+2])*u[2];
}
/* the neighbour of cur best aligned with the unit vector u (cosine > cmin), not prev */
static long g_step(const Dev *d, size_t cur, long prev, const double *u, double cmin){
    long best=-1; double bc=cmin;
    for(int e=d->grp[cur];e<d->grp[cur+1];e++){
        size_t b=d->gcol[e]; if((long)b==prev) continue;
        double c=g_proj(d,cur,b,u)/d->gh[e];
        if(c>bc){ bc=c; best=(long)b; }
    }
    return best;
}
/* path + supply column on the graph: u = unit vector towards the gate, hw =
   distance node -> interface along u (0 for a face gate) */
static int tun_push_g(Dev *d, size_t k, double A, int c, const double *u, double hw,
                      int nl, const int *m, const double *t){
    if(!tun_push(d,k,A,c,-1,nl,m,t)) return 0;
    int p=d->n_tp-1;
    double v[3]={-u[0],-u[1],-u[2]};
    d->n_col=d->tp_c0[p];                      /* replace the (empty) tensor column */
    size_t cur=k; long prev=-1; double depth=0., hprev=2.*hw; int cnt=0;
    for(int guard=0;guard<10000;guard++){
        long nb=g_step(d,cur,prev,v,0.8);
        if(nb>=0 && (d->kind[nb]!=K_SEMI || d->con_mask[nb])) nb=-1;
        double h = nb>=0 ? g_proj(d,cur,(size_t)nb,v) : 0.;
        if(nb>=0 && !(h>0.)) nb=-1;
        double L = 0.5*hprev + (nb>=0 ? 0.5*h : 0.5*hprev);
        if(!(L>0.)) L=cbrt(d->gvol[cur]);
        if(!tun_col_push(d,cur,L,nb>=0?h:0.)) return 0;
        cnt++; depth+=L;
        if(nb<0 || depth>=TUN_COL) break;
        prev=(long)cur; cur=(size_t)nb; hprev=h;
    }
    d->tp_cn[p]=cnt;
    return 1;
}
static void tun_build_graph(Dev *d){
    d->n_tp=0; d->n_col=0;
    for(int c=0;c<d->n_cons;c++) d->cons[c].ntp=0;
    if(!(d->models&32)) return;
    size_t N=NN(d);
    for(size_t k=0;k<N;k++){
        if(d->kind[k]!=K_SEMI || d->con_mask[k]) continue;
        for(int e0=d->grp[k];e0<d->grp[k+1];e0++){
            size_t kb=d->gcol[e0];
            if(d->kind[kb]!=K_INS || d->con_mask[kb]) continue;
            double h=d->gh[e0], u[3];
            for(int q=0;q<3;q++) u[q]=(d->gpos[3*kb+q]-d->gpos[3*k+q])/h;
            int m[TUN_MAXL]; double t[TUN_MAXL]; int nl=1, ok=0;
            m[0]=d->mat_idx[k]; t[0]=0.5*h;
            double s0=0.5*h, scur=g_proj(d,k,kb,u), tins=0.;
            size_t cur=kb; long prev=(long)k;
            for(int guard=0;guard<100000;guard++){
                long nb=g_step(d,cur,prev,u,0.8);
                if(nb<0) break;
                double snb=g_proj(d,k,(size_t)nb,u);
                int end = d->kind[nb]==K_METAL && d->con_mask[nb] && d->cons[d->con_mask[nb]-1].bc==2;
                double s1 = end ? snb : 0.5*(scur+snb), seg=s1-s0;
                if(!(seg>0.)) break;
                int mi=d->mat_idx[cur];
                if(nl>1 && m[nl-1]==mi) t[nl-1]+=seg;
                else { if(nl>=TUN_MAXL) break; m[nl]=mi; t[nl]=seg; nl++; }
                tins+=seg; if(tins>TUN_LMAX) break;
                if(end){ ok=d->con_mask[nb]; break; }
                if(d->kind[nb]!=K_INS || d->con_mask[nb]) break;
                s0=s1; scur=snb; prev=(long)cur; cur=(size_t)nb;
            }
            if(ok && !tun_push_g(d,k,d->ga[e0],ok-1,u,0.5*h,nl,m,t)) return;
        }
    }
    for(int r=0;r<d->n_rob;r++){
        int c=d->rob_c[r]; const Con *cn=&d->cons[c];
        if(cn->snl<1) continue;
        double u[3]={0,0,0}; int f=cn->face; u[f/2] = (f&1) ? 1. : -1.;   /* outward normal of the face */
        if(!tun_push_g(d,d->rob_k[r],d->rob_A[r],c,u,0.,cn->snl,cn->smat,cn->st)) return;
    }
    if(d->verbose) fprintf(stderr,"semisim: %d tunnelling paths, %d column nodes (graph)\n",d->n_tp,d->n_col);
}

/* Metal (thermionic-emission) contacts.  Every semiconductor node of such a
   contact gets an entry with its boundary area and a column of nodes inward
   along the contact normal, up to TE_COL deep (semiconductor, not another
   contact): the interface node first (s = 0), then s = distance from the
   interface.  The column carries the barrier-tunnelling generation (the
   turning points of the electrons/holes tunnelling through the depletion
   barrier) and gives the interface field for image-force lowering. */
#define TE_COL 60e-9
static int tc_push(Dev *d, size_t k, double s){
    if(d->n_tc>=d->cap_tc){
        int cap = d->cap_tc ? 2*d->cap_tc : 4096;
        size_t *nk=realloc(d->tc_k,(size_t)cap*sizeof(size_t)); if(!nk) return 0; d->tc_k=nk;
        double *ns=realloc(d->tc_s,(size_t)cap*sizeof(double)); if(!ns) return 0; d->tc_s=ns;
        double *nK=realloc(d->tc_K,(size_t)cap*2*sizeof(double)); if(!nK) return 0; d->tc_K=nK;
        double *nG=realloc(d->tc_G,(size_t)cap*2*sizeof(double)); if(!nG) return 0; d->tc_G=nG;
        double *nI=realloc(d->tc_I,(size_t)cap*2*sizeof(double)); if(!nI) return 0; d->tc_I=nI;
        char *nF=realloc(d->tc_first,(size_t)cap); if(!nF) return 0; d->tc_first=nF;
        d->cap_tc=cap;
    }
    int q=d->n_tc++;
    d->tc_k[q]=k; d->tc_s[q]=s; d->tc_K[2*q]=d->tc_K[2*q+1]=d->tc_G[2*q]=d->tc_G[2*q+1]=0.;
    d->tc_I[2*q]=d->tc_I[2*q+1]=0.; d->tc_first[q]=0;
    return 1;
}
static int te_push(Dev *d, size_t k, double A, int c){
    if(d->n_te>=d->cap_te){
        int cap = d->cap_te ? 2*d->cap_te : 1024;
        size_t *nk=realloc(d->te_k,(size_t)cap*sizeof(size_t)); if(!nk) return 0; d->te_k=nk;
        double *nA=realloc(d->te_A,(size_t)cap*sizeof(double)); if(!nA) return 0; d->te_A=nA;
        int *nc=realloc(d->te_c,(size_t)cap*sizeof(int)); if(!nc) return 0; d->te_c=nc;
        int *n0=realloc(d->te_c0,(size_t)cap*sizeof(int)); if(!n0) return 0; d->te_c0=n0;
        int *n1=realloc(d->te_cn,(size_t)cap*sizeof(int)); if(!n1) return 0; d->te_cn=n1;
        double *nK=realloc(d->te_K,(size_t)cap*2*sizeof(double)); if(!nK) return 0; d->te_K=nK;
        double *nG=realloc(d->te_G,(size_t)cap*2*sizeof(double)); if(!nG) return 0; d->te_G=nG;
        double *nD=realloc(d->te_dphi,(size_t)cap*2*sizeof(double)); if(!nD) return 0; d->te_dphi=nD;
        d->cap_te=cap;
    }
    int t=d->n_te;
    d->te_k[t]=k; d->te_A[t]=A; d->te_c[t]=c; d->te_c0[t]=d->n_tc; d->te_cn[t]=0;
    d->te_K[2*t]=d->te_K[2*t+1]=d->te_G[2*t]=d->te_G[2*t+1]=0.; d->te_dphi[2*t]=d->te_dphi[2*t+1]=0.;
    if(!tc_push(d,k,0.)) return 0;
    int cnt=1; double s=0.;
    if(!d->unstr){
        int dir=d->cons[c].face^1;                   /* inward normal of the face */
        size_t cur=k;
        for(int guard=0;guard<100000;guard++){
            int i,j,l; unidx(d,cur,&i,&j,&l); size_t kn; double h,ar;
            if(!nbr(d,i,j,l,dir,&kn,&h,&ar) || d->kind[kn]!=K_SEMI || d->con_mask[kn]) break;
            s+=h; if(!tc_push(d,kn,s)) return 0; cnt++;
            if(s>=TE_COL) break;
            cur=kn;
        }
    } else {
        double v[3]={0,0,0}; int f=d->cons[c].face; v[f/2] = (f&1) ? -1. : 1.;   /* inward normal */
        size_t cur=k; long prev=-1;
        for(int guard=0;guard<100000;guard++){
            long nb=g_step(d,cur,prev,v,0.8);
            if(nb<0 || d->kind[nb]!=K_SEMI || d->con_mask[nb]) break;
            double h=g_proj(d,cur,(size_t)nb,v); if(!(h>0.)) break;
            s+=h; if(!tc_push(d,(size_t)nb,s)) return 0; cnt++;
            if(s>=TE_COL) break;
            prev=(long)cur; cur=(size_t)nb;
        }
    }
    d->te_cn[t]=cnt; d->n_te++;
    return 1;
}

/* contact nodes: the host's node list (graph devices; shaped contacts on a
   tensor mesh) or the index ranges (tensor) */
#define FOR_CON_ANY(d,c,cn,...) do{ \
    if((d)->unstr || (d)->cnn[c]>0){ \
        for(int _q=0;_q<(d)->cnn[c];_q++){ size_t k=(size_t)(d)->cnodes[c][_q]; \
            double area=(d)->careas[c][_q]; (void)area; __VA_ARGS__ } \
    } else FOR_CON_NODES(d,cn,__VA_ARGS__); }while(0)

/* compile the added trap entries into per-node lists (CSR), summing the
   entries of one species on one node; capture coefficients from v_th =
   sqrt(3kT/m*) with the node material's (tunnelling) effective masses */
static int traps_build(Dev *d){
    traps_free(d,0);
    if(d->n_trq<=0) return 1;
    size_t N=NN(d);
    int *cnt=calloc(N+1,sizeof(int)); if(!cnt) return 0;
    for(int q=0;q<d->n_trq;q++){ size_t k=(size_t)d->trq_k[q]; if(k<N && d->kind[k]==K_SEMI) cnt[k+1]++; }
    for(size_t k=0;k<N;k++) cnt[k+1]+=cnt[k];
    int ne=cnt[N];
    d->tr_rp=cnt; d->tr_s=malloc((ne?ne:1)*sizeof(int)); d->tr_N=malloc((ne?ne:1)*sizeof(double));
    d->tr_cn=malloc((ne?ne:1)*sizeof(double)); d->tr_cp=malloc((ne?ne:1)*sizeof(double));
    if(!d->tr_s||!d->tr_N||!d->tr_cn||!d->tr_cp){ traps_free(d,0); return 0; }
    int *fill=malloc((N+1)*sizeof(int)); if(!fill){ traps_free(d,0); return 0; }
    memcpy(fill,cnt,(N+1)*sizeof(int));
    for(int q=0;q<d->n_trq;q++){
        size_t k=(size_t)d->trq_k[q]; if(k>=N || d->kind[k]!=K_SEMI) continue;
        int sid=d->trq_s[q], w=-1;
        for(int e=cnt[k];e<fill[k];e++) if(d->tr_s[e]==sid){ w=e; break; }
        if(w>=0){ d->tr_N[w]+=d->trq_N[q]; continue; }
        w=fill[k]++; d->tr_s[w]=sid; d->tr_N[w]=d->trq_N[q];
    }
    /* compact (merged duplicates leave holes at the end of a node's range) */
    int o=0;
    for(size_t k=0;k<N;k++){
        int a=cnt[k], b=fill[k]; cnt[k]=o;
        for(int e=a;e<b;e++){ d->tr_s[o]=d->tr_s[e]; d->tr_N[o]=d->tr_N[e]; o++; }
    }
    cnt[N]=o; d->n_tr=o; free(fill);
    for(size_t k=0;k<N;k++){
        if(cnt[k]==cnt[k+1]) continue;
        const Mat *m=&d->mats[d->mat_idx[k]];
        double me=m->mt_e>0.?m->mt_e:0.3, mh=m->mt_h>0.?m->mt_h:0.5;
        double vn=sqrt(3.*KB*m->T/(me*M0)), vp=sqrt(3.*KB*m->T/(mh*M0));
        for(int e=cnt[k];e<cnt[k+1];e++){
            const TrapSp *s=&d->tsp[d->tr_s[e]];
            d->tr_cn[e]=s->sn*vn; d->tr_cp[e]=s->sp*vp;
        }
    }
    if(d->verbose) fprintf(stderr,"semisim: %d trap entries (%d species) on the mesh\n",d->n_tr,d->n_tsp);
    return 1;
}

/* Per-node ionisation constants (models bit 9 and a material with ion_on):
   N_c/g_D e^(-dE_s/kT) for the two donor sites, N_v/g_A e^(-dE_A/kT); the
   level depths fall with the node's own dopant density, dE = dE0 - alpha
   N^(1/3), clamped at 0.  Everything else stays fully ionised. */
static double neutral_psi(const Dev *d, size_t k, double V);
static int ion_build(Dev *d){
    free(d->ion); d->ion=NULL;
    if(!(d->models&512)) return 1;
    int any=0;
    for(int q=0;q<d->n_mats;q++) if(d->mats[q].ion_on && !d->mats[q].insulator) any=1;
    if(!any) return 1;
    size_t N=NN(d);
    d->ion=calloc(ION_W*N,sizeof(double)); if(!d->ion) return 0;
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++){
        if(d->kind[k]!=K_SEMI) continue;
        const Mat *m=MK(d,k); if(!m->ion_on) continue;
        double *x=d->ion+ION_W*k, VT=m->VT;
        if(d->Nd[k]>0.){
            double c=cbrt(d->Nd[k]);
            for(int s_=0;s_<2;s_++){
                double E=fmax(m->ion_Ed[s_]-m->ion_ad[s_]*c,0.);
                x[s_]=m->Nc/m->ion_gd*exp(-E/VT);
            }
        }
        if(d->Na[k]>0.){
            double E=fmax(m->ion_Ea-m->ion_aa*cbrt(d->Na[k]),0.);
            x[2]=m->Nv/m->ion_ga*exp(-E/VT);
        }
    }
    /* the neutral majority density (needs the constants above) */
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++){
        if(!ion_node(d,k)) continue;
        double psi=neutral_psi(d,k,0.), n=nK(d,k,psi,0.), p=pK(d,k,psi,0.);
        d->ion[ION_W*k+3]=fabs(n-p);
    }
    return 1;
}

/* ------------------------------------- Coulomb scattering on interface charge */
#define COUL_REACH 150e-9                 /* D = exp(-15) beyond: the term is gone */
#define NBR_MAX 64
static void coul_free(Dev *d){
    free(d->if_k); free(d->if_A); free(d->if_Qf); free(d->if_NC); free(d->qi);
    d->if_k=NULL; d->if_A=d->if_Qf=d->if_NC=NULL; d->qi=NULL; d->n_if=0; d->lbc=0;
}
static inline void node_xyz(const Dev *d, size_t k, double p[3]){
    if(d->unstr){ p[0]=d->gpos[3*k]; p[1]=d->gpos[3*k+1]; p[2]=d->gpos[3*k+2]; return; }
    int i,j,l; unidx(d,k,&i,&j,&l); p[0]=d->xs[i]; p[1]=d->ys[j]; p[2]=d->zs[l];
}
static inline double node_vol(const Dev *d, size_t k){
    int i,j,l; unidx(d,k,&i,&j,&l); return volume(d,i,j,l);
}
static inline double dist2(const double *a, const double *b){
    return (a[0]-b[0])*(a[0]-b[0])+(a[1]-b[1])*(a[1]-b[1])+(a[2]-b[2])*(a[2]-b[2]);
}
/* neighbours of node k on either mesh (node, dual face area), at most NBR_MAX */
static int nbr_list(const Dev *d, size_t k, size_t *kb, double *ar){
    int c=0;
    if(d->unstr){
        for(int e=d->grp[k];e<d->grp[k+1] && c<NBR_MAX;e++){ kb[c]=(size_t)d->gcol[e]; ar[c]=d->ga[e]; c++; }
        return c;
    }
    int i,j,l; unidx(d,k,&i,&j,&l);
    for(int dir=0;dir<6;dir++){ double h; if(nbr(d,i,j,l,dir,kb+c,&h,ar+c)) c++; }
    return c;
}
/* Interface entries and every node's nearest one (models bit 4 with a
   Coulomb material).  An entry is a semiconductor node of such a material
   next to an insulator node or under a face gate; its area is the dual-face
   area towards the insulator plus the gate area; its fixed charge the
   magnitudes of the node's own fixed charge, the fixed charge of the oxide
   nodes next to it (each shared among its semiconductor neighbours by area)
   and the face gate's oxide charge.  The nearest entry of every node within
   COUL_REACH: a label-correcting breadth-first search through the
   semiconductor (Euclidean distance to the labels' nodes). */
static int coul_build(Dev *d){
    coul_free(d);
    if(!(d->models&16)) return 1;
    int any=0;
    for(int q=0;q<d->n_mats;q++) if(d->mats[q].lbc_on && (d->mats[q].lb_on&1)) any=1;
    if(!any) return 1;
    size_t N=NN(d), kb[NBR_MAX]; double ar[NBR_MAX];
    d->qi=malloc(N*sizeof(int)); if(!d->qi) return 0;
    int cnt=0;
    for(size_t k=0;k<N;k++){
        d->qi[k]=-1;
        if(d->kind[k]!=K_SEMI || d->con_mask[k] || !MK(d,k)->lbc_on) continue;
        int is = d->gate_mask[k]!=0;
        if(!is){ int c=nbr_list(d,k,kb,ar); for(int q=0;q<c;q++) if(d->kind[kb[q]]==K_INS){ is=1; break; } }
        if(is) d->qi[k]=cnt++;
    }
    if(!cnt){ coul_free(d); return 1; }
    d->n_if=cnt;
    d->if_k=malloc((size_t)cnt*sizeof(size_t)); d->if_A=calloc((size_t)cnt,8);
    d->if_Qf=calloc((size_t)cnt,8); d->if_NC=calloc((size_t)cnt,8);
    if(!d->if_k||!d->if_A||!d->if_Qf||!d->if_NC){ coul_free(d); return 0; }
    for(size_t k=0;k<N;k++) if(d->qi[k]>=0) d->if_k[d->qi[k]]=k;
    for(int e=0;e<cnt;e++){
        size_t k=d->if_k[e]; int c=nbr_list(d,k,kb,ar);
        double A=0., Qf=fabs(d->Nf[k])*node_vol(d,k);
        for(int q=0;q<c;q++){
            size_t ko=kb[q];
            if(d->kind[ko]!=K_INS) continue;
            A+=ar[q];
            if(d->Nf[ko]!=0.){
                size_t kb2[NBR_MAX]; double ar2[NBR_MAX], As=0.; int c2=nbr_list(d,ko,kb2,ar2);
                for(int q2=0;q2<c2;q2++) if(d->kind[kb2[q2]]==K_SEMI) As+=ar2[q2];
                if(As>0.) Qf+=fabs(d->Nf[ko])*node_vol(d,ko)*ar[q]/As;
            }
        }
        d->if_A[e]=A; d->if_Qf[e]=Qf;
    }
    for(int r=0;r<d->n_rob;r++){
        int e=d->qi[d->rob_k[r]]; if(e<0) continue;
        d->if_A[e]+=d->rob_A[r];
        d->if_Qf[e]+=fabs(d->cons[d->rob_c[r]].qox)/Q*d->rob_A[r];
    }
    /* breadth-first search from the entries with an area */
    size_t *qu=malloc(N*sizeof(size_t)); char *inq=calloc(N,1);
    if(!qu||!inq){ free(qu); free(inq); coul_free(d); return 0; }
    size_t head=0, tail=0, used=0;
    for(int e=0;e<cnt;e++){
        size_t k=d->if_k[e];
        if(d->if_A[e]>0.){ qu[tail]=k; tail=(tail+1)%N; used++; inq[k]=1; }
        else d->qi[k]=-1;
    }
    const double R2=COUL_REACH*COUL_REACH;
    while(used){
        size_t u=qu[head]; head=(head+1)%N; used--; inq[u]=0;
        int lab=d->qi[u]; if(lab<0) continue;
        double pl[3]; node_xyz(d,d->if_k[lab],pl);
        int c=nbr_list(d,u,kb,ar);
        for(int q=0;q<c;q++){
            size_t v=kb[q];
            if(d->kind[v]!=K_SEMI || !MK(d,v)->lbc_on) continue;
            double pv[3]; node_xyz(d,v,pv);
            double r2=dist2(pv,pl);
            if(r2>R2) continue;
            int cur=d->qi[v];
            if(cur==lab) continue;
            if(cur>=0){ double pc[3]; node_xyz(d,d->if_k[cur],pc); if(r2>=dist2(pv,pc)) continue; }
            d->qi[v]=lab;
            if(!inq[v]){ qu[tail]=v; tail=(tail+1)%N; used++; inq[v]=1; }
        }
    }
    free(qu); free(inq);
    d->lbc=1;
    if(d->verbose) fprintf(stderr,"semisim: %d interface nodes for Coulomb scattering\n",cnt);
    return 1;
}
/* N_C of every entry at the reference quasi-Fermi potentials: fixed charge
   plus the charged trap states of the node, per interface area */
static void coul_update(Dev *d, const double *qn_, const double *qp_){
    #pragma omp parallel for schedule(static) if(d->n_if>4096)
    for(int e=0;e<d->n_if;e++){
        size_t k=d->if_k[e]; double A=d->if_A[e];
        if(!(A>0.)){ d->if_NC[e]=0.; continue; }
        double Qt=0.;
        if(d->tr_rp && d->tr_rp[k]<d->tr_rp[k+1])
            Qt=trap_abs(d,k,nK(d,k,d->phi[k],qn_[k]),pK(d,k,d->phi[k],qp_[k]))*node_vol(d,k);
        d->if_NC[e]=(d->if_Qf[e]+Qt)/A;
    }
}

static int prepare(Dev *d){
    if(!d->allocated||d->n_mats<1) return 0;
    size_t N=NN(d);
    mat_prepare(d);
    if(!(d->models&4096) || !fd_init()){ memset(d->fdn,0,N*sizeof(double)); memset(d->fdp,0,N*sizeof(double)); }
    for(size_t k=0;k<N;k++){
        int mi=d->mat_idx[k]; if(mi<0||mi>=d->n_mats) mi=d->mat_idx[k]=0;
        const Mat *m=&d->mats[mi];
        d->kind[k]= m->insulator ? K_INS : K_SEMI;
        d->eps[k] = m->eps_r*EPS0;
        d->bgn[k] = (!m->insulator && (d->models&1)) ? bgn_half(m,d->Nd[k]+d->Na[k]) : 0.;
        d->con_mask[k]=0; d->gate_mask[k]=0;
    }
    /* contacts: later contacts override earlier ones on shared nodes.
       Metal-contact physics (models bit 6): a Schottky/metal FACE contact
       exchanges carriers with the metal by thermionic emission instead of
       pinning them (te) */
    int nrob=0;
    for(int c=0;c<d->n_cons;c++) d->cons[c].te = (d->models&64) && d->cons[c].bc==1 && d->cons[c].face<=5;
    for(int c=0;c<d->n_cons;c++){
        Con *cn=&d->cons[c]; cn->A=0.;
        FOR_CON_ANY(d,c,cn,{
            if(cn->face<=5) cn->A+=area;
            if(cn->bc==2 && cn->face<=5 && d->kind[k]==K_SEMI){
                d->gate_mask[k]=c+1; nrob++;
            } else if(cn->bc==2 || d->kind[k]!=K_SEMI){
                d->kind[k]=K_METAL; d->con_mask[k]=c+1; d->gate_mask[k]=0;
            } else {
                d->con_mask[k]=c+1; d->gate_mask[k]=0;
            }
        });
    }
    free(d->rob_k); free(d->rob_A); free(d->rob_c);
    d->rob_k=NULL; d->rob_A=NULL; d->rob_c=NULL; d->n_rob=0;
    if(nrob>0){
        d->rob_k=malloc(nrob*sizeof(size_t)); d->rob_A=malloc(nrob*sizeof(double));
        d->rob_c=malloc(nrob*sizeof(int));
        if(!d->rob_k||!d->rob_A||!d->rob_c) return 0;
        for(int c=0;c<d->n_cons;c++){
            Con *cn=&d->cons[c];
            if(cn->bc!=2||cn->face>5) continue;
            FOR_CON_ANY(d,c,cn,{
                if(d->gate_mask[k]==c+1 && !d->con_mask[k] && d->n_rob<nrob){
                    d->rob_k[d->n_rob]=k; d->rob_A[d->n_rob]=area; d->rob_c[d->n_rob]=c;
                    d->n_rob++;
                }
            });
        }
    }
    /* box contacts: area = interface with non-contact semiconductor */
    for(int c=0;c<d->n_cons;c++){
        Con *cn=&d->cons[c]; if(cn->face<=5) continue;
        double A=0.;
        if(d->unstr){
            for(int q=0;q<d->cnn[c];q++){
                size_t k=(size_t)d->cnodes[c][q]; if(d->con_mask[k]!=c+1) continue;
                for(int e=d->grp[k];e<d->grp[k+1];e++){
                    size_t kb=d->gcol[e];
                    if(d->kind[kb]==K_SEMI && d->con_mask[kb]!=c+1) A+=d->ga[e];
                }
            }
        } else if(d->cnn[c]>0){
            for(int q=0;q<d->cnn[c];q++){
                size_t k=(size_t)d->cnodes[c][q]; if(d->con_mask[k]!=c+1) continue;
                int i,j,l; unidx(d,k,&i,&j,&l);
                for(int dir=0;dir<6;dir++){
                    size_t kb; double h,ar;
                    if(nbr(d,i,j,l,dir,&kb,&h,&ar) && d->kind[kb]==K_SEMI && d->con_mask[kb]!=c+1) A+=ar;
                }
            }
        } else FOR_CON_NODES(d,cn,{
            if(d->con_mask[k]==c+1) for(int dir=0;dir<6;dir++){
                size_t kb; double h,ar;
                if(nbr(d,i,j,l,dir,&kb,&h,&ar) && d->kind[kb]==K_SEMI && d->con_mask[kb]!=c+1) A+=ar;
            }
        });
        cn->A=A;
    }
    if(d->unstr){
        walls_graph(d,(d->models&8)!=0);
        g_lsq_setup(d);
        tun_build_graph(d);
    } else {
        walls_tensor(d,(d->models&8)!=0);
        tun_build(d);
    }
    /* thermionic-emission metal contacts: entries + inward columns */
    d->n_te=0; d->n_tc=0;
    for(int c=0;c<d->n_cons;c++){
        Con *cn=&d->cons[c]; if(!cn->te) continue;
        int okc=1;
        FOR_CON_ANY(d,c,cn,{
            if(okc && d->con_mask[k]==c+1 && d->kind[k]==K_SEMI && area>0.)
                if(!te_push(d,k,area,c)) okc=0;
        });
        if(!okc) return 0;
    }
    /* image-force band: qcn/qcp were just reset (walls_*), so is the record
       of what te_update adds; mark the first column entry of every node */
    if(d->n_te){
        if(d->img_N!=N){
            free(d->imgn); free(d->imgp);
            d->imgn=calloc(N,sizeof(double)); d->imgp=calloc(N,sizeof(double)); d->img_N=N;
            if(!d->imgn||!d->imgp){ free(d->imgn); free(d->imgp); d->imgn=d->imgp=NULL; d->img_N=0; return 0; }
        }
        memset(d->imgn,0,N*sizeof(double)); memset(d->imgp,0,N*sizeof(double));
        for(int q=0;q<d->n_tc;q++){
            size_t k=d->tc_k[q];
            d->tc_first[q] = d->imgn[k]==0.;
            d->imgn[k]=1.;
        }
        memset(d->imgn,0,N*sizeof(double));
        free(d->te_vw); free(d->te_ax);
        d->te_vw=malloc(N*sizeof(float)); d->te_ax=malloc(N);
        if(!d->te_vw||!d->te_ax){ free(d->te_vw); free(d->te_ax); d->te_vw=NULL; d->te_ax=NULL; }
        else {
            for(size_t k=0;k<N;k++){ d->te_vw[k]=1.f; d->te_ax[k]=0; }
            for(int t=0;t<d->n_te;t++){
                int ax=d->cons[d->te_c[t]].face/2;
                for(int q=d->te_c0[t];q<d->te_c0[t]+d->te_cn[t];q++){
                    double s=d->tc_s[q], w;
                    if(TE_COLVS) w = s<=0.5*TE_COL ? 0. : (s>=TE_COL ? 1. : (s-0.5*TE_COL)/(0.5*TE_COL));
                    else w = s>0. ? 1. : 0.;
                    size_t k=d->tc_k[q];
                    if((float)w<d->te_vw[k]){ d->te_vw[k]=(float)w; d->te_ax[k]=(signed char)ax; }
                }
            }
        }
    } else {                                   /* no metal contacts (any more) */
        free(d->imgn); free(d->imgp); free(d->te_vw); free(d->te_ax);
        d->imgn=d->imgp=NULL; d->te_vw=NULL; d->te_ax=NULL; d->img_N=0;
    }
    if(d->verbose && d->n_te) fprintf(stderr,"semisim: %d metal-contact nodes, %d column nodes\n",d->n_te,d->n_tc);
    if(!traps_build(d)) return 0;
    if(!coul_build(d)) return 0;
    if(!ion_build(d)) return 0;
    d->dirty=0;
    return 1;
}

/* Dirichlet values for contact nodes at the currently applied voltages (Vapp) */
/* neutral potential of node k with both quasi-Fermi potentials at V: the
   closed form without traps; with deep traps the root of
   p - n + Nd - Na + Nf + trapped charge = 0 (decreasing in psi; safeguarded
   Newton) - an ohmic contact on compensated material stays neutral */
/* the exact Fermi-Dirac densities of node k at psi and quasi-Fermi qn, qp
   (N_c F_1/2(eta)); dn, dp: their derivatives with respect to psi */
static void np_fd(const Dev *d, size_t k, double psi, double qn, double qp, double *n, double *p, double *dn, double *dp){
    const Mat *m=MK(d,k); double VT=m->VT, D;
    double en=m->lnc+d->bgn[k]+d->qcn[k]-log(m->Nc)+(psi-qn)/VT;
    double ep=m->lnv+d->bgn[k]+d->qcp[k]-log(m->Nv)+(qp-psi)/VT;
    double a=m->Nc, b=m->Nv;                  /* (qcn, qcp: band-edge shifts - in eta, not in the DOS) */
    *n=a*fd_F12(en,&D); *dn=a*D/VT;
    *p=b*fd_F12(ep,&D); *dp=-b*D/VT;
}
static double neutral_psi(const Dev *d, size_t k, double V){
    const Mat *m=&d->mats[d->mat_idx[k]];
    double D=d->Nd[k]-d->Na[k], VT=m->VT;
    const int fd = (d->models&4096) && g_fdtab;
    double psi=V+VT*(asinh(D/(2.*niK(d,k)))-0.5*(lncK(d,k)-lnvK(d,k)));
    int io=ion_node(d,k);
    if(!(d->tr_rp && d->tr_rp[k]<d->tr_rp[k+1]) && !io && !fd) return psi;
    if(fd)                                        /* (the Boltzmann value as the start) */
        psi=V+VT*(asinh(D/(2.*m->ni*exp(d->bgn[k]+0.5*(d->qcn[k]+d->qcp[k]))))
                  -0.5*((m->lnc+d->bgn[k]+d->qcn[k])-(m->lnv+d->bgn[k]+d->qcp[k])));
    double lo=psi-m->Eg-1., hi=psi+m->Eg+1.;
    for(int it=0;it<200;it++){
        double n=nK(d,k,psi,V), p=pK(d,k,psi,V), r,dr,a,b,c, dnf=n/VT, dpf=-p/VT;
        if(fd) np_fd(d,k,psi,V,V,&n,&p,&dnf,&dpf);
        trap_eval(d,k,n,p,&a,&b,&c,&r,&dr);
        double g=p-n+D+d->Nf[k]+r, dg=dpf-dnf+dr;
        if(io){                                   /* incompletely ionised dopants */
            double Np,dNp,Nm,dNm; ion_eval(d,k,n,p,&Np,&dNp,&Nm,&dNm);
            g=p-n+Np-Nm+d->Nf[k]+r; dg=dpf-dnf+dr+dNp-dNm;
        }
        if(g>0.) lo=psi; else hi=psi;
        double nx = dg<0. ? psi-g/dg : 0.5*(lo+hi);
        if(!(nx>lo && nx<hi)) nx=0.5*(lo+hi);
        if(fabs(nx-psi)<1e-13*(1.+fabs(psi))){ psi=nx; break; }
        psi=nx;
    }
    return psi;
}

static void apply_bc(Dev *d, const double *Vapp){
    size_t N=NN(d);
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++){
        int c=d->con_mask[k]; if(!c) continue;
        const Con *cn=&d->cons[c-1]; double V=Vapp[c-1];
        if(d->kind[k]==K_METAL){
            double pm = cn->phi_m>0. ? cn->phi_m : d->Cref;
            d->phi[k]=V+d->Cref-pm; d->phi_n[k]=d->phi_p[k]=V; d->n[k]=d->p[k]=0.;
            continue;
        }
        if(cn->bc==1){
            double pm = cn->phi_m>0. ? cn->phi_m : d->Cref;
            d->phi[k]=V+d->Cref-pm;
            if(cn->te && d->have_solution){          /* carriers are unknowns: keep them */
                d->n[k]=nK(d,k,d->phi[k],d->phi_n[k]); d->p[k]=pK(d,k,d->phi[k],d->phi_p[k]);
                continue;
            }
        } else d->phi[k]=neutral_psi(d,k,V);
        d->phi_n[k]=d->phi_p[k]=V;
        if((d->models&4096) && g_fdtab && d->kind[k]==K_SEMI){   /* Fermi-Dirac: the contact's factors from its exact densities */
            double n,p,a,b; np_fd(d,k,d->phi[k],V,V,&n,&p,&a,&b);
            const Mat *m=MK(d,k);
            d->fdn[k]=fd_lngam(n/m->Nc); d->fdp[k]=fd_lngam(p/m->Nv);   /* (eta holds qcn: gamma(n/Nc), as in fd_update) */
        }
        d->n[k]=nK(d,k,d->phi[k],V); d->p[k]=pK(d,k,d->phi[k],V);
    }
}

/* Local charge-neutral equilibrium start (all quasi-Fermi potentials 0) */
static void init_eq(Dev *d){
    size_t N=NN(d);
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++){
        const Mat *m=&d->mats[d->mat_idx[k]];
        d->phi_n[k]=d->phi_p[k]=0.;
        if(d->kind[k]==K_SEMI){
            d->phi[k]=neutral_psi(d,k,0.);
            d->n[k]=nK(d,k,d->phi[k],0.); d->p[k]=pK(d,k,d->phi[k],0.);
            d->mu_n[k]=mob_low(m,d->Nd[k]+d->Na[k],0);
            d->mu_p[k]=mob_low(m,d->Nd[k]+d->Na[k],1);
        } else { d->phi[k]=0.; d->n[k]=d->p[k]=0.; d->mu_n[k]=d->mu_p[k]=0.; }
        d->R_tot[k]=0.;
    }
}

/* ------------------------------------------------------ linear algebra
   7-point stencil matrices on tensor grids.
   Smoother / fine preconditioner: chunked D-ILU(0) (exactly ILU(0) for a
   7-point stencil in natural ordering; IC(0) when A is symmetric). Chunks
   are contiguous index ranges, one per thread (block Jacobi across chunks).
   Preconditioner: multigrid V(1,1) cycle with 2x2x2 aggregation. For a
   7-point stencil an aggregation coarse operator R A P is again a 7-point
   stencil, so every level reuses the same kernels; the coarsest level
   (<= 64 unknowns) is solved by dense LU.
   Poisson (SPD): P = piecewise constant, R = P^T -> symmetric V-cycle (CG).
   Continuity (conservation form, unknown u = n/s): R sums the UNSCALED flux
   residuals (left null vector 1) and P is Slotboom-weighted,
   P_kI = exp((phi_k - phi_I)/VT) with phi = phi_n (electrons) or -phi_p
   (holes) and phi_I the aggregate maximum: a coarse correction shifts the
   quasi-Fermi level of an aggregate uniformly, which is the near-null space
   of the drift-diffusion operator even when the current iterate is far from
   it. At convergence inside an aggregate this reduces to constant P. */
static double MG_ALPHA=1.0;

static int n_chunks_N(const Dev *d, size_t N){
    if(N<(size_t)PAR_MIN||d->nthreads<2) return 1;
    int nc=d->nthreads; if((size_t)nc*4096>N) nc=(int)(N/4096); if(nc<1)nc=1;
    return nc;
}

static void sten_free(Sten *A){
    free(A->c);free(A->xm);free(A->xp);free(A->ym);free(A->yp);free(A->zm);free(A->zp);
    memset(A,0,sizeof(*A));
}
static int sten_alloc(Sten *A, size_t N){
    A->c=calloc(N,8);A->xm=calloc(N,8);A->xp=calloc(N,8);A->ym=calloc(N,8);
    A->yp=calloc(N,8);A->zm=calloc(N,8);A->zp=calloc(N,8);
    return A->c&&A->xm&&A->xp&&A->ym&&A->yp&&A->zm&&A->zp;
}

static void mg_free(Dev *d){
    for(int L=0;L<MAXLEV;L++){
        Lev *v=&d->lev[L];
        if(v->own){ sten_free(&v->A); free(v->ilu); free(v->x); free(v->b); free(v->ph);
                    free(v->rp); free(v->cj); free(v->rv); free(v->va); free(v->dg); }
        free(v->r); free(v->pw); free(v->LU); free(v->piv);
        free(v->agg); free(v->mrp); free(v->mem); free(v->emap); free(v->wg);
        memset(v,0,sizeof(*v));
    }
    d->nlev=0;
}

static int mg_alloc(Dev *d){
    mg_free(d);
    Lev *f=&d->lev[0];
    f->Nx=d->Nx; f->Ny=d->Ny; f->Nz=d->Nz; f->N=NN(d);
    f->A=d->A; f->ilu=d->ilu; f->r=calloc(f->N,8); f->pw=calloc(f->N,8);
    if(!f->r||!f->pw) return 0;
    int nl=1;
    while(nl<MAXLEV){
        f=&d->lev[nl-1];
        if(f->N<=64) break;
        int cx=f->Nx>2, cy=f->Ny>2, cz=f->Nz>2;
        if(!cx&&!cy&&!cz) break;
        f->cx=cx; f->cy=cy; f->cz=cz;
        Lev *c=&d->lev[nl];
        c->Nx=cx?(f->Nx+1)/2:f->Nx; c->Ny=cy?(f->Ny+1)/2:f->Ny; c->Nz=cz?(f->Nz+1)/2:f->Nz;
        c->N=(size_t)c->Nx*c->Ny*c->Nz; c->own=1;
        if(!sten_alloc(&c->A,c->N)) return 0;
        c->ilu=calloc(c->N,8); c->x=calloc(c->N,8); c->b=calloc(c->N,8); c->r=calloc(c->N,8);
        c->pw=calloc(c->N,8); c->ph=calloc(c->N,8);
        if(!c->ilu||!c->x||!c->b||!c->r||!c->pw||!c->ph) return 0;
        nl++;
    }
    Lev *z=&d->lev[nl-1];
    z->LU=calloc(z->N*z->N,8); z->piv=calloc(z->N,sizeof(int));
    if(!z->LU||!z->piv) return 0;
    d->nlev=nl;
    return 1;
}

static void ilu_factor_L(const Dev *d, Lev *v){
    const int Nx=v->Nx,Ny=v->Ny; const size_t NxNy=(size_t)Nx*Ny, N=v->N;
    const Sten *A=&v->A; double *D=v->ilu;
    int nch=n_chunks_N(d,N);
    #pragma omp parallel for schedule(static,1) if(nch>1)
    for(int c=0;c<nch;c++){
        size_t k0=N*(size_t)c/nch, k1=N*(size_t)(c+1)/nch;
        int i=(int)(k0%Nx), j=(int)((k0/Nx)%Ny);
        for(size_t k=k0;k<k1;k++){
            double dk=A->c[k];
            if(i>0 && k>k0)                 dk-=A->xm[k]*A->xp[k-1]   /D[k-1];
            if(j>0 && k>=k0+(size_t)Nx)     dk-=A->ym[k]*A->yp[k-Nx]  /D[k-Nx];
            if(k>=k0+NxNy && k>=NxNy)       dk-=A->zm[k]*A->zp[k-NxNy]/D[k-NxNy];
            if(!(dk>1e-8*fabs(A->c[k]))) dk=A->c[k];
            if(!(dk!=0.)) dk=1.;
            D[k]=dk;
            if(++i==Nx){ i=0; if(++j==Ny) j=0; }
        }
    }
}

/* z = M^-1 r ; in place allowed (z == r) */
static void ilu_apply_L(const Dev *d, const Lev *v, const double *r, double *z){
    const int Nx=v->Nx,Ny=v->Ny; const size_t NxNy=(size_t)Nx*Ny, N=v->N;
    const Sten *A=&v->A; const double *D=v->ilu;
    int nch=n_chunks_N(d,N);
    #pragma omp parallel for schedule(static,1) if(nch>1)
    for(int c=0;c<nch;c++){
        size_t k0=N*(size_t)c/nch, k1=N*(size_t)(c+1)/nch;
        int i=(int)(k0%Nx), j=(int)((k0/Nx)%Ny);
        for(size_t k=k0;k<k1;k++){
            double s=r[k];
            if(i>0 && k>k0)             s-=A->xm[k]*z[k-1];
            if(j>0 && k>=k0+(size_t)Nx) s-=A->ym[k]*z[k-Nx];
            if(k>=k0+NxNy)              s-=A->zm[k]*z[k-NxNy];
            z[k]=s/D[k];
            if(++i==Nx){ i=0; if(++j==Ny) j=0; }
        }
        size_t kl=k1-1;
        i=(int)(kl%Nx); j=(int)((kl/Nx)%Ny);
        for(size_t kk=k1;kk>k0;kk--){
            size_t k=kk-1; double s=0.;
            if(i<Nx-1 && k+1<k1)            s+=A->xp[k]*z[k+1];
            if(j<Ny-1 && k+(size_t)Nx<k1)   s+=A->yp[k]*z[k+Nx];
            if(k+NxNy<k1)                   s+=A->zp[k]*z[k+NxNy];
            z[k]-=s/D[k];
            if(--i<0){ i=Nx-1; if(--j<0) j=Ny-1; }
        }
    }
}

/* y = A x  (res: y = b - A x when b != NULL) */
static void matvec_L(const Dev *d, const Lev *v, const double *x, const double *b, double *y){
    const int Nx=v->Nx,Ny=v->Ny,Nz=v->Nz; const size_t NxNy=(size_t)Nx*Ny;
    const Sten *A=&v->A;
    #pragma omp parallel for collapse(2) schedule(static) if(v->N>PAR_MIN)
    for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++){
        size_t k=IDX(0,j,l,Nx,Ny);
        for(int i=0;i<Nx;i++,k++){
            double s=A->c[k]*x[k];
            if(i>0)    s+=A->xm[k]*x[k-1];
            if(i<Nx-1) s+=A->xp[k]*x[k+1];
            if(j>0)    s+=A->ym[k]*x[k-Nx];
            if(j<Ny-1) s+=A->yp[k]*x[k+Nx];
            if(l>0)    s+=A->zm[k]*x[k-NxNy];
            if(l<Nz-1) s+=A->zp[k]*x[k+NxNy];
            y[k]= b ? b[k]-s : s;
        }
    }
    (void)d;
}

#define AGG_RANGE(f,I,J,L) \
    int i0=(f)->cx?2*(I):(I), i1=(f)->cx?2*(I)+1:(I); if(i1>(f)->Nx-1) i1=(f)->Nx-1; \
    int j0=(f)->cy?2*(J):(J), j1=(f)->cy?2*(J)+1:(J); if(j1>(f)->Ny-1) j1=(f)->Ny-1; \
    int l0=(f)->cz?2*(L):(L), l1=(f)->cz?2*(L)+1:(L); if(l1>(f)->Nz-1) l1=(f)->Nz-1;

/* Coarse operator P^T W A P (W = diag weights w, or identity). With the
   continuity rows scaled by 1/D_a, w = D restores the conservation form, so
   the coarse operator sums fluxes (Petrov-Galerkin, left null vector = 1). */
static void galerkin(const Lev *f, Lev *c, const double *w){
    const Sten *A=&f->A;
    #pragma omp parallel for collapse(2) schedule(static) if(c->N>PAR_MIN/8)
    for(int L=0;L<c->Nz;L++) for(int J=0;J<c->Ny;J++) for(int I=0;I<c->Nx;I++){
        AGG_RANGE(f,I,J,L)
        double cc=0,xm=0,xp=0,ym=0,yp=0,zm=0,zp=0;
        for(int l=l0;l<=l1;l++) for(int j=j0;j<=j1;j++) for(int i=i0;i<=i1;i++){
            size_t k=IDX(i,j,l,f->Nx,f->Ny); double a, wk= w? w[k] : 1.;
            const double *pw=f->pw; const size_t NxNy=(size_t)f->Nx*f->Ny;
            cc+=wk*A->c[k]*pw[k];
            if(i>0)      { a=wk*A->xm[k]*pw[k-1];    if(i-1>=i0) cc+=a; else xm+=a; }
            if(i<f->Nx-1){ a=wk*A->xp[k]*pw[k+1];    if(i+1<=i1) cc+=a; else xp+=a; }
            if(j>0)      { a=wk*A->ym[k]*pw[k-f->Nx]; if(j-1>=j0) cc+=a; else ym+=a; }
            if(j<f->Ny-1){ a=wk*A->yp[k]*pw[k+f->Nx]; if(j+1<=j1) cc+=a; else yp+=a; }
            if(l>0)      { a=wk*A->zm[k]*pw[k-NxNy];  if(l-1>=l0) cc+=a; else zm+=a; }
            if(l<f->Nz-1){ a=wk*A->zp[k]*pw[k+NxNy];  if(l+1<=l1) cc+=a; else zp+=a; }
        }
        size_t K=IDX(I,J,L,c->Nx,c->Ny);
        /* an aggregate made only of identity rows (contacts, insulators)
           carries no equation: keep it as an identity row */
        if(cc==0.&&xm==0.&&xp==0.&&ym==0.&&yp==0.&&zm==0.&&zp==0.) cc=1.;
        c->A.c[K]=cc; c->A.xm[K]=xm; c->A.xp[K]=xp; c->A.ym[K]=ym;
        c->A.yp[K]=yp; c->A.zm[K]=zm; c->A.zp[K]=zp;
    }
}
static void restrict_sum(const Lev *f, const Lev *c, const double *r, double *bc, const double *w){
    #pragma omp parallel for collapse(2) schedule(static) if(c->N>PAR_MIN/8)
    for(int L=0;L<c->Nz;L++) for(int J=0;J<c->Ny;J++) for(int I=0;I<c->Nx;I++){
        AGG_RANGE(f,I,J,L)
        double s=0.;
        for(int l=l0;l<=l1;l++) for(int j=j0;j<=j1;j++) for(int i=i0;i<=i1;i++){
            size_t k=IDX(i,j,l,f->Nx,f->Ny); s+= w ? w[k]*r[k] : r[k]; }
        bc[IDX(I,J,L,c->Nx,c->Ny)]=s;
    }
}
static void prolong_add(const Lev *f, const Lev *c, const double *xc, double *x){
    #pragma omp parallel for collapse(2) schedule(static) if(f->N>PAR_MIN)
    for(int l=0;l<f->Nz;l++) for(int j=0;j<f->Ny;j++){
        int L=f->cz?l>>1:l, J=f->cy?j>>1:j;
        size_t k=IDX(0,j,l,f->Nx,f->Ny);
        for(int i=0;i<f->Nx;i++,k++){
            int I=f->cx?i>>1:i;
            x[k]+=MG_ALPHA*f->pw[k]*xc[IDX(I,J,L,c->Nx,c->Ny)];
        }
    }
}

static void dense_factor(Lev *v){
    int n=(int)v->N; double *M=v->LU; const Sten *A=&v->A;
    memset(M,0,(size_t)n*n*8);
    for(int l=0;l<v->Nz;l++) for(int j=0;j<v->Ny;j++) for(int i=0;i<v->Nx;i++){
        int k=(int)IDX(i,j,l,v->Nx,v->Ny), NxNy=v->Nx*v->Ny;
        M[k*n+k]=A->c[k];
        if(i>0)       M[k*n+k-1]   =A->xm[k];
        if(i<v->Nx-1) M[k*n+k+1]   =A->xp[k];
        if(j>0)       M[k*n+k-v->Nx]=A->ym[k];
        if(j<v->Ny-1) M[k*n+k+v->Nx]=A->yp[k];
        if(l>0)       M[k*n+k-NxNy]=A->zm[k];
        if(l<v->Nz-1) M[k*n+k+NxNy]=A->zp[k];
    }
    for(int c=0;c<n;c++){
        int p=c; double mx=fabs(M[c*n+c]);
        for(int r=c+1;r<n;r++) if(fabs(M[r*n+c])>mx){ mx=fabs(M[r*n+c]); p=r; }
        v->piv[c]=p;
        if(p!=c) for(int q=0;q<n;q++){ double t=M[c*n+q]; M[c*n+q]=M[p*n+q]; M[p*n+q]=t; }
        double dg=M[c*n+c]; if(!(fabs(dg)>1e-300)) dg=M[c*n+c]=1e-300;
        for(int r=c+1;r<n;r++){
            double f=M[r*n+c]/dg; M[r*n+c]=f;
            if(f!=0.) for(int q=c+1;q<n;q++) M[r*n+q]-=f*M[c*n+q];
        }
    }
}
static void dense_solve(const Lev *v, const double *b, double *x){
    int n=(int)v->N; const double *M=v->LU;
    for(int k=0;k<n;k++) x[k]=b[k];
    for(int c=0;c<n;c++){ int p=v->piv[c]; if(p!=c){ double t=x[c]; x[c]=x[p]; x[p]=t; } }
    for(int r=0;r<n;r++){ double s=x[r]; for(int q=0;q<r;q++) s-=M[r*n+q]*x[q]; x[r]=s; }
    for(int r=n-1;r>=0;r--){ double s=x[r]; for(int q=r+1;q<n;q++) s-=M[r*n+q]*x[q]; x[r]=s/M[r*n+r]; }
}

#define PH_NONE (-1e300)
/* level-0 reference potential (units of VT) of node k */
static inline double ph0(const Dev *d, size_t k){
    if(d->mg_qsign==0) return 0.;
    if(d->kind[k]!=K_SEMI || car_fix(d,k)) return PH_NONE;
    double VT=d->mats[d->ref_mat].VT;
    return d->mg_qsign>0 ? d->phi_n[k]/VT : -d->phi_p[k]/VT;
}
/* Slotboom prolongation weights for every level (all 1 for mg_qsign==0) */
static void mg_weights(Dev *d){
    for(int L=0;L<d->nlev-1;L++){
        Lev *f=&d->lev[L], *c=&d->lev[L+1];
        if(d->mg_qsign==0){
            for(size_t k=0;k<f->N;k++) f->pw[k]=1.;
            continue;
        }
        #pragma omp parallel for collapse(2) schedule(static) if(c->N>PAR_MIN/8)
        for(int LL=0;LL<c->Nz;LL++) for(int J=0;J<c->Ny;J++) for(int I=0;I<c->Nx;I++){
            AGG_RANGE(f,I,J,LL)
            double mx=PH_NONE;
            for(int l=l0;l<=l1;l++) for(int j=j0;j<=j1;j++) for(int i=i0;i<=i1;i++){
                size_t k=IDX(i,j,l,f->Nx,f->Ny);
                double p= L==0 ? ph0(d,k) : f->ph[k];
                if(p>mx) mx=p;
            }
            c->ph[IDX(I,J,LL,c->Nx,c->Ny)]=mx;
            for(int l=l0;l<=l1;l++) for(int j=j0;j<=j1;j++) for(int i=i0;i<=i1;i++){
                size_t k=IDX(i,j,l,f->Nx,f->Ny);
                double p= L==0 ? ph0(d,k) : f->ph[k];
                double e= (p<=0.5*PH_NONE) ? -800. : p-mx;
                f->pw[k]= e<-700. ? 0. : exp(e);
            }
        }
    }
}

/* graph-mode counterparts (part2c) */
static void gmg_setup(Dev *d);
static void gvcycle(Dev *d, int L, const double *b, double *x);
static void gmatvec_L(const Dev *d, const Lev *v, const double *x, const double *b, double *y);
static double gfloor(const Dev *d, const double *b, const double *x);

/* Build the hierarchy from the current level-0 matrix (d->A) */
static void mg_setup(Dev *d){
    if(d->unstr){ gmg_setup(d); return; }
    double t0=wtime();
    mg_weights(d);
    for(int L=0;L<d->nlev-1;L++){
        galerkin(&d->lev[L],&d->lev[L+1], L==0 ? d->mg_w : NULL);
        ilu_factor_L(d,&d->lev[L]);
    }
    dense_factor(&d->lev[d->nlev-1]);
    d->t_mg+=wtime()-t0;
    if(d->verbose>5){
        for(int L=0;L<d->nlev;L++){
            Lev *v=&d->lev[L]; double mn=1e300,mx=0; long zr=0,nan=0;
            for(size_t k=0;k<v->N;k++){ double c=v->A.c[k];
                if(c!=c) nan++; if(fabs(c)<mn) mn=fabs(c); if(fabs(c)>mx) mx=fabs(c);
                if(c==0.&&v->A.xm[k]==0.&&v->A.xp[k]==0.) zr++; }
            fprintf(stderr,"        lev%d %dx%dx%d diag[%.2e,%.2e] zero-rows=%ld nan=%ld\n",L,v->Nx,v->Ny,v->Nz,mn,mx,zr,nan);
        }
        Lev *z=&d->lev[d->nlev-1]; double pm=1e300; int n=(int)z->N;
        for(int c=0;c<n;c++) if(fabs(z->LU[c*n+c])<pm) pm=fabs(z->LU[c*n+c]);
        fprintf(stderr,"        coarsest min pivot %.3e\n",pm);
    }
}

static int mg_off=0;
static void vcycle(Dev *d, int L, const double *b, double *x){
    Lev *v=&d->lev[L];
    if(mg_off && L==0 && d->nlev>1){ ilu_apply_L(d,v,b,x); return; }
    if(L==d->nlev-1){ dense_solve(v,b,x); return; }
    Lev *c=&d->lev[L+1]; size_t N=v->N;
    ilu_apply_L(d,v,b,x);                       /* pre-smoothing from x=0 */
    matvec_L(d,v,x,b,v->r);                     /* r = b - A x           */
    restrict_sum(v,c,v->r,c->b, L==0 ? d->mg_w : NULL);
    vcycle(d,L+1,c->b,c->x);
    prolong_add(v,c,c->x,x);
    matvec_L(d,v,x,b,v->r);                     /* post-smoothing        */
    ilu_apply_L(d,v,v->r,v->r);
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++) x[k]+=v->r[k];
}

static inline void precond(Dev *d, const double *r, double *z){
    if(d->unstr) gvcycle(d,0,r,z); else vcycle(d,0,r,z);
}
static inline void matvec(Dev *d, const double *x, double *y){
    if(d->unstr) gmatvec_L(d,&d->lev[0],x,NULL,y); else matvec_L(d,&d->lev[0],x,NULL,y);
}

static double dot(const Dev *d, const double *a, const double *b){
    size_t N=NN(d); double s=0.;
    #pragma omp parallel for reduction(+:s) schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++) s+=a[k]*b[k];
    return s;
}

/* Preconditioned CG, x in/out. Stops on the M^-1 norm of the residual.
   pcg_keep_mg: the hierarchy of the previous call is still that matrix's. */
static int pcg_keep_mg=0;
static int pcg(Dev *d, const double *b, double *x, int maxit, double rtol){
    size_t N=NN(d);
    double *r=d->wk[0],*z=d->wk[1],*p=d->wk[2],*q=d->wk[3];
    if(!pcg_keep_mg) mg_setup(d);
    matvec(d,x,q);
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++) r[k]=b[k]-q[k];
    precond(d,r,z);
    double rz=dot(d,r,z), rz0=rz;
    if(!(rz0>0.)) return 0;
    memcpy(p,z,N*sizeof(double));
    int it;
    for(it=1;it<=maxit;it++){
        matvec(d,p,q);
        double pq=dot(d,p,q); if(!(pq>0.)){ if(d->verbose>3) fprintf(stderr,"      pcg breakdown pq=%.3e it=%d\n",pq,it); break; }
        double al=rz/pq;
        #pragma omp parallel for schedule(static) if(N>PAR_MIN)
        for(size_t k=0;k<N;k++){ x[k]+=al*p[k]; r[k]-=al*q[k]; }
        precond(d,r,z);
        double rzn=dot(d,r,z);
        if(!(rzn>rtol*rtol*rz0)) break;
        double be=rzn/rz; rz=rzn;
        #pragma omp parallel for schedule(static) if(N>PAR_MIN)
        for(size_t k=0;k<N;k++) p[k]=z[k]+be*p[k];
    }
    if(d->verbose>3) fprintf(stderr,"      pcg its=%d rz0=%.3e rz=%.3e\n",it,rz0,rz);
    d->pcg_its+=it;
    return it;
}

/* Right-preconditioned BiCGSTAB, x in/out.
   Stops at ||r|| <= max(rtol*||r0||, atol*sqrt(N)); returns final ||r||. */
static double bicgstab_core(Dev *d, const double *b, double *x, int maxit,
                            double rtol, double atol, int *its, double *r0out);
static double bicgstab(Dev *d, const double *b, double *x, int maxit,
                       double rtol, double atol, int *its){
    size_t N=NN(d);
    double *x0=d->xsave;
    memcpy(x0,x,N*sizeof(double));
    double r0, rn=bicgstab_core(d,b,x,maxit,rtol,atol,its,&r0);
    if(!(rn<=fmax(r0,1e-300)) && d->nlev>1){   /* diverged / NaN: ILU only */
        if(d->verbose) fprintf(stderr,"semisim: MG-BiCGSTAB diverged (%.2e > %.2e), retry ILU\n",rn,r0);
        memcpy(x,x0,N*sizeof(double));
        int its2; mg_off=1;
        rn=bicgstab_core(d,b,x,4*maxit,rtol,atol,&its2,&r0);
        mg_off=0; *its+=its2;
    }
    /* still worse than the start (or not finite): keep the start, report
       failure - a diverged iterate must never enter the Gummel state */
    if(!(rn<=fmax(r0,1e-300)) || !isfinite(rn)){ memcpy(x,x0,N*sizeof(double)); return INFINITY; }
    return rn;
}
static double bicgstab_core(Dev *d, const double *b, double *x, int maxit,
                            double rtol, double atol, int *its, double *r0out){
    size_t N=NN(d);
    double *r=d->wk[0],*rh=d->wk[1],*p=d->wk[2],*v=d->wk[3],
           *ph=d->wk[4],*sh=d->wk[5],*t=d->wk[6];
    mg_setup(d);
    matvec(d,x,t);
    double rr=0.;
    #pragma omp parallel for reduction(+:rr) schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++){ r[k]=b[k]-t[k]; rh[k]=r[k]; p[k]=0.; v[k]=0.; rr+=r[k]*r[k]; }
    /* rounding floor of this system: every row term carries a relative
       error ~atol (the scaled entries come from exp() of arguments up to
       ~100), so residuals below atol*||sum_b |A_ab x_b| + |b_a| || are noise
       and must not drive the solve (floating regions would amplify them). */
    double fl=0.;
    if(d->unstr) fl=gfloor(d,b,x);
    else {
        const Lev *v0=&d->lev[0]; const Sten *A=&v0->A;
        const int Nx=v0->Nx,Ny=v0->Ny,Nz=v0->Nz; const size_t NxNy=(size_t)Nx*Ny;
        #pragma omp parallel for collapse(2) reduction(+:fl) schedule(static) if(N>PAR_MIN)
        for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++){
            size_t k=IDX(0,j,l,Nx,Ny);
            for(int i=0;i<Nx;i++,k++){
                double s=fabs(A->c[k]*x[k])+fabs(b[k]);
                if(i>0)    s+=fabs(A->xm[k]*x[k-1]);
                if(i<Nx-1) s+=fabs(A->xp[k]*x[k+1]);
                if(j>0)    s+=fabs(A->ym[k]*x[k-Nx]);
                if(j<Ny-1) s+=fabs(A->yp[k]*x[k+Nx]);
                if(l>0)    s+=fabs(A->zm[k]*x[k-NxNy]);
                if(l<Nz-1) s+=fabs(A->zp[k]*x[k+NxNy]);
                fl+=s*s;
            }
        }
    }
    double r0=sqrt(rr), tgt=fmax(rtol*r0, atol*sqrt(fl));
    if(d->verbose>3) fprintf(stderr,"      r0=%.3e tgt=%.3e\n",r0,tgt);
    *its=0; *r0out=r0;
    if(d->verbose>6){
        size_t km=0; double mx=0; for(size_t k=0;k<N;k++) if(fabs(r[k])>mx){ mx=fabs(r[k]); km=k; }
        int i,j,l; unidx(d,km,&i,&j,&l);
        fprintf(stderr,"      max|r|=%.3e at (%d,%d,%d) s=%.3e n=%.3e p=%.3e phi=%.4f phin=%.4f phip=%.4f D=%.3e\n",
            mx,i,j,l,d->sc[km],d->n[km],d->p[km],d->phi[km],d->phi_n[km],d->phi_p[km],d->dsc[km]);
        for(int q=-3;q<=3;q++){ long kk=(long)km+q; if(kk<0||kk>=(long)N) continue;
            fprintf(stderr,"        k%+d: r=%.3e s=%.3e phi=%.4f phin=%.4f phip=%.4f\n",q,r[kk],d->sc[kk],d->phi[kk],d->phi_n[kk],d->phi_p[kk]); }
    }
    if(!(r0>tgt)) return r0;
    double rho=1.,al=1.,om=1., rbest=r0; int stall=0, it;
    for(it=1;it<=maxit;it++){
        double rho1=dot(d,rh,r);
        if(fabs(rho1)<1e-300){               /* breakdown: restart shadow */
            #pragma omp parallel for schedule(static) if(N>PAR_MIN)
            for(size_t k=0;k<N;k++){ rh[k]=r[k]; p[k]=0.; v[k]=0.; }
            rho1=dot(d,r,r); rho=al=om=1.;
            if(!(rho1>0.)) break;
        }
        double be=(rho1/rho)*(al/om);
        #pragma omp parallel for schedule(static) if(N>PAR_MIN)
        for(size_t k=0;k<N;k++) p[k]=r[k]+be*(p[k]-om*v[k]);
        precond(d,p,ph); matvec(d,ph,v);
        double rv=dot(d,rh,v); if(fabs(rv)<1e-300) break;
        al=rho1/rv;
        double ss=0.;
        #pragma omp parallel for reduction(+:ss) schedule(static) if(N>PAR_MIN)
        for(size_t k=0;k<N;k++){ r[k]-=al*v[k]; ss+=r[k]*r[k]; }
        if(sqrt(ss)<=tgt){
            #pragma omp parallel for schedule(static) if(N>PAR_MIN)
            for(size_t k=0;k<N;k++) x[k]+=al*ph[k];
            rr=ss; break;
        }
        precond(d,r,sh); matvec(d,sh,t);
        double tt=0.,ts=0.;
        #pragma omp parallel for reduction(+:tt,ts) schedule(static) if(N>PAR_MIN)
        for(size_t k=0;k<N;k++){ tt+=t[k]*t[k]; ts+=t[k]*r[k]; }
        om = tt>0. ? ts/tt : 0.;
        rr=0.;
        #pragma omp parallel for reduction(+:rr) schedule(static) if(N>PAR_MIN)
        for(size_t k=0;k<N;k++){ x[k]+=al*ph[k]+om*sh[k]; r[k]-=om*t[k]; rr+=r[k]*r[k]; }
        double rn=sqrt(rr);
        if(d->verbose>5) fprintf(stderr,"        it %d rn=%.3e om=%.3e al=%.3e\n",it,rn,om,al);
        if(rn<=tgt || om==0.) break;
        if(rn<0.99*rbest){ rbest=rn; stall=0; } else if(++stall>40) break;
        rho=rho1;
    }
    if(it>maxit) it=maxit;
    d->bicg_its+=it; *its=it;
    return sqrt(rr);
}

/* ================================================ unstructured (graph) mode
   Linear algebra on a general symmetric-pattern sparse matrix (CSR: row
   pointer rp, column cj, reverse entry rv, off-diagonal values va, diagonal
   dg).  Used when the device comes from a triangular-prism (or any other
   box-method) mesh.  Same scheme as the tensor path:
     smoother   chunked D-ILU(0) (block Jacobi across contiguous chunks),
     multigrid  greedy aggregation (a root and its free neighbours), piece-
                wise constant (Poisson) or Slotboom-weighted (continuity)
                prolongation, Galerkin P^T W A P, dense LU at the coarsest.
   The aggregation depends only on the graph and is built once per mesh. */
#define GMG_COARSE 160           /* dense LU at or below this many unknowns */

static int g_chunks(const Dev *d, size_t N){
    if(N<(size_t)PAR_MIN||d->nthreads<2) return 1;
    int nc=d->nthreads; if((size_t)nc*4096>N) nc=(int)(N/4096); if(nc<1)nc=1;
    return nc;
}

/* Aggregation of level f by strength-based pairwise matching (as in Notay's
   aggregation AMG): every node joins its strongest free neighbour - the
   geometric coupling w = dual area / length, summed over merged nodes - if
   that coupling is at least GMG_BETA of its strongest one, else it stays
   alone.  GMG_PASSES rounds of matching give aggregates of up to 2^passes
   nodes that follow the strong direction of anisotropic cells (inversion
   layers, thin prism layers) instead of the plain neighbourhood, which on
   such meshes made coarse corrections weak and left smooth errors in the
   continuity solves.  agg[i] = aggregate, returns their number. */
static int GMG_PASSES=3; static double GMG_BETA=0.5;    /* SEMISIM_GPASS / SEMISIM_GBETA override */
static int g_pair(int N, const int *rp, const int *cj, const double *w, int *agg){
    for(int i=0;i<N;i++) agg[i]=-1;
    int na=0;
    for(int i=0;i<N;i++){
        if(agg[i]>=0) continue;
        double mx=0.;
        for(int e=rp[i];e<rp[i+1];e++) if(w[e]>mx) mx=w[e];
        int best=-1; double bw=-1.;
        for(int e=rp[i];e<rp[i+1];e++){
            int j=cj[e];
            if(j==i || agg[j]>=0 || !(w[e]>0.) || w[e]<GMG_BETA*mx) continue;
            if(w[e]>bw){ bw=w[e]; best=j; }
        }
        agg[i]=na; if(best>=0) agg[best]=na;
        na++;
    }
    return na;
}
/* contract a weighted graph by agg (na groups): CSR without self entries */
static int g_contract(int N, const int *rp, const int *cj, const double *w, const int *agg, int na,
                      int **orp, int **ocj, double **ow){
    int *cnt=calloc((size_t)na+1,sizeof(int)), *mem=malloc((size_t)(N>0?N:1)*sizeof(int));
    int *mark=malloc((size_t)(na>0?na:1)*sizeof(int)), *slot=malloc((size_t)(na>0?na:1)*sizeof(int));
    int cap=rp[N]>16?rp[N]:16, nnz=0;
    int *ncj=malloc((size_t)cap*sizeof(int)); double *nw=malloc((size_t)cap*sizeof(double));
    int *nrp=calloc((size_t)na+1,sizeof(int));
    if(!cnt||!mem||!mark||!slot||!ncj||!nw||!nrp){ free(cnt);free(mem);free(mark);free(slot);free(ncj);free(nw);free(nrp); return 0; }
    for(int i=0;i<N;i++) cnt[agg[i]+1]++;
    for(int a=0;a<na;a++) cnt[a+1]+=cnt[a];
    { int *pos=malloc((size_t)(na>0?na:1)*sizeof(int));
      if(!pos){ free(cnt);free(mem);free(mark);free(slot);free(ncj);free(nw);free(nrp); return 0; }
      for(int a=0;a<na;a++) pos[a]=cnt[a];
      for(int i=0;i<N;i++) mem[pos[agg[i]]++]=i;
      free(pos); }
    for(int a=0;a<na;a++) mark[a]=-1;
    for(int I=0;I<na;I++){
        for(int q=cnt[I];q<cnt[I+1];q++){
            int i=mem[q];
            for(int e=rp[i];e<rp[i+1];e++){
                int J=agg[cj[e]]; if(J==I) continue;
                if(mark[J]!=I){
                    if(nnz>=cap){ cap*=2;
                        int *t1=realloc(ncj,(size_t)cap*sizeof(int)); double *t2=realloc(nw,(size_t)cap*sizeof(double));
                        if(!t1||!t2){ free(t1?t1:ncj); free(t2?t2:nw); free(cnt);free(mem);free(mark);free(slot);free(nrp); return 0; }
                        ncj=t1; nw=t2; }
                    mark[J]=I; slot[J]=nnz; ncj[nnz]=J; nw[nnz]=0.; nnz++;
                }
                nw[slot[J]]+=w[e];
            }
        }
        nrp[I+1]=nnz;
    }
    free(cnt); free(mem); free(mark); free(slot);
    *orp=nrp; *ocj=ncj; *ow=nw;
    return 1;
}
static int g_aggregate(const Lev *f, int *agg){
    int N=(int)f->N;
    int *cur=malloc((size_t)N*sizeof(int)), *pa=malloc((size_t)N*sizeof(int));
    if(!cur||!pa){ free(cur); free(pa); return -1; }
    for(int i=0;i<N;i++) agg[i]=i;
    const int *rp=f->rp, *cj=f->cj; const double *w=f->wg;
    int *orp=NULL,*ocj=NULL; double *ow=NULL; int n=N, na=N;
    for(int pass=0;pass<GMG_PASSES && n>1;pass++){
        na=g_pair(n,rp,cj,w,pa);
        for(int i=0;i<N;i++) agg[i]=pa[agg[i]];
        if(pass==GMG_PASSES-1 || na==n) break;
        int *nrp,*ncj; double *nw;
        if(!g_contract(n,rp,cj,w,pa,na,&nrp,&ncj,&nw)){ na=-1; break; }
        free(orp); free(ocj); free(ow);
        orp=nrp; ocj=ncj; ow=nw; rp=orp; cj=ocj; w=ow; n=na;
    }
    free(orp); free(ocj); free(ow); free(cur); free(pa);
    return na;
}

/* coarse pattern of level c from the aggregation of f; member lists and
   the fine-entry -> coarse-entry map */
static int g_coarse_pattern(Lev *f, Lev *c){
    int N=(int)f->N, na=(int)c->N;
    f->mrp=calloc((size_t)na+1,sizeof(int)); f->mem=malloc((size_t)N*sizeof(int));
    f->emap=malloc((size_t)(f->nnz>0?f->nnz:1)*sizeof(int));
    int *mark=malloc((size_t)na*sizeof(int)), *slot=malloc((size_t)na*sizeof(int));
    if(!f->mrp||!f->mem||!f->emap||!mark||!slot){ free(mark); free(slot); return 0; }
    for(int i=0;i<N;i++) f->mrp[f->agg[i]+1]++;
    for(int a=0;a<na;a++) f->mrp[a+1]+=f->mrp[a];
    { int *pos=malloc((size_t)na*sizeof(int)); if(!pos){ free(mark); free(slot); return 0; }
      for(int a=0;a<na;a++) pos[a]=f->mrp[a];
      for(int i=0;i<N;i++) f->mem[pos[f->agg[i]]++]=i;
      free(pos); }
    int cap=f->nnz>16?f->nnz:16, nnz=0;
    int *cj=malloc((size_t)cap*sizeof(int));
    c->rp=calloc((size_t)na+1,sizeof(int));
    if(!cj||!c->rp){ free(mark); free(slot); free(cj); return 0; }
    for(int a=0;a<na;a++) mark[a]=-1;
    for(int I=0;I<na;I++){
        for(int q=f->mrp[I];q<f->mrp[I+1];q++){
            int i=f->mem[q];
            for(int e=f->rp[i];e<f->rp[i+1];e++){
                int J=f->agg[f->cj[e]];
                if(J==I){ f->emap[e]=-1; continue; }
                if(mark[J]!=I){
                    if(nnz>=cap){ cap*=2; int *t=realloc(cj,(size_t)cap*sizeof(int)); if(!t){ free(mark); free(slot); free(cj); return 0; } cj=t; }
                    mark[J]=I; slot[J]=nnz; cj[nnz++]=J;
                }
                f->emap[e]=slot[J];
            }
        }
        c->rp[I+1]=nnz;
    }
    free(mark); free(slot);
    c->cj=cj; c->nnz=nnz;
    c->wg=calloc((size_t)(nnz>0?nnz:1),sizeof(double));
    if(!c->wg) return 0;
    for(int i=0;i<N;i++) for(int e=f->rp[i];e<f->rp[i+1];e++) if(f->emap[e]>=0) c->wg[f->emap[e]]+=f->wg[e];
    c->rv=malloc((size_t)(nnz>0?nnz:1)*sizeof(int));
    if(!c->rv) return 0;
    for(int I=0;I<na;I++) for(int s=c->rp[I];s<c->rp[I+1];s++){
        int J=c->cj[s], r=-1;
        for(int t=c->rp[J];t<c->rp[J+1];t++) if(c->cj[t]==I){ r=t; break; }
        c->rv[s]=r;                              /* the pattern is symmetric: r >= 0 */
    }
    return 1;
}

static int gmg_alloc(Dev *d){
    mg_free(d);
    { const char *e=env_get("SEMISIM_GPASS"); if(e) GMG_PASSES=atoi(e);
      const char *b=env_get("SEMISIM_GBETA"); if(b) GMG_BETA=atof(b); }
    Lev *f=&d->lev[0];
    f->Nx=(int)NN(d); f->Ny=f->Nz=1; f->N=NN(d);
    f->rp=d->grp; f->cj=d->gcol; f->rv=d->grev; f->nnz=d->nE; f->va=d->gval; f->dg=d->A.c;
    f->ilu=d->ilu; f->r=calloc(f->N,8); f->pw=calloc(f->N,8);
    f->wg=malloc((size_t)(d->nE>0?d->nE:1)*sizeof(double));
    if(!f->r||!f->pw||!f->wg) return 0;
    for(int e=0;e<d->nE;e++) f->wg[e]= d->gh[e]>0. ? d->ga[e]/d->gh[e] : 0.;
    int nl=1;
    while(nl<MAXLEV){
        f=&d->lev[nl-1];
        if(f->N<=GMG_COARSE) break;
        f->agg=malloc(f->N*sizeof(int)); if(!f->agg) return 0;
        int na=g_aggregate(f,f->agg);
        if(na<0) return 0;
        if(na<1 || (double)na>0.7*(double)f->N){ free(f->agg); f->agg=NULL; break; }
        Lev *c=&d->lev[nl]; c->N=(size_t)na; c->Nx=na; c->Ny=c->Nz=1; c->own=1;
        if(!g_coarse_pattern(f,c)) return 0;
        c->va=calloc((size_t)(c->nnz>0?c->nnz:1),8); c->dg=calloc(c->N,8);
        c->ilu=calloc(c->N,8); c->x=calloc(c->N,8); c->b=calloc(c->N,8); c->r=calloc(c->N,8);
        c->pw=calloc(c->N,8); c->ph=calloc(c->N,8);
        if(!c->va||!c->dg||!c->ilu||!c->x||!c->b||!c->r||!c->pw||!c->ph) return 0;
        nl++;
    }
    Lev *z=&d->lev[nl-1];
    if(z->N<=4*GMG_COARSE){
        z->LU=calloc(z->N*z->N,8); z->piv=calloc(z->N,sizeof(int));
        if(!z->LU||!z->piv) return 0;
    }
    d->nlev=nl;
    if(d->verbose) fprintf(stderr,"semisim: graph multigrid %d levels, coarsest %zu unknowns\n",nl,z->N);
    return 1;
}

static void gilu_factor(const Dev *d, Lev *v){
    const size_t N=v->N; double *D=v->ilu;
    int nch=g_chunks(d,N);
    #pragma omp parallel for schedule(static,1) if(nch>1)
    for(int c=0;c<nch;c++){
        int k0=(int)(N*(size_t)c/nch), k1=(int)(N*(size_t)(c+1)/nch);
        for(int k=k0;k<k1;k++){
            double dk=v->dg[k];
            for(int e=v->rp[k];e<v->rp[k+1];e++){
                int j=v->cj[e];
                if(j<k && j>=k0 && v->va[e]!=0.) dk-=v->va[e]*v->va[v->rv[e]]/D[j];
            }
            if(!(dk>1e-8*fabs(v->dg[k]))) dk=v->dg[k];
            if(!(dk!=0.)) dk=1.;
            D[k]=dk;
        }
    }
}
static void gilu_apply(const Dev *d, const Lev *v, const double *r, double *z){
    const size_t N=v->N; const double *D=v->ilu;
    int nch=g_chunks(d,N);
    #pragma omp parallel for schedule(static,1) if(nch>1)
    for(int c=0;c<nch;c++){
        int k0=(int)(N*(size_t)c/nch), k1=(int)(N*(size_t)(c+1)/nch);
        for(int k=k0;k<k1;k++){
            double s=r[k];
            for(int e=v->rp[k];e<v->rp[k+1];e++){ int j=v->cj[e]; if(j<k && j>=k0) s-=v->va[e]*z[j]; }
            z[k]=s/D[k];
        }
        for(int k=k1-1;k>=k0;k--){
            double s=0.;
            for(int e=v->rp[k];e<v->rp[k+1];e++){ int j=v->cj[e]; if(j>k && j<k1) s+=v->va[e]*z[j]; }
            z[k]-=s/D[k];
        }
    }
}
static void gmatvec_L(const Dev *d, const Lev *v, const double *x, const double *b, double *y){
    const size_t N=v->N;
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++){
        double s=v->dg[k]*x[k];
        for(int e=v->rp[k];e<v->rp[k+1];e++) s+=v->va[e]*x[v->cj[e]];
        y[k]= b ? b[k]-s : s;
    }
    (void)d;
}
/* rounding floor of the continuity system (see bicgstab_core) */
static double gfloor(const Dev *d, const double *b, const double *x){
    const Lev *v=&d->lev[0]; const size_t N=v->N; double fl=0.;
    #pragma omp parallel for reduction(+:fl) schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++){
        double s=fabs(v->dg[k]*x[k])+fabs(b[k]);
        for(int e=v->rp[k];e<v->rp[k+1];e++) s+=fabs(v->va[e]*x[v->cj[e]]);
        fl+=s*s;
    }
    return fl;
}

static void g_galerkin(const Lev *f, Lev *c, const double *w){
    const int na=(int)c->N;
    #pragma omp parallel for schedule(static) if(c->N>PAR_MIN/8)
    for(int I=0;I<na;I++){
        for(int s=c->rp[I];s<c->rp[I+1];s++) c->va[s]=0.;
        double cc=0.;
        for(int q=f->mrp[I];q<f->mrp[I+1];q++){
            int i=f->mem[q]; double wi= w ? w[i] : 1.;
            cc+=wi*f->dg[i]*f->pw[i];
            for(int e=f->rp[i];e<f->rp[i+1];e++){
                double a=wi*f->va[e]*f->pw[f->cj[e]];
                if(f->emap[e]<0) cc+=a; else c->va[f->emap[e]]+=a;
            }
        }
        int zero = cc==0.;
        for(int s=c->rp[I];s<c->rp[I+1] && zero;s++) if(c->va[s]!=0.) zero=0;
        c->dg[I]= zero ? 1. : cc;               /* identity rows only: keep an identity row */
    }
}
static void g_restrict(const Lev *f, const Lev *c, const double *r, double *bc, const double *w){
    const int na=(int)c->N;
    #pragma omp parallel for schedule(static) if(c->N>PAR_MIN/8)
    for(int I=0;I<na;I++){
        double s=0.;
        for(int q=f->mrp[I];q<f->mrp[I+1];q++){ int i=f->mem[q]; s+= w ? w[i]*r[i] : r[i]; }
        bc[I]=s;
    }
}
static void g_prolong(const Lev *f, const double *xc, double *x){
    const size_t N=f->N;
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t i=0;i<N;i++) x[i]+=MG_ALPHA*f->pw[i]*xc[f->agg[i]];
}
static void g_dense_factor(Lev *v){
    int n=(int)v->N; double *M=v->LU;
    memset(M,0,(size_t)n*n*8);
    for(int k=0;k<n;k++){
        M[(size_t)k*n+k]=v->dg[k];
        for(int e=v->rp[k];e<v->rp[k+1];e++) M[(size_t)k*n+v->cj[e]]+=v->va[e];
    }
    for(int c=0;c<n;c++){
        int p=c; double mx=fabs(M[(size_t)c*n+c]);
        for(int r=c+1;r<n;r++) if(fabs(M[(size_t)r*n+c])>mx){ mx=fabs(M[(size_t)r*n+c]); p=r; }
        v->piv[c]=p;
        if(p!=c) for(int q=0;q<n;q++){ double t=M[(size_t)c*n+q]; M[(size_t)c*n+q]=M[(size_t)p*n+q]; M[(size_t)p*n+q]=t; }
        double dg=M[(size_t)c*n+c]; if(!(fabs(dg)>1e-300)) dg=M[(size_t)c*n+c]=1e-300;
        for(int r=c+1;r<n;r++){
            double f=M[(size_t)r*n+c]/dg; M[(size_t)r*n+c]=f;
            if(f!=0.) for(int q=c+1;q<n;q++) M[(size_t)r*n+q]-=f*M[(size_t)c*n+q];
        }
    }
}
static void g_weights(Dev *d){
    for(int L=0;L<d->nlev-1;L++){
        Lev *f=&d->lev[L], *c=&d->lev[L+1];
        if(d->mg_qsign==0){ for(size_t k=0;k<f->N;k++) f->pw[k]=1.; continue; }
        const int na=(int)c->N;
        #pragma omp parallel for schedule(static) if(c->N>PAR_MIN/8)
        for(int I=0;I<na;I++){
            double mx=PH_NONE;
            for(int q=f->mrp[I];q<f->mrp[I+1];q++){
                int i=f->mem[q]; double p= L==0 ? ph0(d,(size_t)i) : f->ph[i];
                if(p>mx) mx=p;
            }
            c->ph[I]=mx;
            for(int q=f->mrp[I];q<f->mrp[I+1];q++){
                int i=f->mem[q]; double p= L==0 ? ph0(d,(size_t)i) : f->ph[i];
                double e= (p<=0.5*PH_NONE) ? -800. : p-mx;
                f->pw[i]= e<-700. ? 0. : exp(e);
            }
        }
    }
}
static void gmg_setup(Dev *d){
    double t0=wtime();
    g_weights(d);
    for(int L=0;L<d->nlev-1;L++){
        g_galerkin(&d->lev[L],&d->lev[L+1], L==0 ? d->mg_w : NULL);
        gilu_factor(d,&d->lev[L]);
    }
    Lev *z=&d->lev[d->nlev-1];
    if(z->LU) g_dense_factor(z); else gilu_factor(d,z);
    d->t_mg+=wtime()-t0;
}
static void gvcycle(Dev *d, int L, const double *b, double *x){
    Lev *v=&d->lev[L];
    if(mg_off && L==0 && d->nlev>1){ gilu_apply(d,v,b,x); return; }
    if(L==d->nlev-1){
        if(v->LU) dense_solve(v,b,x);
        else {                                     /* coarsest too big for LU: ILU sweeps */
            gilu_apply(d,v,b,x);
            for(int s=0;s<4;s++){ gmatvec_L(d,v,x,b,v->r); gilu_apply(d,v,v->r,v->r);
                                  for(size_t k=0;k<v->N;k++) x[k]+=v->r[k]; }
        }
        return;
    }
    Lev *c=&d->lev[L+1]; size_t N=v->N;
    gilu_apply(d,v,b,x);
    gmatvec_L(d,v,x,b,v->r);
    g_restrict(v,c,v->r,c->b, L==0 ? d->mg_w : NULL);
    gvcycle(d,L+1,c->b,c->x);
    g_prolong(v,c->x,x);
    gmatvec_L(d,v,x,b,v->r);
    gilu_apply(d,v,v->r,v->r);
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++) x[k]+=v->r[k];
}

/* ------------------------------------------------ graph geometry helpers
   Least-squares gradient of a node field over the node's semiconductor
   neighbours: g = M^-1 sum_e w_e (f_b - f_k) dr_e, M = sum_e w_e dr_e dr_e^T,
   w_e = 1/|dr|^2.  glsq holds M^-1 (symmetric: xx xy xz yy yz zz). */
static void g_lsq_setup(Dev *d){
    size_t N=NN(d);
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++){
        double m[6]={0,0,0,0,0,0}; double *o=d->glsq+6*k;
        if(d->kind[k]==K_SEMI) for(int e=d->grp[k];e<d->grp[k+1];e++){
            size_t b=d->gcol[e]; if(d->kind[b]!=K_SEMI) continue;
            double dx=d->gpos[3*b]-d->gpos[3*k], dy=d->gpos[3*b+1]-d->gpos[3*k+1], dz=d->gpos[3*b+2]-d->gpos[3*k+2];
            double w=1./(dx*dx+dy*dy+dz*dz+1e-40);
            m[0]+=w*dx*dx; m[1]+=w*dx*dy; m[2]+=w*dx*dz; m[3]+=w*dy*dy; m[4]+=w*dy*dz; m[5]+=w*dz*dz;
        }
        double tr=m[0]+m[3]+m[5], eps=1e-6*tr+1e-30;
        m[0]+=eps; m[3]+=eps; m[5]+=eps;
        double a=m[0],b=m[1],c=m[2],dd=m[3],e=m[4],f=m[5];
        double A=dd*f-e*e, B=-(b*f-c*e), Cc=b*e-c*dd, D=a*f-c*c, E=-(a*e-b*c), F=a*dd-b*b;
        double det=a*A+b*B+c*Cc;
        if(!(fabs(det)>0.)){ for(int q=0;q<6;q++) o[q]=0.; continue; }
        o[0]=A/det; o[1]=B/det; o[2]=Cc/det; o[3]=D/det; o[4]=E/det; o[5]=F/det;
    }
}
static inline void g_grad(const Dev *d, const double *fld, size_t k, double *g){
    double r[3]={0,0,0};
    if(d->kind[k]==K_SEMI) for(int e=d->grp[k];e<d->grp[k+1];e++){
        size_t b=d->gcol[e]; if(d->kind[b]!=K_SEMI) continue;
        double dx=d->gpos[3*b]-d->gpos[3*k], dy=d->gpos[3*b+1]-d->gpos[3*k+1], dz=d->gpos[3*b+2]-d->gpos[3*k+2];
        double w=(fld[b]-fld[k])/(dx*dx+dy*dy+dz*dz+1e-40);
        r[0]+=w*dx; r[1]+=w*dy; r[2]+=w*dz;
    }
    const double *m=d->glsq+6*k;
    g[0]=m[0]*r[0]+m[1]*r[1]+m[2]*r[2];
    g[1]=m[1]*r[0]+m[3]*r[1]+m[4]*r[2];
    g[2]=m[2]*r[0]+m[4]*r[1]+m[5]*r[2];
}

/* ============================================================ Poisson
   F_k = sum_f eps_f A_f (phi_nb-phi_k)/h + V_k q (p-n+Nd-Na+Nf)
         + A_g [C_ox (V_G' - phi_k) + q_ox]            (oxide gates)
   Newton: (-dF/dphi) dphi = F, SPD; PCG + IC(0); backtracking on ||F/diag||. */
static inline int is_dir(const Dev *d, size_t k){ return d->con_mask[k]!=0; }
/* unstructured-mesh variants (part3g.c) */
static void poisson_core_g(Dev *d, const double *phi, int build, double *F);
static void upd_mob_ref_g(Dev *d, const double *qn_, const double *qp_);
static void mob_display_g(Dev *d);
static void cont_assemble_g(Dev *d, int hole);
static int  float_fix_g(Dev *d, int hole);
static void terminal_flux_g(Dev *d, double *I, double *S);
static void upd_J_g(Dev *d);
static void region_shift_g(Dev *d, const double *dV);
static void ii_update(Dev *d);

static double poisson_eval(Dev *d, const double *phi, const double *Vapp,
                           int build, double *F){
    const int Nx=d->Nx,Ny=d->Ny,Nz=d->Nz; Sten *A=&d->A; size_t N=NN(d);
    const int fdx=(d->models&4096) && g_fdtab && !g_fd_frozen;
    if(d->unstr) poisson_core_g(d,phi,build,F);
    else
    #pragma omp parallel for collapse(2) schedule(static) if(N>PAR_MIN)
    for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++) for(int i=0;i<Nx;i++){
        size_t k=IDX(i,j,l,Nx,Ny);
        if(is_dir(d,k)){
            F[k]=0.;
            if(build){ A->c[k]=1.; A->xm[k]=A->xp[k]=A->ym[k]=A->yp[k]=A->zm[k]=A->zp[k]=0.;
                       d->sc[k]=1.; }
            continue;
        }
        double ek=d->eps[k], pk=phi[k], f=0., dg=0., off[6];
        for(int dir=0;dir<6;dir++){
            size_t kb; double h,ar; off[dir]=0.;
            if(!nbr(d,i,j,l,dir,&kb,&h,&ar)) continue;
            double eb=d->eps[kb], cf=(2.*ek*eb/(ek+eb))*ar/h;
            f+=cf*(phi[kb]-pk); dg+=cf;
            if(!is_dir(d,kb)) off[dir]=-cf;
        }
        double vol=volume(d,i,j,l);
        if(d->kind[k]==K_SEMI){
            const Mat *m=&d->mats[d->mat_idx[k]];
            double n=nK(d,k,pk,d->phi_n[k]), p=pK(d,k,pk,d->phi_p[k]), dnp=(n+p)/m->VT;
            if(fdx){ double a,b; np_fd(d,k,pk,d->phi_n[k],d->phi_p[k],&n,&p,&a,&b); dnp=a-b; }   /* (Fermi-Dirac: exact) */
            if(ion_node(d,k)){                    /* incompletely ionised dopants */
                double Np,dNp,Nm,dNm; ion_eval(d,k,n,p,&Np,&dNp,&Nm,&dNm);
                f +=vol*Q*(p-n+Np-Nm+d->Nf[k]);
                dg+=vol*Q*(dnp-dNp+dNm);
            } else {
                f +=vol*Q*(p-n+d->Nd[k]-d->Na[k]+d->Nf[k]);
                dg+=vol*Q*dnp;
            }
            if(d->tr_rp && d->tr_rp[k]<d->tr_rp[k+1]){       /* charge in deep traps */
                double rho,drho; trap_rho_psi(d,k,n,p,m->VT,&rho,&drho);
                f+=vol*Q*rho; dg-=vol*Q*drho;
            }
        } else f+=vol*Q*d->Nf[k];
        F[k]=f;
        if(build){
            A->c[k]=dg; A->xm[k]=off[0]; A->xp[k]=off[1]; A->ym[k]=off[2];
            A->yp[k]=off[3]; A->zm[k]=off[4]; A->zp[k]=off[5]; d->sc[k]=dg;
        }
    }
    for(int r=0;r<d->n_rob;r++){
        size_t k=d->rob_k[r]; int c=d->rob_c[r]; const Con *cn=&d->cons[c];
        double Cox=EPS_OX/(cn->tox>0.?cn->tox:10e-9);
        double pm = cn->phi_m>0. ? cn->phi_m : d->Cref;
        double VG = Vapp[c]+d->Cref-pm;
        F[k]+=d->rob_A[r]*(Cox*(VG-phi[k])+cn->qox);
        if(build){ A->c[k]+=Cox*d->rob_A[r]; d->sc[k]=A->c[k]; }
    }
    double ss=0.;
    #pragma omp parallel for reduction(+:ss) schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++){ double r=F[k]/d->sc[k]; ss+=r*r; }
    return sqrt(ss);
}

static int poisson_newton(Dev *d, const double *Vapp, double ntol, int maxit){
    size_t N=NN(d);
    double *dx=d->sol, *tr=d->wk[4], *Ft=d->wk[5];
    for(int it=0;it<maxit;it++){
        d->newton_its++;
        double f0=poisson_eval(d,d->phi,Vapp,1,d->rhs);
        if(!(f0>0.)) return f0==0.;
        memset(dx,0,N*sizeof(double));
        d->mg_w=NULL; d->mg_qsign=0;
        pcg(d,d->rhs,dx,d->max_iter_p>0?d->max_iter_p:2000,d->pcg_rtol);
        double dm=0.;
        #pragma omp parallel for reduction(max:dm) schedule(static) if(N>PAR_MIN)
        for(size_t k=0;k<N;k++){ double a=fabs(dx[k]); if(a>dm) dm=a; }
        if(dm!=dm) return 0;
        if(dm<ntol){
            #pragma omp parallel for schedule(static) if(N>PAR_MIN)
            for(size_t k=0;k<N;k++) d->phi[k]+=dx[k];
            return 1;
        }
        double lam=1.; int lsok=0;
        for(int ls=0;ls<40;ls++){
            #pragma omp parallel for schedule(static) if(N>PAR_MIN)
            for(size_t k=0;k<N;k++) tr[k]=d->phi[k]+lam*dx[k];
            double f1=poisson_eval(d,tr,Vapp,0,Ft);
            if(f1<=(1.-1e-4*lam)*f0){ lsok=1; break; }
            lam*=0.5;
        }
        /* No real decrease along the Newton direction: the residual is at
           round-off, or the Jacobian disagrees with it (a density at its
           overflow cap, where the true derivative is 0; a linear solve that
           failed).  Only the first is convergence: a collapsed step (lam ~
           1e-12, passed on round-off) met the lam*dm test below and let a
           4H-SiC PiN back from -1200 V "converge" with p = 1e59. */
        if(!lsok){
            if(d->verbose>4) fprintf(stderr,"      newton it=%d f0=%.3e dm=%.3e: no descent\n",it,f0,dm);
            return f0<=ntol;
        }
        memcpy(d->phi,tr,N*sizeof(double));
        if(d->verbose>4) fprintf(stderr,"      newton it=%d f0=%.3e dm=%.3e lam=%.3e\n",it,f0,dm,lam);
        if(lam*dm<ntol) return lam>=1e-6 || f0<=ntol;
    }
    return 0;
}

/* ======================================================= carriers */
static void rebuild_np(Dev *d){
    size_t N=NN(d); const int fdx=(d->models&4096) && g_fdtab && !g_fd_frozen;
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++){
        if(d->kind[k]!=K_SEMI){ d->n[k]=d->p[k]=0.; continue; }
        d->n[k]=nK(d,k,d->phi[k],d->phi_n[k]);
        d->p[k]=pK(d,k,d->phi[k],d->phi_p[k]);
        if(fdx){                                  /* (Fermi-Dirac: the exact densities, their factors with them) */
            const Mat *m=MK(d,k); double a,b;
            np_fd(d,k,d->phi[k],d->phi_n[k],d->phi_p[k],&d->n[k],&d->p[k],&a,&b);
            d->fdn[k]=fd_lngam(d->n[k]/m->Nc); d->fdp[k]=fd_lngam(d->p[k]/m->Nv);
        }
    }
}

/* ================================================ fluxes and currents
   Current (A) through face a->b of area ar, split into electron/hole parts;
   S* return the magnitude scale (sum of the two SG terms). */
static inline int face_axis(const Dev *d, size_t ka, size_t kb){
    size_t df = ka<kb ? kb-ka : ka-kb;
    return df==1 ? 0 : (df==(size_t)d->Nx ? 1 : 2);
}
static inline void face_flux(const Dev *d, size_t ka, size_t kb, double h, double ar,
                             double *Jn, double *Jp, double *Sn, double *Sp){
    const Mat *ma=&d->mats[d->mat_idx[ka]], *mb=&d->mats[d->mat_idx[kb]];
    double VT=ma->VT, dps=(d->phi[kb]-d->phi[ka])/VT; (void)mb;
    double Dn=dps+dlnc(d,ka,kb), Dp=dps-dlnv(d,ka,kb);
    int ax=face_axis(d,ka,kb); size_t kl= ka<kb ? ka : kb;
    double gn=Q*ar*(double)d->fmu[ax][kl]*VT/h;
    double gp=Q*ar*(double)d->fmu[3+ax][kl]*VT/h;
    double a1=gn*d->n[kb]*B(Dn), a2=gn*d->n[ka]*B(-Dn);
    double b1=gp*d->p[ka]*B(Dp), b2=gp*d->p[kb]*B(-Dp);
    *Jn=a1-a2; *Jp=b1-b2; *Sn=a1+a2; *Sp=b1+b2;
}

/* Mobility. Node arrays mu_n/mu_p hold the doping-dependent low-field value
   during a solve. Each SG edge gets its own mobility, saturated
   (Caughey-Thomas) by a driving force derived from carrier heating: the
   Joule power per carrier is J.E, and J = -q mu c grad(phi_c), so the local
   equivalent field is F^2 = (-grad phi_c).E, i.e. along an edge
       F = sqrt(max(0, d phi_c * d psi)) / h        (c = n or p).
   Drift (d phi_c = d psi): F = |E|. Forward-biased or high-low junctions,
   where drift and diffusion balance (d phi_c ~ 0): F ~ 0, so built-in fields
   do not throttle injection. Pure diffusion (d psi ~ 0): F ~ 0, so diffusing
   minority carriers are not "heated". Diffusion against a retarding field
   (product < 0): F = 0. This is the local limit of the energy-balance model. */
/* Driving field of an edge for velocity saturation: carriers are heated by
   the field only as far as they actually drift along it, so
       F = min(|d phi_c|, |d psi|)/h   if d phi_c and d psi have equal sign,
       F = 0                           otherwise.
   Drift (d phi_c = d psi): F = |E|. Near-equilibrium junctions (d phi_c ~ 0,
   drift balanced by diffusion): F ~ 0, so built-in fields do not throttle
   injection. Pure diffusion (d psi ~ 0): F ~ 0 (no heating of diffusing
   minority carriers). Against a retarding field: F = 0. Piecewise linear in
   both potentials, so it stays well conditioned inside the Gummel loop. */
/* Velocity-saturation driving field on an edge: the harmonic mean of the
   quasi-Fermi and electrostatic potential drops when both push the carrier
   the same way, else 0.  Equals the field in drift-dominated channels
   (dq = dpsi), -> 0 at equilibrium (dq -> 0, no built-in-field artefact), and
   is smooth where dq ~ dpsi (a min() switches branch there between Gummel
   iterations and stalls the iteration in saturated channels). */
static inline double heat_field(double dq, double dps, double h){
    if(dq*dps<=0.) return 0.;
    double a=fabs(dq), b=fabs(dps);
    return 2.*a*b/((a+b)*h);
}
/* its partial derivatives by dq and dps */
static inline void heat_field_d(double dq, double dps, double h, double *fq, double *fs){
    if(dq*dps<=0.){ *fq=*fs=0.; return; }
    double a=fabs(dq), b=fabs(dps), w=2./((a+b)*(a+b)*h);
    *fq=(dq>0.?1.:-1.)*w*b*b; *fs=(dps>0.?1.:-1.)*w*a*a;
}
/* When set (the coupled Newton), upd_mob_ref also stores the velocity-
   saturation mobility's derivatives of every edge (k, k + e_ax), at k:
   [(4 ax + 0..3) N + k] = d mu_n / d dqn, d mu_n / d dpsi, d mu_p / d dqp,
   d mu_p / d dpsi (dq: the quasi-Fermi potential difference along the edge,
   upper minus lower node; dpsi the same of psi). */
static double *g_dmu = NULL;
static void mob0_init(Dev *d){
    size_t N=NN(d);
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++){
        if(d->kind[k]!=K_SEMI){ d->mu_n[k]=d->mu_p[k]=0.; continue; }
        const Mat *m=MK(d,k); double Nt=d->Nd[k]+d->Na[k];
        d->mu_n[k]=mob_low(m,Nt,0); d->mu_p[k]=mob_low(m,Nt,1);
    }
}
/* Face mobilities from phi (current iterate) and the quasi-Fermi REFERENCE
   potentials qn/qp. During a Gummel solve the reference is frozen, so the
   Gummel map is a pure function of phi (needed by Anderson acceleration and
   free of the neutrally-stable lagged-mobility mode of saturated channels);
   an outer loop (mob_polish) updates the reference to self-consistency. */
/* Lombardi surface mobility (Lombardi et al. 1988, Sentaurus parameters,
   cm units):  1/mu = 1/mu_b + D/mu_ac + D/mu_sr,  D = exp(-d/10 nm),
     mu_ac = B/F + C N^lambda / (F^(1/3) (T/300))   (surface phonons)
     mu_sr = delta / F^2                            (surface roughness)
   F = field normal to the edge (V/cm): the potential gradient along the two
   axes perpendicular to it, taken inside the semiconductor only (one-sided
   at an interface - the field in the oxide is not the channel field). */
#define LB_LCRIT 1e-8
static inline double grad_semi(const Dev *d, int i, int j, int l, int ax){
    size_t k=IDX(i,j,l,d->Nx,d->Ny), km=0,kp=0; double hm=1.,hp=1.,ar;
    int a = nbr(d,i,j,l,2*ax,&km,&hm,&ar) && d->kind[km]==K_SEMI;
    int b = nbr(d,i,j,l,2*ax+1,&kp,&hp,&ar) && d->kind[kp]==K_SEMI;
    if(a&&b) return (d->phi[kp]-d->phi[km])/(hm+hp);
    if(b) return (d->phi[kp]-d->phi[k])/hp;
    if(a) return (d->phi[k]-d->phi[km])/hm;
    return 0.;
}
/* a nodal field at the point P (m) of the tensor mesh: trilinear over the
   semiconductor nodes of the cell around it (P clamped to the domain);
   0 when none of them is a semiconductor */
static int fld_at(const Dev *d, const double *f, const double P[3], double *out){
    const double *c[3]={d->xs,d->ys,d->zs}; const int n[3]={d->Nx,d->Ny,d->Nz};
    int i0[3]; double w[3];
    for(int a=0;a<3;a++){
        const int N=n[a]; const double p=P[a];
        if(N<2 || p<=c[a][0]){ i0[a]=0; w[a]=0.; continue; }
        if(p>=c[a][N-1]){ i0[a]=N-2; w[a]=1.; continue; }
        int lo=0, hi=N-1;
        while(hi-lo>1){ int m=(lo+hi)/2; if(c[a][m]<=p) lo=m; else hi=m; }
        i0[a]=lo; w[a]=(p-c[a][lo])/(c[a][lo+1]-c[a][lo]);
    }
    double s=0., ws=0.;
    for(int q=0;q<8;q++){
        const int di=q&1, dj=(q>>1)&1, dl=(q>>2)&1;
        const int ii=i0[0]+di, jj=i0[1]+dj, ll=i0[2]+dl;
        if(ii>=d->Nx || jj>=d->Ny || ll>=d->Nz) continue;
        const double ww=(di?w[0]:1.-w[0])*(dj?w[1]:1.-w[1])*(dl?w[2]:1.-w[2]);
        if(!(ww>0.)) continue;
        const size_t k=IDX(ii,jj,ll,d->Nx,d->Ny);
        if(d->kind[k]!=K_SEMI) continue;
        s+=ww*f[k]; ws+=ww;
    }
    if(!(ws>1e-12)) return 0;
    *out=s/ws; return 1;
}
static inline double fnorm2(const Dev *d, int i, int j, int l, int ax){
    double g1=grad_semi(d,i,j,l,(ax+1)%3), g2=grad_semi(d,i,j,l,(ax+2)%3);
    return g1*g1+g2*g2;
}
/* invC: 1/mu of further surface terms (Coulomb), (cm^2/Vs)^-1, weighted by
   D with the others */
static inline double lombardi(const Mat *m, double mub, double Fv, double Nt, double Dw, int hole,
                              double invC){
    double F=Fv*1e-2; if(F<1.) F=1.;                       /* V/cm */
    double N=Nt*1e-6; if(N<1.) N=1.;                       /* cm^-3 */
    double Bc=hole?m->lbB_p:m->lbB_n, Cc=hole?m->lbC_p:m->lbC_n;
    double Lc=hole?m->lbL_p:m->lbL_n, Dc=hole?m->lbD_p:m->lbD_n, Ec=hole?m->lbE_p:m->lbE_n;
    double muac=Bc/F+Cc*pow(N,Lc)/(cbrt(F)*(m->T/300.));
    double musr= Ec>0. ? 1./(F*F/Dc+F*F*F/Ec) : Dc/(F*F);
    return 1./(1./mub+Dw*1e4*(1./muac+1./musr+invC));      /* cm^2/Vs -> m^2/Vs */
}
/* n_trans (cm^-3) of the Coulomb term against the acceptor doping N_A
   (cm^-3): Uhnevionak 2015, Table 5 (4H-SiC MOSFETs: 2.8e16, 8e16, 2.5e17,
   1.55e18 at 1e15, 1e16, 5e16, 5e17), log-log interpolation, clamped */
static double ntrans_sic(double NA){
    static const double a[4]={1e15,1e16,5e16,5e17}, t[4]={2.8e16,8e16,2.5e17,1.55e18};
    if(!(NA>a[0])) return t[0];
    if(NA>=a[3]) return t[3];
    int q=0; while(NA>a[q+1]) q++;
    return t[q]*pow(t[q+1]/t[q],log(NA/a[q])/log(a[q+1]/a[q]));
}
/* 1/mu_C, (cm^2/Vs)^-1, of electrons at density n (m^-3) in a normal field
   Fv (V/m) near an interface holding NC charges per m^2, acceptor doping
   NA (m^-3); 0 without interface charge or normal field */
static inline double coul_inv(const Mat *m, double Fv, double n, double NC, double NA){
    double F=Fv*1e-2, r=NC*1e-4/m->lbc_N0;
    if(!(r>0.) || !(F>0.)) return 0.;
    double f=1.-exp(-pow(F/m->lbc_E0,m->lbc_gam));
    if(!(f>0.)) return 0.;
    double s=pow(n*1e-6/(ntrans_sic(NA*1e-6)*pow(r,m->lbc_e1)),m->lbc_nu);
    return pow(r,m->lbc_e2)*f/(m->lbc_mu1*(m->T/300.)*(1.+s));
}
/* N_C seen by the edge k-kp: the interface charge of the nearest interface
   of either node (-1 = none within reach) */
static inline double coul_NC(const Dev *d, size_t k, size_t kp){
    int a=d->qi[k], b=d->qi[kp];
    if(a>=0 && b>=0) return 0.5*(d->if_NC[a]+d->if_NC[b]);
    return a>=0 ? d->if_NC[a] : (b>=0 ? d->if_NC[b] : 0.);
}
static void upd_mob_ref(Dev *d, const double *qn_, const double *qp_){
    const int Nx=d->Nx,Ny=d->Ny,Nz=d->Nz;
    const int sat = (d->models&4)!=0, lb = (d->models&16)!=0;
    if(lb && d->lbc) coul_update(d,qn_,qp_);
    #pragma omp parallel for collapse(2) schedule(static) if(NN(d)>PAR_MIN)
    for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++) for(int i=0;i<Nx;i++){
        size_t k=IDX(i,j,l,Nx,Ny);
        for(int ax=0;ax<3;ax++){
            size_t kp; double h,ar;
            if(d->kind[k]!=K_SEMI || !nbr(d,i,j,l,2*ax+1,&kp,&h,&ar) || d->kind[kp]!=K_SEMI){
                d->fmu[ax][k]=0.; d->fmu[3+ax][k]=0.; continue;
            }
            const Mat *m=MK(d,k);
            double mn=0.5*(d->mu_n[k]+d->mu_n[kp]), mp=0.5*(d->mu_p[k]+d->mu_p[kp]);
            if(ax==d->caxis){                      /* along the c-axis: mu_par */
                if(m->ani_n>0.) mn*=m->ani_n;
                if(m->ani_p>0.) mp*=m->ani_p;
            }
            if(lb && m->lb_on){
                double Dw=exp(-0.5*(d->qd[k]+d->qd[kp])/LB_LCRIT);
                if(Dw>1e-8){
                    int ip=i+(ax==0), jp=j+(ax==1), lp=l+(ax==2);
                    double F=sqrt(0.5*(fnorm2(d,i,j,l,ax)+fnorm2(d,ip,jp,lp,ax)));
                    double Nt=0.5*(d->Nd[k]+d->Na[k]+d->Nd[kp]+d->Na[kp]), ic=0.;
                    if(d->lbc && m->lbc_on){          /* Coulomb, n from the reference */
                        double nn=0.5*(nK(d,k,d->phi[k],qn_[k])+nK(d,kp,d->phi[kp],qn_[kp]));
                        ic=coul_inv(m,F,nn,coul_NC(d,k,kp),0.5*(d->Na[k]+d->Na[kp]));
                    }
                    if(m->lb_on&1) mn=lombardi(m,mn,F,Nt,Dw,0,ic);
                    if(m->lb_on&2) mp=lombardi(m,mp,F,Nt,Dw,1,0.);
                }
            }
            if(d->smu && !d->unstr){                /* 0.3.1: strain (piezoresistance) */
                size_t N_=NN(d);
                mn*=0.5*((double)d->smu[ax*N_+k]+(double)d->smu[ax*N_+kp]);
                mp*=0.5*((double)d->smu[(3+ax)*N_+k]+(double)d->smu[(3+ax)*N_+kp]);
            }
            /* velocity saturation, tapered off in the barrier region of a
               metal contact (te_vsat_w): emitted carriers cross it hot */
            double wv = sat ? te_vsat_w(d,k,kp,NULL,ax) : 0.;
            if(wv>0.){
                double dps=d->phi[kp]-d->phi[k];
                double Fn=heat_field(qn_[kp]-qn_[k],dps,h), Fp=heat_field(qp_[kp]-qp_[k],dps,h);
                double sn=mob_hf(mn,Fn,m->vsat_n,m->beta_n), sp=mob_hf(mp,Fp,m->vsat_p,m->beta_p);
                if(g_dmu){
                    size_t N=NN(d); double fq,fs;
                    double en=wv*mob_hf_dE(mn,Fn,m->vsat_n,m->beta_n), ep=wv*mob_hf_dE(mp,Fp,m->vsat_p,m->beta_p);
                    heat_field_d(qn_[kp]-qn_[k],dps,h,&fq,&fs);
                    g_dmu[(4*ax)*N+k]=en*fq; g_dmu[(4*ax+1)*N+k]=en*fs;
                    heat_field_d(qp_[kp]-qp_[k],dps,h,&fq,&fs);
                    g_dmu[(4*ax+2)*N+k]=ep*fq; g_dmu[(4*ax+3)*N+k]=ep*fs;
                }
                mn+=wv*(sn-mn); mp+=wv*(sp-mp);
            }
            d->fmu[ax][k]=(mu_t)mn; d->fmu[3+ax][k]=(mu_t)mp;
        }
    }
}
/* Fermi-Dirac statistics: the degeneracy factors of the present densities
   (lagged like the mobility: refreshed wherever it is) */
static double fd_dlng(double u, double scale){              /* d(ln gamma)/d(density), u = density / scale */
    if(!(u>0.)) return -1./(sqrt(8.)*scale);
    if(u<1e-8) return -1./(sqrt(8.)*scale);
    double D, eta=fd_inv(u); fd_F12(eta,&D);
    return (1.-u/D)/(u*scale);
}
static void fd_update(Dev *d){
    size_t N=NN(d);
    if(!(d->models&4096)){ if(d->fdd){ free(d->fdd); d->fdd=NULL; } return; }
    if(g_fd_frozen || !fd_init()) return;
    if(!d->fdd){ d->fdd=(double*)calloc(2*N,sizeof(double)); if(!d->fdd) return; }
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++){
        if(d->kind[k]!=K_SEMI){ d->fdn[k]=d->fdp[k]=0.; d->fdd[2*k]=d->fdd[2*k+1]=0.; continue; }
        const Mat *m=MK(d,k);
        double sn=m->Nc, sp=m->Nv, un=d->n[k]/sn, up=d->p[k]/sp;   /* (n = N_c F_1/2(eta), eta with qcn) */
        d->fdn[k]=fd_lngam(un); d->fdp[k]=fd_lngam(up);
        d->fdd[2*k]=fd_dlng(un,sn); d->fdd[2*k+1]=fd_dlng(up,sp);
    }
}
static void upd_mob(Dev *d){
    fd_update(d);
    if(d->unstr){ upd_mob_ref_g(d,d->phi_n,d->phi_p); return; }
    if(d->verbose>2 && (d->models&4)){
        /* diagnostic: largest relative change of an edge mobility vs last call */
        const int Nx=d->Nx,Ny=d->Ny,Nz=d->Nz; size_t N=NN(d);
        mu_t *old=(mu_t*)malloc(6*N*sizeof(mu_t));
        for(int q=0;q<6;q++) memcpy(old+q*N,d->fmu[q],N*sizeof(mu_t));
        upd_mob_ref(d,d->phi_n,d->phi_p);
        double mx=0; size_t km=0; int qm=0;
        for(int q=0;q<6;q++) for(size_t k=0;k<N;k++){
            double a=d->fmu[q][k], b=old[q*N+k]; if(a<=0) continue;
            double w = q<3 ? d->n[k] : d->p[k];
            if(w<1e-6*(d->n[k]+d->p[k]+fabs(d->Nd[k]-d->Na[k]))) continue;
            double r=fabs(a-b)/a; if(r>mx){ mx=r; km=k; qm=q; }
        }
        int i,j,l; unidx(d,km,&i,&j,&l);
        size_t kp = km + (qm%3==0 ? 1 : (qm%3==1 ? (size_t)Nx : (size_t)Nx*Ny));
        fprintf(stderr,"    mob change %.3e at (%d,%d,%d) %s-edge %c: dphi=%.4e dqf=%.4e n=%.2e mu=%.1f\n",
            mx,i,j,l,(qm%3==0?"x":(qm%3==1?"y":"z")),qm<3?'n':'p',
            kp<N? d->phi[kp]-d->phi[km]:0., kp<N? (qm<3? d->phi_n[kp]-d->phi_n[km] : d->phi_p[kp]-d->phi_p[km]):0.,
            d->n[km], d->fmu[qm][km]*1e4);
        free(old); (void)Nz;
        return;
    }
    upd_mob_ref(d,d->phi_n,d->phi_p);
}
/* display mobility: mean of the adjacent edge mobilities (call after solve);
   in a hexagonal crystal the value across the c-axis (the material data) */
static void mob_display(Dev *d){
    if(d->unstr){ mob_display_g(d); return; }
    const int Nx=d->Nx,Ny=d->Ny,Nz=d->Nz;
    #pragma omp parallel for collapse(2) schedule(static) if(NN(d)>PAR_MIN)
    for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++) for(int i=0;i<Nx;i++){
        size_t k=IDX(i,j,l,Nx,Ny);
        if(d->kind[k]!=K_SEMI) continue;
        double sn=0.,sp=0.; int c=0;
        for(int dir=0;dir<6;dir++){
            size_t kb; double h,ar;
            if(!nbr(d,i,j,l,dir,&kb,&h,&ar) || d->kind[kb]!=K_SEMI) continue;
            size_t kl= k<kb?k:kb; int ax=dir/2;
            double fn=d->fmu[ax][kl], fp=d->fmu[3+ax][kl];
            if(ax==d->caxis){                         /* shown across the c-axis */
                const Mat *m=MK(d,kl);
                if(m->ani_n>0.) fn/=m->ani_n;
                if(m->ani_p>0.) fp/=m->ani_p;
            }
            sn+=fn; sp+=fp; c++;
        }
        if(c){ d->wk[0][k]=sn/c; d->wk[1][k]=sp/c; }
        else { d->wk[0][k]=d->mu_n[k]; d->wk[1][k]=d->mu_p[k]; }
    }
    size_t N=NN(d);
    for(size_t k=0;k<N;k++) if(d->kind[k]==K_SEMI){ d->mu_n[k]=d->wk[0][k]; d->mu_p[k]=d->wk[1][k]; }
}

/* Transient storage of node k (not a contact node): the BDF time derivative
   vol (a0 c + a1 c_0 + a2 c_1)/dt of the carrier being solved, its implicit
   part on the diagonal, the history on the right-hand side. */
static inline void tr_store(const Dev *d, size_t k, int hole, double vol, double *dg, double *b){
    double cs=vol/d->tr_dt; const int q=hole?4:3;
    *dg+=cs*d->tr_a[0];
    double h=d->tr_a[1]*d->tr_x[0][q][k];
    if(d->tr_a[2]!=0.) h+=d->tr_a[2]*d->tr_x[1][q][k];
    *b-=cs*h;
}
/* the same in the balance of a floating block (float_fix): the storage at
   density c and its derivative c d/dc */
static inline void tr_store_bal(const Dev *d, size_t k, int hole, double vol, double c, double *G, double *dG){
    double cs=vol/d->tr_dt; const int q=hole?4:3;
    double h=d->tr_a[1]*d->tr_x[0][q][k];
    if(d->tr_a[2]!=0.) h+=d->tr_a[2]*d->tr_x[1][q][k];
    *G+=cs*(d->tr_a[0]*c+h); *dG+=cs*d->tr_a[0]*c;
}

/* Scaled SG continuity. Electrons (hole=0), holes (hole=1).
   Row a (unscaled):  sum_b [self_ab c_a - nb_ab c_b] + V_a dR c_a = V_a (dR c_a0 - R_a)
     electrons: D = dphi/VT + d(lnc), self = g B(-D), nb = g B(D)
     holes:     D = dphi/VT - d(lnv), self = g B(D),  nb = g B(-D)
   Unknown u = c/s with s = current iterate; row scaled by 1/(diag s_a). */
static void cont_assemble(Dev *d, int hole){
    if(d->unstr){ cont_assemble_g(d,hole); return; }
    const int Nx=d->Nx,Ny=d->Ny,Nz=d->Nz; Sten *A=&d->A;
    const double *car = hole? d->p : d->n;
    #pragma omp parallel for collapse(2) schedule(static) if(NN(d)>PAR_MIN)
    for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++) for(int i=0;i<Nx;i++){
        size_t k=IDX(i,j,l,Nx,Ny);
        if(d->kind[k]!=K_SEMI || car_fix(d,k)){
            A->c[k]=1.; A->xm[k]=A->xp[k]=A->ym[k]=A->yp[k]=A->zm[k]=A->zp[k]=0.;
            d->rhs[k]=(d->kind[k]==K_SEMI)?1.:0.; d->sc[k]=(d->kind[k]==K_SEMI)?car[k]:0.;
            d->dsc[k]=0.;   /* identity rows carry no flux: excluded from coarse levels */
            continue;
        }
        const Mat *ma=&d->mats[d->mat_idx[k]];
        double VT=ma->VT, sk=fmax(car[k],NFLOOR), dg=0., b=0., off[6];
        for(int dir=0;dir<6;dir++){
            size_t kb; double h,ar; off[dir]=0.;
            if(!nbr(d,i,j,l,dir,&kb,&h,&ar) || d->kind[kb]!=K_SEMI) continue;
            double D=(d->phi[kb]-d->phi[k])/VT + (hole ? -dlnv(d,k,kb) : dlnc(d,k,kb));
            size_t kl= k<kb ? k : kb;
            double g=ar*(double)d->fmu[(hole?3:0)+dir/2][kl]*VT/h;
            double self = hole ? g*B(D)  : g*B(-D);
            double nb   = hole ? g*B(-D) : g*B(D);
            dg+=self;
            if(car_fix(d,kb)) b+=nb*car[kb];
            else off[dir]=-nb*fmax(car[kb],NFLOOR);
        }
        double R,dRn,dRp; recombKc(d,k,hole,d->n[k],d->p[k],&R,&dRn,&dRp);
        double dR = hole?dRp:dRn; if(dR<0.) dR=0.;
        double vol=volume(d,i,j,l);
        dg+=vol*dR; b+=vol*(dR*car[k]-R);
        dg+=d->tk[k]; b+=d->tg[k];                 /* gate tunnelling: sink tk*c - tg */
        b+=d->gii[k];                              /* impact ionisation (pairs) */
        if(d->tr_on && !d->con_mask[k]) tr_store(d,k,hole,vol,&dg,&b);   /* transient: storage */
        double w=1./(dg*sk);
        A->c[k]=1.; A->xm[k]=off[0]*w; A->xp[k]=off[1]*w; A->ym[k]=off[2]*w;
        A->yp[k]=off[3]*w; A->zm[k]=off[4]*w; A->zp[k]=off[5]*w;
        d->rhs[k]=b*w; d->sc[k]=sk; d->dsc[k]=dg*sk;
    }
    d->mg_w=d->dsc; d->mg_qsign= hole ? -1 : 1;
}

/* c_new = s*u -> quasi-Fermi potential (clamped to the terminal range).
   Stores the change in dq; returns the max weighted |change| (weight 1 for a
   carrier >= 1e-3 of n+p+|Nd-Na|, linear down to 1e-3 at 1e-6, 0 below).
   Trace carriers are left to the separate terminal-current test. */
static double cont_update(Dev *d, int hole, double *dq, double lo, double hi){
    size_t N=NN(d); double dmax=0.;
    #pragma omp parallel for reduction(max:dmax) schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++){
        if(d->kind[k]!=K_SEMI || car_fix(d,k)){ dq[k]=0.; continue; }
        const Mat *m=&d->mats[d->mat_idx[k]];
        double u=d->sol[k];
        if(!(u>1e-30)) u=1e-30; else if(u>1e30) u=1e30;
        double c=d->sc[k]*u, qn;
        if(hole){ qn=d->phi[k]+m->VT*(log(c)-lnvK(d,k)); }
        else    { qn=d->phi[k]-m->VT*(log(c)-lncK(d,k)); }
        if(qn<lo) qn=lo; else if(qn>hi) qn=hi;
        double *qf = hole? d->phi_p : d->phi_n;
        double ch=qn-qf[k]; qf[k]=qn; dq[k]=ch;
        double cn = hole ? pK(d,k,d->phi[k],qn) : nK(d,k,d->phi[k],qn);
        if(hole) d->p[k]=cn; else d->n[k]=cn;
        /* convergence weight: 1 where the carrier is >= 1e-3 of the local
           charge scale, falling linearly to 1e-3 at 1e-6 and 0 below: a
           trace carrier barely touches the electrostatics, while its
           current contribution is tested by the terminal-current check. */
        double scale=d->n[k]+d->p[k]+fabs(d->Nd[k]-d->Na[k]);
        double r = scale>0. ? cn/scale : 0.;
        if(r>1e-6){ double w = r>=1e-3 ? 1. : r*1e3, a=w*fabs(ch); if(a>dmax) dmax=a; }
    }
    if(d->verbose>2){
        size_t kx=0; double mx=-1;
        for(size_t k=0;k<N;k++){ if(d->kind[k]!=K_SEMI||car_fix(d,k)) continue;
            const Mat *m=&d->mats[d->mat_idx[k]]; double cc=hole?d->p[k]:d->n[k];
            if(cc>1e-6*(d->n[k]+d->p[k]+fabs(d->Nd[k]-d->Na[k])) && fabs(dq[k])>mx){ mx=fabs(dq[k]); kx=k; } (void)m; }
        int i,j,l; unidx(d,kx,&i,&j,&l);
        fprintf(stderr,"    %s max dq=%.3e at (%d,%d,%d) n=%.3e p=%.3e phi=%.4f phin=%.4f phip=%.4f\n",
            hole?"p":"n",mx,i,j,l,d->n[kx],d->p[kx],d->phi[kx],d->phi_n[kx],d->phi_p[kx]);
    }
    return dmax;
}

/* Floating majority-carrier regions.  A connected region where carrier c
   is the majority and that no carrier contact reaches (the n- base of a
   blocking thyristor or of an IGBT with its gate off, an inversion layer
   without source/drain) talks to the rest of the device only through
   exponentially small junction currents.  Its uniform quasi-Fermi shift is
   then the near-null mode of the continuity system and the iterative solve
   leaves it at round-off noise (the Gummel loop never settles).  After each
   solve every such block is rescaled uniformly, c -> lambda*c, so that its
   exact global balance holds - net outflow through its boundary plus
   recombination inside = 0 - a scalar equation whose terms are all
   evaluated directly (no cancellation), solved by Newton in ln(lambda). */
static int float_fix(Dev *d, int hole){
    if(d->unstr) return float_fix_g(d,hole);
    size_t N=NN(d);
    int *lab=(int*)d->wk[0]; size_t *q=(size_t*)d->wk[1];
    const double *oth = hole ? d->n : d->p;
    double *u=d->sol, *s=d->sc;
    /* majority AND quasi-neutral: c >= other, c >= |Nd-Na|/2 (before and
       after this solve) and well above n_i - depleted spots, where
       'majority' flips on noise, and nodes at a depletion edge that the
       iterate swings across never qualify */
    #define MAJ(k) (d->kind[k]==K_SEMI && !d->con_mask[k] && s[k]*u[k]>=oth[k] \
                    && s[k]*u[k]>=0.5*dnet_ion(d,k) && s[k]>=0.5*dnet_ion(d,k) && s[k]*u[k]>10.*niK(d,k))
    for(size_t k=0;k<N;k++) lab[k]=0;
    int nfix=0, blk=0;
    for(size_t k0=0;k0<N;k0++){
        if(lab[k0] || !MAJ(k0)) continue;
        blk++; size_t head=0,tail=0; q[tail++]=k0; lab[k0]=blk; int anch=0;
        while(head<tail){
            size_t k=q[head++]; int i,j,l; unidx(d,k,&i,&j,&l);
            for(int dir=0;dir<6;dir++){
                size_t kb; double h,ar;
                if(!nbr(d,i,j,l,dir,&kb,&h,&ar) || d->kind[kb]!=K_SEMI) continue;
                if(d->con_mask[kb]){ anch=1; continue; }
                if(!lab[kb] && MAJ(kb)){ lab[kb]=blk; q[tail++]=kb; }
            }
        }
        if(anch) continue;
        /* balance of the block: G(lam) = lam*Aout - Bin + sum vol*R(lam*c, other) */
        double Aout=0., Bin=0.;
        for(size_t t=0;t<tail;t++){
            size_t k=q[t]; int i,j,l; unidx(d,k,&i,&j,&l);
            const Mat *ma=&d->mats[d->mat_idx[k]]; double VT=ma->VT;
            for(int dir=0;dir<6;dir++){
                size_t kb; double h,ar;
                if(!nbr(d,i,j,l,dir,&kb,&h,&ar) || d->kind[kb]!=K_SEMI || lab[kb]==blk) continue;
                double D=(d->phi[kb]-d->phi[k])/VT + (hole ? -dlnv(d,k,kb) : dlnc(d,k,kb));
                size_t kl= k<kb ? k : kb;
                double g=ar*(double)d->fmu[(hole?3:0)+dir/2][kl]*VT/h;
                double self = hole ? g*B(D) : g*B(-D), nb = hole ? g*B(-D) : g*B(D);
                double cb = d->con_mask[kb] ? (hole?d->p[kb]:d->n[kb]) : s[kb]*u[kb];
                Aout+=self*s[k]*u[k]; Bin+=nb*cb;
            }
        }
        double sl=0.;
        for(int it=0;it<60;it++){
            double lam=exp(sl), G=lam*Aout-Bin, dG=lam*Aout;
            for(size_t t=0;t<tail;t++){
                size_t k=q[t]; int i,j,l; unidx(d,k,&i,&j,&l);
                double c=lam*s[k]*u[k], R,dRn,dRp;
                recombKc(d,k,hole, hole?oth[k]:c, hole?c:oth[k], &R,&dRn,&dRp);
                double vol=volume(d,i,j,l);
                G+=vol*R; dG+=vol*(hole?dRp:dRn)*c;
                G+=d->tk[k]*c-d->tg[k]-d->gii[k]; dG+=d->tk[k]*c;
                if(d->tr_on) tr_store_bal(d,k,hole,vol,c,&G,&dG);
            }
            if(!(dG>0.)) break;
            double ds=-G/dG; if(ds>2.) ds=2.; else if(ds<-2.) ds=-2.;
            sl+=ds; if(fabs(ds)<1e-13) break;
        }
        if(sl==sl && fabs(sl)>1e-15 && fabs(sl)<200.){
            double lam=exp(sl);
            for(size_t t=0;t<tail;t++) u[q[t]]*=lam;
            nfix++;
            if(d->verbose>2){ int i0,j0,l0; unidx(d,q[0],&i0,&j0,&l0);
                fprintf(stderr,"    float_fix(%c) block of %zu nodes at (%d,%d,%d): shift %.3e V\n",hole?'p':'n',tail,
                        i0,j0,l0,(hole?-1.:1.)*d->mats[d->mat_idx[q[0]]].VT*sl); }
        }
    }
    #undef MAJ
    return nfix;
}

/* ================================================== gate tunnelling
   Tsu-Esaki current with WKB transmission through the layer stack of each
   path (semiconductor node -> gate metal):
     F = 4 pi m_s kT/h^3  Int T(E) ln(1+exp((E_F-E)/kT)) dE     (1/m^2 s)
   evaluated separately for the supply of the semiconductor (s->g, its
   quasi-Fermi level) and of the metal (g->s): electrons of the conduction
   band (E >= Ec'), holes of the valence band (E <= Ev', mirrored).  The
   field follows from the series capacitance between the node and the
   metal, D = (psi_m - psi_k)/sum(t_i/eps_i), psi linear in every layer;
   Ec_ox = -psi - chi_ox, Ev_ox = Ec_ox - Eg_ox (vacuum level = -psi).
   Direct and Fowler-Nordheim tunnelling are the same integral (the barrier
   turns triangular once the oxide drop exceeds its height); over-barrier
   emission is included (T = 1).
   Supply.  Carriers pressed against the interface by the field (inversion
   or accumulation) supply the current through the rate at which they hit
   it, i.e. through their pressure on the wall.  For Boltzmann carriers in
   quasi-equilibrium along the normal the contact theorem gives it exactly,
       kT n(0) = kT n(z1) + q Int_0^z1 n F dz ,
   summed over the column of nodes inward from the interface.  This fixes
   the effective band edge of the supply, n_eff = Nc exp((E_F-Ec')/kT),
   independently of the mesh and of the quantum correction (MLDA empties
   the first nm but leaves the pressure - sheet charge x field - intact).
   A carrier pushed away from the interface uses its local density,
   extrapolated to the interface.  Both directions use the same Ec', so the
   net current vanishes exactly in equilibrium.
   Continuity: the escape is distributed over the column in proportion to
   each node's share of the pressure (exactly linear in the densities for
   Boltzmann supply), the injection G enters at the interface node. */
static inline double softplus(double x){ return x>35. ? x+log1p(exp(-x)) : log1p(exp(x)); }
/* 2 Int kappa dx over a layer of length L whose barrier above the carrier
   energy runs linearly from u0 to u1 (eV); kappa = sqrt(2 m q u)/hbar */
static inline double wkb_seg(double m, double L, double u0, double u1){
    double a=u0>0.?u0:0., b=u1>0.?u1:0.;
    if(a==0. && b==0.) return 0.;
    double c=2.*sqrt(2.*m*M0*Q)/HBAR, du=u1-u0, I;
    if(fabs(du)<1e-9*(a+b)) I=L*sqrt(0.5*(a+b));
    else I=L*(2./3.)*(b*sqrt(b)-a*sqrt(a))/du;
    return c*I;
}
#define TUN_NE   64       /* Simpson intervals per energy integral */
#define TUN_EMAX 3.0      /* integration range beyond the band edge (eV) */
typedef struct { int nl; const Mat *m[TUN_MAXL]; double t[TUN_MAXL], p0[TUN_MAXL], dp[TUN_MAXL];
                 double D, psis; } TPath;
static double tun_T(const TPath *P, double E, int hole){
    double s=0.;
    for(int i=0;i<P->nl;i++){
        const Mat *m=P->m[i]; if(!m->insulator) continue;
        double mt = hole? m->mt_h : m->mt_e; if(!(mt>0.)) mt=0.5;
        double ea=-P->p0[i]-m->chi, eb=-(P->p0[i]+P->dp[i])-m->chi;   /* Ec_ox at both ends */
        double u0,u1;
        if(hole){ u0=E-(ea-m->Eg); u1=E-(eb-m->Eg); } else { u0=ea-E; u1=eb-E; }
        s+=wkb_seg(mt,P->t[i],u0,u1);
        if(s>745.) return 0.;
    }
    return exp(-s);
}
/* Int T(E) ln(1+exp(+-(EF-E)/kT)) dE (eV): electrons upwards from E0 = Ec',
   holes downwards from E0 = Ev' */
static double tun_int(const TPath *P, double E0, double EF, double kT, int hole){
    double sg = hole ? -1. : 1.;
    double top = sg*(EF-E0); if(top<0.) top=0.;
    double span = top+25.*kT; if(span>TUN_EMAX) span=TUN_EMAX;
    double h=span/TUN_NE, s=0.;
    for(int q=0;q<=TUN_NE;q++){
        double E=E0+sg*q*h;
        double f=tun_T(P,E,hole)*softplus(sg*(EF-E)/kT);
        s+=f*(q==0||q==TUN_NE ? 1. : (q&1 ? 4. : 2.));
    }
    return s*h/3.;
}
/* potentials along a stack (semiconductor half cell first, if any) between a
   node at psik and a metal at voltage Vg with work function pm */
static void tun_stack(const Dev *d, TPath *P, int nl, const int *mi, const double *t,
                      double psik, double Vg, double pm){
    P->nl=nl; double R=0.;
    for(int i=0;i<nl;i++){ P->m[i]=&d->mats[mi[i]]; P->t[i]=t[i]; R+=t[i]/(P->m[i]->eps_r*EPS0); }
    if(!(pm>0.)) pm=d->Cref;
    double psim=Vg+d->Cref-pm, ps=psik;
    P->D = R>0. ? (psim-psik)/R : 0.;
    P->psis=psik;
    for(int i=0;i<nl;i++){
        P->p0[i]=ps; P->dp[i]=P->D*t[i]/(P->m[i]->eps_r*EPS0); ps+=P->dp[i];
        if(i==0 && !P->m[0]->insulator) P->psis=ps;            /* potential at the interface */
    }
}
/* fluxes (1/m^2 s) for effective band edges Ec', Ev' and Fermi levels (eV):
   electrons s->g, g->s, holes s->g, g->s */
static void tun_flux(const Mat *ms, const TPath *P, double Ecp, double Evp, double EFn, double EFp,
                     double EFm, double *F){
    double kT=ms->VT, h3=HPLANCK*HPLANCK*HPLANCK;
    double ce=4.*M_PI*ms->ms_e*M0*Q*Q*kT/h3, ch=4.*M_PI*ms->ms_h*M0*Q*Q*kT/h3;
    F[0]=ce*tun_int(P,Ecp,EFn,kT,0); F[1]=ce*tun_int(P,Ecp,EFm,kT,0);
    F[2]=ch*tun_int(P,Evp,EFp,kT,1); F[3]=ch*tun_int(P,Evp,EFm,kT,1);
}
/* one path: effective supply densities from the column, fluxes, and the
   linearised exchange: col_K (m^3/s per column node), tp_G (1/s) */
static void tun_path(Dev *d, int p, const double *Va){
    size_t k=d->tp_k[p]; int c=d->tp_c[p];
    const Mat *ms=MK(d,k); double VT=ms->VT, A=d->tp_A[p];
    TPath P; tun_stack(d,&P,d->tp_nl[p],d->tp_m+p*TUN_MAXL,d->tp_t+p*TUN_MAXL,d->phi[k],Va[c],d->cons[c].phi_m);
    int q0=d->tp_c0[p], nq=d->tp_cn[p];
    double Fs=P.D/(ms->eps_r*EPS0);                  /* surface field, + = pushes electrons to the wall */
    double neff[2], wsum[2];
    for(int hole=0;hole<2;hole++){
        double sg = hole ? -1. : 1., Fsc=sg*Fs;
        const double *car = hole ? d->p : d->n;
        double *K=d->col_K;
        for(int q=q0;q<q0+nq;q++) K[2*q+hole]=0.;
        if(Fsc>0.){                                  /* pressed against the wall: contact theorem */
            double P0=0., Fl=Fsc;
            for(int q=q0;q<q0+nq;q++){
                size_t kq=d->col_k[q];
                double Fr = (q<q0+nq-1 && d->col_h[q]>0.) ? sg*(d->phi[kq]-d->phi[d->col_k[q+1]])/d->col_h[q] : Fl;
                double Fm=0.5*(Fl+Fr); if(Fm<0.) Fm=0.;
                double w=Fm*d->col_l[q]/VT;          /* share of node q per unit density */
                K[2*q+hole]=w; P0+=w*car[kq];
                Fl=Fr;
            }
            size_t kl=d->col_k[q0+nq-1];
            K[2*(q0+nq-1)+hole]+=1.; P0+=car[kl];      /* kT n(z1) */
            neff[hole]=P0; wsum[hole]=1.;
        } else {                                     /* pushed away: local density at the interface */
            double qc = hole ? d->qcp[k] : d->qcn[k];
            neff[hole]=car[k]*exp(-qc+sg*(P.psis-d->phi[k])/VT);
            K[2*q0+hole]=neff[hole]/fmax(car[k],NFLOOR);
            wsum[hole]=1.;
        }
        if(!(neff[hole]>1e-100)) neff[hole]=1e-100;
        (void)wsum;
    }
    double EFn=-d->phi_n[k]-d->Cref, EFp=-d->phi_p[k]-d->Cref, EFm=-Va[c]-d->Cref;
    double Ecp=EFn-VT*log(neff[0]/ms->Nc), Evp=EFp+VT*log(neff[1]/ms->Nv);
    double F[4]; tun_flux(ms,&P,Ecp,Evp,EFn,EFp,EFm,F);
    /* K_q = A F_sg/n_eff * (d n_eff/d c_q) */
    double be=A*F[0]/neff[0], bh=A*F[2]/neff[1];
    for(int q=q0;q<q0+nq;q++){ d->col_K[2*q]*=be; d->col_K[2*q+1]*=bh; }
    d->tp_G[2*p]=A*F[1]; d->tp_G[2*p+1]=A*F[3];
}
static void tun_update(Dev *d, const double *Va){
    int np=d->n_tp; if(np<=0) return;
    #pragma omp parallel for schedule(dynamic,16) if(np>64)
    for(int p=0;p<np;p++) tun_path(d,p,Va);
}
static void tun_scatter(Dev *d, int hole){
    size_t N=NN(d);
    memset(d->tk,0,N*sizeof(double)); memset(d->tg,0,N*sizeof(double));
    for(int p=0;p<d->n_tp;p++){
        for(int q=d->tp_c0[p];q<d->tp_c0[p]+d->tp_cn[p];q++) d->tk[d->col_k[q]]+=d->col_K[2*q+hole];
        d->tg[d->tp_k[p]]+=d->tp_G[2*p+hole];
    }
}
/* escape rates (1/s) of path p at the current densities: electrons, holes */
static inline void tun_escape(const Dev *d, int p, double *se, double *sh){
    double a=0.,b=0.;
    for(int q=d->tp_c0[p];q<d->tp_c0[p]+d->tp_cn[p];q++){
        size_t kq=d->col_k[q]; a+=d->col_K[2*q]*d->n[kq]; b+=d->col_K[2*q+1]*d->p[kq];
    }
    *se=a; *sh=b;
}

/* ================================== metal contacts (thermionic emission)
   A metal/semiconductor interface node of area A exchanges carriers with
   the metal by thermionic emission:
       electrons to the metal   A v_n (n - n0),   v_n = A_n** T^2 / (q N_c)
       holes to the metal       A v_p (p - p0),   v_p = A_p** T^2 / (q N_v)
   n0, p0 = the densities in equilibrium with the metal Fermi level at the
   interface (psi fixed by the work function: barrier phi_m - chi).
   Image-force lowering dphi = sqrt(q F / (4 pi eps_s)) of the interface
   field F that pushes that carrier away from the metal lowers the top of
   the barrier for BOTH directions, i.e. multiplies v by exp(dphi/kT).
   Barrier tunnelling (bit 7): Tsu-Esaki with WKB through the band profile
   along the node's column; a carrier of energy E below the (lowered) barrier
   top tunnels between the metal and the column node where E meets its band
   (the turning point):
       dJ = (A** T / k) T(E) [ln(1+e^{(E_Fm-E)/kT}) - ln(1+e^{(E_F(x_t)-E)/kT})] dE,
   linearised in the density of the turning-point node.  Field emission
   (heavily doped: thin barrier, ohmic contact), thermionic-field emission
   and thermionic emission are one model; the net exchange vanishes in
   equilibrium. */
#define TE_NE 64                  /* Simpson intervals of the energy integral */
/* Image force (Crowell-Sze).  The field F at the interface (Poisson, image
   charge not included) sets the barrier lowering dphi = sqrt(qF/4 pi eps) and
   the position of the barrier maximum x_m = dphi/2F.  The carrier pushed away
   from the metal by F (electrons for F > 0) then sees, along the column,
   Ec - q/(16 pi eps s) beyond x_m and the flat barrier top between the
   interface and x_m: a band lowering (dphi - F s) for s < x_m and
   q/(16 pi eps s) beyond, added to qcn (qcp for holes).  Thermionic emission
   at the interface node then uses the equilibrium density of the lowered
   barrier, and drift-diffusion carries the emitted carriers at that density -
   the forward current and the reverse (emission-limited) current both follow
   thermionic-emission-diffusion theory with image-force lowering, and the
   equilibrium stays exactly current-free.  The image interaction is screened
   by the free carriers between the carrier and the metal (Yukawa interaction
   with the image at distance 2s: factor exp(-2 * integral ds'/lambda), lambda
   the local Debye length of n + p): it acts in the depletion region and dies
   out within a few Debye lengths of a quasi-neutral region. */
static void te_img(Dev *d, int t){
    size_t k=d->te_k[t]; const Mat *m=MK(d,k);
    int q0=d->te_c0[t], nq=d->te_cn[t];
    double eps=m->eps_r*EPS0, VT=m->VT, F=0.;         /* + : electrons pushed away from the metal */
    if(nq>1){ size_t k1=d->tc_k[q0+1]; double h=d->tc_s[q0+1]; if(h>0.) F=(d->phi[k1]-d->phi[k])/h; }
    int hole = F<0.; double Fa=fabs(F);
    double dph = Fa>0. ? sqrt(Q*Fa/(4.*M_PI*eps)) : 0.;
    if(dph>1.) dph=1.;
    d->te_dphi[2*t] = hole ? 0. : dph; d->te_dphi[2*t+1] = hole ? dph : 0.;
    double xm = dph>0. ? dph/(2.*Fa) : 0.;            /* barrier maximum */
    double S=0., li0=0., s0=0.;                       /* screening integral */
    for(int q=q0;q<q0+nq;q++){
        size_t kq=d->tc_k[q]; double s=d->tc_s[q], dl=0.;
        const Mat *mq=MK(d,kq); double cq=d->n[kq]+d->p[kq];
        double li = cq>0. ? sqrt(Q*cq/(mq->eps_r*EPS0*mq->VT)) : 0.;
        if(q>q0) S+=0.5*(li+li0)*(s-s0);
        li0=li; s0=s;
        if(dph>0. && S<20.){
            dl = s<xm ? dph-Fa*s : Q/(16.*M_PI*eps*s);
            dl*=exp(-2.*S);
        }
        d->tc_I[2*q+hole]=dl/VT; d->tc_I[2*q+1-hole]=0.;
    }
}
/* put the image-force band of all columns into qcn/qcp (a node on several
   columns takes the largest lowering); serial - columns may share nodes */
static void te_apply_img(Dev *d){
    int nq=d->n_tc; if(nq<=0 || !d->imgn) return;
    for(int q=0;q<nq;q++){
        size_t k=d->tc_k[q];
        if(d->tc_first[q]){ d->qcn[k]-=d->imgn[k]; d->qcp[k]-=d->imgp[k]; }
        d->imgn[k]=d->imgp[k]=0.;
    }
    for(int q=0;q<nq;q++){
        size_t k=d->tc_k[q];
        if(d->tc_I[2*q]>d->imgn[k]) d->imgn[k]=d->tc_I[2*q];
        if(d->tc_I[2*q+1]>d->imgp[k]) d->imgp[k]=d->tc_I[2*q+1];
    }
    for(int q=0;q<nq;q++)
        if(d->tc_first[q]){ size_t k=d->tc_k[q]; d->qcn[k]+=d->imgn[k]; d->qcp[k]+=d->imgp[k]; }
}
/* exchange with the metal at one metal-contact node: thermionic emission
   (Richardson velocity, equilibrium density of the image-lowered barrier) and,
   with models bit 7, Tsu-Esaki tunnelling through the barrier along the column
   (WKB through the band with the image force, deposited at the turning point) */
static void te_one(Dev *d, int t, const double *Va){
    size_t k=d->te_k[t]; int c=d->te_c[t];
    const Mat *m=MK(d,k); double VT=m->VT, T=m->T, A=d->te_A[t], V=Va[c];
    int q0=d->te_c0[t], nq=d->te_cn[t];
    double vn=m->rich_n*T*T/(Q*m->Nc), vp=m->rich_p*T*T/(Q*m->Nv);
    double n0=nK(d,k,d->phi[k],V), p0=pK(d,k,d->phi[k],V);
    if((d->models&4096) && g_fdtab){ double a,b; np_fd(d,k,d->phi[k],V,V,&n0,&p0,&a,&b); }  /* (Fermi-Dirac: the metal's, not the present density's factor) */
    d->te_K[2*t]=A*vn; d->te_G[2*t]=A*vn*n0;
    d->te_K[2*t+1]=A*vp; d->te_G[2*t+1]=A*vp*p0;
    for(int q=q0;q<q0+nq;q++){ d->tc_K[2*q]=d->tc_K[2*q+1]=d->tc_G[2*q]=d->tc_G[2*q+1]=0.; }
    if(!(d->models&128) || nq<2) return;
    int nn = nq<256 ? nq : 256;
    double u[256];
    double EFm=-V-d->Cref;
    for(int hole=0;hole<2;hole++){
        /* energies along the carrier's own direction: electrons u = Ec, e = E;
           holes u = -Ev, e = -E - the algebra is then the same for both.
           The band includes the image force (qcn/qcp): its top is the flat
           barrier maximum at the interface */
        for(int i=0;i<nn;i++){
            size_t kq=d->tc_k[q0+i]; const Mat *mq=MK(d,kq);
            double Ec=-d->phi[kq]-mq->chi-VT*(d->bgn[kq]+d->qcn[kq]);
            double Ev=-d->phi[kq]-mq->chi-mq->Eg+VT*(d->bgn[kq]+d->qcp[kq]);
            u[i] = hole ? -Ev : Ec;
        }
        double top=fmax(u[0],u[1]), umin=u[1];
        for(int i=2;i<nn;i++) if(u[i]<umin) umin=u[i];
        if(!(top-umin>2.*VT)) continue;             /* no barrier to tunnel through */
        double mt = hole ? m->mt_h : m->mt_e; if(!(mt>0.)) mt=0.3;
        double rich = hole ? m->rich_p : m->rich_n;
        double Cr=A*rich*T/(KB/Q)/Q;                  /* (1/s) per eV per unit supply difference */
        double eFm = hole ? -EFm : EFm;
        double h=(top-umin)/TE_NE;
        for(int jq=0;jq<=TE_NE;jq++){
            double e=umin+jq*h, w=h/3.*(jq==0||jq==TE_NE ? 1. : (jq&1 ? 4. : 2.));
            double sw=0., fr=1.; int it=-1;
            for(int i=0;i+1<nn;i++){
                double L=d->tc_s[q0+i+1]-d->tc_s[q0+i], a0=u[i]-e, a1=u[i+1]-e;
                sw+=wkb_seg(mt,L,a0,a1);
                if(a1<=0.){ it=i+1; fr = a0>0. ? a0/(a0-a1) : 0.; break; }
                if(sw>230.) break;
            }
            if(it<1 || sw>230.) continue;
            double S=Cr*w*exp(-sw);                    /* net inflow S (Lm - Ls(c)) at the turning point */
            double Lm=softplus((eFm-e)/VT);
            /* the turning point lies a fraction fr into segment it-1..it: its
               inflow is shared linearly by the two nodes (continuous as the
               band moves), never put on the interface node itself */
            int nd = it>=2 ? 2 : 1;
            for(int j=0;j<nd;j++){
                int qi = q0 + (j==0 ? it : it-1);
                double wt = nd==1 ? 1. : (j==0 ? fr : 1.-fr);
                if(!(wt>0.)) continue;
                size_t ki=d->tc_k[qi];
                double eFi = hole ? d->phi_p[ki]+d->Cref : -d->phi_n[ki]-d->Cref;
                double ci = hole ? d->p[ki] : d->n[ki];
                double zs=(eFi-e)/VT, Ls=softplus(zs);
                double z=exp(fmin(zs,700.)), dLs = ci>0. ? z/((1.+z)*ci) : 0.;
                if(d->fdd) dLs*=1.-ci*d->fdd[2*ki+hole];      /* (Fermi-Dirac: d phi / d c) */
                d->tc_K[2*qi+hole]+=S*wt*dLs;
                d->tc_G[2*qi+hole]+=S*wt*(Lm-Ls+dLs*ci);
            }
        }
    }
}
static void te_update(Dev *d, const double *Va){
    int nt=d->n_te; if(nt<=0) return;
    /* entries only write their own te_* / tc_* slots: independent */
    #pragma omp parallel for schedule(dynamic,16) if(nt>64)
    for(int t=0;t<nt;t++) te_img(d,t);
    te_apply_img(d);
    #pragma omp parallel for schedule(dynamic,16) if(nt>64)
    for(int t=0;t<nt;t++) te_one(d,t,Va);
}
/* add the metal-contact exchange of carrier `hole` to the sink/source arrays */
static void te_scatter(Dev *d, int hole){
    for(int t=0;t<d->n_te;t++){
        size_t k=d->te_k[t];
        d->tk[k]+=d->te_K[2*t+hole]; d->tg[k]+=d->te_G[2*t+hole];
        for(int q=d->te_c0[t]+1;q<d->te_c0[t]+d->te_cn[t];q++){
            size_t kq=d->tc_k[q];
            d->tk[kq]+=d->tc_K[2*q+hole]; d->tg[kq]+=d->tc_G[2*q+hole];
        }
    }
}
/* terminal current of the metal contacts (A, into the device) */
static void te_currents(Dev *d, double *I, double *S){
    for(int t=0;t<d->n_te;t++){
        size_t k=d->te_k[t]; int c=d->te_c[t];
        double on=d->te_K[2*t]*d->n[k]-d->te_G[2*t];          /* electrons to the metal (1/s) */
        double op=d->te_K[2*t+1]*d->p[k]-d->te_G[2*t+1];      /* holes to the metal */
        double tn=0., tp=0., sm=0.;
        for(int q=d->te_c0[t]+1;q<d->te_c0[t]+d->te_cn[t];q++){
            size_t kq=d->tc_k[q];
            double a=d->tc_K[2*q]*d->n[kq], b=d->tc_K[2*q+1]*d->p[kq];
            tn+=d->tc_G[2*q]-a; tp+=d->tc_G[2*q+1]-b;         /* tunnelling in from the metal */
            sm+=fabs(d->tc_G[2*q])+a+fabs(d->tc_G[2*q+1])+b;
        }
        double Ie=Q*(on-tn), Ih=-Q*(op-tp);
        I[c]+=Ie+Ih; d->cons[c].In+=Ie;
        S[c]+=Q*(d->te_K[2*t]*d->n[k]+d->te_G[2*t]+d->te_K[2*t+1]*d->p[k]+d->te_G[2*t+1]+sm);
    }
}

/* Residual floor of the continuity solves, relative to sum|row terms|.
   Below ~1e-14 BiCGSTAB chases round-off, which floating regions (a MOS
   inversion layer fed only by generation) amplify into wrong solutions
   (verified: 2e-15 breaks the MOS-C test).  The price: smooth error modes of
   long quasi-neutral regions keep du ~ 1e-9..1e-8, i.e. a majority-carrier
   current noise ~sigma*VT*du/h -- the terminal-current floor reported below. */
static double CONT_ATOL = 2e-14;
static int solve_cont(Dev *d, int hole, double *dq, double lo, double hi, double *dmax){
    size_t N=NN(d); int its;
    tun_scatter(d,hole);
    te_scatter(d,hole);
    cont_assemble(d,hole);
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++) d->sol[k]=1.;
    double atol = CONT_ATOL*d->cont_atol_f;   /* residual floor relative to the row magnitudes */
    double rn=bicgstab(d,d->rhs,d->sol,d->max_iter_c>0?d->max_iter_c:1000,d->bicg_rtol,atol,&its);
    if(d->verbose>2) fprintf(stderr,"    bicgstab(%c) its=%d |r|=%.3e\n",hole?'p':'n',its,rn);
    int ok=isfinite(rn);
    if(ok) float_fix(d,hole);
    *dmax=cont_update(d,hole,dq,lo,hi);
    return ok;
}

/* Terminal currents: flux out of each contact's Dirichlet nodes into
   semiconductor nodes not belonging to the same contact (A, into device). */
static void terminal_currents(Dev *d, double *I, double *S){
    int nc=d->n_cons;
    for(int c=0;c<nc;c++){ I[c]=0.; S[c]=0.; d->cons[c].In=0.; }
    const int Nx=d->Nx,Ny=d->Ny,Nz=d->Nz;
    if(d->unstr) terminal_flux_g(d,I,S);
    else
    for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++) for(int i=0;i<Nx;i++){
        size_t k=IDX(i,j,l,Nx,Ny);
        int c=d->con_mask[k]; if(!c || d->kind[k]!=K_SEMI || d->cons[c-1].te) continue;
        for(int dir=0;dir<6;dir++){
            size_t kb; double h,ar,Jn,Jp,Sn,Sp;
            if(!nbr(d,i,j,l,dir,&kb,&h,&ar) || d->kind[kb]!=K_SEMI || d->con_mask[kb]==c) continue;
            face_flux(d,k,kb,h,ar,&Jn,&Jp,&Sn,&Sp);
            I[c-1]+=Jn+Jp; S[c-1]+=Sn+Sp; d->cons[c-1].In+=Jn;
        }
    }
    /* gate tunnelling: electrons leaving to the gate = current into the
       device through the gate; holes leaving = current out of it */
    for(int p=0;p<d->n_tp;p++){
        int c=d->tp_c[p]; const double *G=d->tp_G+2*p; double se,sh;
        tun_escape(d,p,&se,&sh);
        double Ie=Q*(se-G[0]), Ih=-Q*(sh-G[1]);
        I[c]+=Ie+Ih; S[c]+=Q*(se+G[0]+sh+G[1]); d->cons[c].In+=Ie;
    }
    te_currents(d,I,S);
}

/* Node current density (A/m^2) for display: mean of the adjacent face
   fluxes along each axis; recombination rate for display. */
static void upd_J(Dev *d){
    const int Nx=d->Nx,Ny=d->Ny,Nz=d->Nz;
    if(d->unstr) upd_J_g(d);
    else
    #pragma omp parallel for collapse(2) schedule(static) if(NN(d)>PAR_MIN)
    for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++) for(int i=0;i<Nx;i++){
        size_t k=IDX(i,j,l,Nx,Ny);
        double *Jo[3]={d->Jx,d->Jy,d->Jz};
        if(d->kind[k]!=K_SEMI){ d->Jx[k]=d->Jy[k]=d->Jz[k]=0.; d->R_tot[k]=0.; continue; }
        for(int ax=0;ax<3;ax++){
            double s=0.; int cnt=0;
            size_t kb; double h,ar,Jn,Jp,Sn,Sp;
            if(nbr(d,i,j,l,2*ax,&kb,&h,&ar) && d->kind[kb]==K_SEMI){
                face_flux(d,kb,k,h,ar,&Jn,&Jp,&Sn,&Sp); s+=(Jn+Jp)/ar; cnt++; }
            if(nbr(d,i,j,l,2*ax+1,&kb,&h,&ar) && d->kind[kb]==K_SEMI){
                face_flux(d,k,kb,h,ar,&Jn,&Jp,&Sn,&Sp); s+=(Jn+Jp)/ar; cnt++; }
            Jo[ax][k]= cnt? s/cnt : 0.;
        }
        d->R_tot[k]=recomb_show(d,k);
    }
    /* gate tunnelling current density at the interface nodes (A/m^2, into
       the device through the gate) - kept in tg until the next solve */
    size_t N=NN(d);
    memset(d->tk,0,N*sizeof(double)); memset(d->tg,0,N*sizeof(double));
    for(int p=0;p<d->n_tp;p++){
        size_t k=d->tp_k[p]; const double *G=d->tp_G+2*p; double se,sh;
        tun_escape(d,p,&se,&sh);
        d->tg[k]+=Q*((se-G[0])-(sh-G[1])); d->tk[k]+=d->tp_A[p];
    }
    for(size_t k=0;k<N;k++) if(d->tk[k]>0.) d->tg[k]/=d->tk[k];
}

/* ===================================================== Gummel loop */
static void set_vrange(Dev *d, const double *Va){
    int any=0; double lo=0.,hi=0.;
    for(int c=0;c<d->n_cons;c++){
        if(d->cons[c].bc==2 && !d->cons[c].ntp) continue;   /* a tunnelling gate is a carrier terminal */
        if(!any){ lo=hi=Va[c]; any=1; }
        else { if(Va[c]<lo)lo=Va[c]; if(Va[c]>hi)hi=Va[c]; }
    }
    /* transient: the stored carriers keep their quasi-Fermi levels for a
       while - a forward-biased plasma keeps its splitting after the
       terminals are reversed - so the bound also spans the held levels */
    if(d->tr_on){ if(d->tr_lo<lo) lo=d->tr_lo; if(d->tr_hi>hi) hi=d->tr_hi; }
    d->vlo=lo; d->vhi=hi;
}

static double newton_tol(const Dev *d, const double *Va){
    double s=1.;
    for(int c=0;c<d->n_cons;c++) if(fabs(Va[c])>s) s=fabs(Va[c]);
    return 2e-14+2e-15*s;
}

/* Anderson acceleration (Walker & Ni) of the full Gummel map
   x=(psi,phi_n,phi_p) -> g(x), depth d->aa_m (runtime cap AA_DEPTH).
   Mixing phi_n,p as well as psi matters: the carrier densities and the
   field-dependent mobility of iteration k+1 are built from phi_n,p, so a
   psi-only mixing sees a map with hidden state (erratic in saturated
   channels).  Least squares by regularised normal equations on the cached
   Gram matrix of the residual differences.
   phi_n (phi_p) enters the least squares and the mixing only where that
   carrier matters (> 1e-6 of n+p+|Nd-Na|, the same test as the convergence
   check): elsewhere the quasi-Fermi potential of a vanishing carrier is
   numerically meaningless, can move by volts per iteration, and would
   swamp the residual norm; those nodes take the plain Gummel update. */
static inline int aa_sig(const Dev *d, size_t k, int hole){
    if(d->kind[k]!=K_SEMI || car_fix(d,k)) return 0;
    double c = hole ? d->p[k] : d->n[k];
    return c > 1e-6*(d->n[k]+d->p[k]+fabs(d->Nd[k]-d->Na[k]));
}
static int AA_DEPTH = AA_MAX;    /* env SEMISIM_AAM (0 = plain Gummel) */
static void aa_reset(Dev *d){ d->aa_n=0; d->aa_pos=0; d->aa_have=0; }
static double dot_fd(const float *a, const double *b, size_t L){
    double s=0.;
    #pragma omp parallel for reduction(+:s) schedule(static) if(L>PAR_MIN)
    for(size_t k=0;k<L;k++) s+=(double)a[k]*b[k];
    return s;
}
static double dot_ff(const float *a, const float *b, size_t L){
    double s=0.;
    #pragma omp parallel for reduction(+:s) schedule(static) if(L>PAR_MIN)
    for(size_t k=0;k<L;k++) s+=(double)a[k]*(double)b[k];
    return s;
}
/* x: the 3 input blocks; g: the 3 image blocks, overwritten by the mixed iterate */
static void aa_step(Dev *d, double *const x[3], double *const g[3]){
    size_t N=NN(d), L=3*N;
    int M = d->aa_m < AA_DEPTH ? d->aa_m : AA_DEPTH;
    double *f=d->aa_f, *gp=d->aa_g;
    if(M>0 && d->aa_have){
        int s=d->aa_pos; float *dF=d->aa_dF[s], *dG=d->aa_dG[s];
        for(int b=0;b<3;b++){
            const double *xb=x[b], *gb=g[b];
            #pragma omp parallel for schedule(static) if(N>PAR_MIN)
            for(size_t k=0;k<N;k++){ size_t q=b*N+k;
                double fk = (b==0 || aa_sig(d,k,b-1)) ? gb[k]-xb[k] : 0.;
                dF[q]=(float)(fk-f[q]); dG[q]=(float)(gb[k]-gp[q]); }
        }
        if(d->aa_n<M) d->aa_n++;
        for(int i=0;i<d->aa_n;i++){                 /* refresh Gram row/col s */
            double v=dot_ff(d->aa_dF[i],dF,L); d->aa_gram[i][s]=d->aa_gram[s][i]=v; }
        d->aa_pos=(s+1)%M;
    }
    for(int b=0;b<3;b++){
        const double *xb=x[b], *gb=g[b];
        #pragma omp parallel for schedule(static) if(N>PAR_MIN)
        for(size_t k=0;k<N;k++){ size_t q=b*N+k;
            f[q] = (b==0 || aa_sig(d,k,b-1)) ? gb[k]-xb[k] : 0.; gp[q]=gb[k]; }
    }
    d->aa_have=1;
    int m=d->aa_n; if(m==0) return;                 /* plain Picard: x = g */
    double A[AA_MAX][AA_MAX], bb[AA_MAX], gam[AA_MAX];
    for(int i=0;i<m;i++){ bb[i]=dot_fd(d->aa_dF[i],f,L); for(int j=0;j<m;j++) A[i][j]=d->aa_gram[i][j]; }
    double tr=0.; for(int i=0;i<m;i++) tr+=A[i][i];
    for(int i=0;i<m;i++) A[i][i]+=1e-9*tr+1e-300;   /* float differences: ~1e-7 relative */
    for(int c=0;c<m;c++){                            /* Gaussian elimination */
        int pv=c; for(int r=c+1;r<m;r++) if(fabs(A[r][c])>fabs(A[pv][c])) pv=r;
        if(pv!=c){ for(int q=0;q<m;q++){ double t=A[c][q];A[c][q]=A[pv][q];A[pv][q]=t; } double t=bb[c];bb[c]=bb[pv];bb[pv]=t; }
        for(int r=c+1;r<m;r++){ double fct=A[r][c]/A[c][c]; for(int q=c;q<m;q++) A[r][q]-=fct*A[c][q]; bb[r]-=fct*bb[c]; }
    }
    for(int r=m-1;r>=0;r--){ double t=bb[r]; for(int q=r+1;q<m;q++) t-=A[r][q]*gam[q]; gam[r]=t/A[r][r]; }
    for(int i=0;i<m;i++) if(!(gam[i]==gam[i])) return;   /* NaN: keep Picard */
    for(int b=0;b<3;b++){
        double *gb=g[b];
        #pragma omp parallel for schedule(static) if(N>PAR_MIN)
        for(size_t k=0;k<N;k++){
            if(b==0 ? d->con_mask[k]!=0 : car_fix(d,k)) continue;   /* psi fixed on every contact node */
            if(b>0 && !aa_sig(d,k,b-1)) continue;  /* plain Gummel update */
            double s=gb[k]; size_t q=b*N+k;
            for(int i=0;i<m;i++) s-=gam[i]*(double)d->aa_dG[i][q];
            gb[k]=s;
        }
    }
}

/* Quasi-Fermi potentials are clamped to the span of the carrier-terminal
   voltages: in steady state without external generation, drift-diffusion
   with SRH/Auger/radiative recombination obeys a maximum principle
   (min V_c <= phi_n,phi_p <= max V_c).  The exact bound also pins floating
   regions fed only by thermal generation (a MOS inversion layer) whose
   continuity block is numerically near-singular. */
static double QF_MARGIN = 0.;
static void clamp_qf(Dev *d);
/* GUI hooks, touched from another thread while a solve runs: a cooperative
   stop request (checked once per Gummel iteration; the solver then falls
   back to the last converged bias point) and a progress record:
   0 continuation fraction t of the running ramp, 1 Gummel iteration,
   2 residual (V), 3 accepted continuation steps, 4 phase (0 idle,
   1 equilibrium, 2 gate ramp, 3 bias ramp), 5 total Gummel iterations. */
static volatile int g_stop = 0;
static volatile double g_prog[8];
/* One Gummel solve at fixed terminal voltages.
   Iteration k, state x_k=(psi_k,phi_n,k,phi_p,k):
     carriers + field-dependent mobility from x_k -> continuity at psi_k
     (currents evaluated here, exactly conservative) -> phi_n*,phi_p* ->
     Poisson -> psi* ;  g(x_k)=(psi*,phi_n*,phi_p*) -> Anderson mix -> x_{k+1}.
   The accepted state is psi_k with its own continuity solution. */
static int gummel(Dev *d, const double *Va, int maxit, double gtol, int *iters, double *res){
    size_t N=NN(d); int nc=d->n_cons;
    double lo=d->vlo-QF_MARGIN, hi=d->vhi+QF_MARGIN, nt0=newton_tol(d,Va);
    double I[NC_MAX],S[NC_MAX],Iold[NC_MAX]; int haveI=0;
    double *xk=d->wk[6], *dqn=d->Jx, *dqp=d->Jy;
    double *qn0=d->Jz, *qp0=d->R_tot;       /* phi_n,p entering the iteration (display arrays are free here) */
    double itol = d->tol_c>0. ? d->tol_c : 1e-6;
    /* impact ionisation: the generation is lagged one iteration, so the
       multiplication builds up as a geometric series (ratio = ionisation
       integral, 0.8-0.95 near breakdown).  Track the total generation Gs (a
       sum of positive terms, resolved far better than a contact flux) and
       accept only when its change AND the extrapolated remainder of the
       series are below tol_ii * Gs.  The continuity solves run tighter. */
    const int iion=(d->models&(256|1024))!=0;       /* (band-to-band tunnelling is lagged the same way) */
    const double tol_ii=fmax(itol,1e-4);
    double Gs_old=-1., dG_old=0., ii_rel=1., ii_best=1e300, Erem=0.;
    double brtol0=d->bicg_rtol;
    if(iion && d->bicg_rtol>1e-8) d->bicg_rtol=1e-8;
    d->ii_err=0.;
    apply_bc(d,Va);
    aa_reset(d);
    /* start from a Poisson-consistent potential for the predicted phi_n,p */
    poisson_newton(d,Va,fmax(nt0,1e-6),100);
    int it, conv=0, it_mark=0, stall=0, ntight=0, loose=0; double dpsi=1.,dq=1., best=1e300, prev=1., best_mark=1e300;
    for(it=1;it<=maxit;it++){
        if(g_stop) break;
        double t0=wtime();
        clamp_qf(d);
        memcpy(qn0,d->phi_n,N*sizeof(double)); memcpy(qp0,d->phi_p,N*sizeof(double));
        rebuild_np(d);
        upd_mob(d);
        tun_update(d,Va);
        te_update(d,Va);
        ii_update(d);
        int iiok=1;
        if(iion){
            double Gs=0.;
            #pragma omp parallel for reduction(+:Gs) schedule(static) if(N>PAR_MIN)
            for(size_t k=0;k<N;k++) Gs+=d->gii[k];
            Gs-=d->gopt_sum;                       /* (light is a fixed source) */
            if(Gs>0.){
                if(Gs_old<0.){ iiok=0; Erem=Gs; }
                else {
                    double dG=fabs(Gs-Gs_old), rho = dG_old>0. ? dG/dG_old : 0.;
                    if(rho>0.99) rho=0.99;
                    Erem = dG + dG*rho/(1.-rho);
                    iiok = dG<=tol_ii*Gs && Erem<=tol_ii*Gs;
                    dG_old=dG;
                }
                ii_rel=Erem/Gs; Gs_old=Gs;
            } else { Erem=0.; ii_rel=0.; }
        }
        double t1=wtime(); d->t_mob+=t1-t0;
        double dn=0.,dp=0.;
        if(!solve_cont(d,0,dqn,lo,hi,&dn)) break;
        if(!solve_cont(d,1,dqp,lo,hi,&dp)) break;
        double t2=wtime(); d->t_cont+=t2-t1;
        dq=fmax(dn,dp);
        terminal_currents(d,I,S);
        d->t_cur+=wtime()-t2;
        int icv=haveI, icl=haveI;               /* icl: stable to 1e-4 (metal-contact noise floor) */
        if(haveI) for(int c=0;c<nc;c++){
            if(fabs(I[c]-Iold[c])>fmax(itol*fabs(I[c]),3e-14*S[c])) icv=0;
            if(fabs(I[c]-Iold[c])>fmax(fmax(itol,1e-4)*fabs(I[c]),3e-14*S[c])) icl=0;
        }
        if(iion && !iiok){                      /* generation below the current resolution: nothing to converge */
            double Sm=0.; for(int c=0;c<nc;c++) if(S[c]>Sm) Sm=S[c];
            if(Q*Erem<=3e-14*Sm) iiok=1;
        }
        loose = icl ? loose+1 : 0;
        memcpy(Iold,I,sizeof(double)*nc); haveI=1;
        /* Poisson from the new quasi-Fermi potentials */
        memcpy(xk,d->phi,N*sizeof(double));
        #pragma omp parallel for schedule(static) if(N>PAR_MIN)
        for(size_t k=0;k<N;k++){                 /* neutral-region predictor */
            if(d->kind[k]!=K_SEMI || d->con_mask[k]) continue;
            double n=d->n[k],p=d->p[k],D=dnet_ion(d,k);
            double den=fmax(n+p,D); if(!(den>0.)) continue;
            d->phi[k]+=(n*dqn[k]+p*dqp[k])/den;
        }
        double ntol=fmax(nt0,d->ntol_fac*fmin(prev,1.));
        double t3=wtime();
        int pok=poisson_newton(d,Va,ntol,100);
        d->t_pois+=wtime()-t3;
        dpsi=0.;
        #pragma omp parallel for reduction(max:dpsi) schedule(static) if(N>PAR_MIN)
        for(size_t k=0;k<N;k++){ double a=fabs(d->phi[k]-xk[k]); if(a>dpsi) dpsi=a; }
        if(d->verbose>1)
            fprintf(stderr,"  gummel %3d dpsi=%.3e dq=%.3e I0=%.6e aa=%d\n",it,dpsi,dq,nc?I[0]:0.,d->aa_n);
        if(dpsi!=dpsi || dq!=dq) break;
        double r=fmax(dpsi,dq);
        g_prog[1]=it; g_prog[2]=r; g_prog[5]=(double)(d->gummel_its+it);
        if(dq<gtol && dpsi<gtol && icv && iiok && pok){   /* accept psi_k + its carriers */
            memcpy(d->phi,xk,N*sizeof(double)); conv=1; break;
        }
        /* Poisson failed and nothing moved: the next iteration would repeat
           this one (an overflowed density after a quasi-Fermi clamp) */
        if(!pok && dq<gtol && dpsi<gtol){
            if(d->verbose) fprintf(stderr,"semisim: Poisson solve failed with nothing moving - not converged\n");
            break;
        }
        /* metal contacts: potentials converged but a terminal current keeps
           moving - the current is carried by a trace carrier (the reverse
           current of a Schottky barrier, fed by emission and tunnelling into
           its depletion region) whose density the continuity solves leave at
           the BiCGSTAB tolerance, a false fixed point.  Tighten that tolerance
           (it stays tight for this device), then the residual floor, and keep
           iterating. */
        if(d->n_te>0 && r<=1e3*gtol && !icv && haveI){
            if(++stall>=3+3*ntight){
                int did=0;
                if(d->bicg_rtol>1.01e-10){ d->bicg_rtol=fmax(d->bicg_rtol*1e-2,1e-10); did=1; }
                else if(d->n_te>0 && d->cont_atol_f>1e-6){ d->cont_atol_f*=1e-3; did=1; }
                if(did){
                    stall=0; ntight++; best_mark=1e300; it_mark=it;
                    if(d->verbose) fprintf(stderr,"semisim: terminal current not settling - continuity tolerance %.0e, floor %.0e\n",
                                           d->bicg_rtol,CONT_ATOL*d->cont_atol_f);
                } else if(d->n_te>0 && loose>=8 && iiok && pok){
                    /* nothing left to tighten: the reverse current of a metal
                       contact is carried by trace electrons across a depletion
                       region (tens of kT per mesh step) whose density settles
                       only to ~1e-5; accept it once stable to 1e-4 */
                    memcpy(d->phi,xk,N*sizeof(double)); conv=1;
                    if(d->verbose) fprintf(stderr,"semisim: accepted at the metal-contact noise floor (res %.2e)\n",r);
                    break;
                }
            }
        } else stall=0;
        prev=r;
        /* slow but steady convergence is fine (high-current Gummel); stop
           only on stagnation: best residual not halved within 60 iterations.
           A stagnating iterate is still accepted if it is within 1e3*gtol and
           every terminal current is stable to tol_c (or below its round-off
           floor): that is the noise floor of a floating region (the n- base
           of a blocking thyristor, fed only by generation), whose majority
           quasi-Fermi level double precision cannot pin any tighter. */
        if(r<0.5*best_mark){ best_mark=r; it_mark=it; }
        if(iion && ii_rel<0.5*ii_best){ ii_best=ii_rel; it_mark=it; }   /* slow multiplication is progress */
        if(it-it_mark>20 && r<=1e3*gtol && icv && iiok && pok){
            memcpy(d->phi,xk,N*sizeof(double)); conv=1;
            if(d->verbose) fprintf(stderr,"semisim: accepted at noise floor (res %.2e)\n",r);
            break;
        }
        if(it-it_mark>60) break;
        if(r<best) best=r;
        else if(r>30.*best) aa_reset(d);          /* AA went astray: restart */
        double t4=wtime();
        double *xx[3]={xk,qn0,qp0}, *gg[3]={d->phi,d->phi_n,d->phi_p};
        aa_step(d,xx,gg);
        d->t_aa+=wtime()-t4;
    }
    if(it>maxit) it=maxit;
    if(iion && brtol0>1e-8 && d->bicg_rtol==1e-8) d->bicg_rtol=brtol0;   /* (a metal-contact tightening stays) */
    if(iion) d->ii_err=Q*Erem;
    d->gummel_its+=it; *iters=it; *res=fmax(dpsi,dq);
    return conv;
}

/* ================================================= continuation */
static void save_state(Dev *d, double **h){
    size_t N=NN(d);
    memcpy(h[0],d->phi,N*sizeof(double));
    memcpy(h[1],d->phi_n,N*sizeof(double));
    memcpy(h[2],d->phi_p,N*sizeof(double));
}
static void load_state(Dev *d, double **h){
    size_t N=NN(d);
    memcpy(d->phi,h[0],N*sizeof(double));
    memcpy(d->phi_n,h[1],N*sizeof(double));
    memcpy(d->phi_p,h[2],N*sizeof(double));
    /* (Fermi-Dirac: the factors belong to the restored state, not to the
       failed step - the densities follow from the quasi-Fermi levels) */
    if((d->models&4096) && g_fdtab && !g_fd_frozen){
        #pragma omp parallel for schedule(static) if(N>PAR_MIN)
        for(size_t k=0;k<N;k++){
            if(d->kind[k]!=K_SEMI) continue;
            const Mat *m=MK(d,k); double n,p,a,b;
            np_fd(d,k,d->phi[k],d->phi_n[k],d->phi_p[k],&n,&p,&a,&b);
            d->fdn[k]=fd_lngam(n/m->Nc); d->fdp[k]=fd_lngam(p/m->Nv);
        }
    }
}
static void clamp_qf(Dev *d){
    size_t N=NN(d); double lo=d->vlo-QF_MARGIN, hi=d->vhi+QF_MARGIN;
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++){
        if(d->phi_n[k]<lo) d->phi_n[k]=lo; else if(d->phi_n[k]>hi) d->phi_n[k]=hi;
        if(d->phi_p[k]<lo) d->phi_p[k]=lo; else if(d->phi_p[k]>hi) d->phi_p[k]=hi;
    }
}

/* First-step predictor: the quasi-neutral region attached to each ohmic
   contact moves rigidly with that contact's voltage change. */
static void region_shift(Dev *d, const double *dV){
    if(d->unstr){ region_shift_g(d,dV); return; }
    size_t N=NN(d);
    unsigned char *mark=calloc(N,1); if(!mark) return;
    size_t *q=(size_t*)d->wk[0];
    for(int c=0;c<d->n_cons;c++){
        if(d->cons[c].bc!=0 || fabs(dV[c])<1e-15) continue;
        size_t head=0,tail=0; int type=0;
        for(size_t k=0;k<N;k++) if(d->con_mask[k]==c+1 && d->kind[k]==K_SEMI && !mark[k]){
            mark[k]=(unsigned char)(c+1); q[tail++]=k;
            if(!type){ double D=d->Nd[k]-d->Na[k]; type = D>0.?1:(D<0.?-1:0); }
        }
        if(!type) continue;
        while(head<tail){
            size_t k=q[head++]; int i,j,l; unidx(d,k,&i,&j,&l);
            for(int dir=0;dir<6;dir++){
                size_t kb; double h,ar;
                if(!nbr(d,i,j,l,dir,&kb,&h,&ar) || mark[kb] || d->kind[kb]!=K_SEMI) continue;
                if(d->con_mask[kb] && d->con_mask[kb]!=c+1) continue;
                double D=d->Nd[kb]-d->Na[kb]; if(D*type<=0.) continue;
                double maj = type>0 ? d->n[kb] : d->p[kb];
                if(maj<0.5*dnet_ion(d,kb)) continue;   /* (the ionised doping: p+ 4H-SiC holds ~6 %) */
                mark[kb]=(unsigned char)(c+1); q[tail++]=kb;
            }
        }
        for(size_t t=0;t<tail;t++){
            size_t k=q[t]; if(d->con_mask[k]) continue;
            d->phi[k]+=dV[c]; d->phi_n[k]+=dV[c]; d->phi_p[k]+=dV[c];
        }
    }
    free(mark);
}

static int equilibrium(Dev *d){
    double Va[NC_MAX];
    d->e_n=0;                                   /* no sweep history */
    for(int c=0;c<d->n_cons;c++) Va[c] = d->cons[c].bc==2 ? d->cons[c].V : 0.;
    init_eq(d);
    mob0_init(d);
    set_vrange(d,Va);
    apply_bc(d,Va);
    g_prog[4]=1.;
    int ok=poisson_newton(d,Va,newton_tol(d,Va),300);
    rebuild_np(d); upd_mob(d);
    /* Fermi-Dirac: the factors were those of the start; the equilibrium of
       the exact densities by refreshing them (a contraction: d ln gamma /
       d ln n > -1/2) */
    if((d->models&4096) && d->fdd){
        size_t N=NN(d); double *o=(double*)malloc(N*sizeof(double));   /* (not a wk[] buffer: poisson_newton's scratch) */
        for(int r=0;r<100 && ok && o;r++){
            memcpy(o,d->fdn,N*sizeof(double));
            ok=poisson_newton(d,Va,newton_tol(d,Va),300);
            rebuild_np(d); upd_mob(d);
            double e=0.; for(size_t k=0;k<N;k++) e=fmax(e,fabs(d->fdn[k]-o[k]));
            if(d->verbose>1) fprintf(stderr,"  equilibrium: Fermi-Dirac factors changed by %.2e\n",e);
            if(e<1e-10) break;
        }
        free(o);
    }
    for(int c=0;c<d->n_cons;c++) d->cons[c].Vprev=Va[c];
    d->have_solution=1;
    if(d->verbose) fprintf(stderr,"semisim: equilibrium %s (newton its %ld)\n",ok?"ok":"NOT converged",d->newton_its);
    return ok;
}

static int PRED_ON = 1;            /* env SEMISIM_PRED=0: no sweep predictor */
static double GROW_SLOW = 2.2;     /* step growth after a slow (>25 its) step - iterations are set by the
                                      Gummel contraction rate there, not by the step: fewer, longer steps
                                      (2.2: -24 % iterations over the templates; env SEMISIM_GROW) */
static double gummel_tol(const Dev *d){
    double g=d->tol_p; if(!(g>0.)) g=1e-9;
    if(g>1e-4) g=1e-4; if(g<1e-13) g=1e-13;
    return g;
}

static int dc_step(Dev *d, const double *Va, int maxg, double gtol, int last, int retry, int *its, double *res);
static int nw_dc_on(Dev *d);
/* Adaptive continuation from the voltages of the last solution (Vprev) to
   the requested ones (V), all contacts ramped together. */
static int cont_path(Dev *d){
    int nc=d->n_cons; double Vf[NC_MAX],Vt[NC_MAX],Va[NC_MAX],dV[NC_MAX];
    double span=0.;
    for(int c=0;c<nc;c++){ Vf[c]=d->cons[c].Vprev; Vt[c]=d->cons[c].V;
                           if(fabs(Vt[c]-Vf[c])>span) span=fabs(Vt[c]-Vf[c]); }
    int maxg = d->max_gummel>0 ? d->max_gummel : 100;
    double gtol=gummel_tol(d);
    size_t N=NN(d);
    mob0_init(d); upd_mob(d);
    save_state(d,d->h1);
    /* The last state solved to the full tolerance (and its voltages): the
       start, then every sub-step solved that far.  A failed continuation
       ends there unless its last sub-step can be solved fully. */
    double Vv[NC_MAX]; int h1_full=1;
    save_state(d,d->hv); for(int c=0;c<nc;c++) Vv[c]=Vf[c];
    /* With impact ionisation or band-to-band tunnelling, on the way out -
       when the step widens the span of the carrier terminals' voltages,
       towards breakdown - every sub-step is solved to the full tolerance
       with settled terminal currents: near and past breakdown a loosely
       solved sub-step can pass for converged with its avalanche current
       orders of magnitude off (the Newton update is tiny along the nearly
       singular direction) - a PN diode asked for -20 V reported -17.2 V
       reached, 1 V past its breakdown, with the current of 16.2 V.  On the
       way back the sub-steps stay loose (the end is solved fully, and a
       failure keeps only a fully solved state): a loose sub-step can cross
       a fold, where the branch it is on ends - solved fully, the sub-steps
       from a snapback's high-current branch at 41 V back to 0 V stalled at
       its holding point (31.9 V). */
    int strict=0;
    if(d->models&(256|1024)){
        double flo=0.,fhi=0.,tlo=0.,thi=0.; int any=0;
        for(int c=0;c<nc;c++){
            if(d->cons[c].bc==2 && !d->cons[c].ntp) continue;   /* (as set_vrange) */
            if(!any){ flo=fhi=Vf[c]; tlo=thi=Vt[c]; any=1; continue; }
            if(Vf[c]<flo) flo=Vf[c];
            if(Vf[c]>fhi) fhi=Vf[c];
            if(Vt[c]<tlo) tlo=Vt[c];
            if(Vt[c]>thi) thi=Vt[c];
        }
        strict = thi-tlo > fhi-flo+1e-9;
    }
    /* Sweep predictor: when this bias change continues the previous one in
       the same direction (the next point of a sweep), the first step starts
       from the secant extrapolation x1 + r (x1 - x2) of the states after and
       before the previous solve (error O(dV^2) instead of O(dV)), not from
       the neutral-region shift.  A failed first step falls back to the shift. */
    double rx=0.;
    if(PRED_ON && d->e_n>=1 && span>0.){
        double num=0.,den=0.,err=0.; int same=1;
        for(int c=0;c<nc;c++){
            double a=Vt[c]-Vf[c], b=Vf[c]-d->Ve2[c]; num+=a*b; den+=b*b;
            if(fabs(Vf[c]-d->Ve1[c])>1e-12) same=0;
        }
        if(same && den>0.){
            double r=num/den;
            for(int c=0;c<nc;c++){ double a=Vt[c]-Vf[c], b=Vf[c]-d->Ve2[c]; err=fmax(err,fabs(a-r*b)); }
            /* r < 0: back towards the older state (the secant steps of a floating
               terminal) - interpolation for -1 <= r < 0 */
            if(r>=-2. && r<=3. && fabs(r)>1e-12 && err<=1e-9+1e-6*span) rx=r;
        }
    }
    int first=1;
    /* the first sub-step: 0.1 V for the Gummel loop; the coupled Newton
       takes 0.3 V, the whole step after a sweep predictor */
    const int nwdc = span>0. && nw_dc_on(d);
    double t=0., tp=-1., dt = span>0. ? (nwdc ? (rx!=0. ? 1. : fmin(1.,0.3/span)) : fmin(1.,0.1/span)) : 1.;
    int ok_all=0, its=0, steps=0, fails=0, cfail=0, slow=0; double res=0.;
    /* With impact ionisation a failure near breakdown is physical (the
       multiplication diverges whatever the step): give up after three
       failed sub-steps in a row instead of shrinking the step to 2e-5. */
    int max_cfail = (d->models&(256|1024)) ? 3 : 1<<30;
    g_prog[0]=0.; g_prog[3]=0.;
    for(int guard=0;guard<5000;guard++){
        if(g_stop) break;
        double tn=fmin(1.,t+dt);
        for(int c=0;c<nc;c++) Va[c]=Vf[c]+tn*(Vt[c]-Vf[c]);
        set_vrange(d,Va);
        if(tp>=0.){
            double r=(tn-t)/(t-tp);
            #pragma omp parallel for schedule(static) if(N>PAR_MIN)
            for(size_t k=0;k<N;k++){
                for(int a=0;a<3;a++){
                    double x1=d->h1[a][k], x2=d->h2[a][k];
                    double *dst = a==0?d->phi:(a==1?d->phi_n:d->phi_p);
                    dst[k]=x1+r*(x1-x2);
                }
            }
        } else if(rx!=0.){
            double r=tn*rx;
            #pragma omp parallel for schedule(static) if(N>PAR_MIN)
            for(size_t k=0;k<N;k++){
                for(int a=0;a<3;a++){
                    double x1=d->h1[a][k], x2=d->e2[a][k];
                    double *dst = a==0?d->phi:(a==1?d->phi_n:d->phi_p);
                    dst[k]=x1+r*(x1-x2);
                }
            }
        } else {
            load_state(d,d->h1);
            if(span>0.){
                for(int c=0;c<nc;c++) dV[c]=(tn-t)*(Vt[c]-Vf[c]);
                region_shift(d,dV);
            }
        }
        if(first){                               /* the history now holds this start state */
            for(int a=0;a<3;a++) memcpy(d->e2[a],d->h1[a],N*sizeof(double));
            first=0;
        }
        /* The start's quasi-Fermi potentials are clamped to the span of its
           own voltages and the step's together.  Clamped to the step's alone,
           a level left at a bias the step comes back from lands far above (or
           below) a potential the step has not moved yet - psi in a depletion
           layer - and the density overflows: p = 1e59 across a 4H-SiC PiN on
           its way back from -1200 V, which the Gummel loop then took for
           converged.  The solve's first Poisson step moves psi; its own
           iterations clamp to the step's range. */
        {
            double vlo=d->vlo, vhi=d->vhi;
            for(int c=0;c<nc;c++){
                if(d->cons[c].bc==2 && !d->cons[c].ntp) continue;   /* (as set_vrange) */
                double v=Vf[c]+t*(Vt[c]-Vf[c]);
                if(v<d->vlo) d->vlo=v;
                if(v>d->vhi) d->vhi=v;
            }
            clamp_qf(d);
            d->vlo=vlo; d->vhi=vhi;
        }
        apply_bc(d,Va); rebuild_np(d);
        /* (with avalanche a failure counts against max_cfail: the Gummel
           loop at once) */
        const int fullstep = tn>=1. || strict;
        int ok=dc_step(d,Va,maxg,gtol,fullstep,cfail>0||dt*span<=0.02||(d->models&(256|1024)),&its,&res);
        d->conv_iter=its; d->conv_res=res;
        if(d->verbose)
            fprintf(stderr,"semisim: step t=%.4f (V0=%.4f) %s its=%d res=%.2e\n",
                    tn,nc?Va[0]:0.,ok?"ok":"FAIL",its,res);
        if(ok){
            double *tmp[3]={d->h2[0],d->h2[1],d->h2[2]};
            for(int a=0;a<3;a++){ d->h2[a]=d->h1[a]; d->h1[a]=tmp[a]; }
            save_state(d,d->h1);
            h1_full = fullstep || d->dc_used!=1;      /* (the Gummel loop always solves to gtol) */
            if(h1_full){ save_state(d,d->hv); for(int c=0;c<nc;c++) Vv[c]=Va[c]; }
            tp=t; t=tn; steps++;
            g_prog[0]=t; g_prog[3]=steps;
            for(int c=0;c<nc;c++) d->cons[c].Vprev=Va[c];
            if(t>=1.){ ok_all=1; break; }
            /* grow on easy steps; never shrink after a success (with a
               linearly converging Gummel map the iteration count is set by
               the contraction rate, not by the step length) */
            if(d->dc_used==1){
                /* by the predictor's error (the first Newton update, ~ dt^2
                   for the secant predictor): aim at ~4 (0.1 V) */
                double g=sqrt(4./fmax(d->dc_w1,1e-3));
                g=fmin(fmax(g,0.7),slow>0?1.5:3.);
                if(d->dc_nwits>12) g=fmin(g,1.2);
                dt*=g;
            } else dt*= its<=8 ? 2.0 : (its<=25 ? 1.5 : GROW_SLOW);
            if(slow>0) slow--;
            cfail=0;
        } else {
            fails++; cfail++; rx=0.; slow=3;
            if(span==0. || dt*span<2e-5 || cfail>=max_cfail){ break; }
            dt*=0.3;
        }
    }
    if(ok_all && span>0.){
        for(int c=0;c<nc;c++){ d->Ve2[c]=Vf[c]; d->Ve1[c]=Vt[c]; }
        d->e_n = d->e_n<2 ? d->e_n+1 : 2;
    } else if(!ok_all) d->e_n=0;
    if(!ok_all && (span>0. || g_stop)){
        /* keep the last converged state (partial bias): the last sub-step if
           it was solved to the full tolerance or can be now, else the last
           state that was (at worst the start) */
        load_state(d,d->h1);
        for(int c=0;c<nc;c++) Va[c]=d->cons[c].Vprev;
        set_vrange(d,Va); apply_bc(d,Va); rebuild_np(d); upd_mob(d);
        int full=h1_full;
        if(!full && !g_stop){
            int it2=0; double r2=0.;
            clamp_qf(d); apply_bc(d,Va); rebuild_np(d);
            full=dc_step(d,Va,maxg,gtol,1,!nw_dc_on(d),&it2,&r2);   /* (Newton alone where it fits: quick) */
            if(d->verbose) fprintf(stderr,"semisim: the kept sub-step solved to the full tolerance: %s (%d its)\n",
                                   full?"ok":"FAIL",it2);
        }
        if(!full){
            load_state(d,d->hv);
            for(int c=0;c<nc;c++){ Va[c]=Vv[c]; d->cons[c].Vprev=Vv[c]; }
            set_vrange(d,Va); apply_bc(d,Va); rebuild_np(d); upd_mob(d);
        }
        if(d->verbose) fprintf(stderr,"semisim: continuation stopped at t=%.4f, kept V0=%.4f\n",t,nc?Va[0]:0.);
    }
    return ok_all;
}

/* Bias path: when MOS gates and carrier terminals both change, ramp the
   gates first (carrier terminals held), then the terminals - the order of a
   real measurement.  Ramping both together drags e.g. an IGBT through
   channel formation and the onset of high injection at the same time. */
static void report_currents(Dev *d, int ok_all);
static int run_continuation(Dev *d){
    int nc=d->n_cons, gch=0, cch=0, ok_all;
    for(int c=0;c<nc;c++){
        if(fabs(d->cons[c].V-d->cons[c].Vprev)<=1e-12) continue;
        if(d->cons[c].bc==2) gch=1; else cch=1;
    }
    if(gch && cch){
        double Vt[NC_MAX];
        for(int c=0;c<nc;c++){ Vt[c]=d->cons[c].V; if(d->cons[c].bc!=2) d->cons[c].V=d->cons[c].Vprev; }
        if(d->verbose) fprintf(stderr,"semisim: gate ramp first\n");
        g_prog[4]=2.;
        ok_all=cont_path(d);
        for(int c=0;c<nc;c++) d->cons[c].V=Vt[c];
        g_prog[4]=3.;
        if(ok_all) ok_all=cont_path(d);
    } else { g_prog[4]= gch ? 2. : 3.; ok_all=cont_path(d); }
    report_currents(d,ok_all);
    return ok_all;
}
/* the terminal currents of the present state (end of a solve, a set state) */
static void tr_displacement(Dev *d, double *I, double *fd);
static int weighted_currents(Dev *d, double *Iw, double *Sw);
/* the weighted terminal currents are on unless SEMISIM_WCUR=0 (the contact fluxes, as before 0.2.9);
   not with impact ionisation or band-to-band tunnelling on (report_currents): near breakdown their
   tiny floors held the open-base transistor's floating base to a balance its solve could not meet
   (BV_CEO 2.2 V instead of 3.5 V) - the breakdown sweeps keep the contact fluxes they were checked on */
static int wcur_enabled(void){
    static int on=-1;
    if(on<0){ const char *e=getenv("SEMISIM_WCUR"); on = !(e && e[0]=='0'); }
    return on;
}
static void report_currents(Dev *d, int ok_all){
    int nc=d->n_cons;
    double I[NC_MAX],S[NC_MAX],fd[NC_MAX],Ir[NC_MAX];
    terminal_currents(d,I,S);
    for(int c=0;c<nc;c++){ fd[c]=0.; Ir[c]=I[c]; }
    if(d->tr_on) tr_displacement(d,I,fd);   /* transient: + dQ/dt of every electrode */
    /* Terminal currents and their resolution floors.  The flux out of a
       contact is a small difference of large drift and diffusion terms when
       the contact region is heavily doped: its round-off floor is ~3e-14 of
       the flux magnitudes S (the continuity solves resolve relative densities
       to ~1e-14).  By Kirchhoff the same current is also minus the sum of the
       other terminals, whose floors may be far lower (a p+ anode against a
       lightly doped cathode): report whichever estimate is better resolved.
       If the observed mismatch exceeds the floors, scale them up (honest
       error bars for a partially converged state). */
    /* gates (tunnelling current, 0 without it) take part in the sum but
       always report their own, directly evaluated current */
    double ks=0., F=0., fl[NC_MAX], Iv[NC_MAX], Fv[NC_MAX]; int ncar=0;
    for(int c=0;c<nc;c++){ ks+=I[c]; fl[c]=3e-14*S[c]+fd[c]; F+=fl[c]; if(d->cons[c].bc!=2) ncar++; }
    double scl = F>0. ? fmax(1.,2.*fabs(ks)/F) : 1.;
    for(int c=0;c<nc;c++){
        double iv=I[c], fv=fl[c], fo=F-fl[c];
        if(d->cons[c].bc!=2 && ncar>1 && fo<fv){ iv=-(ks-I[c]); fv=fo; }
        Iv[c]=iv; Fv[c]=fv*scl;
    }
    /* Steady state: the same currents by weight functions (weighted_currents),
       which do not see the contact regions' round-off.  They are exact for a
       state that conserves the total current at every node; the solver's
       residuals at interior nodes enter them instead (large under strong
       generation: light).  So a terminal takes its weighted current where
       the two evaluations agree within the contact flux's floor - the
       weighted one is then the precise one, its floor its own round-off -
       and keeps the contact flux, with the disagreement as its floor, where
       they do not. */
    int need=0;                               /* (every carrier current already to 1e-9: nothing to gain) */
    for(int c=0;c<nc;c++) if(d->cons[c].bc!=2 && !(Fv[c]<=1e-9*fabs(Iv[c]))) need=1;
    if(!d->tr_on && ok_all && need && wcur_enabled() && !(d->models&(256|1024))){
        double Iw[NC_MAX],Sw[NC_MAX];
        if(weighted_currents(d,Iw,Sw))
            for(int c=0;c<nc;c++){
                if(!(Sw[c]>=0.) || d->cons[c].bc==2) continue;
                double dif=fabs(Iw[c]-Iv[c]), fw=3e-14*Sw[c];
                if(dif<=Fv[c]+fw){ Iv[c]=Iw[c]; Fv[c]=fw+1e-12*fabs(Iw[c]); }
                else if(dif>Fv[c]) Fv[c]=dif;
            }
    }
    for(int c=0;c<nc;c++){
        d->cons[c].I=Iv[c]; d->cons[c].Iflr=Fv[c]+(ok_all ? d->ii_err : 0.);   /* (a failed point keeps its partial-state floor) */
        d->cons[c].Iraw=Ir[c];
    }
}

/* ============================================ unstructured (graph) transport
   The same finite-volume equations as the tensor code, with the neighbours
   and the box-method geometry taken from the CSR graph (d->unstr = 1):
   edge length gh, dual face area ga, control volume gvol.  Matrix
   off-diagonals are stored per directed edge (gval), the diagonal in A.c. */

static void poisson_core_g(Dev *d, const double *phi, int build, double *F){
    size_t N=NN(d); double *dgv=d->A.c;
    const int fdx=(d->models&4096) && g_fdtab && !g_fd_frozen;
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++){
        int e0=d->grp[k], e1=d->grp[k+1];
        if(is_dir(d,k)){
            F[k]=0.;
            if(build){ dgv[k]=1.; for(int e=e0;e<e1;e++) d->gval[e]=0.; d->sc[k]=1.; }
            continue;
        }
        double ek=d->eps[k], pk=phi[k], f=0., dg=0.;
        for(int e=e0;e<e1;e++){
            size_t kb=d->gcol[e]; double eb=d->eps[kb], cf=(2.*ek*eb/(ek+eb))*d->ga[e]/d->gh[e];
            f+=cf*(phi[kb]-pk); dg+=cf;
            if(build) d->gval[e]= is_dir(d,kb) ? 0. : -cf;
        }
        double vol=d->gvol[k];
        if(d->kind[k]==K_SEMI){
            const Mat *m=&d->mats[d->mat_idx[k]];
            double n=nK(d,k,pk,d->phi_n[k]), p=pK(d,k,pk,d->phi_p[k]), dnp=(n+p)/m->VT;
            if(fdx){ double a,b; np_fd(d,k,pk,d->phi_n[k],d->phi_p[k],&n,&p,&a,&b); dnp=a-b; }   /* (Fermi-Dirac: exact) */
            if(ion_node(d,k)){                    /* incompletely ionised dopants */
                double Np,dNp,Nm,dNm; ion_eval(d,k,n,p,&Np,&dNp,&Nm,&dNm);
                f +=vol*Q*(p-n+Np-Nm+d->Nf[k]);
                dg+=vol*Q*(dnp-dNp+dNm);
            } else {
                f +=vol*Q*(p-n+d->Nd[k]-d->Na[k]+d->Nf[k]);
                dg+=vol*Q*dnp;
            }
            if(d->tr_rp && d->tr_rp[k]<d->tr_rp[k+1]){       /* charge in deep traps */
                double rho,drho; trap_rho_psi(d,k,n,p,m->VT,&rho,&drho);
                f+=vol*Q*rho; dg-=vol*Q*drho;
            }
        } else f+=vol*Q*d->Nf[k];
        F[k]=f;
        if(build){ dgv[k]=dg; d->sc[k]=dg; }
    }
}

static inline void face_flux_g(const Dev *d, size_t ka, size_t kb, int ue, double h, double ar,
                               double *Jn, double *Jp, double *Sn, double *Sp){
    const Mat *ma=MK(d,ka);
    double VT=ma->VT, dps=(d->phi[kb]-d->phi[ka])/VT;
    double Dn=dps+dlnc(d,ka,kb), Dp=dps-dlnv(d,ka,kb);
    double gn=Q*ar*(double)d->gmu[0][ue]*VT/h, gp=Q*ar*(double)d->gmu[1][ue]*VT/h;
    double a1=gn*d->n[kb]*B(Dn), a2=gn*d->n[ka]*B(-Dn);
    double b1=gp*d->p[ka]*B(Dp), b2=gp*d->p[kb]*B(-Dp);
    *Jn=a1-a2; *Jp=b1-b2; *Sn=a1+a2; *Sp=b1+b2;
}

/* edge mobilities (Lombardi: the field normal to the edge from the node
   gradients, |grad psi|^2 - (grad psi . t)^2) */
/* Mobility anisotropy of a hexagonal crystal on the prism mesh: the tensor
   projected on edge k-kp, mu_edge/mu_perp = 1 + (a-1) t_c^2 with a = mu_par/
   mu_perp and t_c the edge's direction cosine with the c-axis (Dev.caxis). */
static inline double ani_edge_g(const Dev *d, size_t k, size_t kp, double a){
    if(d->caxis<0 || !(a>0.) || a==1.) return 1.;
    double dv[3], L2=0.;
    for(int q=0;q<3;q++){ dv[q]=d->gpos[3*kp+q]-d->gpos[3*k+q]; L2+=dv[q]*dv[q]; }
    return L2>0. ? 1.+(a-1.)*dv[d->caxis]*dv[d->caxis]/L2 : 1.;
}
static void upd_mob_ref_g(Dev *d, const double *qn_, const double *qp_){
    size_t N=NN(d);
    const int sat=(d->models&4)!=0, lb=(d->models&16)!=0;
    if(lb && d->lbc) coul_update(d,qn_,qp_);
    if(lb){
        #pragma omp parallel for schedule(static) if(N>PAR_MIN)
        for(size_t k=0;k<N;k++){
            if(d->kind[k]==K_SEMI && d->qd[k]<0.5) g_grad(d,d->phi,k,d->ggrad+3*k);
            else { d->ggrad[3*k]=d->ggrad[3*k+1]=d->ggrad[3*k+2]=0.; }
        }
    }
    #pragma omp parallel for schedule(dynamic,256) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++){
        for(int e=d->grp[k];e<d->grp[k+1];e++){
            size_t kp=d->gcol[e]; if(kp<k) continue;          /* each undirected edge once */
            int ue=d->gue[e];
            if(d->kind[k]!=K_SEMI || d->kind[kp]!=K_SEMI){ d->gmu[0][ue]=d->gmu[1][ue]=0.; continue; }
            const Mat *m=MK(d,k); double h=d->gh[e];
            double mn=0.5*(d->mu_n[k]+d->mu_n[kp]), mp=0.5*(d->mu_p[k]+d->mu_p[kp]);
            mn*=ani_edge_g(d,k,kp,m->ani_n); mp*=ani_edge_g(d,k,kp,m->ani_p);
            if(lb && m->lb_on){
                double Dw=exp(-0.5*(d->qd[k]+d->qd[kp])/LB_LCRIT);
                if(Dw>1e-8){
                    double t[3]; for(int q=0;q<3;q++) t[q]=(d->gpos[3*kp+q]-d->gpos[3*k+q])/h;
                    const double *ga_=d->ggrad+3*k, *gb=d->ggrad+3*kp;
                    double pa=ga_[0]*t[0]+ga_[1]*t[1]+ga_[2]*t[2], pb=gb[0]*t[0]+gb[1]*t[1]+gb[2]*t[2];
                    double Fa=ga_[0]*ga_[0]+ga_[1]*ga_[1]+ga_[2]*ga_[2]-pa*pa;
                    double Fb=gb[0]*gb[0]+gb[1]*gb[1]+gb[2]*gb[2]-pb*pb;
                    double F=sqrt(fmax(0.5*(Fa+Fb),0.));
                    double Nt=0.5*(d->Nd[k]+d->Na[k]+d->Nd[kp]+d->Na[kp]), ic=0.;
                    if(d->lbc && m->lbc_on){
                        double nn=0.5*(nK(d,k,d->phi[k],qn_[k])+nK(d,kp,d->phi[kp],qn_[kp]));
                        ic=coul_inv(m,F,nn,coul_NC(d,k,kp),0.5*(d->Na[k]+d->Na[kp]));
                    }
                    if(m->lb_on&1) mn=lombardi(m,mn,F,Nt,Dw,0,ic);
                    if(m->lb_on&2) mp=lombardi(m,mp,F,Nt,Dw,1,0.);
                }
            }
            double wv=0.;                            /* see upd_mob_ref */
            if(sat){
                double tu[3]; for(int q=0;q<3;q++) tu[q]=(d->gpos[3*kp+q]-d->gpos[3*k+q])/h;
                wv=te_vsat_w(d,k,kp,tu,0);
            }
            if(wv>0.){
                double dps=d->phi[kp]-d->phi[k];
                double Fn=heat_field(qn_[kp]-qn_[k],dps,h), Fp=heat_field(qp_[kp]-qp_[k],dps,h);
                double sn=mob_hf(mn,Fn,m->vsat_n,m->beta_n), sp=mob_hf(mp,Fp,m->vsat_p,m->beta_p);
                mn+=wv*(sn-mn); mp+=wv*(sp-mp);
            }
            d->gmu[0][ue]=(mu_t)mn; d->gmu[1][ue]=(mu_t)mp;
        }
    }
}

static void mob_display_g(Dev *d){
    size_t N=NN(d);
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++){
        if(d->kind[k]!=K_SEMI) continue;
        double sn=0.,sp=0.; int c=0;
        for(int e=d->grp[k];e<d->grp[k+1];e++){
            size_t kb=d->gcol[e];
            if(d->kind[kb]!=K_SEMI) continue;
            const Mat *m=MK(d, k<kb?k:kb);          /* shown across the c-axis */
            sn+=d->gmu[0][d->gue[e]]/ani_edge_g(d,k,kb,m->ani_n);
            sp+=d->gmu[1][d->gue[e]]/ani_edge_g(d,k,kb,m->ani_p); c++;
        }
        if(c){ d->wk[0][k]=sn/c; d->wk[1][k]=sp/c; }
        else { d->wk[0][k]=d->mu_n[k]; d->wk[1][k]=d->mu_p[k]; }
    }
    for(size_t k=0;k<N;k++) if(d->kind[k]==K_SEMI){ d->mu_n[k]=d->wk[0][k]; d->mu_p[k]=d->wk[1][k]; }
}

static void cont_assemble_g(Dev *d, int hole){
    size_t N=NN(d); double *dgv=d->A.c;
    const double *car = hole? d->p : d->n;
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++){
        int e0=d->grp[k], e1=d->grp[k+1];
        if(d->kind[k]!=K_SEMI || car_fix(d,k)){
            dgv[k]=1.; for(int e=e0;e<e1;e++) d->gval[e]=0.;
            d->rhs[k]=(d->kind[k]==K_SEMI)?1.:0.; d->sc[k]=(d->kind[k]==K_SEMI)?car[k]:0.;
            d->dsc[k]=0.;
            continue;
        }
        const Mat *ma=MK(d,k);
        double VT=ma->VT, sk=fmax(car[k],NFLOOR), dg=0., b=0.;
        for(int e=e0;e<e1;e++){
            size_t kb=d->gcol[e]; d->gval[e]=0.;
            if(d->kind[kb]!=K_SEMI) continue;
            double D=(d->phi[kb]-d->phi[k])/VT + (hole ? -dlnv(d,k,kb) : dlnc(d,k,kb));
            double g=d->ga[e]*(double)d->gmu[hole][d->gue[e]]*VT/d->gh[e];
            double self = hole ? g*B(D)  : g*B(-D);
            double nb   = hole ? g*B(-D) : g*B(D);
            dg+=self;
            if(car_fix(d,kb)) b+=nb*car[kb];
            else d->gval[e]=-nb*fmax(car[kb],NFLOOR);
        }
        double R,dRn,dRp; recombKc(d,k,hole,d->n[k],d->p[k],&R,&dRn,&dRp);
        double dR = hole?dRp:dRn; if(dR<0.) dR=0.;
        double vol=d->gvol[k];
        dg+=vol*dR; b+=vol*(dR*car[k]-R);
        dg+=d->tk[k]; b+=d->tg[k];
        b+=d->gii[k];
        if(d->tr_on && !d->con_mask[k]) tr_store(d,k,hole,vol,&dg,&b);
        double w=1./(dg*sk);
        dgv[k]=1.;
        for(int e=e0;e<e1;e++) d->gval[e]*=w;
        d->rhs[k]=b*w; d->sc[k]=sk; d->dsc[k]=dg*sk;
    }
    d->mg_w=d->dsc; d->mg_qsign= hole ? -1 : 1;
}

/* floating majority regions (see float_fix) on the graph */
static int float_fix_g(Dev *d, int hole){
    size_t N=NN(d);
    int *lab=(int*)d->wk[0]; size_t *q=(size_t*)d->wk[1];
    const double *oth = hole ? d->n : d->p;
    double *u=d->sol, *s=d->sc;
    #define MAJ(k) (d->kind[k]==K_SEMI && !d->con_mask[k] && s[k]*u[k]>=oth[k] \
                    && s[k]*u[k]>=0.5*dnet_ion(d,k) && s[k]>=0.5*dnet_ion(d,k) && s[k]*u[k]>10.*niK(d,k))
    for(size_t k=0;k<N;k++) lab[k]=0;
    int nfix=0, blk=0;
    for(size_t k0=0;k0<N;k0++){
        if(lab[k0] || !MAJ(k0)) continue;
        blk++; size_t head=0,tail=0; q[tail++]=k0; lab[k0]=blk; int anch=0;
        while(head<tail){
            size_t k=q[head++];
            for(int e=d->grp[k];e<d->grp[k+1];e++){
                size_t kb=d->gcol[e];
                if(d->kind[kb]!=K_SEMI) continue;
                if(d->con_mask[kb]){ anch=1; continue; }
                if(!lab[kb] && MAJ(kb)){ lab[kb]=blk; q[tail++]=kb; }
            }
        }
        if(anch) continue;
        double Aout=0., Bin=0.;
        for(size_t t=0;t<tail;t++){
            size_t k=q[t]; const Mat *ma=MK(d,k); double VT=ma->VT;
            for(int e=d->grp[k];e<d->grp[k+1];e++){
                size_t kb=d->gcol[e];
                if(d->kind[kb]!=K_SEMI || lab[kb]==blk) continue;
                double D=(d->phi[kb]-d->phi[k])/VT + (hole ? -dlnv(d,k,kb) : dlnc(d,k,kb));
                double g=d->ga[e]*(double)d->gmu[hole][d->gue[e]]*VT/d->gh[e];
                double self = hole ? g*B(D) : g*B(-D), nb = hole ? g*B(-D) : g*B(D);
                double cb = d->con_mask[kb] ? (hole?d->p[kb]:d->n[kb]) : s[kb]*u[kb];
                Aout+=self*s[k]*u[k]; Bin+=nb*cb;
            }
        }
        double sl=0.;
        for(int it=0;it<60;it++){
            double lam=exp(sl), G=lam*Aout-Bin, dG=lam*Aout;
            for(size_t t=0;t<tail;t++){
                size_t k=q[t];
                double c=lam*s[k]*u[k], R,dRn,dRp;
                recombKc(d,k,hole, hole?oth[k]:c, hole?c:oth[k], &R,&dRn,&dRp);
                double vol=d->gvol[k];
                G+=vol*R; dG+=vol*(hole?dRp:dRn)*c;
                G+=d->tk[k]*c-d->tg[k]-d->gii[k]; dG+=d->tk[k]*c;
                if(d->tr_on) tr_store_bal(d,k,hole,vol,c,&G,&dG);
            }
            if(!(dG>0.)) break;
            double ds=-G/dG; if(ds>2.) ds=2.; else if(ds<-2.) ds=-2.;
            sl+=ds; if(fabs(ds)<1e-13) break;
        }
        if(sl==sl && fabs(sl)>1e-15 && fabs(sl)<200.){
            double lam=exp(sl);
            for(size_t t=0;t<tail;t++) u[q[t]]*=lam;
            nfix++;
        }
    }
    #undef MAJ
    return nfix;
}

static void terminal_flux_g(Dev *d, double *I, double *S){
    size_t N=NN(d);
    for(size_t k=0;k<N;k++){
        int c=d->con_mask[k]; if(!c || d->kind[k]!=K_SEMI || d->cons[c-1].te) continue;
        for(int e=d->grp[k];e<d->grp[k+1];e++){
            size_t kb=d->gcol[e]; double Jn,Jp,Sn,Sp;
            if(d->kind[kb]!=K_SEMI || d->con_mask[kb]==c) continue;
            face_flux_g(d,k,kb,d->gue[e],d->gh[e],d->ga[e],&Jn,&Jp,&Sn,&Sp);
            I[c-1]+=Jn+Jp; S[c-1]+=Sn+Sp; d->cons[c-1].In+=Jn;
        }
    }
}

/* ---- Terminal currents by weight functions (steady state) ----
   For any node function w that is 1 on the nodes of contact c and 0 on those
   of every other carrier contact,
       I_c = sum over semiconductor edges (a,b) of J_ab (w_a - w_b)
             - sum over the gate-tunnelling interface nodes of w_a T_a,
   J_ab the total current from a to b and T_a the tunnelling current a gate
   injects at node a: in a converged steady state the total current is
   conserved at every other node (recombination and generation create and
   remove pairs), so this is exactly contact c's current (a weighted-
   residual evaluation; the generalised Ramo-Shockley theorem of Yoder,
   Gaertner and Fichtner, J. Appl. Phys. 79, 1951 (1996)).  The w used solves
   div(sigma grad w) = 0 with sigma ~ n + p on each edge (geometric means,
   floored at 1e-10 of the largest): it is flat where the edge fluxes are
   small differences of huge drift and diffusion terms (quasi-neutral,
   heavily doped contact regions - where the flux through the contact
   faces is evaluated) and falls across depleted regions, where few
   carriers carry the current and the fluxes are accurate.  Any w would give
   the same number for an exact solution: the CG tolerance only shapes the
   weighting.  Iw: the currents (into the device), Sw: the round-off scale
   sum |S_ab| |w_a - w_b| (-1: a contact without carriers, keep its own).
   Returns 0 where it does not apply (fewer than two carrier contacts). */
static int weighted_currents(Dev *d, double *Iw, double *Sw){
    const int nc=d->n_cons; const size_t N=NN(d);
    int car[NC_MAX], ncar=0;
    for(int c=0;c<nc;c++){ car[c]=0; Iw[c]=0.; Sw[c]=-1.; }
    for(size_t k=0;k<N;k++){ int c=d->con_mask[k]; if(c && d->kind[k]==K_SEMI) car[c-1]=1; }
    for(int c=0;c<nc;c++) ncar+=car[c];
    if(ncar<2 || N<3) return 0;
    double *w=malloc(N*sizeof(double)), *b=malloc(N*sizeof(double));
    if(!w||!b){ free(w); free(b); return 0; }
    /* edge conductance ~ (n + p) ar/h, geometric means; the largest for the floor */
    #define WC_SIG(ka,kb,ar,h) ((sqrt(d->n[ka]*d->n[kb])+sqrt(d->p[ka]*d->p[kb]))*(ar)/(h))
    double smax=0.;
    const int Nx=d->Nx,Ny=d->Ny,Nz=d->Nz;
    if(d->unstr){
        for(size_t k=0;k<N;k++) if(d->kind[k]==K_SEMI)
            for(int e=d->grp[k];e<d->grp[k+1];e++){ size_t kb=d->gcol[e];
                if(d->kind[kb]==K_SEMI){ double sg=WC_SIG(k,kb,d->ga[e],d->gh[e]); if(sg>smax) smax=sg; } }
    } else {
        for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++) for(int i=0;i<Nx;i++){
            size_t k=IDX(i,j,l,Nx,Ny); if(d->kind[k]!=K_SEMI) continue;
            for(int dir=1;dir<6;dir+=2){ size_t kb; double h,ar;
                if(nbr(d,i,j,l,dir,&kb,&h,&ar) && d->kind[kb]==K_SEMI){ double sg=WC_SIG(k,kb,ar,h); if(sg>smax) smax=sg; } }
        }
    }
    if(!(smax>0.) || !isfinite(smax)){ free(w); free(b); return 0; }
    const double sfl=1e-10*smax;
    #define WC_FREE(k) (d->kind[k]==K_SEMI && !d->con_mask[k])
    /* the matrix: free semiconductor nodes; every other row the identity */
    if(d->unstr){
        double *dgv=d->A.c;
        for(size_t k=0;k<N;k++){
            int e0=d->grp[k], e1=d->grp[k+1];
            if(!WC_FREE(k)){ dgv[k]=1.; d->sc[k]=1.; for(int e=e0;e<e1;e++) d->gval[e]=0.; continue; }
            double dg=0.;
            for(int e=e0;e<e1;e++){ size_t kb=d->gcol[e];
                if(d->kind[kb]!=K_SEMI){ d->gval[e]=0.; continue; }
                double sg=WC_SIG(k,kb,d->ga[e],d->gh[e])+sfl;
                dg+=sg; d->gval[e]= WC_FREE(kb) ? -sg : 0.; }
            if(!(dg>0.)) dg=1.;
            dgv[k]=dg; d->sc[k]=dg;
        }
    } else {
        Sten *A=&d->A;
        for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++) for(int i=0;i<Nx;i++){
            size_t k=IDX(i,j,l,Nx,Ny); double off[6]={0,0,0,0,0,0}, dg=0.;
            if(WC_FREE(k)) for(int dir=0;dir<6;dir++){ size_t kb; double h,ar;
                if(!nbr(d,i,j,l,dir,&kb,&h,&ar) || d->kind[kb]!=K_SEMI) continue;
                double sg=WC_SIG(k,kb,ar,h)+sfl;
                dg+=sg; if(WC_FREE(kb)) off[dir]=-sg; }
            if(!(dg>0.)) dg=1.;
            A->c[k]=dg; A->xm[k]=off[0]; A->xp[k]=off[1]; A->ym[k]=off[2]; A->yp[k]=off[3];
            A->zm[k]=off[4]; A->zp[k]=off[5]; d->sc[k]=dg;
        }
    }
    double *mgw=d->mg_w; int mgq=d->mg_qsign;
    d->mg_w=NULL; d->mg_qsign=0;
    int ok=1, first=1;
    for(int c=0;c<nc && ok;c++){
        if(!car[c]) continue;
        /* right-hand side: the free nodes' couplings to the contact's nodes (w = 1 there) */
        memset(b,0,N*sizeof(double)); memset(w,0,N*sizeof(double));
        if(d->unstr){
            for(size_t k=0;k<N;k++) if(WC_FREE(k))
                for(int e=d->grp[k];e<d->grp[k+1];e++){ size_t kb=d->gcol[e];
                    if(d->kind[kb]==K_SEMI && d->con_mask[kb]==c+1) b[k]+=WC_SIG(k,kb,d->ga[e],d->gh[e])+sfl; }
        } else {
            for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++) for(int i=0;i<Nx;i++){
                size_t k=IDX(i,j,l,Nx,Ny); if(!WC_FREE(k)) continue;
                for(int dir=0;dir<6;dir++){ size_t kb; double h,ar;
                    if(nbr(d,i,j,l,dir,&kb,&h,&ar) && d->kind[kb]==K_SEMI && d->con_mask[kb]==c+1)
                        b[k]+=WC_SIG(k,kb,ar,h)+sfl; }
            }
        }
        pcg_keep_mg=!first; first=0;
        int its=pcg(d,b,w,2000,1e-8);
        pcg_keep_mg=0;
        for(size_t k=0;k<N;k++){
            if(d->kind[k]!=K_SEMI) w[k]=0.;
            else if(d->con_mask[k]) w[k]= d->con_mask[k]==c+1 ? 1. : 0.;
            if(!isfinite(w[k])) ok=0;
        }
        if(its<=0 && ncar>2) ok=0;               /* (two contacts: w = 0 is never right, but rz0 = 0 is impossible) */
        /* the sum over the edges, each once */
        double I=0., S=0.;
        if(d->unstr){
            for(size_t k=0;k<N;k++) if(d->kind[k]==K_SEMI)
                for(int e=d->grp[k];e<d->grp[k+1];e++){ size_t kb=d->gcol[e];
                    if(kb<=k || d->kind[kb]!=K_SEMI) continue;
                    double dw=w[k]-w[kb]; if(dw==0.) continue;
                    double Jn,Jp,Sn,Sp; face_flux_g(d,k,kb,d->gue[e],d->gh[e],d->ga[e],&Jn,&Jp,&Sn,&Sp);
                    I+=(Jn+Jp)*dw; S+=(fabs(Sn)+fabs(Sp))*fabs(dw); }
        } else {
            for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++) for(int i=0;i<Nx;i++){
                size_t k=IDX(i,j,l,Nx,Ny); if(d->kind[k]!=K_SEMI) continue;
                for(int dir=1;dir<6;dir+=2){ size_t kb; double h,ar;
                    if(!nbr(d,i,j,l,dir,&kb,&h,&ar) || d->kind[kb]!=K_SEMI) continue;
                    double dw=w[k]-w[kb]; if(dw==0.) continue;
                    double Jn,Jp,Sn,Sp; face_flux(d,k,kb,h,ar,&Jn,&Jp,&Sn,&Sp);
                    I+=(Jn+Jp)*dw; S+=(fabs(Sn)+fabs(Sp))*fabs(dw); }
            }
        }
        for(int p=0;p<d->n_tp;p++){                 /* gate tunnelling injected at interface nodes */
            size_t k=d->tp_k[p]; if(w[k]==0.) continue;
            const double *G=d->tp_G+2*p; double se,sh; tun_escape(d,p,&se,&sh);
            I-=w[k]*(Q*(se-G[0])-Q*(sh-G[1])); S+=w[k]*Q*(se+G[0]+sh+G[1]);
        }
        if(!isfinite(I) || !isfinite(S)) ok=0;
        Iw[c]=I; Sw[c]=S;
    }
    #undef WC_SIG
    #undef WC_FREE
    d->mg_w=mgw; d->mg_qsign=mgq;
    free(w); free(b);
    if(!ok) for(int c=0;c<nc;c++) Sw[c]=-1.;
    return ok;
}

/* node current-density vector from the edge fluxes by least squares,
   J = (sum_e A_e t t^T)^-1 sum_e A_e t j_e; which: 0 total, 1 n, 2 p */
static void g_node_J(const Dev *d, size_t k, int which, double *J){
    double M[6]={0,0,0,0,0,0}, r[3]={0,0,0};
    J[0]=J[1]=J[2]=0.;
    if(d->kind[k]!=K_SEMI) return;
    for(int e=d->grp[k];e<d->grp[k+1];e++){
        size_t kb=d->gcol[e]; if(d->kind[kb]!=K_SEMI) continue;
        double h=d->gh[e], ar=d->ga[e], t[3], Jn,Jp,Sn,Sp;
        for(int q=0;q<3;q++) t[q]=(d->gpos[3*kb+q]-d->gpos[3*k+q])/h;
        face_flux_g(d,k,kb,d->gue[e],h,ar,&Jn,&Jp,&Sn,&Sp);
        double j = (which==1 ? Jn : (which==2 ? Jp : Jn+Jp))/(ar>0.?ar:1e-300);
        double w=ar;
        M[0]+=w*t[0]*t[0]; M[1]+=w*t[0]*t[1]; M[2]+=w*t[0]*t[2];
        M[3]+=w*t[1]*t[1]; M[4]+=w*t[1]*t[2]; M[5]+=w*t[2]*t[2];
        r[0]+=w*t[0]*j; r[1]+=w*t[1]*j; r[2]+=w*t[2]*j;
    }
    double tr=M[0]+M[3]+M[5], eps=1e-6*tr+1e-300;
    M[0]+=eps; M[3]+=eps; M[5]+=eps;
    double a=M[0],b=M[1],c=M[2],dd=M[3],e=M[4],f=M[5];
    double A=dd*f-e*e, Bq=-(b*f-c*e), Cc=b*e-c*dd, D=a*f-c*c, E=-(a*e-b*c), F=a*dd-b*b;
    double det=a*A+b*Bq+c*Cc; if(!(fabs(det)>0.)) return;
    J[0]=(A*r[0]+Bq*r[1]+Cc*r[2])/det;
    J[1]=(Bq*r[0]+D*r[1]+E*r[2])/det;
    J[2]=(Cc*r[0]+E*r[1]+F*r[2])/det;
}
static void upd_J_g(Dev *d){
    size_t N=NN(d);
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++){
        if(d->kind[k]!=K_SEMI){ d->Jx[k]=d->Jy[k]=d->Jz[k]=0.; d->R_tot[k]=0.; continue; }
        double J[3]; g_node_J(d,k,0,J);
        d->Jx[k]=J[0]; d->Jy[k]=J[1]; d->Jz[k]=J[2];
        d->R_tot[k]=recomb_show(d,k);
    }
}

/* ============================================ impact ionisation (avalanche)
   Generation of electron-hole pairs by carriers accelerated in high fields:
       G = (alpha_n(F_n) |J_n| + alpha_p(F_p) |J_p|) / q
   at every semiconductor node, with J_n, J_p the node current-density
   vectors of the two carriers (from the edge fluxes, as for display; least
   squares on the prism mesh) and F = |E.J|/|J| the field along each
   carrier's current (the "Eparallel" driving force).  G (1/s, over the
   control volume) enters both continuity equations as a source and the
   balance of floating regions; it is evaluated from the iterate at the
   start of every Gummel iteration, so the multiplication is iterated to
   self-consistency (it converges as long as the ionisation integral stays
   below 1, i.e. below breakdown).  G = 0 at equilibrium (J = 0).
   models bit 8 (256); materials without data (ii_on = 0) get none. */
static inline double ii_alpha(const Mat *m, double F, int c){
    if(!(F>1e5)) return 0.;                          /* below 1 kV/cm: nothing */
    int r = F>=m->ii_E0[c];
    double x = m->ii_g*m->ii_b[c][r]/F;
    if(m->ii_m[c]!=1.) x=pow(x,m->ii_m[c]);
    if(x>700.) return 0.;
    return m->ii_g*m->ii_a[c][r]*exp(-x);
}
/* ii_alpha and d alpha / dF */
static inline double ii_alpha_d(const Mat *m, double F, int c, double *dal){
    *dal=0.;
    if(!(F>1e5)) return 0.;
    int r = F>=m->ii_E0[c];
    double x = m->ii_g*m->ii_b[c][r]/F, mm=m->ii_m[c];
    if(mm!=1.) x=pow(x,mm);
    if(x>700.) return 0.;
    double a=m->ii_g*m->ii_a[c][r]*exp(-x);
    *dal=a*mm*x/F;
    return a;
}
/* The avalanche generation of node (i,j,l) of the tensor mesh exactly as
   ii_update makes it (pairs/s: alpha(F) |J| vol / q for each carrier, J the
   mean of the face current densities along each axis, F the field along J),
   with its derivatives with respect to psi, n and p of the node (slot 0) and
   of its six neighbours (slot 1 + dir): dG[3 slot + (0 psi, 1 n, 2 p)].  The
   face mobilities are held (velocity saturation stays lagged here).  The
   coupled Newton puts them into its Jacobian: without them the generation
   is a lagged source, the terminal current does not see the voltage through
   it, and a current-driven or load-line point at breakdown cannot be found. */
static double ii_node_d(const Dev *d, int i, int j, int l, double *dG){
    const size_t k=IDX(i,j,l,d->Nx,d->Ny); const Mat *m=MK(d,k);
    double J[2][3], dJ[2][3][21], E[3], dE[3][21];
    memset(dJ,0,sizeof dJ); memset(dE,0,sizeof dE);
    for(int q=0;q<21;q++) dG[q]=0.;
    for(int ax=0;ax<3;ax++){
        double sn=0., sp=0., tn[21], tp[21]; int cnt=0;
        for(int q=0;q<21;q++){ tn[q]=0.; tp[q]=0.; }
        for(int side=0;side<2;side++){
            const int dir=2*ax+side; size_t kb; double h,ar;
            if(!nbr(d,i,j,l,dir,&kb,&h,&ar) || d->kind[kb]!=K_SEMI) continue;
            const size_t ka_ = side ? k : kb, kb_ = side ? kb : k;      /* (the face as ii_update takes it) */
            const int sa = side ? 0 : 1+dir, sb = side ? 1+dir : 0;
            const double VT=MK(d,ka_)->VT, dps=(d->phi[kb_]-d->phi[ka_])/VT;
            const double Dn=dps+dlnc(d,ka_,kb_), Dp=dps-dlnv(d,ka_,kb_);
            const size_t kl= ka_<kb_ ? ka_ : kb_;
            const double gn=Q*(double)d->fmu[ax][kl]*VT/h, gp=Q*(double)d->fmu[3+ax][kl]*VT/h;
            const double na=d->n[ka_], nb=d->n[kb_], pa=d->p[ka_], pb=d->p[kb_];
            sn+=gn*(nb*B(Dn)-na*B(-Dn)); sp+=gp*(pa*B(Dp)-pb*B(-Dp)); cnt++;
            const double un=gn*(nb*dB(Dn)+na*dB(-Dn))/VT, up=gp*(pa*dB(Dp)+pb*dB(-Dp))/VT;
            tn[3*sb]+=un; tn[3*sa]-=un; tn[3*sb+1]+=gn*B(Dn); tn[3*sa+1]-=gn*B(-Dn);
            tp[3*sb]+=up; tp[3*sa]-=up; tp[3*sa+2]+=gp*B(Dp); tp[3*sb+2]-=gp*B(-Dp);
        }
        J[0][ax]= cnt ? sn/cnt : 0.; J[1][ax]= cnt ? sp/cnt : 0.;
        if(cnt) for(int q=0;q<21;q++){ dJ[0][ax][q]=tn[q]/cnt; dJ[1][ax][q]=tp[q]/cnt; }
        size_t km=0,kp=0; double hm=1.,hp=1.,ar;                     /* E = -grad_semi */
        const int a = nbr(d,i,j,l,2*ax,&km,&hm,&ar) && d->kind[km]==K_SEMI;
        const int b = nbr(d,i,j,l,2*ax+1,&kp,&hp,&ar) && d->kind[kp]==K_SEMI;
        const int sm=1+2*ax, sl=2+2*ax;
        if(a&&b){ E[ax]=-(d->phi[kp]-d->phi[km])/(hm+hp); dE[ax][3*sl]=-1./(hm+hp); dE[ax][3*sm]=1./(hm+hp); }
        else if(b){ E[ax]=-(d->phi[kp]-d->phi[k])/hp; dE[ax][3*sl]=-1./hp; dE[ax][0]=1./hp; }
        else if(a){ E[ax]=-(d->phi[k]-d->phi[km])/hm; dE[ax][0]=-1./hm; dE[ax][3*sm]=1./hm; }
        else E[ax]=0.;
    }
    double G=0.;
    for(int c=0;c<2;c++){
        const double *Jc=J[c];
        const double jj=sqrt(Jc[0]*Jc[0]+Jc[1]*Jc[1]+Jc[2]*Jc[2]);
        if(!(jj>0.)) continue;
        const double EJ=E[0]*Jc[0]+E[1]*Jc[1]+E[2]*Jc[2], F=fabs(EJ)/jj, sg = EJ>=0. ? 1. : -1.;
        double dal, al=ii_alpha_d(m,F,c,&dal);
        if(al==0.) continue;
        G+=al*jj;
        for(int q=0;q<21;q++){
            const double JdJ=Jc[0]*dJ[c][0][q]+Jc[1]*dJ[c][1][q]+Jc[2]*dJ[c][2][q];
            if(JdJ==0. && dE[0][q]==0. && dE[1][q]==0. && dE[2][q]==0.) continue;
            const double dEJ=dE[0][q]*Jc[0]+dE[1][q]*Jc[1]+dE[2][q]*Jc[2]
                            +E[0]*dJ[c][0][q]+E[1]*dJ[c][1][q]+E[2]*dJ[c][2][q];
            const double dF=sg*(dEJ/jj-EJ*JdJ/(jj*jj*jj));
            dG[q]+=dal*jj*dF+al*JdJ/jj;
        }
    }
    const double v=volume(d,i,j,l)/Q;
    for(int q=0;q<21;q++) dG[q]*=v;
    return G*v;
}
/* the exact avalanche derivatives in the Newton Jacobian: 0 off (lagged, as
   before 0.2.9), 1 in DC circuit solves (current drive, load lines), 2 always.
   Default 1: with them in a voltage-driven sweep the iteration reaches points
   ever closer to breakdown, where the system is so ill-conditioned that a
   tiny update no longer means a small residual - it would accept states that
   are not solutions (a PiN's current dropping to 1e-22 A at 96 V); with the
   current or a load line driving, the same point is well posed. */
static int NW_IIJ = 1;
static int g_iij_dc = 0;                   /* (a DC circuit solve is running) */
static void ii_update(Dev *d){
    size_t N=NN(d);
    const int av=(d->models&256)!=0, bt=(d->models&1024)!=0;
    const double gs = d->gopt_on ? d->gopt_s : 0.;
    if(gs!=0.){                                        /* light: a fixed source, not lagged */
        double S=0.;
        #pragma omp parallel for reduction(+:S) schedule(static) if(N>PAR_MIN)
        for(size_t k=0;k<N;k++){
            d->gii[k] = (d->kind[k]==K_SEMI && !car_fix(d,k)) ? gs*d->gopt[k] : 0.;
            S+=d->gii[k];
        }
        d->gopt_sum=S;
    } else { memset(d->gii,0,N*sizeof(double)); d->gopt_sum=0.; }
    if(!av && !bt) return;
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++){
        if(d->kind[k]!=K_SEMI || car_fix(d,k)) continue;
        const Mat *m=MK(d,k); if(!(av && m->ii_on) && !(bt && m->bt_A>0.)) continue;
        double Jn[3],Jp[3],E[3],vol;
        if(d->unstr){
            double g[3];
            g_node_J(d,k,1,Jn); g_node_J(d,k,2,Jp); g_grad(d,d->phi,k,g);
            for(int q=0;q<3;q++) E[q]=-g[q];
            vol=d->gvol[k];
        } else {
            int i,j,l; unidx(d,k,&i,&j,&l);
            for(int ax=0;ax<3;ax++){
                double sn=0.,sp=0.,h,ar,a,b,c2,e; int cnt=0; size_t kb;
                if(nbr(d,i,j,l,2*ax,&kb,&h,&ar) && d->kind[kb]==K_SEMI){
                    face_flux(d,kb,k,h,ar,&a,&b,&c2,&e); sn+=a/ar; sp+=b/ar; cnt++; }
                if(nbr(d,i,j,l,2*ax+1,&kb,&h,&ar) && d->kind[kb]==K_SEMI){
                    face_flux(d,k,kb,h,ar,&a,&b,&c2,&e); sn+=a/ar; sp+=b/ar; cnt++; }
                Jn[ax]= cnt? sn/cnt : 0.; Jp[ax]= cnt? sp/cnt : 0.;
                E[ax]=-grad_semi(d,i,j,l,ax);
            }
            vol=volume(d,i,j,l);
        }
        double G=0.;
        if(av && m->ii_on) for(int c=0;c<2;c++){
            const double *J = c? Jp : Jn;
            double jj=sqrt(J[0]*J[0]+J[1]*J[1]+J[2]*J[2]);
            if(!(jj>0.)) continue;
            double F=fabs(E[0]*J[0]+E[1]*J[1]+E[2]*J[2])/jj;
            G+=ii_alpha(m,F,c)*jj;
        }
        d->gii[k]+=G/Q*vol;
        if(bt && m->bt_A>0.){                          /* band-to-band tunnelling (pairs; lagged as avalanche) */
            double F=sqrt(E[0]*E[0]+E[1]*E[1]+E[2]*E[2]), G0=btbt_F(m,F);
            if(G0>0.){
                const double ni=niK(d,k), Eg=m->Eg-2.*m->VT*log(ni/m->ni);     /* the gap with its narrowing */
                const double hl=0.5*Eg/F, VT=m->VT;                           /* half the path (m) */
                double u[3]={-E[0]/F,-E[1]/F,-E[2]/F}, dn=0., dp=0.;           /* up the potential */
                if(d->unstr){                                  /* prism mesh: along the local gradients */
                    double gn[3],gp[3]; g_grad(d,d->phi_n,k,gn); g_grad(d,d->phi_p,k,gp);
                    for(int q=0;q<3;q++){ dn+=hl*gn[q]*u[q]/VT; dp-=hl*gp[q]*u[q]/VT; }
                } else {                                       /* tensor mesh: at the path's two ends */
                    int i,j,l; unidx(d,k,&i,&j,&l);
                    const double X[3]={d->xs[i],d->ys[j],d->zs[l]};
                    double P1[3],P2[3],v;
                    for(int q=0;q<3;q++){ P1[q]=X[q]-hl*u[q]; P2[q]=X[q]+hl*u[q]; }
                    if(fld_at(d,d->phi_n,P2,&v)) dn=(v-d->phi_n[k])/VT;
                    if(fld_at(d,d->phi_p,P1,&v)) dp=(v-d->phi_p[k])/VT;
                }
                d->gii[k]+=G0*btbt_D(d->n[k],d->p[k],ni,dn,dp)*vol;
            }
        }
    }
}

static void region_shift_g(Dev *d, const double *dV){
    size_t N=NN(d);
    unsigned char *mark=calloc(N,1); if(!mark) return;
    size_t *q=(size_t*)d->wk[0];
    for(int c=0;c<d->n_cons;c++){
        if(d->cons[c].bc!=0 || fabs(dV[c])<1e-15) continue;
        size_t head=0,tail=0; int type=0;
        for(size_t k=0;k<N;k++) if(d->con_mask[k]==c+1 && d->kind[k]==K_SEMI && !mark[k]){
            mark[k]=(unsigned char)(c+1); q[tail++]=k;
            if(!type){ double D=d->Nd[k]-d->Na[k]; type = D>0.?1:(D<0.?-1:0); }
        }
        if(!type) continue;
        while(head<tail){
            size_t k=q[head++];
            for(int e=d->grp[k];e<d->grp[k+1];e++){
                size_t kb=d->gcol[e];
                if(mark[kb] || d->kind[kb]!=K_SEMI) continue;
                if(d->con_mask[kb] && d->con_mask[kb]!=c+1) continue;
                double D=d->Nd[kb]-d->Na[kb]; if(D*type<=0.) continue;
                double maj = type>0 ? d->n[kb] : d->p[kb];
                if(maj<0.5*dnet_ion(d,kb)) continue;   /* (the ionised doping: p+ 4H-SiC holds ~6 %) */
                mark[kb]=(unsigned char)(c+1); q[tail++]=kb;
            }
        }
        for(size_t t=0;t<tail;t++){
            size_t k=q[t]; if(d->con_mask[k]) continue;
            d->phi[k]+=dV[c]; d->phi_n[k]+=dV[c]; d->phi_p[k]+=dV[c];
        }
    }
    free(mark);
}

static double Emax_g(Dev *d){
    size_t N=NN(d); double Em=0.;
    for(size_t k=0;k<N;k++){
        if(d->kind[k]!=K_SEMI) continue;
        double g[3]; g_grad(d,d->phi,k,g);
        double a=g[0]*g[0]+g[1]*g[1]+g[2]*g[2]; if(a>Em) Em=a;
    }
    return sqrt(Em);
}

/* ======================================================= public API */
static void mark_changed(Dev *d){ d->dirty=1; d->have_solution=0; }

void api3_init(void){
    free_dev(&gdev);
    gdev.n_mats=0; gdev.n_cons=0; gdev.Nx=gdev.Ny=gdev.Nz=0;
    gdev.gopt_on=0; gdev.gopt_s=1.; gdev.gopt_sum=0.;
    gdev.converged=0; gdev.conv_iter=0; gdev.conv_res=0.;
    gdev.max_iter_p=2000; gdev.max_iter_c=1000; gdev.max_gummel=500;
    gdev.tol_p=1e-9; gdev.tol_c=1e-6; gdev.omega_p=gdev.omega_c=1.;
    gdev.pcg_its=gdev.bicg_its=gdev.newton_its=gdev.gummel_its=0;
    gdev.t_pois=gdev.t_cont=gdev.t_mob=gdev.t_cur=gdev.t_aa=gdev.t_mg=0.;
    { const char *e=env_get("SEMISIM_PCGRTOL"); gdev.pcg_rtol = e? atof(e) : 1e-3;
      const char *f=env_get("SEMISIM_NTOLF");   gdev.ntol_fac = f? atof(f) : 0.1;
      const char *g=env_get("SEMISIM_BRTOL");   gdev.bicg_rtol = g? atof(g) : 1e-4; }
    gdev.cont_atol_f=1.;
    int nt=1;
#ifdef _OPENMP
    nt=omp_get_max_threads();
#endif
    gdev.nthreads=nt;
    gdev.models=7;                /* BGN + tau(N) + velocity saturation */
    gdev.caxis=1;
    const char *v=env_get("SEMISIM_VERBOSE"); gdev.verbose = v ? atoi(v) : 0;
    const char *a=env_get("SEMISIM_MGA"); if(a) MG_ALPHA=atof(a);
    { const char *m=env_get("SEMISIM_AAM"); if(m){ int q=atoi(m); AA_DEPTH = q<0?0:(q>AA_MAX?AA_MAX:q); } }
    { const char *m=env_get("SEMISIM_PRED"); if(m) PRED_ON = atoi(m)!=0; }
    { const char *m=env_get("SEMISIM_GROW"); if(m){ double g=atof(m); if(g>=1. && g<=4.) GROW_SLOW=g; } }
    { const char *m=env_get("SEMISIM_CATOL"); if(m) CONT_ATOL=atof(m); }
    { const char *m=env_get("SEMISIM_QFM"); if(m) QF_MARGIN=atof(m); }
    { const char *m=env_get("SEMISIM_TECOLVS"); if(m) TE_COLVS=atoi(m); }
}

void api3_set_threads(int n){
#ifdef _OPENMP
    if(n<1) n=omp_get_num_procs();
    omp_set_num_threads(n); gdev.nthreads=n;
#else
    (void)n; gdev.nthreads=1;
#endif
}
void api3_set_verbose(int v){ gdev.verbose=v; }

/* ---- defects: deep-level traps and fixed charge
   api3_trap_species(type, ref, E, sn, sp) -> species id (or -1): type -1
   acceptor / +1 donor / 0 neutral; E (eV) below Ec (ref 0), above Ev
   (ref 1) or above the intrinsic level (ref 2); sn, sp capture cross
   sections (m^2).  Identical species are shared.
   api3_trap_add(sid, n, nodes, dens): add trap density (m^-3) on nodes.
   api3_charge_add(n, nodes, rho): add fixed charge (elementary charges/m^3).
   api3_traps_clear(): remove every trap.  Set the device up (materials,
   grid) first; traps on non-semiconductor nodes are ignored. */
int api3_trap_species(int type, int ref, double E, double sn, double sp){
    Dev *d=&gdev;
    for(int s=0;s<d->n_tsp;s++){
        const TrapSp *t=&d->tsp[s];
        if(t->type==type && t->ref==ref && t->E==E && t->sn==sn && t->sp==sp) return s;
    }
    if(d->n_tsp>=TSP_MAX || !(sn>=0.) || !(sp>=0.)) return -1;
    TrapSp *t=&d->tsp[d->n_tsp]; t->type= type<0?-1:(type>0?1:0); t->ref= ref<0||ref>2?2:ref;
    t->E=E; t->sn=sn; t->sp=sp;
    return d->n_tsp++;
}
int api3_trap_add(int sid, int n, const int *nodes, const double *dens){
    Dev *d=&gdev; if(sid<0 || sid>=d->n_tsp || n<=0) return 0;
    if(d->n_trq+n>d->cap_trq){
        int cap=d->cap_trq?d->cap_trq:4096; while(cap<d->n_trq+n) cap*=2;
        int *a=realloc(d->trq_k,(size_t)cap*sizeof(int)); if(!a) return 0; d->trq_k=a;
        int *b=realloc(d->trq_s,(size_t)cap*sizeof(int)); if(!b) return 0; d->trq_s=b;
        double *c=realloc(d->trq_N,(size_t)cap*sizeof(double)); if(!c) return 0; d->trq_N=c;
        d->cap_trq=cap;
    }
    for(int q=0;q<n;q++){
        if(!(dens[q]>0.)) continue;
        d->trq_k[d->n_trq]=nodes[q]; d->trq_s[d->n_trq]=sid; d->trq_N[d->n_trq]=dens[q]; d->n_trq++;
    }
    mark_changed(d);
    return 1;
}
void api3_traps_clear(void){ traps_free(&gdev,1); mark_changed(&gdev); }
int api3_charge_add(int n, const int *nodes, const double *rho){
    Dev *d=&gdev; if(!d->allocated) return 0;
    size_t N=NN(d);
    for(int q=0;q<n;q++){ size_t k=(size_t)nodes[q]; if(k<N) d->Nf[k]+=rho[q]; }
    mark_changed(d);
    return 1;
}
int api3_n_trap_entries(void){ return gdev.n_tr; }
/* model switches: bit0 band-gap narrowing (Klaassen), bit1 SRH tau(N),
   bit2 field-dependent mobility (velocity saturation), bit3 quantum
   confinement (MLDA), bit4 Lombardi surface mobility, bit5 gate tunnelling */
void api3_set_models(int flags){ gdev.models=flags; gdev.have_solution=0; }
/* Light: the optical generation at full light per node, G (m^-3 s^-1, in the
   core's node order; NULL: dark, no profile).  It counts in the
   semiconductor off the contacts' fixed nodes (ii_update).  Returns 0, -1
   before a grid. */
/* 0.3.1: strain and SiGe.  dEc, dEv: band-edge shifts per node (eV, the
   core's node order; + = up; NULL: none), fmu: 6 low-field mobility factors
   per node (n along x, y, z, then p; NULL: 1).  The shifts enter the
   densities like the quantum-confinement factors (they shift n_i, the
   built-in potentials, V_th); the factors multiply the face mobilities
   before velocity saturation (tensor meshes).  Returns 0, -1 before a grid. */
double api3_set_strain(const double *dEc, const double *dEv, const double *fmu){
    Dev *d=&gdev; if(!d->allocated || !d->qcn) return -1.;
    size_t N=NN(d);
    for(int c=0;c<2;c++){
        const double *src = c==0 ? dEc : dEv;
        double **dst = c==0 ? &d->stn : &d->stp;
        double *qc = c==0 ? d->qcn : d->qcp;
        if(!src){
            if(*dst){ for(size_t k=0;k<N;k++) qc[k]-=(*dst)[k]; free(*dst); *dst=NULL; }
            continue;
        }
        if(!*dst){ *dst=calloc(N,sizeof(double)); if(!*dst) return -1.; }
        for(size_t k=0;k<N;k++){
            const Mat *m=MK(d,k);
            double v = d->kind[k]==K_SEMI && isfinite(src[k]) ? (c==0 ? -src[k] : src[k])/m->VT : 0.;
            qc[k]+=v-(*dst)[k]; (*dst)[k]=v;
        }
    }
    if(!fmu){ free(d->smu); d->smu=NULL; }
    else {
        if(!d->smu){ d->smu=malloc(6*N*sizeof(float)); if(!d->smu) return -1.; }
        for(size_t q=0;q<6*N;q++){ double f=fmu[q]; d->smu[q]=(float)(isfinite(f)&&f>0. ? f : 1.); }
    }
    d->dirty=1;
    return 0.;
}
double api3_set_gopt(const double *G){
    Dev *d=&gdev; if(!d->gopt) return -1.;
    size_t N=NN(d);
    if(!G){ memset(d->gopt,0,N*sizeof(double)); d->gopt_on=0; d->gopt_sum=0.; return 0.; }
    for(size_t k=0;k<N;k++){
        double v=0.;
        if(G[k]>0.){
            double vol; if(d->unstr) vol=d->gvol[k]; else { int i,j,l; unidx(d,k,&i,&j,&l); vol=volume(d,i,j,l); }
            v=G[k]*vol;
        }
        d->gopt[k]=v;
    }
    d->gopt_on=1;
    return 0.;
}
/* the pairs per second the full light makes where they count (the photons
   the semiconductor absorbs off the contacts' fixed nodes); -1 before a
   device is ready */
double api3_light_pairs(void){
    Dev *d=&gdev; if(!d->gopt || !d->gopt_on) return 0.;
    if(!prepare(d)) return -1.;
    size_t N=NN(d); double S=0.;
    for(size_t k=0;k<N;k++) if(d->kind[k]==K_SEMI && !car_fix(d,k)) S+=d->gopt[k];
    return S;
}
/* the light's level: 1 full, 0 dark (a transient's light pulse) */
void api3_set_light(double s){ gdev.gopt_s = s>0. ? s : 0.; }
double api3_get_light(void){ return gdev.gopt_on ? gdev.gopt_s : 0.; }
/* The c-axis of hexagonal materials (4H-SiC mobility anisotropy): 0 x,
   1 y (default), 2 z, -1 isotropic. */
void api3_set_caxis(int ax){ gdev.caxis = (ax>=0 && ax<=2) ? ax : -1; gdev.have_solution=0; }
int  api3_get_caxis(void){ return gdev.caxis; }

int api3_add_material(int id, double T){
    if(gdev.n_mats>=NM_MAX) return -1;
    mat_init(&gdev.mats[gdev.n_mats],id,T);
    mark_changed(&gdev);
    return gdev.n_mats++;
}
/* background SRH lifetimes (s) of material mi; <= 0: no background SRH
   (only the explicit deep levels of defects recombine) */
int api3_set_mat_tau(int mi, double tn, double tp){
    if(mi<0 || mi>=gdev.n_mats) return 0;
    gdev.mats[mi].tau_n0 = tn>0. ? tn : 1e30;
    gdev.mats[mi].tau_p0 = tp>0. ? tp : 1e30;
    mark_changed(&gdev); gdev.have_solution=0;
    return 1;
}

int api3_set_grid_coords(int Nx,int Ny,int Nz,const double *xs,const double *ys,const double *zs){
    for(int i=1;i<Nx;i++) if(!(xs[i]>xs[i-1])) return 0;
    for(int j=1;j<Ny;j++) if(!(ys[j]>ys[j-1])) return 0;
    for(int l=1;l<Nz;l++) if(!(zs[l]>zs[l-1])) return 0;
    if(!alloc_dev(&gdev,Nx,Ny,Nz)) return 0;
    for(int i=0;i<Nx;i++) gdev.xs[i]=xs[i];
    for(int j=0;j<Ny;j++) gdev.ys[j]=ys[j];
    for(int l=0;l<Nz;l++) gdev.zs[l]=zs[l];
    for(int i=0;i<Nx;i++) gdev.Lx[i]=fv_len(gdev.xs,i,Nx);
    for(int j=0;j<Ny;j++) gdev.Ly[j]=fv_len(gdev.ys,j,Ny);
    for(int l=0;l<Nz;l++) gdev.Lz[l]=fv_len(gdev.zs,l,Nz);
    return 1;
}

void api3_set_grid(int Nx,int Ny,int Nz,double Lx,double Ly,double Lz){
    if(Nx<2)Nx=2; if(Ny<2)Ny=2; if(Nz<2)Nz=2;
    double *xs=malloc(Nx*sizeof(double)),*ys=malloc(Ny*sizeof(double)),*zs=malloc(Nz*sizeof(double));
    if(xs&&ys&&zs){
        for(int i=0;i<Nx;i++) xs[i]=i*Lx/(Nx-1.);
        for(int j=0;j<Ny;j++) ys[j]=j*Ly/(Ny-1.);
        for(int l=0;l<Nz;l++) zs[l]=l*Lz/(Nz-1.);
        (void)api3_set_grid_coords(Nx,Ny,Nz,xs,ys,zs);
    }
    free(xs); free(ys); free(zs);
}

/* mp: PCG max its (Poisson), mc: BiCGSTAB max its (continuity),
   mg: Gummel its per continuation step, tp: Gummel tolerance (V),
   tc: relative terminal-current tolerance. op/oc: unused (ABI). */
void api3_set_solver(int mp,int mc,int mg,double tp,double tc,double op,double oc){
    gdev.max_iter_p=mp; gdev.max_iter_c=mc; gdev.max_gummel=mg;
    gdev.tol_p=tp; gdev.tol_c=tc; gdev.omega_p=op; gdev.omega_c=oc;
}

static void clip_box(int *x0,int *y0,int *z0,int *x1,int *y1,int *z1){
    if(*x0<0)*x0=0; if(*y0<0)*y0=0; if(*z0<0)*z0=0;
    if(*x1>=gdev.Nx)*x1=gdev.Nx-1; if(*y1>=gdev.Ny)*y1=gdev.Ny-1; if(*z1>=gdev.Nz)*z1=gdev.Nz-1;
}

void api3_set_region(int x0,int y0,int z0,int x1,int y1,int z1,int midx,double Nd,double Na){
    if(!gdev.allocated||midx<0||midx>=gdev.n_mats) return;
    clip_box(&x0,&y0,&z0,&x1,&y1,&z1);
    int Nx=gdev.Nx,Ny=gdev.Ny;
    for(int l=z0;l<=z1;l++) for(int j=y0;j<=y1;j++) for(int i=x0;i<=x1;i++){
        size_t k=IDX(i,j,l,Nx,Ny);
        gdev.mat_idx[k]=midx; gdev.Nd[k]=Nd; gdev.Na[k]=Na;
        if(gdev.mats[midx].insulator){ gdev.Nd[k]=gdev.Na[k]=0.; }
    }
    mark_changed(&gdev);
}

/* Volume fixed charge (m^-3, signed, in units of q) added over a box */
void api3_add_fixed_charge(int x0,int y0,int z0,int x1,int y1,int z1,double Nf){
    if(!gdev.allocated) return;
    clip_box(&x0,&y0,&z0,&x1,&y1,&z1);
    for(int l=z0;l<=z1;l++) for(int j=y0;j<=y1;j++) for(int i=x0;i<=x1;i++)
        gdev.Nf[IDX(i,j,l,gdev.Nx,gdev.Ny)]+=Nf;
    mark_changed(&gdev);
}

/* Sheet charge sigma (elementary charges per m^2, signed) on the plane
   axis=0: x=xs[idx] (a->j, b->l); axis=1: y=ys[idx] (a->i, b->l);
   axis=2: z=zs[idx] (a->i, b->j). Stored as Nf = sigma / L_axis[idx]. */
void api3_add_sheet_charge(int axis,int idx,int a0,int a1,int b0,int b1,double sigma){
    if(!gdev.allocated) return;
    int x0,x1,y0,y1,z0,z1; double L;
    if(axis==0){ if(idx<0||idx>=gdev.Nx) return; x0=x1=idx; y0=a0;y1=a1; z0=b0;z1=b1; L=gdev.Lx[idx]; }
    else if(axis==1){ if(idx<0||idx>=gdev.Ny) return; y0=y1=idx; x0=a0;x1=a1; z0=b0;z1=b1; L=gdev.Ly[idx]; }
    else { if(idx<0||idx>=gdev.Nz) return; z0=z1=idx; x0=a0;x1=a1; y0=b0;y1=b1; L=gdev.Lz[idx]; }
    api3_add_fixed_charge(x0,y0,z0,x1,y1,z1,sigma/L);
}

/* Contacts. face 0..5 = domain faces (i/j = in-plane index ranges, v6
   convention); face 6 = volume box (i: x, j: y, k: z ranges).
   bc 0 ohmic, 1 Schottky (phi_m), 2 gate (phi_m, oxide tox (EOT, m),
   fixed oxide charge Nox (q/m^2)). A gate on semiconductor nodes uses the
   oxide Robin condition; a gate on insulator nodes or a box gate is a
   metal electrode (Dirichlet). Returns the contact id. */
int api3_add_contact_ex(int face,int i0,int i1,int j0,int j1,int k0,int k1,
                        int bc,double V,double pm,double tox,double Nox){
    if(gdev.n_cons>=NC_MAX) return -1;
    Con *c=&gdev.cons[gdev.n_cons];
    memset(c,0,sizeof(*c));
    c->face=face<0?0:(face>6?6:face);
    c->i0=i0;c->i1=i1;c->j0=j0;c->j1=j1;c->k0=k0;c->k1=k1;
    c->bc=bc<0?0:(bc>2?2:bc); c->V=V; c->phi_m=pm;
    c->tox = tox>0.? tox : 10e-9;
    c->qox = Nox*Q;
    { int id=gdev.n_cons; free(gdev.cnodes[id]); free(gdev.careas[id]);
      gdev.cnodes[id]=NULL; gdev.careas[id]=NULL; gdev.cnn[id]=0; }
    mark_changed(&gdev);
    return gdev.n_cons++;
}
void api3_add_contact(int face,int i0,int i1,int j0,int j1,int bc,double V,double pm){
    (void)api3_add_contact_ex(face,i0,i1,j0,j1,0,0,bc,V,pm,10e-9,0.);
}
void api3_clear_contacts(void){ gdev.n_cons=0; mark_changed(&gdev); }
/* Layer stack of a face (Robin) gate for tunnelling, semiconductor side
   first: material indices (api3_add_material) and thicknesses (m).
   nl = 0 removes it (no tunnelling through that gate). */
int api3_set_gate_stack(int cid,int nl,const int *mat,const double *t){
    if(cid<0||cid>=gdev.n_cons||nl<0||nl>TUN_MAXL) return 0;
    Con *c=&gdev.cons[cid];
    for(int i=0;i<nl;i++){ if(mat[i]<0||mat[i]>=gdev.n_mats||!(t[i]>0.)) return 0; }
    c->snl=nl;
    for(int i=0;i<nl;i++){ c->smat[i]=mat[i]; c->st[i]=t[i]; }
    mark_changed(&gdev);
    return 1;
}
/* ------------------------------------------------ unstructured meshes
   A device on a general box-method mesh (e.g. triangular prisms): N nodes,
   E directed edges as a symmetric CSR graph (rp[N+1], cj[E]); per directed
   edge its length h (m) and dual face area ar (m^2); per node the control
   volume vol (m^3) and position pos (3N, m).  Replaces the tensor grid
   (api3_set_grid_coords); materials must be added first.  Returns 1 on
   success (0: bad graph, e.g. not symmetric, or out of memory). */
int api3_set_mesh_graph(int N,int E,const int *rp,const int *cj,const double *h,
                        const double *ar,const double *vol,const double *pos){
    int ok=alloc_dev_graph(&gdev,N,E,rp,cj,h,ar,vol,pos);
    /* The aggregation multigrid of a general mesh reduces smooth error
       components less than the tensor multigrid does for the same residual:
       continuity solves stopped at 1e-4 leave enough error to stall the
       Gummel map, 1e-6 converges it in fewer iterations than the tensor mesh
       needs (SEMISIM_BRTOL still overrides). */
    if(ok && !env_get("SEMISIM_BRTOL")) gdev.bicg_rtol=1e-6;
    return ok;
}
int api3_is_graph(void){ return gdev.unstr; }
/* per-node material index, doping and fixed charge (m^-3) of a graph device */
void api3_set_node_data(const int *mat,const double *Nd,const double *Na,const double *Nf){
    Dev *d=&gdev; if(!d->allocated) return;
    size_t N=NN(d);
    for(size_t k=0;k<N;k++){
        int mi=mat[k]; if(mi<0||mi>=d->n_mats) mi=0;
        d->mat_idx[k]=mi;
        int ins=d->mats[mi].insulator;
        d->Nd[k]= ins ? 0. : Nd[k]; d->Na[k]= ins ? 0. : Na[k]; d->Nf[k]= Nf ? Nf[k] : 0.;
    }
    mark_changed(d);
}
/* nodes of contact cid on a graph device; areas = boundary face area of each
   node for a face contact (m^2), ignored for a box contact */
int api3_set_con_nodes(int cid,int n,const int *nodes,const double *areas){
    Dev *d=&gdev;
    if(cid<0||cid>=d->n_cons||n<0) return 0;
    free(d->cnodes[cid]); free(d->careas[cid]); d->cnodes[cid]=NULL; d->careas[cid]=NULL; d->cnn[cid]=0;
    if(n==0) return 1;
    d->cnodes[cid]=malloc((size_t)n*sizeof(int)); d->careas[cid]=malloc((size_t)n*sizeof(double));
    if(!d->cnodes[cid]||!d->careas[cid]) return 0;
    for(int q=0;q<n;q++){
        if(nodes[q]<0||(size_t)nodes[q]>=NN(d)) return 0;
        d->cnodes[cid][q]=nodes[q]; d->careas[cid][q]= areas ? areas[q] : 0.;
    }
    d->cnn[cid]=n; mark_changed(d);
    return 1;
}
/* interface walls of a graph device: 6 per node - two walls, each the node's
   distance to it and the range a..b of the node's cell measured from it (m);
   distance >= 0.5 m = no wall (MLDA factor 1, no surface mobility) */
void api3_set_walls(const double *w){
    Dev *d=&gdev; if(!d->allocated||!d->unstr) return;
    memcpy(d->gwall,w,NN(d)*6*sizeof(double)); mark_changed(d);
}

/* number of tunnelling paths of the last prepared device (all or contact cid) */
int api3_get_ntp(int cid){
    if(cid<0) return gdev.n_tp;
    return (cid<gdev.n_cons)? gdev.cons[cid].ntp : 0;
}
/* Test hook: tunnelling fluxes (1/m^2 s; e s->g, e g->s, h s->g, h g->s)
   through a stack (layers from the semiconductor surface to the metal)
   from a semiconductor (material index smat) whose surface is at potential
   psi with quasi-Fermi potentials phin/phip, classical carrier densities at
   the surface (local supply), to a metal at Vg, work function pm (eV), in
   the gauge of the current material table.  Returns the net current
   density into the semiconductor through the gate (A/m^2). */
double api3_tun_eval(int smat,int nl,const int *mat,const double *t,double psi,
                     double phin,double phip,double Vg,double pm,double *out){
    Dev *d=&gdev; double F[4]={0,0,0,0};
    if(smat<0||smat>=d->n_mats||nl<1||nl>TUN_MAXL) return 0.;
    for(int i=0;i<nl;i++) if(mat[i]<0||mat[i]>=d->n_mats) return 0.;
    mat_prepare(d);
    const Mat *ms=&d->mats[smat]; TPath P;
    tun_stack(d,&P,nl,mat,t,psi,Vg,pm);
    double Ec=-P.psis-ms->chi, Ev=Ec-ms->Eg;
    tun_flux(ms,&P,Ec,Ev,-phin-d->Cref,-phip-d->Cref,-Vg-d->Cref,F);
    if(out) for(int i=0;i<4;i++) out[i]=F[i];
    return Q*((F[0]-F[1])-(F[2]-F[3]));
}
/* MLDA density factor of material mi at the cell range [a,b] (m) from a wall */
double api3_mlda_factor(int mi,double a,double b,int hole){
    if(mi<0||mi>=gdev.n_mats) return 1.;
    return mlda_factor(&gdev.mats[mi],a,b,hole);
}
/* Lombardi edge mobility (m^2/Vs) of material mi for bulk mobility mub,
   normal field F (V/m), total doping Nt (m^-3), distance factor Dw */
/* The Coulomb term of material mi: 1/mu_C in (cm^2/Vs)^-1 at the normal
   field F (V/m), electron density n (m^-3), interface charge NC (m^-2) and
   acceptor doping NA (m^-3); NaN for a material without it. */
double api3_coulomb_inv(int mi,double F,double n,double NC,double NA){
    if(mi<0||mi>=gdev.n_mats||!gdev.mats[mi].lbc_on) return NAN;
    return coul_inv(&gdev.mats[mi],F,n,NC,NA);
}
/* Surface-mobility parameters of material mi (electrons; cm units):
   roughness delta and eta, Coulomb mu1 - a value <= 0 keeps the current one.
   Returns 0 for a bad index. */
int api3_set_surface_mobility(int mi,double delta,double eta,double mu1){
    if(mi<0||mi>=gdev.n_mats) return 0;
    Mat *m=&gdev.mats[mi];
    if(delta>0.) m->lbD_n=delta;
    if(eta>0.) m->lbE_n=eta;
    if(mu1>0.) m->lbc_mu1=mu1;
    mark_changed(&gdev); gdev.have_solution=0;
    return 1;
}
double api3_lombardi(int mi,double mub,double F,double Nt,double Dw,int hole){
    if(mi<0||mi>=gdev.n_mats) return mub;
    return lombardi(&gdev.mats[mi],mub,F,Nt,Dw,hole,0.);
}
void api3_set_contact_V(int cid,double V){ if(cid>=0&&cid<gdev.n_cons) gdev.cons[cid].V=V; }
int    api3_get_ncon(void){ return gdev.n_cons; }
double api3_get_contact_I(int cid){ return (cid>=0&&cid<gdev.n_cons)?gdev.cons[cid].I:0.; }
double api3_get_contact_A(int cid){ return (cid>=0&&cid<gdev.n_cons)?gdev.cons[cid].A:0.; }
double api3_get_contact_In(int cid){ return (cid>=0&&cid<gdev.n_cons)?gdev.cons[cid].In:0.; }
/* current resolution floor of this terminal (A): |I| below it is round-off */
double api3_get_contact_Ifloor(int cid){ return (cid>=0&&cid<gdev.n_cons)?gdev.cons[cid].Iflr:0.; }
/* direct flux out of the contact (diagnostics: sum over terminals = Kirchhoff error) */
double api3_get_contact_Iraw(int cid){ return (cid>=0&&cid<gdev.n_cons)?gdev.cons[cid].Iraw:0.; }
int    api3_get_aa_depth(void){ return gdev.aa_m < AA_DEPTH ? gdev.aa_m : AA_DEPTH; }
double api3_get_contact_Vsolved(int cid){ return (cid>=0&&cid<gdev.n_cons)?gdev.cons[cid].Vprev:0.; }

static int do_solve(Dev *d, int keep){
    if(!prepare(d)) return 0;
    if(!keep || !d->have_solution) equilibrium(d);
    int ok=run_continuation(d);
    upd_J(d); mob_display(d);
    d->converged=ok; g_prog[4]=0.;
    return ok;
}
/* Cooperative stop (any thread): the running solve returns at the next
   Gummel iteration with the last converged bias point loaded (return 0,
   api3_get_contact_Vsolved gives the voltages reached).  The flag stays
   set until api3_clear_stop(), so every later solve returns at once. */
void api3_request_stop(void){ g_stop=1; }
void api3_clear_stop(void){ g_stop=0; }
int  api3_stop_requested(void){ return g_stop; }
/* out[0..7]: see g_prog */
void api3_get_progress(double *out){ for(int i=0;i<8;i++) out[i]=g_prog[i]; }
/* Full solve from equilibrium */
int api3_solve(void){ return do_solve(&gdev,0); }
/* Continue from the previous solution to the current contact voltages */
int api3_resolve(void){ return do_solve(&gdev,1); }

/* I-V sweep of contact cid. Returns terminal current density I/A (A/m^2,
   positive = current flowing INTO the device through that terminal). */
void api3_iv_sweep(int cid,double Vs,double Ve,int Npts,double *Varr,double *Jarr,int *Carr){
    Dev *d=&gdev;
    if(cid<0||cid>=d->n_cons) return;
    if(Npts<1)Npts=1; if(Npts>400)Npts=400;
    double dV=(Npts>1)?(Ve-Vs)/(Npts-1.):0.;
    double V0=d->cons[cid].V;
    if(!prepare(d)) return;
    if(!d->have_solution) equilibrium(d);
    for(int kk=0;kk<Npts;kk++){
        double V=Vs+kk*dV;
        if(g_stop){ Varr[kk]=NAN; Jarr[kk]=NAN; Carr[kk]=-1; continue; }
        d->cons[cid].V=V;
        int ok=run_continuation(d);
        double A=d->cons[cid].A;
        Varr[kk]=d->cons[cid].Vprev;
        Jarr[kk]= A>0. ? d->cons[cid].I/A : d->cons[cid].I;
        Carr[kk]=ok;
    }
    upd_J(d); mob_display(d); g_prog[4]=0.;
    d->cons[cid].V=V0;
}

/* Sweep with all terminal currents: Iarr/Farr are Npts x n_cons (row-major),
   current (A, into device) and its round-off floor (A) of every contact. */
void api3_iv_sweep2(int cid,double Vs,double Ve,int Npts,double *Varr,
                    double *Iarr,double *Farr,int *Carr){
    Dev *d=&gdev;
    if(cid<0||cid>=d->n_cons) return;
    if(Npts<1)Npts=1; if(Npts>400)Npts=400;
    double dV=(Npts>1)?(Ve-Vs)/(Npts-1.):0.;
    double V0=d->cons[cid].V; int nc=d->n_cons;
    if(!prepare(d)) return;
    if(!d->have_solution) equilibrium(d);
    for(int kk=0;kk<Npts;kk++){
        if(g_stop){ Varr[kk]=NAN; Carr[kk]=-1;
            for(int c=0;c<nc;c++){ Iarr[kk*nc+c]=NAN; Farr[kk*nc+c]=NAN; } continue; }
        d->cons[cid].V=Vs+kk*dV;
        int ok=run_continuation(d);
        Varr[kk]=d->cons[cid].Vprev;
        for(int c=0;c<nc;c++){ Iarr[kk*nc+c]=d->cons[c].I; Farr[kk*nc+c]=d->cons[c].Iflr; }
        Carr[kk]=ok;
    }
    upd_J(d); mob_display(d); g_prog[4]=0.;
    d->cons[cid].V=V0;
}

/* Max |E| (V/m) in semiconductor nodes */
double api3_get_Emax(void){
    Dev *d=&gdev; if(!d->allocated) return 0.;
    if(d->unstr) return Emax_g(d);
    int Nx=d->Nx,Ny=d->Ny,Nz=d->Nz; double Em=0.;
    for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++) for(int i=0;i<Nx;i++){
        size_t k=IDX(i,j,l,Nx,Ny);
        if(d->kind[k]!=K_SEMI) continue;
        double g2=0.;
        for(int ax=0;ax<3;ax++){
            size_t km,kp; double hm,hp,ar;
            int a=nbr(d,i,j,l,2*ax,&km,&hm,&ar), b=nbr(d,i,j,l,2*ax+1,&kp,&hp,&ar);
            double g=0.;
            if(a&&b) g=(d->phi[kp]-d->phi[km])/(hm+hp);
            else if(b) g=(d->phi[kp]-d->phi[k])/hp;
            else if(a) g=(d->phi[k]-d->phi[km])/hm;
            g2+=g*g;
        }
        if(g2>Em) Em=g2;
    }
    return sqrt(Em);
}

int    api3_get_Nx(void){ return gdev.Nx; }
int    api3_get_Ny(void){ return gdev.Ny; }
int    api3_get_Nz(void){ return gdev.Nz; }
int    api3_get_conv(void){ return gdev.converged; }
int    api3_get_iter(void){ return gdev.conv_iter; }
double api3_get_res(void) { return gdev.conv_res; }
double api3_get_xs(int i) { return (gdev.allocated && gdev.xs && i>=0 && i<gdev.Nx) ? gdev.xs[i] : NAN; }
double api3_get_ys(int j) { return (gdev.allocated && gdev.ys && j>=0 && j<gdev.Ny) ? gdev.ys[j] : NAN; }
double api3_get_zs(int l) { return (gdev.allocated && gdev.zs && l>=0 && l<gdev.Nz) ? gdev.zs[l] : NAN; }
double api3_get_Cref(void){ return gdev.Cref; }
long long api3_get_stat(int w){
    switch(w){ case 0: return gdev.pcg_its; case 1: return gdev.bicg_its;
               case 2: return gdev.newton_its; case 3: return gdev.gummel_its; case 4: return gdev.nw_its; }
    return 0;
}
/* sweep predictor on/off (default on; env SEMISIM_PRED) */
void api3_set_predictor(int on){ PRED_ON = on!=0; }
/* The solver state of every node - psi, phi_n, phi_p (V): read it, or set
   it as the solution at the present contact voltages (a solution moved from
   another mesh: the next resolve starts from it with no bias ramp). */
int api3_get_state(double *phi, double *phin, double *phip){
    Dev *d=&gdev; if(!d->allocated) return 0;
    size_t N=NN(d);
    memcpy(phi,d->phi,N*sizeof(double)); memcpy(phin,d->phi_n,N*sizeof(double));
    memcpy(phip,d->phi_p,N*sizeof(double));
    return d->have_solution;
}
int api3_set_state(const double *phi, const double *phin, const double *phip){
    Dev *d=&gdev;
    if(!prepare(d)) return 0;
    if(!d->have_solution) equilibrium(d);
    size_t N=NN(d); double Va[NC_MAX];
    memcpy(d->phi,phi,N*sizeof(double)); memcpy(d->phi_n,phin,N*sizeof(double));
    memcpy(d->phi_p,phip,N*sizeof(double));
    for(int c=0;c<d->n_cons;c++){ Va[c]=d->cons[c].V; d->cons[c].Vprev=Va[c]; }
    set_vrange(d,Va);
    /* a state put back is taken as it is: a moment of a transient can hold
       quasi-Fermi potentials outside the terminals' span (a forward plasma
       still stored after the terminals reversed), so the clamp's range
       covers the state's own (a DC state lies inside the span anyway) */
    for(size_t k=0;k<N;k++){
        if(d->kind[k]!=K_SEMI) continue;
        double a=fmin(phin[k],phip[k]), b=fmax(phin[k],phip[k]);
        if(a==a && a<d->vlo) d->vlo=a;
        if(b==b && b>d->vhi) d->vhi=b;
    }
    apply_bc(d,Va); clamp_qf(d); rebuild_np(d); mob0_init(d); upd_mob(d);
    d->have_solution=1; d->e_n=0;
    /* currents and display fields of the state, as at the end of a solve
       (a state read back from a results file shows without solving) */
    upd_J(d); mob_display(d); report_currents(d,1); d->converged=1;
    return 1;
}
/* profile: 0 Poisson, 1 continuity, 2 mobility, 3 currents, 4 Anderson, 5 MG setup (s) */
double api3_get_time(int w){
    switch(w){ case 0: return gdev.t_pois; case 1: return gdev.t_cont; case 2: return gdev.t_mob;
               case 3: return gdev.t_cur; case 4: return gdev.t_aa; case 5: return gdev.t_mg; }
    return 0.;
}
double api3_mat_ni(int mi){ return (mi>=0&&mi<gdev.n_mats)?gdev.mats[mi].ni:0.; }
double api3_mat_Eg(int mi){ return (mi>=0&&mi<gdev.n_mats)?gdev.mats[mi].Eg:0.; }
double api3_mat_Nc(int mi, int holes){ return (mi>=0&&mi<gdev.n_mats)?(holes?gdev.mats[mi].Nv:gdev.mats[mi].Nc):0.; }

/* Carrier current density component (A/m^2) at node k: mean of the two
   adjacent face fluxes along axis ax; hole=0 electrons, 1 holes */
static double node_Jc(const Dev *d, size_t k, int ax, int hole){
    if(d->kind[k]!=K_SEMI) return 0.;
    if(d->unstr){ double J[3]; g_node_J(d,k,1+hole,J); return J[ax]; }
    int i,j,l; unidx(d,k,&i,&j,&l);
    double s=0.; int cnt=0; size_t kb; double h,ar,Jn,Jp,Sn,Sp;
    if(nbr(d,i,j,l,2*ax,&kb,&h,&ar) && d->kind[kb]==K_SEMI){
        face_flux(d,kb,k,h,ar,&Jn,&Jp,&Sn,&Sp); s+=(hole?Jp:Jn)/ar; cnt++; }
    if(nbr(d,i,j,l,2*ax+1,&kb,&h,&ar) && d->kind[kb]==K_SEMI){
        face_flux(d,k,kb,h,ar,&Jn,&Jp,&Sn,&Sp); s+=(hole?Jp:Jn)/ar; cnt++; }
    return cnt? s/cnt : 0.;
}

/* Derived quantity at node k (display gauge: vacuum level = -phi) */
static double node_val(const Dev *d, int which, size_t k){
    if(!d->allocated || !d->have_solution || !d->phi || k>=NN(d)) return NAN;   /* bad index / nothing solved */
    const Mat *m=&d->mats[d->mat_idx[k]]; int kd=d->kind[k];
    switch(which){
    case 0: return d->phi[k];
    case 1: return d->n[k];
    case 2: return d->p[k];
    case 3: return kd==K_METAL? NAN : -d->phi[k]-m->chi-d->bgn[k]*m->VT-(d->stn?d->stn[k]:0.)*m->VT;
    case 4: return kd==K_METAL? NAN : -d->phi[k]-m->chi-m->Eg+d->bgn[k]*m->VT+(d->stp?d->stp[k]:0.)*m->VT;
    case 5: return kd==K_INS? NAN : -d->phi_n[k]-d->Cref;
    case 6: return kd==K_INS? NAN : -d->phi_p[k]-d->Cref;
    case 7: return d->Jx[k];
    case 8: return d->Jy[k];
    case 9: return d->Jz[k];
    case 10: return d->mu_n[k];
    case 11: return d->mu_p[k];
    case 12: return d->R_tot[k];
    case 13: return (double)kd;
    case 14: return d->Nd[k]-d->Na[k];
    case 15: return d->phi_n[k];
    case 16: return d->phi_p[k];
    case 17: return d->Nf[k];
    case 18: return (double)d->con_mask[k];
    case 19: return d->bgn[k]*m->VT*2.;           /* band-gap narrowing (eV) */
    case 20: return node_Jc(d,k,0,0);             /* Jn_x */
    case 21: return node_Jc(d,k,1,0);             /* Jn_y */
    case 22: return node_Jc(d,k,2,0);             /* Jn_z */
    case 23: return node_Jc(d,k,0,1);             /* Jp_x */
    case 24: return node_Jc(d,k,1,1);             /* Jp_y */
    case 25: return node_Jc(d,k,2,1);             /* Jp_z */
    case 26: return d->kind[k]==K_SEMI ? niK(d,k) : 0.;  /* effective ni */
    case 27: return d->kind[k]==K_SEMI ? d->tg[k] : 0.;  /* gate tunnelling J (A/m^2) */
    case 28: return d->kind[k]==K_SEMI ? -(d->qcn[k]-(d->imgn?d->imgn[k]:0.)-(d->stn?d->stn[k]:0.))*m->VT : NAN;  /* quantum potential, electrons (eV) */
    case 29: return d->kind[k]==K_SEMI ? -(d->qcp[k]-(d->imgp?d->imgp[k]:0.)-(d->stp?d->stp[k]:0.))*m->VT : NAN;  /* quantum potential, holes (eV) */
    case 30: return d->kind[k]==K_SEMI ? d->qd[k] : NAN;          /* distance to interface (m) */
    case 31: case 32: {                                            /* trapped charge / trap density (m^-3) */
        if(d->kind[k]!=K_SEMI) return NAN;
        if(!d->tr_rp || d->tr_rp[k]>=d->tr_rp[k+1]) return 0.;
        if(which==32){ double s=0.; for(int e=d->tr_rp[k];e<d->tr_rp[k+1];e++) s+=d->tr_N[e]; return s; }
        return trap_rho_now(d,k); }
    case 33: case 36: {                                            /* generation (m^-3 s^-1): 33 impact ionisation
                                                                      and band-to-band tunnelling, 36 light */
        if(d->kind[k]!=K_SEMI || !d->gii) return 0.;
        double v; if(d->unstr) v=d->gvol[k]; else { int i,j,l; unidx(d,k,&i,&j,&l); v=volume(d,i,j,l); }
        double go = (d->gopt_on && d->gopt && !car_fix(d,k)) ? d->gopt_s*d->gopt[k] : 0.;
        if(which==36) return v>0. ? go/v : 0.;
        return v>0. ? (d->gii[k]-go)/v : 0.; }
    case 34:                                                       /* N_C seen by the node (m^-2) */
        if(d->kind[k]!=K_SEMI) return NAN;
        return (d->lbc && d->qi[k]>=0) ? d->if_NC[d->qi[k]] : 0.;
    case 35: {                                                     /* ionised net doping (m^-3) */
        if(d->kind[k]!=K_SEMI) return 0.;
        double Np,dNp,Nm,dNm; ion_eval(d,k,d->n[k],d->p[k],&Np,&dNp,&Nm,&dNm);
        return Np-Nm; }
    }
    return 0.;
}
/* which = 0..35: phi,n,p,Ec,Ev,Efn,Efp,Jx,Jy,Jz,mun,mup,R,kind,Nnet,phin,phip,Nf,
   contact, dEg_bgn, Jn_x,Jn_y,Jn_z, Jp_x,Jp_y,Jp_z, ni_eff, J_tunnel,
   Lambda_n, Lambda_p (quantum potentials, eV), interface distance, trapped
   charge (elementary charges/m^3, signed), total trap density (m^-3),
   impact-ionisation generation (m^-3 s^-1), the interface charge N_C of
   the Coulomb mobility (m^-2) and the ionised net doping N_D+ - N_A- (m^-3;
   = Nnet without incomplete ionisation) */
void api3_bulk_copy(int which,double *out){
    Dev *d=&gdev; if(!d->allocated) return;
    size_t N=NN(d);
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++) out[k]=node_val(d,which,k);
}
/* Electron and hole numbers in the semiconductor: out[0] = sum n dV,
   out[1] = sum p dV (dimensionless).  The stored charge of a bias point:
   differences between neighbouring points give charge-control
   capacitances, e.g. the quasi-static f_T = g_m / (2 pi q dN_base/dV_BE). */
void api3_carrier_sums(double *out){
    Dev *d=&gdev; out[0]=out[1]=0.; if(!d->allocated) return;
    size_t N=NN(d); double sn=0., sp=0.;
    for(size_t k=0;k<N;k++){          /* serial: the same bits on every run */
        if(d->kind[k]!=K_SEMI) continue;
        double v; if(d->unstr) v=d->gvol[k]; else { int i,j,l; unidx(d,k,&i,&j,&l); v=volume(d,i,j,l); }
        sn+=d->n[k]*v; sp+=d->p[k]*v;
    }
    out[0]=sn; out[1]=sp;
}
/* ------------------------------------------- terminal charges (C-V)
   Quasi-static capacitances C_ij = dQ_i/dV_j need the charge of every
   terminal.  The nodes are first split into terminals: every contact node
   belongs to its terminal (cterm[contact], -1 = none); from the nodes of
   ohmic contacts (not gates, not metal / Schottky contacts, whose
   semiconductor side is a barrier) each terminal spreads through the
   semiconductor nodes of the same majority carrier (n >= p: electrons) and
   through metal - all terminals at once, so a domain that touches two
   terminals (a channel that is on) is split where their fronts meet.  The
   number of such meeting edges is returned: 0 = every domain belongs to one
   terminal (the off state, where the capacitances are exact and reciprocal).
   Semiconductor that no ohmic contact reaches this way (an inversion layer
   with no source: its carriers come from the bulk) joins the terminal next
   to it; insulators and isolated regions belong to no terminal.
   The charge of a terminal is then Gauss's law for its node set: the flux of
   D out of it (C), i.e. electrode charge plus the space charge it holds -
   no sum of large, nearly cancelling node charges.  A face (Robin) gate's
   charge is the oxide flux C_ox (V_G' - psi) of its nodes. */
static int *g_qown=NULL; static size_t g_qN=0; static int g_qct[NC_MAX];
static inline int qtype(const Dev *d, size_t k){ return d->n[k]>=d->p[k] ? 1 : -1; }
static int qdeg(const Dev *d){
    if(!d->unstr) return 6;
    int g=1; size_t N=NN(d);
    for(size_t k=0;k<N;k++){ int m=d->grp[k+1]-d->grp[k]; if(m>g) g=m; }
    return g;
}
/* neighbours of k with their Poisson coupling eps A / h (F) and spacing h */
static int qnbrs(const Dev *d, size_t k, size_t *nb, double *cf, double *hh){
    int m=0;
    if(d->unstr){
        for(int e=d->grp[k];e<d->grp[k+1];e++){
            size_t kb=d->gcol[e]; double ek=d->eps[k], eb=d->eps[kb];
            nb[m]=kb; cf[m]=(2.*ek*eb/(ek+eb))*d->ga[e]/d->gh[e]; hh[m]=d->gh[e]; m++;
        }
        return m;
    }
    int i,j,l; unidx(d,k,&i,&j,&l);
    for(int dir=0;dir<6;dir++){
        size_t kb; double h,ar;
        if(!nbr(d,i,j,l,dir,&kb,&h,&ar)) continue;
        double ek=d->eps[k], eb=d->eps[kb];
        nb[m]=kb; cf[m]=(2.*ek*eb/(ek+eb))*ar/h; hh[m]=h; m++;
    }
    return m;
}
int api3_charge_partition(const int *cterm){
    Dev *d=&gdev;
    if(!d->allocated || !d->have_solution || !cterm) return -1;
    size_t N=NN(d);
    if(g_qN!=N){
        free(g_qown); g_qown=(int*)malloc(N*sizeof(int)); g_qN = g_qown ? N : 0;
        if(!g_qown) return -1;
    }
    int deg=qdeg(d);
    size_t *qu=(size_t*)malloc(N*sizeof(size_t)), *nb=(size_t*)malloc(deg*sizeof(size_t));
    double *cf=(double*)malloc(deg*sizeof(double)), *hh=(double*)malloc(deg*sizeof(double));
    if(!qu||!nb||!cf||!hh){ free(qu); free(nb); free(cf); free(hh); return -1; }
    for(int c=0;c<NC_MAX;c++) g_qct[c] = c<d->n_cons ? cterm[c] : -1;
    size_t qh=0, qt=0; int meet=0;
    for(size_t k=0;k<N;k++){
        g_qown[k]=-1;
        int c=d->con_mask[k]-1;
        if(c<0 || c>=d->n_cons) continue;
        int t=cterm[c]; g_qown[k]=t;
        const Con *cn=&d->cons[c];
        if(t>=0 && cn->bc==0 && !cn->te && (d->kind[k]==K_SEMI || d->kind[k]==K_METAL)) qu[qt++]=k;
    }
    while(qh<qt){
        size_t k=qu[qh++]; int t=g_qown[k];
        int m=qnbrs(d,k,nb,cf,hh);
        for(int e=0;e<m;e++){
            size_t b=nb[e];
            if(d->con_mask[b]) continue;
            int ok = d->kind[k]==K_METAL ? d->kind[b]==K_METAL
                   : (d->kind[k]==K_SEMI && d->kind[b]==K_SEMI && qtype(d,b)==qtype(d,k));
            if(!ok) continue;
            if(g_qown[b]<0){ g_qown[b]=t; qu[qt++]=b; }
            else if(g_qown[b]!=t) meet++;
        }
    }
    /* second pass: semiconductor left over - a region of minority carriers
       with no contact of its own, e.g. the inversion layer of a MOS
       capacitor, whose electrons the bulk supplies in steady state - joins
       the terminal next to it (fronts from every owned semiconductor node) */
    qh=qt=0;
    for(size_t k=0;k<N;k++) if(g_qown[k]>=0 && d->kind[k]==K_SEMI) qu[qt++]=k;
    while(qh<qt){
        size_t k=qu[qh++]; int t=g_qown[k];
        int m=qnbrs(d,k,nb,cf,hh);
        for(int e=0;e<m;e++){
            size_t b=nb[e];
            if(d->con_mask[b] || d->kind[b]!=K_SEMI || g_qown[b]>=0) continue;
            g_qown[b]=t; qu[qt++]=b;
        }
    }
    free(qu); free(nb); free(cf); free(hh);
    return meet;
}
/* Qt[0..nt-1]: charge of each terminal (C per simulated cell) for the
   partition of the last api3_charge_partition call; Qt[nt]: the flux into the
   nodes of no terminal (their charge, sign reversed).  1 = done. */
int api3_terminal_charges(int nt, double *Qt){
    Dev *d=&gdev; size_t N=NN(d);
    if(!d->allocated || !d->have_solution || !g_qown || g_qN!=N || nt<=0 || !Qt) return 0;
    for(int t=0;t<=nt;t++) Qt[t]=0.;
    int deg=qdeg(d);
    size_t *nb=(size_t*)malloc(deg*sizeof(size_t));
    double *cf=(double*)malloc(deg*sizeof(double)), *hh=(double*)malloc(deg*sizeof(double));
    if(!nb||!cf||!hh){ free(nb); free(cf); free(hh); return 0; }
    for(size_t k=0;k<N;k++){                 /* serial: the same bits on every run */
        int t=g_qown[k]; if(t<0 || t>=nt) continue;
        int m=qnbrs(d,k,nb,cf,hh);
        for(int e=0;e<m;e++){
            size_t b=nb[e]; int tb=g_qown[b];
            if(tb==t) continue;
            double f=cf[e]*(d->phi[k]-d->phi[b]);
            Qt[t]+=f; if(tb<0 || tb>=nt) Qt[nt]+=f;
        }
    }
    for(int r=0;r<d->n_rob;r++){              /* face gates: D through the oxide */
        size_t k=d->rob_k[r]; int c=d->rob_c[r]; const Con *cn=&d->cons[c];
        double Cox=EPS_OX/(cn->tox>0.?cn->tox:10e-9);
        double pm = cn->phi_m>0. ? cn->phi_m : d->Cref;
        double f=d->rob_A[r]*Cox*(d->phi[k]-(cn->V+d->Cref-pm));   /* out of the semiconductor */
        int t=g_qown[k], tg=(c>=0 && c<NC_MAX)? g_qct[c] : -1;
        if(t>=0 && t<nt) Qt[t]+=f;
        if(tg>=0 && tg<nt) Qt[tg]-=f;
    }
    free(nb); free(cf); free(hh);
    return 1;
}
/* ================================================== transient (time domain)
   The time derivative of the carrier densities, by backward differentiation
   (BDF1 = backward Euler, or BDF2 with a variable step), is a storage term on
   every semiconductor node that is not a contact node: continuity at t+dt is
     vol (a0 c + a1 c_0 + a2 c_1)/dt + (net outflow) = vol (G - R).
   Poisson holds at every level (the field follows the charge at once; the
   displacement current is the time derivative of the electrode charges).
   A step is one nonlinear solve at fixed terminal voltages - the Gummel loop
   of a DC point with the storage terms in (they make it better conditioned:
   a floating region is anchored by its stored charge).  The caller picks the
   steps, the order and the terminal voltages (an external circuit is solved
   there, by secant iteration on the driven terminal's voltage).
   Terminal current = conduction + displacement current,
     I_k = I_cond,k + (a0 Q_k + a1 Q_k,0 + a2 Q_k,1)/dt,
   Q_k the charge of electrode k by Gauss's law (the flux of D out of its
   nodes): with the same BDF formula as the storage terms the currents of all
   terminals add up to zero, to the convergence tolerance, at every step.
   Local truncation error (Milne's device): the new level minus the
   polynomial extrapolation of the held levels (linear for BDF1, quadratic
   for BDF2), times Kc/(Kc + Kp) - the error constants of the method and of
   the extrapolation for the actual steps.  Traps and dopant ionisation stay
   quasi-static (in equilibrium with the carriers at every instant). */
static inline double nvol(const Dev *d, size_t k){
    if(d->unstr) return d->gvol[k];
    int i,j,l; unidx(d,k,&i,&j,&l); return volume(d,i,j,l);
}
/* Electrode charge of every contact (C): the flux of D out of its nodes into
   every node that is not one of them; a face gate's is minus the oxide flux
   of its interface nodes.  Cab: the sum of the couplings eps A/h of those
   faces (F) - the charge resolution per volt. */
static void contact_charges(Dev *d, double *Qc, double *Cab){
    int nc=d->n_cons; size_t N=NN(d);
    for(int c=0;c<nc;c++){ Qc[c]=0.; Cab[c]=0.; }
    int deg=qdeg(d);
    size_t *nb=(size_t*)malloc(deg*sizeof(size_t));
    double *cf=(double*)malloc(deg*sizeof(double)), *hh=(double*)malloc(deg*sizeof(double));
    if(!nb||!cf||!hh){ free(nb); free(cf); free(hh); return; }
    for(size_t k=0;k<N;k++){                 /* serial: the same bits on every run */
        int c=d->con_mask[k]-1; if(c<0 || c>=nc) continue;
        int m=qnbrs(d,k,nb,cf,hh);
        for(int e=0;e<m;e++){
            size_t b=nb[e]; if(d->con_mask[b]==c+1) continue;
            Qc[c]+=cf[e]*(d->phi[k]-d->phi[b]); Cab[c]+=cf[e];
        }
    }
    for(int r=0;r<d->n_rob;r++){
        size_t k=d->rob_k[r]; int c=d->rob_c[r]; if(c<0 || c>=nc) continue;
        const Con *cn=&d->cons[c];
        double Cox=EPS_OX/(cn->tox>0.?cn->tox:10e-9);
        double pm = cn->phi_m>0. ? cn->phi_m : d->Cref;
        Qc[c]-=d->rob_A[r]*Cox*(d->phi[k]-(cn->V+d->Cref-pm)); Cab[c]+=d->rob_A[r]*Cox;
    }
    free(nb); free(cf); free(hh);
}
/* report_currents in a transient: add each electrode's dQ/dt (same BDF
   formula as the storage terms) and its resolution floor */
static void tr_displacement(Dev *d, double *I, double *fd){
    int nc=d->n_cons;
    contact_charges(d,d->tr_Qn,d->tr_Cab);
    double a0=d->tr_a[0], a1=d->tr_a[1], a2=d->tr_a[2], dt=d->tr_dt;
    double aw=fabs(a0)+fabs(a1)+fabs(a2), gt=gummel_tol(d);
    for(int c=0;c<nc;c++){
        double dq=a0*d->tr_Qn[c]+a1*d->tr_Q[0][c];
        if(a2!=0.) dq+=a2*d->tr_Q[1][c];
        d->tr_Ic[c]=I[c]; d->tr_Id[c]=dq/dt; I[c]+=dq/dt;
        fd[c]=aw*d->tr_Cab[c]*gt/dt;
    }
}
/* the quasi-Fermi range of the held levels 0..m-1 (the clamp of the solve) */
static void tr_range(Dev *d, int m){
    size_t N=NN(d); double lo=1e300, hi=-1e300;
    for(int a=0;a<m;a++){
        const double *qn=d->tr_x[a][1], *qp=d->tr_x[a][2];
        for(size_t k=0;k<N;k++){
            if(d->kind[k]!=K_SEMI) continue;
            lo=fmin(lo,fmin(qn[k],qp[k])); hi=fmax(hi,fmax(qn[k],qp[k]));
        }
    }
    if(lo>hi){ lo=hi=0.; }
    d->tr_lo=lo-0.1; d->tr_hi=hi+0.1;          /* BDF2 may overshoot a little */
}
/* Lagrange weights of the held levels 0..m-1 at time t */
static void tr_weights(const Dev *d, int m, double t, double *w){
    for(int a=0;a<m;a++){
        double p=1.;
        for(int b=0;b<m;b++) if(b!=a) p*=(t-d->tr_t[b])/(d->tr_t[a]-d->tr_t[b]);
        w[a]=p;
    }
}
/* the present state becomes the newest held level, at time t */
static void tr_push(Dev *d, double t){
    size_t N=NN(d); int nc=d->n_cons;
    for(int b=0;b<5;b++){
        double *o=d->tr_x[2][b]; d->tr_x[2][b]=d->tr_x[1][b]; d->tr_x[1][b]=d->tr_x[0][b]; d->tr_x[0][b]=o;
    }
    for(int a=2;a>0;a--){
        d->tr_t[a]=d->tr_t[a-1]; d->tr_h[a]=d->tr_h[a-1];
        memcpy(d->tr_V[a],d->tr_V[a-1],sizeof(d->tr_V[a])); memcpy(d->tr_Q[a],d->tr_Q[a-1],sizeof(d->tr_Q[a]));
        memcpy(d->tr_I[a],d->tr_I[a-1],sizeof(d->tr_I[a]));
        d->tr_Vo[a]=d->tr_Vo[a-1];
    }
    d->tr_Vo[0]=d->tr_Vo_new;
    const double *src[5]={d->phi,d->phi_n,d->phi_p,d->n,d->p};
    for(int b=0;b<5;b++) memcpy(d->tr_x[0][b],src[b],N*sizeof(double));
    d->tr_h[0] = d->tr_nh>0 ? t-d->tr_t[1] : 0.;
    d->tr_t[0]=t;
    for(int c=0;c<nc;c++){ d->tr_V[0][c]=d->cons[c].V; d->tr_I[0][c]=d->cons[c].I; }
    contact_charges(d,d->tr_Q[0],d->tr_Cab);
    if(d->tr_nh<3) d->tr_nh++;
}
/* --------------------------------------- transient: coupled Newton solve
   On a tensor mesh a time level is solved by Newton's method on the coupled
   unknowns (psi, n, p) of every node.  The Gummel loop above is slow there:
   with the storage terms a neutral region keeps its densities within a step,
   so the decoupled Poisson step (carriers at fixed quasi-Fermi levels) moves
   its potential only from the boundaries inward.  Same discretisation as the
   Gummel path: box method, Scharfetter-Gummel fluxes, the same
   recombination, traps, dopant ionisation, mobility and model terms;
   mobility, impact ionisation, gate tunnelling and the metal-contact
   exchange are lagged (re-evaluated from the iterate at every iteration,
   held constant in the Jacobian).  The Jacobian - 3x3 blocks of a 7-point
   stencil, columns scaled by VT (psi) and by the densities themselves (n,
   p), rows by their largest entry - is solved by banded LU with partial
   pivoting, the nodes ordered with the shortest mesh axis fastest (a
   quasi-1-D device has a bandwidth of a dozen unknowns).
   An external circuit on one terminal adds one unknown, the terminal's
   voltage V, and one equation, G V + I = S (I the terminal's total current):
   a series R-L to a source (G and S from R, L and the BDF formula of the
   inductor), or a current source (G = 0).  The bordered system is solved by
   two back-substitutions with the same factors. */
/* ================================ sparse direct solver (coupled Newton, 2-D)
   The Jacobian of the coupled Newton (3 unknowns per node, the 7-point block
   stencil of nw_assemble) on a tensor mesh whose band is too wide for the
   banded LU: nested dissection of the index box (George 1973) and a
   multifrontal LU on its tree (Duff & Reid 1983).

   Ordering: a box is cut by the plane through the middle of its longest
   side; the plane's nodes (the separator) are eliminated after both halves,
   down to boxes of at most SP_LEAF nodes.  Every node outside a box that
   touches it lies on an ancestor's separator, so a box's front is its own
   nodes plus the layers just outside its faces.

   Factorisation: for every box, children first, a dense front - the
   Jacobian's rows and columns of its own nodes plus the children's update
   matrices - is LU-factorised over its own unknowns with partial pivoting
   among its own rows (blocked, the trailing update a matrix product); the
   Schur complement on the face layers goes to the parent.  A pivot that is
   too small (a near-singular own block) is replaced by +-SP_TINY and the
   solve refines the solution against the true matrix.  The matrix is the
   scaled one of the banded path: rows / rs, columns * cs.  The block size
   is 3 (psi, n, p) or, for a small-signal AC system in its real form, 6:
   the same unknowns' real and imaginary parts (S->bs; 7 B^2 entries per
   node). */
static int SP_LEAF = 16;     /* nodes in a box that is not cut further (env SEMISIM_SP_LEAF) */
#define SP_NB 48             /* panel width of the dense LU */
#define SP_CB 512            /* column chunk of the trailing update (cache) */
#define SP_TINY 1e-11        /* relative size below which a pivot is perturbed */
typedef struct {
    int parent, nown, nbnd, nch, ch0;   /* children: chl[ch0 .. ch0+nch-1] */
    size_t *own, *bnd;                  /* grid nodes: own (separator or leaf box), then the face layers */
    int *pmap;                          /* each boundary node's slot in the parent's front */
    double *LU;                         /* m x f: own rows after factorisation (unit L11 below, U11, U12) */
    double *L21;                        /* b x m */
    double *S;                          /* b x b: update matrix waiting for the parent */
    int *piv;                           /* m: row interchanges among the own rows */
} SpF;
typedef struct {
    int nf, cap, *post, *chl; SpF *f;
    int *slot;                          /* scratch: grid node -> slot in the front being built (-1) */
    size_t N; int nx, ny, nz, ok, ntiny;
    double tiny;                        /* the pivot perturbation threshold (0: SP_TINY) */
    int bs;                             /* unknowns per node: 3 (psi, n, p), 6 (the same, real and imaginary: AC) */
    double flops, words;                /* predicted factorisation flops and stored doubles */
    double *rhs2, *res;                 /* refinement scratch (3N) */
} Sp;
static Sp g_sp, g_sp2;              /* the whole mesh; one layer (z-invariant devices) */
static void sp_free_factors(Sp *S){
    for(int t=0;t<S->nf;t++){
        SpF *F=&S->f[t];
        free(F->LU); free(F->L21); free(F->S); free(F->piv);
        F->LU=F->L21=F->S=NULL; F->piv=NULL;
    }
}
static void sp_free(Sp *S){
    sp_free_factors(S);
    for(int t=0;t<S->nf;t++){ free(S->f[t].own); free(S->f[t].bnd); free(S->f[t].pmap); }
    free(S->f); free(S->post); free(S->chl); free(S->slot); free(S->rhs2); free(S->res);
    memset(S,0,sizeof(*S));
}
static int sp_new(Sp *S){
    if(S->nf==S->cap){
        int cap=S->cap ? 2*S->cap : 256;
        SpF *f=(SpF*)realloc(S->f,(size_t)cap*sizeof(SpF)); if(!f) return -1;
        S->f=f; S->cap=cap;
    }
    memset(&S->f[S->nf],0,sizeof(SpF));
    return S->nf++;
}
/* the neighbour of grid node k in direction dir (0 x-, 1 x+, 2 y-, 3 y+, 4 z-, 5 z+) */
static inline int sp_nbr(const Sp *S, size_t k, int dir, size_t *kb){
    size_t nx=(size_t)S->nx, nxy=nx*(size_t)S->ny;
    size_t i=k%nx, j=(k/nx)%(size_t)S->ny, l=k/nxy;
    switch(dir){
    case 0: if(i==0) return 0; *kb=k-1; return 1;
    case 1: if(i+1==nx) return 0; *kb=k+1; return 1;
    case 2: if(j==0) return 0; *kb=k-nx; return 1;
    case 3: if(j+1==(size_t)S->ny) return 0; *kb=k+nx; return 1;
    case 4: if(l==0) return 0; *kb=k-nxy; return 1;
    default:if(l+1==(size_t)S->nz) return 0; *kb=k+nxy; return 1;
    }
}
/* box [lo,hi) of index space: its nodes in index order */
static size_t *sp_box_nodes(const int *lo, const int *hi, int nx, int ny, size_t *cnt){
    size_t n=(size_t)(hi[0]-lo[0])*(size_t)(hi[1]-lo[1])*(size_t)(hi[2]-lo[2]);
    size_t *v=(size_t*)malloc((n?n:1)*sizeof(size_t)); if(!v) return NULL;
    size_t q=0;
    for(int l=lo[2];l<hi[2];l++) for(int j=lo[1];j<hi[1];j++) for(int i=lo[0];i<hi[0];i++) v[q++]=IDX(i,j,l,nx,ny);
    *cnt=n; return v;
}
/* the nested dissection of [lo,hi) below `parent`; fronts in postorder */
static int sp_nd(Sp *S, const int *lo, const int *hi, int parent, int *npost){
    int t=sp_new(S); if(t<0) return -1;
    S->f[t].parent=parent;
    int ext[3]={hi[0]-lo[0],hi[1]-lo[1],hi[2]-lo[2]};
    size_t cnt=(size_t)ext[0]*(size_t)ext[1]*(size_t)ext[2];
    int a=0; for(int q=1;q<3;q++) if(ext[q]>ext[a]) a=q;
    /* the outside face layers */
    int n3[3]={S->nx,S->ny,S->nz};
    size_t nb=0, *bn=NULL;
    for(int side=0;side<6;side++){
        int ax=side/2, at= side&1 ? hi[ax] : lo[ax]-1;
        if(at<0 || at>=n3[ax]) continue;
        int l2[3]={lo[0],lo[1],lo[2]}, h2[3]={hi[0],hi[1],hi[2]}; l2[ax]=at; h2[ax]=at+1;
        size_t c; size_t *v=sp_box_nodes(l2,h2,S->nx,S->ny,&c); if(!v) return -1;
        size_t *nb2=(size_t*)realloc(bn,(nb+c)*sizeof(size_t)); if(!nb2){ free(v); return -1; }
        bn=nb2; memcpy(bn+nb,v,c*sizeof(size_t)); nb+=c; free(v);
    }
    S->f[t].bnd=bn; S->f[t].nbnd=(int)nb;
    if(cnt<=(size_t)SP_LEAF || ext[a]<3){
        size_t c; S->f[t].own=sp_box_nodes(lo,hi,S->nx,S->ny,&c);
        if(!S->f[t].own) return -1;
        S->f[t].nown=(int)c;
    } else {
        int mid=lo[a]+ext[a]/2;
        int l1[3]={lo[0],lo[1],lo[2]}, h1[3]={hi[0],hi[1],hi[2]}; h1[a]=mid;
        int l3[3]={lo[0],lo[1],lo[2]}, h3[3]={hi[0],hi[1],hi[2]}; l3[a]=mid+1;
        if(sp_nd(S,l1,h1,t,npost)<0 || sp_nd(S,l3,h3,t,npost)<0) return -1;
        int ls[3]={lo[0],lo[1],lo[2]}, hs[3]={hi[0],hi[1],hi[2]}; ls[a]=mid; hs[a]=mid+1;
        size_t c; S->f[t].own=sp_box_nodes(ls,hs,S->nx,S->ny,&c);
        if(!S->f[t].own) return -1;
        S->f[t].nown=(int)c;
    }
    S->post[(*npost)++]=t;
    return t;
}
/* Ordering and symbolic data of an nx x ny x nz grid (kept while it stays):
   1 = done; S->flops, S->words: the predicted cost of one factorisation */
static int sp_analyse_b(Sp *S, int nx, int ny, int nz, int bs){
    size_t N=(size_t)nx*(size_t)ny*(size_t)nz;
    if(S->ok && S->N==N && S->nx==nx && S->ny==ny && S->nz==nz && S->bs==bs) return 1;
    sp_free(S);
    S->N=N; S->nx=nx; S->ny=ny; S->nz=nz; S->bs=bs;
    size_t maxf=4*N/(size_t)(SP_LEAF>4?SP_LEAF:4)+64;   /* fronts: at most about 4 N / SP_LEAF */
    S->post=(int*)malloc(maxf*sizeof(int)); S->slot=(int*)malloc(N*sizeof(int));
    S->rhs2=(double*)malloc((size_t)bs*N*sizeof(double)); S->res=(double*)malloc((size_t)bs*N*sizeof(double));
    if(!S->post || !S->slot || !S->rhs2 || !S->res){ sp_free(S); return 0; }
    for(size_t k=0;k<N;k++) S->slot[k]=-1;
    int lo[3]={0,0,0}, hi[3]={nx,ny,nz}, np=0;
    if(sp_nd(S,lo,hi,-1,&np)<0 || np!=S->nf || (size_t)np>maxf){ sp_free(S); return 0; }
    S->chl=(int*)malloc((size_t)(S->nf+1)*sizeof(int)); if(!S->chl){ sp_free(S); return 0; }
    for(int t=0;t<S->nf;t++){ SpF *F=&S->f[t]; if(F->parent>=0) S->f[F->parent].nch++; }
    int acc=0; for(int t=0;t<S->nf;t++){ S->f[t].ch0=acc; acc+=S->f[t].nch; S->f[t].nch=0; }
    for(int t=0;t<S->nf;t++){ int p=S->f[t].parent; if(p>=0){ SpF *P=&S->f[p]; S->chl[P->ch0+P->nch++]=t; } }
    double fl=0., wd=0.;
    for(int t=0;t<S->nf;t++){
        SpF *F=&S->f[t];
        double m=(double)bs*F->nown, f=(double)bs*(F->nown+F->nbnd), b=(double)bs*F->nbnd;
        fl+=2.*m*(f*f-m*f+m*m/3.); wd+=m*f+b*m;
        if(F->parent<0) continue;
        SpF *P=&S->f[F->parent];
        for(int q=0;q<P->nown;q++) S->slot[P->own[q]]=q;
        for(int q=0;q<P->nbnd;q++) S->slot[P->bnd[q]]=P->nown+q;
        F->pmap=(int*)malloc((size_t)(F->nbnd?F->nbnd:1)*sizeof(int));
        int bad=!F->pmap;
        for(int q=0;q<F->nbnd && !bad;q++){ F->pmap[q]=S->slot[F->bnd[q]]; if(F->pmap[q]<0) bad=1; }
        for(int q=0;q<P->nown;q++) S->slot[P->own[q]]=-1;
        for(int q=0;q<P->nbnd;q++) S->slot[P->bnd[q]]=-1;
        if(bad){ sp_free(S); return 0; }      /* (cannot happen for a box tree) */
    }
    S->flops=fl; S->words=wd; S->ok=1;
    return 1;
}
static int sp_analyse(Sp *S, int nx, int ny, int nz){ return sp_analyse_b(S,nx,ny,nz,3); }
/* C[r][c] -= sum_k A[r][k] B[k][c] for the trailing part of a front
   (row-major, leading dimension f): rows r0..f-1, columns c0..f-1, k over
   the panel kk..kk+kb-1 */
static void sp_gemm(double *F, int f, int r0, int c0, int kk, int kb){
    int nr=f-r0; if(nr<=0 || c0>=f) return;
    int par = !omp_in_parallel() && (double)nr*(double)(f-c0)*(double)kb>4e6;
    for(int cc=c0;cc<f;cc+=SP_CB){
        int ce=cc+SP_CB<f?cc+SP_CB:f, nc=ce-cc;
        #pragma omp parallel for schedule(static) if(par)
        for(int r=r0;r<f;r++){
            double *Cr=F+(size_t)r*f+cc; const double *Ar=F+(size_t)r*f+kk;
            for(int k=0;k<kb;k++){
                double a=Ar[k]; if(a==0.) continue;
                const double *Bk=F+(size_t)(kk+k)*f+cc;
                #pragma omp simd
                for(int c=0;c<nc;c++) Cr[c]-=a*Bk[c];
            }
        }
    }
}
/* LU of the first m columns of the f x f front F with partial pivoting among
   rows 0..m-1; the trailing (f-m) x (f-m) block becomes the Schur complement */
static void sp_lu_front(double *F, int f, int m, int *piv, int *ntiny, double tiny){
    for(int j0=0;j0<m;j0+=SP_NB){
        int jb=m-j0<SP_NB?m-j0:SP_NB, je=j0+jb;
        for(int j=j0;j<je;j++){
            int p=j; double best=fabs(F[(size_t)j*f+j]);
            for(int r=j+1;r<m;r++){ double v=fabs(F[(size_t)r*f+j]); if(v>best){ best=v; p=r; } }
            double cm=best; for(int r=m;r<f;r++){ double v=fabs(F[(size_t)r*f+j]); if(v>cm) cm=v; }
            piv[j]=p;
            if(p!=j){
                double *a=F+(size_t)j*f, *b=F+(size_t)p*f;
                for(int c=0;c<f;c++){ double t=a[c]; a[c]=b[c]; b[c]=t; }
            }
            double pv=F[(size_t)j*f+j];
            if(!(fabs(pv)>tiny*fmax(cm,1.))){           /* near-singular own block: perturb, refine later */
                pv = pv<0. ? -tiny*fmax(cm,1.) : tiny*fmax(cm,1.);
                F[(size_t)j*f+j]=pv; (*ntiny)++;
            }
            double ip=1./pv;
            const double *Uj=F+(size_t)j*f;
            for(int r=j+1;r<f;r++){
                double *Fr=F+(size_t)r*f;
                double l=Fr[j]*ip; Fr[j]=l;
                if(l!=0.) for(int c=j+1;c<je;c++) Fr[c]-=l*Uj[c];
            }
        }
        /* U12 of the panel rows: unit-lower solve */
        for(int j=j0;j<je;j++){
            const double *Uj=F+(size_t)j*f;
            for(int r=j+1;r<je;r++){
                double *Fr=F+(size_t)r*f; double l=Fr[j]; if(l==0.) continue;
                #pragma omp simd
                for(int c=je;c<f;c++) Fr[c]-=l*Uj[c];
            }
        }
        sp_gemm(F,f,je,je,j0,jb);
    }
}
/* Factorise the scaled matrix (63 block entries per grid node as in
   nw_assemble, column scales cs, row scales rs).  1 = done (S->ntiny pivots
   perturbed). */
static int sp_factor(Sp *S, const double *J, const double *cs, const double *rs){
    if(!S->ok) return 0;
    sp_free_factors(S); S->ntiny=0;
    int *slot=S->slot; const int B=S->bs; const size_t BB=(size_t)B*B, BW=7*BB;
    for(int q=0;q<S->nf;q++){
        int t=S->post[q]; SpF *T=&S->f[t];
        int no=T->nown, nb=T->nbnd, f=B*(no+nb), m=B*no, b=B*nb;
        double *F=(double*)calloc((size_t)f*(size_t)f,sizeof(double));
        T->piv=(int*)malloc((size_t)(m?m:1)*sizeof(int));
        if(!F || !T->piv){ free(F); return 0; }
        for(int s=0;s<no;s++) slot[T->own[s]]=s;
        for(int s=0;s<nb;s++) slot[T->bnd[s]]=no+s;
        /* rows of the own nodes: every stencil entry whose column is in the front */
        for(int s=0;s<no;s++){
            size_t k=T->own[s];
            for(int st=0;st<7;st++){
                size_t kb=k;
                if(st && !sp_nbr(S,k,st-1,&kb)) continue;
                int sb=slot[kb]; if(sb<0) continue;            /* a node of a child box: assembled there */
                for(int r=0;r<B;r++){
                    double *Fr=F+(size_t)(B*s+r)*f+B*sb; double ir=1./rs[B*k+r];
                    for(int c=0;c<B;c++) Fr[c]+=J[BW*k+BB*st+B*r+c]*cs[B*kb+c]*ir;
                }
            }
        }
        /* rows of the boundary nodes: their entries in the own columns */
        for(int s=0;s<nb;s++){
            size_t k=T->bnd[s];
            for(int dir=0;dir<6;dir++){
                size_t kb;
                if(!sp_nbr(S,k,dir,&kb)) continue;
                int sb=slot[kb]; if(sb<0 || sb>=no) continue;
                for(int r=0;r<B;r++){
                    double *Fr=F+(size_t)(B*(no+s)+r)*f+B*sb; double ir=1./rs[B*k+r];
                    for(int c=0;c<B;c++) Fr[c]+=J[BW*k+BB*(1+dir)+B*r+c]*cs[B*kb+c]*ir;
                }
            }
        }
        for(int s=0;s<no;s++) slot[T->own[s]]=-1;
        for(int s=0;s<nb;s++) slot[T->bnd[s]]=-1;
        /* the children's update matrices */
        for(int c=0;c<T->nch;c++){
            SpF *C=&S->f[S->chl[T->ch0+c]]; int cb=B*C->nbnd;
            for(int u=0;u<C->nbnd;u++) for(int r=0;r<B;r++){
                const double *Sr=C->S+(size_t)(B*u+r)*cb;
                double *Fr=F+(size_t)(B*C->pmap[u]+r)*f;
                for(int v=0;v<C->nbnd;v++){
                    double *Fc=Fr+B*C->pmap[v]; const double *Sc=Sr+B*v;
                    for(int e=0;e<B;e++) Fc[e]+=Sc[e];
                }
            }
            free(C->S); C->S=NULL;
        }
        sp_lu_front(F,f,m,T->piv,&S->ntiny,S->tiny>0.?S->tiny:SP_TINY);
        T->LU=(double*)malloc((size_t)(m?m:1)*(size_t)f*sizeof(double));
        T->L21=(double*)malloc((size_t)(b?b:1)*(size_t)(m?m:1)*sizeof(double));
        T->S=(double*)malloc((size_t)(b?b:1)*(size_t)(b?b:1)*sizeof(double));
        if(!T->LU || !T->L21 || !T->S){ free(F); return 0; }
        memcpy(T->LU,F,(size_t)m*(size_t)f*sizeof(double));
        for(int r=0;r<b;r++){
            memcpy(T->L21+(size_t)r*m,F+(size_t)(m+r)*f,(size_t)m*sizeof(double));
            memcpy(T->S+(size_t)r*b,F+(size_t)(m+r)*f+m,(size_t)b*sizeof(double));
        }
        free(F);
        if(T->parent<0){ free(T->S); T->S=NULL; }
    }
    return 1;
}
/* x <- A^-1 x for the factorised scaled matrix (x: 3 per node, node order) */
static void sp_solve1(Sp *S, double *x){
    double *y=S->res;                       /* (scratch while solving) */
    const int B=S->bs;
    for(int q=0;q<S->nf;q++){               /* forward: L */
        SpF *T=&S->f[S->post[q]]; int no=T->nown, nb=T->nbnd, m=B*no, f=B*(no+nb);
        for(int s=0;s<no;s++) for(int r=0;r<B;r++) y[B*s+r]=x[B*T->own[s]+r];
        for(int j=0;j<m;j++){ int p=T->piv[j]; if(p!=j){ double t=y[j]; y[j]=y[p]; y[p]=t; } }
        for(int j=0;j<m;j++){
            double v=y[j]; if(v==0.) continue;
            for(int r=j+1;r<m;r++) y[r]-=T->LU[(size_t)r*f+j]*v;
        }
        for(int s=0;s<no;s++) for(int r=0;r<B;r++) x[B*T->own[s]+r]=y[B*s+r];
        for(int u=0;u<B*nb;u++){
            const double *Lr=T->L21+(size_t)u*m; double a=0.;
            for(int j=0;j<m;j++) a+=Lr[j]*y[j];
            x[B*T->bnd[u/B]+u%B]-=a;
        }
    }
    for(int q=S->nf-1;q>=0;q--){            /* backward: U */
        SpF *T=&S->f[S->post[q]]; int no=T->nown, nb=T->nbnd, m=B*no, f=B*(no+nb);
        for(int s=0;s<no;s++) for(int r=0;r<B;r++) y[B*s+r]=x[B*T->own[s]+r];
        for(int r=0;r<m;r++){
            const double *Ur=T->LU+(size_t)r*f+m; double a=0.;
            for(int u=0;u<B*nb;u++) a+=Ur[u]*x[B*T->bnd[u/B]+u%B];
            y[r]-=a;
        }
        for(int r=m-1;r>=0;r--){
            const double *Ur=T->LU+(size_t)r*f; double a=y[r];
            for(int c=r+1;c<m;c++) a-=Ur[c]*y[c];
            y[r]=a/Ur[r];
        }
        for(int s=0;s<no;s++) for(int r=0;r<B;r++) x[B*T->own[s]+r]=y[B*s+r];
    }
}
/* y <- A x of the scaled matrix (blocks J, scales cs, rs) */
static void sp_matvec(const Sp *S, const double *J, const double *cs, const double *rs, const double *x, double *y){
    size_t N=S->N; const int B=S->bs; const size_t BB=(size_t)B*B, BW=7*BB;
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++){
        double a[6]={0.,0.,0.,0.,0.,0.};
        for(int st=0;st<7;st++){
            size_t kb=k;
            if(st && !sp_nbr(S,k,st-1,&kb)) continue;
            for(int r=0;r<B;r++) for(int c=0;c<B;c++) a[r]+=J[BW*k+BB*st+B*r+c]*cs[B*kb+c]*x[B*kb+c];
        }
        for(int r=0;r<B;r++) y[B*k+r]=a[r]/rs[B*k+r];
    }
}
/* x <- A^-1 x, refined against the true matrix when pivots were perturbed
   (or always, refine > 0 steps); returns the relative residual */
static double sp_solve(Sp *S, const double *J, const double *cs, const double *rs, double *x, int refine){
    size_t n=(size_t)S->bs*S->N; double *b=S->rhs2;
    if(refine<0 || (refine==0 && !S->ntiny)){ sp_solve1(S,x); return 0.; }
    double *r=(double*)malloc(n*sizeof(double));
    if(!r){ sp_solve1(S,x); return -1.; }
    memcpy(b,x,n*sizeof(double));
    sp_solve1(S,x);
    double bn=0.; for(size_t q=0;q<n;q++) bn=fmax(bn,fabs(b[q]));
    int steps = refine>0 ? refine : 3;
    double rel=0.;
    for(int it=0;it<=steps;it++){
        sp_matvec(S,J,cs,rs,x,r);
        double rn=0.; for(size_t q=0;q<n;q++){ r[q]=b[q]-r[q]; rn=fmax(rn,fabs(r[q])); }
        rel = bn>0. ? rn/bn : rn;
        if(it==steps || rel<1e-14) break;
        sp_solve1(S,r);
        for(size_t q=0;q<n;q++) x[q]+=r[q];
    }
    free(r);
    return rel;
}

typedef struct {
    size_t N, nu; int kl, ku, ld, ok;
    int kind;                        /* linear solver of the whole mesh: 1 banded, 2 sparse, 0 none */
    int zinv;                        /* the device is the same in every z-layer: -1 not known, 0 no, 1 yes */
    int dc;                          /* 1: a steady state (no storage terms) */
    int dcI;                         /* ... converged only when the terminal currents have settled */
    int path;                        /* the last factorisation: 1 banded, 2 sparse, 3 one z-layer (sparse) */
    size_t *pos;                     /* band position of every node */
    double *AB; int *piv;
    double *J;                       /* 63 per node: block s (0 the node, 1+dir a neighbour), [r][c] */
    double *F, *dx, *cs, *rs, *bv, *cv, *y2, *b0, *tb, *yb;
    double *bvm, *cvm, *ybm;          /* ports 2..NPM of a circuit with several ports (NPM-1 vectors each) */
    double *J2, *cs2, *rs2, *y3;     /* one z-layer of a z-invariant device */
    double *bk;                      /* a DC step's start state (psi, phi_n, phi_p) */
    double *rsf, *csf;               /* the row and column scales of the factorisation in use */
    double *dmu;                     /* velocity-saturation mobility derivatives (g_dmu), 12 per node */
    int dmu_on;                      /* ... in the Jacobian (near the solution; lagged far from it) */
    double w1;                       /* the first update of the last solve (scaled norm) */
    double *tk[2], *tg[2];           /* lagged sinks (tunnelling, metal contacts): electrons, holes */
} Nw;
static Nw g_nw;
static double g_nwt[5];              /* seconds in the coupled Newton: assembly, factorisation, solves, line search; [4] factorisations */
static void nw_free(void){
    free(g_nw.pos); free(g_nw.AB); free(g_nw.piv); free(g_nw.J); free(g_nw.F); free(g_nw.dx);
    free(g_nw.cs); free(g_nw.rs); free(g_nw.bv); free(g_nw.cv); free(g_nw.y2); free(g_nw.b0); free(g_nw.tb);
    free(g_nw.yb); free(g_nw.bvm); free(g_nw.cvm); free(g_nw.ybm); g_nw.bvm=g_nw.cvm=g_nw.ybm=NULL; free(g_nw.J2); free(g_nw.cs2); free(g_nw.rs2); free(g_nw.y3); free(g_nw.bk); free(g_nw.rsf); free(g_nw.csf);
    for(int h=0;h<2;h++){ free(g_nw.tk[h]); free(g_nw.tg[h]); }
    free(g_nw.dmu);
    sp_free_factors(&g_sp); sp_free_factors(&g_sp2);
    memset(&g_nw,0,sizeof(g_nw)); g_nw.zinv=-1;
}
static double NW_FLOPS_MAX = 4e8;  /* banded LU flops per factorisation above which the Gummel path is used */
static int TR_METHOD = 0;          /* 0 Newton where it fits, 1 always the Gummel loop */
/* mesh axes ordered by node count (fastest first) */
static void nw_axes(const Dev *d, int *ax, int *n){
    n[0]=d->Nx; n[1]=d->Ny; n[2]=d->Nz; ax[0]=0; ax[1]=1; ax[2]=2;
    for(int a=0;a<3;a++) for(int b=a+1;b<3;b++) if(n[ax[b]]<n[ax[a]]){ int t=ax[a]; ax[a]=ax[b]; ax[b]=t; }
}
/* 1 = the Newton path fits this mesh (tensor mesh, the band small enough) */
static int nw_layout(const Dev *d, int *kl_out){
    if(d->unstr || TR_METHOD==1) return 0;
    int ax[3], n[3]; nw_axes(d,ax,n);
    size_t nb=(size_t)n[ax[0]]*(size_t)n[ax[1]];
    int kl=(int)(3*nb+2); double nu=3.*(double)NN(d);
    if(kl_out) *kl_out=kl;
    return 4.*nu*(double)kl*(double)kl<=NW_FLOPS_MAX && nu*(3.*kl+1.)<=6e7;
}
static int band_lu(double *AB, size_t n, int kl, int ku, int ld, int *piv);
static void band_solve(const double *AB, size_t n, int kl, int ku, int ld, const int *piv, double *b);
/* the sparse path of the whole mesh: the largest factorisation (flops) and
   factor storage (bytes) it accepts; beyond them a mesh that is not the same
   in every z-layer is left to the Gummel loop (env SEMISIM_NW_FLOPS, _MEM) */
static double SP_FLOPS_MAX = 2e10, SP_MEM_MAX = 1.5e9;
static int NW_SPARSE = 1;          /* 0: the sparse paths are off (only the banded one) */
static int NW_DMU = 1;             /* 0: velocity saturation lagged in the Jacobian (env SEMISIM_NW_DMU) */
static int NW_ZRED = 1;            /* 0: no one-layer reduction of z-invariant devices (env SEMISIM_NW_ZRED) */
static double NW_DMU_TOL = 0.02;   /* (V) ... in it from an undamped update this small on (env SEMISIM_NW_DMUTOL) */
static double NW_FTOL = 1e-12;     /* scaled residual at which the equations hold to round-off */
static double NW_CHORD = 0.3;      /* reuse the factors while each update shrinks by this (0: never; env SEMISIM_NW_CHORD) */
/* the solver of the whole mesh: 1 banded, 2 sparse, 0 none (one z-layer may still serve) */
static int nw_full_kind(const Dev *d){
    if(d->unstr || TR_METHOD==1) return 0;
    if(nw_layout(d,NULL)) return 1;
    if(!NW_SPARSE) return 0;
    if(!sp_analyse(&g_sp,d->Nx,d->Ny,d->Nz)) return 0;
    return g_sp.flops<=SP_FLOPS_MAX && 8.*g_sp.words<=SP_MEM_MAX ? 2 : 0;
}
static void nw_env(void){
    static int done=0; const char *e;
    if(done) return; done=1;
    if((e=env_get("SEMISIM_NW_FLOPS"))) SP_FLOPS_MAX=atof(e);
    if((e=env_get("SEMISIM_NW_MEM")))   SP_MEM_MAX=atof(e);
    if((e=env_get("SEMISIM_NW_SPARSE"))) NW_SPARSE=atoi(e)!=0;
    if((e=env_get("SEMISIM_NW_DMU")))   NW_DMU=atoi(e)!=0;
    if((e=env_get("SEMISIM_NW_ZRED")))  NW_ZRED=atoi(e)!=0;
    if((e=env_get("SEMISIM_NW_CHORD"))) NW_CHORD=atof(e);
    if((e=env_get("SEMISIM_SP_LEAF")))  { int q=atoi(e); SP_LEAF = q<4 ? 4 : q; }
    if((e=env_get("SEMISIM_NW_DMUTOL"))) NW_DMU_TOL=atof(e);
}
static int nw_alloc(Dev *d){
    size_t N=NN(d);
    nw_env();
    if(g_nw.ok && g_nw.N==N) return 1;
    nw_free();
    if(d->unstr) return 0;
    int kind=nw_full_kind(d), kl=0;
    if(kind==1) nw_layout(d,&kl);
    size_t nu=3*N; int ld=3*kl+1;
    g_nw.N=N; g_nw.nu=nu; g_nw.kl=g_nw.ku=kl; g_nw.ld=ld; g_nw.kind=kind; g_nw.zinv=-1;
    g_nw.pos=(size_t*)malloc(N*sizeof(size_t));
    if(kind==1){ g_nw.AB=(double*)malloc(nu*(size_t)ld*sizeof(double)); g_nw.piv=(int*)malloc(nu*sizeof(int)); }
    g_nw.J=(double*)malloc(63*N*sizeof(double));
    double **v[13]={&g_nw.F,&g_nw.dx,&g_nw.cs,&g_nw.rs,&g_nw.bv,&g_nw.cv,&g_nw.y2,&g_nw.b0,&g_nw.tb,&g_nw.yb,
                    &g_nw.bk,&g_nw.rsf,&g_nw.csf};
    int ok = g_nw.pos && g_nw.J && (kind!=1 || (g_nw.AB && g_nw.piv));
    for(int q=0;q<13;q++){ *v[q]=(double*)calloc(nu,sizeof(double)); if(!*v[q]) ok=0; }
    for(int h=0;h<2;h++){ g_nw.tk[h]=(double*)calloc(N,sizeof(double)); g_nw.tg[h]=(double*)calloc(N,sizeof(double));
                          if(!g_nw.tk[h]||!g_nw.tg[h]) ok=0; }
    if(d->Nz>1){
        size_t N2=(size_t)d->Nx*(size_t)d->Ny;
        g_nw.J2=(double*)calloc(63*N2,sizeof(double)); g_nw.cs2=(double*)malloc(3*N2*sizeof(double));
        g_nw.rs2=(double*)malloc(3*N2*sizeof(double)); g_nw.y3=(double*)malloc(3*N2*sizeof(double));
        if(!g_nw.J2 || !g_nw.cs2 || !g_nw.rs2 || !g_nw.y3) ok=0;
    }
    if(!ok){ nw_free(); return 0; }
    if((d->models&4) && NW_DMU) g_nw.dmu=(double*)calloc(12*N,sizeof(double));   /* (none: lagged, as before) */
    if(kind==1){
        int ax[3], n[3]; nw_axes(d,ax,n);
        for(size_t k=0;k<N;k++){
            int c[3]; unidx(d,k,&c[0],&c[1],&c[2]);
            g_nw.pos[k]=(size_t)c[ax[0]]+(size_t)n[ax[0]]*((size_t)c[ax[1]]+(size_t)n[ax[1]]*(size_t)c[ax[2]]);
        }
    } else for(size_t k=0;k<N;k++) g_nw.pos[k]=k;
    g_nw.ok=1;
    return 1;
}
/* row scales (the largest scaled entry of each row) and column scales (V_T
   for psi, the densities for n and p) of the assembled Jacobian */
static void nw_scales(Dev *d){
    size_t N=NN(d); double *J=g_nw.J, *cs=g_nw.cs, *rs=g_nw.rs;
    for(size_t k=0;k<N;k++){
        cs[3*k]=MK(d,k)->VT;
        cs[3*k+1] = d->kind[k]==K_SEMI ? fmax(d->n[k],1e-20) : 1.;
        cs[3*k+2] = d->kind[k]==K_SEMI ? fmax(d->p[k],1e-20) : 1.;
    }
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++){
        int i,j,l; unidx(d,k,&i,&j,&l);
        for(int r=0;r<3;r++){
            double m=0.;
            for(int s=0;s<7;s++){
                size_t kb=k; double h,ar;
                if(s && !nbr(d,i,j,l,s-1,&kb,&h,&ar)) continue;
                for(int c=0;c<3;c++){ double a=fabs(J[63*k+9*s+3*r+c])*cs[3*kb+c]; if(a>m) m=a; }
            }
            rs[3*k+r] = m>0. ? m : 1.;
        }
    }
}
/* The assembled system is the same in every z-layer (a device extruded
   along z, its state too): every layer's scaled rows - in-layer blocks, the
   diagonal block with the z-couplings folded in (they cancel for a
   z-invariant state), the residual and, with a circuit, the driven column -
   equal those of the middle layer.  Then the update is the same in every
   layer and one layer's 2-D system gives it. */
static double *nw_bvp(int j);
static int nw_zcheck(const Dev *d, int circ){
    const int Nx=d->Nx, Ny=d->Ny, Nz=d->Nz, lr=Nz/2;
    if(Nz<2) return 0;
    const double *J=g_nw.J, *F=g_nw.F, *cs=g_nw.cs, *rs=g_nw.rs, *bv=g_nw.bv;
    int bad=0;
    #pragma omp parallel for collapse(2) schedule(static) reduction(|:bad) if(NN(d)>PAR_MIN)
    for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++){
        if(l==lr || bad) continue;
        for(int i=0;i<Nx && !bad;i++){
            size_t k=IDX(i,j,l,Nx,Ny), q=IDX(i,j,lr,Nx,Ny);
            for(int c=0;c<3;c++) if(fabs(cs[3*k+c]-cs[3*q+c])>1e-10*fabs(cs[3*q+c])+1e-300){ bad=1;
                if(d->verbose>2) fprintf(stderr,"  zcheck: cs l=%d (%d,%d) c=%d %.6e %.6e\n",l,i,j,c,cs[3*k+c],cs[3*q+c]); break; }
            for(int r=0;r<3 && !bad;r++){
                double ik=1./rs[3*k+r], iq=1./rs[3*q+r];
                double fq=F[3*q+r]*iq;
                if(fabs(F[3*k+r]*ik-fq)>1e-10*fmax(1.,fabs(fq))) { bad=1;
                    if(d->verbose>2) fprintf(stderr,"  zcheck: F l=%d (%d,%d) r=%d %.6e %.6e rs %.3e %.3e\n",l,i,j,r,F[3*k+r]*ik,F[3*q+r]*iq,rs[3*k+r],rs[3*q+r]); break; }
                for(int pj=0;pj<circ && !bad;pj++){         /* (circ: the number of ports) */
                    const double *bp = pj ? nw_bvp(pj) : bv;
                    if(fabs(bp[3*k+r]*ik-bp[3*q+r]*iq)>1e-10*fmax(1.,fabs(bp[3*q+r]*iq))) bad=1;
                }
                if(bad) break;
                for(int s=0;s<5 && !bad;s++){
                    size_t kb=k, qb=q; double h,ar;
                    if(s && (!nbr(d,i,j,l,s-1,&kb,&h,&ar) || !nbr(d,i,j,lr,s-1,&qb,&h,&ar))) continue;
                    for(int c=0;c<3;c++){
                        double a=J[63*k+9*s+3*r+c], b=J[63*q+9*s+3*r+c];
                        if(s==0){ a+=J[63*k+45+3*r+c]+J[63*k+54+3*r+c]; b+=J[63*q+45+3*r+c]+J[63*q+54+3*r+c]; }
                        double bq=b*cs[3*qb+c]*iq;
                        if(fabs(a*cs[3*kb+c]*ik-bq)>1e-9*fmax(1.,fabs(bq))){ bad=1;
                            if(d->verbose>2) fprintf(stderr,"  zcheck: J l=%d (%d,%d) s=%d r=%d c=%d %.6e %.6e\n",l,i,j,s,r,c,a*cs[3*kb+c]*ik,b*cs[3*qb+c]*iq); break; }
                    }
                }
            }
        }
    }
    return !bad;
}
/* The state's spread over the z-layers: the largest difference of psi,
   phi_n, phi_p (V) from the middle layer's - for a device extruded along z
   only the noise of the iterative solvers (the Gummel loop). */
static double nw_zdev(const Dev *d){
    const int Nz=d->Nz, lr=Nz/2; const size_t N2=(size_t)d->Nx*d->Ny;
    double m=0.;
    for(int l=0;l<Nz;l++){
        if(l==lr) continue;
        for(size_t k2=0;k2<N2;k2++){
            size_t k=(size_t)l*N2+k2, q=(size_t)lr*N2+k2;
            double e=fabs(d->phi[k]-d->phi[q]);
            if(d->kind[k]==K_SEMI) e=fmax(e,fmax(fabs(d->phi_n[k]-d->phi_n[q]),fabs(d->phi_p[k]-d->phi_p[q])));
            if(e>m) m=e;
        }
    }
    return m;
}
/* Make a z-invariant device's state exactly the same in every layer (the
   middle layer's), the held transient levels too: the reduced system then
   stays exact (its updates are the same in every layer).  Only a spread
   below 1e-6 V is noise to remove; returns the spread found. */
static double nw_zsym(Dev *d){
    const int Nz=d->Nz, lr=Nz/2; const size_t N2=(size_t)d->Nx*d->Ny;
    if(Nz<2) return 0.;
    double e=nw_zdev(d);
    if(d->tr_on) for(int a=0;a<d->tr_nh && a<3;a++) for(int b=0;b<3;b++) if(d->tr_x[a][b])
        for(int l=0;l<Nz;l++) for(size_t k2=0;k2<N2;k2++)
            e=fmax(e,fabs(d->tr_x[a][b][(size_t)l*N2+k2]-d->tr_x[a][b][(size_t)lr*N2+k2]));
    if(e==0. || e>1e-6) return e;
    double *v[3]={d->phi,d->phi_n,d->phi_p};
    for(int b=0;b<3;b++) for(int l=0;l<Nz;l++) if(l!=lr) memcpy(v[b]+(size_t)l*N2,v[b]+(size_t)lr*N2,N2*sizeof(double));
    if(d->tr_on) for(int a=0;a<d->tr_nh && a<3;a++) for(int b=0;b<5;b++) if(d->tr_x[a][b])
        for(int l=0;l<Nz;l++) if(l!=lr) memcpy(d->tr_x[a][b]+(size_t)l*N2,d->tr_x[a][b]+(size_t)lr*N2,N2*sizeof(double));
    rebuild_np(d);
    return e;
}
/* the middle layer's 2-D system (z-couplings folded into the diagonal) */
static void nw_reduce(const Dev *d){
    const int Nx=d->Nx, Ny=d->Ny, lr=d->Nz/2; size_t N2=(size_t)Nx*Ny;
    const double *J=g_nw.J;
    #pragma omp parallel for schedule(static) if(N2>PAR_MIN)
    for(size_t k2=0;k2<N2;k2++){
        size_t q=(size_t)lr*N2+k2; double *D=g_nw.J2+63*k2;
        memcpy(D,J+63*q,45*sizeof(double));
        for(int e=0;e<9;e++) D[e]+=J[63*q+45+e]+J[63*q+54+e];
        memset(D+45,0,18*sizeof(double));
        for(int r=0;r<3;r++){ g_nw.cs2[3*k2+r]=g_nw.cs[3*q+r]; g_nw.rs2[3*k2+r]=g_nw.rs[3*q+r]; }
    }
}
/* Factorise the assembled, scaled Jacobian: the banded LU (a narrow mesh),
   one z-layer's sparse LU (a z-invariant device), or the whole mesh's
   sparse LU.  Returns the path used (0: none fits, or singular). */
static int nw_factor(Dev *d, int circ){
    size_t N=NN(d); int path=0;
    if(g_nw.kind==1) path=1;
    else if(NW_SPARSE && g_nw.zinv==1 && nw_zcheck(d,circ)) path=3;
    else if(g_nw.kind==2) path=2;
    if(path==1){
        double *J=g_nw.J, *cs=g_nw.cs, *rs=g_nw.rs, *AB=g_nw.AB;
        const int kl=g_nw.kl, ku=g_nw.ku, ld=g_nw.ld; const size_t kv=(size_t)(kl+ku), nu=3*N;
        memset(AB,0,nu*(size_t)ld*sizeof(double));
        for(size_t k=0;k<N;k++){
            int i,j,l; unidx(d,k,&i,&j,&l);
            size_t pk=3*g_nw.pos[k];
            for(int s=0;s<7;s++){
                size_t kb=k; double h,ar;
                if(s && !nbr(d,i,j,l,s-1,&kb,&h,&ar)) continue;
                size_t pb=3*g_nw.pos[kb];
                for(int r=0;r<3;r++) for(int c=0;c<3;c++){
                    double v=J[63*k+9*s+3*r+c]; if(v==0.) continue;
                    size_t u=pk+r, w=pb+c;
                    AB[w*ld+kv+u-w]=v*cs[3*kb+c]/rs[3*k+r];
                }
            }
        }
        if(!band_lu(AB,nu,kl,ku,ld,g_nw.piv)) path=0;
    } else if(path==3){
        nw_reduce(d);
        if(!sp_analyse(&g_sp2,d->Nx,d->Ny,1) || !sp_factor(&g_sp2,g_nw.J2,g_nw.cs2,g_nw.rs2)) path=0;
    } else if(path==2){
        if(!sp_analyse(&g_sp,d->Nx,d->Ny,d->Nz) || !sp_factor(&g_sp,g_nw.J,g_nw.cs,g_nw.rs)) path=0;
    }
    g_nw.path=path;
    return path;
}
/* y <- A^-1 y for the factorisation of nw_factor (y: scaled, 3 per node in
   node order).  refine < 0: never refine (a simplified Newton correction
   with the old factors); 0: when pivots were perturbed. */
static void nw_lsolve(const Dev *d, double *y, int refine){
    size_t N=NN(d);
    if(g_nw.path==1){
        double *b=g_nw.yb;
        for(size_t k=0;k<N;k++) for(int r=0;r<3;r++) b[3*g_nw.pos[k]+r]=y[3*k+r];
        band_solve(g_nw.AB,3*N,g_nw.kl,g_nw.ku,g_nw.ld,g_nw.piv,b);
        for(size_t k=0;k<N;k++) for(int r=0;r<3;r++) y[3*k+r]=b[3*g_nw.pos[k]+r];
    } else if(g_nw.path==2){
        sp_solve(&g_sp,g_nw.J,g_nw.cs,g_nw.rs,y,refine);
    } else if(g_nw.path==3){
        size_t N2=(size_t)d->Nx*d->Ny, o=(size_t)(d->Nz/2)*N2;
        memcpy(g_nw.y3,y+3*o,3*N2*sizeof(double));
        sp_solve(&g_sp2,g_nw.J2,g_nw.cs2,g_nw.rs2,g_nw.y3,refine);
        for(int l=0;l<d->Nz;l++) memcpy(y+3*(size_t)l*N2,g_nw.y3,3*N2*sizeof(double));
    }
}
/* the coupled Newton can solve this device: the whole mesh fits a direct
   solver, or the device is the same in every z-layer (checked once on the
   assembled steady-state system at the present state) */
static void nw_assemble(Dev *d, const double *Va, unsigned drv, double *dIdV);
/* save / restore the state (psi, phi_n, phi_p) */
static void nw_keep(const Dev *d, double *b){
    size_t N=NN(d);
    memcpy(b,d->phi,N*sizeof(double)); memcpy(b+N,d->phi_n,N*sizeof(double)); memcpy(b+2*N,d->phi_p,N*sizeof(double));
}
static void nw_back(Dev *d, const double *b){
    size_t N=NN(d);
    memcpy(d->phi,b,N*sizeof(double)); memcpy(d->phi_n,b+N,N*sizeof(double)); memcpy(d->phi_p,b+2*N,N*sizeof(double));
    rebuild_np(d);
}
static void nw_qf(Dev *d);
/* the edge mobilities at the present iterate (with their derivatives) */
static void nw_mob(Dev *d){
    if(g_nw.dmu && g_nw.dmu_on){ memset(g_nw.dmu,0,12*NN(d)*sizeof(double)); g_dmu=g_nw.dmu; }
    upd_mob(d); g_dmu=NULL;
}
static int nw_avail(Dev *d){
    if(!d->allocated || d->unstr || TR_METHOD==1) return 0;
    if(!nw_alloc(d)) return 0;
    if(g_nw.kind==1) return 1;
    if(!NW_SPARSE) return 0;
    if(d->Nz<2) return g_nw.kind==2;
    if(g_nw.zinv<0){
        if(!NW_ZRED || !sp_analyse(&g_sp2,d->Nx,d->Ny,1)){ g_nw.zinv=0; return g_nw.kind==2; }
        double Va[NC_MAX], dI; size_t N=NN(d);
        for(int c=0;c<d->n_cons;c++) Va[c]=d->cons[c].V;
        nw_keep(d,g_nw.bk);
        double e=nw_zsym(d);
        /* the steady-state system at this state, its coefficients as nw_solve sets them */
        int dc0=g_nw.dc; g_nw.dc=1;
        nw_qf(d); nw_mob(d); tun_update(d,Va); te_update(d,Va); ii_update(d);
        for(int h=0;h<2;h++){
            tun_scatter(d,h); te_scatter(d,h);
            memcpy(g_nw.tk[h],d->tk,N*sizeof(double)); memcpy(g_nw.tg[h],d->tg,N*sizeof(double));
        }
        nw_assemble(d,Va,0u,&dI); nw_scales(d);
        g_nw.dc=dc0;
        g_nw.zinv=nw_zcheck(d,0);
        if(d->verbose) fprintf(stderr,"semisim: z-layers %s (state spread %.2e V)\n",
                               g_nw.zinv?"all the same: Newton on one layer":"differ",e);
        if(!g_nw.zinv){ nw_back(d,g_nw.bk); upd_mob(d); }
    }
    return g_nw.kind==2 || g_nw.zinv==1;
}
int  api3_tr_newton_ok(void){ return nw_avail(&gdev); }
/* method: 0 = Newton where it fits (default), 1 = the Gummel loop; flops > 0:
   the largest banded factorisation the Newton path accepts */
void api3_tr_method(int method, double flops){
    TR_METHOD = method==1 ? 1 : 0; if(flops>0.) NW_FLOPS_MAX=flops;
    g_nw.ok=0;                                         /* (re-decide the solver) */
}
/* banded LU with partial pivoting (the LAPACK dgbtf2 scheme): A(i,j) at
   AB[j*ld + kl+ku+i-j], ld = 2 kl + ku + 1; 0 = singular */
static int band_lu(double *AB, size_t n, int kl, int ku, int ld, int *piv){
    size_t kv=(size_t)(kl+ku), ju=0;
    for(size_t j=0;j<n;j++){
        size_t km = (size_t)kl < n-1-j ? (size_t)kl : n-1-j;
        double *col=AB+j*ld+kv;
        size_t jp=0; double amax=fabs(col[0]);
        for(size_t i=1;i<=km;i++){ double a=fabs(col[i]); if(a>amax){ amax=a; jp=i; } }
        piv[j]=(int)(j+jp);
        if(!(amax>0.)) return 0;
        size_t lim=j+(size_t)ku+jp; if(lim>n-1) lim=n-1; if(lim>ju) ju=lim;
        if(jp){
            for(size_t c=j;c<=ju;c++){ double *a=AB+c*ld+kv+j-c, *b=a+jp, t=*a; *a=*b; *b=t; }
        }
        double r=1./col[0];
        for(size_t i=1;i<=km;i++) col[i]*=r;
        for(size_t c=j+1;c<=ju;c++){
            double *cc=AB+c*ld+kv+j-c, f=cc[0];
            if(f!=0.) for(size_t i=1;i<=km;i++) cc[i]-=f*col[i];
        }
    }
    return 1;
}
static void band_solve(const double *AB, size_t n, int kl, int ku, int ld, const int *piv, double *b){
    size_t kv=(size_t)(kl+ku);
    for(size_t j=0;j<n;j++){
        size_t km = (size_t)kl < n-1-j ? (size_t)kl : n-1-j;
        size_t l=(size_t)piv[j]; if(l!=j){ double t=b[l]; b[l]=b[j]; b[j]=t; }
        const double *col=AB+j*ld+kv; double bj=b[j];
        if(bj!=0.) for(size_t i=1;i<=km;i++) b[j+i]-=col[i]*bj;
    }
    for(size_t j=n;j-->0;){
        b[j]/=AB[j*ld+kv];
        double bj=b[j]; size_t i0 = j>kv ? j-kv : 0;
        if(bj!=0.) for(size_t i=i0;i<j;i++) b[i]-=AB[j*ld+kv+i-j]*bj;
    }
}
/* trapped charge rho (q/m^3) of node k and its derivatives by n and p */
static inline void trap_rho_np(const Dev *d, size_t k, double n, double p, double *rho, double *drn, double *drp){
    *rho=*drn=*drp=0.;
    if(!d->tr_rp) return;
    int q0=d->tr_rp[k], q1=d->tr_rp[k+1]; if(q0>=q1) return;
    const Mat *m=&d->mats[d->mat_idx[k]]; double VT=m->VT, ni=nikf(d,k), ni2=ni*ni;
    for(int q=q0;q<q1;q++){
        const TrapSp *s=&d->tsp[d->tr_s[q]]; if(!s->type) continue;
        double n1,p1;
        if(s->ref==0){ n1=m->Nc*exp(-s->E/VT); p1=ni2/n1; }
        else if(s->ref==1){ p1=m->Nv*exp(-s->E/VT); n1=ni2/p1; }
        else { n1=ni*exp(s->E/VT); p1=ni*exp(-s->E/VT); }
        double cn=d->tr_cn[q], cp=d->tr_cp[q], Nt=d->tr_N[q];
        double den=cn*(n+n1)+cp*(p+p1)+1e-300, num=cn*n+cp*p1, f=num/den;
        *rho += s->type<0 ? -Nt*f : Nt*(1.-f);
        *drn -= Nt*cn*(den-num)/(den*den);
        *drp += Nt*num*cp/(den*den);
    }
}
/* node k belongs to a contact of the driven terminal (drv: contact bit mask) */
static inline int nw_drv(const Dev *d, size_t k, unsigned drv){
    int c=d->con_mask[k]; return c && ((drv>>(c-1))&1u);
}
#define JB(k,s,r,c) J[63*(k)+9*(s)+3*(r)+(c)]
/* Residual F (3 per node: Poisson as -F of poisson_eval, electron and hole
   continuity in particles/s) and Jacobian blocks at the present state
   (d->phi, d->n, d->p; the lagged terms already evaluated).  With drv:
   bv = dF/dV of the driven contacts' voltage, cv = dI/dx of their total
   (conduction + displacement) current; *dIdV = dI/dV. */
#define NPM 4                       /* ports of a circuit (api3_tr_ports) */
static double *nw_bvp(int j){ return j ? g_nw.bvm+(size_t)(j-1)*3*NN(&gdev) : g_nw.bv; }
static double *nw_cvp(int j){ return j ? g_nw.cvm+(size_t)(j-1)*3*NN(&gdev) : g_nw.cv; }
static double *nw_ybp(int j){ return j ? g_nw.ybm+(size_t)(j-1)*3*NN(&gdev) : g_nw.tb; }
static int nw_ports_alloc(int np){
    if(np<=1 || g_nw.bvm) return 1;
    size_t nu=3*NN(&gdev);
    g_nw.bvm=(double*)calloc((NPM-1)*nu,sizeof(double)); g_nw.cvm=(double*)calloc((NPM-1)*nu,sizeof(double));
    g_nw.ybm=(double*)calloc((NPM-1)*nu,sizeof(double));
    return g_nw.bvm && g_nw.cvm && g_nw.ybm;
}
/* The same with np ports (pm[j]: contact bit mask of port j - contacts of
   one port move together): bv_j, cv_j as above for each port, and the
   matrix G[j*np+i] = dI_j/dV_i (np = 0: none). */
static void nw_assemble_p(Dev *d, const double *Va, int np, const unsigned *pm, double *G);
static void nw_assemble(Dev *d, const double *Va, unsigned drv, double *dIdV){
    double G=0.; nw_assemble_p(d,Va,drv?1:0,&drv,&G); *dIdV=G;
}
static void nw_assemble_p(Dev *d, const double *Va, int np, const unsigned *pm, double *G){
    const int Nx=d->Nx,Ny=d->Ny,Nz=d->Nz; size_t N=NN(d);
    double *J=g_nw.J, *F=g_nw.F;
    signed char pc[NC_MAX+1]; pc[0]=-1;                  /* con_mask (contact + 1) -> port, -1: none */
    for(int c=0;c<NC_MAX;c++){ pc[c+1]=-1; for(int j=0;j<np;j++) if((pm[j]>>c)&1u){ pc[c+1]=(signed char)j; break; } }
    const unsigned drv = np>0;                          /* (any port) */
    const int st = !g_nw.dc;                            /* storage terms (a transient level) */
    const double a0=st?d->tr_a[0]:0., a1=st?d->tr_a[1]:0., a2=st?d->tr_a[2]:0., idt=st?1./d->tr_dt:0.;
    const double *n0=st?d->tr_x[0][3]:NULL, *p0=st?d->tr_x[0][4]:NULL, *n1=st?d->tr_x[1][3]:NULL, *p1=st?d->tr_x[1][4]:NULL;
    const int tdyn = st && trap_dyn_on(d);
    const int iij = (d->models&256) && (NW_IIJ==2 || (NW_IIJ==1 && g_iij_dc));   /* exact avalanche derivatives */
    const double *dmu = g_nw.dmu_on ? g_nw.dmu : NULL;
    memset(J,0,63*N*sizeof(double)); memset(F,0,3*N*sizeof(double));
    for(int j=0;j<np;j++){ memset(nw_bvp(j),0,3*N*sizeof(double)); memset(nw_cvp(j),0,3*N*sizeof(double)); }
    for(int q=0;q<np*np;q++) G[q]=0.;
    #pragma omp parallel for collapse(2) schedule(static) if(N>PAR_MIN)
    for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++) for(int i=0;i<Nx;i++){
        size_t k=IDX(i,j,l,Nx,Ny); double *Fk=F+3*k;
        int semi = d->kind[k]==K_SEMI, dirk=is_dir(d,k), fixc = !semi || car_fix(d,k);
        const int tdn = st && semi && tdyn && d->tr_rp[k]<d->tr_rp[k+1];   /* trap dynamics here */
        double vol=volume(d,i,j,l);
        /* ---- Poisson */
        if(dirk) JB(k,0,0,0)=1.;
        else {
            double ek=d->eps[k], pk=d->phi[k], g=0., dg=0.;
            for(int dir=0;dir<6;dir++){
                size_t kb; double h,ar;
                if(!nbr(d,i,j,l,dir,&kb,&h,&ar)) continue;
                double eb=d->eps[kb], cf=(2.*ek*eb/(ek+eb))*ar/h;
                g+=cf*(pk-d->phi[kb]); dg+=cf;
                if(!is_dir(d,kb)) JB(k,1+dir,0,0)=-cf;
                else if(drv && pc[d->con_mask[kb]]>=0) nw_bvp(pc[d->con_mask[kb]])[3*k]-=cf;
            }
            if(semi){
                double n=d->n[k], p=d->p[k], Np=d->Nd[k], Nm=d->Na[k], dNpn=0., dNmp=0.;
                if(ion_node(d,k)){
                    double dNp,dNm; ion_eval(d,k,n,p,&Np,&dNp,&Nm,&dNm);
                    double VT=MK(d,k)->VT;
                    dNpn = n>0. ? dNp*VT/n : 0.; dNmp = p>0. ? -dNm*VT/p : 0.;
                }
                double rho,drn,drp;
                if(tdn){ double U[9],rh[3]; trap_dyn(d,k,n,p,U,rh); rho=rh[0]; drn=rh[1]; drp=rh[2]; }
                else trap_rho_np(d,k,n,p,&rho,&drn,&drp);
                g-=vol*Q*(p-n+Np-Nm+d->Nf[k]+rho);
                JB(k,0,0,1)= vol*Q*(1.-dNpn-drn);
                JB(k,0,0,2)=-vol*Q*(1.-dNmp+drp);
            } else g-=vol*Q*d->Nf[k];
            JB(k,0,0,0)=dg; Fk[0]=g;
        }
        /* ---- continuity */
        if(fixc){ JB(k,0,1,1)=1.; JB(k,0,2,2)=1.; continue; }
        double VT=MK(d,k)->VT, n=d->n[k], p=d->p[k], fn=0., fp=0.;
        for(int dir=0;dir<6;dir++){
            size_t kb; double h,ar;
            if(!nbr(d,i,j,l,dir,&kb,&h,&ar) || d->kind[kb]!=K_SEMI) continue;
            size_t kl= k<kb ? k : kb;
            double dps=(d->phi[kb]-d->phi[k])/VT;
            double Dn=dps+dlnc(d,k,kb), Dp=dps-dlnv(d,k,kb);
            double gn=ar*(double)d->fmu[dir/2][kl]*VT/h, gp=ar*(double)d->fmu[3+dir/2][kl]*VT/h;
            double Bmn=B(-Dn), Bpn=B(Dn), Bmp=B(-Dp), Bpp=B(Dp), nb_=d->n[kb], pb=d->p[kb];
            fn+=gn*(Bmn*n-Bpn*nb_); fp+=gp*(Bpp*p-Bmp*pb);
            double sn=gn*(-dB(-Dn)*n-dB(Dn)*nb_)/VT;       /* d(flux)/d psi_b; d/d psi_k = -that */
            double sp=gp*( dB(Dp)*p+dB(-Dp)*pb)/VT;
            const double an=sn*VT, ap=sp*VT;                /* d(flux)/dD (Fermi-Dirac below) */
            /* velocity saturation: the edge mobility's dependence on the
               iterate (otherwise lagged - a saturated channel then converges
               only linearly, ~0.75 per iteration in a GaN HEMT) */
            if(dmu){
                const int ax=dir/2; const double sg = kb>k ? 1. : -1.;   /* +1: kb is the edge's upper node */
                double mqn=dmu[(4*ax)*N+kl], msn=dmu[(4*ax+1)*N+kl], mqp=dmu[(4*ax+2)*N+kl], msp=dmu[(4*ax+3)*N+kl];
                if(mqn!=0. || msn!=0. || mqp!=0. || msp!=0.){
                    double c0=ar*VT/h, Pn=c0*(Bmn*n-Bpn*nb_), Pp=c0*(Bpp*p-Bmp*pb), VTb=MK(d,kb)->VT;
                    double an=sg*(mqn+msn), ap=sg*(mqp+msp);
                    sn+=Pn*an; sp+=Pp*ap;                    /* (the psi_b column, -it the psi_k one) */
                    /* (d phi_n / dn = -V_T (1/n - d ln gamma_n/dn): Fermi-Dirac's factor) */
                    const double *fq=d->fdd;
                    double ck = fq ? 1.-n*fq[2*k] : 1., ckp = fq ? 1.-p*fq[2*k+1] : 1.;
                    double cb = fq ? 1.-nb_*fq[2*kb] : 1., cbp = fq ? 1.-pb*fq[2*kb+1] : 1.;
                    JB(k,0,1,1)+=Pn*mqn*sg*VT/n*ck;  JB(k,0,2,2)-=Pp*mqp*sg*VT/p*ckp;
                    if(!car_fix(d,kb)){ JB(k,1+dir,1,1)-=Pn*mqn*sg*VTb/nb_*cb; JB(k,1+dir,2,2)+=Pp*mqp*sg*VTb/pb*cbp; }
                }
            }
            if(d->fdd){                                     /* Fermi-Dirac: D depends on the densities */
                JB(k,0,1,1)-=an*d->fdd[2*k]; JB(k,0,2,2)+=ap*d->fdd[2*k+1];
                if(!car_fix(d,kb)){ JB(k,1+dir,1,1)+=an*d->fdd[2*kb]; JB(k,1+dir,2,2)-=ap*d->fdd[2*kb+1]; }
            }
            JB(k,0,1,1)+=gn*Bmn; JB(k,0,2,2)+=gp*Bpp;
            JB(k,0,1,0)-=sn;     JB(k,0,2,0)-=sp;
            if(!is_dir(d,kb)){ JB(k,1+dir,1,0)=sn; JB(k,1+dir,2,0)=sp; }
            else if(drv && pc[d->con_mask[kb]]>=0){ double *bp=nw_bvp(pc[d->con_mask[kb]]); bp[3*k+1]+=sn; bp[3*k+2]+=sp; }
            if(!car_fix(d,kb)){ JB(k,1+dir,1,1)-=gn*Bpn; JB(k,1+dir,2,2)-=gp*Bmp; }
        }
        double R,dRn,dRp;
        if(tdn){                                            /* traps at their own pace: U_n, U_p */
            recomb(MK(d,k),niK(d,k),tauf(d,k),n,p,&R,&dRn,&dRp);
            double U[9],rh[3]; trap_dyn(d,k,n,p,U,rh);
            fn+=vol*(R+U[0])-d->gii[k]+g_nw.tk[0][k]*n-g_nw.tg[0][k];
            fp+=vol*(R+U[3])-d->gii[k]+g_nw.tk[1][k]*p-g_nw.tg[1][k];
            JB(k,0,1,1)+=vol*(dRn+U[1])+g_nw.tk[0][k]; JB(k,0,1,2)+=vol*(dRp+U[2]);
            JB(k,0,2,1)+=vol*(dRn+U[4]);                JB(k,0,2,2)+=vol*(dRp+U[5])+g_nw.tk[1][k];
        } else {
        recombK(d,k,&R,&dRn,&dRp);
        fn+=vol*R-d->gii[k]+g_nw.tk[0][k]*n-g_nw.tg[0][k];
        fp+=vol*R-d->gii[k]+g_nw.tk[1][k]*p-g_nw.tg[1][k];
        JB(k,0,1,1)+=vol*dRn+g_nw.tk[0][k]; JB(k,0,1,2)+=vol*dRp;
        JB(k,0,2,1)+=vol*dRn;                JB(k,0,2,2)+=vol*dRp+g_nw.tk[1][k];
        }
        if(iij && MK(d,k)->ii_on){                          /* - dG/dx of the avalanche pairs (both rows) */
            double dG[21]; ii_node_d(d,i,j,l,dG);
            for(int sl=0;sl<7;sl++){
                size_t kb=k; double h,ar;
                if(sl && (!nbr(d,i,j,l,sl-1,&kb,&h,&ar) || d->kind[kb]!=K_SEMI)) continue;
                const double *g=dG+3*sl;
                if(g[0]!=0.){
                    if(!sl || !is_dir(d,kb)){ JB(k,sl,1,0)-=g[0]; JB(k,sl,2,0)-=g[0]; }
                    else if(drv && pc[d->con_mask[kb]]>=0){ double *bp=nw_bvp(pc[d->con_mask[kb]]); bp[3*k+1]-=g[0]; bp[3*k+2]-=g[0]; }
                }
                if(sl && car_fix(d,kb)) continue;
                JB(k,sl,1,1)-=g[1]; JB(k,sl,2,1)-=g[1];
                JB(k,sl,1,2)-=g[2]; JB(k,sl,2,2)-=g[2];
            }
        }
        if(st && !d->con_mask[k]){                          /* storage */
            double cs=vol*idt;
            fn+=cs*(a0*n+a1*n0[k]+(a2!=0.?a2*n1[k]:0.)); JB(k,0,1,1)+=cs*a0;
            fp+=cs*(a0*p+a1*p0[k]+(a2!=0.?a2*p1[k]:0.)); JB(k,0,2,2)+=cs*a0;
        }
        Fk[1]=fn; Fk[2]=fp;
    }
    /* face gates (Robin): - A (C_ox (V_G' - psi) + q_ox) in the Poisson row */
    for(int r=0;r<d->n_rob;r++){
        size_t k=d->rob_k[r]; int c=d->rob_c[r]; const Con *cn=&d->cons[c];
        double Cox=EPS_OX/(cn->tox>0.?cn->tox:10e-9), A=d->rob_A[r];
        double pm = cn->phi_m>0. ? cn->phi_m : d->Cref, VG=Va[c]+d->Cref-pm;
        F[3*k]-=A*(Cox*(VG-d->phi[k])+cn->qox); JB(k,0,0,0)+=A*Cox;
        int pj=pc[c+1];
        if(drv && pj>=0){
            nw_bvp(pj)[3*k]-=A*Cox;                          /* the gate's own voltage */
            nw_cvp(pj)[3*k]-=A*Cox*a0*idt; G[pj*np+pj]+=A*Cox*a0*idt;   /* its charge -A C_ox (psi - V_G') */
        }
    }
    if(!drv) return;
    /* the driven terminal's current: conduction out of its contact nodes,
       metal-contact exchange, displacement a0/dt dQ */
    for(size_t k=0;k<N;k++){
        int jk=pc[d->con_mask[k]]; if(jk<0) continue;
        int c=d->con_mask[k]; const Con *cn=&d->cons[c-1]; double *cv=nw_cvp(jk);
        int i,j,l; unidx(d,k,&i,&j,&l);
        double ek=d->eps[k];
        for(int dir=0;dir<6;dir++){
            size_t kb; double h,ar;
            if(!nbr(d,i,j,l,dir,&kb,&h,&ar) || d->con_mask[kb]==c) continue;
            int bj=pc[d->con_mask[kb]], bfix=is_dir(d,kb);
            double eb=d->eps[kb], cf=(2.*ek*eb/(ek+eb))*ar/h;   /* Q += cf (psi_k - psi_b) */
            if(!bfix) cv[3*kb]-=cf*a0*idt;
            if(bj!=jk){ G[jk*np+jk]+=cf*a0*idt; if(bj>=0) G[jk*np+bj]-=cf*a0*idt; }
            if(d->kind[k]!=K_SEMI || d->kind[kb]!=K_SEMI || cn->te) continue;
            const Mat *ma=MK(d,k); double VT=ma->VT;
            size_t kl= k<kb ? k : kb;
            double dps=(d->phi[kb]-d->phi[k])/VT, Dn=dps+dlnc(d,k,kb), Dp=dps-dlnv(d,k,kb);
            double gn=Q*ar*(double)d->fmu[dir/2][kl]*VT/h, gp=Q*ar*(double)d->fmu[3+dir/2][kl]*VT/h;
            double nk=d->n[k], pk=d->p[k], nb_=d->n[kb], pb=d->p[kb];
            double sD=(gn*(nb_*dB(Dn)+nk*dB(-Dn))+gp*(pk*dB(Dp)+pb*dB(-Dp)))/VT;   /* dI/d psi_b */
            if(!bfix) cv[3*kb]+=sD;
            if(bj!=jk){ G[jk*np+jk]-=sD; if(bj>=0) G[jk*np+bj]+=sD; }
            if(!car_fix(d,kb)){
                cv[3*kb+1]+=gn*B(Dn); cv[3*kb+2]-=gp*B(-Dp);
                if(d->fdd){                                 /* Fermi-Dirac: through D */
                    cv[3*kb+1]+=gn*(nb_*dB(Dn)+nk*dB(-Dn))*d->fdd[2*kb];
                    cv[3*kb+2]-=gp*(pk*dB(Dp)+pb*dB(-Dp))*d->fdd[2*kb+1];
                }
            }
        }
    }
    for(int t=0;t<d->n_te;t++){                             /* metal contacts: linear in n, p */
        int c=d->te_c[t], pj=pc[c+1]; if(pj<0) continue;
        size_t k=d->te_k[t]; double *cv=nw_cvp(pj);
        cv[3*k+1]+=Q*d->te_K[2*t]; cv[3*k+2]-=Q*d->te_K[2*t+1];
        for(int q=d->te_c0[t]+1;q<d->te_c0[t]+d->te_cn[t];q++){
            size_t kq=d->tc_k[q]; cv[3*kq+1]+=Q*d->tc_K[2*q]; cv[3*kq+2]-=Q*d->tc_K[2*q+1];
        }
    }
}
/* quasi-Fermi potentials of the free semiconductor nodes from (psi, n, p) */
static void nw_qf(Dev *d){
    size_t N=NN(d);
    fd_update(d);                       /* (Fermi-Dirac: the factors of these densities) */
    #pragma omp parallel for schedule(static) if(N>PAR_MIN)
    for(size_t k=0;k<N;k++){
        if(d->kind[k]!=K_SEMI || car_fix(d,k)) continue;
        double VT=MK(d,k)->VT;
        d->phi_n[k]=d->phi[k]-VT*(log(fmax(d->n[k],1e-300))-lncK(d,k));
        d->phi_p[k]=d->phi[k]+VT*(log(fmax(d->p[k],1e-300))-lnvK(d,k));
    }
}
/* total current into the driven terminal (A): conduction + displacement */
static double nw_current(Dev *d, unsigned drv){
    double I[NC_MAX],S[NC_MAX],Qc[NC_MAX],Cab[NC_MAX],tot=0.;
    int nc=d->n_cons;
    terminal_currents(d,I,S);
    if(g_nw.dc){ for(int c=0;c<nc;c++) if((drv>>c)&1u) tot+=I[c]; return tot; }   /* DC: conduction only */
    contact_charges(d,Qc,Cab);
    for(int c=0;c<nc;c++){
        if(!((drv>>c)&1u)) continue;
        double dq=d->tr_a[0]*Qc[c]+d->tr_a[1]*d->tr_Q[0][c];
        if(d->tr_a[2]!=0.) dq+=d->tr_a[2]*d->tr_Q[1][c];
        tot+=I[c]+dq/d->tr_dt;
    }
    return tot;
}
/* The state at step length lam of the Newton update (g_nw.dx, dV) from the
   base state g_nw.b0 (psi, n, p of every node; the driven voltage Vc0):
   psi + lam dpsi, c + lam dc - but a density falls by at most a factor
   1000 per iteration (stays positive; a front of falling densities drops by
   decades in a few iteration).
   Returns the largest density change relative to the local charge scale. */
static double nw_apply(Dev *d, double lam, const double *dV, const double *Vc0, int np, const unsigned *pm, double *Va, double *Vc){
    size_t N=NN(d); int nc=d->n_cons; const double *dx=g_nw.dx, *cs=g_nw.cs, *b=g_nw.b0;
    double ec=0.;
    for(size_t k=0;k<N;k++){
        if(!is_dir(d,k)) d->phi[k]=b[3*k]+lam*dx[3*k];
        if(d->kind[k]!=K_SEMI || car_fix(d,k)) continue;
        double n=b[3*k+1], p=b[3*k+2];
        double yn=lam*dx[3*k+1]/cs[3*k+1], yp=lam*dx[3*k+2]/cs[3*k+2];
        double nn=fmax(n*fmax(1.+yn,1e-3),1e-30), pn=fmax(p*fmax(1.+yp,1e-3),1e-30);
        double sc=n+p+fabs(d->Nd[k]-d->Na[k])+d->tr_Sfl;
        double a=fmax(fabs(nn-n),fabs(pn-p))/sc; if(a>ec) ec=a;
        d->n[k]=nn; d->p[k]=pn;
    }
    if(np>0){
        double sj[NPM]; signed char pc[NC_MAX+1]; pc[0]=-1;
        for(int c=0;c<NC_MAX;c++) pc[c+1]=-1;
        for(int j=0;j<np;j++){
            sj[j]=lam*dV[j]; Vc[j]=Vc0[j]+sj[j];
            for(int c=0;c<nc;c++) if((pm[j]>>c)&1u){ Va[c]=Vc[j]; d->cons[c].V=Vc[j]; if(pc[c+1]<0) pc[c+1]=(signed char)j; }
        }
        for(size_t k=0;k<N;k++){
            int j=pc[d->con_mask[k]]; if(j<0) continue;
            d->phi[k]=b[3*k]+sj[j];
            if(car_fix(d,k)){ d->phi_n[k]=Vc[j]; d->phi_p[k]=Vc[j]; }
        }
    }
    return ec;
}
/* Newton solve of the present time level (storage coefficients set; the
   state holds the starting guess, Va the voltages - those of the driven
   contacts are the start of the circuit's unknown when Reff > 0).  Returns
   1 when converged (state, Va and the contacts' V updated). */
/* a small dense system (n <= NPM) by Gaussian elimination with partial
   pivoting: factor A (n x n, row major) in place, then solve; a zero pivot
   gives a zero component (as the one-port division did) */
static void sm_lu(double *A, int n, int *pv){
    for(int k=0;k<n;k++){
        int p=k; for(int i=k+1;i<n;i++) if(fabs(A[i*n+k])>fabs(A[p*n+k])) p=i;
        pv[k]=p;
        if(p!=k) for(int c=0;c<n;c++){ double t=A[k*n+c]; A[k*n+c]=A[p*n+c]; A[p*n+c]=t; }
        if(A[k*n+k]==0.) continue;
        for(int i=k+1;i<n;i++){ double f=A[i*n+k]/A[k*n+k]; A[i*n+k]=f; for(int c=k+1;c<n;c++) A[i*n+c]-=f*A[k*n+c]; }
    }
}
static void sm_solve(const double *A, int n, const int *pv, double *x){
    for(int k=0;k<n;k++){ if(pv[k]!=k){ double t=x[k]; x[k]=x[pv[k]]; x[pv[k]]=t; }
                          for(int i=k+1;i<n;i++) x[i]-=A[i*n+k]*x[k]; }
    for(int k=n-1;k>=0;k--){
        double s=x[k]; for(int c=k+1;c<n;c++) s-=A[k*n+c]*x[c];
        x[k] = A[k*n+k]!=0. ? s/A[k*n+k] : 0.;
    }
}
static int nw_solve_p(Dev *d, double *Va, int np, const unsigned *pm, const double *Gm, const double *Sm, int maxit,
                      double tol, int *iters, double *res);
static int nw_solve(Dev *d, double *Va, unsigned drv, int circ, double Gc, double Sc, int maxit, double tol,
                    int *iters, double *res){
    return nw_solve_p(d,Va,(circ && drv)?1:0,&drv,&Gc,&Sc,maxit,tol,iters,res);
}
/* With np ports (pm[j] their contact masks): the circuit's equations
   sum_i Gm[j,i] V_i + I_j = Sm[j] (I_j the port's total current into the
   device), the port voltages as np extra unknowns - the bordered system by
   np + 1 back-substitutions with the same factors. */
static int nw_solve_p(Dev *d, double *Va, int np, const unsigned *pm, const double *Gm, const double *Sm, int maxit,
                      double tol, int *iters, double *res){
    size_t N=NN(d), nu=3*N; int nc=d->n_cons;
    if(!nw_alloc(d) || !nw_ports_alloc(np)) return 0;
    if(np>NPM) return 0;
    const int circ = np>0;
    double Vc[NPM]={0.}, dV[NPM]={0.}, Vc0[NPM], fc[NPM], dcc[NPM*NPM], Gd[NPM*NPM], M[NPM*NPM], Md[NPM]={0.}; int pv[NPM];
    for(int j=0;j<np;j++) for(int c=0;c<nc;c++) if((pm[j]>>c)&1u){ Vc[j]=Va[c]; break; }
    double *F=g_nw.F, *dx=g_nw.dx, *cs=g_nw.cs, *rs=g_nw.rs;
    double span=0.; for(int c=0;c<nc;c++) for(int e=0;e<nc;e++) span=fmax(span,fabs(Va[c]-Va[e]));
    const double psimax=fmax(1.,0.25*span);
    /* a steady state also needs its terminal currents settled (the lagged
       terms - field-dependent mobility, avalanche, tunnelling, metal contacts
       - make the iteration converge only linearly where they matter) */
    const double itol = d->tol_c>0. ? d->tol_c : 1e-6;
    double Ip[NC_MAX], Ik[NC_MAX], Sk[NC_MAX]; int haveI=0;
    int conv=0, it, flat=0, weak=0, weakc=0, stag=0; double err=1e300, errp=1e300, fbest=1e300, ebest=1e300;
    const int zsym = g_nw.kind!=1 && g_nw.zinv==1;
    /* the velocity-saturation mobility: lagged while far from the solution
       (a robust, linearly converging start), in the Jacobian once an
       undamped update is below NW_DMU_TOL (quadratic convergence) */
    int full=0, refac=1, fullp=0, nfac=0, polish=0; double lamp=0., epol=0.;
    for(it=1;it<=maxit;it++){
        if(g_stop) break;
        g_nw.dmu_on=full;
        /* (the noise of a whole-mesh iteration; the quasi-Fermi levels of
           the last update first - the layers are rebuilt from them) */
        if(zsym){ nw_qf(d); nw_zsym(d); }
        nw_qf(d);
        nw_mob(d); tun_update(d,Va); te_update(d,Va); ii_update(d);
        for(int h=0;h<2;h++){
            tun_scatter(d,h); te_scatter(d,h);
            memcpy(g_nw.tk[h],d->tk,N*sizeof(double)); memcpy(g_nw.tg[h],d->tg,N*sizeof(double));
        }
        double t0=wtime();
        nw_assemble_p(d,Va,np,pm,Gd);
        for(int j=0;j<np;j++){                                         /* G V + I = S */
            double f=0.;
            for(int i=0;i<np;i++){ f+=Gm[j*np+i]*Vc[i]; dcc[j*np+i]=Gm[j*np+i]+Gd[j*np+i]; }
            fc[j]=f+nw_current(d,pm[j])-Sm[j];
        }
        nw_scales(d);
        double t1=wtime(); g_nwt[0]+=t1-t0;
        /* a fresh factorisation, or the last one again (a simplified Newton
           step) while the iteration contracts well: near the solution the
           Jacobian hardly changes, and a solve costs a fraction of a
           factorisation */
        /* (a time step, or avalanche - its lagged feedback grows near
           breakdown: always a fresh factorisation) */
        const int fresh = refac || full!=fullp || NW_CHORD<=0. || !g_nw.dc || (d->models&(256|1024));
        if(fresh){
            if(!nw_factor(d,np)){ if(d->verbose) fprintf(stderr,"semisim: Newton: no direct solver for this mesh, or a singular Jacobian\n"); break; }
            memcpy(g_nw.rsf,rs,nu*sizeof(double)); memcpy(g_nw.csf,cs,nu*sizeof(double)); nfac++; g_nwt[4]+=1.;
        }
        fullp=full;
        const double *rsu=g_nw.rsf, *csu=g_nw.csf;       /* the scales of the factors in use */
        const int rf = fresh ? 0 : -1;                   /* (refinement against the factorised matrix only) */
        double t2=wtime(); g_nwt[1]+=t2-t1;
        /* dx = -J^-1 F */
        double *y=g_nw.y2, fres=0.;
        for(size_t q=0;q<nu;q++){ double f=F[q]/rs[q]; if(fabs(f)>fres) fres=fabs(f); y[q]=-F[q]/rsu[q]; }
        if(d->verbose>3){ size_t qm=0; double fm=0.; for(size_t q=0;q<nu;q++) if(fabs(F[q]/rs[q])>fm){ fm=fabs(F[q]/rs[q]); qm=q; }
            int i_,j_,l_; size_t km=qm/3; unidx(d,km,&i_,&j_,&l_);
            fprintf(stderr,"    max |F| %.3e row %zu at (%d,%d,%d) n %.3e p %.3e phin %.4e phi %.4e fdn %.3e qcn %.3e tk %.3e tg %.3e\n",fm,qm%3,i_,j_,l_,d->n[km],d->p[km],d->phi_n[km],d->phi[km],d->fdn[km],d->qcn[km],d->tk[km],d->tg[km]); }
        /* the equations hold to round-off (scaled residual): converged,
           whatever the update - in a floating region (the drift region of
           a blocking IGBT, no contact to its majority carriers) the
           Jacobian is nearly singular and turns round-off into updates of
           1e-4 V that would only stir the state */
        if(fres<=NW_FTOL && !circ){
            if(d->verbose>1) fprintf(stderr,"  newton %2d |F|=%.2e: at round-off\n",it,fres);
            err=0.; conv=1; d->nw_its++; break;
        }
        /* stagnation: neither the residual nor the update has reached a
           new low (0.9 of its best) in 6 iterations - round-off amplified by
           a nearly singular Jacobian (a floating region) or a lagged term
           that does not settle (avalanche near breakdown): the Gummel loop
           does better.  (The scaled residual alone can stall while the
           update converges: in a depleted region generation balances flux
           terms that the row's Jacobian entries do not show.) */
        int nb=0;
        if(fres<0.9*fbest){ fbest=fres; nb=1; }
        if(it>1 && err<0.9*ebest){ ebest=err; nb=1; }
        if(nb) stag=0; else if(++stag>=6 && it>8 && g_nw.dc){
            if(d->verbose) fprintf(stderr,"semisim: Newton: residual stalled at %.2e, update at %.2e - stop\n",fbest,ebest);
            break;
        }
        nw_lsolve(d,y,rf);
        for(size_t q=0;q<nu;q++) dx[q]=y[q]*csu[q];
        if(circ){
            for(int i=0;i<np;i++){
                double *yb=nw_ybp(i), *bv=nw_bvp(i);
                for(size_t q=0;q<nu;q++) yb[q]=bv[q]/rsu[q];
                nw_lsolve(d,yb,rf);
            }
            double c1[NPM];
            for(int j=0;j<np;j++){
                const double *cv=nw_cvp(j); double a=0., c2[NPM]={0.};
                for(size_t q=0;q<nu;q++){
                    double cvu=cv[q]; if(cvu==0.) continue;
                    a+=cvu*dx[q];
                    for(int i=0;i<np;i++) c2[i]+=cvu*nw_ybp(i)[q]*csu[q];
                }
                c1[j]=a;
                for(int i=0;i<np;i++) M[j*np+i]=dcc[j*np+i]-c2[i];
            }
            for(int j=0;j<np;j++) Md[j]=M[j*np+j];        /* (the port's G + dI/dV, before LU) */
            sm_lu(M,np,pv);
            for(int j=0;j<np;j++) dV[j]=-fc[j]-c1[j];
            sm_solve(M,np,pv,dV);
            for(int i=0;i<np;i++){ const double *yb=nw_ybp(i); double v=dV[i];
                                   for(size_t q=0;q<nu;q++) dx[q]-=yb[q]*csu[q]*v; }
        }
        /* damping: psi moves by at most psimax per iteration; a large
           correction (a diode turning from conduction to blocking bends I(V)
           sharply) is then cut back until the next simplified correction
           J^-1 F(x + lam dx), with the same factors, has shrunk - the natural
           monotonicity test (Deuflhard), in the norm below: the largest of
           |d psi|/VT, |d V|/VT and |d c| over the local charge scale
           n + p + |N_D - N_A| (a trace carrier's relative change does not count) */
        double t3=wtime(); g_nwt[2]+=t3-t2;
        for(size_t k=0;k<N;k++){ g_nw.b0[3*k]=d->phi[k]; g_nw.b0[3*k+1]=d->n[k]; g_nw.b0[3*k+2]=d->p[k]; }
        double mp=0., mc=0.;
        for(int j=0;j<np;j++) mp=fmax(mp,fabs(dV[j]));
        for(size_t k=0;k<N;k++){
            if(!is_dir(d,k)) mp=fmax(mp,fabs(dx[3*k]));
            if(d->kind[k]!=K_SEMI || car_fix(d,k)) continue;
            double S=d->n[k]+d->p[k]+fabs(d->Nd[k]-d->Na[k])+d->tr_Sfl;
            mc=fmax(mc,fmax(fabs(dx[3*k+1]),fabs(dx[3*k+2]))/S);
        }
        if(!(mp==mp) || !(mc==mc)){ if(d->verbose) fprintf(stderr,"semisim: Newton: NaN update\n"); break; }
        if(d->verbose>3){                           /* where the update is largest */
            size_t kp_=0, kc_=0; double ap_=0., ac_=0.;
            for(size_t k=0;k<N;k++){
                if(!is_dir(d,k) && fabs(dx[3*k])>ap_){ ap_=fabs(dx[3*k]); kp_=k; }
                if(d->kind[k]!=K_SEMI || car_fix(d,k)) continue;
                double S=d->n[k]+d->p[k]+fabs(d->Nd[k]-d->Na[k])+d->tr_Sfl;
                for(int r=1;r<3;r++) if(fabs(dx[3*k+r])/S>ac_){ ac_=fabs(dx[3*k+r])/S; kc_=k; }
            }
            int i1,j1,l1,i2,j2,l2; unidx(d,kp_,&i1,&j1,&l1); unidx(d,kc_,&i2,&j2,&l2);
            fprintf(stderr,"    max dpsi %.3e at (%d,%d,%d) kind %d; max dc %.3e at (%d,%d,%d) n=%.3e p=%.3e N=%.3e con=%d\n",
                    ap_,i1,j1,l1,d->kind[kp_],ac_,i2,j2,l2,d->n[kc_],d->p[kc_],d->Nd[kc_]-d->Na[kc_],d->con_mask[kc_]);
        }
        if(polish && fmax(mp,mc*0.02585)>fmax(10.*epol,10.*tol)){
            if(d->verbose>1) fprintf(stderr,"  newton %2d: the polishing step (%.2e) is not taken\n",it,fmax(mp,mc*0.02585));
            err=epol; conv=1; d->nw_its++; break;
        }
        double w0=fmax(mp/0.02585,mc), lam = mp>psimax ? psimax/mp : 1.;
        if(it==1) g_nw.w1=w0;
        double ec=0.; for(int j=0;j<np;j++) Vc0[j]=Vc[j];
        for(int ls=0;ls<8;ls++){
            ec=nw_apply(d,lam,dV,Vc0,np,pm,Va,Vc);
            if(w0<=1. || ls==7) break;
            /* simplified correction at the trial point */
            double dIdVt;
            if((d->models&256) && (NW_IIJ==2 || (NW_IIJ==1 && g_iij_dc))){ nw_qf(d); ii_update(d); }  /* (its own generation) */
            nw_assemble(d,Va,0u,&dIdVt);
            double *tb=y;                           /* (free now: dx holds the correction) */
            for(size_t q=0;q<nu;q++) tb[q]=-F[q]/rsu[q];
            nw_lsolve(d,tb,-1);
            double dVb[NPM]={0.};
            if(circ){
                for(int j=0;j<np;j++){
                    double fct=0.;
                    for(int i=0;i<np;i++) fct+=Gm[j*np+i]*Vc[i];
                    fct=fct+nw_current(d,pm[j])-Sm[j];
                    const double *cv=nw_cvp(j); double c1=0.;
                    for(size_t q=0;q<nu;q++){ double cvu=cv[q]; if(cvu!=0.) c1+=cvu*tb[q]*csu[q]; }
                    dVb[j]=-fct-c1;
                }
                sm_solve(M,np,pv,dVb);
            }
            double w=0.;
            for(int j=0;j<np;j++) w=fmax(w,fabs(dVb[j])/0.02585);
            for(size_t k=0;k<N;k++){
                double xp=tb[3*k];
                for(int i=0;i<np;i++) xp-=nw_ybp(i)[3*k]*dVb[i];
                xp*=csu[3*k];
                if(!is_dir(d,k)) w=fmax(w,fabs(xp)/0.02585);
                if(d->kind[k]!=K_SEMI || car_fix(d,k)) continue;
                double S=d->n[k]+d->p[k]+fabs(d->Nd[k]-d->Na[k])+d->tr_Sfl;
                for(int r=1;r<3;r++){
                    double xr=tb[3*k+r];
                    for(int i=0;i<np;i++) xr-=nw_ybp(i)[3*k+r]*dVb[i];
                    w=fmax(w,fabs(xr*csu[3*k+r])/S);
                }
            }
            if(w<=(1.-0.25*lam)*w0) break;
            lam*=0.5;
        }
        g_nwt[3]+=wtime()-t3;
        double ep=lam*mp; errp=err; err=fmax(ep,ec*0.02585);
        d->nw_its++;
        /* hopeless: the damping keeps cutting the step to a few per cent (a
           start too far away) - a smaller step (continuation, time step)
           does better than crawling on */
        if(g_nw.dmu){
            /* on where the lagged mobility holds the iteration back: an
               undamped update below NW_DMU_TOL that shrank by less than 0.4
               (a saturated channel; elsewhere the lagged iteration converges
               fast enough and is the more robust one) */
            double th = it>1 && errp>0. ? err/errp : 0.;
            if(!full && g_nw.dc && lam>=1. && lamp>=1. && err<NW_DMU_TOL && th>0.4) full=1;
            else if(full && lam<0.25) full=0;
        }
        lamp=lam;
        /* the next iteration reuses the factors after an undamped step that
           (with reused factors) shrank the update by NW_CHORD */
        refac = !(lam>=1. && err<NW_DMU_TOL && (fresh || (errp<1e299 && err<=NW_CHORD*errp)));
        if(lam<0.05){ weak++; weakc++; } else weakc=0;
        if(g_nw.dc ? (weakc>=3 || weak>=6) : (weakc>=5 || weak>=10)){   /* (a time step: more patience) */
            if(d->verbose) fprintf(stderr,"semisim: Newton: damped to %.3g (%d of %d its) - stop\n",lam,weak,it);
            break;
        }
        int icv=1;
        if(g_nw.dc && g_nw.dcI){                    /* the terminal currents must have settled too */
            nw_qf(d); terminal_currents(d,Ik,Sk);
            double Smx=0.; if(circ) for(int c=0;c<nc;c++) Smx=fmax(Smx,Sk[c]);   /* (a port: its voltage's
                                                        noise moves every terminal's current alike) */
            if(!haveI) icv=0;
            else for(int c=0;c<nc;c++) if(fabs(Ik[c]-Ip[c])>fmax(itol*fabs(Ik[c]),3e-14*fmax(Sk[c],Smx))) icv=0;
            memcpy(Ip,Ik,sizeof(double)*nc); haveI=1;
        }
        if(d->verbose>1) fprintf(stderr,"  newton %2d dpsi=%.3e dc=%.3e lam=%.3f |F|=%.2e Vc=%.6g path=%d%s%s\n",it,ep,ec,lam,fres,Vc[0],g_nw.path,
                                 g_nw.dmu_on?" mu'":"",fresh?"":" (old LU)");
        /* a DC solve with a circuit: the port voltage resolves only to its
           current's floor over the port's G + dI/dV (a load line through a
           diode at nA: 1e-7 V) - accept there, up to 1e-4 of the voltage */
        double tolc=tol;
        if(circ && g_nw.dc && haveI){
            double vfl=0.;
            for(int j=0;j<np;j++){
                double Sj=0.; for(int c=0;c<nc;c++) if((pm[j]>>c)&1u) Sj+=Sk[c];
                vfl=fmax(vfl,3e-14*Sj/fmax(fabs(Md[j]),1e-300));
            }
            double vm=0.; for(int j=0;j<np;j++) vm=fmax(vm,fabs(Vc[j]));
            tolc=fmax(tol,fmin(10.*vfl,1e-4*fmax(vm,1.)));
        }
        if(lam>=1. && err<tolc && icv){
            /* a steady state reached by steps with reused factors still has
               the residual of that linear convergence (~1e-9): one fresh
               Newton step takes it to round-off (the terminal currents to
               their resolution) - unless that step is large, the stirring of
               a floating region, which then is left as it is */
            if(g_nw.dc && g_nw.dcI && !fresh && !polish){ polish=1; epol=err; refac=1; continue; }
            conv=1; break;
        }
        /* round-off floor: the update has stopped shrinking (the scaled system
           resolves ~1e-9 V); accept within 100 tol once it stalls twice */
        flat = (lam>=1. && err<fmax(100.*fmin(tol,gummel_tol(d)),1e-8) && err>0.25*errp && icv) ? flat+1 : 0;
        if(flat>=2){ conv=1; if(d->verbose) fprintf(stderr,"semisim: Newton accepted at the round-off floor (%.2e)\n",err); break; }
    }
    nw_qf(d);
    g_nw.dmu_on=0;
    *iters = it>maxit ? maxit : it; *res=err;
    return conv;
}
#undef JB

/* ------------------------------------------ steady state by coupled Newton
   A DC continuation step solved by the coupled Newton (no storage terms)
   where a direct solver fits the device: the banded LU, the sparse LU of the
   whole mesh, or of one z-layer of a device extruded along z.  Method:
   0 auto - Newton, and where it fails at a small step the Gummel loop;
   1 Newton alone (a failure is reported); 2 the Gummel loop alone (as
   before 0.2.8).  The Newton result is the more accurate one: its error
   falls quadratically, so its update bounds it, while the Gummel loop
   stops on small updates of a linear iteration (IGBT on-state: Gummel at
   its default tolerances 3e-6 off, Newton 4e-10, from the tight solution). */
static int NW_DC = 0;
static int NW_DC_MAXIT = 40;
static double NW_TOL_MID = 1e-6;   /* (V) the sub-steps before the last of a continuation: only a start for the next */
static int dc_newton(Dev *d, const double *Va0, int last, int *iters, double *res){
    if(d->unstr || d->tr_on || !nw_avail(d)) return 0;
    size_t N=NN(d); double Va[NC_MAX], nm=0.;
    for(int c=0;c<d->n_cons;c++) Va[c]=Va0[c];
    for(size_t k=0;k<N;k++) if(d->kind[k]==K_SEMI){ double D=fabs(d->Nd[k]-d->Na[k]); if(D>nm) nm=D; }
    d->tr_Sfl=1e-6*nm+1e6;
    if(g_nw.kind!=1 && g_nw.zinv==1) nw_zsym(d);
    rebuild_np(d);
    g_nw.dc=1; g_nw.dcI=last;
    double tol = last ? gummel_tol(d) : fmax(gummel_tol(d),NW_TOL_MID);
    int ok=nw_solve(d,Va,0u,0,0.,0.,last?NW_DC_MAXIT:20,tol,iters,res);
    g_nw.dc=0; g_nw.dcI=0;
    d->dc_nwits=*iters; d->dc_w1=g_nw.w1;
    return ok;
}
/* the coupled Newton solves DC steps of this device */
static int nw_dc_on(Dev *d){ return NW_DC!=2 && !d->unstr && !d->tr_on && nw_avail(d); }
/* One DC continuation step: Newton where it fits, else the Gummel loop.
   last: the step that ends the continuation (full tolerance, settled
   currents); before it a sub-step only needs to start the next.  A failed
   Newton returns the failure (the continuation shortens the step) unless
   retry: then (method auto) the Gummel loop from the step's start.
   d->dc_used = 1 Newton, 2 Gummel, 4 Gummel after a failed Newton. */
static int dc_step(Dev *d, const double *Va, int maxg, double gtol, int last, int retry, int *its, double *res){
    int tried=0, failed=0;
    d->dc_used=2; d->dc_nwits=0;
    if(nw_dc_on(d) && NW_DC==0 && d->nw_skip>0){       /* a stretch where Newton keeps failing */
        d->nw_skip--; tried=1;
    } else if(nw_dc_on(d)){
        tried=1;
        nw_keep(d,g_nw.bk);
        int itn=0; double rn=0.;
        if(dc_newton(d,Va,last,&itn,&rn)){ d->dc_used=1; d->nw_fails=0; *its=itn; *res=rn; d->ii_err=0.; return 1; }
        if(d->verbose) fprintf(stderr,"semisim: Newton step failed (%d its)%s\n",itn,retry&&NW_DC==0?" - the Gummel loop":"");
        nw_back(d,g_nw.bk);
        if(!retry || NW_DC==1){ *its=itn; *res=rn; d->dc_used=0; return 0; }
        failed=1;
    }
    d->dc_used = tried ? 4 : 2;
    int ok=gummel(d,Va,maxg,gtol,its,res);
    /* Newton failed where the Gummel loop did not, twice in a row: leave
       the next steps to the Gummel loop (then try Newton again) */
    if(ok && failed && ++d->nw_fails>=2){ d->nw_skip=6; d->nw_fails=0; }
    return ok;
}
/* the solver of DC solves: 0 auto, 1 Newton, 2 Gummel; transients: Newton
   where it fits unless 2 */
void api3_set_method(int m){
    NW_DC = m<0||m>2 ? 0 : m;
    TR_METHOD = NW_DC==2 ? 1 : 0;
    g_nw.ok=0; gdev.nw_fails=gdev.nw_skip=0;
}
int api3_get_method(void){ return NW_DC; }
/* tuning knobs of the coupled Newton (tests, experiments): 0 velocity-
   saturation derivatives on/off, 1 their switch-on update (V), 2 the
   sub-step tolerance (V), 3 the sparse path's flop limit, 4 its memory
   limit (bytes), 5 sparse paths on/off, 6 the one-layer reduction of
   z-invariant devices on/off, 7 the factor-reuse contraction (0: always
   refactorise), 8 the nested dissection's leaf size (nodes).  Returns the
   old value. */
double api3_nw_set(int what, double v){
    double o=0.;
    switch(what){
    case 0: o=NW_DMU; NW_DMU = v!=0.; g_nw.ok=0; break;
    case 1: o=NW_DMU_TOL; NW_DMU_TOL=v; break;
    case 2: o=NW_TOL_MID; NW_TOL_MID=v; break;
    case 3: o=SP_FLOPS_MAX; SP_FLOPS_MAX=v; g_nw.ok=0; break;
    case 4: o=SP_MEM_MAX; SP_MEM_MAX=v; g_nw.ok=0; break;
    case 5: o=NW_SPARSE; NW_SPARSE = v!=0.; g_nw.ok=0; break;
    case 6: o=NW_ZRED; NW_ZRED = v!=0.; g_nw.ok=0; break;
    case 7: o=NW_CHORD; NW_CHORD=v; break;
    case 8: o=SP_LEAF; SP_LEAF = v<4. ? 4 : (int)v; g_nw.ok=0; g_sp.ok=0; g_sp2.ok=0; break;
    }
    return o;
}
/* what solved the last DC step: 1 Newton, 2 the Gummel loop, 4 the Gummel
   loop after a failed Newton */
int api3_get_dc_used(void){ return gdev.dc_used; }
/* the coupled Newton's linear solver for this device: out[0] path (1 banded,
   2 sparse, 3 one z-layer, 0 none), [1] z-invariant (1/0/-1), [2] predicted
   flops and [3] factor bytes of the sparse path in use, [4] perturbed pivots
   of the last factorisation, [5..8] seconds spent so far in assembly,
   factorisation, solves and the line search, [9] factorisations so far
   (out: 10 doubles) */
int api3_nw_info(double *out){
    Dev *d=&gdev;
    for(int q=0;q<10;q++) out[q]=0.;
    for(int q=0;q<5;q++) out[5+q]=g_nwt[q];
    if(!d->allocated || d->unstr || !nw_avail(d)) return 0;
    int path = g_nw.kind==1 ? 1 : (g_nw.zinv==1 ? 3 : g_nw.kind);
    const Sp *S = path==3 ? &g_sp2 : &g_sp;
    if(path==3) sp_analyse(&g_sp2,d->Nx,d->Ny,1);
    out[0]=path; out[1]=g_nw.zinv;
    if(path>=2){ out[2]=S->flops; out[3]=8.*S->words; out[4]=S->ntiny; }
    return path;
}

/* Debug: directional-derivative check of the Newton Jacobian at the present
   state (after a transient step: coefficients set).  out[0..2]: largest
   |F(x+v) - F(x) - J v| / (|J v| + tiny) over the Poisson, electron and hole
   rows; out[3..5]: the node of each; out[6]: the same for the driven
   current (drv) by x, out[7] by V. */
int api3_tr_jcheck(int drv, double eps, double *out){
    Dev *d=&gdev; size_t N=NN(d), nu=3*N; int nc=d->n_cons;
    if(!d->tr_on || !nw_alloc(d)) return 0;
    double Va[NC_MAX]; for(int c=0;c<nc;c++) Va[c]=d->cons[c].V;
    nw_qf(d); nw_mob(d); tun_update(d,Va); te_update(d,Va); ii_update(d);
    for(int h=0;h<2;h++){
        tun_scatter(d,h); te_scatter(d,h);
        memcpy(g_nw.tk[h],d->tk,N*sizeof(double)); memcpy(g_nw.tg[h],d->tg,N*sizeof(double));
    }
    double dIdV=0.; unsigned m=(unsigned)drv;
    nw_assemble(d,Va,m,&dIdV);
    double I0 = m ? nw_current(d,m) : 0.;
    double *F0=(double*)malloc(nu*8), *Jv=(double*)calloc(nu,8), *v=(double*)calloc(nu,8), *x0=(double*)malloc(nu*8);
    double *J=g_nw.J;
    for(size_t k=0;k<N;k++){ x0[3*k]=d->phi[k]; x0[3*k+1]=d->n[k]; x0[3*k+2]=d->p[k]; }
    memcpy(F0,g_nw.F,nu*8);
    unsigned long s=12345;
    for(size_t k=0;k<N;k++){
        s=s*6364136223846793005UL+1442695040888963407UL; double r1=((s>>11)&0xffff)/65536.-0.5;
        s=s*6364136223846793005UL+1442695040888963407UL; double r2=((s>>11)&0xffff)/65536.-0.5;
        s=s*6364136223846793005UL+1442695040888963407UL; double r3=((s>>11)&0xffff)/65536.-0.5;
        if(!is_dir(d,k)) v[3*k]=eps*0.02585*r1;
        if(d->kind[k]==K_SEMI && !car_fix(d,k)){ v[3*k+1]=eps*d->n[k]*r2; v[3*k+2]=eps*d->p[k]*r3; }
    }
    double cvv=0.;
    for(size_t k=0;k<N;k++){
        int i,j,l; unidx(d,k,&i,&j,&l);
        for(int sb=0;sb<7;sb++){
            size_t kb=k; double h,ar;
            if(sb && !nbr(d,i,j,l,sb-1,&kb,&h,&ar)) continue;
            for(int r=0;r<3;r++) for(int c=0;c<3;c++) Jv[3*k+r]+=J[63*k+9*sb+3*r+c]*v[3*kb+c];
        }
        for(int c=0;c<3;c++) cvv+=g_nw.cv[3*k+c]*v[3*k+c];
    }
    for(size_t k=0;k<N;k++){ d->phi[k]+=v[3*k]; d->n[k]+=v[3*k+1]; d->p[k]+=v[3*k+2]; }
    nw_assemble(d,Va,0u,&dIdV);
    double I1 = m ? nw_current(d,m) : 0.;
    for(int q=0;q<8;q++) out[q]=0.;
    for(size_t k=0;k<N;k++) for(int r=0;r<3;r++){
        double df=g_nw.F[3*k+r]-F0[3*k+r], e=fabs(df-Jv[3*k+r])/(fabs(Jv[3*k+r])+fabs(df)+1e-300);
        if(fabs(Jv[3*k+r])+fabs(df)<1e-12*(fabs(F0[3*k+r])+1e-300)) continue;
        if(e>out[r]){ out[r]=e; out[3+r]=(double)k; }
    }
    out[6]= m ? fabs((I1-I0)-cvv)/(fabs(cvv)+fabs(I1-I0)+1e-300) : 0.;
    for(size_t k=0;k<N;k++){ d->phi[k]=x0[3*k]; d->n[k]=x0[3*k+1]; d->p[k]=x0[3*k+2]; }
    if(m){
        double dvv=eps*0.02585, dIdV0=dIdV;
        nw_assemble(d,Va,m,&dIdV0);
        for(size_t k=0;k<N;k++) if(nw_drv(d,k,m)){ d->phi[k]+=dvv; if(car_fix(d,k)){ d->phi_n[k]+=dvv; d->phi_p[k]+=dvv; } }
        for(int c=0;c<nc;c++) if((m>>c)&1u){ Va[c]+=dvv; d->cons[c].V=Va[c]; }
        double I2=nw_current(d,m);
        out[7]=fabs((I2-I0)-dIdV0*dvv)/(fabs(dIdV0*dvv)+fabs(I2-I0)+1e-300);
        for(size_t k=0;k<N;k++) if(nw_drv(d,k,m)){ d->phi[k]-=dvv; if(car_fix(d,k)){ d->phi_n[k]-=dvv; d->phi_p[k]-=dvv; } }
        for(int c=0;c<nc;c++) if((m>>c)&1u){ Va[c]-=dvv; d->cons[c].V=Va[c]; }
    }
    free(F0); free(Jv); free(v); free(x0);
    return 1;
}

/* Debug: directional-derivative check of the steady-state Jacobian
   including the edge mobilities' dependence on the iterate (they are
   recomputed at the perturbed state; the other lagged terms stay).  out[0..2]
   the largest |F(x+v) - F(x) - J v| / (|J v| + |dF| + tiny) of the Poisson,
   electron and hole rows (rows with |dF| above 1e-6 of the row scale),
   out[3..5] their nodes; out[6..8] the same with the mobility frozen. */
int api3_nw_mobcheck(double eps, double *out){
    Dev *d=&gdev; size_t N=NN(d), nu=3*N; int nc=d->n_cons;
    for(int q=0;q<9;q++) out[q]=0.;
    if(!d->allocated || d->unstr || !nw_alloc(d)) return 0;
    double Va[NC_MAX]; for(int c=0;c<nc;c++) Va[c]=d->cons[c].V;
    int dc0=g_nw.dc; g_nw.dc=1; g_nw.dmu_on=1;
    nw_qf(d); nw_mob(d); tun_update(d,Va); te_update(d,Va); ii_update(d);
    for(int h=0;h<2;h++){
        tun_scatter(d,h); te_scatter(d,h);
        memcpy(g_nw.tk[h],d->tk,N*sizeof(double)); memcpy(g_nw.tg[h],d->tg,N*sizeof(double));
    }
    double dI=0.;
    nw_assemble(d,Va,0u,&dI); nw_scales(d);
    double *F0=(double*)malloc(nu*8), *Jv=(double*)calloc(nu,8), *v=(double*)calloc(nu,8), *x0=(double*)malloc(nu*8), *F1=(double*)malloc(nu*8);
    double *J=g_nw.J;
    for(size_t k=0;k<N;k++){ x0[3*k]=d->phi[k]; x0[3*k+1]=d->n[k]; x0[3*k+2]=d->p[k]; }
    memcpy(F0,g_nw.F,nu*8);
    unsigned long sd=12345;
    for(size_t k=0;k<N;k++){
        sd=sd*6364136223846793005UL+1442695040888963407UL; double r1=((sd>>11)&0xffff)/65536.-0.5;
        sd=sd*6364136223846793005UL+1442695040888963407UL; double r2=((sd>>11)&0xffff)/65536.-0.5;
        sd=sd*6364136223846793005UL+1442695040888963407UL; double r3=((sd>>11)&0xffff)/65536.-0.5;
        if(!is_dir(d,k)) v[3*k]=eps*0.02585*r1;
        if(d->kind[k]==K_SEMI && !car_fix(d,k)){ v[3*k+1]=eps*d->n[k]*r2; v[3*k+2]=eps*d->p[k]*r3; }
    }
    for(size_t k=0;k<N;k++){
        int i,j,l; unidx(d,k,&i,&j,&l);
        for(int sb=0;sb<7;sb++){
            size_t kb=k; double h,ar;
            if(sb && !nbr(d,i,j,l,sb-1,&kb,&h,&ar)) continue;
            for(int r=0;r<3;r++) for(int c=0;c<3;c++) Jv[3*k+r]+=J[63*k+9*sb+3*r+c]*v[3*kb+c];
        }
    }
    double rr[12]={0};
    for(int pass=0;pass<2;pass++){
        for(size_t k=0;k<N;k++){ d->phi[k]=x0[3*k]+v[3*k]; d->n[k]=x0[3*k+1]+v[3*k+1]; d->p[k]=x0[3*k+2]+v[3*k+2]; }
        nw_qf(d);
        if(pass==0) upd_mob(d);
        nw_assemble(d,Va,0u,&dI); memcpy(F1,g_nw.F,nu*8);
        double sd2[3]={0,0,0}, se2[3]={0,0,0};
        for(size_t k=0;k<N;k++) for(int r=0;r<3;r++){
            double df=F1[3*k+r]-F0[3*k+r], rsr=g_nw.rs[3*k+r];
            double e=fabs(df-Jv[3*k+r])/(rsr*eps);                /* in units of the scaled perturbation */
            sd2[r]+=df*df/(rsr*rsr); se2[r]+=(df-Jv[3*k+r])*(df-Jv[3*k+r])/(rsr*rsr);
            if(e>rr[6*pass+r]){ rr[6*pass+r]=e; rr[6*pass+3+r]=(double)k; }
        }
        if(d->verbose) fprintf(stderr,"mobcheck pass %d eps %.1e: |dF-Jv|/|dF| P %.2e n %.2e p %.2e\n",pass,eps,
                               sqrt(se2[0]/(sd2[0]+1e-300)),sqrt(se2[1]/(sd2[1]+1e-300)),sqrt(se2[2]/(sd2[2]+1e-300)));
        for(size_t k=0;k<N;k++){ d->phi[k]=x0[3*k]; d->n[k]=x0[3*k+1]; d->p[k]=x0[3*k+2]; }
        nw_qf(d); upd_mob(d);
        if(pass==0){ /* frozen: the mobility of the base state */ }
    }
    for(int q=0;q<6;q++) out[q]=rr[q];
    for(int q=0;q<3;q++) out[6+q]=rr[6+q];
    if(d->verbose){ for(int r=0;r<3;r++){ size_t k=(size_t)rr[3+r]; int i,j,l; unidx(d,k,&i,&j,&l);
        fprintf(stderr,"  worst row %d at (%d,%d,%d) kind %d con %d n %.3e p %.3e Nd %.3e Na %.3e fdn %.3e fdp %.3e qcn %.3e qcp %.3e mat %d\n",r,i,j,l,(int)d->kind[k],d->con_mask[k],d->n[k],d->p[k],d->Nd[k],d->Na[k],d->fdn[k],d->fdp[k],d->qcn[k],d->qcp[k],d->mat_idx[k]); } }
    g_nw.dc=dc0; g_nw.dmu_on=0;
    free(F0); free(Jv); free(v); free(x0); free(F1);
    return 1;
}

/* Start a transient from the present (converged) state, at t = 0: it is the
   first held level.  1 = ready. */
/* A DC solve with one terminal (the contacts of bit mask drv) in a circuit:
   G V + I = S, I the terminal's current into the device (A per simulated
   cell) and V its voltage - a current source (G = 0, S = I) or a source V_s
   behind a resistor R (G = 1/R, S = V_s/R: a load line).  The coupled
   Newton solves the device with V as one more unknown, from the present
   state; the caller steps S (a sweep through snapback: V falls while I
   rises).  The other contacts stay at their present voltages.  Returns 1
   converged, 0 not (the state is put back), -1 no coupled Newton for this
   mesh (a prism mesh, a large 3-D mesh, method gummel).  out[4]: V, I,
   Newton iterations, residual. */
int api3_dc_circuit(int drv, double G, double S, double *out){
    Dev *d=&gdev;
    if(out) for(int q=0;q<4;q++) out[q]=0.;
    if(!d->allocated || !d->have_solution || d->tr_on) return 0;
    if(!prepare(d)) return 0;
    if(!nw_dc_on(d)) return -1;
    const int nc=d->n_cons; unsigned m=(unsigned)drv; if(nc<32) m&=(1u<<nc)-1u;
    if(!m) return 0;
    size_t N=NN(d); double Va[NC_MAX], V0[NC_MAX], nm=0.;
    for(int c=0;c<nc;c++){ V0[c]=d->cons[c].Vprev; d->cons[c].V=V0[c]; Va[c]=V0[c]; }
    for(size_t k=0;k<N;k++) if(d->kind[k]==K_SEMI){ double D=fabs(d->Nd[k]-d->Na[k]); if(D>nm) nm=D; }
    d->tr_Sfl=1e-6*nm+1e6;
    mob0_init(d); upd_mob(d);
    nw_keep(d,g_nw.bk);
    if(g_nw.kind!=1 && g_nw.zinv==1) nw_zsym(d);
    set_vrange(d,Va); rebuild_np(d);
    g_nw.dc=1; g_nw.dcI=1; g_iij_dc=1;
    int its=0; double res=0.;
    int ok=nw_solve(d,Va,m,1,G,S,NW_DC_MAXIT,gummel_tol(d),&its,&res);
    g_nw.dc=0; g_nw.dcI=0; g_iij_dc=0;
    if(!ok){
        nw_back(d,g_nw.bk);
        for(int c=0;c<nc;c++) d->cons[c].V=V0[c];
        upd_mob(d);
    } else {
        for(int c=0;c<nc;c++){ d->cons[c].Vprev=d->cons[c].V; Va[c]=d->cons[c].V; }
        set_vrange(d,Va);
        d->e_n=0;                                   /* (no sweep predictor across this solve) */
    }
    ii_update(d);
    report_currents(d,ok);
    upd_J(d); mob_display(d);
    d->converged=ok; d->conv_iter=its; d->conv_res=res; d->dc_used=1;
    if(out){
        double I=0.; int c0=-1;
        for(int c=0;c<nc;c++) if((m>>c)&1u){ I+=d->cons[c].I; if(c0<0) c0=c; }
        out[0]=d->cons[c0].V; out[1]=I; out[2]=its; out[3]=res;
    }
    return ok;
}
/* ================================================ small-signal AC (0.3)
   At a steady state solved on the coupled Newton's mesh, a small sinusoidal
   voltage dV_i e^{jwt} on port i moves the state by dx e^{jwt}:
       (J + jw M) dx = -b_i dV_i
   J the steady-state Jacobian, M the storage matrix (the box volume on the
   electron and hole rows of every free semiconductor node - the same nodes
   as the transient's storage terms; Poisson has none), b_i = dF/dV_i (Laux
   1985).  The port currents are conduction plus displacement, as in the
   transient: dI_j = c_j.dx + G_ji + jw (q_j.dx + Gq_ji), c_j and G the
   derivatives of the conduction current out of port j, q_j and Gq of its
   electrode charge (Gauss, contact_charges).  So Y_ji = dI_j/dV_i; every
   column sums to zero (Kirchhoff) to the solver's tolerance.
   J is nw_assemble_p's analytic Jacobian plus the terms the Newton path
   lags (re-evaluates between iterations): the edge mobilities (velocity
   saturation, the surface mobility's transverse field, Coulomb scattering),
   avalanche and band-to-band generation, gate tunnelling and the metal
   contacts' emission.  Their part of J v - and of b and of the currents -
   is a central difference: the lagged quantities evaluated at x +- e v, the
   residual at x with them (ac_lag).  So the small-signal model is the
   linearisation of the whole discrete model (the low-frequency limit is
   the DC conductance by finite differences of solves).
   Trap dynamics (models bit 11): the occupancy of every trap entry follows
   at its own rate, df = (c_n (1-f) dn - c_p f dp)/(jw + S) with S = c_n n +
   e_n + c_p p + e_p - a frequency-dependent local block per node (no new
   unknowns), as in the transient's BDF elimination with a0/dt -> jw.
   Without it the traps follow at once (their steady-state derivatives).
   Solver: GMRES in complex arithmetic on the scaled system, preconditioned
   (right) by the real LU of J + w M (analytic part) - one factorisation per
   frequency, the direct solvers of the Newton path (banded, sparse, one
   z-layer).  For M >= 0 and J's eigenvalues in the right half plane the
   preconditioned eigenvalues (l + jwm)/(l + wm) lie within 45 degrees of
   1, |.| in [0.71, 1]: a few tens of iterations at any frequency. */
#include <complex.h>
#undef I                     /* (I is a variable name elsewhere in this file) */
#define CI _Complex_I
typedef double complex dcx;
static struct {
    int ok, np, nf, lag; size_t N, nu; unsigned pm[NPM];
    double *J0, *JP, *Mv, *qv, Gd[NPM*NPM], Gq[NPM*NPM], Gl[NPM*NPM];   /* JP: the preconditioner's (velocity-saturation derivatives in) */
    double *bl;                  /* the lagged part of b_i (np x nu) */
    double *tdb;                 /* trap dynamics: per node 9 complex at w, then 9 at 0 (re, im) */
    int *tdk;                    /* node -> slot in tdb (-1) */
    dcx *xs;                     /* the last frequency's solution of every port (np x nu) */
    dcx *li;                     /* the lagged part of the port currents of the last matvec's direction */
    double *s5, *Jl, *Fl, *Fp;   /* lag: the base state (5 N), scratch J (63 N), F (nu) x 2 */
    double Va[NC_MAX], fl;
    double *bv, *cv;             /* the ports' dF/dV and dI/dx (np x nu each) */
    unsigned long long sig;      /* the state, ports and settings the setup is for */
    double *L;                   /* the lagged terms' Jacobian (9 per node pair, window W around each node), NULL: differenced along each direction */
    int Lr[3], Lw;               /* its window: reach per axis, the nodes in it */
    double *rs3, *cs3, cxw;      /* the scales of the complex factors' system, and their angular frequency */
    double *J6, *rs6, *cs6;      /* the complex preconditioner J + jw M in its real form (6 per node, 7 x 36 per node) */
    int cx;                      /* the present frequency's preconditioner: 1 the complex factors (g_sp6), 0 the real J + w M */
} g_ac;
static Sp g_sp6;
static double ac_maxbytes(void);
static int AC_CX = 1;            /* the complex factors as the preconditioner (SEMISIM_AC_CX=0: the real one alone) */
static double AC_REW = 1e30;     /* the last factors are tried up to this frequency ratio away (any: a failing try costs AC_REIT iterations) */
static int AC_REIT = 12;         /* ... and kept while a port needs at most this many iterations */
static void ac_free(void){
    free(g_ac.J6); free(g_ac.rs6); free(g_ac.cs6); sp_free(&g_sp6); free(g_ac.L); free(g_ac.rs3); free(g_ac.cs3); free(g_ac.bv); free(g_ac.cv);
    free(g_ac.J0); free(g_ac.JP); free(g_ac.Mv); free(g_ac.qv); free(g_ac.bl); free(g_ac.tdb); free(g_ac.tdk); free(g_ac.xs);
    free(g_ac.s5); free(g_ac.Jl); free(g_ac.Fl); free(g_ac.Fp);
    memset(&g_ac,0,sizeof(g_ac));
}
/* the lagged quantities at the present state (as nw_solve evaluates them) */
static int AC_LAGMASK = -1;
static void ac_lagged(Dev *d, const double *Va){
    size_t N=NN(d);
    if(AC_LAGMASK<0){ const char *e=env_get("SEMISIM_AC_LAGMASK"); AC_LAGMASK = e ? atoi(e) : 15; }
    const int fz=g_fd_frozen; g_fd_frozen=1;       /* (Fermi-Dirac: analytic in J, not a lagged term) */
    nw_qf(d); if(AC_LAGMASK&1) upd_mob(d); if(AC_LAGMASK&2) tun_update(d,Va); if(AC_LAGMASK&4) te_update(d,Va); if(AC_LAGMASK&8) ii_update(d);
    g_fd_frozen=fz;
    for(int h=0;h<2;h++){
        tun_scatter(d,h); te_scatter(d,h);
        memcpy(g_nw.tk[h],d->tk,N*sizeof(double)); memcpy(g_nw.tg[h],d->tg,N*sizeof(double));
    }
}
static void ac_save(const Dev *d){
    size_t N=NN(d);
    memcpy(g_ac.s5,d->phi,N*sizeof(double)); memcpy(g_ac.s5+N,d->n,N*sizeof(double)); memcpy(g_ac.s5+2*N,d->p,N*sizeof(double));
    memcpy(g_ac.s5+3*N,d->phi_n,N*sizeof(double)); memcpy(g_ac.s5+4*N,d->phi_p,N*sizeof(double));
}
static void ac_restore(Dev *d){
    size_t N=NN(d);
    memcpy(d->phi,g_ac.s5,N*sizeof(double)); memcpy(d->n,g_ac.s5+N,N*sizeof(double)); memcpy(d->p,g_ac.s5+2*N,N*sizeof(double));
    memcpy(d->phi_n,g_ac.s5+3*N,N*sizeof(double)); memcpy(d->phi_p,g_ac.s5+4*N,N*sizeof(double));
}
/* the residual (into Fo) and the ports' conduction currents (Io) at the
   base state with the lagged quantities of the state x + e v (v: nu, or
   NULL) and port voltages Va + e dV (dV: np, or NULL) */
static void ac_lag_eval(Dev *d, const double *v, const double *dV, double e, double *Fo, double *Io){
    size_t N=NN(d); int nc=d->n_cons; double Va[NC_MAX];
    memcpy(Va,g_ac.Va,sizeof(Va));
    if(v){
        for(size_t k=0;k<N;k++){
            if(!is_dir(d,k)) d->phi[k]+=e*v[3*k];
            if(d->kind[k]!=K_SEMI || car_fix(d,k)) continue;
            d->n[k]=fmax(d->n[k]+e*v[3*k+1],1e-30); d->p[k]=fmax(d->p[k]+e*v[3*k+2],1e-30);
        }
    }
    if(dV){
        for(int j=0;j<g_ac.np;j++){
            double s=e*dV[j]; if(s==0.) continue;
            for(int c=0;c<nc;c++) if((g_ac.pm[j]>>c)&1u){ Va[c]+=s; d->cons[c].V=Va[c]; }
            for(size_t k=0;k<N;k++){
                int c=d->con_mask[k]; if(!c || !((g_ac.pm[j]>>(c-1))&1u)) continue;
                d->phi[k]+=s;
                if(car_fix(d,k)){ d->phi_n[k]+=s; d->phi_p[k]+=s; }
            }
        }
    }
    ac_lagged(d,Va);
    ac_restore(d);
    for(int c=0;c<nc;c++) d->cons[c].V=g_ac.Va[c];
    double *J=g_nw.J, *F=g_nw.F, dI;
    g_nw.J=g_ac.Jl; g_nw.F=Fo;                 /* (g_nw.J may hold the matrix the sparse LU refines against) */
    nw_assemble(d,g_ac.Va,0u,&dI);
    g_nw.J=J; g_nw.F=F;
    if(Io){
        double Ic[NC_MAX], Sc[NC_MAX];
        terminal_currents(d,Ic,Sc);
        for(int j=0;j<g_ac.np;j++){ Io[j]=0.; for(int c=0;c<nc;c++) if((g_ac.pm[j]>>c)&1u) Io[j]+=Ic[c]; }
    }
}
static int AC_LAGB = 3;          /* decades per piece of a direction (SEMISIM_AC_LAGB; 0: one piece) */
static double AC_LAGE = 1e-5;    /* the relative step (SEMISIM_AC_LAGE) */
static void ac_lag(Dev *d, const double *v, double *out, double *Io){
    size_t N=NN(d), nu=3*N; double Ip[NPM], Im[NPM];
    for(int j=0;j<g_ac.np;j++) Io[j]=0.;
    /* the relative size of every component (psi against V_T, a density
       against itself): a direction whose components span many decades
       (the preconditioner's answer in a region of negligible minority
       carriers) is split into pieces of AC_LAGB decades, each differenced
       with its own step - one step for all would leave the smaller ones
       below round-off.  The lagged part is linear in v: the pieces add. */
    double *rq=(double*)malloc(nu*sizeof(double)), *vb=(double*)malloc(nu*sizeof(double));
    if(!rq || !vb){ free(rq); free(vb); return; }
    double m=0.;
    for(size_t k=0;k<N;k++){
        rq[3*k]=is_dir(d,k) ? 0. : fabs(v[3*k])/MK(d,k)->VT;
        int c = d->kind[k]==K_SEMI && !car_fix(d,k);
        rq[3*k+1]= c ? fabs(v[3*k+1])/fmax(d->n[k],1e-20) : 0.;
        rq[3*k+2]= c ? fabs(v[3*k+2])/fmax(d->p[k],1e-20) : 0.;
        for(int r=0;r<3;r++) m=fmax(m,rq[3*k+r]);
    }
    const int NB=6;
    for(int b=0;b<NB && m>0.;b++){
        double hi = AC_LAGB>0 ? m*pow(10.,-AC_LAGB*b) : m, lo = AC_LAGB>0 && b<NB-1 ? hi*pow(10.,-AC_LAGB) : 0.;
        double mb=0.; size_t cnt=0;
        for(size_t q=0;q<nu;q++){
            int in = rq[q]>lo && rq[q]<=hi*(1.+1e-12) && rq[q]>0.;
            vb[q] = in ? v[q] : 0.; if(in){ cnt++; mb=fmax(mb,rq[q]); }
        }
        if(cnt){
            double e=AC_LAGE/mb;
            ac_lag_eval(d,vb,NULL,e,g_ac.Fl,Ip);
            ac_lag_eval(d,vb,NULL,-e,g_ac.Fp,Im);
            double s=0.5/e;
            for(size_t q=0;q<nu;q++) out[q]+=(g_ac.Fl[q]-g_ac.Fp[q])*s;
            for(int j=0;j<g_ac.np;j++) Io[j]+=(Ip[j]-Im[j])*s;
        }
        if(AC_LAGB<=0) break;
    }
    free(rq); free(vb);
}
/* the trap entries' complex derivatives at node k, angular frequency w:
   blk[1..2] d rho / d (n,p), [4..5] dU_n, [7..8] dU_p */
static void ac_trap_blk(const Dev *d, size_t k, double w, dcx *blk){
    for(int q=0;q<9;q++) blk[q]=0.;
    for(int q=d->tr_rp[k];q<d->tr_rp[k+1];q++){
        double cn,cp,en,ep; trap_coef(d,k,q,&cn,&cp,&en,&ep);
        const double n=d->n[k], p=d->p[k], S=cn*n+en+cp*p+ep, f=(cn*n+ep)/(S+1e-300), Nt=d->tr_N[q];
        dcx den=S+CI*w;
        dcx fn=cn*(1.-f)/den, fp=-cp*f/den;
        if(d->tsp[d->tr_s[q]].type){ blk[1]-=Nt*fn; blk[2]-=Nt*fp; }
        blk[4]+=Nt*(cn*(1.-f)-(cn*n+en)*fn); blk[5]-=Nt*(cn*n+en)*fp;
        blk[7]+=Nt*(cp*p+ep)*fn;             blk[8]+=Nt*(cp*f+(cp*p+ep)*fp);
    }
}
/* The lagged terms' Jacobian as a matrix: central differences by columns,
   the columns of nodes AC_LR apart in every direction together (a lagged
   quantity at a node depends on the states within AC_LR nodes of it: the
   edge mobilities on their nodes' and neighbours' fields).  A fixed
   matrix keeps the GMRES operator linear - differencing the lagged
   quantities along each Krylov direction is not, where they have kinks
   (the field's magnitude, a model's switch-over), and near threshold that
   stalled the solves.  Returns 1, 0 when it does not fit in memory. */
static int AC_LR = 2, AC_LMAT = 1;
static int ac_lag_matrix(Dev *d){
    const int Nx=d->Nx, Ny=d->Ny, Nz=d->Nz; const size_t N=NN(d), nu=3*N;
    int R[3]={Nx>1?AC_LR:0, Ny>1?AC_LR:0, Nz>1?AC_LR:0}, a[3], W=1;
    for(int x=0;x<3;x++){ a[x]=2*R[x]+1; W*=a[x]; g_ac.Lr[x]=R[x]; }
    g_ac.Lw=W;
    if((double)N*9.*W*sizeof(double) > 0.25*ac_maxbytes()) return 0;
    free(g_ac.L); g_ac.L=(double*)calloc(N*9*(size_t)W,sizeof(double));
    double *v=(double*)calloc(nu,sizeof(double)), *h=(double*)calloc(nu,sizeof(double));
    if(!g_ac.L || !v || !h){ free(g_ac.L); g_ac.L=NULL; free(v); free(h); return 0; }
    for(size_t k=0;k<N;k++){
        if(!is_dir(d,k)) h[3*k]=AC_LAGE*MK(d,k)->VT;
        if(d->kind[k]==K_SEMI && !car_fix(d,k)){ h[3*k+1]=AC_LAGE*fmax(d->n[k],1e-20); h[3*k+2]=AC_LAGE*fmax(d->p[k],1e-20); }
    }
    const int dims[3]={Nx,Ny,Nz};
    for(int cz=0;cz<a[2];cz++) for(int cy=0;cy<a[1];cy++) for(int cx=0;cx<a[0];cx++) for(int r=0;r<3;r++){
        int any=0;
        memset(v,0,nu*sizeof(double));
        for(int l=cz;l<Nz;l+=a[2]) for(int j=cy;j<Ny;j+=a[1]) for(int i=cx;i<Nx;i+=a[0]){
            size_t k=IDX(i,j,l,Nx,Ny); if(h[3*k+r]>0.){ v[3*k+r]=h[3*k+r]; any=1; }
        }
        if(!any) continue;
        ac_lag_eval(d,v,NULL,1.,g_ac.Fl,NULL);
        ac_lag_eval(d,v,NULL,-1.,g_ac.Fp,NULL);
        /* every row node: its window holds at most one perturbed node */
        #pragma omp parallel for collapse(2) schedule(static) if(N>PAR_MIN)
        for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++) for(int i=0;i<Nx;i++){
            size_t k=IDX(i,j,l,Nx,Ny); int c[3]={i,j,l}, cc[3]={cx,cy,cz}, o[3], ok=1;
            for(int x=0;x<3 && ok;x++){
                /* the perturbed coordinate within reach: c + o = cc (mod a), |o| <= R */
                int m=((cc[x]-c[x])%a[x]+a[x])%a[x]; if(m>R[x]) m-=a[x];
                o[x]=m; if(c[x]+m<0 || c[x]+m>=dims[x]) ok=0;
            }
            if(!ok) continue;
            size_t kb=IDX(i+o[0],j+o[1],l+o[2],Nx,Ny);
            double hb=v[3*kb+r]; if(hb==0.) continue;
            int wi=((o[2]+R[2])*a[1]+(o[1]+R[1]))*a[0]+(o[0]+R[0]);
            double *Lk=g_ac.L+((size_t)k*W+wi)*9;
            for(int q=0;q<3;q++) Lk[3*q+r]=(g_ac.Fl[3*k+q]-g_ac.Fp[3*k+q])/(2.*hb);
        }
    }
    free(v); free(h);
    return 1;
}
/* y += L x (the lagged terms' matrix; x complex) */
static void ac_lmul(const Dev *d, const dcx *x, dcx *y){
    const int Nx=d->Nx, Ny=d->Ny, Nz=d->Nz, *R=g_ac.Lr, W=g_ac.Lw; const size_t N=NN(d);
    const int a0=2*R[0]+1, a1=2*R[1]+1;
    #pragma omp parallel for collapse(2) schedule(static) if(N>PAR_MIN)
    for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++) for(int i=0;i<Nx;i++){
        size_t k=IDX(i,j,l,Nx,Ny); dcx s[3]={0.,0.,0.};
        for(int oz=-R[2];oz<=R[2];oz++){ if(l+oz<0 || l+oz>=Nz) continue;
        for(int oy=-R[1];oy<=R[1];oy++){ if(j+oy<0 || j+oy>=Ny) continue;
        for(int ox=-R[0];ox<=R[0];ox++){ if(i+ox<0 || i+ox>=Nx) continue;
            int wi=((oz+R[2])*a1+(oy+R[1]))*a0+(ox+R[0]);
            const double *Lk=g_ac.L+((size_t)k*W+wi)*9; size_t kb=IDX(i+ox,j+oy,l+oz,Nx,Ny);
            for(int q=0;q<3;q++) s[q]+=Lk[3*q]*x[3*kb]+Lk[3*q+1]*x[3*kb+1]+Lk[3*q+2]*x[3*kb+2];
        }}}
        y[3*k]+=s[0]; y[3*k+1]+=s[1]; y[3*k+2]+=s[2];
    }
}
/* y = A x on the whole mesh, A = J + jw M (+ the trap blocks at w minus
   their quasi-static part, already in J0; + the lagged terms).  li: the
   lagged part of the ports' conduction currents along x (np, may be NULL) */
static void ac_matvec(Dev *d, double w, const dcx *x, dcx *y, dcx *li){
    const int Nx=d->Nx, Ny=d->Ny, Nz=d->Nz; const size_t N=NN(d), nu=3*N;
    const double *J=g_ac.J0, *Mv=g_ac.Mv;
    #pragma omp parallel for collapse(2) schedule(static) if(N>PAR_MIN)
    for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++) for(int i=0;i<Nx;i++){
        size_t k=IDX(i,j,l,Nx,Ny); dcx s[3]={0.,0.,0.};
        for(int t=0;t<7;t++){
            size_t kb=k; double h,ar;
            if(t && !nbr(d,i,j,l,t-1,&kb,&h,&ar)) continue;
            const double *b=J+63*k+9*t;
            for(int r=0;r<3;r++) s[r]+=b[3*r]*x[3*kb]+b[3*r+1]*x[3*kb+1]+b[3*r+2]*x[3*kb+2];
        }
        for(int r=1;r<3;r++) s[r]+=CI*w*Mv[3*k+r]*x[3*k+r];
        if(g_ac.tdk && g_ac.tdk[k]>=0){
            const double *tb=g_ac.tdb+36*(size_t)g_ac.tdk[k];
            for(int r=0;r<3;r++) for(int c=1;c<3;c++){
                int e=3*r+c; dcx v=(tb[2*e]+CI*tb[2*e+1])-(tb[18+2*e]+CI*tb[18+2*e+1]);
                s[r]+=v*x[3*k+c];
            }
        }
        y[3*k]=s[0]; y[3*k+1]=s[1]; y[3*k+2]=s[2];
    }
    if(li) for(int j=0;j<g_ac.np;j++) li[j]=0.;
    if(!g_ac.lag) return;
    if(g_ac.L && !li){ ac_lmul(d,x,y); return; }
    double *v=(double*)calloc(nu,sizeof(double)), *o=(double*)calloc(nu,sizeof(double)), Io[NPM];
    if(!v || !o){ free(v); free(o); return; }
    for(int part=0;part<2;part++){
        for(size_t q=0;q<nu;q++) v[q] = part ? cimag(x[q]) : creal(x[q]);
        memset(o,0,nu*sizeof(double));
        ac_lag(d,v,o,Io);
        dcx u = part ? CI : 1.;
        for(size_t q=0;q<nu;q++) y[q]+=u*o[q];
        if(li) for(int j=0;j<g_ac.np;j++) li[j]+=u*Io[j];
    }
    free(v); free(o);
}
/* z = P^-1 v for the real factors of J + w M (scaled: v and z in the
   scaled unknowns of the factorisation) */
static void ac_prec(const Dev *d, const dcx *v, dcx *z, double *wr, double *wi){
    size_t nu=3*NN(d);
    if(g_ac.cx){                                     /* the complex factors: one solve, 6 per node */
        const size_t N=NN(d);
        double *b=(double*)malloc(6*N*sizeof(double));
        if(b){
            for(size_t k=0;k<N;k++) for(int r=0;r<3;r++){ b[6*k+r]=creal(v[3*k+r]); b[6*k+3+r]=cimag(v[3*k+r]); }
            sp_solve(&g_sp6,g_ac.J6,g_ac.cs6,g_ac.rs6,b,0);
            for(size_t k=0;k<N;k++) for(int r=0;r<3;r++) z[3*k+r]=b[6*k+r]+CI*b[6*k+3+r];
            free(b); return;
        }
    }
    for(size_t q=0;q<nu;q++){ wr[q]=creal(v[q]); wi[q]=cimag(v[q]); }
    nw_lsolve(d,wr,0); nw_lsolve(d,wi,0);
    for(size_t q=0;q<nu;q++) z[q]=wr[q]+CI*wi[q];
}
/* restarted GMRES(m), right preconditioning, on the scaled system
   (rows / rs, unknowns * cs): solve A x = b (unscaled x, b).  Returns the
   iterations, -1 when not converged (stalled: a restart that does not
   halve the residual, or maxit); *rr the final relative residual. */
#define AC_M 40
static double AC_STALL = 0.5;    /* a restart that leaves more than this of the residual: stalled */
static int ac_gmres(Dev *d, double w, const dcx *b, dcx *x, double tol, int maxit, double *rr){
    size_t nu=3*NN(d); const double *rs = g_ac.cx ? g_ac.rs3 : g_nw.rs, *cs = g_ac.cx ? g_ac.cs3 : g_nw.cs;
    dcx *V=(dcx*)malloc((size_t)(AC_M+1)*nu*sizeof(dcx)), *Z=(dcx*)malloc((size_t)AC_M*nu*sizeof(dcx));
    dcx *r=(dcx*)malloc(nu*sizeof(dcx)), *t=(dcx*)malloc(nu*sizeof(dcx));
    double *wr=(double*)malloc(nu*sizeof(double)), *wi=(double*)malloc(nu*sizeof(double));
    int its=-1; *rr=1.;
    if(!V||!Z||!r||!t||!wr||!wi) goto out;
    dcx H[(AC_M+1)*AC_M], g[AC_M+1], cg[AC_M], sg[AC_M];
    double bn=0.;
    for(size_t q=0;q<nu;q++){ x[q]=0.; double a=cabs(b[q]/rs[q]); bn+=a*a; }
    bn=sqrt(bn); *rr=0.;
    if(bn==0.){ its=0; goto out; }
    int tot=0; double rprev=1e300;
    for(;;){
        /* r = (b - A x) / rs */
        ac_matvec(d,w,x,t,NULL);
        double rn=0.;
        for(size_t q=0;q<nu;q++){ r[q]=(b[q]-t[q])/rs[q]; double a=cabs(r[q]); rn+=a*a; }
        rn=sqrt(rn); *rr=rn/bn;
        if(d->verbose>2) fprintf(stderr,"    gmres %d: %.3e\n",tot,*rr);
        if(*rr<=tol){ its=tot; break; }
        if(tot>=maxit || rn>AC_STALL*rprev) break;                /* (stalled at round-off) */
        rprev=rn;
        for(size_t q=0;q<nu;q++) V[q]=r[q]/rn;
        for(int q=0;q<=AC_M;q++) g[q]=0.;
        g[0]=rn;
        int m=0;
        for(;m<AC_M && tot<maxit;m++,tot++){
            dcx *vm=V+(size_t)m*nu, *zm=Z+(size_t)m*nu, *vn=V+(size_t)(m+1)*nu;
            ac_prec(d,vm,zm,wr,wi);                         /* z = P^-1 v (scaled) */
            for(size_t q=0;q<nu;q++) t[q]=zm[q]*cs[q];       /* unscaled unknowns */
            ac_matvec(d,w,t,vn,NULL);
            for(size_t q=0;q<nu;q++) vn[q]/=rs[q];
            for(int i=0;i<=m;i++){                           /* modified Gram-Schmidt */
                const dcx *vi=V+(size_t)i*nu; dcx h=0.;
                for(size_t q=0;q<nu;q++) h+=conj(vi[q])*vn[q];
                H[i*AC_M+m]=h;
                for(size_t q=0;q<nu;q++) vn[q]-=h*vi[q];
            }
            double hn=0.; for(size_t q=0;q<nu;q++){ double a=cabs(vn[q]); hn+=a*a; } hn=sqrt(hn);
            H[(m+1)*AC_M+m]=hn;
            if(hn>0.) for(size_t q=0;q<nu;q++) vn[q]/=hn;
            for(int i=0;i<m;i++){                            /* the earlier Givens rotations */
                dcx a=H[i*AC_M+m], c=H[(i+1)*AC_M+m];
                H[i*AC_M+m]=conj(cg[i])*a+conj(sg[i])*c;
                H[(i+1)*AC_M+m]=-sg[i]*a+cg[i]*c;
            }
            dcx a=H[m*AC_M+m], c=H[(m+1)*AC_M+m]; double den=sqrt(creal(a*conj(a))+creal(c*conj(c)));
            if(den==0.){ cg[m]=1.; sg[m]=0.; }
            else { cg[m]=a/den; sg[m]=c/den; }
            H[m*AC_M+m]=conj(cg[m])*a+conj(sg[m])*c; H[(m+1)*AC_M+m]=0.;
            g[m+1]=-sg[m]*g[m]; g[m]=conj(cg[m])*g[m];
            if(d->verbose>3 && m%10==9) fprintf(stderr,"      inner %d: %.3e\n",m+1,cabs(g[m+1])/bn);
            if(cabs(g[m+1])/bn<=0.1*tol){ m++; tot++; break; }
        }
        /* x += Z y, H y = g (upper triangular m x m) */
        dcx yv[AC_M];
        for(int i=m-1;i>=0;i--){
            dcx s=g[i]; for(int c2=i+1;c2<m;c2++) s-=H[i*AC_M+c2]*yv[c2];
            yv[i]= H[i*AC_M+i]!=0. ? s/H[i*AC_M+i] : 0.;
        }
        for(int i=0;i<m;i++){ const dcx *zi=Z+(size_t)i*nu; for(size_t q=0;q<nu;q++) x[q]+=yv[i]*zi[q]*cs[q]; }
    }
out:
    free(V); free(Z); free(r); free(t); free(wr); free(wi);
    return its;
}
/* Small-signal admittance matrix at the present steady state.
   np ports (pm[j]: contact bit mask of port j; every contact should belong
   to one, else it is held at its DC voltage - an AC short to ground), nf
   frequencies f[] (Hz, >= 0; 0 gives the DC conductance).  Y (out, 2 np np
   nf doubles): for frequency q, Y[q][j][i] = dI_j/dV_i (A/V, the total
   current into the device at port j for a unit voltage on port i), as
   (re, im) pairs.  info (out, nf doubles, may be NULL): the GMRES
   iterations of each frequency (the most over the ports; AC_M = 40 when
   the residual stalled above the target but within the acceptable, -1
   not converged).  Returns 1, 0 when the device has no Newton path (an
   unstructured mesh, or too large for a direct solver) or no solution,
   -1 when a frequency did not converge (its Y is still filled). */
static int AC_TRAPDYN = 1;   /* (api3_ac_set 0) the trap occupancy follows at its own rate when trap dynamics are on */
static int AC_LAG = 1;       /* (api3_ac_set 1) the lagged terms in the small-signal model */
/* the complex factors' memory limit: 3/4 of the physical memory, else 8 GB */
static double ac_maxbytes(void){
    static double m=0.;
    if(m==0.){
        m=8e9;
#if defined(_SC_PHYS_PAGES) && defined(_SC_PAGE_SIZE)
        long pg=sysconf(_SC_PHYS_PAGES), ps=sysconf(_SC_PAGE_SIZE);
        if(pg>0 && ps>0) m=0.75*(double)pg*(double)ps;
#endif
    }
    return m;
}
/* the state, ports and settings an AC setup is for (FNV-1a) */
static unsigned long long ac_sig(const Dev *d, int np, const int *pmask){
    const size_t N=NN(d); const int nc=d->n_cons;
    unsigned long long h=1469598103934665603ULL;
    #define AC_H(p,n) do{ const unsigned char *b_=(const unsigned char*)(p); for(size_t z_=0;z_<(size_t)(n);z_++){ h^=b_[z_]; h*=1099511628211ULL; } }while(0)
    int st[8]={np,(int)N,(int)d->models,AC_LAG,AC_TRAPDYN,AC_LMAT,AC_LR,AC_CX};
    AC_H(st,sizeof(st)); AC_H(pmask,np*sizeof(int)); AC_H(&AC_LAGE,sizeof(double));
    for(int c=0;c<nc;c++) AC_H(&d->cons[c].Vprev,sizeof(double));
    AC_H(d->phi,N*sizeof(double)); AC_H(d->phi_n,N*sizeof(double)); AC_H(d->phi_p,N*sizeof(double));
    AC_H(d->n,N*sizeof(double)); AC_H(d->p,N*sizeof(double));
    #undef AC_H
    return h;
}
int api3_ac(int np, const int *pmask, int nf, const double *f, double *Y, double *info){
    { const char *e=env_get("SEMISIM_AC_CX"); if(e) AC_CX=atoi(e)!=0; e=env_get("SEMISIM_AC_LAGB"); if(e) AC_LAGB=atoi(e); e=env_get("SEMISIM_AC_STALL"); if(e) AC_STALL=atof(e); e=env_get("SEMISIM_AC_LAGE"); if(e) AC_LAGE=atof(e); e=env_get("SEMISIM_AC_LMAT"); if(e) AC_LMAT=atoi(e); e=env_get("SEMISIM_AC_LR"); if(e) AC_LR=atoi(e); }
    Dev *d=&gdev;
    if(np<1 || np>NPM || nf<1) return 0;
    if(!d->allocated || !d->have_solution || d->tr_on || d->unstr) return 0;
    if(!prepare(d)) return 0;
    if(!nw_avail(d)) return 0;
    if(!nw_ports_alloc(np)) return 0;
    const int nc=d->n_cons; const int Nx=d->Nx, Ny=d->Ny, Nz=d->Nz; size_t N=NN(d), nu=3*N;
    /* the setup (the Jacobians, the lagged terms' matrix, the charges'
       derivatives) is kept for the next call at the same state, ports and
       settings: a frequency sweep in chunks sets up once */
    const double t_ac0=wtime();
    unsigned long long sig=ac_sig(d,np,pmask);
    const int cached = g_ac.J0 && g_ac.N==N && g_ac.np==np && g_ac.sig==sig && !env_get("SEMISIM_AC_NOCACHE");
    double *Va=g_ac.Va; const unsigned *pm=g_ac.pm;
    dcx *bb=(dcx*)malloc(nu*sizeof(dcx));
    if(!bb) return 0;
    if(cached){
        for(int c=0;c<nc;c++) d->cons[c].V=Va[c];
        g_nw.dc=1; g_iij_dc=0; g_nw.dmu_on=0;
        /* (the setup's preamble again: prepare() and mob_display changed what the lagged terms start from) */
        double nm=0.;
        for(size_t k=0;k<N;k++) if(d->kind[k]==K_SEMI){ double D=fabs(d->Nd[k]-d->Na[k]); if(D>nm) nm=D; }
        d->tr_Sfl=1e-6*nm+1e6;
        mob0_init(d); upd_mob(d);
        ac_restore(d); ac_lagged(d,Va); nw_qf(d);
        if(d->verbose>1) fprintf(stderr,"semisim: AC: the setup of the last call (same state)\n");
    } else {
        ac_free();
        for(int j=0;j<np;j++){ g_ac.pm[j]=(unsigned)pmask[j]; if(nc<32) g_ac.pm[j]&=(1u<<nc)-1u; }
        g_ac.J0=(double*)malloc(63*N*sizeof(double)); g_ac.Mv=(double*)calloc(nu,sizeof(double));
        g_ac.qv=(double*)calloc((size_t)np*nu,sizeof(double)); g_ac.xs=(dcx*)calloc((size_t)np*nu,sizeof(dcx));
        g_ac.bl=(double*)calloc((size_t)np*nu,sizeof(double));
        g_ac.s5=(double*)malloc(5*N*sizeof(double)); g_ac.Jl=(double*)malloc(63*N*sizeof(double));
        g_ac.Fl=(double*)malloc(nu*sizeof(double)); g_ac.Fp=(double*)malloc(nu*sizeof(double));
        g_ac.bv=(double*)malloc((size_t)np*nu*sizeof(double)); g_ac.cv=(double*)malloc((size_t)np*nu*sizeof(double));
        if(!g_ac.J0||!g_ac.Mv||!g_ac.qv||!g_ac.xs||!g_ac.bl||!g_ac.s5||!g_ac.Jl||!g_ac.Fl||!g_ac.Fp||!g_ac.bv||!g_ac.cv){ free(bb); ac_free(); return 0; }
        g_ac.np=np; g_ac.N=N; g_ac.nu=nu;
        double nm=0.;
        for(int c=0;c<nc;c++){ Va[c]=d->cons[c].Vprev; d->cons[c].V=Va[c]; }
        for(size_t k=0;k<N;k++) if(d->kind[k]==K_SEMI){ double D=fabs(d->Nd[k]-d->Na[k]); if(D>nm) nm=D; }
        d->tr_Sfl=1e-6*nm+1e6;
        mob0_init(d); upd_mob(d);
        if(g_nw.kind!=1 && g_nw.zinv==1) nw_zsym(d);
        rebuild_np(d);
        /* the analytic steady-state Jacobian (lagged terms at their values) */
        g_nw.dc=1; g_iij_dc=0; g_nw.dmu_on=0;
        ac_lagged(d,Va);
        nw_qf(d); ac_save(d);
        nw_assemble_p(d,Va,np,pm,g_ac.Gd);
        memcpy(g_ac.J0,g_nw.J,63*N*sizeof(double));
        /* the lagged terms: any at all?  (a test direction: psi moved by a
           pattern, the lagged quantities compared bit for bit) */
        if(AC_LAG){
            double *v=(double*)calloc(nu,sizeof(double)), Io[NPM];
            if(v){
                for(size_t k=0;k<N;k++) if(!is_dir(d,k)) v[3*k]=1e-3*(double)((int)(k%7)-3);
                for(size_t k=0;k<N;k++){ if(d->kind[k]==K_SEMI && !car_fix(d,k)){ v[3*k+1]=1e-3*d->n[k]; v[3*k+2]=-1e-3*d->p[k]; } }
                double *o=(double*)calloc(nu,sizeof(double)), m=0., s=0., ma=0.;
                if(o){ ac_lag(d,v,o,Io); for(size_t q=0;q<nu;q++) m=fmax(m,fabs(o[q])/g_nw.rs[q]); free(o); }
                for(int j=0;j<np;j++) s=fmax(s,fabs(Io[j]));
                /* against the analytic part J v (rows / their largest entry):
                   a lagged part at round-off is none */
                for(size_t k=0;k<N;k++){
                    int i,j,l; unidx(d,k,&i,&j,&l);
                    for(int r=0;r<3;r++){
                        double a=0.;
                        for(int t=0;t<7;t++){
                            size_t kb=k; double h,ar;
                            if(t && !nbr(d,i,j,l,t-1,&kb,&h,&ar)) continue;
                            for(int c=0;c<3;c++) a+=g_ac.J0[63*k+9*t+3*r+c]*v[3*kb+c];
                        }
                        ma=fmax(ma,fabs(a)/g_nw.rs[3*k+r]);
                    }
                }
                g_ac.lag = m>1e-9*ma || s>0.;
                if(d->verbose) fprintf(stderr,"semisim: AC: lagged terms %s (test: rows %.2e of %.2e, currents %.2e)\n",g_ac.lag?"in":"none",m,ma,s);
                free(v);
            }
            if(g_ac.lag && g_nw.dmu){                   /* the preconditioner: velocity saturation's analytic derivatives */
                g_ac.JP=(double*)malloc(63*N*sizeof(double));
                if(g_ac.JP){
                    double Gt[NPM*NPM], *F=g_nw.F;
                    g_nw.F=g_ac.Fl; g_nw.dmu_on=1;
                    nw_qf(d); memset(g_nw.dmu,0,12*N*sizeof(double)); g_dmu=g_nw.dmu; upd_mob(d); g_dmu=NULL;
                    nw_assemble_p(d,Va,np,pm,Gt);
                    g_nw.dmu_on=0; g_nw.F=F;
                    memcpy(g_ac.JP,g_nw.J,63*N*sizeof(double));
                    ac_lagged(d,Va); ac_restore(d);
                    nw_assemble_p(d,Va,np,pm,Gt);              /* (bv, cv of the analytic J again) */
                }
            }
            if(g_ac.lag){                               /* the lagged parts of b_i and G */
                double dV[NPM], Ip[NPM], Im[NPM], e=1e-5*0.02585;
                for(int i=0;i<np;i++){
                    for(int j=0;j<np;j++) dV[j] = j==i ? 1. : 0.;
                    ac_lag_eval(d,NULL,dV,e,g_ac.Fl,Ip);
                    ac_lag_eval(d,NULL,dV,-e,g_ac.Fp,Im);
                    double *bl=g_ac.bl+(size_t)i*nu;
                    for(size_t q=0;q<nu;q++) bl[q]=(g_ac.Fl[q]-g_ac.Fp[q])/(2.*e);
                    for(int j=0;j<np;j++) g_ac.Gl[j*np+i]=(Ip[j]-Im[j])/(2.*e);
                }
                if(AC_LMAT && !ac_lag_matrix(d) && d->verbose) fprintf(stderr,"semisim: AC: the lagged terms' matrix does not fit: differenced along each direction\n");
            }
            ac_lagged(d,Va); ac_restore(d);
        }
        /* storage: the free semiconductor nodes that are no contact nodes */
        for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++) for(int i=0;i<Nx;i++){
            size_t k=IDX(i,j,l,Nx,Ny);
            if(d->kind[k]!=K_SEMI || car_fix(d,k) || d->con_mask[k]) continue;
            double v=volume(d,i,j,l); g_ac.Mv[3*k+1]=v; g_ac.Mv[3*k+2]=v;
        }
        /* trap dynamics: the complex blocks of the nodes with trap entries */
        const int tdyn = AC_TRAPDYN && (d->models&2048) && d->tr_rp && d->tr_rp[N]>0;
        if(tdyn){
            int nt=0; g_ac.tdk=(int*)malloc(N*sizeof(int));
            if(g_ac.tdk){
                for(size_t k=0;k<N;k++){ g_ac.tdk[k]=-1;
                    if(d->kind[k]==K_SEMI && !car_fix(d,k) && !d->con_mask[k] && d->tr_rp[k]<d->tr_rp[k+1]) g_ac.tdk[k]=nt++; }
                g_ac.tdb=(double*)calloc((size_t)(nt>0?nt:1)*36,sizeof(double));
                if(!g_ac.tdb){ free(g_ac.tdk); g_ac.tdk=NULL; }
            }
        }
        /* the electrode charges' derivatives (contact_charges, port by port) */
        for(int j=0;j<np*np;j++) g_ac.Gq[j]=0.;
        {
            signed char pc[NC_MAX+1]; pc[0]=-1;
            for(int c=0;c<NC_MAX;c++){ pc[c+1]=-1; for(int j=0;j<np;j++) if((pm[j]>>c)&1u){ pc[c+1]=(signed char)j; break; } }
            for(size_t k=0;k<N;k++){
                int c=d->con_mask[k], jk=pc[c]; if(!c || jk<0) continue;
                int i,j,l; unidx(d,k,&i,&j,&l); double ek=d->eps[k], *qv=g_ac.qv+(size_t)jk*nu;
                for(int dir=0;dir<6;dir++){
                    size_t kb; double h,ar;
                    if(!nbr(d,i,j,l,dir,&kb,&h,&ar) || d->con_mask[kb]==c) continue;
                    double eb=d->eps[kb], cf=(2.*ek*eb/(ek+eb))*ar/h;     /* Q += cf (psi_k - psi_b) */
                    int bj=pc[d->con_mask[kb]];
                    if(!is_dir(d,kb)) qv[3*kb]-=cf;
                    if(bj!=jk){ g_ac.Gq[jk*np+jk]+=cf; if(bj>=0) g_ac.Gq[jk*np+bj]-=cf; }
                }
            }
            for(int r=0;r<d->n_rob;r++){                  /* face gates: Q -= A C_ox (psi_k - V_G') */
                size_t k=d->rob_k[r]; int c=d->rob_c[r], jk=pc[c+1]; if(jk<0) continue;
                const Con *cn=&d->cons[c]; double Cox=EPS_OX/(cn->tox>0.?cn->tox:10e-9), A=d->rob_A[r];
                g_ac.qv[(size_t)jk*nu+3*k]-=A*Cox; g_ac.Gq[jk*np+jk]+=A*Cox;
            }
        }
        for(int i=0;i<np;i++){ memcpy(g_ac.bv+(size_t)i*nu,nw_bvp(i),nu*sizeof(double)); memcpy(g_ac.cv+(size_t)i*nu,nw_cvp(i),nu*sizeof(double)); }
        g_ac.sig=0;                                  /* (set at the end, on the state the setup leaves) */
    }
    static double actol=0.; if(actol==0.){ const char *e=env_get("SEMISIM_AC_TOL"); actol = e ? atof(e) : 1e-13; }
    /* (the port currents are differences of the fluxes next to the
       contacts: their small-signal part needs the state to ~1e-13; a
       residual that stalls short of it is accepted up to 1e-10.  With the
       lagged terms' central differences the floor is ~1e-11: 1e-10, accepted
       up to 1e-8) */
    const double acc = g_ac.lag ? 1e-7 : 1e-10, tolq = g_ac.lag ? fmax(actol,1e-8) : actol;
    int ret=1;
    if(d->verbose>1) fprintf(stderr,"semisim: AC setup %.2f s\n",wtime()-t_ac0);
    for(int q=0;q<nf;q++){
        double w=2.*M_PI*fmax(f[q],0.);
        /* the trap blocks at w */
        if(g_ac.tdk){
            for(size_t k=0;k<N;k++){
                int s=g_ac.tdk[k]; if(s<0) continue;
                dcx bw[9], b0[9]; ac_trap_blk(d,k,w,bw); ac_trap_blk(d,k,0.,b0);
                double vol=g_ac.Mv[3*k+1], *tb=g_ac.tdb+36*(size_t)s;
                for(int e=0;e<18;e++){ tb[e]=0.; tb[18+e]=0.; }
                for(int c=1;c<3;c++){                       /* Poisson: -vol q d rho; continuity: vol dU */
                    dcx e0=-vol*Q*bw[c], e00=-vol*Q*b0[c];
                    tb[2*c]=creal(e0); tb[2*c+1]=cimag(e0); tb[18+2*c]=creal(e00); tb[18+2*c+1]=cimag(e00);
                    for(int r=1;r<3;r++){
                        int e=3*r+c; dcx a=vol*bw[e], a0=vol*b0[e];
                        tb[2*e]=creal(a); tb[2*e+1]=cimag(a); tb[18+2*e]=creal(a0); tb[18+2*e+1]=cimag(a0);
                    }
                }
            }
        }
        /* the preconditioner: the last factors when they are of a nearby
           frequency and still give a fast solve, else new ones */
        int itmax=0;
        for(int att=0;att<2;att++){
            const int reuse = att==0 && g_ac.cx && w>0. && g_ac.cxw>0. && fabs(log(w/g_ac.cxw))<log(AC_REW);
            if(!reuse){
                /* J + w M (+ the trap blocks' real part at w): the scales, and the real factors when no complex ones */
                memcpy(g_nw.J,g_ac.JP?g_ac.JP:g_ac.J0,63*N*sizeof(double));
                for(size_t k=0;k<N;k++){ g_nw.J[63*k+3*1+1]+=w*g_ac.Mv[3*k+1]; g_nw.J[63*k+3*2+2]+=w*g_ac.Mv[3*k+2]; }
                if(g_ac.tdk) for(size_t k=0;k<N;k++){
                    int s2=g_ac.tdk[k]; if(s2<0) continue;
                    const double *tb=g_ac.tdb+36*(size_t)s2;
                    for(int e=0;e<9;e++) g_nw.J[63*k+e]+=tb[2*e]-tb[18+2*e];
                }
                nw_scales(d);
            /* above a few kHz the real J + w M stops being close to J + jw M near
               threshold and at high frequency: factor the complex matrix itself
               (as its real 6 x 6 block form) when the mesh allows */
            g_ac.cx=0;
            if(AC_CX && w>0. && d->Nx>0){
                if(!g_ac.J6){
                    g_ac.J6=(double*)malloc(252*N*sizeof(double)); g_ac.rs6=(double*)malloc(6*N*sizeof(double)); g_ac.cs6=(double*)malloc(6*N*sizeof(double));
                    g_ac.rs3=(double*)malloc(nu*sizeof(double)); g_ac.cs3=(double*)malloc(nu*sizeof(double));
                }
                /* (the whole mesh also for a z-invariant device: its end layers'
                   hole rows near depletion are not quite the middle layer's, and a
                   one-layer preconditioner left GMRES stalled on them) */
                if(g_ac.J6 && g_ac.rs6 && g_ac.cs6 && g_ac.rs3 && g_ac.cs3 && sp_analyse_b(&g_sp6,d->Nx,d->Ny,d->Nz,6) && g_sp6.words*sizeof(double)<ac_maxbytes()){
                    const double *A = g_ac.JP && !g_ac.L ? g_ac.JP : g_ac.J0;
                    memset(g_ac.J6,0,252*N*sizeof(double));
                    for(size_t k=0;k<N;k++){
                        for(int r=0;r<3;r++){ g_ac.rs6[6*k+r]=g_ac.rs6[6*k+3+r]=g_nw.rs[3*k+r]; g_ac.cs6[6*k+r]=g_ac.cs6[6*k+3+r]=g_nw.cs[3*k+r]; }
                        for(int t=0;t<7;t++){
                            double *D=g_ac.J6+252*k+36*t; const double *a=A+63*k+9*t;
                            for(int r=0;r<3;r++) for(int c=0;c<3;c++){ D[6*r+c]+=a[3*r+c]; D[6*(r+3)+c+3]+=a[3*r+c]; }
                        }
                        if(g_ac.L){                         /* the lagged terms' nearest-neighbour part */
                            const int *R=g_ac.Lr, a0=2*R[0]+1, a1=2*R[1]+1;
                            const int of[7][3]={{0,0,0},{-1,0,0},{1,0,0},{0,-1,0},{0,1,0},{0,0,-1},{0,0,1}};
                            for(int t=0;t<7;t++){
                                if(abs(of[t][0])>R[0] || abs(of[t][1])>R[1] || abs(of[t][2])>R[2]) continue;
                                const double *Lk=g_ac.L+((size_t)k*g_ac.Lw+((of[t][2]+R[2])*a1+(of[t][1]+R[1]))*a0+(of[t][0]+R[0]))*9;
                                double *D=g_ac.J6+252*k+36*t;
                                for(int r=0;r<3;r++) for(int c=0;c<3;c++){ D[6*r+c]+=Lk[3*r+c]; D[6*(r+3)+c+3]+=Lk[3*r+c]; }
                            }
                        }
                        double *D=g_ac.J6+252*k;
                        for(int r=1;r<3;r++){ double b=w*g_ac.Mv[3*k+r]; D[6*(r+3)+r]+=b; D[6*r+r+3]-=b; }
                        if(g_ac.tdk && g_ac.tdk[k]>=0){
                            const double *tb=g_ac.tdb+36*(size_t)g_ac.tdk[k];
                            for(int r=0;r<3;r++) for(int c=0;c<3;c++){
                                int e=3*r+c; double re=tb[2*e]-tb[18+2*e], im=tb[2*e+1]-tb[18+2*e+1];
                                D[6*r+c]+=re; D[6*(r+3)+c+3]+=re; D[6*(r+3)+c]+=im; D[6*r+c+3]-=im;
                            }
                        }
                    }
                    { const char *e=env_get("SEMISIM_AC_TINY"); g_sp6.tiny = e ? atof(e) : 1e-30; }
                    if(sp_factor(&g_sp6,g_ac.J6,g_ac.cs6,g_ac.rs6)){
                        g_ac.cx=1; g_ac.cxw=w;
                        memcpy(g_ac.rs3,g_nw.rs,nu*sizeof(double)); memcpy(g_ac.cs3,g_nw.cs,nu*sizeof(double));
                    }
                    else if(d->verbose) fprintf(stderr,"semisim: AC: complex factorisation failed at %.3g Hz, using the real preconditioner\n",f[q]);
                }
            }
                if(!g_ac.cx && !nw_factor(d,np)){ ret=0; break; }
            }
            if(d->verbose>1) fprintf(stderr,"  AC %.4g Hz: %s, %.2f s\n",f[q],reuse?"the last factors":g_ac.cx?"complex factors":"real factors",wtime()-t_ac0);
            itmax=0;
            for(int i=0;i<np;i++){
                const double *bv=g_ac.bv+(size_t)i*nu, *bl=g_ac.bl+(size_t)i*nu;
                for(size_t u=0;u<nu;u++) bb[u]=-(bv[u]+bl[u]);
                dcx *x=g_ac.xs+(size_t)i*nu, li[NPM]; double rr=0.;
                int its=ac_gmres(d,w,bb,x,tolq,400,&rr);
                if(its<0 && rr<=acc) its=AC_M;
                if(its<0){ itmax=-1; if(reuse) break; ret=-1; if(d->verbose) fprintf(stderr,"semisim: AC: GMRES at %.3g Hz, port %d: residual %.2e\n",f[q],i,rr); }
                else if(itmax>=0 && its>itmax) itmax=its;
                if(reuse && its>AC_REIT) break;                 /* (the older factors are too far off: new ones) */
                if(d->verbose>1) fprintf(stderr,"  AC %.4g Hz port %d: %d GMRES iterations, residual %.2e\n",f[q],i,its,rr);
                for(int j=0;j<np;j++) li[j]=0.;
                double t_li=wtime();
                if(g_ac.lag){ dcx *t=(dcx*)malloc(nu*sizeof(dcx)); if(t){ ac_matvec(d,w,x,t,li); free(t); } }
                if(d->verbose>2) fprintf(stderr,"    lagged currents %.2f s\n",wtime()-t_li);
                for(int j=0;j<np;j++){
                    const double *cv=g_ac.cv+(size_t)j*nu, *qv=g_ac.qv+(size_t)j*nu; dcx ic=0., qc=0.;
                    for(size_t u=0;u<nu;u++){ if(cv[u]!=0.) ic+=cv[u]*x[u]; if(qv[u]!=0.) qc+=qv[u]*x[u]; }
                    dcx y=ic+li[j]+g_ac.Gd[j*np+i]+g_ac.Gl[j*np+i]+CI*w*(qc+g_ac.Gq[j*np+i]);
                    if(d->verbose>2) fprintf(stderr,"    Y[%d][%d]: ic %.4e%+.4ej li %.4e%+.4ej Gd %.4e Gl %.4e qc %.4e%+.4ej Gq %.4e\n",j,i,creal(ic),cimag(ic),creal(li[j]),cimag(li[j]),g_ac.Gd[j*np+i],g_ac.Gl[j*np+i],creal(qc),cimag(qc),g_ac.Gq[j*np+i]);
                    size_t o=2*((size_t)q*np*np+(size_t)j*np+i);
                    Y[o]=creal(y); Y[o+1]=cimag(y);
                }
            }
            if(!reuse || (itmax>=0 && itmax<=AC_REIT)) break;
        }
        if(ret==0) break;
        if(info) info[q]=itmax;
        g_ac.fl=f[q];
    }
    g_ac.ok = ret!=0; g_ac.nf=nf;
    free(bb);
    ac_restore(d); ac_lagged(d,Va);
    if(!cached) g_ac.sig=ac_sig(d,np,pmask);
    g_nw.dc=0; g_iij_dc=0;
    upd_J(d); mob_display(d);
    return ret;
}
/* the last frequency's small-signal state for a unit voltage on port i:
   which 0 d psi (V/V), 1 dn, 2 dp (m^-3 / V); part 0 real, 1 imaginary,
   2 magnitude, 3 phase (deg).  out: N doubles.  Returns 1, 0 when none. */
int api3_ac_field(int port, int which, int part, double *out){
    Dev *d=&gdev;
    if(!g_ac.ok || port<0 || port>=g_ac.np || which<0 || which>2 || !d->allocated || NN(d)!=g_ac.N) return 0;
    const dcx *x=g_ac.xs+(size_t)port*g_ac.nu;
    for(size_t k=0;k<g_ac.N;k++){
        dcx v=x[3*k+which];
        out[k] = part==0 ? creal(v) : part==1 ? cimag(v) : part==2 ? cabs(v) : carg(v)*180./M_PI;
    }
    return 1;
}
/* settings: what 0 = trap dynamics in AC on/off, 1 = the lagged terms
   on/off (off: the analytic Jacobian alone, as before).  Returns the old value. */
double api3_ac_set(int what, double v){
    double o=0.;
    if(what==0){ o=AC_TRAPDYN; AC_TRAPDYN = v!=0.; }
    else if(what==1){ o=AC_LAG; AC_LAG = v!=0.; }
    return o;
}
/* Fermi-Dirac integral F_1/2(eta) (normalised: -> exp(eta)) and its
   derivative F_-1/2 into out[0..1]; out[2] = the inverse of out[0]
   (eta back); returns ln gamma = ln F - eta (validation) */
double api3_fd_eval(double eta, double *out){
    fd_init();
    double D, F=fd_F12(eta,&D);
    if(out){ out[0]=F; out[1]=D; out[2]=fd_inv(F); }
    return log(F)-eta;
}
/* the exact avalanche derivatives in the Newton Jacobian (0 lagged, 1 in DC
   circuit solves, 2 always); returns the old setting */
int api3_nw_iij(int mode){ int o=NW_IIJ; if(mode>=0 && mode<=2) NW_IIJ=mode; return o; }
/* the occupancy of every trap entry at the present state into fo: a
   transient's start (start = 1) the steady state, else the BDF value of the
   level just solved */
static void trap_fill(const Dev *d, int start, double *fo){
    const size_t N=NN(d);
    for(size_t k=0;k<N;k++){
        int q0=d->tr_rp[k], q1=d->tr_rp[k+1]; if(q0>=q1) continue;
        const double n=d->n[k], p=d->p[k];
        for(int q=q0;q<q1;q++){
            double cn,cp,en,ep,a,b; trap_coef(d,k,q,&cn,&cp,&en,&ep);
            fo[q] = (start || !(d->tr_dt>0.)) ? (cn*n+ep)/(cn*n+en+cp*p+ep+1e-300)
                                             : trap_f_new(d,q,cn,cp,en,ep,n,p,&a,&b);
        }
    }
}
/* keep the occupancy of the newest level as level 0 (the older ones move
   down, as tr_push moves the carriers); a start fills every level */
static void trap_push(Dev *d, int start){
    if(!d->trf[0] || d->trf_n<=0 || !d->tr_rp) return;
    trap_fill(d,start,d->trf[3]);
    double *o=d->trf[2]; d->trf[2]=d->trf[1]; d->trf[1]=d->trf[0]; d->trf[0]=d->trf[3]; d->trf[3]=o;
    if(start) for(int a=1;a<3;a++) memcpy(d->trf[a],d->trf[0],(size_t)d->trf_n*sizeof(double));
}
int api3_tr_begin(void){
    Dev *d=&gdev;
    if(!d->allocated || !d->have_solution) return 0;
    size_t N=NN(d);
    for(int a=0;a<3;a++) for(int b=0;b<5;b++) if(!d->tr_x[a][b]){
        d->tr_x[a][b]=(double*)calloc(N,sizeof(double));
        if(!d->tr_x[a][b]){ tr_free(d); return 0; }
    }
    d->tr_on=0; d->tr_nh=0; d->e_n=0;
    /* the solver's node mobilities: the display pass at the end of the DC
       solve (mob_display) replaced them by the mean of the edge values - a
       smoothing that would make the transient's steady state differ from
       the DC one (by ~1 % on a coarse mesh across a junction) */
    mob0_init(d); upd_mob(d);
    double nm=0.;
    for(size_t k=0;k<N;k++) if(d->kind[k]==K_SEMI){ double D=fabs(d->Nd[k]-d->Na[k]); if(D>nm) nm=D; }
    d->tr_Sfl=1e-6*nm+1e6;
    for(int c=0;c<d->n_cons;c++) d->cons[c].V=d->cons[c].Vprev;   /* the voltages of the present state */
    d->tr_Vo[0]=d->tr_Vo[1]=d->tr_Vo[2]=d->tr_Vo_new=0.;           /* a load capacitor starts discharged */
    /* trap dynamics: the occupancy history, from the steady state of the start */
    for(int a=0;a<4;a++){ free(d->trf[a]); d->trf[a]=NULL; } d->trf_n=0;
    if(d->tr_rp && d->tr_rp[N]>0){
        int ne=d->tr_rp[N]; int okf=1;
        for(int a=0;a<4;a++){ d->trf[a]=(double*)calloc((size_t)ne,sizeof(double)); if(!d->trf[a]) okf=0; }
        if(okf){ d->trf_n=ne; d->tr_dt=0.; trap_push(d,1); }
        else { for(int a=0;a<4;a++){ free(d->trf[a]); d->trf[a]=NULL; } }
    }
    tr_push(d,0.);
    return 1;
}
/* An input corner: the next steps start again from the newest level alone
   (BDF1, no extrapolation across the corner). */
void api3_tr_restart(void){ Dev *d=&gdev; if(d->tr_nh>1) d->tr_nh=1; }
/* Solve the level t_0 + dt.  order: 2 = BDF2 when three levels are held,
   else BDF1.  guess: 0 = start from the extrapolation of the held levels,
   1 = from the present state (the previous solve of this level, at other
   voltages).  vscale (V): the potential scale of the error norm.  drv: bit
   mask of the contacts of a driven terminal (0: none) and mode (see
   api3_tr_step2): held at a voltage, or in a circuit whose equation is
   solved with the device (Newton path only); every other contact stays at
   its present voltage (api3_set_contact_V).  out (8): [0] LTE of n and p (rms over the volume,
   relative to the local charge scale n + p + |N_D - N_A|), [1] LTE of psi
   (rms, relative to vscale), [2] the largest of the three at any node (-1:
   no estimate - fewer levels held than the extrapolation needs), [3]
   iterations, [4] the order used, [5] residual, [6] 1 = Newton, 0 = Gummel,
   [7] the driven terminal's voltage.  Returns 1 when converged (the currents
   - api3_get_contact_I - are then the total terminal currents), 0 when not,
   -1 when a circuit is asked for on the Gummel path (solve it outside).  The
   level is kept only by api3_tr_accept. */
/* the ports of a circuit with several (api3_tr_ports; tr_solve mode 4) */
static struct { int np; unsigned pm[NPM]; double G[NPM*NPM], S[NPM]; } g_tp;
static int tr_solve(double dt, int order, int guess, double vscale, unsigned drv, int mode,
                    double p1, double p2, double p3, double *out){
    Dev *d=&gdev;
    if(mode==4){ drv=0u; for(int j=0;j<g_tp.np;j++) drv|=g_tp.pm[j]; if(!g_tp.np) mode=0; }
    if(out) for(int q=0;q<8;q++) out[q]=0.;
    if(!d->allocated || d->tr_nh<1 || !d->tr_x[0][0] || !(dt>0.)) return 0;
    size_t N=NN(d); int nc=d->n_cons, nh=d->tr_nh;
    if(nc<32) drv&=(1u<<nc)-1u;
    if(!drv) mode=0;
    int ord = (order>=2 && nh>=3) ? 2 : 1;
    double a0,a1,a2, t1=d->tr_t[0]+dt;
    if(ord==1){ a0=1.; a1=-1.; a2=0.; }
    else { double w=dt/d->tr_h[0]; a0=(1.+2.*w)/(1.+w); a1=-(1.+w); a2=w*w/(1.+w); }
    /* the driven terminal: mode 1 held at Veff = p1; 2 series R = p1, L = p2
       to a source p3 (G V + I = S, the inductor by the same BDF formula),
       with the load (api3_tr_load) in series: C, Rp across it - its voltage
       Vo = Zl I + Vh by the same formula; 3 current source p1 (A into the
       device) */
    double Veff=0., Gc=0., Sc=0., Zl=0., Vh=0.; int circ=0;
    d->tr_Vo_new=0.;
    if(mode==2){
        double R=fmax(p1,0.), Lh=fmax(p2,0.);
        if(d->tr_Cl>0.){
            double y=d->tr_Cl*a0/dt+(d->tr_Rl>0.?1./d->tr_Rl:0.);
            Zl=1./y; Vh=-Zl*d->tr_Cl*(a1*d->tr_Vo[0]+(a2!=0.?a2*d->tr_Vo[1]:0.))/dt;
        }
        double Rt=R+Lh*a0/dt+Zl;
        if(Rt>0.){
            double Ih=0.;
            for(int c=0;c<nc;c++) if((drv>>c)&1u) Ih+=a1*d->tr_I[0][c]+(a2!=0.?a2*d->tr_I[1][c]:0.);
            Gc=1./Rt; Sc=Gc*(p3-Lh*Ih/dt-Vh); circ=1;
        } else { mode=1; p1=p3; }
    } else if(mode==3){ Gc=0.; Sc=p1; circ=1; }
    else if(mode==4) circ=1;
    if(mode==1) Veff=p1;
    int newton=nw_avail(d);
    if(circ && !newton) return -1;
    if(newton && g_nw.kind!=1 && g_nw.zinv==1) nw_zsym(d);   /* (the held levels too) */
    d->tr_dt=dt; d->tr_a[0]=a0; d->tr_a[1]=a1; d->tr_a[2]=a2; d->tr_on=1; d->e_n=0;
    tr_range(d, ord==2 ? 2 : 1);
    double Va[NC_MAX],dV[NC_MAX]; int mv=0;
    for(int c=0;c<nc;c++) Va[c]=d->cons[c].V;
    if(guess==0){
        int m = nh<3 ? nh : 3;
        double w[3]={1.,0.,0.};
        if(m>=2) tr_weights(d,m,t1,w); else m=1;
        double *dst[3]={d->phi,d->phi_n,d->phi_p};
        #pragma omp parallel for schedule(static) if(N>PAR_MIN)
        for(size_t k=0;k<N;k++)
            for(int a=0;a<3;a++){ double s=0.; for(int j=0;j<m;j++) s+=w[j]*d->tr_x[j][a][k]; dst[a][k]=s; }
        memcpy(d->n,d->tr_x[0][3],N*sizeof(double)); memcpy(d->p,d->tr_x[0][4],N*sizeof(double));
        for(int c=0;c<nc;c++){
            double s=0.; for(int j=0;j<m;j++) s+=w[j]*d->tr_V[j][c];
            if((drv>>c)&1u) Va[c] = circ ? s : Veff;          /* the circuit's start: the extrapolated voltage */
            dV[c]=Va[c]-s; if(fabs(dV[c])>1e-15) mv=1;
        }
    } else {
        for(int c=0;c<nc;c++){
            if(((drv>>c)&1u) && !circ) Va[c]=Veff;
            dV[c]=Va[c]-d->cons[c].Vprev; if(fabs(dV[c])>1e-15) mv=1;
        }
    }
    for(int c=0;c<nc;c++) d->cons[c].V=Va[c];
    if(mv) region_shift(d,dV);                 /* the neutral regions follow their contacts */
    set_vrange(d,Va); clamp_qf(d); apply_bc(d,Va); rebuild_np(d);
    int maxg = d->max_gummel>0 ? d->max_gummel : 100, its=0, tot=0, ok=0; double gtol=gummel_tol(d), res=0.;
    if(newton){
        if(mode==4) ok=nw_solve_p(d,Va,g_tp.np,g_tp.pm,g_tp.G,g_tp.S,40,gtol,&its,&res);
        else ok=nw_solve(d,Va,drv,circ,Gc,Sc,40,gtol,&its,&res);
        tot=its;
    } else {
        ok=gummel(d,Va,maxg,gtol,&its,&res); tot=its;
        if(!ok && !g_stop){
            /* fall back: continuation in the terminal voltages from the newest
               held level (the storage terms stay: a homotopy of this step) */
            for(int a=0;a<3;a++) memcpy(a==0?d->phi:(a==1?d->phi_n:d->phi_p),d->tr_x[0][a],N*sizeof(double));
            for(int c=0;c<nc;c++){ d->cons[c].Vprev=d->tr_V[0][c]; d->cons[c].V=Va[c]; }
            set_vrange(d,d->tr_V[0]); apply_bc(d,d->tr_V[0]); rebuild_np(d);
            if(d->verbose) fprintf(stderr,"semisim: transient step dt=%.3e - continuation from the held level\n",dt);
            ok=cont_path(d); tot+=d->conv_iter; d->e_n=0;
            if(ok) res=d->conv_res;
        }
    }
    if(ok) for(int c=0;c<nc;c++) d->cons[c].Vprev=Va[c];
    report_currents(d,ok);
    d->converged=ok; d->conv_iter=tot; d->conv_res=res;
    if(out){
        out[0]=out[1]=out[2]=-1.;
        int mp = ord==1 ? 2 : 3;               /* levels of the extrapolation */
        if(ok && nh>=mp){
            double w[3]; tr_weights(d,mp,t1,w);
            double h0=d->tr_t[0]-d->tr_t[1], K;
            if(ord==1) K=dt/(2.*dt+h0);
            else { double h1=d->tr_t[1]-d->tr_t[2];
                   double Kc=dt*dt*(dt+h0)/(6.*a0), Kp=dt*(dt+h0)*(dt+h0+h1)/6.; K=Kc/(Kc+Kp); }
            double vs = vscale>0. ? vscale : 1., sv=0., sc=0., sp=0., mx=0.;
            for(size_t k=0;k<N;k++){                 /* serial: the same bits on every run */
                if(d->kind[k]!=K_SEMI || d->con_mask[k]) continue;
                double v=nvol(d,k), S=d->n[k]+d->p[k]+fabs(d->Nd[k]-d->Na[k])+d->tr_Sfl;
                double pn=0.,pp=0.,ps=0.;
                for(int j=0;j<mp;j++){ pn+=w[j]*d->tr_x[j][3][k]; pp+=w[j]*d->tr_x[j][4][k]; ps+=w[j]*d->tr_x[j][0][k]; }
                double en=K*(d->n[k]-pn)/S, ep=K*(d->p[k]-pp)/S, es=K*(d->phi[k]-ps)/vs;
                sv+=v; sc+=v*0.5*(en*en+ep*ep); sp+=v*es*es;
                mx=fmax(mx,fmax(fabs(es),fmax(fabs(en),fabs(ep))));
            }
            if(trap_dyn_on(d)){                      /* trap dynamics: the occupancy's own error, relative to
                                                        the smaller of f and 1 - f (floor 0.01), so that an
                                                        emptying or filling level keeps its time constant
                                                        while it decays over many of them */
                double *fn_=d->trf[3]; trap_fill(d,0,fn_);
                for(size_t k=0;k<N;k++){
                    if(d->kind[k]!=K_SEMI || d->con_mask[k] || d->tr_rp[k]>=d->tr_rp[k+1]) continue;
                    double S=d->n[k]+d->p[k]+fabs(d->Nd[k]-d->Na[k])+d->tr_Sfl, ef=0.;
                    for(int q=d->tr_rp[k];q<d->tr_rp[k+1];q++){
                        if(d->tr_N[q]<1e-5*S) continue;   /* (a trap that holds no charge worth noting) */
                        double pf=0.; for(int j=0;j<mp;j++) pf+=w[j]*d->trf[j][q];
                        double sc_=fmax(fmin(fn_[q],1.-fn_[q]),0.01);
                        ef=fmax(ef,fabs(K*(fn_[q]-pf))/sc_);
                    }
                    sc+=nvol(d,k)*ef*ef; mx=fmax(mx,ef);
                }
            }
            if(sv>0.){ out[0]=sqrt(sc/sv); out[1]=sqrt(sp/sv); out[2]=mx; }
        }
        out[3]=tot; out[4]=ord; out[5]=res; out[6]=newton;
        for(int c=0;c<nc;c++) if((drv>>c)&1u){ out[7]=Va[c]; break; }
    }
    if(ok && circ && Zl>0.){                     /* the load's voltage: the circuit's own current, I = S - G V */
        double Vd=0.; for(int c=0;c<nc;c++) if((drv>>c)&1u){ Vd=Va[c]; break; }
        d->tr_Vo_new=Zl*(Sc-Gc*Vd)+Vh;
    }
    return ok;
}
/* The transient load: a capacitor C (F) in series with the driven terminal
   of mode 2, with Rp (ohm, 0 = none) across it - a rectifier's smoothing
   capacitor and its load.  C <= 0: none.  Per simulated cell; it starts
   discharged at api3_tr_begin. */
/* A circuit with np (<= 4) ports - port j: the contacts of mask pm[j],
   moving together - seen by the device as its Norton equivalent at this
   time level: sum_i G[j*np+i] V_i + I_j = S[j] (I_j the port's total
   current into the device, A per simulated cell; G in S, S in A), set
   before every api3_tr_step2(..., mode 4, ...) - the circuit's own elements
   (companion models of its L and C, its sources) are the caller's.
   Newton path only.  Returns np, or -1 (too many ports, overlapping masks). */
int api3_tr_ports(int np, const int *pm, const double *G, const double *S){
    if(np<0 || np>NPM) return -1;
    unsigned all=0u;
    for(int j=0;j<np;j++){ if(((unsigned)pm[j])&all || !pm[j]) return -1; all|=(unsigned)pm[j]; }
    g_tp.np=np;
    for(int j=0;j<np;j++){ g_tp.pm[j]=(unsigned)pm[j]; g_tp.S[j]=S[j]; for(int i=0;i<np;i++) g_tp.G[j*np+i]=G[j*np+i]; }
    return np;
}
void api3_tr_load(double C, double Rp){
    Dev *d=&gdev; d->tr_Cl = C>0. ? C : 0.; d->tr_Rl = Rp>0. ? Rp : 0.;
}
/* the load's voltage at the last solved level (V; 0 without a load) */
double api3_tr_vout(void){ return gdev.tr_Vo_new; }
/* Set the load's voltage at every held level (a jump of the capacitor's
   charge: the stabilized-cycles search extrapolates it; restart the
   integration after it) */
void api3_tr_setvo(double V){
    Dev *d=&gdev; d->tr_Vo[0]=d->tr_Vo[1]=d->tr_Vo[2]=d->tr_Vo_new=V;
}
int api3_tr_step(double dt, int order, int guess, double vscale, double *out){
    return tr_solve(dt,order,guess,vscale,0u,0,0.,0.,0.,out);
}
/* the same with a driven terminal (drv: contact bit mask) - mode 1: held at
   p1 (V); 2: series resistance p1 (ohm) and inductance p2 (H) to a source p3
   (V), all per simulated cell; 3: current source p1 (A, into the device) */
int api3_tr_step2(double dt, int order, int guess, double vscale, int drv, int mode,
                  double p1, double p2, double p3, double *out){
    return tr_solve(dt,order,guess,vscale,(unsigned)drv,mode,p1,p2,p3,out);
}
/* Keep the level just solved, at time t (= t_0 + dt).  Returns the number of
   levels held. */
int api3_tr_accept(double t){
    Dev *d=&gdev; if(!d->allocated || d->tr_nh<1) return 0;
    if(d->models&2048) trap_push(d,0);         /* (the traps' occupancy of the accepted level) */
    tr_push(d,t); return d->tr_nh;
}
/* trap dynamics: the occupancy of trap entry q at the newest level (-1: none) */
double api3_tr_trap_f(int q){
    Dev *d=&gdev; if(!d->trf[0] || q<0 || q>=d->trf_n) return -1.;
    return d->trf[0][q];
}
/* the trap entries of node (i,j,l): the first index (and *n the count; -1: none) */
int api3_trap_entries(int i, int j, int l, int *n){
    Dev *d=&gdev; if(n) *n=0;
    if(!d->allocated || !d->tr_rp || i<0 || j<0 || l<0 || i>=d->Nx || j>=d->Ny || l>=d->Nz) return -1;
    size_t k=IDX(i,j,l,d->Nx,d->Ny);
    if(n) *n=d->tr_rp[k+1]-d->tr_rp[k];
    return d->tr_rp[k];
}
/* Back to the newest held level (after a failed or rejected step). */
int api3_tr_restore(void){
    Dev *d=&gdev; if(!d->allocated || d->tr_nh<1) return 0;
    size_t N=NN(d); int nc=d->n_cons;
    for(int a=0;a<3;a++) memcpy(a==0?d->phi:(a==1?d->phi_n:d->phi_p),d->tr_x[0][a],N*sizeof(double));
    for(int c=0;c<nc;c++) d->cons[c].V=d->cons[c].Vprev=d->tr_V[0][c];
    set_vrange(d,d->tr_V[0]); apply_bc(d,d->tr_V[0]); rebuild_np(d); upd_mob(d);
    return 1;
}
/* End of the transient: the storage terms off; the present state stays (the
   start of any DC solve that follows). */
void api3_tr_end(void){
    Dev *d=&gdev;
    int was=d->tr_on;
    d->tr_on=0; d->tr_nh=0; d->e_n=0; d->tr_Cl=d->tr_Rl=0.;
    if(d->allocated && d->have_solution){
        double Va[NC_MAX]; for(int c=0;c<d->n_cons;c++) Va[c]=d->cons[c].Vprev;
        set_vrange(d,Va);
        if(was){ upd_J(d); mob_display(d); }     /* the display fields of the last state, as after a solve */
    }
    tr_free(d);
}
/* Of the last step: electrode charge Q (C), conduction and displacement
   current (A, into the device) of every contact; returns the levels held. */
int api3_tr_get(double *Qe, double *Ic, double *Id){
    Dev *d=&gdev; int nc=d->n_cons;
    for(int c=0;c<nc;c++){ if(Qe) Qe[c]=d->tr_Qn[c]; if(Ic) Ic[c]=d->tr_Ic[c]; if(Id) Id[c]=d->tr_Id[c]; }
    return d->tr_nh;
}
/* time of the newest held level and the quasi-Fermi range of the held
   levels (the bracket of a circuit's node voltage) */
double api3_tr_info(double *lo, double *hi){
    Dev *d=&gdev;
    if(d->tr_nh>=1 && d->tr_x[0][0]){ tr_range(d,d->tr_nh); if(lo) *lo=d->tr_lo; if(hi) *hi=d->tr_hi; }
    return d->tr_nh>=1 ? d->tr_t[0] : 0.;
}

/* Current density (A/m^2) through the face from node k to its + neighbour
   along axis ax (0 x, 1 y, 2 z) - the finite-volume fluxes themselves,
   which balance exactly at every node (a stream function built from them
   gives equal-current flowlines); carrier 0: total, 1: electrons.  Faces
   that do not exist (the last node of a line, a non-semiconductor end)
   carry 0.  Tensor mesh only: returns 0 on a prism mesh. */
int api3_face_J(int ax, int carrier, double *out){
    Dev *d=&gdev;
    if(!d->allocated || !d->have_solution || !out || ax<0 || ax>2) return 0;
    if(d->unstr) return 0;
    const int Nx=d->Nx,Ny=d->Ny,Nz=d->Nz;
    #pragma omp parallel for collapse(2) schedule(static) if(NN(d)>PAR_MIN)
    for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++) for(int i=0;i<Nx;i++){
        size_t k=IDX(i,j,l,Nx,Ny), kb; double h,ar,Jn,Jp,Sn,Sp;
        out[k]=0.;
        if(d->kind[k]!=K_SEMI || !nbr(d,i,j,l,2*ax+1,&kb,&h,&ar) || d->kind[kb]!=K_SEMI) continue;
        face_flux(d,k,kb,h,ar,&Jn,&Jp,&Sn,&Sp);
        out[k]=(carrier? Jn : Jn+Jp)/ar;
    }
    return 1;
}
/* terminal of every node in the last partition (-1 = none); 1 = done */
int api3_charge_owner(int *out){
    Dev *d=&gdev; size_t N=NN(d);
    if(!g_qown || g_qN!=N || !out) return 0;
    memcpy(out,g_qown,N*sizeof(int)); return 1;
}
/* Largest electric field in the insulators (V/m), e.g. a gate oxide: over
   the edges joining two non-semiconductor nodes of which one at least is an
   insulator, and over the oxide of every face (Robin) gate; pos (m): where. */
double api3_ins_field_max(double *pos){
    Dev *d=&gdev; double best=0.;
    if(pos){ pos[0]=pos[1]=pos[2]=NAN; }
    if(!d->allocated || !d->have_solution) return NAN;
    size_t N=NN(d); int deg=qdeg(d); size_t kbest=(size_t)-1;
    size_t *nb=(size_t*)malloc(deg*sizeof(size_t));
    double *cf=(double*)malloc(deg*sizeof(double)), *hh=(double*)malloc(deg*sizeof(double));
    if(!nb||!cf||!hh){ free(nb); free(cf); free(hh); return NAN; }
    for(size_t k=0;k<N;k++){
        if(d->kind[k]==K_SEMI) continue;
        int m=qnbrs(d,k,nb,cf,hh);
        for(int e=0;e<m;e++){
            size_t b=nb[e];
            if(b<k || d->kind[b]==K_SEMI) continue;
            if(d->kind[k]!=K_INS && d->kind[b]!=K_INS) continue;
            double F=fabs(d->phi[b]-d->phi[k])/hh[e];
            if(F>best){ best=F; kbest = d->kind[k]==K_INS ? k : b; }
        }
    }
    for(int r=0;r<d->n_rob;r++){
        size_t k=d->rob_k[r]; const Con *cn=&d->cons[d->rob_c[r]];
        double tox = cn->tox>0. ? cn->tox : 10e-9;
        double pm = cn->phi_m>0. ? cn->phi_m : d->Cref;
        double F=fabs(d->phi[k]-(cn->V+d->Cref-pm))/tox;
        if(F>best){ best=F; kbest=k; }
    }
    if(pos && kbest!=(size_t)-1){
        if(d->unstr){ pos[0]=d->gpos[3*kbest]; pos[1]=d->gpos[3*kbest+1]; pos[2]=d->gpos[3*kbest+2]; }
        else { int i,j,l; unidx(d,kbest,&i,&j,&l); pos[0]=d->xs[i]; pos[1]=d->ys[j]; pos[2]=d->zs[l]; }
    }
    free(nb); free(cf); free(hh);
    return best;
}
double api3_get_phi(int k){ return node_val(&gdev,0,(size_t)k); }
double api3_get_n(int k)  { return node_val(&gdev,1,(size_t)k); }
double api3_get_p(int k)  { return node_val(&gdev,2,(size_t)k); }
double api3_get_Ec(int k) { return node_val(&gdev,3,(size_t)k); }
double api3_get_Ev(int k) { return node_val(&gdev,4,(size_t)k); }
double api3_get_Efn(int k){ return node_val(&gdev,5,(size_t)k); }
double api3_get_Efp(int k){ return node_val(&gdev,6,(size_t)k); }
double api3_get_Jx(int k) { return node_val(&gdev,7,(size_t)k); }
double api3_get_Jy(int k) { return node_val(&gdev,8,(size_t)k); }
double api3_get_Jz(int k) { return node_val(&gdev,9,(size_t)k); }
double api3_get_mun(int k){ return node_val(&gdev,10,(size_t)k); }
double api3_get_mup(int k){ return node_val(&gdev,11,(size_t)k); }
double api3_get_R(int k)  { return node_val(&gdev,12,(size_t)k); }

/* ================================================ self-heating (0.3.0)
   The lattice heat equation of a DC solution, -div(kappa(T) grad T) = H, on
   the device's mesh (box method, tensor meshes): the heat of each node is
   the Joule heat of its edges, I_n (phi_n,a - phi_n,b) + I_p (phi_p,a -
   phi_p,b) split half and half, and the recombination heat q U (phi_p -
   phi_n) vol (generation counted as negative U) - together exactly the
   power the contacts deliver, sum V I (Wachutka 1990 without the Peltier
   and Thomson terms).  Heat leaves through the contacts named as heat sinks
   (a thermal resistance R_th per unit area to T_amb, 0: held at T_amb);
   every other boundary is adiabatic.  kappa(T) = kappa_300 (T/300)^-alpha
   per material (Glassbrenner & Slack 1964 for Si), solved by Picard
   iterations with a Jacobi-preconditioned CG. */
static double TH_K300[NM_MAX], TH_ALPHA[NM_MAX]; static int TH_SET[NM_MAX];
static void th_default(int id, double *k300, double *a){
    switch(id){
    case 0:  *k300=148.; *a=1.30; break;     /* Si (Glassbrenner & Slack 1964) */
    case 1:  *k300=60.;  *a=1.25; break;     /* Ge (same) */
    case 2:  *k300=55.;  *a=1.25; break;     /* GaAs (Ioffe NSM) */
    case 3:  *k300=68.;  *a=1.40; break;     /* InP */
    case 4:  *k300=370.; *a=1.50; break;     /* 4H-SiC (c axis; 490 in the basal plane) */
    case 5:  *k300=130.; *a=1.40; break;     /* GaN (Ioffe; 230 in the best bulk crystals) */
    case 6:  *k300=11.;  *a=0.;   break;     /* Al0.3Ga0.7As (alloy scattering, Adachi) */
    case 7:  *k300=20.;  *a=0.;   break;     /* Al0.25Ga0.75N (alloy) */
    case 8:  *k300=1.4;  *a=0.;   break;     /* SiO2 */
    case 9:  *k300=1.8;  *a=0.;   break;     /* Al2O3, ALD film */
    case 10: *k300=1.0;  *a=0.;   break;     /* HfO2 film */
    case 11: *k300=3.0;  *a=0.;   break;     /* Si3N4 film */
    case 12: *k300=0.026;*a=0.;   break;     /* void (air) */
    default: *k300=237.; *a=0.;   break;     /* metal (Al) */
    }
}
/* override a material's kappa_300 (W/m/K) and alpha; alpha < -50: back to the default */
int api3_heat_kappa(int mi, double k300, double alpha){
    if(mi<0 || mi>=NM_MAX) return 0;
    if(alpha<-50.){ TH_SET[mi]=0; return 1; }
    TH_SET[mi]=1; TH_K300[mi]=k300; TH_ALPHA[mi]=alpha; return 1;
}
double api3_heat_kappa_get(int mi, int which){
    if(mi<0 || mi>=gdev.n_mats) return 0.;
    double k,a; th_default(gdev.mats[mi].id,&k,&a);
    if(TH_SET[mi]){ k=TH_K300[mi]; a=TH_ALPHA[mi]; }
    return which ? a : k;
}
static double *g_heatH = NULL, *g_heatT = NULL; static size_t g_heatN = 0;
/* the heat of every node (W) of the present solution into H; out[0] Joule,
   out[1] recombination, out[2] sum V I of the contacts */
static void heat_sources(Dev *d, double *H, double *out){
    const int Nx=d->Nx,Ny=d->Ny,Nz=d->Nz; size_t N=NN(d);
    memset(H,0,N*sizeof(double));
    double PJ=0., PR=0.;
    for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++) for(int i=0;i<Nx;i++){
        size_t k=IDX(i,j,l,Nx,Ny);
        if(d->kind[k]!=K_SEMI) continue;
        for(int dir=1;dir<6;dir+=2){                 /* (each edge once: to +x, +y, +z) */
            size_t kb; double h,ar,Jn,Jp,Sn,Sp;
            if(!nbr(d,i,j,l,dir,&kb,&h,&ar) || d->kind[kb]!=K_SEMI) continue;
            face_flux(d,k,kb,h,ar,&Jn,&Jp,&Sn,&Sp);
            double P=Jn*(d->phi_n[k]-d->phi_n[kb])+Jp*(d->phi_p[k]-d->phi_p[kb]);
            H[k]+=0.5*P; H[kb]+=0.5*P; PJ+=P;
        }
        if(car_fix(d,k)) continue;
        double R,a,b; recombK(d,k,&R,&a,&b);
        double vol=volume(d,i,j,l), U=R*vol-(d->gii?d->gii[k]:0.);   /* (pairs / s) */
        double P=Q*U*(d->phi_p[k]-d->phi_n[k]);
        H[k]+=P; PR+=P;
    }
    double VI=0.; for(int c=0;c<d->n_cons;c++) VI+=d->cons[c].V*d->cons[c].I;
    out[0]=PJ; out[1]=PR; out[2]=VI;
}
/* Solve the heat equation of the present solution.  Rth[c] per contact:
   < 0 not a heat sink, else K m^2/W (0: at T_amb).  out: [0] T_max, [1] its
   node, [2] Joule W, [3] recombination W, [4] sum V I W, [5] heat out of
   the sinks W, [6] the power-weighted mean temperature rise K, [7] Picard
   iterations, [8] CG iterations.  Returns 1, 0 when it cannot (no sink, an
   unstructured mesh, no solution, no memory), -1 when CG did not converge.
   The node temperatures stay for api3_heat_T. */
int api3_heat_solve(const double *Rth, double Tamb, double *out){
    Dev *d=&gdev; if(!d->allocated || !d->have_solution || d->unstr) return 0;
    const int Nx=d->Nx,Ny=d->Ny,Nz=d->Nz; size_t N=NN(d);
    if(g_heatN!=N){ free(g_heatH); free(g_heatT); g_heatH=calloc(N,sizeof(double)); g_heatT=calloc(N,sizeof(double)); g_heatN=N;
                    if(!g_heatH || !g_heatT){ g_heatN=0; return 0; } }
    double *H=g_heatH, *T=g_heatT, so[3];
    heat_sources(d,H,so);
    double *Gs=calloc(N,sizeof(double)), *kap=malloc(N*sizeof(double)), *C=malloc(7*N*sizeof(double));
    double *r=malloc(N*sizeof(double)), *z=malloc(N*sizeof(double)), *p=malloc(N*sizeof(double)), *q=malloc(N*sizeof(double)), *x=malloc(N*sizeof(double));
    unsigned char *fix=calloc(N,1);
    int ok = Gs&&kap&&C&&r&&z&&p&&q&&x&&fix, nsink=0;
    double k3[NM_MAX], al[NM_MAX];
    for(int mi=0;mi<d->n_mats && ok;mi++){ th_default(d->mats[mi].id,&k3[mi],&al[mi]); if(TH_SET[mi]){ k3[mi]=TH_K300[mi]; al[mi]=TH_ALPHA[mi]; } }
    for(int c=0;c<d->n_cons && ok;c++){
        if(!(Rth && Rth[c]>=0.)) continue;
        const Con *cn=&d->cons[c]; nsink++;
        size_t cnt=0; for(size_t k=0;k<N;k++) if(d->con_mask[k]==c+1) cnt++;
        for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++) for(int i=0;i<Nx;i++){
            size_t k=IDX(i,j,l,Nx,Ny); if(d->con_mask[k]!=c+1) continue;
            if(Rth[c]==0.){ fix[k]=1; continue; }
            double area = cn->face<=1 ? d->Ly[j]*d->Lz[l] : cn->face<=3 ? d->Lx[i]*d->Lz[l] :
                          cn->face<=5 ? d->Lx[i]*d->Ly[j] : (cnt ? cn->A/(double)cnt : 0.);
            Gs[k]+=area/Rth[c];
        }
    }
    int pic=0, cgt=0, conv=1;
    if(ok && nsink){
        for(size_t k=0;k<N;k++) T[k]=Tamb;
        for(pic=1;pic<=60;pic++){
            for(size_t k=0;k<N;k++){
                int mi=d->mat_idx[k]; double kk=k3[mi], a=al[mi];
                if(d->kind[k]==K_METAL && !d->mats[mi].insulator) { kk=237.; a=0.; }
                kap[k]=kk*(a!=0. ? pow(fmax(T[k],1.)/300.,-a) : 1.);
            }
            /* the matrix: C[7k] diagonal, C[7k+1+dir] the off-diagonals */
            for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++) for(int i=0;i<Nx;i++){
                size_t k=IDX(i,j,l,Nx,Ny); double *Ck=C+7*k; Ck[0]=0.;
                for(int dir=0;dir<6;dir++){
                    size_t kb; double h,ar; Ck[1+dir]=0.;
                    if(!nbr(d,i,j,l,dir,&kb,&h,&ar)) continue;
                    double g=2.*kap[k]*kap[kb]/(kap[k]+kap[kb]+1e-300)*ar/h;
                    Ck[0]+=g; if(!fix[kb]) Ck[1+dir]=-g;
                }
                Ck[0]+=Gs[k];
            }
            /* A x = b in the deviation x = T - T_amb (fixed nodes: x = 0) */
            for(size_t k=0;k<N;k++){ x[k]=fix[k]?0.:T[k]-Tamb; }
            double bn=0.;
            for(size_t k=0;k<N;k++) bn+=H[k]*H[k];
            bn=sqrt(bn); if(!(bn>0.)) { for(size_t k=0;k<N;k++) T[k]=Tamb; break; }
            #define TH_MV(v,w) for(int l_=0;l_<Nz;l_++) for(int j_=0;j_<Ny;j_++) for(int i_=0;i_<Nx;i_++){ \
                size_t k_=IDX(i_,j_,l_,Nx,Ny); if(fix[k_]){ w[k_]=v[k_]; continue; } const double *Ck=C+7*k_; double s_=Ck[0]*v[k_]; \
                for(int dir=0;dir<6;dir++){ size_t kb; double h,ar; if(Ck[1+dir]!=0. && nbr(d,i_,j_,l_,dir,&kb,&h,&ar)) s_+=Ck[1+dir]*v[kb]; } w[k_]=s_; }
            TH_MV(x,q);
            for(size_t k=0;k<N;k++){ r[k]= fix[k] ? 0. : H[k]-q[k]; z[k]= fix[k] ? 0. : r[k]/C[7*k]; }
            memcpy(p,z,N*sizeof(double));
            double rz=0.; for(size_t k=0;k<N;k++) rz+=r[k]*z[k];
            int it;
            for(it=0;it<20000;it++){
                double rn=0.; for(size_t k=0;k<N;k++) rn+=r[k]*r[k];
                if(sqrt(rn)<=1e-13*bn) break;
                TH_MV(p,q);
                double pq=0.; for(size_t k=0;k<N;k++) pq+=p[k]*q[k];
                if(!(pq>0.)){ conv=0; break; }            /* (a breakdown before the residual is small) */
                double a=rz/pq;
                for(size_t k=0;k<N;k++){ x[k]+=a*p[k]; r[k]-=a*q[k]; z[k]= fix[k] ? 0. : r[k]/C[7*k]; }
                double rz1=0.; for(size_t k=0;k<N;k++) rz1+=r[k]*z[k];
                double bt=rz1/rz; rz=rz1;
                for(size_t k=0;k<N;k++) p[k]=z[k]+bt*p[k];
            }
            #undef TH_MV
            cgt+=it; if(it>=20000) conv=0;
            double dT=0.;
            for(size_t k=0;k<N;k++){ double t=Tamb+x[k]; dT=fmax(dT,fabs(t-T[k])); T[k]=t; }
            if(dT<1e-7) break;
        }
        if(pic>60) conv=0;                            /* kappa(T) did not settle */
    }
    if(ok && nsink && out){
        double Tm=-1e300, Sh=0., Sw=0., Po=0.; size_t km=0;
        for(size_t k=0;k<N;k++){
            if(T[k]>Tm){ Tm=T[k]; km=k; }
            if(H[k]>0.){ Sh+=H[k]*(T[k]-Tamb); Sw+=H[k]; }
            if(Gs[k]>0.) Po+=Gs[k]*(T[k]-Tamb);
        }
        /* the heat into the held nodes: their row's balance */
        for(int l=0;l<Nz;l++) for(int j=0;j<Ny;j++) for(int i=0;i<Nx;i++){
            size_t k=IDX(i,j,l,Nx,Ny); if(!fix[k]) continue;
            double s=H[k];
            for(int dir=0;dir<6;dir++){ size_t kb; double h,ar; if(!nbr(d,i,j,l,dir,&kb,&h,&ar)) continue;
                double g=2.*kap[k]*kap[kb]/(kap[k]+kap[kb]+1e-300)*ar/h; s+=g*(T[kb]-T[k]); }
            Po+=s;
        }
        out[0]=Tm; out[1]=(double)km; out[2]=so[0]; out[3]=so[1]; out[4]=so[2]; out[5]=Po;
        out[6]= Sw>0. ? Sh/Sw : 0.; out[7]=pic; out[8]=cgt;
    }
    free(Gs); free(kap); free(C); free(r); free(z); free(p); free(q); free(x); free(fix);
    if(!ok || !nsink) return 0;
    return conv ? 1 : -1;
}
/* the node temperatures (K) of the last heat solve, and the heat (W) */
int api3_heat_T(double *T, double *H){
    size_t N=NN(&gdev); if(g_heatN!=N || !g_heatT) return 0;
    if(T) memcpy(T,g_heatT,N*sizeof(double));
    if(H) memcpy(H,g_heatH,N*sizeof(double));
    return 1;
}
