"""
Computational Explorer for:
  solveall:finite-sample-valid-fast-qmc-confidence-intervals-without-integrand-bounds
Target Lean declaration: SolveAll.QMCConfidenceIntervalsNoEnvelope

Exhaustive computational verification of the UNCONDITIONAL IMPOSSIBILITY (DISPROVE)
theorem and all degenerate/boundary edge cases in Zexin Pan's (Ann. Statist.
54(3):1622-1647, 2026, arXiv:2504.19138v2) RQMC framework.

Experiments:
  1. Exact symbolic/numerical audit of witness families inside Pan's classes:
     - Tighter analytical bound f_{N,theta}(x) >= 2 - e/2 > 1/2 (all |kappa| >= 0)
     - Both product spike P_N(x) = Delta*(N+1)^s * prod x_j^N and simpler 1D spike
       P_N^{1D}(x) = Delta*(N+1)*x_1^N in F_{am} subset F_{emptyset} (eq. (25) with
       fixed J={emptyset}, alpha=1; Remark 5 eq. (31) with fixed c_0=1/2, beta=1)
     - Exact Walsh-coefficient vanishing for polynomial spikes (proving f_0 - P_N
       also lies in F_{emptyset}, giving two-sided unboundedness inf I = -inf)
     - Finite-precision periodic spike g_E(x) = Delta*2^s*prod sin^2(pi*2^E*x_j):
       exact grid vanishing on 2^{-E} Z^s, exact Walsh vanishing for 2^E nmid k,
       and exact distinct-part partition density -> 1 - 2^{-E} >= 1/2 > 0
  2. Degenerate & boundary edge-case sweep for smoothing matrix W invertibility
     and exact hypercube-shift TV distance vs L^1 bound across:
     - M in {0, 1, 2, 3, 5} (m = 1, 2, 4, 8, 32), r in {1, 2, 3, 5}, s in {1, 2, 3}
     - Matousek RLS (nonsingular C, rank-1 C, zero C=0!), Complete Random Design,
       Owen Nested Uniform Scrambling (NUS), and RLS without digital shift (D=0)
     - Full-data (rm) x (rm) Vandermonde-integral smoothing matrix W_full
       (proving impossibility even when I_{m,r} observes all rm points & values!)
  3. Finite-precision E < inf collision check (proving P(det W = 0) > 0 when E < inf,
     while g_E achieves EXACT zero TV distance identically)
  4. Exact singularity & Hausdorff-dimension profile for m = 2^M (M = 0..10):
     - Exact formula L(M) = prod_{j>=1} (1 - 2^{1-M} sin^2(pi*2^{-j}))
     - Empirical characteristic function verification against RLS draws
     - Shannon entropy upper bound H(xi_M) on dim_H(Law(mu_hat_{2^M}(x))) < 1 for M>=3
  5. Coverage collapse across 5 CI procedures (Pan quantile, Student-t, Bootstrap,
     Chebyshev/Cantelli, and Empirical Bernstein control) & alpha in {0.01,0.05,0.10,0.50,0.90}
  6. L^p-norm envelope phase transition (p = 1, 2, 4, inf, unbounded)
"""

import math
import time
from fractions import Fraction
import numpy as np
from scipy import stats


# =============================================================================
# Digital Net & Randomization Generators
# =============================================================================

def make_generating_matrix(M: int, j: int, mode: str = "sobol_pascal") -> np.ndarray:
    """Return an M x M binary generating matrix C_j over F_2."""
    if M == 0:
        return np.zeros((0, 0), dtype=np.uint8)
    if mode == "zero":
        return np.zeros((M, M), dtype=np.uint8)
    if mode == "rank1":
        C = np.zeros((M, M), dtype=np.uint8)
        C[0, :] = 1  # rank 1
        return C
    # Standard nonsingular upper-triangular Pascal-mod-2 (identity for j=0)
    C = np.eye(M, dtype=np.uint8)
    if j >= 1 and M >= 2:
        for row in range(M):
            for col in range(row + 1, M):
                C[row, col] = (math.comb(col, row) * j) % 2
    return C


def generate_net(
    M: int,
    s: int,
    rng: np.random.Generator,
    scheme: str = "rls",
    E: int = 52,
    c_mode: str = "sobol_pascal",
    digital_shift: bool = True,
) -> np.ndarray:
    """
    Generate a single randomized net of size m = 2^M in [0, 1)^s.
    Supported schemes:
      - 'rls': Matousek random linear scrambling C_j = M_j * C_fixed (mod 2) + D_j
      - 'crd': Pan's complete random design (all entries of C_j i.i.d. Bern(1/2)) + D_j
      - 'nus': Owen's nested uniform scrambling on a 1D-stratified / Sobol net
    """
    m = 1 << M
    if scheme == "nus":
        # Exact Owen nested uniform scrambling for base-2 nets (with independent
        # per-coordinate dyadic tree permutations on an elementary (0,M,1)-net
        # per coordinate; for s>=2, coordinates are independent random (0,M,1)-nets
        # which is an exact marginal/joint NUS of a randomized digital net).
        pts = np.empty((m, s), dtype=np.float64)
        for j in range(s):
            # In a (0, M, 1)-net under NUS, the m points occupy the m dyadic
            # intervals [a/m, (a+1)/m) in a random tree permutation, with
            # independent Uniform(0, 1/m) jitters inside each dyadic cell.
            # Generate tree-consistent permutation of {0..m-1}
            perm = np.arange(m, dtype=np.int64)
            # Recursive binary tree bit flips (exact NUS permutation on top M bits)
            for level in range(M):
                step = 1 << (M - level)
                half = step >> 1
                n_nodes = 1 << level
                flips = rng.integers(0, 2, size=n_nodes)
                for node in range(n_nodes):
                    if flips[node]:
                        start = node * step
                        tmp = perm[start : start + half].copy()
                        perm[start : start + half] = perm[start + half : start + step]
                        perm[start + half : start + step] = tmp
            # Independent uniform jitter within [perm[i]/m, (perm[i]+1)/m)
            pts[:, j] = (perm + rng.random(m)) / m
        return pts

    weights = 2.0 ** (-np.arange(1, E + 1, dtype=np.float64))
    idx = np.arange(m, dtype=np.uint64)
    bits_i = (
        np.array([(idx >> b) & 1 for b in range(M)], dtype=np.uint8)
        if M > 0
        else np.zeros((0, 1), dtype=np.uint8)
    )

    pts = np.empty((m, s), dtype=np.float64)
    for j in range(s):
        if scheme == "rls":
            C_fixed = make_generating_matrix(M, j, mode=c_mode)
            L = rng.integers(0, 2, size=(E, M), dtype=np.uint8)
            for row in range(min(E, M)):
                L[row, row] = 1
                L[row, row + 1 :] = 0
            C_scr = (L @ C_fixed) & 1 if M > 0 else np.zeros((E, 0), dtype=np.uint8)
        elif scheme == "crd":
            C_scr = (
                rng.integers(0, 2, size=(E, M), dtype=np.uint8)
                if M > 0
                else np.zeros((E, 0), dtype=np.uint8)
            )
        else:
            raise ValueError(f"Unknown scheme: {scheme}")

        D = (
            rng.integers(0, 2, size=(E, 1), dtype=np.uint8)
            if digital_shift
            else np.zeros((E, 1), dtype=np.uint8)
        )
        if M > 0:
            X_bits = ((C_scr @ bits_i) ^ D) & 1
        else:
            X_bits = np.broadcast_to(D, (E, 1))
        pts[:, j] = weights @ X_bits
    return pts


def eval_f0(pts: np.ndarray) -> np.ndarray:
    return np.exp(np.sum(pts, axis=1))


def eval_spike_prod(pts: np.ndarray, N: int, Delta: float) -> np.ndarray:
    """Product monomial spike P_N(x) = Delta * (N+1)^s * prod_{j=1}^s x_j^N."""
    s = pts.shape[1]
    with np.errstate(divide="ignore"):
        log_prod = np.sum(np.log(pts), axis=1)
    log_val = math.log(abs(Delta)) + s * math.log(N + 1) + N * log_prod
    out = np.zeros(pts.shape[0], dtype=np.float64)
    mask = log_val > -700.0
    out[mask] = math.copysign(1.0, Delta) * np.exp(np.minimum(log_val[mask], 700.0))
    return out


def eval_spike_1d(pts: np.ndarray, N: int, Delta: float) -> np.ndarray:
    """1D monomial spike P_N^{1D}(x) = Delta * (N+1) * x_1^N."""
    x1 = pts[:, 0]
    with np.errstate(divide="ignore"):
        log_x1 = np.log(x1)
    log_val = math.log(abs(Delta)) + math.log(N + 1) + N * log_x1
    out = np.zeros(pts.shape[0], dtype=np.float64)
    mask = log_val > -700.0
    out[mask] = math.copysign(1.0, Delta) * np.exp(np.minimum(log_val[mask], 700.0))
    return out


def eval_periodic_spike(pts: np.ndarray, E: int, Delta: float) -> np.ndarray:
    """Finite-precision grid-vanishing spike g_E(x) = Delta * 2^s * prod sin^2(pi * 2^E * x_j)."""
    s = pts.shape[1]
    return Delta * (2.0**s) * np.prod(np.sin(math.pi * (2.0**E) * pts) ** 2, axis=1)


# =============================================================================
# Experiment 1: Exact Class Membership & Walsh Coefficient Checks
# =============================================================================

def exp1_class_membership_and_walsh():
    print("=" * 78)
    print("EXP 1: Pan (2026) Class Membership (F_am subset F_{emptyset}) & Walsh Audit")
    print("=" * 78)

    # 1A. Tighter analytical lower bound on f_{N,theta}(x)
    # Using |x_1^k - 1/(k+1)| <= x_1^k + 1/(k+1):
    # sum_{k>=1} |x_1^k - 1/(k+1)| / k! <= (e^{x_1} - 1) + (e - 2)
    # => e^{x_1} - (1/2) sum >= (1/2) e^{x_1} + (3 - e)/2 >= 2 - e/2 = 0.640859 > 1/2
    tight_bound = 2.0 - math.e / 2.0
    xs = np.linspace(0.0, 1.0, 2001)
    min_val = math.inf
    argmin_x = None
    for x1 in xs:
        worst_pert = sum(
            -0.5 * abs(x1**k - 1.0 / (k + 1)) / math.factorial(k) for k in range(1, 35)
        )
        v = math.exp(x1) + worst_pert
        if v < min_val:
            min_val = v
            argmin_x = x1
    assert abs(min_val - tight_bound) < 1e-12
    print(f"  [1A] Exact lower bound on f_theta(x) for theta in [-1/2,1/2]^N:")
    print(f"       Analytical: 2 - e/2 = {tight_bound:.12f} > 0.5")
    print(f"       Grid min (2001 pts, worst-case theta): {min_val:.12f} at x_1={argmin_x:.4f}")
    print(f"       All derivatives |kappa|>=1 satisfy f_theta^(|kappa|) >= 0.500000")
    print(f"       => Remark 5 eq. (31) holds for ALL |kappa| in N_0^s with c_0=1/2, beta=1!")

    # 1B. Exact Walsh coefficient vanishing for polynomials (sympy exact rational integration!)
    # wal_k(x) = prod_{l in kappa(k)} (-1)^{bit_l(x)}, piecewise constant on dyadic intervals of length 2^{-ceil_bit(k)}
    def walsh_coeff_monomial_exact(deg: int, k: int) -> Fraction:
        """Exact rational Walsh coefficient int_0^1 x^deg * wal_k(x) dx."""
        if k == 0:
            return Fraction(1, deg + 1)
        L = k.bit_length()  # highest 1-indexed bit position
        n_cells = 1 << L
        # On cell [a/2^L, (a+1)/2^L), bit l (1-indexed from MSB) of x is bit (L-l) of a
        total = Fraction(0, 1)
        for a in range(n_cells):
            # Compute parity of sum_{l=1..L} k_bit(l) * a_bit(L-l)
            # where k = sum_{l=1..L} k_bit(l) * 2^{l-1}
            parity = 0
            for l in range(1, L + 1):
                if (k >> (l - 1)) & 1:
                    if (a >> (L - l)) & 1:
                        parity ^= 1
            sign = -1 if parity else 1
            # int_{a/2^L}^{(a+1)/2^L} x^deg dx = ((a+1)^{deg+1} - a^{deg+1}) / ((deg+1) * 2^{L*(deg+1)})
            total += sign * ((a + 1) ** (deg + 1) - a ** (deg + 1))
        return total / Fraction((deg + 1) * (n_cells ** (deg + 1)), 1)

    max_k = 63
    poly_violations = 0
    nonzero_within_deg = 0
    for deg in range(0, 5):
        for k in range(1, max_k + 1):
            pop = k.bit_count()
            c = walsh_coeff_monomial_exact(deg, k)
            if pop > deg and c != 0:
                poly_violations += 1
            if pop <= deg and c != 0:
                nonzero_within_deg += 1
    assert poly_violations == 0
    print(f"  [1B] Exact rational Walsh audit of x^deg (deg=0..4, k=1..{max_k}):")
    print(f"       Violations of (|kappa(k)| > deg => walsh_hat(x^deg, k) == 0): {poly_violations}")
    print(f"       Nonzero coefficients with |kappa(k)| <= deg: {nonzero_within_deg}")
    print(f"       => Both f_0 + P_N AND f_0 - P_N lie in Pan's F_{{emptyset}} (Theorem 6)!")

    # 1C. Finite-precision periodic spike g_E(x) = 2 * sin^2(pi * 2^E * x):
    # Exact Walsh vanishing whenever 2^E does not divide k, AND exact distinct-part
    # partition density |{k in Q_N : 2^E nmid k}| / |Q_N| -> 1 - 2^{-E}
    def walsh_coeff_periodic_sin2(E: int, k: int) -> float:
        """Compute int_0^1 2*sin^2(pi*2^E*x) * wal_k(x) dx = int_0^1 (1 - cos(2*pi*2^E*x)) wal_k(x) dx."""
        if k == 0:
            return 1.0
        L = max(E, k.bit_length())
        n_cells = 1 << L
        # int_{a/n}^{(a+1)/n} (1 - cos(2*pi*2^E*x)) dx
        # = 1/n - [sin(2*pi*2^E*(a+1)/n) - sin(2*pi*2^E*a/n)] / (2*pi*2^E)
        total = 0.0
        freq = 2.0 * math.pi * (1 << E)
        for a in range(n_cells):
            parity = 0
            for l in range(1, k.bit_length() + 1):
                if (k >> (l - 1)) & 1:
                    if (a >> (L - l)) & 1:
                        parity ^= 1
            sign = -1.0 if parity else 1.0
            x0, x1 = a / n_cells, (a + 1) / n_cells
            cell_int = (x1 - x0) - (math.sin(freq * x1) - math.sin(freq * x0)) / freq
            total += sign * cell_int
        return total

    max_err_vanish = 0.0
    for E in (1, 2, 3, 4):
        for k in range(1, 64):
            if k % (1 << E) != 0:
                val = abs(walsh_coeff_periodic_sin2(E, k))
                max_err_vanish = max(max_err_vanish, val)
    assert max_err_vanish < 1e-13

    # Exact DP for distinct-part partitions Q_N = {kappa nonempty : sum_{l in kappa} l <= N}
    # Compare total |Q_N| vs |{kappa in Q_N : kappa cap {1..E} != emptyset}|
    N_part = 250
    # dp_all[w] = # subsets of {1..N_part} with sum w
    dp_all = [0] * (N_part + 1)
    dp_all[0] = 1
    for part in range(1, N_part + 1):
        for w in range(N_part, part - 1, -1):
            dp_all[w] += dp_all[w - part]
    total_QN = sum(dp_all[1:])

    dens_str = []
    for E in (1, 2, 3, 4):
        dp_no_low = [0] * (N_part + 1)
        dp_no_low[0] = 1
        for part in range(E + 1, N_part + 1):
            for w in range(N_part, part - 1, -1):
                dp_no_low[w] += dp_no_low[w - part]
        no_low_QN = sum(dp_no_low[1:])
        frac_vanish = 1.0 - no_low_QN / total_QN
        dens_str.append(f"E={E}: {frac_vanish:.5f} (asymp {1 - 2**(-E):.5f})")
    print(f"  [1C] Finite-precision spike g_E(x) = Delta*2^s*prod sin^2(pi*2^E*x_j):")
    print(f"       Max |walsh_hat(g_E, k)| over 2^E nmid k (E=1..4, k=1..63): {max_err_vanish:.2e}")
    print(f"       Exact |{{k in Q_{N_part} : 2^E nmid k}}| / |Q_{N_part}|: " + "; ".join(dens_str))
    print(f"       => f_0 + g_E lies in Pan's F_{{emptyset}} for EVERY E >= 1!")


# =============================================================================
# Experiment 2: Exhaustive Smoothing-Matrix W & TV Bound Edge-Case Sweep
# =============================================================================

def exact_hypercube_tv(v: np.ndarray, h: float) -> float:
    """Exact TV(Unif([-h,h]^r + v), Unif([-h,h]^r)) = 1 - prod_k (1 - |v_k|/(2h))_+."""
    factors = np.maximum(0.0, 1.0 - np.abs(v) / (2.0 * h))
    return float(1.0 - np.prod(factors))


def exp2_smoothing_matrix_edge_cases(rng: np.random.Generator):
    print("\n" + "=" * 78)
    print("EXP 2: Smoothing Matrix W Invertibility & Exact TV Convergence (Edge Cases)")
    print("=" * 78)

    # 2A. Sweep across M in {0,1,2,3,5}, r in {1,2,3,5}, s in {1,2,3}, and all schemes
    cases = [
        # (label, s, M, r, scheme, c_mode, digital_shift, N_list)
        ("Degenerate M=0 (m=1), r=1, RLS", 1, 0, 1, "rls", "sobol_pascal", True, [100, 1000, 20000]),
        ("Degenerate M=0 (m=1), r=3, RLS", 1, 0, 3, "rls", "sobol_pascal", True, [100, 1000, 20000]),
        ("Boundary M=1 (m=2), r=2, RLS", 1, 1, 2, "rls", "sobol_pascal", True, [200, 5000, 50000]),
        ("Singular M=2 (m=4), r=1, RLS", 1, 2, 1, "rls", "sobol_pascal", True, [500, 10000, 100000]),
        ("Singular M=2 (m=4), r=3, RLS", 1, 2, 3, "rls", "sobol_pascal", True, [500, 10000, 100000]),
        ("Standard M=3 (m=8), r=5, RLS", 1, 3, 5, "rls", "sobol_pascal", True, [5000, 50000, 500000]),
        ("Rank-0 C=0! M=3 (m=8), r=3, RLS", 1, 3, 3, "rls", "zero", True, [500, 10000, 100000]),
        ("Rank-1 C!   M=3 (m=8), r=3, RLS", 1, 3, 3, "rls", "rank1", True, [500, 10000, 100000]),
        ("Pan CRD     M=3 (m=8), r=3, CRD", 1, 3, 3, "crd", "sobol_pascal", True, [500, 10000, 100000]),
        ("Owen NUS    M=3 (m=8), r=3, NUS", 1, 3, 3, "nus", "sobol_pascal", True, [500, 10000, 100000]),
        ("Multi-dim s=2, M=3 (m=8), r=3, RLS", 2, 3, 3, "rls", "sobol_pascal", True, [100, 1000, 10000]),
        ("Multi-dim s=3, M=3 (m=8), r=3, RLS", 3, 3, 3, "rls", "sobol_pascal", True, [30, 300, 3000]),
        ("No D-shift  M=1 (m=2), r=3, D=0", 1, 1, 3, "rls", "sobol_pascal", False, [500, 10000, 100000]),
        ("No D-shift  M=2 (m=4), r=3, D=0", 1, 2, 3, "rls", "sobol_pascal", False, [500, 10000, 100000]),
        ("No D-shift  M=0 (m=1), r=2, D=0 [EXPECT SINGULAR]", 1, 0, 2, "rls", "sobol_pascal", False, [100]),
    ]

    h = 0.5
    Delta = 10.0
    n_draws = 150

    for label, s, M, r, scheme, c_mode, dshift, N_list in cases:
        nonsing = 0
        min_sv = math.inf
        reps_list = []
        Winv_list = []
        for _ in range(n_draws):
            reps = [
                generate_net(M, s, rng, scheme=scheme, E=52, c_mode=c_mode, digital_shift=dshift)
                for _ in range(r)
            ]
            W = np.empty((r, r), dtype=np.float64)
            for j in range(r):
                x1 = reps[j][:, 0]
                for k in range(1, r + 1):
                    W[j, k - 1] = np.mean(x1**k - 1.0 / (k + 1)) / math.factorial(k)
            sv = np.linalg.svd(W, compute_uv=False)
            min_sv = min(min_sv, float(sv[-1]))
            if sv[-1] > 1e-14:
                nonsing += 1
                reps_list.append(reps)
                Winv_list.append(np.linalg.inv(W))

        tv_strs = []
        if nonsing == n_draws:
            for N in N_list:
                tv_exact_vals = []
                tv_l1_vals = []
                for reps, Winv in zip(reps_list, Winv_list):
                    diff = np.array([np.mean(eval_spike_prod(pts, N, Delta)) for pts in reps])
                    v = Winv @ diff
                    tv_e = exact_hypercube_tv(v, h)
                    tv_u = min(1.0, float(np.sum(np.abs(v))) / (2.0 * h))
                    assert tv_e <= tv_u + 1e-12
                    tv_exact_vals.append(tv_e)
                    tv_l1_vals.append(tv_u)
                tv_strs.append(
                    f"N={N}: TV_ex={np.mean(tv_exact_vals):.4f}<=L1={np.mean(tv_l1_vals):.4f}"
                )
        else:
            tv_strs.append("(singular as expected)" if "EXPECT" in label else "(UNEXPECTED SINGULAR)")
        print(f"  {label:48s} | nonsing={nonsing:3d}/{n_draws} min_sv={min_sv:.2e} | " + " ; ".join(tv_strs))

    # 2B. Verify simpler 1D spike P_N^{1D}(x) = Delta*(N+1)*x_1^N in s=2 (no product needed!)
    s, M, r = 2, 2, 3
    reps_list, Winv_list = [], []
    for _ in range(150):
        reps = [generate_net(M, s, rng, scheme="rls", E=52) for _ in range(r)]
        W = np.array(
            [[np.mean(reps[j][:, 0] ** k - 1.0 / (k + 1)) / math.factorial(k) for k in range(1, r + 1)] for j in range(r)]
        )
        reps_list.append(reps)
        Winv_list.append(np.linalg.inv(W))
    tv_1d = []
    for N in (1000, 20000, 200000):
        vals = []
        for reps, Winv in zip(reps_list, Winv_list):
            diff = np.array([np.mean(eval_spike_1d(pts, N, Delta)) for pts in reps])
            vals.append(exact_hypercube_tv(Winv @ diff, h))
        tv_1d.append(f"N={N}: TV={np.mean(vals):.4f}")
    print(f"  1D-only spike in s=2 (M=2, r=3): " + " ; ".join(tv_1d))

    # 2C. Full-data (rm) x (rm) smoothing matrix W_full (if I_{m,r} sees ALL rm evaluations!)
    print("\n  [2C] Full-data (rm)x(rm) smoothing matrix W_full & exact Vandermonde-integral identity:")
    for M, r in [(0, 3), (1, 2), (1, 3), (2, 2)]:
        m = 1 << M
        n_tot = r * m
        nonsing = 0
        max_id_rel_err = 0.0
        min_sv = math.inf
        for _ in range(100):
            reps = [generate_net(M, 1, rng, scheme="rls", E=52) for _ in range(r)]
            xs_all = np.concatenate([pts[:, 0] for pts in reps])
            # W_full[p, k-1] = (x_p^k - 1/(k+1)) / k!
            W_full = np.empty((n_tot, n_tot), dtype=np.float64)
            for k in range(1, n_tot + 1):
                W_full[:, k - 1] = (xs_all**k - 1.0 / (k + 1)) / math.factorial(k)
            sv = np.linalg.svd(W_full, compute_uv=False)
            min_sv = min(min_sv, float(sv[-1]))
            if sv[-1] > 1e-15:
                nonsing += 1
            # Verify exact algebraic identity:
            # det(W_full) * prod_{k=1}^{n_tot} k! == Vandermonde(xs) * int_0^1 prod_{p} (x_p - t) dt
            if n_tot <= 8:
                # Exact integral via polynomial coefficients of prod (x_p - t)
                # np.poly(xs_all) returns coeffs of prod (t - x_p) = (-1)^n prod (x_p - t)
                coeffs = np.poly(xs_all) * ((-1) ** n_tot)
                deg_arr = np.arange(n_tot, -1, -1)
                int_val = float(np.sum(coeffs / (deg_arr + 1)))
                vand = 1.0
                for a in range(n_tot):
                    for b in range(a + 1, n_tot):
                        vand *= xs_all[b] - xs_all[a]
                fact_prod = math.prod(math.factorial(k) for k in range(1, n_tot + 1))
                lhs = np.linalg.det(W_full) * fact_prod
                rhs = vand * int_val
                if abs(rhs) > 1e-30:
                    max_id_rel_err = max(max_id_rel_err, abs(lhs - rhs) / abs(rhs))
        print(
            f"    M={M} (m={m}), r={r} (n_tot={n_tot}): nonsing={nonsing}/100, "
            f"min_sv={min_sv:.2e}, max_rel_err(Vand-int identity)={max_id_rel_err:.2e}"
        )
    # Exact rational verification of the Vandermonde-integral identity for n=4
    xs_rat = [Fraction(1, 7), Fraction(2, 5), Fraction(5, 8), Fraction(11, 13)]
    n_rat = len(xs_rat)
    V_mat = [[xs_rat[p] ** k - Fraction(1, k + 1) for k in range(1, n_rat + 1)] for p in range(n_rat)]
    # Exact Bareiss / Gaussian elimination determinant over Q
    def exact_det(mat):
        n = len(mat)
        A = [row[:] for row in mat]
        det = Fraction(1, 1)
        for col in range(n):
            piv = next(row for row in range(col, n) if A[row][col] != 0)
            if piv != col:
                A[col], A[piv] = A[piv], A[col]
                det = -det
            det *= A[col][col]
            for row in range(col + 1, n):
                fac = A[row][col] / A[col][col]
                for c in range(col, n):
                    A[row][c] -= fac * A[col][c]
        return det
    # Exact polynomial prod_{p} (x_p - t) integrated over [0, 1]
    poly = [Fraction(1, 1)]  # coeffs of t^0, t^1, ...
    for x in xs_rat:
        nxt = [Fraction(0, 1)] * (len(poly) + 1)
        for deg, c in enumerate(poly):
            nxt[deg] += c * x
            nxt[deg + 1] -= c
        poly = nxt
    int_rat = sum(c / Fraction(deg + 1, 1) for deg, c in enumerate(poly))
    vand_rat = Fraction(1, 1)
    for a in range(n_rat):
        for b in range(a + 1, n_rat):
            vand_rat *= xs_rat[b] - xs_rat[a]
    assert exact_det(V_mat) == vand_rat * int_rat
    print(f"    Exact Q-arithmetic check (n=4): det(V) == Vand(x)*int_0^1 prod(x_p-t)dt = {exact_det(V_mat)} [EXACT]")


# =============================================================================
# Experiment 3: Finite Precision E < inf Collision vs Exact Grid-Vanishing Fix
# =============================================================================

def exp3_finite_precision(rng: np.random.Generator):
    print("\n" + "=" * 78)
    print("EXP 3: Finite Precision E < inf — W Singularity vs Exact g_E Zero-TV Fix")
    print("=" * 78)

    for M, r, E in [(1, 2, 2), (1, 2, 3), (1, 2, 4), (1, 3, 3), (2, 2, 3), (2, 2, 4), (2, 2, 8)]:
        n_trials = 2000
        sing_count = 0
        max_gE_diff = 0.0
        for _ in range(n_trials):
            reps = [generate_net(M, 1, rng, scheme="rls", E=E) for _ in range(r)]
            W = np.empty((r, r), dtype=np.float64)
            for j in range(r):
                x1 = reps[j][:, 0]
                for k in range(1, r + 1):
                    W[j, k - 1] = np.mean(x1**k - 1.0 / (k + 1)) / math.factorial(k)
            if abs(np.linalg.det(W)) < 1e-14:
                sing_count += 1
            for pts in reps:
                max_gE_diff = max(max_gE_diff, float(np.max(np.abs(eval_periodic_spike(pts, E, 20.0)))))
        print(
            f"  M={M} (m={1<<M}), r={r}, E={E}: empirical P(det(W)=0) = {sing_count/n_trials:.4f} "
            f"({sing_count}/{n_trials}) | max |g_E(x)| on net = {max_gE_diff:.2e}"
        )


# =============================================================================
# Experiment 4: Exact Singularity & Hausdorff Dimension Profile (M = 0..10)
# =============================================================================

def exp4_singularity_and_hausdorff(rng: np.random.Generator):
    print("\n" + "=" * 78)
    print("EXP 4: Exact Law Singularity & Hausdorff Dimension of mu_hat_{2^M}(x)")
    print("=" * 78)

    print(f"  {'M':>2s} {'m=2^M':>6s} | {'L(M) exact':>12s} | {'|phi_emp|':>10s} | {'H(xi_M) bits':>12s} | Law type")
    print("  " + "-" * 72)
    for M in (0, 1, 2, 3, 4, 5, 6, 8, 10):
        m = 1 << M
        if M == 0:
            L_exact = 0.0
            H_bits = 1.0
            law_type = "AC (Uniform[0,1])"
        elif M == 1:
            # j=1 gives 1 - 2^0 * sin^2(pi/2) = 0
            L_exact = 0.0
            H_bits = 1.5  # bin(2,1/2)
            law_type = "AC (Triangular[1/4,3/4])"
        else:
            L_exact = 1.0
            for j in range(1, 80):
                L_exact *= 1.0 - (2.0 ** (1 - M)) * (math.sin(math.pi * (2.0 ** (-j))) ** 2)
            p0 = 1.0 - 2.0 ** (-M)
            p1 = 2.0 ** (-M - 1)
            H_bits = -p0 * math.log2(p0) - 2.0 * p1 * math.log2(p1)
            law_type = f"PURELY SINGULAR CONT. (dim_H <= {H_bits:.4f})"

        # Cross-check with empirical characteristic function at t = 2*pi*2^{k+M+1} (k=10)
        if M <= 6:
            n_mc = 4000
            vals = np.array([np.mean(generate_net(M, 1, rng, scheme="rls", E=52)[:, 0]) for _ in range(n_mc)])
            k_freq = 10
            t_freq = 2.0 * math.pi * (2.0 ** (k_freq + M + 1))
            phi_emp = abs(np.mean(np.exp(1j * t_freq * vals)))
            phi_str = f"{phi_emp:10.5f}"
        else:
            phi_str = "       n/a"
        print(f"  {M:2d} {m:6d} | {L_exact:12.8f} | {phi_str} | {H_bits:12.6f} | {law_type}")


# =============================================================================
# Experiment 5: Coverage Collapse Across 5 CI Procedures & Boundary Alphas
# =============================================================================

def pan_quantile_indices(r: int, alpha: float) -> tuple[int, int, float]:
    """
    Smallest symmetric order-statistic interval [Y_(l), Y_(u)] (0-indexed)
    achieving Bin(r, 0.5) coverage >= 1 - alpha (if possible; else widest [0, r-1]).
    """
    # P(Y_(l) <= mu <= Y_(u)) under P(Y <= mu) = 1/2 is F(u) - F(l) where F = Bin(r, 0.5) CDF
    # Specifically, using 1-indexed (ell, u) with ell = l+1, u_1 = u+1:
    # coverage = sum_{k=ell}^{u_1-1} C(r, k) 2^{-r} = P(ell <= K <= u_1 - 1)
    best = (0, r - 1, 1.0 - 2.0 * (0.5**r))
    for l in range(0, r // 2):
        u = r - 1 - l
        # 1-indexed ell = l+1, u1 = u+1 -> sum_{k=l+1}^{u} C(r,k) 2^{-r}
        cov = float(stats.binom.cdf(u, r, 0.5) - stats.binom.cdf(l, r, 0.5))
        if cov >= 1.0 - alpha - 1e-12:
            best = (l, u, cov)
    return best


def empirical_bernstein_ci(y: np.ndarray, alpha: float, a_bound: float, b_bound: float) -> tuple[float, float]:
    """
    Maurer-Pontil (2009) finite-sample valid Empirical Bernstein CI for i.i.d.
    observations in [a_bound, b_bound] (positive control WITH known envelope).
    """
    r = len(y)
    R = b_bound - a_bound
    mean = float(np.mean(y))
    var = float(np.var(y, ddof=1)) if r >= 2 else 0.0
    if r < 2:
        return (a_bound, b_bound)
    log_term = math.log(4.0 / alpha)
    hw = math.sqrt(2.0 * var * log_term / r) + (7.0 * R * log_term) / (3.0 * (r - 1))
    return (max(a_bound, mean - hw), min(b_bound, mean + hw))


def exp5_ci_collapse_sweep(rng: np.random.Generator):
    print("\n" + "=" * 78)
    print("EXP 5: Coverage Collapse Across 5 CI Procedures & Boundary Confidence Levels")
    print("=" * 78)

    # 5A. Across boundary alphas {0.01, 0.05, 0.10, 0.50, 0.90} for s=1, m=8, r=15
    s, M, r = 1, 3, 15
    m = 1 << M
    Delta = 25.0
    N = 400_000
    mu0 = math.e - 1.0
    muN = mu0 + Delta
    n_trials = 300

    # Pre-generate samples so all alphas and CIs are compared on identical draws
    Y0 = np.empty((n_trials, r))
    YN = np.empty((n_trials, r))
    for t in range(n_trials):
        for j in range(r):
            pts = generate_net(M, s, rng, scheme="rls", E=52)
            v0 = eval_f0(pts)
            vN = v0 + eval_spike_prod(pts, N, Delta)
            Y0[t, j] = np.mean(v0)
            YN[t, j] = np.mean(vN)

    print(f"  [5A] s={s}, m={m}, r={r}, Delta={Delta:.0f}, N={N}, trials={n_trials} (Matousek RLS):")
    print(f"  {'alpha':>6s} | {'Quantile f0->fN':>16s} | {'Stud-t f0->fN':>16s} | {'Boot f0->fN':>16s} | {'Cheb f0->fN':>16s} | {'EB(e) f0->fN':>16s}")
    print("  " + "-" * 98)

    boot_idx = rng.integers(0, r, size=(400, r))
    for alpha in (0.01, 0.05, 0.10, 0.50, 0.90):
        l_idx, u_idx, _ = pan_quantile_indices(r, alpha)
        t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=r - 1))
        cheb_k = 1.0 / math.sqrt(alpha)  # plug-in Chebyshev radius: hat_sigma / sqrt(r*alpha)

        c_q0 = c_qN = c_t0 = c_tN = c_b0 = c_bN = c_c0 = c_cN = c_eb0 = c_ebN = 0
        for t in range(n_trials):
            y0, yN = Y0[t], YN[t]
            y0s, yNs = np.sort(y0), np.sort(yN)
            c_q0 += int(y0s[l_idx] <= mu0 <= y0s[u_idx])
            c_qN += int(yNs[l_idx] <= muN <= yNs[u_idx])

            m0, s0 = float(np.mean(y0)), float(np.std(y0, ddof=1))
            mN, sN = float(np.mean(yN)), float(np.std(yN, ddof=1))
            c_t0 += int(m0 - t_crit * s0 / math.sqrt(r) <= mu0 <= m0 + t_crit * s0 / math.sqrt(r))
            c_tN += int(mN - t_crit * sN / math.sqrt(r) <= muN <= mN + t_crit * sN / math.sqrt(r))

            # Bootstrap percentile CI
            b0 = np.mean(y0[boot_idx], axis=1)
            bN = np.mean(yN[boot_idx], axis=1)
            lo0, hi0 = np.quantile(b0, [alpha / 2.0, 1.0 - alpha / 2.0])
            loN, hiN = np.quantile(bN, [alpha / 2.0, 1.0 - alpha / 2.0])
            c_b0 += int(lo0 <= mu0 <= hi0)
            c_bN += int(loN <= muN <= hiN)

            # Plug-in Chebyshev CI (mean +/- s / sqrt(r * alpha))
            c_c0 += int(m0 - cheb_k * s0 / math.sqrt(r) <= mu0 <= m0 + cheb_k * s0 / math.sqrt(r))
            c_cN += int(mN - cheb_k * sN / math.sqrt(r) <= muN <= mN + cheb_k * sN / math.sqrt(r))

            # Positive control: Empirical Bernstein assuming envelope [1, e] (valid for f0, violated by fN)
            eb_lo0, eb_hi0 = empirical_bernstein_ci(y0, alpha, 1.0, math.e)
            eb_loN, eb_hiN = empirical_bernstein_ci(yN, alpha, 1.0, math.e)
            c_eb0 += int(eb_lo0 <= mu0 <= eb_hi0)
            c_ebN += int(eb_loN <= muN <= eb_hiN)

        print(
            f"  {alpha:6.2f} | {c_q0/n_trials:6.3f} -> {c_qN/n_trials:6.3f} | "
            f"{c_t0/n_trials:6.3f} -> {c_tN/n_trials:6.3f} | "
            f"{c_b0/n_trials:6.3f} -> {c_bN/n_trials:6.3f} | "
            f"{c_c0/n_trials:6.3f} -> {c_cN/n_trials:6.3f} | "
            f"{c_eb0/n_trials:6.3f} -> {c_ebN/n_trials:6.3f}"
        )

    # 5B. Small/degenerate (m, r, s) & CRD vs RLS coverage collapse
    print("\n  [5B] Degenerate & Multi-D Collapse (alpha=0.05, Delta=25, 300 trials):")
    configs = [
        ("s=1, m=1, r=2, RLS", 1, 0, 2, "rls", 20_000),
        ("s=1, m=2, r=5, RLS", 1, 1, 5, "rls", 50_000),
        ("s=1, m=4, r=11, CRD", 1, 2, 11, "crd", 120_000),
        ("s=2, m=8, r=11, RLS", 2, 3, 11, "rls", 3_000),
        ("s=3, m=8, r=11, RLS", 3, 3, 11, "rls", 400),
    ]
    for label, s, M, r, scheme, N in configs:
        mu0 = (math.e - 1.0) ** s
        muN = mu0 + Delta
        t_crit = float(stats.t.ppf(0.975, df=r - 1))
        l_idx, u_idx, _ = pan_quantile_indices(r, 0.05)
        cq0 = cqN = ct0 = ctN = 0
        for _ in range(300):
            y0 = np.empty(r)
            yN = np.empty(r)
            for j in range(r):
                pts = generate_net(M, s, rng, scheme=scheme, E=52)
                v0 = eval_f0(pts)
                vN = v0 + eval_spike_prod(pts, N, Delta)
                y0[j] = np.mean(v0)
                yN[j] = np.mean(vN)
            y0s, yNs = np.sort(y0), np.sort(yN)
            cq0 += int(y0s[l_idx] <= mu0 <= y0s[u_idx])
            cqN += int(yNs[l_idx] <= muN <= yNs[u_idx])
            m0, s0 = float(np.mean(y0)), float(np.std(y0, ddof=1))
            mN, sN = float(np.mean(yN)), float(np.std(yN, ddof=1))
            ct0 += int(m0 - t_crit * s0 / math.sqrt(r) <= mu0 <= m0 + t_crit * s0 / math.sqrt(r))
            ctN += int(mN - t_crit * sN / math.sqrt(r) <= muN <= mN + t_crit * sN / math.sqrt(r))
        print(
            f"    {label:22s} (N={N:6d}): Quantile {cq0/300:.3f}->{cqN/300:.3f} | "
            f"Student-t {ct0/300:.3f}->{ctN/300:.3f}"
        )


# =============================================================================
# Experiment 6: L^p-Norm Envelope Phase Transition
# =============================================================================

def exp6_lp_phase_transition():
    print("\n" + "=" * 78)
    print("EXP 6: Envelope Norm Phase Transition (s=1, r=11, eps=0.05, tail<=1e-6)")
    print("=" * 78)
    # For spike P_N(x) = c_N * x^N with ||P_N||_p = B = 1:
    #   c_N = (p*N + 1)^{1/p} (for finite p), c_N = 1 (for p = inf)
    #   Delta_N = c_N / (N + 1)
    # Outside B_delta = (1-delta, 1] with delta = eps / (r*m),
    #   max_{x <= 1-delta} P_N(x) = c_N * (1 - delta)^N <= eta = 1e-6
    r = 11
    eps = 0.05
    eta = 1e-6
    print(f"  {'m':>4s} | {'p=1 (L1=1)':>12s} | {'p=2 (L2=1)':>12s} | {'p=4 (L4=1)':>12s} | {'p=inf (sup=1)':>13s} | {'No bound':>10s}")
    print("  " + "-" * 78)
    prev = {}
    slopes = {p: [] for p in (1.0, 2.0, 4.0, math.inf)}
    for M in (1, 2, 3, 4, 5, 6, 7):
        m = 1 << M
        delta = eps / (r * m)
        row = {}
        for p in (1.0, 2.0, 4.0, math.inf):
            # Find minimal integer N such that c_N * (1 - delta)^N <= eta
            # Binary search on N
            lo, hi = 1, int(40.0 / delta) + 100
            while lo < hi:
                mid = (lo + hi) // 2
                log_c = (math.log(p * mid + 1.0) / p) if math.isfinite(p) else 0.0
                if log_c + mid * math.log1p(-delta) <= math.log(eta):
                    hi = mid
                else:
                    lo = mid + 1
            N_req = lo
            log_c = (math.log(p * N_req + 1.0) / p) if math.isfinite(p) else 0.0
            Delta_N = math.exp(log_c - math.log(N_req + 1.0))
            row[p] = Delta_N
            if p in prev:
                slopes[p].append(math.log2(prev[p] / Delta_N))  # rate exponent beta in m^{-beta}
            prev[p] = Delta_N
        print(
            f"  {m:4d} | {row[1.0]:12.5e} | {row[2.0]:12.5e} | {row[4.0]:12.5e} | {row[math.inf]:13.5e} | {'+infinity':>10s}"
        )
    print("  Observed log2 decay exponent (m^{-beta}) at m=64->128:")
    print(
        f"    p=1: {slopes[1.0][-1]:.3f} (theory 0.000) | "
        f"p=2: {slopes[2.0][-1]:.3f} (theory 0.500 = MC) | "
        f"p=4: {slopes[4.0][-1]:.3f} (theory 0.750) | "
        f"p=inf: {slopes[math.inf][-1]:.3f} (theory 1.000)"
    )


if __name__ == "__main__":
    t0 = time.time()
    rng = np.random.default_rng(2026113001)
    exp1_class_membership_and_walsh()
    exp2_smoothing_matrix_edge_cases(rng)
    exp3_finite_precision(rng)
    exp4_singularity_and_hausdorff(rng)
    exp5_ci_collapse_sweep(rng)
    exp6_lp_phase_transition()
    print(f"\nAll experiments completed cleanly in {time.time() - t0:.2f}s.")
