"""Weights of irreducible representations of simple Lie algebras, and searches
for Hodge cocharacters of their real forms. Pure Python: GAP is not needed.

Usage:
    from gap_weights import weights_of_irrep

    rep = weights_of_irrep("F", 4, [1, 0, 0, 0])
    rep.dim            # dimension (Weyl's formula)
    rep.weights        # list of (weight tuple, multiplicity), all weights
    rep.dominant       # list of (weight tuple, multiplicity), dominant only
    rep.cartan         # Cartan matrix in GAP's node numbering

Weights are Dynkin labels <mu, alpha_i^vee> in GAP's node numbering (Bourbaki's,
except for F4). The GAP-based versions of these computations, kept for
cross-checking, are in gap_reference.py.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from itertools import product
import math

@dataclass
class Representation:
    type: str
    rank: int
    highest_weight: tuple[int, ...]
    dim: int
    cartan: list[list[int]] = field(default_factory=list)
    dominant: list[tuple[tuple[int, ...], int]] = field(default_factory=list)
    weights: list[tuple[tuple[int, ...], int]] = field(default_factory=list)

    def pairing_values(self, k: list[int] | tuple[int, ...]) -> Counter:
        """Distribution of <mu, l> over all weights, counted with multiplicity.

        k gives the cocharacter in the simple coroot basis, l = sum_i k_i alpha_i^vee
        (GAP's node order), so <mu, l> = sum_i m_i k_i for mu with Dynkin labels m.
        For a Hodge cocharacter, the keys are the values p - q and the counts are
        the Hodge numbers.
        """
        if len(k) != self.rank:
            raise ValueError(f"k must have length {self.rank}")
        dist: Counter = Counter()
        for mu, mult in self.weights:
            dist[sum(m * ki for m, ki in zip(mu, k))] += mult
        return dist


def _inverse_cartan_transpose(cartan: list[list[int]]) -> tuple[tuple[Fraction, ...], ...]:
    """Exact inverse of C^T, where row i of GAP's Cartan matrix C holds the Dynkin
    labels of alpha_i. Then mu = sum_i c_i alpha_i has Dynkin labels m = C^T c,
    so c = (C^T)^{-1} m. Entry [i][k] is the coefficient of alpha_i in the
    fundamental weight varpi_k.

    Cached per Cartan matrix (the result is an immutable tuple of tuples, so the
    cached copy cannot be changed by a caller). For A-D in GAP's numbering it is
    written down from the closed formulas (_classical_inverse_cartan); otherwise,
    and for E, F, G, it is computed by Gauss-Jordan elimination over the rationals.
    """
    return _inverse_cartan_cached(tuple(tuple(int(x) for x in row) for row in cartan))


@lru_cache(maxsize=None)
def _inverse_cartan_cached(key: tuple[tuple[int, ...], ...]) -> tuple[tuple[Fraction, ...], ...]:
    r = len(key)
    for fam in "ABCD":
        if r >= _MIN_GAP_RANK[fam] and key == tuple(map(tuple, _gap_cartan(fam, r))):
            return _classical_inverse_cartan(fam, r)
    # augmented matrix [C^T | I], Gauss-Jordan over the rationals
    M = [[Fraction(key[j][i]) for j in range(r)] +
         [Fraction(int(i == j)) for j in range(r)] for i in range(r)]
    for col in range(r):
        piv = next(i for i in range(col, r) if M[i][col] != 0)
        M[col], M[piv] = M[piv], M[col]
        pv = M[col][col]
        M[col] = [x / pv for x in M[col]]
        for i in range(r):
            if i != col and M[i][col] != 0:
                f = M[i][col]
                M[i] = [a - f * b for a, b in zip(M[i], M[col])]
    return tuple(tuple(row[r:]) for row in M)


def _classical_inverse_cartan(fam: str, n: int) -> tuple[tuple[Fraction, ...], ...]:
    """(C^T)^{-1} for A_n, B_n, C_n, D_n (Bourbaki = GAP numbering): entry [i][k]
    is the coefficient of alpha_i in varpi_k (Bourbaki, Plates I-IV). 1-based:
        A_n: min(i,k) (n+1 - max(i,k)) / (n+1)
        B_n: min(i,k)                          for k < n
             i/2                               for k = n (spin weight)
        C_n: min(i,k) for i < n,  k/2 for i = n
        D_n: k <= n-2:  min(i,k) for i <= n-2,  k/2 for i = n-1, n
             k = n-1:   i/2 for i <= n-2,  n/4 for i = n-1,  (n-2)/4 for i = n
             k = n:     i/2 for i <= n-2,  (n-2)/4 for i = n-1,  n/4 for i = n
    """
    def coeff(i: int, k: int) -> Fraction:
        if fam == "A":
            return Fraction(min(i, k) * (n + 1 - max(i, k)), n + 1)
        if fam == "B":
            return Fraction(i, 2) if k == n else Fraction(min(i, k))
        if fam == "C":
            return Fraction(k, 2) if i == n else Fraction(min(i, k))
        if fam == "D":
            if k <= n - 2:
                return Fraction(k, 2) if i >= n - 1 else Fraction(min(i, k))
            if i <= n - 2:
                return Fraction(i, 2)
            return Fraction(n, 4) if i == k else Fraction(n - 2, 4)
        raise ValueError(f"not a classical type: {fam}")

    return tuple(tuple(coeff(i, k) for k in range(1, n + 1)) for i in range(1, n + 1))


def _root_coords(mu: tuple[int, ...], inv) -> list[Fraction]:
    """Coefficients c_i of mu = sum_i c_i alpha_i, i.e. c_i = <mu, varpi_i^vee>.
    c_i = sum_k inv[i][k] mu_k, summed only over the k with mu_k != 0, so a
    weight with few nonzero labels costs O(rank) rather than O(rank^2)."""
    nz = [(k, m) for k, m in enumerate(mu) if m]
    return [sum((row[k] * m for k, m in nz), Fraction(0)) for row in inv]


def _greedy_node_order(weights_d: list[tuple[list[int], int]], r: int) -> list[int]:
    """Order the nodes so that weights get their eigenvalue fixed as early as
    possible: repeatedly pick the node that completes the most weights (counted
    with multiplicity), i.e. weights whose support {j : d_j > 0} is then assigned."""
    supports = [({j for j in range(r) if d[j]}, mult) for d, mult in weights_d]
    assigned: set[int] = set()
    order = []
    while len(order) < r:
        def score(j):
            done = assigned | {j}
            return sum(m for s, m in supports if s and s <= done and not s <= assigned)
        j = max((j for j in range(r) if j not in assigned), key=lambda j: (score(j), -j))
        order.append(j)
        assigned.add(j)
    return order


def _pruned_b(w: int, choices: list[list[int]], lam_coords: list[Fraction],
              weights_d: list[tuple[list[int], int]], expected: Counter,
              order: list[int]):
    """Yield every b (one value per node from choices) with l_phi(lambda) = w whose
    eigenvalue multiplicities on the weights are exactly `expected`.

    Given l_phi(lambda) = w, a weight mu with lambda - mu = sum_j d_j alpha_j has
    eigenvalue w - sum_j d_j b_j. Nodes are assigned in `order`; a branch is cut as
    soon as (a) a completed weight has an eigenvalue not in `expected`, or pushes a
    count over its Hodge number, (b) some unfinished weight can no longer reach any
    allowed eigenvalue, (c) l_phi(lambda) can no longer reach w, either because it
    is out of range or because it is in the wrong residue class (see below), or (d)
    counting the unfinished weights shows some Hodge number can no longer come out
    exact.

    For (c): l_phi(lambda) = sum_j c_j b_j, where c_j are lambda's root coordinates
    (possibly fractions) and each b_j lies in r_j + 4Z for a fixed r_j. So the part
    from the unassigned nodes lies in sum_j c_j r_j + 4 g Z, with g the gcd of
    their c_j, and the branch is cut when w - (assigned part) is not in that set.

    For (b) and (d), each unfinished weight gets the set of eigenvalues in
    `expected` it can still reach: those within the range the remaining b_j allow,
    and in the right class mod 4 (every choice for node j is = 2 eps_j mod 4, so
    the remaining part of sum_j d_j b_j has a known residue mod 4). (d) cuts when
    the weights forced to a single value v, plus those already completed at v,
    exceed the Hodge number for v, or when every weight that could still end at v
    is too few to reach it.
    """
    r = len(order)
    n_w = len(weights_d)
    pos_of = {j: k for k, j in enumerate(order)}
    cmin = [min(c) for c in choices]
    cmax = [max(c) for c in choices]

    counts: Counter = Counter()
    complete_at: list[list[int]] = [[] for _ in range(r)]
    done_pos = [-1] * n_w
    for idx, (d, mult) in enumerate(weights_d):
        supp = [pos_of[j] for j in range(r) if d[j]]
        if supp:
            done_pos[idx] = max(supp)
            complete_at[done_pos[idx]].append(idx)
        else:                                   # mu = lambda: eigenvalue w
            counts[w] += mult
    if any(counts[v] > expected.get(v, 0) for v in counts):
        return
    pending = [[idx for idx in range(n_w) if done_pos[idx] > k] for k in range(r)]
    touch = [[(idx, d[j]) for idx, (d, _) in enumerate(weights_d) if d[j]]
             for j in range(r)]

    # rest_min[k][idx], rest_max[k][idx]: range of sum_{positions >= k} d_j b_j;
    # rest_mod[k][idx]: its residue mod 4 (all choices for node j agree mod 4)
    rest_min = [[0] * n_w for _ in range(r + 1)]
    rest_max = [[0] * n_w for _ in range(r + 1)]
    rest_mod = [[0] * n_w for _ in range(r + 1)]
    lam_lo = [Fraction(0)] * (r + 1)
    lam_hi = [Fraction(0)] * (r + 1)
    for k in range(r - 1, -1, -1):
        j = order[k]
        cres = choices[j][0] % 4
        for idx, (d, _) in enumerate(weights_d):
            rest_min[k][idx] = rest_min[k + 1][idx] + d[j] * cmin[j]
            rest_max[k][idx] = rest_max[k + 1][idx] + d[j] * cmax[j]
            rest_mod[k][idx] = (rest_mod[k + 1][idx] + d[j] * cres) % 4
        lam_lo[k] = lam_lo[k + 1] + min(lam_coords[j] * cmin[j], lam_coords[j] * cmax[j])
        lam_hi[k] = lam_hi[k + 1] + max(lam_coords[j] * cmin[j], lam_coords[j] * cmax[j])

    # l_phi(lambda) from the positions >= k lies in lam_fix[k] + 4 lam_gcd[k] Z,
    # where lam_fix[k] = sum c_j r_j and lam_gcd[k] = gcd of the c_j (as rationals)
    lam_fix = [Fraction(0)] * (r + 1)
    lam_gcd = [Fraction(0)] * (r + 1)
    for k in range(r - 1, -1, -1):
        j = order[k]
        lam_fix[k] = lam_fix[k + 1] + lam_coords[j] * (choices[j][0] % 4)
        a, c = lam_gcd[k + 1], Fraction(lam_coords[j])
        den = math.lcm(a.denominator, c.denominator)
        lam_gcd[k] = Fraction(math.gcd(int(a * den), int(c * den)), den)

    b = [0] * r
    s = [0] * n_w                               # sum_{assigned j} d_j b_j per weight
    lam = [Fraction(0)]
    exp_vals = sorted(expected)

    def lam_ok(k_rest: int) -> bool:
        """Can the nodes at positions >= k_rest still make l_phi(lambda) = w, mod 4g?"""
        gap = w - lam[0] - lam_fix[k_rest]
        if lam_gcd[k_rest] == 0:
            return gap == 0
        return (gap / (4 * lam_gcd[k_rest])).denominator == 1

    def feasible(pend: list[int], k_rest: int) -> bool:
        """Checks (b) and (d) for the unfinished weights pend, whose remaining
        nodes are the positions >= k_rest."""
        forced: Counter = Counter()
        possible: Counter = Counter()
        rmin, rmax, rmod = rest_min[k_rest], rest_max[k_rest], rest_mod[k_rest]
        for idx in pend:
            base = w - s[idx]
            lo, hi = base - rmax[idx], base - rmin[idx]
            cls = (base - rmod[idx]) % 4
            m = weights_d[idx][1]
            reach = [v for v in exp_vals if lo <= v <= hi and v % 4 == cls]
            if not reach:
                return False
            if len(reach) == 1:
                forced[reach[0]] += m
            for v in reach:
                possible[v] += m
        for v in exp_vals:
            if counts[v] + forced[v] > expected[v]:
                return False
            if counts[v] + possible[v] < expected[v]:
                return False
        return True

    if not lam_ok(0) or not feasible([idx for idx in range(n_w) if done_pos[idx] >= 0], 0):
        return

    def dfs(k: int):
        if k == r:
            if lam[0] == w:
                yield tuple(b)
            return
        j = order[k]
        for val in choices[j]:
            b[j] = val
            for idx, dj in touch[j]:
                s[idx] += dj * val
            lam[0] += val * lam_coords[j]
            added = []
            ok = lam_lo[k + 1] <= w - lam[0] <= lam_hi[k + 1] and lam_ok(k + 1)
            if ok:
                for idx in complete_at[k]:
                    v, m = w - s[idx], weights_d[idx][1]
                    counts[v] += m
                    added.append((v, m))
                    if counts[v] > expected.get(v, 0):
                        ok = False
                        break
            if ok:
                ok = feasible(pending[k], k + 1)
            if ok:
                yield from dfs(k + 1)
            for v, m in added:
                counts[v] -= m
            lam[0] -= val * lam_coords[j]
            for idx, dj in touch[j]:
                s[idx] -= dj * val
        b[j] = 0

    yield from dfs(0)


def _cocharacter_search(w: int, rep: Representation, hodgeNums: list[int],
                        colorings, prune: bool = True, all_cochars: bool = False) -> list[dict]:
    """Shared search. colorings yields (p, real_form_name, eps) triples.

    For each coloring, look at b with |b_i| <= top - bottom and b_i = 2*eps_i
    (mod 4) and l_phi(lambda) = top, where l_phi = sum_i b_i varpi_i^vee, and
    record the l_phi-eigenvalues on all weights of rep.

    Here top and bottom are the largest and smallest eigenvalues p - q with
    h^{p,q} != 0. Normally top = w and bottom = -w, but leading and trailing zero
    Hodge numbers lower top: [0, 1, 21, 1, 0] in weight 4 (a cubic fourfold) has
    eigenvalues 2, 0, -2 only, exactly like [1, 21, 1] in weight 2, so lambda,
    the top weight, must have eigenvalue 2, not 4. Every eigenvalue lies in
    [bottom, top] and b_i is a difference of two of them, which gives the bound.

    prune=True (default): return only the b whose eigenvalues give exactly
    hodgeNums, found by a pruned search (_pruned_b) that stays fast at high rank.
    prune=False: try every b (the number grows exponentially with the rank) and
    return all with l_phi(lambda) = top, matching or not.
    """
    if len(hodgeNums) != w + 1:
        raise ValueError(f"hodgeNums must have w + 1 = {w + 1} entries")
    if sum(hodgeNums) != rep.dim:
        print(f"warning: sum(hodgeNums) = {sum(hodgeNums)} != dim V = {rep.dim}")

    expected = Counter({w - 2 * k: h for k, h in enumerate(hodgeNums) if h})
    if not expected:
        raise ValueError("all Hodge numbers are 0")
    top, bottom = max(expected), min(expected)   # = w, -w unless some h^{w-k,k} = 0
    bound = top - bottom
    inv = _inverse_cartan_transpose(rep.cartan)
    lam_coords = _root_coords(rep.highest_weight, inv)

    if prune:
        weights_d = []
        for mu, mult in rep.weights:
            d = [lc - c for lc, c in zip(lam_coords, _root_coords(mu, inv))]
            if any(x.denominator != 1 or x < 0 for x in d):
                raise RuntimeError(f"lambda - mu is not a sum of positive roots for mu = {mu}")
            weights_d.append(([int(x) for x in d], mult))
        order = _greedy_node_order(weights_d, rep.rank)
        hodge = {v: expected[v] for v in sorted(expected, reverse=True)}
        results = []
        for p, name, eps in colorings:
            choices = [[b for b in range(-bound, bound + 1) if (b - 2 * e) % 4 == 0]
                       for e in eps]
            gen = _pruned_b(top, choices, lam_coords, weights_d, expected, order)
            if not all_cochars:
                # stop at the first match: take it straight from the generator
                # (sorted(gen) would first run the whole search)
                first = next(gen, None)
                if first is not None:
                    return [{"p": p, "real_form": name, "b": first, "hodge": dict(hodge),
                             "matches_hodge": True}]
                continue
            for b in sorted(gen):
                results.append({"p": p, "real_form": name, "b": b, "hodge": dict(hodge),
                                "matches_hodge": True})
        return results

    weight_coords = [(_root_coords(mu, inv), mult) for mu, mult in rep.weights]
    results = []
    for p, name, eps in colorings:
        # allowed values of b_i: |b_i| <= top - bottom and b_i = 2 eps_i (mod 4)
        choices = [[b for b in range(-bound, bound + 1) if (b - 2 * e) % 4 == 0]
                   for e in eps]
        for b in product(*choices):
            if sum(bi * ci for bi, ci in zip(b, lam_coords)) != top:
                continue
            dist: Counter = Counter()
            for coords, mult in weight_coords:
                dist[sum(bi * ci for bi, ci in zip(b, coords))] += mult
            hodge = {int(k) if k.denominator == 1 else k: v
                     for k, v in sorted(dist.items(), reverse=True)}
            results.append({"p": p, "real_form": name, "b": b, "hodge": hodge,
                            "matches_hodge": dist == expected})
    return results
     

def vogan_coloring_su(p: int, r: int) -> list[int]:
    """Standard Vogan diagram coloring of su(p, q), p + q = r + 1, on A_r.

    Only the simple root alpha_p is painted (noncompact): eps_p = 1, all others 0.
    """
    if not 1 <= p <= r:
        raise ValueError(f"p must be in 1..{r} for su(p, q) with p + q = {r + 1}")
    return [1 if i == p else 0 for i in range(1, r + 1)]


def su_pq_cocharacters(w: int, rep: Representation,
                       hodgeNums: list[int], prune: bool = True) -> list[dict]:
    """Search for cocharacters l_phi = sum_i b_i varpi_i^vee of su(p, q) with l_phi(lambda) = w,
    for every real form su(p, q), p = 1..r, p + q = r + 1.

    The b_i range over the integers with |b_i| <= 2w and b_i = 2*eps_i (mod 4),
    where eps is the standard Vogan coloring of su(p, q) (only alpha_p painted).
    Here varpi_i^vee are the fundamental coweights, so alpha_i(l_phi) = b_i, and
    l_phi(mu) = sum_i b_i c_i where mu = sum_i c_i alpha_i.

    rep       : a type-A Representation from gap_weights, rank r, so p + q = r + 1.
    hodgeNums : [h^{w,0}, h^{w-1,1}, ..., h^{0,w}]; h^{w-k,k} is the expected
                multiplicity of the l_phi-eigenvalue w - 2k on V.

    Returns one dict per cocharacter with l_phi(lambda) = w:
        p             the real form su(p, r + 1 - p)
        real_form     its name, e.g. "su(2,2)"
        b             tuple of the b_i (GAP node order)
        hodge         the Hodge numbers l_phi actually gives, as a dict
                      {eigenvalue: multiplicity} over all weights of rep
        matches_hodge whether those agree with hodgeNums
    """
    if rep.type != "A":
        raise ValueError(f"su(p, q) is a real form of type A, got {rep.type}")
    r = rep.rank
    colorings = ((p, f"su({p},{r + 1 - p})", vogan_coloring_su(p, r))
                 for p in range(1, r + 1))
    return _cocharacter_search(w, rep, hodgeNums, colorings, prune)


def vogan_coloring_so_odd(p: int, n: int) -> list[int]:
    """Standard Vogan diagram coloring of so(2p, 2q+1), p + q = n, on B_n.

    Bourbaki numbering (which is GAP's for B_n): alpha_1, ..., alpha_{n-1} long,
    alpha_n short. For 1 <= p <= n only alpha_p is painted; p = n paints the short
    root and gives so(2n, 1). p = 0 is the compact form so(2n+1): nothing painted.
    """
    if not 0 <= p <= n:
        raise ValueError(f"p must be in 0..{n} for so(2p, 2q+1) with p + q = {n}")
    return [1 if i == p else 0 for i in range(1, n + 1)]


def so_odd_cocharacters(w: int, rep: Representation,
                        hodgeNums: list[int], prune: bool = True) -> list[dict]:
    """Search for cocharacters l_phi = sum_i b_i varpi_i^vee of so(2p, 2q+1) with
    l_phi(lambda) = w, for every real form so(2p, 2q+1) of B_n, p + q = n, 0 <= p <= n.

    The b_i range over the integers with |b_i| <= 2w and b_i = 2*eps_i (mod 4),
    where eps is the standard Vogan coloring (only alpha_p painted; nothing for p = 0).
    Arguments and return value are as in su_pq_cocharacters; "real_form" is
    e.g. "so(4,3)". For spin representations l_phi(lambda) can be a half-integer,
    in which case it never equals w.
    """
    if rep.type != "B":
        raise ValueError(f"so(2p, 2q+1) is a real form of type B, got {rep.type}")
    n = rep.rank
    # check GAP's numbering: alpha_n is the short root, so <alpha_{n-1}, alpha_n^vee> = -2
    if n >= 2 and rep.cartan[n - 2][n - 1] != -2:
        raise RuntimeError(f"unexpected Cartan matrix for B{n}: {rep.cartan}")
    colorings = ((p, f"so({2 * p},{2 * (n - p) + 1})", vogan_coloring_so_odd(p, n))
                 for p in range(0, n + 1))
    return _cocharacter_search(w, rep, hodgeNums, colorings, prune)


def vogan_coloring_sp_pq(p: int, n: int) -> list[int]:
    """Standard Vogan diagram coloring of sp(p, q), p + q = n, on C_n.

    Bourbaki numbering (which is GAP's for C_n): alpha_1, ..., alpha_{n-1} short,
    alpha_n = 2e_n long. For 1 <= p <= n-1 only alpha_p is painted; the compact
    part is then sp(p) + sp(q). p = 0 is the compact form sp(n): nothing painted.
    (Painting the long root alpha_n gives sp(n, R), not an sp(p, q), so p = n is
    not allowed; sp(n, 0) is sp(0, n), i.e. p = 0.)
    """
    if not 0 <= p <= n - 1:
        raise ValueError(f"p must be in 0..{n - 1} for sp(p, q) with p + q = {n}")
    return [1 if i == p else 0 for i in range(1, n + 1)]


def sp_pq_cocharacters(w: int, rep: Representation,
                       hodgeNums: list[int], prune: bool = True) -> list[dict]:
    """Search for cocharacters l_phi = sum_i b_i varpi_i^vee of sp(p, q) with
    l_phi(lambda) = w, for every real form sp(p, q) of C_n, p + q = n, 0 <= p <= n-1.

    The b_i range over the integers with |b_i| <= 2w and b_i = 2*eps_i (mod 4),
    where eps is the standard Vogan coloring (only alpha_p painted; nothing for p = 0).
    Arguments and return value are as in su_pq_cocharacters; "real_form" is
    e.g. "sp(1,2)".
    """
    if rep.type != "C":
        raise ValueError(f"sp(p, q) is a real form of type C, got {rep.type}")
    n = rep.rank
    # check GAP's numbering: alpha_n is the long root, so <alpha_n, alpha_{n-1}^vee> = -2
    if n >= 2 and rep.cartan[n - 1][n - 2] != -2:
        raise RuntimeError(f"unexpected Cartan matrix for C{n}: {rep.cartan}")
    colorings = ((p, f"sp({p},{n - p})", vogan_coloring_sp_pq(p, n))
                 for p in range(0, n))
    return _cocharacter_search(w, rep, hodgeNums, colorings, prune)


def vogan_coloring_so_even(p: int, n: int) -> list[int]:
    """Standard Vogan diagram coloring of so(2p, 2q), p + q = n, on D_n (n >= 4).

    Bourbaki numbering (which is GAP's for D_n): alpha_i = e_i - e_{i+1} for i < n,
    alpha_n = e_{n-1} + e_n; the fork is at alpha_{n-2}.
      p = 0            compact so(2n): nothing painted.
      1 <= p <= n-2    only alpha_p painted; compact part so(2p) + so(2q).
      p = n-1          so(2n-2, 2): alpha_{n-1} and alpha_n both painted, which
                       makes the noncompact roots exactly +-e_k +- e_n. (No single
                       painted node gives this form; it is isomorphic to p = 1.)
    Painting just one of alpha_{n-1}, alpha_n gives so*(2n), which is not of this family.
    """
    if not 0 <= p <= n - 1:
        raise ValueError(f"p must be in 0..{n - 1} for so(2p, 2q) with p + q = {n}")
    if p == n - 1:
        return [1 if i >= n - 1 else 0 for i in range(1, n + 1)]
    return [1 if i == p else 0 for i in range(1, n + 1)]


def so_even_cocharacters(w: int, rep: Representation,
                         hodgeNums: list[int], prune: bool = True) -> list[dict]:
    """Search for cocharacters l_phi = sum_i b_i varpi_i^vee of so(2p, 2q) with
    l_phi(lambda) = w, for every real form so(2p, 2q) of D_n, p + q = n, 0 <= p <= n-1.

    The b_i range over the integers with |b_i| <= 2w and b_i = 2*eps_i (mod 4),
    where eps is the standard Vogan coloring (see vogan_coloring_so_even).
    Arguments and return value are as in su_pq_cocharacters; "real_form" is
    e.g. "so(4,6)".
    """
    if rep.type != "D":
        raise ValueError(f"so(2p, 2q) is a real form of type D, got {rep.type}")
    n = rep.rank
    # check GAP's numbering: fork at alpha_{n-2}, joined to alpha_{n-1} and alpha_n
    C = rep.cartan
    if not (C[n - 3][n - 2] == C[n - 3][n - 1] == -1 and C[n - 2][n - 1] == 0
            and C[n - 4 if n > 4 else 0][n - 3] == -1):
        raise RuntimeError(f"unexpected Cartan matrix for D{n}: {C}")
    colorings = ((p, f"so({2 * p},{2 * (n - p)})", vogan_coloring_so_even(p, n))
                 for p in range(0, n))
    return _cocharacter_search(w, rep, hodgeNums, colorings, prune)


def vogan_coloring_sp_real(n: int) -> list[int]:
    """Standard Vogan diagram coloring of sp(n, R) on C_n: only the long simple root
    alpha_n = 2e_n is painted (Bourbaki numbering, which is GAP's for C_n). Every
    e_k - e_l is then compact and every e_k + e_l, 2e_k noncompact, so the maximal
    compact subalgebra is u(n)."""
    return [1 if i == n else 0 for i in range(1, n + 1)]


def sp_real_cocharacters(w: int, rep: Representation,
                         hodgeNums: list[int], prune: bool = True) -> list[dict]:
    """Search for cocharacters l_phi = sum_i b_i varpi_i^vee of sp(r, R) with
    l_phi(lambda) = w, where r is the rank of rep (type C_r).

    The b_i range over the integers with |b_i| <= 2w and b_i = 2*eps_i (mod 4),
    where eps is the standard Vogan coloring (only the long root alpha_r painted;
    see vogan_coloring_sp_real). Arguments and return value are as in
    su_pq_cocharacters ("p" is None, "real_form" is e.g. "sp(3,R)").
    """
    if rep.type != "C":
        raise ValueError(f"sp(r, R) is a real form of type C, got {rep.type}")
    n = rep.rank
    # check GAP's numbering: alpha_n is the long root, so <alpha_n, alpha_{n-1}^vee> = -2
    if n >= 2 and rep.cartan[n - 1][n - 2] != -2:
        raise RuntimeError(f"unexpected Cartan matrix for C{n}: {rep.cartan}")
    colorings = [(None, f"sp({n},R)", vogan_coloring_sp_real(n))]
    return _cocharacter_search(w, rep, hodgeNums, colorings, prune)


def vogan_coloring_so_star(n: int) -> list[int]:
    """Standard Vogan diagram coloring of so*(2n) on D_n (n >= 4): only the fork node
    alpha_n = e_{n-1} + e_n is painted (Bourbaki numbering, which is GAP's for D_n).
    Every e_k - e_l is then compact and every e_k + e_l noncompact, so the maximal
    compact subalgebra is u(n). Painting alpha_{n-1} instead gives the same real form."""
    return [1 if i == n else 0 for i in range(1, n + 1)]


def so_star_cocharacters(w: int, rep: Representation,
                         hodgeNums: list[int], prune: bool = True) -> list[dict]:
    """Search for cocharacters l_phi = sum_i b_i varpi_i^vee of so*(2r) with
    l_phi(lambda) = w, where r is the rank of rep (type D_r, r >= 4).

    The b_i range over the integers with |b_i| <= 2w and b_i = 2*eps_i (mod 4),
    where eps is the standard Vogan coloring (only alpha_r painted; see
    vogan_coloring_so_star). Arguments and return value are as in
    su_pq_cocharacters ("p" is None, "real_form" is e.g. "so*(8)").
    """
    if rep.type != "D":
        raise ValueError(f"so*(2r) is a real form of type D, got {rep.type}")
    n = rep.rank
    # check GAP's numbering: fork at alpha_{n-2}, joined to alpha_{n-1} and alpha_n
    C = rep.cartan
    if not (C[n - 3][n - 2] == C[n - 3][n - 1] == -1 and C[n - 2][n - 1] == 0
            and C[n - 4 if n > 4 else 0][n - 3] == -1):
        raise RuntimeError(f"unexpected Cartan matrix for D{n}: {C}")
    colorings = [(None, f"so*({2 * n})", vogan_coloring_so_star(n))]
    return _cocharacter_search(w, rep, hodgeNums, colorings, prune)


# ---------------------------------------------------------------------------
# Exceptional real forms (inner / equal-rank ones).
#
# Paintings are given in Bourbaki numbering and translated to GAP's numbering.
# GAP agrees with Bourbaki for E6, E7, E8 and G2. For F4 GAP's chain is
# a2 - a4 => a3 - a1, so Bourbaki (b1, b2, b3, b4) = GAP nodes (2, 4, 3, 1).
# ---------------------------------------------------------------------------

def _bourbaki_cartan(type_: str, n: int) -> list[list[int]]:
    """Bourbaki Cartan matrix, in GAP's convention: row i = Dynkin labels of alpha_i,
    i.e. C[i][j] = <alpha_i, alpha_j^vee> (1-indexed nodes, 0-indexed matrix)."""
    C = [[2 if i == j else 0 for j in range(n)] for i in range(n)]

    def bond(i, j, cij=-1, cji=-1):
        C[i - 1][j - 1], C[j - 1][i - 1] = cij, cji

    if type_ == "A":
        for i in range(1, n):
            bond(i, i + 1)
    elif type_ == "B":                                   # alpha_n short
        for i in range(1, n - 1):
            bond(i, i + 1)
        if n >= 2:
            bond(n - 1, n, -2, -1)
    elif type_ == "C":                                   # alpha_n long
        for i in range(1, n - 1):
            bond(i, i + 1)
        if n >= 2:
            bond(n - 1, n, -1, -2)
    elif type_ == "D":                                   # fork at alpha_{n-2}
        for i in range(1, n - 1):
            bond(i, i + 1)
        bond(n - 2, n)
    elif type_ == "E":
        bond(1, 3); bond(2, 4)
        for i in range(3, n):
            bond(i, i + 1)
    elif type_ == "F":
        bond(1, 2); bond(2, 3, -2, -1); bond(3, 4)      # alpha_1, alpha_2 long
    elif type_ == "G":
        bond(1, 2, -1, -3)                               # alpha_1 short
    else:
        raise ValueError(type_)
    return C


# GAP node of Bourbaki node i is _GAP_NODE[type][i - 1]
_GAP_NODE = {("E", 6): [1, 2, 3, 4, 5, 6],
             ("E", 7): [1, 2, 3, 4, 5, 6, 7],
             ("E", 8): [1, 2, 3, 4, 5, 6, 7, 8],
             ("F", 4): [2, 4, 3, 1],
             ("G", 2): [1, 2]}

# name: (type, rank, real form, painted Bourbaki nodes, maximal compact subalgebra)
EXCEPTIONAL_FORMS = {
    "EII":   ("E", 6, "e6(2)",   [2], "su(6)+su(2)"),
    "EIII":  ("E", 6, "e6(-14)", [1], "so(10)+R"),
    "EV":    ("E", 7, "e7(7)",   [2], "su(8)"),
    "EVI":   ("E", 7, "e7(-5)",  [1], "so(12)+su(2)"),
    "EVII":  ("E", 7, "e7(-25)", [7], "e6+R"),
    "EVIII": ("E", 8, "e8(8)",   [1], "so(16)"),
    "EIX":   ("E", 8, "e8(-24)", [8], "e7+su(2)"),
    "FI":    ("F", 4, "f4(4)",   [1], "sp(3)+su(2)"),
    "FII":   ("F", 4, "f4(-20)", [4], "so(9)"),
    "G":     ("G", 2, "g2(2)",   [2], "su(2)+su(2)"),
}


def vogan_coloring_exceptional(name: str) -> list[int]:
    """Standard Vogan coloring eps of an exceptional real form, in GAP node order."""
    type_, n, _, painted, _ = EXCEPTIONAL_FORMS[name]
    gap_painted = {_GAP_NODE[(type_, n)][i - 1] for i in painted}
    return [1 if i in gap_painted else 0 for i in range(1, n + 1)]


def _exceptional_cocharacters(name: str, w: int, rep: Representation,
                              hodgeNums: list[int], prune: bool = True) -> list[dict]:
    type_, n, form, painted, K = EXCEPTIONAL_FORMS[name]
    if (rep.type, rep.rank) != (type_, n):
        raise ValueError(f"{name} is a real form of {type_}{n}, got {rep.type}{rep.rank}")
    # check that GAP's Cartan matrix, renumbered to Bourbaki order, is Bourbaki's
    g = _GAP_NODE[(type_, n)]
    permuted = [[rep.cartan[g[i] - 1][g[j] - 1] for j in range(n)] for i in range(n)]
    if permuted != _bourbaki_cartan(type_, n):
        raise RuntimeError(f"unexpected Cartan matrix for {type_}{n}: {rep.cartan}")
    colorings = [(None, f"{name} = {form}", vogan_coloring_exceptional(name))]
    results = _cocharacter_search(w, rep, hodgeNums, colorings, prune)
    for res in results:
        res["b_bourbaki"] = tuple(res["b"][g[i] - 1] for i in range(n))
    return results


_EXC_DOC = """Search for cocharacters l_phi = sum_i b_i varpi_i^vee of {name} = {form}
    (maximal compact {K}) with l_phi(lambda) = w.

    Standard Vogan coloring: Bourbaki node(s) {painted} painted. The b_i range over
    the integers with |b_i| <= 2w and b_i = 2*eps_i (mod 4).
    rep must be a {type_}{n} Representation from gap_weights. Arguments and the
    return value are as in su_pq_cocharacters ("p" is None); each result also has
    "b_bourbaki", the b_i in Bourbaki node order ("b" is in GAP node order{note}).
    """


def _make_exceptional(name: str):
    def f(w: int, rep: Representation, hodgeNums: list[int],
          prune: bool = True) -> list[dict]:
        return _exceptional_cocharacters(name, w, rep, hodgeNums, prune)
    type_, n, form, painted, K = EXCEPTIONAL_FORMS[name]
    f.__name__ = f.__qualname__ = f"{name}_cocharacters"
    f.__doc__ = _EXC_DOC.format(
        name=name, form=form, K=K, painted=painted, type_=type_, n=n,
        note="; for F4 these differ" if type_ == "F" else "; the same for this type")
    return f


EII_cocharacters = _make_exceptional("EII")
EIII_cocharacters = _make_exceptional("EIII")
EV_cocharacters = _make_exceptional("EV")
EVI_cocharacters = _make_exceptional("EVI")
EVII_cocharacters = _make_exceptional("EVII")
EVIII_cocharacters = _make_exceptional("EVIII")
EIX_cocharacters = _make_exceptional("EIX")
FI_cocharacters = _make_exceptional("FI")
FII_cocharacters = _make_exceptional("FII")
G_cocharacters = _make_exceptional("G")


# ---------------------------------------------------------------------------
# Highest weights of exceptional Lie algebras with a given dimension.
# ---------------------------------------------------------------------------

def _gap_cartan(type_: str, n: int) -> list[list[int]]:
    """GAP's Cartan matrix (row i = Dynkin labels of alpha_i), built from Bourbaki's.
    GAP's numbering is Bourbaki's for A-D (and E, G); only F4 is renumbered."""
    g = _GAP_NODE.get((type_, n), list(range(1, n + 1)))
    B = _bourbaki_cartan(type_, n)
    C = [[0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            C[g[i] - 1][g[j] - 1] = B[i][j]
    return C


def _positive_roots(C: list[list[int]]) -> list[tuple[int, ...]]:
    """Positive roots, in simple-root coordinates, of the root system whose Cartan
    matrix has row i = Dynkin labels of alpha_i. Built up from the simple roots
    with root strings: beta + alpha_i is a root iff q = p - <beta, alpha_i^vee> > 0,
    where p is how many times alpha_i can be subtracted from beta."""
    n = len(C)
    roots = {tuple(int(i == j) for j in range(n)) for i in range(n)}
    layer = list(roots)
    while layer:
        new = []
        for b in layer:
            for i in range(n):
                pairing = sum(b[j] * C[j][i] for j in range(n))
                p, x = 0, list(b)
                while True:
                    x[i] -= 1
                    if tuple(x) in roots:
                        p += 1
                    else:
                        break
                if p - pairing > 0:
                    y = list(b)
                    y[i] += 1
                    y = tuple(y)
                    if y not in roots:
                        roots.add(y)
                        new.append(y)
        layer = new
    return sorted(roots)


def _classical_positive_roots(fam: str, n: int) -> list[tuple[int, ...]]:
    """Positive roots of A_n, B_n, C_n, D_n in simple-root coordinates, Bourbaki
    numbering (= GAP's for these types), written down directly in terms of the
    e_i, so no root strings are needed. Same list as _positive_roots on the Cartan
    matrix, which takes minutes at rank ~200. With 1-based i < j:
        A_n:  alpha_i + ... + alpha_j                      (i <= j)
        e_i - e_j = alpha_i + ... + alpha_{j-1}            (B, C, D)
        B_n:  e_i = alpha_i + ... + alpha_n
              e_i + e_j = alpha_i..alpha_{j-1} + 2(alpha_j..alpha_n)
        C_n:  2e_i = 2(alpha_i..alpha_{n-1}) + alpha_n
              e_i + e_j = alpha_i..alpha_{j-1} + 2(alpha_j..alpha_{n-1}) + alpha_n
        D_n:  e_i + e_n = alpha_i..alpha_{n-2} + alpha_n
              e_i + e_{n-1} = alpha_i + ... + alpha_n
              e_i + e_j = alpha_i..alpha_{j-1} + 2(alpha_j..alpha_{n-2})
                          + alpha_{n-1} + alpha_n          (j <= n - 2)
    """
    def vec(*parts):                    # parts: (first, last, coeff), 1-based, inclusive
        v = [0] * n
        for a, b, c in parts:
            for t in range(a, b + 1):
                v[t - 1] += c
        return tuple(v)

    if fam == "A":
        return sorted(vec((i, j, 1)) for i in range(1, n + 1) for j in range(i, n + 1))
    roots = []
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            if fam == "D" and j == n:   # e_i - e_n uses alpha_{n-1}, not alpha_n
                roots.append(vec((i, n - 1, 1)))
            else:
                roots.append(vec((i, j - 1, 1)))
    if fam == "B":
        for i in range(1, n + 1):
            roots.append(vec((i, n, 1)))
            for j in range(i + 1, n + 1):
                roots.append(vec((i, j - 1, 1), (j, n, 2)))
    elif fam == "C":
        for i in range(1, n + 1):
            roots.append(vec((i, n - 1, 2), (n, n, 1)))
            for j in range(i + 1, n + 1):
                roots.append(vec((i, j - 1, 1), (j, n - 1, 2), (n, n, 1)))
    elif fam == "D":
        for i in range(1, n + 1):
            for j in range(i + 1, n + 1):
                if j == n:
                    roots.append(vec((i, n - 2, 1), (n, n, 1)))
                elif j == n - 1:
                    roots.append(vec((i, n, 1)))
                else:
                    roots.append(vec((i, j - 1, 1), (j, n - 2, 2), (n - 1, n, 1)))
    else:
        raise ValueError(f"not a classical type: {fam}")
    return sorted(roots)


@lru_cache(maxsize=None)
def _positive_roots_of(fam: str, n: int) -> tuple[tuple[int, ...], ...]:
    """Cached positive roots of fam_n in simple-root coordinates, GAP's node order:
    closed form for A-D, root strings on GAP's Cartan matrix for E, F, G."""
    if fam in "ABCD":
        return tuple(_classical_positive_roots(fam, n))
    return tuple(_positive_roots(_gap_cartan(fam, n)))


def _dimension_from_coroots(coroots) -> callable:
    """Weyl's formula dim = prod over positive coroots a^vee of
    <lambda + rho, a^vee> / <rho, a^vee>, for coroots given in simple-coroot
    coordinates d (so <mu, a^vee> = sum_i d_i mu_i and <rho, a^vee> = sum_i d_i).
    A coroot with <lambda, a^vee> = 0 contributes a factor 1, so only the coroots
    meeting the support of lambda are multiplied; that keeps each call cheap at
    high rank when lambda has few nonzero labels."""
    n = len(coroots[0]) if coroots else 0
    height = [sum(d) for d in coroots]
    touch = [[(k, d[i]) for k, d in enumerate(coroots) if d[i]] for i in range(n)]

    def dimension(m) -> int:
        acc: dict[int, int] = {}
        for i, mi in enumerate(m):
            if mi:
                for k, dk in touch[i]:
                    acc[k] = acc.get(k, 0) + dk * mi
        num = den = 1
        for k, v in acc.items():
            num *= height[k] + v
            den *= height[k]
        return num // den

    return dimension


def _weyl_dimension_function(C: list[list[int]]):
    """Return a function mapping Dynkin labels m (same node order as C) to the
    dimension of the irrep with that highest weight, by Weyl's formula.
    The coroots are the positive roots of the dual system, whose Cartan matrix is
    C transposed; for a^vee = sum_i d_i alpha_i^vee, <mu, a^vee> = sum_i d_i mu_i."""
    n = len(C)
    CT = [[C[j][i] for j in range(n)] for i in range(n)]
    return _dimension_from_coroots(_positive_roots(CT))


def _weights_of_dim(type_: str, n: int, dim: int) -> list[tuple[int, ...]]:
    """All dominant weights (Dynkin labels, GAP node order) of the simple Lie
    algebra type_ n whose irreducible representation has dimension exactly dim.

    Weyl's formula is strictly increasing in each Dynkin label, so the labels are
    filled in one node at a time and each label is raised only while the dimension
    of the weight so far (remaining labels 0) is still <= dim. That bounds the
    search, and every weight with dimension dim is reached.
    """
    if dim < 1:
        raise ValueError("dim must be a positive integer")
    dimension = _weyl_dimension_function(_gap_cartan(type_, n))
    found = []
    m = [0] * n

    def fill(i: int) -> None:
        if i == n:
            if dimension(m) == dim:
                found.append(tuple(m))
            return
        m[i] = 0
        while dimension(m) <= dim:
            fill(i + 1)
            m[i] += 1
            for j in range(i + 1, n):
                m[j] = 0
        m[i] = 0

    fill(0)
    return sorted(found, key=lambda w: (sum(w), w))


_WEIGHTS_DOC = """Return every highest weight lambda of {type_}{n} whose irreducible
    representation has dimension exactly dim, as Dynkin labels in GAP's node order
    ({order}), so each one can be passed straight to weights_of_irrep("{type_}", {n}, ...).
    Dimensions come from Weyl's formula; the list is empty if no irrep of {type_}{n}
    has dimension dim. Non-isomorphic irreps can share a dimension, so there may be
    several weights.
    """


def _make_weights_of_dim(type_: str, n: int):
    def f(dim: int) -> list[tuple[int, ...]]:
        return _weights_of_dim(type_, n, dim)
    f.__name__ = f.__qualname__ = f"{type_}{n}_weights_of_dim"
    f.__doc__ = _WEIGHTS_DOC.format(
        type_=type_, n=n,
        order=("GAP nodes (2, 4, 3, 1) are Bourbaki's (1, 2, 3, 4)" if type_ == "F"
               else "the same as Bourbaki's for this type"))
    return f


E6_weights_of_dim = _make_weights_of_dim("E", 6)
E7_weights_of_dim = _make_weights_of_dim("E", 7)
E8_weights_of_dim = _make_weights_of_dim("E", 8)
F4_weights_of_dim = _make_weights_of_dim("F", 4)
G2_weights_of_dim = _make_weights_of_dim("G", 2)


# Smallest rank GAP's SimpleLieAlgebra accepts in each classical family.
_MIN_GAP_RANK = {"A": 1, "B": 2, "C": 2, "D": 4}


def _check_type(fam: str, rank: int) -> None:
    """Raise unless fam_rank is a simple Lie algebra GAP accepts."""
    ok = ((fam in _MIN_GAP_RANK and rank >= _MIN_GAP_RANK[fam])
          or (fam, rank) in {("E", 6), ("E", 7), ("E", 8), ("F", 4), ("G", 2)})
    if not ok:
        raise ValueError(f"no simple Lie algebra {fam}{rank} (GAP needs A >= 1, B >= 2, "
                         f"C >= 2, D >= 4, E6-E8, F4, G2)")


@lru_cache(maxsize=None)
def _dimension_function(fam: str, rank: int):
    """Cached Weyl dimension function for fam_rank, in GAP's node order. The
    coroots are the positive roots of the dual type (B_n and C_n swap; the
    transposed Cartan matrix of one is the other's, same numbering)."""
    if fam in "ABCD":
        dual = {"A": "A", "B": "C", "C": "B", "D": "D"}[fam]
        return _dimension_from_coroots(_positive_roots_of(dual, rank))
    return _weyl_dimension_function(_gap_cartan(fam, rank))


def weyl_irrep_dims(fam: str, rank: int, ht: int, dim: int) -> list[tuple[int, ...]]:
    """Python version of gap_irrep_dims (gap_reference.py): the sorted list of highest weights of
    the simple Lie algebra fam_rank that have height exactly ht (sum of the Dynkin
    labels) and whose irrep has dimension exactly dim.

    Dimensions come from Weyl's formula, using the root system only, so unlike GAP
    it never builds the Lie algebra itself (GAP takes minutes for ranks around 50).
    Weights are Dynkin labels in GAP's node order (Bourbaki's except for F4).

    Weyl's formula is strictly increasing in each label, so labels are filled in one
    node at a time and a branch stops as soon as its dimension (remaining labels 0)
    exceeds dim; every weight of height ht with dimension dim is still reached.
    """
    _check_type(fam, rank)
    if ht < 0:
        raise ValueError("ht must be >= 0")
    if ht == 0:                              # only the trivial representation
        return [(0,) * rank] if dim == 1 else []
    dimension = _dimension_function(fam, rank)
    found = []
    m = [0] * rank

    def fill(i: int, left: int) -> None:
        if i == rank - 1:                    # last label takes what is left
            m[i] = left
            if dimension(m) == dim:
                found.append(tuple(m))
            m[i] = 0
            return
        for v in range(left + 1):
            m[i] = v
            if dimension(m) > dim:           # later labels only make it bigger
                break
            fill(i + 1, left - v)
        m[i] = 0

    fill(0, ht)
    return sorted(found)


def _root_lengths(C: list[list[int]]) -> list[Fraction]:
    """d_j = (alpha_j, alpha_j) / 2, up to a common factor, from the Cartan matrix
    C[i][j] = <alpha_i, alpha_j^vee> = (alpha_i, alpha_j) / d_j, which must satisfy
    C[i][j] d_j = C[j][i] d_i. Found by walking the (connected) Dynkin diagram."""
    n = len(C)
    d: list[Fraction | None] = [None] * n
    d[0] = Fraction(1)
    stack = [0]
    while stack:
        i = stack.pop()
        for j in range(n):
            if j != i and C[i][j] != 0 and d[j] is None:
                d[j] = Fraction(C[j][i]) * d[i] / C[i][j]
                stack.append(j)
    return d


def weights_of_irrep(type_: str, rank: int, hw: list[int] | tuple[int, ...]) -> Representation:
    """Python replacement for gap_weights: the Representation of the simple Lie
    algebra type_ rank with highest weight hw (Dynkin labels, GAP's node order),
    with the same fields gap_weights fills in.

    1. Dominant weights: every dominant mu <= hw, found by repeatedly subtracting
       positive roots from hw and keeping dominant results (by Stembridge, the
       dominance order on dominant weights is generated by such steps).
    2. Multiplicities of the dominant weights, from the top down, by Freudenthal's
       formula  m(mu) [(l+r, l+r) - (mu+r, mu+r)] = 2 sum_{a>0} sum_{k>=1} m(mu+ka)(mu+ka, a),
       where m of a non-dominant weight is m of its dominant Weyl conjugate.
    3. All weights: the Weyl orbit of each dominant weight, generated by simple
       reflections (as GAP's WeylOrbitIterator does).
    The dimension comes from Weyl's formula, and the multiplicities must add up to it.
    Only the root system is used, so unlike GAP it never builds the Lie algebra
    (GAP takes minutes for ranks around 50). The order of `weights` and `dominant`
    can differ from GAP's; the weights and multiplicities are the same.
    """
    _check_type(type_, rank)
    hw = tuple(int(x) for x in hw)
    if len(hw) != rank or min(hw) < 0:
        raise ValueError(f"highest weight must be {rank} nonnegative Dynkin labels")
    n = rank
    C = _gap_cartan(type_, n)
    d = _root_lengths(C)
    invT = _inverse_cartan_transpose(C)
    # Gram matrix of the fundamental weights: (x, y) = sum_jk x_j G[j][k] y_k
    G = [[d[j] * invT[j][k] for k in range(n)] for j in range(n)]

    def ip(x, y):
        return sum(x[j] * G[j][k] * y[k] for j in range(n) if x[j]
                   for k in range(n) if y[k])

    # positive roots as Dynkin labels: a root sum_i c_i alpha_i has labels
    # sum_i c_i (row i of C). Only the nonzero c_i and the nonzero entries of each
    # row (at most 4) are used, instead of a dense n x n product per root.
    row_nz = [[(j, C[i][j]) for j in range(n) if C[i][j]] for i in range(n)]
    roots = []
    for c in _positive_roots_of(type_, n):
        lab = [0] * n
        for i, ci in enumerate(c):
            if ci:
                for j, cij in row_nz[i]:
                    lab[j] += ci * cij
        roots.append(tuple(lab))

    def dominant_conjugate(x):
        x = list(x)
        while True:
            i = next((i for i in range(n) if x[i] < 0), None)
            if i is None:
                return tuple(x)
            xi = x[i]
            for j in range(n):
                x[j] -= xi * C[i][j]

    # 1. dominant weights below hw
    dominant = {hw}
    frontier = [hw]
    while frontier:
        new = []
        for x in frontier:
            for a in roots:
                y = tuple(p - q for p, q in zip(x, a))
                if min(y) >= 0 and y not in dominant:
                    dominant.add(y)
                    new.append(y)
        frontier = new

    # depth(x) = sum of the root coordinates of hw - x = sum_k height(varpi_k) (hw - x)_k,
    # with height(varpi_k) = sum_i invT[i][k] computed once
    ht_fund = [sum(invT[i][k] for i in range(n)) for k in range(n)]

    def depth(x):
        return sum(ht_fund[k] * (p - q) for k, (p, q) in enumerate(zip(hw, x)) if p != q)

    order = sorted(dominant, key=depth)
    lr = tuple(a + 1 for a in hw)      # hw + rho (rho has all labels 1)
    top = ip(lr, lr)

    # 2. Freudenthal's formula, from the top down
    mult = {hw: 1}
    for mu in order[1:]:
        total = Fraction(0)
        for a in roots:
            k = 1
            while True:
                nu = tuple(p + k * q for p, q in zip(mu, a))
                m = mult.get(dominant_conjugate(nu))
                if not m:
                    break                  # weight strings are unbroken
                total += m * ip(nu, a)
                k += 1
        mr = tuple(x + 1 for x in mu)
        val = 2 * total / (top - ip(mr, mr))
        if val.denominator != 1 or val < 0:
            raise RuntimeError(f"Freudenthal gave a non-integer multiplicity {val} at {mu}")
        mult[mu] = int(val)
    dom = [(mu, mult[mu]) for mu in order if mult[mu] > 0]

    # 3. Weyl orbits: from a dominant weight, apply s_i where the label is > 0
    weights = []
    for mu, m in dom:
        seen = {mu}
        frontier = [mu]
        while frontier:
            new = []
            for x in frontier:
                for i in range(n):
                    if x[i] > 0:
                        y = tuple(x[j] - x[i] * C[i][j] for j in range(n))
                        if y not in seen:
                            seen.add(y)
                            new.append(y)
            frontier = new
        weights.extend((x, m) for x in seen)

    dim = _dimension_function(type_, n)(hw)
    total = sum(m for _, m in weights)
    if total != dim:
        raise RuntimeError(f"multiplicities sum to {total}, but Weyl's formula gives {dim}")
    return Representation(type=type_, rank=n, highest_weight=hw, dim=dim,
                          cartan=[row[:] for row in C], dominant=dom, weights=weights)


def binomial_bounds_A(dim: int) -> list[int]:
    """List [n_2, n_3, ..., 0], where n_k is the largest i <= n_{k-1} with
    binom(i + k, k) <= dim.

    n_2 = floor((sqrt(1 + 8 dim) - 3) / 2), the largest n with binom(n + 2, 2) <= dim,
    computed with an exact integer square root. Each later n_k is found by counting
    down from n_{k-1}. The list stops at the first n_k equal to 0, which is included.
    """
    if dim < 1:
        raise ValueError("dim must be a positive integer")
    n = (math.isqrt(1 + 8 * dim) - 3) // 2
    bounds = [n]
    k = 2
    while n > 0:
        k += 1
        while math.comb(n + k, k) > dim:
            n -= 1
        bounds.append(n)
    return [(math.isqrt(1 + 8 * dim) - 1) // 2] + bounds


def binomial_bounds_B(dim: int) -> list[int]:
    """List [n_2, n_3, ..., 0], where n_k is the largest i <= n_{k-1} with
    binom(2i + k, k) + binom(2i + k - 1, k - 1) <= dim.

    n_2 = floor((sqrt(9 + 8 dim) - 5) / 4), the largest i with
    binom(2i + 2, 2) + binom(2i + 1, 1) = (2i + 1)(i + 2) <= dim, computed with an
    exact integer square root. Each later n_k is found by counting down from
    n_{k-1}. The list stops at the first n_k equal to 0, which is included.
    Needs dim >= 2, since i = 0 gives binom(k, k) + binom(k - 1, k - 1) = 2.
    """
    if dim < 2:
        raise ValueError("dim must be an integer >= 2")

    def size(i: int, k: int) -> int:
        return math.comb(2 * i + k, k) + math.comb(2 * i + k - 1, k - 1)

    n = (math.isqrt(9 + 8 * dim) - 5) // 4
    bounds = [n]
    k = 2
    while n > 0:
        k += 1
        while size(n, k) > dim:
            n -= 1
        bounds.append(n)

    n_1 = max(int(math.log(dim, 2)), (math.isqrt(1 + 8 * dim) - 1) // 4)
    return [n_1] + bounds


def binomial_bounds_C(dim: int) -> list[int]:
    """List [n_2, n_3, ..., 0], where n_k is the largest i <= n_{k-1} with
    binom(2i + k - 1, k) <= dim  (binom(2i + 2, 3) for k = 3, binom(2i + 3, 4) for
    k = 4, ...).

    n_2 = floor((sqrt(1 + 8 dim) - 1) / 4), the largest i with
    binom(2i + 1, 2) = i(2i + 1) <= dim, computed with an exact integer square
    root. Each later n_k is found by counting down from n_{k-1}. The list stops at
    the first n_k equal to 0, which is included.
    """
    if dim < 1:
        raise ValueError("dim must be a positive integer")
    n = (math.isqrt(1 + 8 * dim) - 1) // 4
    bounds = [n]
    k = 2
    while n > 0:
        k += 1
        while math.comb(2 * n + k - 1, k) > dim:
            n -= 1
        bounds.append(n)
    return [(math.isqrt(9 + 8 * dim) + 1) // 4] + bounds


def binomial_bounds_D(dim: int) -> list[int]:
    """List [n_2, n_3, ..., 1], where for k >= 3, n_k is the largest i <= n_{k-1} with
    binom(2i + k - 2, k) + binom(2i + k - 3, k - 1) <= dim
    (binom(2i + 1, 3) + binom(2i, 2) for k = 3, binom(2i + 2, 4) + binom(2i + 1, 3)
    for k = 4, ...).

    n_2 = floor((sqrt(2 + 8 dim) - 1) / 4), computed with an exact integer square
    root. This is the largest i with i(2i + 1) <= dim, the same n_2 as
    binomial_bounds_C_n. Each later n_k is found by counting down from n_{k-1}.

    Unlike the other binomial_bounds functions this list cannot end at 0: at i = 1
    the condition is binom(k, k) + binom(k - 1, k - 1) = 2 <= dim, true for every k
    once dim >= 2, so the entries never drop below 1. The list therefore stops at
    the first n_k equal to 1, which is included. If n_2 = 0 (dim <= 2) it is [0].
    """
    if dim < 1:
        raise ValueError("dim must be a positive integer")

    def size(i: int, k: int) -> int:
        return math.comb(2 * i + k - 2, k) + math.comb(2 * i + k - 3, k - 1)

    n = (math.isqrt(2 + 8 * dim) - 1) // 4
    bounds = [n]
    k = 2
    while n > 1:
        k += 1
        while size(n, k) > dim:
            n -= 1
        bounds.append(n)
    n_1 = max(1 + math.log(dim, 2), (math.isqrt(1 + 8 * dim) + 1) // 4)
    return [n_1] + bounds


def _standard_rep_queries(dim: int) -> list[tuple[str, int, int]]:
    """The (family, rank, height) queries standard_reps makes, in its order: for each
    family X, for each index k of binomial_bounds_X(dim), every rank r from the
    smallest GAP accepts up to list_X[k], at height k + 1."""
    bounds = {"A": binomial_bounds_A(dim), "B": binomial_bounds_B(dim),
              "C": binomial_bounds_C(dim), "D": binomial_bounds_D(dim)}
    queries = []
    for fam, list_X in bounds.items():
        for k, top in enumerate(list_X):
            for rank in range(_MIN_GAP_RANK[fam], int(top) + 1):
                queries.append((fam, rank, k + 1))
    return queries


def standard_reps(dim: int):
    """For each classical family X in A, B, C, D: take list_X = binomial_bounds_X(dim)
    and, for each index k, find the highest weights of height k + 1 of X_r, for every
    rank r up to and including list_X[k], whose irrep has dimension exactly dim, i.e.
        weyl_irrep_dims(fam=X, rank=r, ht=k + 1, dim=dim)  for r <= list_X[k].
    reps_X is the flat list of all the weights found this way, ordered by height,
    then rank, then weight. The rank of each weight is its length, and its height
    is the sum of its entries.

    Returns (reps_A, reps_B, reps_C, reps_D).

    Ranks are rounded down to integers (binomial_bounds_D's first entry can be a
    float). r runs from the smallest rank GAP accepts for that family (A >= 1,
    B >= 2, C >= 2, D >= 4) up to list_X[k]; when list_X[k] is below that minimum,
    e.g. the final 0 of each list, that height contributes nothing.

    Dimensions are computed in Python by Weyl's formula (weyl_irrep_dims). The GAP
    version, for cross-checking, is gap_standard_reps in gap_reference.py.
    """
    reps = {"A": [], "B": [], "C": [], "D": []}
    for fam, rank, ht in _standard_rep_queries(dim):     # by height, then rank
        reps[fam].extend(weyl_irrep_dims(fam, rank, ht, dim))

    reps_A, reps_B, reps_C, reps_D = reps["A"], reps["B"], reps["C"], reps["D"]
    return reps_A, reps_B, reps_C, reps_D


def find_all_simples(hodgeNums: list[int], weight: int):
    dims = 0
    for i in hodgeNums:
        dims = dims + i

    candidate_weights = standard_reps(dims)
    type_A_candidates = candidate_weights[0]
    type_B_candidates = candidate_weights[1]
    type_C_candidates = candidate_weights[2]
    type_D_candidates = candidate_weights[3]
    E6_candidates = E6_weights_of_dim(dims)
    E7_candidates = E7_weights_of_dim(dims)
    E8_candidates = E8_weights_of_dim(dims)
    F4_candidates = F4_weights_of_dim(dims)
    G2_candidates = G2_weights_of_dim(dims)
    # standard representations, outside the binomial bounds; ranks A >= 1,
    # B >= 2, C >= 2, D >= 4
    if dims - 1 >= 1:
        type_A_candidates.extend(weyl_irrep_dims("A", dims - 1, 1, dims))
    if dims % 2 == 1:
        if (dims - 1) // 2 >= 2:
            type_B_candidates.extend(weyl_irrep_dims("B", (dims - 1) // 2, 1, dims))
    else:
        if dims // 2 >= 2:
            type_C_candidates.extend(weyl_irrep_dims("C", dims // 2, 1, dims))
        if dims // 2 >= 4:
            type_D_candidates.extend(weyl_irrep_dims("D", dims // 2, 1, dims))

    # Each *_cochars list holds (highest weight, matching cocharacters) pairs, only
    # for highest weights with at least one match. The searches return only
    # cocharacters whose Hodge numbers equal hodgeNums (prune=True, the default).
    def record(cochars, hw, res):
        if res:
            cochars.append((tuple(hw), res))

    type_A_cochars = []
    for hw in type_A_candidates:
        record(type_A_cochars, hw, su_pq_cocharacters(weight, weights_of_irrep("A", len(hw), hw), hodgeNums=hodgeNums))

    type_B_cochars = []
    for hw in type_B_candidates:
        record(type_B_cochars, hw, so_odd_cocharacters(weight, weights_of_irrep("B", len(hw), hw), hodgeNums=hodgeNums))

    type_C_cochars = []
    type_C_real_cochars = []
    for hw in type_C_candidates:
        temp_C_weights = weights_of_irrep("C", len(hw), hw)
        record(type_C_cochars, hw, sp_pq_cocharacters(weight, temp_C_weights, hodgeNums=hodgeNums))
        record(type_C_real_cochars, hw, sp_real_cocharacters(weight, temp_C_weights, hodgeNums=hodgeNums))

    type_D_cochars = []
    type_D_star_cochars = []
    for hw in type_D_candidates:
        temp_D_weights = weights_of_irrep("D", len(hw), hw)
        record(type_D_cochars, hw, so_even_cocharacters(weight, temp_D_weights, hodgeNums=hodgeNums))
        record(type_D_star_cochars, hw, so_star_cocharacters(weight, temp_D_weights, hodgeNums=hodgeNums))

    type_EII_cochars = []
    type_EIII_cochars = []
    for hw in E6_candidates:
        temp_E6_weights = weights_of_irrep("E", 6, hw)
        record(type_EII_cochars, hw, EII_cocharacters(weight, temp_E6_weights, hodgeNums=hodgeNums))
        record(type_EIII_cochars, hw, EIII_cocharacters(weight, temp_E6_weights, hodgeNums=hodgeNums))

    type_EV_cochars = []
    type_EVI_cochars = []
    type_EVII_cochars = []
    for hw in E7_candidates:
        temp_E7_weights = weights_of_irrep("E", 7, hw)
        record(type_EV_cochars, hw, EV_cocharacters(weight, temp_E7_weights, hodgeNums=hodgeNums))
        record(type_EVI_cochars, hw, EVI_cocharacters(weight, temp_E7_weights, hodgeNums=hodgeNums))
        record(type_EVII_cochars, hw, EVII_cocharacters(weight, temp_E7_weights, hodgeNums=hodgeNums))

    type_EVIII_cochars = []
    type_EIX_cochars = []
    for hw in E8_candidates:
        temp_E8_weights = weights_of_irrep("E", 8, hw)
        record(type_EVIII_cochars, hw, EVIII_cocharacters(weight, temp_E8_weights, hodgeNums=hodgeNums))
        record(type_EIX_cochars, hw, EIX_cocharacters(weight, temp_E8_weights, hodgeNums=hodgeNums))

    type_FI_cochars = []
    type_FII_cochars = []
    for hw in F4_candidates:
        temp_F4_weights = weights_of_irrep("F", 4, hw)
        record(type_FI_cochars, hw, FI_cocharacters(weight, temp_F4_weights, hodgeNums=hodgeNums))
        record(type_FII_cochars, hw, FII_cocharacters(weight, temp_F4_weights, hodgeNums=hodgeNums))

    type_G_cochars = []
    for hw in G2_candidates:
        temp_G2_weights = weights_of_irrep("G", 2, hw)
        record(type_G_cochars, hw, G_cocharacters(weight, temp_G2_weights, hodgeNums=hodgeNums))

    summary = {
        "su(p,q)": type_A_cochars, "so(2p,2q+1)": type_B_cochars,
        "sp(p,q)": type_C_cochars, "sp(r,R)": type_C_real_cochars,
        "so(2p,2q)": type_D_cochars, "so*(2r)": type_D_star_cochars,
        "EII": type_EII_cochars, "EIII": type_EIII_cochars, "EV": type_EV_cochars,
        "EVI": type_EVI_cochars, "EVII": type_EVII_cochars, "EVIII": type_EVIII_cochars,
        "EIX": type_EIX_cochars, "FI": type_FI_cochars, "FII": type_FII_cochars,
        "G": type_G_cochars,
    }
    print(f"dim {dims}, weight {weight}, Hodge numbers {hodgeNums}")
    for family, cochars in summary.items():
        for hw, res in cochars:
            print(f"  {family}: highest weight {hw}, {len(res)} cocharacter(s)")
            for x in res:
                print(f"      {x['real_form']}  b = {x['b']}")
    if not any(summary.values()):
        print("  no matching cocharacters")
    return summary

if __name__ == "__main__":
    
    print("In original gap_weights file")
    find_all_simples(hodgeNums=[4, 44, 4], weight = 2)