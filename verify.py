#!/usr/bin/env python3
"""Exact certificates and finite consistency checks for Reed--Solomon agreement.

The main proof, limiting arguments and geometric transfer are analytic.
Section B uses TABLE below. The rank calculations for Section C use integral
elimination. All tests are deterministic and use only the standard library."""

from fractions import Fraction as F
from math import ceil, floor, comb
from functools import lru_cache
from itertools import product
import sys
import os

os.environ["OMP_NUM_THREADS"] = "1"

if not __debug__:
    raise SystemExit("Assertions must be enabled")
N0 = 65536
UNIT = 10**6
DETAIL = "--details" in sys.argv
stats = dict(pieces=0, knots=0, profiles=0, fields=0)


@lru_cache(maxsize=None)
def local(m, b):
    """Rank and total homogeneous degree of the image. Use centered inputs."""
    if m <= 0 or b < 0:
        return 0, 0
    l = t = 0
    for s in range(m):
        k = (s + 1) * (b + 1) - max(0, 2 * s - m + 1) * max(0, b + s - m + 1)
        l += k
        t += k * (s + b)
    assert t % 2 == 0
    return l, t // 2


def sums(y, b, d, cut=None):
    if y <= 0 or b < 0:
        return F(0), F(0), 0
    z = ceil(d * y) - 1
    if cut is not None:
        z = min(z, cut)
    a = min(z, b)

    def s1(k):
        return k * (k + 1) // 2

    def s2(k):
        return k * (k + 1) * (2 * k + 1) // 6

    c = s1(a) + a + 1 + (b + 1) * (z - a)
    j = s2(a) + s1(a) + (b + 1) * (s1(z) - s1(a))
    j2 = s1(a) ** 2 + s2(a) + (b + 1) * (s2(z) - s2(a))
    return c * y - F(j, d), j * y - F(j2, d), c


def initial(d, alpha, row):
    h, B, b, m = row
    assert b <= B <= h and B >= m + b - 1 and B < d * m * alpha
    n, t, _ = sums(m * alpha, b, d, B)
    l, w = local(m, b)
    assert n > l and h * (n - l) >= t - w, (d, alpha, row, n - l, t - w)
    return n - l, t - w


def orders(v, b, m, l, g):
    assert b >= v and min(m, l, g) >= 0 and (v == 1 or g == 0)
    a = m + l + g
    if v == 1:
        # ell, separant charge, extra charge, polar cost
        rows = [(0, 0, 0, 0), (1, 1, 0, 0), (2, 1, 1, 1), (2, 2, 1, 0), (3, 2, 1, 3), (3, 3, 2, 0)]
        i = 4
    else:
        rows = [(0, 0, 0, 0), (1, 0, 0, 0)]
        i = 2
    while True:
        rows.append((i, i - 1, i - 2, 0))
        if a - l * (i - 1) - g * (i - 2) <= i:
            break
        i += 1
    for ell, t, f, c in rows:
        z = max(0, a - l * t - g * f)
        L, W = local(z, b)
        J, K = local(z - ell, b - v)
        assert L >= J
        yield ell, c, L - J, W - K, J


def price(cells, kind, h, rh, shift, pivot):
    maxima = {}
    for ell, c, L, W, J in cells:
        key = c if kind == "P" else int(ell > 0) if kind == "T" else 0
        val = h * L + shift * (rh * J - W)
        maxima[key] = max(maxima.get(key, val), val)
    slopes = {F(0)}
    for i in maxima:
        for j in maxima:
            if i < j:
                slopes.add(max(F(0), F(maxima[j] - maxima[i], j - i)))
    return min(
        ((max(z - l * t for t, z in maxima.items()), l) for l in slopes),
        key=lambda p: p[0] + p[1] * pivot,
    )


def certify(d, alpha, kind, left, row, top):
    """Check the real interval of possible normalized weights, endpoints included."""
    v = 2 if kind == "D" else 1
    right, b, m, l, g, H = row
    lo, hi = F(left, UNIT), F(right, UNIT)
    rho = F(1, d)
    assert lo < hi and (not g or kind in ("P", "F"))
    if kind == "P":
        assert lo >= 3 * rho
    if kind == "T":
        assert hi <= 1
    M = m + l + g

    def x(u):
        return M * alpha - l * u - g * (u - rho)

    assert x(hi) > 0
    q = ceil(d * x(lo)) - 1
    assert H >= top + max(q, M + b), (kind, row, top, q, M + b)
    loc = list(orders(v, b, m, l, g))
    stats["profiles"] += len(loc)

    def budget(u):
        if kind == "P":
            j = floor(u * d)
            return (j - 1) * (2 * u - j * rho)
        if kind == "T":
            return u
        return F(0)

    knots = [lo, hi]
    if kind == "P":
        knots.extend(F(j, d) for j in range(floor(lo * d) + 1, ceil(hi * d)))
    if l + g:
        for j in range(ceil(d * x(hi)), floor(d * x(lo)) + 1):
            point = (M * alpha + g * rho - F(j, d)) / (l + g)
            if lo < point < hi:
                knots.append(point)
    knots = sorted(set(knots))
    stats["knots"] += len(knots)
    stats["pieces"] += 1
    # The number of rounded negative columns is bounded at the left end.
    cols = sums(x(lo) - rho - lo, b - v, d)[2]
    coeffs = []
    for u in knots:
        n, t, _ = sums(x(u), b, d)
        j, k, _ = sums(x(u) - rho - u, b - v, d)
        coeffs.append((n - j - F(cols, N0), t - k, j, budget(u)))
    for h, w, shift in [(1, 0, 0), (H, 0, 1), (H, top, 1)]:
        # Dual price valid at EVERY u. Use the better price on each side
        # of the knots of the local upper envelope, or bisect the segment.
        prices = {price(loc, kind, h, w, shift, p) for p in (F(0), F(1), F(2), F(4), F(1, 2))}

        def test(u, vv, au, av, depth):
            if any(min(au - i - j * budget(u), av - i - j * budget(vv)) > 0 for i, j in prices):
                return
            assert depth < 12, (d, alpha, kind, row, h, w, u, vv, au, av, prices)
            z = (u + vv) / 2
            a = (au + av) / 2
            test(u, z, au, a, depth + 1)
            test(z, vv, a, av, depth + 1)

        vals = [h * n - shift * t + w * j for n, t, j, _ in coeffs]
        for i in range(1, len(knots)):
            test(knots[i - 1], knots[i], vals[i - 1], vals[i], 0)
    B = floor(d * hi) + 1
    if DETAIL:
        print(kind, left, row, "B_R", B, "B_Q", q, "knots", len(knots))
    return v, B, q, b, H


# For each (d, millionths of agreement), the two initial (h,B,b,m) rows,
# then the T,F,P,N,D interval lists as (right endpoint in millionths,b,m,l,g,H).
# Compact layout keeps supports for each agreement together.
# fmt: off
TABLE = {
    (16, 249750): (
        (176, 27, 2, 7),
        (71, 31, 5, 8),
        [(374750, 1, 3, 0, 0, 202), (480000, 1, 3, 0, 0, 155)],
        [(187500, 3, 4, 2, 1, 577)],
        [(302176, 8, 26, 2, 4, 3247), (321176, 26, 62, 5, 12, 17037), (322176, 32, 67, 5, 15, 17344), (323176, 32, 67, 11, 0, 17421), (332176, 32, 67, 11, 0, 15844), (480000, 26, 55, 9, 0, 9629)],
        [(650000, 8, 14, 2, 0, 1416), (1000000, 6, 12, 1, 0, 507), (1685750, 3, 5, 0, 0, 447)],
        [(500000, 6, 22, 2, 0, 937), (1000000, 6, 14, 1, 0, 479), (1685750, 3, 5, 0, 0, 404)]),
    (8, 353200): (
        (162, 19, 2, 7),
        (64, 27, 5, 10),
        [(603200, 1, 3, 0, 0, 196), (743000, 2, 4, 0, 0, 211)],
        [(375000, 3, 14, 2, 2, 916)],
        [(499999, 8, 27, 2, 4, 3060), (509999, 33, 74, 12, 0, 11115), (624999, 33, 74, 12, 0, 7727), (743000, 15, 31, 5, 0, 2365)],
        [(919239, 12, 23, 3, 0, 994), (1414214, 6, 12, 1, 0, 731), (2347400, 8, 20, 1, 0, 367)],
        [(707107, 6, 24, 2, 0, 929), (1414214, 5, 17, 1, 0, 492), (2347400, 8, 23, 1, 0, 353)]),
    (32, 176500): (
        (212, 33, 2, 6),
        (83, 44, 7, 8),
        [(239000, 1, 3, 0, 0, 265), (340000, 1, 3, 0, 0, 162)],
        [(93750, 2, 4, 1, 1, 460)],
        [(194282, 14, 39, 3, 7, 5295), (213282, 40, 79, 6, 18, 24012), (214282, 40, 79, 6, 18, 29283), (215282, 40, 77, 13, 0, 29518), (224282, 40, 77, 13, 0, 25212), (283792, 34, 58, 10, 0, 11789), (340000, 10, 17, 3, 0, 1366)],
        [(459619, 9, 14, 2, 0, 859), (707107, 6, 12, 1, 0, 499), (1027750, 3, 5, 0, 0, 251)],
        [(353553, 4, 11, 1, 0, 1318), (707107, 6, 14, 1, 0, 487), (1027750, 3, 5, 0, 0, 230)]),
    (64, 124900): (
        (263, 47, 2, 6),
        (102, 61, 8, 8),
        [(156150, 1, 3, 0, 0, 350), (240000, 1, 2, 0, 0, 228)],
        [(46875, 3, 2, 2, 1, 653)],
        [(122835, 8, 26, 2, 4, 6496), (141835, 52, 105, 8, 24, 59486), (142835, 52, 105, 8, 24, 89078), (143835, 67, 121, 21, 0, 83048), (152835, 53, 99, 17, 0, 66610), (231378, 25, 41, 7, 0, 14914), (240000, 8, 12, 2, 0, 972)],
        [(325000, 7, 9, 1, 0, 839), (500000, 6, 12, 1, 0, 564), (733775, 3, 5, 0, 0, 255)],
        [(250000, 4, 11, 1, 0, 1227), (500000, 6, 14, 1, 0, 563), (733775, 3, 5, 0, 0, 235)]),
    (16, 248100): (
        (258, 27, 2, 7),
        (78, 35, 6, 9),
        [(373100, 1, 3, 0, 0, 241), (480000, 1, 3, 0, 0, 179)],
        [(187500, 3, 4, 2, 1, 670)],
        [(301540, 15, 38, 3, 7, 4533), (320540, 511, 1076, 90, 230, 1031860), (321540, 511, 1076, 90, 230, 4174661), (322540, 751, 1463, 254, 0, 4128577), (331540, 751, 1463, 254, 0, 1945978), (428379, 110, 208, 36, 0, 94896), (480000, 14, 22, 4, 0, 2465)],
        [(650000, 12, 19, 3, 0, 2053), (1000000, 6, 12, 1, 0, 645), (1674200, 7, 19, 1, 0, 547)],
        [(500000, 6, 23, 2, 0, 1151), (1000000, 5, 17, 1, 0, 580), (1674200, 8, 23, 1, 0, 420)]),
    (8, 351150): (
        (260, 22, 2, 8),
        (71, 30, 6, 11),
        [(601150, 1, 3, 0, 0, 240), (743000, 2, 4, 0, 0, 289)],
        [(375000, 6, 12, 2, 3, 1117)],
        [(499999, 16, 38, 3, 7, 4798), (509999, 500, 1124, 188, 0, 2003878), (624999, 200, 450, 75, 0, 187164), (743000, 26, 55, 9, 0, 8423)],
        [(919239, 16, 30, 4, 0, 1888), (1414214, 10, 21, 2, 0, 940), (2684200, 9, 21, 1, 0, 650)],
        [(707107, 6, 25, 2, 0, 1164), (1414214, 5, 17, 1, 0, 709), (2684200, 8, 24, 1, 0, 548)]),
    (32, 175400): (
        (291, 33, 2, 6),
        (89, 43, 7, 8),
        [(237900, 1, 3, 0, 0, 309), (340000, 1, 3, 0, 0, 179)],
        [(93750, 3, 3, 2, 1, 609)],
        [(193712, 20, 41, 3, 9, 10738), (212712, 205, 401, 32, 92, 701138), (213712, 365, 718, 59, 161, 2322931), (214712, 358, 683, 119, 0, 2328445), (223712, 358, 683, 119, 0, 929742), (340000, 88, 146, 26, 0, 65458)],
        [(459619, 10, 14, 2, 0, 1124), (707107, 6, 12, 1, 0, 594), (1021150, 3, 5, 0, 0, 361)],
        [(353553, 6, 21, 2, 0, 1268), (707107, 6, 14, 1, 0, 572), (1021150, 3, 5, 0, 0, 323)]),
    (64, 124330): (
        (313, 47, 2, 6),
        (106, 60, 8, 8),
        [(155580, 1, 3, 0, 0, 390), (240000, 1, 2, 0, 0, 243)],
        [(46875, 3, 2, 2, 1, 709)],
        [(122577, 14, 39, 3, 7, 7371), (141577, 205, 401, 32, 92, 862637), (142577, 365, 695, 56, 161, 5182104), (143577, 511, 975, 170, 0, 5125882), (152577, 200, 364, 64, 0, 1306824), (232332, 52, 85, 15, 0, 32152), (240000, 9, 12, 2, 0, 953)],
        [(325000, 7, 9, 1, 0, 1112), (500000, 6, 12, 1, 0, 638), (730355, 3, 5, 0, 0, 295)],
        [(250000, 4, 11, 1, 0, 1829), (500000, 6, 14, 1, 0, 610), (730355, 3, 5, 0, 0, 269)]),
}

# fmt: on
def compute(d, n, table):
    alpha = F(n, UNIT)
    rho = F(1, d)
    eps = F(1, N0)
    assert rho < alpha and (alpha + eps) ** 2 < rho - eps
    ratio = (1 - rho) / (alpha - rho)
    start, aux, T, Fam, P, N, D = table
    h0, B0, b0, m0 = start
    h1, B1, b1, m1 = aux
    assert b0 == 2 and 3 * B0 < N0 and UNIT % d == 0
    initial(d, alpha, start)
    initial(d, alpha, aux)
    end = m0 * n - UNIT // d
    assert T[-1][0] == P[-1][0] and N[-1][0] == D[-1][0] == end
    assert P[0][0] > Fam[-1][0] and Fam[-1][0] == 3 * (UNIT // d)

    def ordinary(S, H):
        return (S, 2 * S * H * eps + ratio * ((S + H) * eps + 4 * rho * S * H))

    def regular(v, B, q, b, H, h):
        assert B >= v and q >= 0
        if v == 1:
            S = q + b * (B - 1)
            Z = H + b * h
            return S, ratio * ((S + Z) * eps + 2 * rho * (h * S + (B - 1) * Z))
        assert v == 2
        # Product of three projective lines, degrees of cleared evaluation / N
        Z = eps + 2 * rho * h
        Y = eps + 2 * rho * (B - 1)
        V = 3 * rho
        S = B * b + v * q
        return S, ratio * (h * (q * V + b * Y) + H * (B * V + v * Y) + Z * S)

    assert 0 < h1 <= h0
    costs = {v: [regular(v, B0, B1, b1, h1, h0)] for v in (1, 2)}
    common = [(0, 0)]
    for kind, seq, left in [
        ("T", T, 0),
        ("F", Fam, UNIT // d),
        ("P", P, Fam[-1][0]),
        ("N", N, P[-1][0]),
        ("D", D, UNIT // d),
    ]:
        for row in seq:
            v, B, q, b, H = certify(d, alpha, kind, left, row, h1)
            costs[v].append(regular(v, min(B, B0, B1), q, b, H, h1))
            if v == 1:
                common.append((regular(v, min(B, B0, B1), q, b, H, 0)[1], costs[v][-1][1]))
            left = row[0]
    sizes = []
    counts = []
    for v in (1, 2):
        S, H = ordinary((v + 1) * B0, (v + 1) * h0)
        sizes.append(S + (3 - v) * max(w[0] for w in costs[v]))
        if v == 1:
            # Joint height caps for two distinct linear factors.
            def outside(h):
                return regular(1, B0, B1, b1, h1, h)[1]

            c0 = max(a for a, b in common)
            c1 = max(b for a, b in common)
            counts.append(
                H + max(c0 + c1, outside(h0) + outside(0), c0 + outside(h0), c1 + outside(h0 - h1))
            )
        else:
            counts.append(H + max(w[1] for w in costs[v]))
    size = max(sizes)
    C = max(ct + (1 - alpha + eps) * s for s, ct in zip(sizes, counts))
    print(d, n, "L", size, "C", ceil(C), "cases", sizes, list(map(ceil, counts)))
    return size, ceil(C)


RESULTS = {
    (8, 353200): (692, 137451),
    (8, 351150): (9910, 16033532),
    (16, 249750): (892, 158997),
    (16, 248100): (18582, 26904226),
    (32, 176500): (1462, 205772),
    (32, 175400): (12444, 12077551),
    (64, 124900): (3186, 532675),
    (64, 124330): (24410, 26812803),
}
BABY = 2013265921
KOALA = 2130706433
GOLD = 2**64 - 2**32 + 1
FIELDS = ((BABY, 5), (KOALA, 5), (GOLD, 3), (BABY, 6), (KOALA, 6))


def check_primes():
    for p, g, twos, odd in [
        (BABY, 31, 27, [3, 5]),
        (KOALA, 3, 24, [127]),
        (GOLD, 7, 32, [3, 5, 17, 257, 65537]),
    ]:
        f = 2**twos
        for q in odd:
            assert all(q % a for a in range(2, 1 + q) if a * a <= q)
            f *= q
        assert f == p - 1 and pow(g, p - 1, p) == 1
        assert all(pow(g, (p - 1) // a, p) != 1 for a in [2] + odd)
        # An element of order p-1 modulo p forces primality.
        assert p > 2**20 and (p - 1) % 2**20 == 0


def bits(x):
    assert 0 < x < 1
    b = ((x.denominator - 1) // x.numerator).bit_length() - 1
    assert F(1, 2 ** (b + 1)) <= x < F(1, 2**b)
    return b


def fields():
    check_primes()
    target = F(1, 2**128)

    def limit(p, e, r, N):
        c = (p**e - 1) // (2**128 * r * N)
        assert F(c * r * N, p**e) < target <= F((c + 1) * r * N, p**e)
        return c

    for r in [1, 7]:
        for N in [N0, 2**20]:
            print("max C", r, N, [limit(p, e, r, N) for p, e in FIELDS])
    for (d, n), (L, C) in sorted(RESULTS.items()):
        al = F(n, UNIT)
        t = {8: 2, 16: 3, 32: 5, 64: 7}[d]
        assert F(t, d) + F(1, 100) < al
        for j in range(16, 21):
            N = 2**j
            D = N // d - 1
            A = ceil(al * N)
            assert D < A and A * A < D * N
            values = []
            for p, e in FIELDS:
                z = F(C * 7 * N, p**e)
                assert (z < target) == (e != 5)
                if e == 5:
                    assert z / 7 >= target
                assert (C <= limit(p, e, 7, N)) == (z < target)
                assert F(7 * N, p**e) * (t - 1 + F(1, 100)) < target
                stats["fields"] += 1
                values.append(bits(z))
                if DETAIL:
                    print("exact", d, n, N, p, e, z)
            if j in (16, 20):
                print("fields", d, n, N, A, 7 * N * C, values)
    # Optional one-quarter example under the graph-cover hypothesis only.
    for d, al, t in [(4, F(49, 100), 1), (64, F(12433, 100000), 7)]:
        for j in range(16, 21):
            N = 2**j
            assert ceil(al * N) ** 2 < (N // d - 1) * N
            assert F(t, d) + F(1, 100) < al
            for p, e in FIELDS:
                prob = F(7 * N, p**e) * (t - 1 + F(1, 100))
                assert prob < target
                if j == 20 and e == 5:
                    print("cover", d, p, bits(prob))
    assert 10**12 * RESULTS[16, 249750][1] < 10**18
    assert F(1, 4) - F(248100, UNIT) == F(19, 10000)
    assert F(19, 10000) / (F(1, 4) - F(249750, UNIT)) == F(38, 5)
    assert F(8192 * 7 * N0**2, BABY**7) < F(1, 2**168)
    assert F(8192 * 7 * (2**20) ** 2, BABY**7) < F(1, 2**160)
    caps=tuple(limit(p,e,7,2**20) for p,e in FIELDS)
    assert caps==(13,17,2513169433161,26660571508,37463151129)
    assert tuple(limit(p,5,1,N0) for p in (BABY,KOALA))==(1483,1969)
    assert max(C for L,C in RESULTS.values())*7*2**20==197477879775232
    expected=((152,145,146),(145,138,139),(151,145,145),(144,137,138),
              (151,144,145),(145,139,139),(150,143,144),(144,137,138))
    for (_,C),row in zip(RESULTS.values(),expected):
        assert tuple(bits(F(C*7*2**20,p**e)) for p,e in FIELDS[2:])==row


def rank(rows, p):
    rows = [list(row) for row in rows]
    i = 0
    for j in range(len(rows[0])):
        pivot = next((k for k in range(i, len(rows)) if rows[k][j] % p), None)
        if pivot is None:
            continue
        rows[i], rows[pivot] = rows[pivot], rows[i]
        inv = pow(rows[i][j], -1, p)
        for k in range(i + 1, len(rows)):
            mu = (rows[k][j] * inv) % p
            rows[k] = [(x - mu * y) % p for x, y in zip(rows[k], rows[i])]
        i += 1
    return i


def rank_checks():
    tests = 0
    for p in [3, 17]:
        for m in range(1, 13):
            for b in range(8):
                total = moment = 0
                for s in range(m):
                    for j in range(s + b + 1):
                        a = range(max(0, j - b), min(s, j) + 1)
                        rows = [[comb(i, k) for i in a] for k in range(m - s)]
                        u = rank(rows, p)
                        total += u
                        moment += j * u
                        tests += 1
                assert (total, moment) == local(m, b)
    for d in [8, 16, 32, 64]:
        for b in range(6):
            for num in range(1, 83):
                y = F(num, 3 * d)
                for cut in [None, 9]:
                    z = ceil(y * d) - 1
                    if cut is not None:
                        z = min(z, cut)
                    vec = [(min(j, b) + 1) * (y - F(j, d)) for j in range(z + 1)]
                    assert sums(y, b, d, cut) == (
                        sum(vec),
                        sum(j * v for j, v in enumerate(vec)),
                        sum(min(j, b) + 1 for j in range(z + 1)),
                    )
    print("finite local rank blocks", tests)


def polar_checks():
    # A_t(1,V)*V+B_t(1,V)=0, in increasing order of V.
    # Truncated ideal modulo (x,y)^3, in basis 1,x,y,x^2,xy,y^2.
    p = 5
    hits = 0
    for t in (1, 2):
        for A in product(range(p), repeat=t + 1):
            for B in product(range(p), repeat=t + 1):
                if not any(A):
                    continue
                if any((x + y) % p for x, y in zip((0,) + A, B + (0,))):
                    continue
                assert A[-1] == B[0] == 0
                hits += 1
                if t == 2:
                    a, b, _ = A
                    for u, v, w in product(range(p), repeat=3):
                        rows = [
                            [0, 0, 0, a, b, 0],
                            [0, b, 0, u, v, w],
                            [0, 0, 0, b, 0, 0],
                            [0, 0, 0, 0, b, 0],
                        ]
                        assert 6 - rank(rows, p) >= 3
    assert hits == 28

    # Discriminants of Y^2-T, Y^3-TY and (Y^2-T)^2 via the
    # Sylvester determinants over F_101, more samples than the degrees.
    def det(a, p):
        a = [list(row) for row in a]
        r = 1
        for i in range(len(a)):
            k = next((k for k in range(i, len(a)) if a[k][i] % p), None)
            if k is None:
                return 0
            if k != i:
                a[i], a[k] = a[k], a[i]
                r = -r
            r = r * a[i][i] % p
            for j in range(i + 1, len(a)):
                z = a[j][i] * pow(a[i][i], -1, p) % p
                a[j] = [(x - z * y) % p for x, y in zip(a[j], a[i])]
        return r % p

    for x in range(21):
        for co, value in [
            ([1, 0, -x], 4 * x),
            ([1, 0, -x, 0], 4 * x**3),
            ([1, 0, -2 * x, 0, x * x], 0),
        ]:
            k = len(co) - 1
            slope = [z * (k - i) for i, z in enumerate(co[:-1])]
            mat = [[0] * i + co + [0] * (k - 2 - i) for i in range(k - 1)]
            mat.extend([0] * i + slope + [0] * (k - 1 - i) for i in range(k))
            assert ((-1) ** (k * (k - 1) // 2) * det(mat, 101) - value) % 101 == 0

    # Normalized units of rho, including the left limits at jumps.
    def pi(u):
        j = floor(u)
        return max(0, (j - 1) * (2 * u - j))

    for k in range(4 * 64 + 1):
        x = F(k, 4)
        assert pi(2 * x) >= 3 * pi(x)
        if x >= 3:
            assert pi(x) >= F(3, 2) * x
            for i in range(4, k + 1):
                y = F(i, 4)
                assert pi(y) + 3 * (x - y) <= pi(x)
        for m in range(1, floor(x) + 1):
            assert (m - 1) * (2 * x - m) <= pi(x)
    for i in range(101):
        for k in range(101):
            x = F(i, 4)
            y = F(k, 4)
            assert pi(x) + pi(y) <= pi(x + y)
    print("radial initial pairs", hits, "double-point rank checks", 24 * 125)


def taylor_checks():
    # Ordinary denominator 2n-1, implicit equation of Y-degree S.
    for n in range(1, 30):
        for j in range(n + 1):
            for w in range(j, n + 1):
                if (j == 0 and w) or (j == 1 and w == n):
                    continue
                a = 2 * w - j
                assert a <= 2 * n - 2
                for S in [max(1, j), max(4, j), 101]:
                    assert S - j + j + a * (S - 1) + (2 * n - 2 - a) * (S - 1) == 1 + (
                        2 * n - 1
                    ) * (S - 1)
    # Cleared derivatives for the two regular charts. Triples are
    # upper bounds on seed degree/r, total jet degree and V-degree.
    for v in [1, 2]:
        for B in [v, v + 1, 19, 47]:
            for h in [B, B + 11, 313]:
                gain = (h, B - 1, 0 if v == 1 else v)
                sep = (h, B - 1, v - 1)

                def add(*vectors):
                    return tuple(map(sum, zip(*vectors)))

                def bound(n):
                    a = 2 * n - 1 if v == 1 else 2 * n - 3
                    return (a * h, 1 + a * (B - 1), 0 if v == 1 else a * (v - 1) + n)

                for n in range(v, 61):
                    assert add(bound(n), gain, sep) == bound(n + 1)
                    assert all(
                        x <= y for x, y in zip(bound(n), (2 * n * h, 1 + 2 * n * (B - 1), 3 * n))
                    )
                if v == 1:
                    for b in range(9):
                        for i in range(b + 1):
                            assert (b - i) + i * B + (b - i) * (B - 1) == b + b * (B - 1)
    # Height-budget polygon for two factors (one common, one outside).
    for first, aux, *_ in TABLE.values():
        h0, h1 = first[0], aux[0]
        assert h0 >= h1
        for h in range(h1 + 1):
            a = F(h, h1)
            assert (a * h1, (1 - a) * h0 + a * (h0 - h1)) == (h, h0 - h)
            assert (a * h1, (1 - a) * h1) == (h, h1 - h)


def graph_check():
    # F_11, two prescribed graphs on four and five positions, one leftover.
    p = 11
    W = [(0, 0)] * 4 + [(1, 0)] * 5 + [(0, 1)]
    bad = set()
    good = set()
    num = 0
    for z, a, b in product(range(p), repeat=3):
        S = [i for i, (c, d) in enumerate(W) if (a + b * i - c - d * z) % p == 0]
        if len(S) < 4:
            continue
        assert b == 0 and a in (0, 1)
        i, j = S[:2]
        ok = all(
            ((W[l][u] - W[i][u]) * (j - i) - (l - i) * (W[j][u] - W[i][u])) % p == 0
            for u in (0, 1)
            for l in S
        )
        (good if ok else bad).add(z)
        num += 1
    assert bad == {0, 1} and good == set(range(11)) and num == 22
    print("graph control", p**3, "pairs,", num, "close,", len(bad), "mixed seeds")


def worked_row():
    a = F(999, 4000)
    r0, r1, _, _, ps, *_ = TABLE[16, 249750]
    assert initial(16, a, r0) == (F(11183, 4000), F(1965819, 4000))
    assert initial(16, a, r1) == (F(2362, 125), F(1333213, 1000))
    assert ps[3] == (323176, 32, 67, 11, 0, 17421) and ps[2][0] == 322176
    tab = list(orders(1, 32, 67, 11, 0))
    for h, w, z, base, t in [
        (1, 0, 0, 4318, 104),
        (17421, 0, 1, 75012177, 1820425),
        (17421, 71, 1, 78937341, 1219197),
    ]:
        for r in [322176, 323176]:
            u = F(r, UNIT)
            b = 4 * (2 * u - F(5, 16))
            x = 78 * a - 11 * u
            n, f, _ = sums(x, 32, 16)
            j, k, c = sums(x - u - F(1, 16), 31, 16)
            assert c == 7472 and floor(16 * u) == 5 and ceil(16 * x) - 1 == 254
            assert price(tab, "P", h, w, z, b) == (base, t)
            q = h * (n - j - F(c, N0)) - z * (f - k) + w * j
            assert q - base - t * b > 0
            if h == 1:
                assert q - base - t * b > 20
                assert price(tab, "N", h, w, z, 0)[0] == 4630 and q - 4630 < -150
    # Quarter-rate limiting equalities, with u in units of N.
    u = F(1)
    rho = F(1, 4)
    t = 2
    assert (4 - 1) * (2 * u - 4 * rho) == 3
    assert t * (t + 1) - 1 == u * (u + rho) / rho == 5
    # k=1 elementary list and exceptional-set bounds at all lengths.
    for (d, n), (L, C) in RESULTS.items():
        a = F(n, UNIT)
        assert 1 / a <= L and 1 / (2 * (a - F(1, N0))) <= C
        assert F(1, 8) - F(124330, UNIT) == F(67, 100000)
    assert 6 * 10**12 * RESULTS[16, 249750][1] < 10**18
    assert F(50000, 892) > 56


def additional_checks():
    # Rational enclosures of sqrt(1/d) and all gaps, exact at square rates.
    floor_scaled = {8: 353553390, 16: 250000000, 32: 176776695, 64: 125000000}
    for (d, n), (L, C) in sorted(RESULTS.items()):
        s = F(floor_scaled[d], 10**9)
        assert s * s <= F(1, d) < (s + F(1, 10**9)) ** 2
        gap = s - F(n, UNIT)
        assert gap > 0
        print("gap lower bound", d, n, gap)
        assert F(7 * 2**20 * C, GOLD**3) < F(1, 2**144)
        assert F(7 * 2**20 * C, BABY**6) < F(1, 2**137)
        assert F(7 * 2**20 * C, KOALA**6) < F(1, 2**138)
    assert F(7 * 2**20 * 601, 100 * BABY**5) < F(1, 2**129)
    assert F(7 * 2**20 * 601, 100 * KOALA**5) < F(1, 2**129)
    # The strongest drop claimed for the common comparison.
    assert F(10**18, 158997) > 6289 * 10**9 and F(10**18, 158997) < 6290 * 10**9
    # Direct enumeration of global coefficients and subtraction at fractional
    # actual heights. The symbolic calculation uses a lower bound.
    trials = 0
    for d in [8, 16, 32, 64]:
        for N in [N0, N0 + 1, N0 + d - 1]:
            for r in [1, 3, 7]:
                for b, v in [(1, 1), (3, 1), (4, 2)]:
                    H = 200
                    gamma = F(v * r + 2, r)
                    u = F(3, d) + F(1, 3 * N)
                    x = F(7, 5) - u
                    y = x - u - F(1, d)
                    n, t, _ = sums(x, b, d)
                    j, k, c = sums(y, b - v, d)

                    def count(z, cap, h):
                        total = 0
                        for a in range(ceil(z * d)):
                            cnt = ceil(N * (z - F(a, d)))
                            total += (min(cap, a) + 1) * cnt * (1 + r * (h - a))
                        return total

                    val = F(count(x, b, H) - count(y, b - v, H - gamma), N)
                    assert val >= (1 + r * H) * (n - j - F(c, N0)) + r * (k - t + gamma * j)
                    trials += 1
    print("graded coefficient controls", trials)

    # Images of centered multiplier columns modulo t^m. Terms are
    # (coefficient,t exponent,V exponent,U exponent). Each multiplier
    # has a factor whose first nonzero order is ell.
    checks = 0
    for p in [3, 17]:
        for b in range(1, 4):
            for v in range(1, min(b, 2) + 1):
                for m in range(1, 8):
                    for ell in range(5):
                        columns = []
                        for s in range(max(0, m - ell)):
                            for a in range(s + 1):
                                for i in range(b - v + 1):
                                    col = {}
                                    for j in range(a + 1):
                                        for c, h, z, w in [
                                            (1, ell, v, 0),
                                            (1, ell, 0, 0),
                                            (2, ell + 1, 0, 1),
                                        ]:
                                            if s + j + h >= m:
                                                continue
                                            key = (s + j + h, a - j + i + z, j + w)
                                            col[key] = (col.get(key, 0) + c * comb(a, j)) % p
                                    columns.append(col)
                        keys = sorted(set().union(*columns))
                        rows = [[col.get(key, 0) for col in columns] for key in keys]
                        assert (rank(rows, p) if rows else 0) == local(m - ell, b - v)[0]
                        checks += 1
    print("multiplier ranks", checks)

def check_descent():
    """All polynomial coefficient lists below are in ascending order."""
    from math import comb
    from itertools import combinations
    from random import Random

    def trim(v):
        while v and not v[-1]:
            v.pop()
        return v

    def add(f, g, sign=1):
        out = f[:] + [0] * max(len(g) - len(f), 0)
        for i, x in enumerate(g):
            out[i] = (out[i] + sign*x) % p
        return trim(out)

    def mul(*args):
        s = [1]
        for t in args:
            if not s or not t:
                return []
            out = [0]*(len(s)+len(t)-1)
            for i, x in enumerate(s):
                if x:
                    for j, y in enumerate(t):
                        out[i+j] += x*y
            s = trim([x % p for x in out])
        return s

    def jet(g, k):
        # Hasse coefficient at the indeterminate beta, in F_p[beta].
        return trim([comb(i,k)*g[i] % p for i in range(k,len(g))]) if k >= 0 else []

    def contact(g, d, h):
        """Maximal contact below p. Return p for contact at least p, including infinity."""
        # Write S=1+sum_{i=1}^h s_i (T-beta)^i. Impose Sg-Pd=0
        # coefficient by coefficient, doing fraction-free row operations.
        basis = {}
        for j in range(p):
            row = ([jet(g,j-i) for i in range(1,h+1)]
                   + [jet(d,j-i) for i in range(h+1)] + [jet(g,j)])
            for i in range(2*h+1):
                if not row[i]:
                    continue
                if i not in basis:
                    basis[i] = row
                    break
                s = basis[i]
                row = [add(mul(s[i],a),mul(row[i],b),-1) for a,b in zip(row,s)]
            else:
                if row[-1]:
                    return j
        return p

    systems = 0
    for p in [7,11,13,17]:
        X = [1]
        for t in range(1,p-1):
            X = mul(X,[-t,1])
        derivative = [i*X[i] % p for i in range(1,len(X))]
        for h in [1,2]:
            inputs = [(derivative,X),([1],[1,2,3,4]),([0,1,2],[2,1]),
                      ([0]*p+[1],[1]),([1,1]+[0]*(p-2)+[1],[1]),
                      ([1,0,0,1],[1,1]),([2,3,4,1],[3,0,1])]
            inputs += [([0]*e+[1],[1]) for e in [h+1,2*h+1,p-1,p+1,2*p]]
            contacts = [contact(g,d,h) for g,d in inputs]
            assert all(j<=2*h+1 or j==p for j in contacts)
            assert p in contacts and 2*h+1 in contacts
            assert contacts[3] == p
            systems += len(contacts)
    assert systems == 96
    for p in (5, 7, 11, 13, 17):
        # In the variable u=T-beta, clear the denominator beta-u.
        # The identity is checked as a polynomial, not just at field points.
        for beta in range(1, p):
            cubic = mul(*([[beta, 1]]*3))
            residual = add(mul(cubic, [beta, -1]), [beta**4, 2*beta**3], -1)
            assert residual == [0, 0, 0, (-2*beta) % p, p-1]
        assert contact([0, 0, 0, 1], [1], 1) == 3
        assert contact([0]*p+[1], [1], 0) == p
        assert contact([1], [1], 0) == p
        # The same monomial distinguishes the requirement D<p in Appendix E.
        monomial = [0]*p+[1]
        assert monomial[-1] and monomial[0] == 0 and all(
            not (j*c % p) for j,c in enumerate(monomial))
    # Every close line can have its own fit, while no fit works for their union.
    half = [0]*4 + [1]*4
    matches = {(a,b): sum((a+b*x-y)%11 == 0 for x,y in enumerate(half))
               for a in range(11) for b in range(11)}
    assert {k for k,v in matches.items() if v >= 4} == {(0,0),(1,0)}
    assert max(matches.values()) == 4

    checks = marked = 0
    for p in [5,7,11,13,17,19,23,29,31,37,41,43]:
        for j in range(3):
            # U = Z^(p^(j+1)), B = Z^(p^j), B^p=U. The derivative
            # numerator in U is T^p-T. Neither denominator factor
            # shares a root with it over F_p(U).
            power = p**j
            # B = Z^power and U = B^p. Sparse polynomials in (T,Z).
            def multiply(P,Q):
                R = {}
                for (i,j),x in P.items():
                    for (k,l),y in Q.items():
                        at=(i+k,j+l)
                        R[at]=(R.get(at,0)+x*y)%p
                return {at:v for at,v in R.items() if v}
            linear={(1,0):1,(0,power):p-1}
            product={(0,0):1}
            for _ in range(p):
                product=multiply(linear,product)
            assert product=={(p,0):1,(0,p*power):p-1}
            den={(1,0):1,(0,p*power):p-1}
            gamma={(0,0):1}
            for _ in range((p+1)//2):
                gamma=multiply(gamma,linear)
            assert multiply(gamma,gamma)==multiply(product,linear)
            # d_U log J = (T^p-T)/((T^p-U)(T-U)).
            num=dict(product)
            for key,v in den.items():
                num[key]=(num.get(key,0)-v)%p
            assert {k:v for k,v in num.items() if v}=={(p,0):1,(1,0):p-1}
            denom=multiply(product,den)
            assert max(i for i,k in denom)==p+1
            for x in range(p):
                def at_site(poly):
                    v={}
                    for (i,k),a in poly.items():
                        v[k]=(v.get(k,0)+a*pow(x,i,p))%p
                    return {i:a for i,a in v.items() if a}
                assert at_site(product)==at_site(den)
                assert at_site(denom) and not at_site(num)
                marked+=1
            checks+=1
    assert (checks,marked)==(36,828)

    # Rational-height margins in units of N/10^7. The +1 order is paid
    # for N >= 10^7. All comparisons become stronger as p increases.
    w = 10**7
    hm, ha = 1060000,260
    hg = 3*w//4+24
    assert hg+780 < w and 780 < w//2-186
    assert w+32 < 2*w and 32+111==143 and w//2+16<w
    assert (w-ha)//2-hm > hm
    M = hm+2*ha
    R = M+143+32
    lo,hi = w//2-ha//2-hm,w//2+ha//2+hm
    assert (M,R)==(1060520,1060695)
    assert 2*R+1 < lo <= hi < w-M < w
    assert hg+2*hm+2*ha == 9620544 < w-111
    assert 4*M == 4242080 < w//2-186 and hg+780+1820 < w

    # Check the polynomial with the square denominator before reduction.
    # Here c=b^2*a, G divides 2cy+d and every prime in a has odd order.
    for p in [7,11,13,17]:
        for k in range(1,5):
            a,b,G,h = [0,1],[1,1],[2,1],[3,1]
            c = mul(b,b,a)
            for _ in range(k):
                h = mul(h,a)
            numerator = mul(b,a,G,h)
            odd = mul(a,h,h)
            assert mul(c,G,G,odd)==mul(numerator,numerator)
            assert next(i for i,t in enumerate(odd) if t)==1+2*k
    print("Moving-point systems, Frobenius descents and marked sites",systems,checks,marked)

    # The binary discriminant is a nonzero scalar times I^3-27 J^2.
    # Work over F_p[t] even when the leading coefficient vanishes at t=0.
    rng = Random(77319)
    cases = drops = sharp = 0
    for p in (5,7,11,13,17):
        for drop,quota in [(True,132+int(p!=17)),(False,203)]:
            accepted = 0
            while accepted < quota:
                m = rng.randrange(1,4)
                vertical = rng.randrange(2)
                f=[]
                for i in range(5):
                    start=max(0,m-i)+int((i==4 and drop) or (i==m and vertical))
                    f.append([0]*start+[rng.randrange(1,p),rng.randrange(p),rng.randrange(p)])
                if not any(t[0] for t in f):
                    continue
                e,d,c,b,a = [mul(t,[pow(comb(4,i),-1,p)]) for i,t in enumerate(f)]
                I = add(add(mul(a,e),mul(b,d),-4),mul(c,c),3)
                J = add(add(add(add(mul(a,c,e),mul(b,c,d),2),mul(a,d,d),-1),
                            mul(b,b,e),-1),mul(c,c,c),-1)
                disc = add(mul(I,I,I),mul(J,J),-27)
                if not disc:
                    continue
                v = next(i for i,t in enumerate(disc) if t)
                order = min(i+j for i,t in enumerate(f) for j,x in enumerate(t) if x)
                bound = order*(order-1)+int(not f[order][0])
                assert order==m and bool(not a[0])==drop and bound<=v
                sharp += v==bound
                accepted+=1
                cases+=1
                drops+=drop
    assert (cases,drops)==(1679,664)
    print("Squarefree binary quartics, dropping fibers, sharp cases",cases,drops,sharp)

    # Quadratic fields use the basis (1,w) with w^2 equal to a nonsquare.
    counts=[0]*4
    for p,ext in [(11,1),(13,1),(17,1),(11,2),(13,2)]:
        ns=next(a for a in range(2,p) if pow(a,(p-1)//2,p)!=1)
        def plus(x,y,s=1):
            return ((x[0]+s*y[0])%p,(x[1]+s*y[1])%p)
        def scale(x,a):
            return (x[0]*a%p,x[1]*a%p)
        def times(x,y):
            return ((x[0]*y[0]+ns*x[1]*y[1])%p,(x[0]*y[1]+x[1]*y[0])%p)
        def power(x,n):
            u=(1,0)
            while n:
                if n%2: u=times(u,x)
                x=times(x,x)
                n//=2
            return u
        A=(p-1)//2
        X=list(range(1,p))
        for r,l in [(p+1,2),(2*p,p+1),(p*p,1)]:
            # Subtract the common formal line Z^p T+Z. Remaining columns
            # are 1,Z^l,Z^r. No reduction of formal exponents modulo q-1.
            W=[(int(x>A),-int(x==p-1),int(x==p-1)) for x in X]
            for t in range(p**ext):
                z=(t%p,t//p)
                assert power(z,p**ext)==z
                val=plus(plus((1,0),power(z,r)),power(z,l),-1)
                V=[(0,0)]*A+[(1,0)]*(A-1)+[val]
                seen=set()
                for i,j in combinations(range(len(X)),2):
                    slope=scale(plus(V[j],V[i],-1),pow(X[j]-X[i],-1,p))
                    seen.add((plus(V[i],scale(slope,X[i]),-1),slope))
                labels=set()
                counts[0]+=1
                for c,s in seen:
                    S=[i for i,x in enumerate(X) if plus(c,scale(s,x))==V[i]]
                    if len(S)<A: continue
                    i,j=S[:2]
                    ok=True
                    for col in zip(*W):
                        b=(col[j]-col[i])*pow(X[j]-X[i],-1,p)%p
                        ok &= all((col[h]-col[i]-b*(X[h]-X[i]))%p==0 for h in S)
                    minors=all(((X[j]-X[i])*(col[h]-col[i])-(X[h]-X[i])*(col[j]-col[i]))%p==0
                               for i,j,h in combinations(S,3) for col in zip(*W))
                    assert ok==minors
                    labels.add(ok)
                    counts[1]+=1
                counts[2]+=False in labels
                counts[3]+=len(labels)==2
    assert counts==[993,1454,467,461],counts
    print("Large r: seeds, close lines, exceptional seeds, mixed seeds",counts)


def ordinary_equations():
    from fractions import Fraction as F
    from itertools import product, combinations_with_replacement
    from math import comb, isqrt

    if not __debug__:
        raise SystemExit("Run with assertions enabled, without -O.")


    def rank_cost(m, b):
        """Equation (6), using sums of j and j^2."""
        if m <= 0 or b < 0:
            return 0
        n = min(b, m // 2)
        return ((b + 1) * m * (m + 1) // 2 - (m + 1) * (b + 1) * n
                + (m + 2*b + 3) * n * (n+1) // 2
                - 2 * n * (n+1) * (2*n+1) // 6)


    def direct_cost(m, b):
        return sum((i+1)*(b+1) - max(0, 2*i-m+1)*max(0, b+i-m+1)
                   for i in range(m))


    def t_v(l, v):
        return max(l-1, int(l > 0 and v == 1))


    def f_charge(l):
        return 0 if l < 2 else max(1, l-2)


    def limiting_cost(a, theta, l, v):
        a, theta = F(a), F(theta)
        if a >= 2*theta:
            return v*(a*a/2-theta*a+theta**2)+l*(theta*a-theta**2/2)
        return v*a*a/4+l*(a*theta/2+a**2/8)


    def add_scaled(dst, src, factor, p):
        for key, value in src.items():
            new = (dst.get(key, 0)+factor*value) % p
            if new:
                dst[key] = new
            else:
                dst.pop(key, None)


    def matrix_rank(cols, p):
        """Sparse elimination with a column echelon basis over the prime field."""
        basis = {}
        for vec in cols:
            a = {k: v % p for k, v in vec.items() if v % p}
            while a:
                key = min(a)
                if key in basis:
                    add_scaled(a, basis[key], -a[key], p)
                else:
                    inv = pow(a[key], -1, p)
                    basis[key] = {k: v*inv % p for k, v in a.items()}
                    break
        return len(basis)


    # Monomials are centered at the site. Keys after substitution are (t,V,U).
    def psi(i, j, k, m, p):
        return {(i+j+h, j-h+k, h): comb(j, h) % p
                for h in range(j+1) if i+j+h < m and comb(j, h) % p}


    def sub_poly(poly, p):
        out = {}
        for (i, j, k), value in poly.items():
            add_scaled(out, psi(i, j, k, i+2*j+1, p), value, p)
        return out


    def derivative(poly, coord, p):
        out = {}
        for key, value in poly.items():
            j = key[coord]
            if value*j % p:
                idx = list(key)
                idx[coord] -= 1
                out[tuple(idx)] = value*j % p
        return out


    def order(poly, p):
        return min((key[0] for key in sub_poly(poly, p)), default=10**6)


    def mul_mod(left, right, m, p):
        out = {}
        for (i, j, k), a in left.items():
            for (u, v, w), b in right.items():
                if i+u < m:
                    key = i+u, j+v, k+w
                    out[key] = (out.get(key, 0)+a*b) % p
        return {k: v for k, v in out.items() if v}


    def basis_images(m, b, p):
        return [psi(i, j, k, m, p) for i in range(m)
                for j in range(m-i) for k in range(b+1)]


    def local_checks():
        # For R=Y-TV and W_i=x_i a(Z), the local multiplier for V-a(Z) is
        # -1/x_i. The equality modulo t is in V, including nonzero values.
        for x, z, V in product(range(1, 17), range(17), range(17)):
            a = (z*z+3*z+4) % 17
            value = (x*a-x*V) % 17
            assert (V-a+pow(x, -1, 17)*value) % 17 == 0
        factors = [
            {(0, 1, 0): 1, (1, 0, 1): -1},
            {(0, 2, 0): 1, (1, 1, 1): -1},
            {(0, 0, 1): 1, (0, 2, 0): 1},
            {(0, 2, 0): 1, (1, 1, 1): -2, (2, 0, 2): 1},
            {(0, 0, 2): 1, (0, 1, 0): 2, (1, 0, 0): -1},
            {(0, 1, 2): 1, (1, 0, 3): -1, (3, 0, 0): 1},
        ]
        n_full = n_mod = n_charge = 0
        for p in (3, 7, 17):
            for m in range(1, 8):
                for b in range(6):
                    cols = basis_images(m, b, p)
                    dim = matrix_rank(cols, p)
                    assert dim == rank_cost(m, b)
                    n_full += 1
                    for poly in factors:
                        v = max(k[2] for k in poly)
                        if b < v:
                            continue
                        l = order(poly, p)
                        local = sub_poly(poly, p)
                        right = [mul_mod(local, u, m, p)
                                 for u in basis_images(m, b-v, p)]
                        assert matrix_rank(right, p) == rank_cost(m-l, b-v)
                        assert matrix_rank(cols+right, p) == dim
                        n_mod += 1
            for poly in factors:
                l = order(poly, p)
                v = max(k[2] for k in poly)
                V = derivative(poly, 2, p)
                assert order(V, p) >= t_v(l, v)
                if v == 1:
                    assert order(derivative(V, 1, p), p) >= f_charge(l)
            for i in range(5):
                for j in range(5):
                    # Y-T*V has local order two, including its extra Y-partial charge.
                    R = {(i, j+1, 0): 1, (i+1, j, 1): -1}
                    assert order(R, p) == i+j+2
                    A = derivative(R, 2, p)
                    assert order(A, p) == i+j+1
                    assert order(derivative(A, 1, p), p) >= f_charge(i+j+2)
                    n_charge += 1
        # Include cancellations in every element of a small first-order subspace.
        keys = [(0, 0, 0), (0, 1, 0), (1, 0, 0), (0, 2, 0),
                (0, 0, 1), (1, 0, 1), (0, 1, 1), (0, 2, 1)]
        for values in product(range(3), repeat=len(keys)):
            if not any(values[4:]):
                continue
            R = dict(zip(keys, values))
            l = order(R, 3)
            A = derivative(R, 2, 3)
            assert order(A, 3) >= t_v(l, 1)
            assert order(derivative(A, 1, 3), 3) >= f_charge(l)
            n_charge += 1
        print("local linear algebra OK,", n_full, "full ranks,", n_mod,
              "local multiple ranks,", n_charge, "charges")


    def evaluate(coeffs, x, p):
        y = 0
        for a in reversed(coeffs):
            y = (x*y+a) % p
        return y


    def same_set():
        """All seeds and all degree <= 2 messages on the order-16 subgroup."""
        p, k, A = 17, 3, 5
        points = [pow(3, i, p) for i in range(16)]
        assert len(set(points)) == 16 and A*A < (k-1)*len(points)
        words = [(0, 0, 0) if i < 5 else
                 (x*x % p, x**3 % p, 0) if i < 11 else
                 ((2*x+3) % p, (x**4+1) % p, (i+2) % p)
                 for i, x in enumerate(points)]
        messages = [tuple(evaluate(co, x, p) for x in points)
                    for co in product(range(p), repeat=k)]
        catalog = {}
        bad, good, n_close = set(), set(), 0
        for z in range(p):
            recv = [evaluate(w, z, p) for w in words]
            for msg in messages:
                hits = tuple(i for i in range(16) if msg[i] == recv[i])
                if len(hits) < A:
                    continue
                n_close += 1
                if hits not in catalog:
                    # Compare Vandermonde rank to interpolation on the first k hits.
                    mat = [{i: points[i]**j for i in hits} for j in range(k)]
                    rhs = [{i: words[i][j] for i in hits} for j in range(3)]
                    ok = matrix_rank(mat+rhs, p) == k
                    for i in hits:
                        weights = []
                        for a in hits[:k]:
                            coef = 1
                            for b in hits[:k]:
                                if a != b:
                                    coef *= (points[i]-points[b])*pow(points[a]-points[b], -1, p)
                            weights.append(coef % p)
                        for j in range(3):
                            value = sum(c*words[a][j] for a, c in zip(hits, weights))
                            if value % p != words[i][j]:
                                assert not ok
                                break
                        else:
                            continue
                        break
                    else:
                        assert ok
                    catalog[hits] = ok
                (good if catalog[hits] else bad).add(z)
        # At z=0 the zero message has a sixth hit, which breaks compatibility.
        extra = tuple(i for i in range(16) if words[i][0] == 0)
        assert extra == (0, 1, 2, 3, 4, 11) and not catalog[extra]
        assert n_close == 155 and len(bad) == 17
        assert good == {5, 7, 8, 11, 12, 13, 15, 16}
        print("order 16:", len(messages)*p, "pairs,", n_close, "close,",
              len(bad), "exceptional seeds; both kinds at", sorted(good & bad))



    def global_count(y, b, rate):
        """Unrounded n_N(y,b)/N by closed summation, including fractional part."""
        if b < 0 or y <= 0:
            return F(0)
        b = min(b, int(y / rate))
        f = y/rate - int(y/rate)
        return (b+1)*(y*y/(2*rate)+(1-b)*y/2+rate*b*(b-1)/6+
                      rate*f*(1-f)/2)


    def comparisons():
        roots = [F(1, 10), F(1, 4), F(1, 2), F(3, 5), F(2, 3), F(3, 4),
                 F(4, 5), F(9, 10), F(99, 100)]
        for s in roots:
            for b, x in product(range(7), [F(1, 3), F(2), F(7, 2)]):
                assert global_count(x, b, s*s) == sum(
                    (min(b, j)+1)*(x-s*s*j) for j in range(int(x/(s*s))+1))
            theta = (1-s)/4
            assert (1-s)*theta**2/2-(2-s*s)*theta**3/6 > 0
            big = 10**8
            cap = int(big*theta)
            assert global_count(s*big, cap, s*s) > rank_cost(big, cap)
        assert global_count(F('4.90'), 4, F(1, 4)) == 206
        assert rank_cost(10, 4) == 205
        assert 20*205 < 5000  # seed matrix with a unit surplus per site
        for m, b in product(range(90), range(31)):
            assert direct_cost(m, b) == rank_cost(m, b)
        M = 10**10
        local, gl, vc = 0, 0, 0
        for v, ell, theta in product(range(1, 7), range(13),
                                     [F(1, 20), F(1, 4), F(2, 5), F(3, 4)]):
            B = int(M*theta)
            for a in (F(0), theta, 2*theta-F(1, 100), 2*theta,
                      2*theta+F(1, 100), F(1), F(3, 2)):
                m = int(M*a)
                expr = F(rank_cost(m, B)-rank_cost(m-ell, B-v), M**2)
                assert abs(expr-limiting_cost(a, theta, ell, v)) < F(1, 10**7)
                local += 1
        for s, v, h, theta in product(roots, range(1, 6), [F(5), F(12)],
                                      [F(1, 8), F(2, 5), F(3, 4)]):
            c = F(1)
            x, B = s*M*c, int(M*theta)
            g = (global_count(x, B, s*s)-global_count(x-s*h, B-v, s*s))/M**2
            limit = v*(c-s*theta)**2/2 + h*theta*(c-s*theta/2)
            assert abs(limit-g) < F(1, 10**6)
            gl += 1
        for v, ell, theta in product(range(1, 7), range(30),
                                     [F(1, 100), F(1, 23), F(1, 8)]):
            t = t_v(ell, v)
            a = max(F(0), 1-theta*t/v)
            local_cost = limiting_cost(a, theta, ell, v)
            assert isinstance(local_cost, F)
            if v > 1 and a >= 2*theta:
                assert local_cost <= (F(v, 2)-(v-1)*theta+theta**2*(
                    v-F(1, 2)+F(t, 2)-F(t*t, 2*v)))
            if v == 1 and ell >= 2:
                assert local_cost <= F(1, 2)
                if a >= 2*theta:
                    assert local_cost == F(1, 2)-theta**2*(t*t+t-1)/2
            vc += 1
        print("ranks and dimensions:", local, "local differences,", gl,
              "global differences,", vc, "profiles; first support at .49 = 206 vs 205")


    def profile_checks():
        checked = 0
        for vals in combinations_with_replacement(range(1, 9), 4):
            u = F(sum(vals), 4)
            var = sum((x-u)**2 for x in vals)/4
            lo = F(sum(x*x+x-1 for x in vals), 4)
            hi = F(sum(x*x-x+1 for x in vals), 4)
            for s in (F(1, 4), F(1, 2), F(3, 5), F(2, 3), F(3, 4),
                      F(4, 5), F(5, 6), F(6, 7), F(7, 8)):
                assert lo-u*(u+s) == var+(1-s)*u-1
                assert hi-u*(u-s) == var+1-(1-s)*u
                d = int(u/s)
                slack = (u-s*d)*(u-s*(d-1))
                bound = (d-1)*(2*s*u-d*s*s)
                assert slack >= 0 and bound == u*(u-s)-slack
                if lo <= u*(u+s) and hi <= bound:
                    assert s == F(1, 2) and vals == (2,)*4 and d == 4
                checked += 1
        for t in range(2, 1001):
            assert t*t % (t-1) == 1 % (t-1)
            assert (t*t % (t-1) == 0) == (t == 2)
        # Two factors, possibly repeated. Check the equality conditions with
        # site-by-site vertical indicators and the variance taken per factor.
        split = 0
        for s in [F(1, 2), F(2, 3), F(3, 4), F(4, 5)]:
            for i, j in product(range(4), repeat=2):
                for e1, e2 in product([(1, 0), (0, 1), (1, 1)], repeat=2):
                    xs = ((i, j), (j, i))
                    u = i+j
                    if not u or (1-s)*u > 1:
                        continue
                    if any(m < e for row, ee in zip(xs, (e1, e2))
                           for m, e in zip(row, ee)):
                        continue
                    costs = [F(sum(row[k]*(row[k]-1)+ee[k]
                                   for row, ee in zip(xs, (e1, e2))), 2)
                             for k in range(2)]
                    m = F(u, 2)
                    d = int(m/s)
                    if min(d, m) > 0 and max(costs) <= (d-1)*(2*s*m-d*s*s):
                        assert s == F(1, 2) and i == j == 1 and e1 != e2
                        split += 1
        assert split == 2
        # Fixed numerical profile. This is a relaxation, not a witness.
        s, beta = F(1, 2), F(49, 50)
        for j in range(1, 197):
            th = F(j, 100)
            if th >= 2*beta:
                break
            gap = beta**2/2+2*th*beta-th**2/2-limiting_cost(F(1), th, 3, 1)
            loss = (1-beta*beta)/2+2*(1-beta)*th
            assert gap == -loss-max(F(0), th-F(1, 2))**2/2
            assert gap < 0
        print("moment and discriminant tests:", checked, "profiles,", split,
              "ordered quadratic splits; only t=2 in integral equality test")


    def polyadd(a, b, p, factor=1):
        return [((a[i] if i < len(a) else 0)+
                 factor*(b[i] if i < len(b) else 0)) % p
                for i in range(max(len(a), len(b)))]


    def pmul(a, b, p):
        v = [0]*(len(a)+len(b)-1)
        for i, x in enumerate(a):
            if x:
                for j, y in enumerate(b):
                    v[i+j] = (v[i+j]+x*y) % p
        return v


    def polyscale(a, k, p):
        return [(k*x) % p for x in a]


    def sylvester(a, p):
        """Determinant of the Sylvester matrix of f and f_y over F_p[x].
        The leading coefficient of f in these tests is a unit."""
        d = len(a)-1
        derivative_coeffs = [polyscale(a[i], i, p) for i in range(1, d+1)]
        size = 2*d-1
        rows = []
        for values in (a, derivative_coeffs):
            for i in range(size-len(values)+1):
                rows.append([[0]]*i+values+[[0]]*(size-i-len(values)))
        # Laplace expansion with a subset recurrence, exact polynomial entries.
        D = {0: [1]}
        for row in rows:
            nxt = {}
            for mask, val in D.items():
                for j, elt in enumerate(row):
                    if mask & (1 << j) or not any(elt):
                        continue
                    dest = mask | (1 << j)
                    sign = (-1)**bin(mask >> (j+1)).count('1')
                    nxt[dest] = polyadd(nxt.get(dest, [0]), pmul(val, elt, p), p, sign)
            D = nxt
        return D.get((1 << size)-1, [0])


    def vertical_tests():
        total, tight = 0, set()
        for p in (5, 11, 17):
            for d in range(2, 5):
                for m in range(1, d+1):
                    for vertical in [0, 1]:
                        if m == d and vertical:
                            continue
                        for seed in range(1, 9):
                            a = [[0]*(d+2) for _ in range(d)] + [[1]]
                            for j in range(d):
                                for i in range(max(m-j, 0), d+2):
                                    a[j][i] = (seed*(i+1)**2+j+2*seed*j+3*i*j) % p
                            if m < d:
                                a[m][0] = 1-vertical
                            a[0][m] = 1
                            a[m-1][1] = 1
                            if vertical and m+1 < d:
                                a[m+1][0] = 1
                            D = sylvester(a, p)
                            order0 = next((i for i, x in enumerate(D) if x), 10**6)
                            assert order0 >= m*(m-1)+vertical
                            if order0 == m*(m-1)+vertical:
                                tight.add((m, vertical))
                            total += 1
        assert (2, 1) in tight and (3, 1) in tight
        # For each possible nonzero initial A, solve y A + x B = 0.
        homogeneous = 0
        for p, t in ((5, 1), (5, 2), (5, 3), (7, 2)):
            for a in product(range(p), repeat=t+1):
                if not any(a):
                    continue
                b = (0,)+tuple(-x % p for x in a[:-1])
                R = {(t-j, j, 1): c for j, c in enumerate(a)}
                R.update({(t-j, j, 0): c for j, c in enumerate(b)})
                assert (order(R, p) >= t+1) == (a[-1] == 0)
                if a[-1] == 0:
                    assert order(R, p) == t+1
                    assert not derivative(derivative(R, 2, p), 1, p).get(
                        (0, t-1, 0), 0)
                homogeneous += 1
        print("vertical tangent tests:", total, "Sylvester determinants,", homogeneous,
              "initial forms; sharp cases", sorted(tight))


    def quartic_tests():
        counts = [0, 0, 0]
        for p in (7, 11, 13, 17):
            # At a depressed quartic triple root, J_T=c A_T.
            for w, ct, dt in product(range(p), repeat=3):
                c, d = -w*w % p, 2*w**3 % p
                e = -3*c*c % p
                et = (-6*ct*w*w-4*dt*w) % p
                assert (w**4+6*c*w*w+4*d*w+e) % p == 0
                assert (4*w**3+12*c*w+4*d) % p == 0
                assert (12*w*w+12*c) % p == 0
                assert (c*e-d*d-c**3) % p == 0
                assert (ct*(e-3*c*c)+c*et-2*d*dt) % p == 0
                if not c:
                    assert (et+6*c*ct) % p == 0
                counts[0] += 1
            for b, a, d in product(range(1, p), range(1, p), range(p)):
                c = b*b*a % p
                e = (c*c+d*d*pow(c, -1, p)) % p
                I = (e+3*c*c) % p
                g = d*pow(b*c, -1, p) % p
                assert (c*I-d*d-4*c**3) % p == 0
                assert bool(I) == bool((g*g+4*a) % p)
                if not I:
                    continue
                for y in range(p):
                    C = (y*y+c) % p
                    A = (y**4+6*c*y*y+4*d*y+e) % p
                    U = (2*c*y+d) % p
                    assert (c*A-c*C*C-U*U) % p == 0
                    assert C or U
                    if not C:
                        continue
                    L = U*pow(b*C, -1, p) % p
                    assert (a*A-(a+L*L)*C*C) % p == 0
                    assert ((L*y-b*a)**2-c*(a-L*L+g*L)) % p == 0
                    assert bool((c*C-y*U) % p) == bool((a-L*L+g*L) % p)
                    counts[1] += 1
            # The difference quotient of the Laurent polynomial K_1.
            for x, y in product(range(1, p), repeat=2):
                if x == y:
                    continue
                a, g = -x*y % p, (x+y) % p
                for k2, k1 in product(range(p), repeat=2):
                    km = (-a*(k2*g+k1)) % p
                    def K(t):
                        return (k2*t*t + k1*t + 2 + km*pow(t, -1, p)) % p
                    assert K(x) == K(y)
                    assert (k2*g+k1+km*pow(a, -1, p)) % p == 0
                    if not k2:
                        assert K(x) == (k1*g+2) % p
                    counts[2] += 1
        print("quartic:", counts[0], "triple jets,", counts[1],
              "map values,", counts[2], "branch comparisons")


    def degree_gap():
        # An explicit moving quadratic relation. Lambda = y + T^M/y, mu = y.
        # Phi=U^2-XU+T^M. Test a nontrivial scalar multiplier and degree gap,
        # including a degeneration where a common T factor must be removed.
        for p, m in [(11, 7), (17, 13), (31, 23)]:
            j = max(1, m//6)
            for t, y in product(range(p), range(1, p)):
                X = (y+pow(t, m, p)*pow(y, -1, p)) % p
                assert (y*y-X*y+pow(t, m, p)) % p == 0
            for b in range(1, 15):
                l = 2*b*j
                assert b*j <= l//2
                assert l*(3+1) > (b*j)*(3+2+1)
            # For mu=u+v sqrt(D), the discriminant is 4 v^2 D.
            for u, v, d in product(range(p), range(1, p), range(p)):
                assert ((-2*u)**2-4*(u*u-v*v*d)-4*v*v*d) % p == 0
        # Solve the actual homogeneous slab constraints, with Z-coefficient
        # unknowns. Low part nonzero because the constant term is primitive.
        p, l, j, m = 17, 12, 2, 41
        fields = [[[(1+i+3*i*i+a+2*k) % p for k in range(2)]
                   for i in range(m+1)] for a in range(3)]
        basis = {}
        solution = None
        for ell, z in product(range(l), range(3)):
            v = {(s, e, k+z): fields[s][e-ell][k]
                 for s, e, k in product(range(3), range(l, l+j), range(2))}
            v = {k: x for k, x in v.items() if x}
            coeffs = {(ell, z): 1}
            while v and min(v) in basis:
                key = min(v)
                v0, a0 = basis[key]
                q = -v[key]
                add_scaled(v, v0, q, p)
                add_scaled(coeffs, a0, q, p)
            if not v:
                solution = coeffs
                break
            key = min(v)
            iv = pow(v[key], -1, p)
            basis[key] = tuple({k: x*iv % p for k, x in part.items()}
                               for part in (v, coeffs))
        assert solution
        total = {}
        for (ell, z), x in solution.items():
            add_scaled(total, {(s, i+ell, k+z): fields[s][i][k]
                              for s, i, k in product(range(3), range(m+1), range(2))},
                       x, p)
        assert any(i < l for _, i, _ in total)
        assert any(i >= l+j for _, i, _ in total)
        assert all(not l <= i < l+j for _, i, _ in total)
        print("degree gap: exact polynomial multiplier with", len(solution),
              "terms and zero middle coefficients")


    def shift_r_model(p, m, i, x):
        """Truncate T=x+t and Y=w+y through total translated order three."""
        one = {(0, 0, 0): 1}
        Y = {(0, 0, 0): -i*pow(x, 2*m, p) % p, (0, 1, 0): 1}
        T = {(0, 0, 0): x, (1, 0, 0): 1}
        d = {(j, 0, 0): 2*i*comb(2*m, j)*pow(x, 2*m-j, p) % p
             for j in range(min(3, 2*m)+1)}
        def mul(a, b):
            return {idx: c for idx, c in mul_mod(a, b, 4, p).items()
                    if idx[0]+idx[1] <= 3}
        def plus(a, b, k=1):
            r = dict(a)
            add_scaled(r, b, k, p)
            return r
        C = plus(mul(Y, Y), one)
        U = plus(d, Y, 2)
        A = plus(mul(C, C), mul(U, U))
        H = plus(plus(mul(mul(Y, Y), Y), Y, -1), d, -1)
        B = mul(C, H)
        R = plus(mul(mul(T, A), {(0, 0, 1): 1}), B, -2*m)
        assert order(R, p) == 3
        a = 4*m*i*pow(x, 2*m-1, p) % p
        assert a
        assert R.get((1, 1, 1), 0) == 4*x*a % p
        assert R.get((2, 0, 1), 0) == x*a*a % p
        assert R.get((0, 2, 0), 0) == -4*x*a % p
        assert R.get((1, 1, 0), 0) == -x*a*a % p
        subs = sub_poly(R, p)
        assert subs.get((3, 1, 1), 0) == -4*x*a % p
        assert subs.get((3, 0, 1), 0) == -x*a*a % p
        # Second-order backward Taylor map with ordinary second derivative W.
        # Up to degree 3 the extra cubic remainder only multiplies R_Y of
        # order at least one. Test the cancellation t*DR - 3R modulo t^4.
        for v, w2 in [(0, 1), (1, 0), (2, 3), (p-1, 7), (3, 2)]:
            def ev(poly, deg):
                out = [0]*(deg+1)
                for (j, k, h), coef in poly.items():
                    for l in range(k+1):
                        if j+k+l <= deg:
                            out[j+k+l] += (coef*comb(k, l)*pow(v, h+k-l, p)*
                                           pow(-w2*pow(2, -1, p), l, p))
                return [c % p for c in out]
            r = ev(R, 3)
            dx, dy, dv = [ev(derivative(R, j, p), 2) for j in range(3)]
            dr = [(j+v*k+w2*h) % p for j, k, h in zip(dx, dy, dv)]
            assert r[:3] == [0]*3 and dr[:2] == [0]*2
            assert [0]+dr == [3*c % p for c in r]
        assert order(A, p) == 2 and (0, 2, 0) not in A
        assert (1, 1, 0) in A
        assert order(C, p) == 1
        assert order(derivative(derivative(A, 1, p), 1, p), p) == 1


    def model():
        # The derivative of lambda=(2y+d)/(y^2+1) along the actual equation.
        ntests = 0
        for p in [7, 11, 13, 17]:
            for y, d in product(range(p), repeat=2):
                C, U = (y*y+1) % p, (2*y+d) % p
                A, G = (C*C+U*U) % p, (y**3-y-d) % p
                assert (y*U*U-(y+d)*C*C-(1-y*y-d*y)*G) % p == 0
                if not A*C*U % p:
                    continue
                L = U*pow(C, -1, p) % p
                f = C*G*pow(A, -1, p) % p
                ldot = (d*pow(C, -1, p)+2*(C-y*U)*pow(C*C, -1, p)*f) % p
                assert (ldot*(L*L+1)-L*(L*L-1)) % p == 0
                assert ((1+pow(L*L, -1, p))*ldot-L+pow(L, -1, p)) % p == 0
                ntests += 1
        print("derivation descent:", ntests, "regular finite-field pairs")
        for m, p, i in [(3, 37, 6), (4, 97, 22), (7, 113, 15), (49, 1373, 668)]:
            N = 4*m+4
            assert p > N and all(p % j for j in range(2, isqrt(p)+1))
            assert (p-1) % (4*m) == (i*i+1) % p == 0
            points = [x for x in range(1, p) if pow(x, 4*m, p) == 1]
            pads = [x for x in range(1, p) if pow(x, 4*m, p) != 1][:4]
            assert len(points) == 4*m and len(pads) == 4
            for x in points:
                shift_r_model(p, m, i, x)
            candidates = [(h, v) for h in (1, -1) for v in range(p)
                          if (v*v-2*i*h) % p == 0]
            assert len(candidates) == 4
            signatures = set()
            for h, v in candidates:
                # Formal identities and their first five Taylor coefficients.
                # Degrees are < p, so zero on the field is a polynomial identity.
                assert 5*m < p
                hits = []
                for x in range(p):
                    P = (h+v*pow(x, m, p)) % p
                    d = 2*i*pow(x, 2*m, p) % p
                    C = (P*P+1) % p
                    U = (2*P+d) % p
                    A = (C*C+U*U) % p
                    B = C*(P**3-P-d) % p
                    assert (U-h*C) % p == 0
                    assert (m*(P-h)*A-2*m*B) % p == 0
                    if x in points and (P+i*pow(x, 2*m, p)) % p == 0:
                        hits.append(x)
                    if x in pads:
                        assert P
                assert len(hits) == 2*m
                signatures.add(tuple(hits))
                for x in hits:
                    def jet(m0, c0, c1):
                        return [(c1*comb(m0, j)*pow(x, m0-j, p)+int(j == 0)*c0) % p
                                if j <= m0 else 0 for j in range(6)]
                    def mul(a0, b0):
                        return pmul(a0, b0, p)[:6]
                    yj, dj = jet(m, h, v), jet(2*m, 0, 2*i)
                    cj = polyadd(mul(yj, yj), [1], p)
                    uj = polyadd(polyscale(yj, 2, p), dj, p)
                    aj = polyadd(mul(cj, cj), mul(uj, uj), p)
                    hj = polyadd(polyadd(mul(mul(yj, yj), yj), yj, p, -1), dj, p, -1)
                    tj = polyscale(polyadd(yj, [h], p, -1), m, p)
                    assert not any(polyadd(mul(aj, tj), mul(cj, hj), p, -2*m))
            assert len(signatures) == 4
            for v in [i, -i]:
                assert (v*v+1) % p == 0
                hits = [x for x in points if (v+i*pow(x, 2*m, p)) % p == 0]
                assert len(hits) == 2*m
                signatures.add(tuple(hits))
            assert len(signatures) == 6
            if m == 49:
                assert pads == [2, 3, 4, 5]
                # Scale the marked values by B(Z)=Z^p, keeping Gamma fixed.
                # The six exhibited messages coalesce at the exceptional specialization B=0.
                messages = candidates + [(i,0),(-i,0)]
                samples = [(pow(x,m,p), -i*pow(x,2*m,p)%p) for x in points]
                for z in (0,1,2,3,p-1):
                    B=pow(z,p,p)
                    assert all((2*B*(B*w) + B*B*(2*i*t*t))%p==0 for t,w in samples)
                    scaled = {(B*h%p, B*v%p) for h,v in messages}
                    assert len(scaled)==(6 if B else 1)
                    for h,v in scaled:
                        assert sum((h+v*t-B*w)%p==0 for t,w in samples)==(2*m if B else 4*m)
                assert pow(-pow(4, -1, p), (p-1)//196, p) == 1179
                assert 1+max(4*50, 4*m, 50+2*m) == 201
                assert max(201+50, 5*50, 2*50+2*m) == 251
                assert F(2*m, N) == F(49, 100) and (2*m)**2 < m*N
                assert candidates == [(1, 669), (1, 704), (-1, 667), (-1, 706)]
            print("quartic model: p =", p, "N =", N, "k =", m+1,
                  "triple contacts =", len(points), "six messages with", 2*m, "hits")


    def seed_checks():
        # Test the two normalization identities, varying the seed by a scale
        # and then by its p-th power. Gamma_z = b_z T^m, a_z = b_z^2.
        # The logarithmic derivative in Z would vanish for a hidden p-th power.
        count = 0
        for p, m in [(11, 5), (17, 8), (37, 18)]:
            for z, w, t in product(range(1, p), range(1, p), range(1, p)):
                gz, gw = z*pow(t, m, p) % p, w*pow(t, m, p) % p
                assert (gz*gz*w*w-gw*gw*z*z) % p == 0
                scale = gw*pow(gz, -1, p) % p
                assert (scale*scale*z*z-w*w) % p == 0
                assert (scale*z-w) % p == 0
                assert (m*z*pow(t, m-1, p)-m*pow(t, -1, p)*gz) % p == 0
                count += 1
            coeff = {(0, p): 1, (m, 0): 1}
            assert not any(j % p for i, j in coeff)
            descended = {(i, j//p): a for (i, j), a in coeff.items()}
            assert any(j % p for i, j in descended)
            for j in range(1, p+1):
                assert (j % p == 0) == (j == p)
        # Exact Z-logarithmic derivative on products of powers of moving factors.
        # After division, only distinct factors occur in the denominator.
        for p in [11, 17]:
            for z in range(1, p):
                terms = [(1, 3), (2, 6), (3, -2), (4, 1)]
                den, num = [1], [0]
                for a, k in terms:
                    f = [-a*z % p, 1]
                    num = polyadd(pmul(num, f, p), den, p, -a*k)
                    den = pmul(den, f, p)
                assert len(den)-1 == 4 and len(num)-1 <= 4
                for t in range(p):
                    if evaluate(den, t, p):
                        assert (evaluate(num, t, p)-evaluate(den, t, p)*sum(
                            -a*k*pow(t-a*z, -1, p) for a, k in terms)) % p == 0
        # Bidegree estimates for the implicit-branch recurrence and hit resultant.
        for s, H in product(range(1, 6), [1, 3, 11]):
            for j in range(1, 25):
                for b in range(s+1):
                    for w in ([0] if b == 0 else range(b, j+1)):
                        if b == 1 and w == j:
                            continue
                        slack = 2*j-2-(2*w-b)
                        assert slack >= 0
                        assert (1+2*w-b+slack)*H == (2*j-1)*H
                        assert (s-b)+b+(2*w-b+slack)*(s-1) == 1+(2*j-1)*(s-1)
                assert s*(1+2*j*H)+H*(1+2*j*s) == s+H+4*j*s*H
        print("seed normalizations:", count, "and implicit degree recurrences OK")


    def quantitative():
        checked = 0
        for t, ell, M in product(range(11), range(1, 6), range(1, 251)):
            if M <= 24*t+4*ell:
                continue
            n = (M+1)//2
            assert n > 12*t+2*ell
            assert F(n-4*t, 2) > 4*t+ell
            assert n+2*t < M
            checked += 1
        for j in range(1, 501):
            assert 2*(j-1) >= j-j%2
        N, M, m, A = 200, 196, 49, 98
        t = max(0, 2*m-A+N-M)
        assert t == 4 and M//2 == 98 > 12*t+2 == 50
        assert F(A, N) == F(49, 100) and F(m+1, N) == F(1, 4)
        # Verify (29) directly with general B, E and Y.
        maps = 0
        for p in [7, 11, 13, 17]:
            for b, e, y in product(range(1, p), range(p), range(p)):
                C = (y*y+b*b) % p
                U = (2*b*y+e) % p
                G = e*pow(b*b, -1, p) % p
                if not C*U % p:
                    continue
                L = U*pow(C, -1, p) % p
                Q = (L-pow(L, -1, p)) % p
                assert ((L*y-b)**2-b*b*L*(G-Q)) % p == 0
                assert (Q == 0) == ((U-C)*(U+C) % p == 0)
                maps += 1
        print("structured .49 branch:", checked, "degree comparisons,", maps,
              "quadratic identities; exact instance t=4, M/2=98 > 50")



    def auxiliary_resultant(f, g, p):
        """Resultant of two fiber polynomials with polynomial coefficients."""
        n = len(f)+len(g)-2
        a = [1]
        dp = {0: a}
        for coeffs in (f, g):
            for i in range(n-len(coeffs)+1):
                row = [[0]]*i+coeffs+[[0]]*(n-i-len(coeffs))
                nxt = {}
                for mask, v in dp.items():
                    for j, b in enumerate(row):
                        if mask & (1 << j) or not any(b):
                            continue
                        k = mask | (1 << j)
                        sign = (-1)**bin(mask >> (j+1)).count('1')
                        nxt[k] = polyadd(nxt.get(k, [0]), pmul(v, b, p), p, sign)
                dp = nxt
        return dp.get((1 << n)-1, [0])


    def numerical_reduction():
        beta = F(49, 50)
        first = lambda u: 31*u/30-F(199, 900)
        second = lambda u: 57*u/50-F(1448, 3750)
        theta = F(1, 5)
        checks = 0
        for v, value in [(2, F(1049, 122500)), (3, F(13947, 245000)),
                         (4, F(6449, 61250))]:
            for u in (F(v-1, 2), F(v, 2), F(5), F(93, 10)):
                z0 = u/beta
                b = (theta-theta**2/2)/(v*(1-theta)+(1+z0)*theta)
                assert v*b < 2*theta
                G = v*(beta-theta/2)**2/2+(u+F(1, 2))*theta*(beta-theta/4)
                C = limiting_cost(F(1), theta, z0+1, v)
                assert G-C == value+F(57, 24500)*(u-F(v-1, 2))
                for ell in range(75):
                    a = max(F(0), 1+b*(z0-max(0, ell-1)))
                    assert limiting_cost(a, theta, ell, v) <= C
                    checks += 1
                assert 1+b*(z0-73) <= 0
        for u in (F(0), F(1, 2), F(2), F(9, 4), F(5, 2), F(9)):
            for x, y in [(theta, first(u)), (F(1, 2), second(u))]:
                G = beta**2/2 + u*x*(beta-x/4)
                assert G == limiting_cost(F(1), x, y+1, 1)
            assert first(u) > u-F(1, 4)
        excess = lambda u: (2*u+1)*second(u)-u*u-1-u*(u+F(1, 2))
        assert excess(F(5, 2)) == F(83, 2500)
        assert excess(F(7, 2)) > excess(F(5, 2))
        assert excess(F(9, 2))-2*excess(F(7, 2))+excess(F(5, 2)) > 0
        assert (F(2)*second(F(5, 2)) + F(6)*F(57, 50)-10-F(1, 2)) > 0
        upper = F(3948, 1775)
        assert F(3, 2)*second(upper)-2 == upper-1 and upper < F(2225, 1000)
        for u in [F(2), upper, F(5, 2)]:
            gap = 4*second(u)-F(7, 2)-(F(9, 2)*u-4)/2-F(3, 2)*(u-1)
            assert gap >= F(283, 3750)
            assert 9*u/2-4 == (5*u+4*(u+F(1, 2)))/2-5
        for d in [2, 3, 4]:
            # Affine functions on the triangle for u, u_C and maximal content.
            for u in (F(d, 2), F(5, 2)):
                for uc in (F(1, 2), (u-F(d-2, 2))/2):
                    a2 = u-2*uc-F(d-2, 2)
                    L = (u+F(1, 2))/2+F(5, 2)*(uc-F(1, 2))
                    strict = d-2+a2+2*L/d
                    bound = {2: 7*u/4-1, 3: 4*u/3, 4: 5*u/4+F(1, 8)}[d]
                    assert strict <= bound < second(u)+1
        for d in [2, 3]:
            for n, m, vert in product(range(8), range(d+1), [0, 1]):
                if vert and (not m or m == d):
                    continue
                ell = m+vert if not n else m+n+1
                delta = m*(m-1)+vert
                if d == 2:
                    assert ell-1 <= delta+2*n
                    assert 2*m+vert <= 2+delta
                else:
                    assert 2*(ell-1) <= delta+1+3*n
        for t in range(-1, 40):
            lower_r = t*t+t-1
            jneed = 4*t-F(7, 2)-F(lower_r, 2)
            assert jneed <= {2: 2, 3: 3, 4: 3, 5: 2}.get(t, 0)
            for n in range(41):
                j = t-n
                if j > 4 or (j == 4 and n == 0):
                    continue
                inum = 2*n+{2: 1, 3: 2 if n else 3, 4: 4}.get(j, 0)
                assert inum >= F(3*t, 2)-2
        # Actual local intersections of radial leading forms, including content.
        tests = 0
        for p, t, z in product([7, 11], range(1, 5), range(1, 6)):
            f, g = [[0]*(t+2) for _ in range(t+2)], [[0]*(t+2) for _ in range(t+2)]
            for j in range(t):
                f[j][t-j] = pow(z, j, p)
                g[j+1][t-1-j] = -pow(z, j, p) % p
            f[t+1][0] = 1
            g[0][t+1] = z
            g[t+1][0] = (z+1) % p
            det = auxiliary_resultant(f, g, p)
            val = next((i for i, x in enumerate(det) if x), 10**6)
            assert val >= t*t+t-1
            tests += 1
        # Binary invariant transformations, plus J=0 on the singular fiber.
        invchecks = 0
        for p in [7, 11, 13]:
            def invariants(a, b, c, d, e):
                return ((a*e-4*b*d+3*c*c) % p,
                        (a*c*e+2*b*c*d-a*d*d-b*b*e-c**3) % p)
            for a, b, c, d in product(range(p), repeat=4):
                e = (3*a+b*b+2*c*d+1) % p
                r = (a+b+c+d+1) % p
                I, J = invariants(a, b, c, d, e)
                assert (I, J) == invariants(e, d, c, b, a)
                assert (I, J) == invariants(a, b+a*r, c+2*b*r+a*r*r,
                    d+3*c*r+3*b*r*r+a*r**3, e+4*d*r+6*c*r*r+4*b*r**3+a*r**4)
                assert (I*pow(2, 4, p) % p, J*pow(2, 6, p) % p) == invariants(
                    16*a, 8*b, 4*c, 2*d, e)
                i0, j0 = invariants(a, b, c, 0, 0)
                assert j0 or not i0
                invchecks += 1
        print("unrestricted .49 reduction:", checks, "profile tests,", tests,
              "local resultants,", invchecks, "invariant tests; u <=", upper)



    def explicit_agreement():
        eps = F(1, 10**7)
        beta = 1-eps
        assert beta/2 == F("0.49999995") == F(9999999, 20000000)
        assert beta/2 > F(49, 100)
        xmax = F(72, 5)*eps
        for u in [F(2), 2+xmax, F(3948, 1775)]:
            assert (8+4*u)/3 < 6
            bound = (beta**2/2+u*(beta/2-F(1, 16))-F(5, 8))/F(3, 8)
            assert bound >= 2+7*(u-2)/6-6*eps
        for t in range(-1, 65):
            assert t*t+t-1 == 5+5*(t-2)+(t-2)**2 >= 5+6*(t-2)
        assert (7-F(9, 2))*xmax == 36*eps
        assert 5*F(7, 6) > F(9, 2) and xmax/2 < 8*eps
        assert 31+8 == 39 and 32+39 == 71 and 39+71 < 111
        assert F(1, 2)+111 < 112 and 32+2*112 == 256
        assert 256 <= 260 and (256+260)//2 <= 260
        assert 3*260 == 780 and F(111+260, 2) < 186
        low = F(1, 2)-186*eps
        high = F(3, 4)+24*eps
        assert F(1, 2)+16*eps < 1 and high < 1
        assert F(1, 2)+24*eps <= high
        assert 8*260+2*520 == 3120
        assert F(175000, 54) > 3120 and 27*2 == 54
        assert 2*350000*eps < low
        assert 3*(350000+260) < 1060000
        assert 260+350000+520 < 1060000
        assert (3*1060000+260)*eps < low
        poles = high+(2*1060000+520)*eps
        assert poles < 1-111*eps
        assert 4*1060520*eps < low
        assert high+(780+1820)*eps < 1
        assert (780+1820)*eps < low
        for length in (10**8, 10**9, 10**10, 10**11+19):
            D = eps*length
            l = int(175000*D)
            assert l//54 > 3120*D
            hits = -((-9999999*length)//20000000)
            assert hits*hits < (length//4-1)*length
        print("explicit unrestricted quarter rate:", beta/2,
              "pole budget", poles, "affine height cap", 4*1060520*eps,
              "gamma lower bound", low)

    comparisons()
    profile_checks()
    local_checks()
    vertical_tests()
    quartic_tests()
    degree_gap()
    model()
    quantitative()
    numerical_reduction()
    explicit_agreement()
    seed_checks()
    same_set()
    print("All finite checks passed. The limiting and algebraic arguments require proof review.")




def local_ranks():
    from collections import Counter, defaultdict
    from fractions import Fraction as F
    from itertools import combinations_with_replacement, product
    from math import comb, factorial, prod



    if not __debug__:
        raise SystemExit("Enable assertions when running this script.")

    # (rate, agreement, number of jet variables, grade coefficient, S/m)
    ROWS = (
        (F(1, 4), F(7, 20), 1671, F(1), F("245.158384")),
        (F(1, 4), F(2, 5), 134, F(5, 8), F("26.506267")),
        (F(1, 4), F(9, 20), 27, F(2, 5), F("6.243098")),
        (F(1, 4), F(49, 100), 9, F(1, 4), F("2.072578")),
        (F(1, 2), F(3, 5), 2686, F("1.15"), F("328.605957")),
        (F(1, 2), F(33, 50), 82, F("0.59"), F("14.154703")),
        (F(1, 8), F(3, 10), 22, F("0.325"), F("6.045449")),
        (F(9, 10), F(47, 50), 685, F("0.745"), F("71.039205")),
    )
    M = 10**14
    ETA = F(1, 10**7)


    def rising(x, n):
        a, b = x.numerator, x.denominator
        return F(prod(a + j * b for j in range(n)), b**n)


    def check_volume(rho, alpha, n, x, s):
        # Normalize by the first simplex volume. Work with integer numerators
        # so even the last small margin can be checked without a floating log.
        p = x / (x + n)
        a = alpha - ETA
        assert 0 < rho < a < alpha < 1 and 0 < p < a
        assert M * s == int(M * s) and 0 < a * M - 1
        J = n * x + n * (n - 1) // 2
        P = rising(x + rho, n) / rising(x, n)
        assert rising(x, n) / rising(x + 1, n) == p

        def positive(u, v, w, z):
            # u^(n+1) > P*(v^(n+1) + p*(w^(n+1)-z^(n+1)))
            d = max(t.denominator for t in (u, v, w, z))
            if any(d % t.denominator for t in (u, v, w, z)):
                d = prod(t.denominator for t in (u, v, w, z))
            assert all(0 < t * d == int(t * d) for t in (u, v, w, z))
            U, V, W, Z = (pow(int(t * d), n + 1) for t in (u, v, w, z))
            left = U * P.denominator * p.denominator
            right = P.numerator * (V * p.denominator + p.numerator * (W - Z))
            assert left > right > 0
            return (left - right) * 10**6 // right

        limit = positive(s + alpha, s, s + 1, s)
        finite = positive(s + a - F(1, M), s + J / M, s + 1 + (J + n) / M, s + (J + n) / M)
        assert limit >= finite > 0
        return finite


    def log_unit(x):
        assert 1 <= x <= 2
        z = (x - 1) / (x + 1)
        t, power, total = 24, z, F(0)
        for i in range(t):
            total += 2 * power / (2 * i + 1)
            power *= z * z
        return total, total + 2 * power / ((2 * t + 1) * (1 - z * z))


    LOG2 = log_unit(F(2))


    def log_bounds(x):
        assert isinstance(x, F) and x > 0
        e = x.numerator.bit_length() - x.denominator.bit_length()
        if x < F(2) ** e:
            e -= 1
        a, b = log_unit(x / (F(2) ** e))
        return a + min(e * v for v in LOG2), b + max(e * v for v in LOG2)


    def old_fails(r, a, n):
        # Uniform in the REAL variable pi in (0,a) and in every n' <= n.
        c, d = r / (2 * n), a - r
        assert d > 0 and 1 - r - c > 0

        def deriv(u):
            return c - (d + c) * u + (1 - r - c) * u * u + c * u**3

        lo, hi = F(0), (d + c) / (2 * (1 - r - c))
        assert 0 < hi < a and deriv(lo) > 0 > deriv(hi)
        for _ in range(28):
            mid = (lo + hi) / 2
            if deriv(mid) > 0:
                lo = mid
            else:
                hi = mid
        assert 0 < lo < hi and deriv(lo) > 0 >= deriv(hi)

        def upper(left, h):
            return (
                -d * log_bounds(left)[0]
                + a * log_bounds(a)[1]
                + (1 - a) * log_bounds(1 - a)[1]
                - (1 - a) * log_bounds(1 - h)[0]
                - c * (1 - h) ** 2 / h
            )

        assert max(upper(lo, hi), upper(a, a)) < 0


    def asymptotic_inputs():
        # Bounds on the derivatives of the two single-factor remainders.
        count = 0
        for r in (F(1, 16), F(1, 4), F(1, 2), F(9, 10)):
            C = r * (1 - r) / 2
            for b in range(1, 31):
                y = F(7, b)
                dp = r / (1 + r * y) - r / (1 + y)
                dh = r - r / (1 + y)
                assert dp == 2 * C * y / ((1 + r * y) * (1 + y))
                assert 2 * C * y / (1 + y) ** 2 <= dp <= 2 * C * y
                assert r * y / (1 + y) ** 2 <= dh <= r * y
                count += 1
            for delta in (F(1, 10), F(1, 50), F(1, 1000)):
                for x in (1 + C / delta, 1 + F(1, 8) / delta):
                    assert C * (1 / x + 1 / (x * x)) < delta
        return count


    def exponents():
        margins = (54, 987, 747, 2451, 22, 544, 2960, 47)
        assert len(margins) == len(ROWS)
        for (r, a, n, x, s), expected in zip(ROWS, margins):
            ppm = check_volume(r, a, n, x, s)
            assert ppm == expected
            old_fails(r, a, n)
            print(
                "  rho={} alpha={} n={} finite surplus >= {} ppm, old excluded through n".format(
                    r, a, n, ppm
                )
            )
        for d, exponent in ((F(1, 100), 19), (F(1, 1000), 226)):
            r = F(1, 4)
            a = r + d
            q = r / (a * a)
            assert q > 1
            lower = r * log_bounds(q)[0] - r + a * a
            assert lower > d * (exponent * LOG2[1] + 1 - 1 / q)
            print("  rho=1/4 delta={} local rank comparison requires n > 2^{}".format(d, exponent))


    def weight(a):
        return sum(i * j for i, j in enumerate(a))


    def vectors(n, B):
        for degree in range(B + 1):
            for seq in combinations_with_replacement(range(n), degree):
                yield tuple(seq.count(i) for i in range(n))


    def compress(A, i):
        fibers = Counter(a[:i] + a[i + 1 :] for a in A)
        return {b[:i] + (j,) + b[i:] for b, c in fibers.items() for j in range(c)}


    def put(row, piv, p):
        while row:
            k = min(row)
            v = row[k]
            if k not in piv:
                inv = pow(v, -1, p)
                piv[k] = {j: t * inv % p for j, t in row.items()}
                return
            for j, t in piv[k].items():
                value = (row.get(j, 0) - v * t) % p
                if value:
                    row[j] = value
                else:
                    row.pop(j, None)


    def col(a, m, c, kind):
        # Entries indexed by t-exponent and output monomial.
        n = len(a)
        zero = (0,) * n
        units = [tuple(int(i == j) for i in range(n)) for j in range(n)]
        d = {(0, zero): 1}
        for j, b in enumerate(a):
            if kind == "back":
                parts = (
                    [(0, zero, c)] + [(i + 1, units[i], (-1) ** i) for i in range(n)]
                    if not j
                    else [(0, units[j - 1], 1)]
                )
            else:
                parts = [(1, units[j], 1)]
                parts.append((0, units[j - 1], 1) if j else (0, zero, c))
            for _ in range(b):
                h = Counter()
                for (u, v), f in d.items():
                    for t, w, g in parts:
                        if g and t + u < m:
                            h[(t + u, tuple(x + y for x, y in zip(w, v)))] += f * g
                d = h
        return d


    def rank(A, m, p, c=0, kind="bi", graded=False):
        piv = defaultdict(dict)
        for a in sorted(A):
            d = col(a, m, c, kind)
            for b in range(m):
                row = {(t + b, v): f % p for (t, v), f in d.items() if f % p and t + b < m}
                k = (sum(a), weight(a) - b) if graded else 0
                if graded:
                    assert all((sum(v), weight(v) + sum(v) - t) == k for t, v in row)
                put(row, piv[k], p)
        return sum(map(len, piv.values()))


    def check_blocks(A, m, R):
        n = len(next(iter(A)))
        counts = 0
        for h in range(n):
            for j in range(h, n):
                b = j - h + 1
                price = [sum(a) - sum(a[h : j + 1]) + b * a[h] for a in A]
                assert sum(max(0, m - u) for u in price) <= R
                counts += 1
        return counts


    def test_compressions():
        ranges = list(product(range(2), repeat=3))
        samples = 0
        for mask in range(1, 1 << len(ranges)):
            A = {a for j, a in enumerate(ranges) if mask >> j & 1}
            p, m = 7, 2 + mask % 4
            R = rank(A, m, p, 2, "back")
            assert R == rank(A, m, p, 1)
            check_blocks(A, m, rank(A, m, p))
            for j in range(3):
                B = compress(A, j)
                assert len(B) == len(A) and sum(map(sum, B)) <= sum(map(sum, A))
                newR = rank(B, m, p)
                assert newR <= R
                A, R = B, newR
            assert all(compress(A, j) == A for j in range(3))
            samples += 1
        for p in (7, 11, 17):
            for n in (2, 3, 4):
                for r in range(5):
                    A = {
                        a
                        for a in vectors(n, 5)
                        if (sum((j + 2) ** 2 * z for j, z in enumerate(a)) + r) % 7 < 2
                    }
                    m = 4
                    R = rank(A, m, p, 3)
                    for j in range(n):
                        A = compress(A, j)
                        low = rank(A, m, p)
                        assert low <= R
                        R = low
                    samples += 1
        return samples


    def example():
        # The unrestricted column and row counts retain all shifts 0,...,m-1.
        n, degree, W, m = 4, 4, 6, 4
        A = {a for a in vectors(n, degree) if sum(a) == degree and weight(a) <= W}
        cols = Counter(weight(a) - j for a in A for j in range(m))
        ambient = [a for a in vectors(n, degree) if sum(a) == degree]
        rows = Counter(weight(a) + degree - j for a in ambient for j in range(m))
        plain = sum((cols & rows).values())
        # With the grade range artificially extended on the input side.
        coarse = sum(min(sum(weight(a) >= g for a in A), c) for g, c in rows.items())
        R = rank(A, m, 101, kind="back", graded=True)
        assert R == rank(A, m, 101, graded=True)
        assert (len(A), R, coarse) == (20, 26, 28)
        assert plain == 28
        return len(A), R, plain


    def direct_tests():
        total, blocks, linear = 0, 0, 0
        for n in range(1, 5):
            for cap in range(1, 5):
                for W in sorted({0, cap // 2, cap, cap * (n - 1)}):
                    A = {a for a in vectors(n, cap) if weight(a) <= W}
                    for m in (1, 2, 4, 6):
                        R = rank(A, m, 101, kind="back", graded=True)
                        assert R == rank(A, m, 101, graded=True) == rank(A, m, 101, 9)
                        blocks += check_blocks(A, m, R)
                        total += 1
                        E = sum(map(sum, A))
                        for h in range(n):
                            u = sum(a[h] for a in A)
                            for j in range(h, n):
                                mass = sum(sum(a[h : j + 1]) for a in A)
                                for b in (F(1, 7), F(1, 4), F(1, 2), F(7, 8)):
                                    K = R / b + E - m * len(A)
                                    assert mass <= K + b * (j - h + 1) * u
                                    linear += 1
                        if len(A) == comb(n + cap, n):
                            full = sum(max(0, m - n * a[0]) for a in A)
                            assert R == full
        return total, blocks, linear


    def slice_tests():
        trials = 0
        for cap in range(31):
            for b in range(1, 18):
                for a in range(1, b + 1):
                    u = F(a, b)
                    y = (cap + 1) * u
                    j = int(y)
                    s = F(j * (j - 1), 2) + j * (y - j)
                    assert s / (cap + 1) <= u * u * cap / 2
                    trials += 1
        return trials


    def finite_split():
        # Directly compare both ranks with the two separate counts and
        # the positive-part sums, including fractional grades.
        total = active = 0
        for n in range(1, 5):
            for x, r, a in ((F(1, 2), F(1, 4), F(3, 5)), (F(2, 3), F(1, 3), F(7, 10))):
                for m in (3, 4, 5, 6):
                    for S in (F(0), F(3, 2), F(2)):
                        T = m * a + S - 1
                        V = list(vectors(n, int(T / (x + r))))
                        A = {
                            v
                            for v in V
                            if r * sum(v) < m * a - 1 and (x + r) * sum(v) + weight(v) < T
                        }
                        R = rank(A, m, 101, kind="back")
                        assert R == rank(A, m, 101)
                        left = sum(m * a - r * sum(v) for v in A)
                        high = sum(1 for v in A for j in range(m) if x * sum(v) + weight(v) - j > S)
                        out = list(vectors(n, int((S + m) / (x + 1))))
                        low = sum(
                            1 for v in out for j in range(m) if (x + 1) * sum(v) + weight(v) - j <= S
                        )
                        assert R <= high + low

                        def vol(y, b, n=n):
                            return sum(
                                max(0, b - y * sum(v) - weight(v)) for v in vectors(n, int(b / y))
                            )

                        diff = vol(x + r, T) - vol(x, S) - vol(x + 1, S + m) + vol(x + 1, S)
                        assert left - high - low >= diff
                        J = n * x + n * (n - 1) // 2
                        bound = (
                            T ** (n + 1) / rising(x + r, n)
                            - (S + J) ** (n + 1) / rising(x, n)
                            - ((S + J + n + m) ** (n + 1) - (S + J + n) ** (n + 1)) / rising(x + 1, n)
                        ) / factorial(n + 1)
                        assert diff >= bound
                        total += 1
                        active += int(bool(A))
        return total, active


    def compare_at_rational_endpoints():
        """Check (C.19), (C.20) with unequal orders and exact log enclosures."""
        checked = 0
        for n in (1, 2, 3, 5):
            for w in (1, 3, 6):
                A = {a for a in vectors(n, 4) if weight(a) <= w}
                mass = [F(sum(a[i] for a in A), len(A)) for i in range(n)]
                mean = sum(mass)
                orders = (0, 1, 3, 4, 7)
                c = F(sum(rank(A, m, 101) for m in orders), len(orders) * len(A))
                mbar = F(sum(orders), len(orders))

                def primitive(y, mass=mass):
                    return sum(u * min(1, max(0, y - i)) for i, u in enumerate(mass))

                for a in (F(1, 5), F(1, 4), F(3, 5), F(9, 10)):
                    K = c / a + mean - mbar
                    assert K >= max(mass) * (1 - a)
                    for q in (F(11, 10), F(2), F(7, 2), F(9)):
                        logq = log_bounds(q)[1]
                        assert (logq - a * (q - 1)) * mean <= (log_bounds(n * q)[0] + 1 - 1 / q) * K
                        for step in range(4 * n + 1):
                            z = F(step, 4)
                            val = mass[int(z)] if z < n else 0
                            assert primitive(q * z) - primitive(z) <= K + a * (q - 1) * z * val
                            checked += 1
        return checked


    def sparse_spatial():
        """Rank of a spatial projection in Section C.6, including repeated residues."""
        count = 0
        for p in (5, 7, 11):
            for m in range(1, 5):
                for site in (1, 2, p - 1):
                    for length in (2, 5, 9, 13):
                        for step in (1, 2, p, p + 1):
                            exponents = [1 + step * j for j in range(length)]
                            piv = {}
                            for power in exponents:
                                row = {
                                    b: comb(power, b) * pow(site, power - b, p) % p
                                    for b in range(min(power + 1, m))
                                }
                                put({b: v for b, v in row.items() if v}, piv, p)
                            assert len(piv) == min(m, len({power % p for power in exponents}))
                            if len(piv) < m:
                                assert length <= (m - 1) * (1 + max(exponents) // p)
                            count += 1
        return count


    def optimize_ratio():
        # Choose u first so the optimizer is rational. Compare the ratio with
        # both exact neighboring values and its stationary-value formula.
        count = 0
        for n in range(1, 12):
            for x in (F(1, 4), F(1), F(5, 2)):
                p = x / (x + n)
                for u in (F(5, 4), F(4, 3), F(2)):
                    a = p * u**n / (1 - p + p * u**n)

                    def value(t, a=a, p=p, n=n):
                        return (1 - a + a * t) ** (n + 1) / (1 - p + p * t ** (n + 1))

                    assert p < a < 1
                    assert value(u) == (1 - a + a * u) ** n * (1 - a) / (1 - p)
                    assert value(u) > max(value(F(1)), value(u - F(1, 10)), value(u + F(1, 10)))
                    count += 1
        return count


    def endpoint_tests():
        """Order-zero reduction and the high-rate entropy estimate in Section C.4."""
        order_zero = high_rate = 0
        for i in range(1, 10):
            for j in range(i + 1, 11):
                rho, alpha = F(i, 10), F(j, 10)
                for k in range(1, 20):
                    x = F(k, 7)
                    p = x / (x + 1)
                    if p >= alpha:
                        continue
                    score = alpha**2 / p + (1 - alpha) ** 2 / (1 - p)
                    assert score == 1 + (alpha - p) ** 2 / (p * (1 - p))
                    assert x * (score - 1) == (alpha - (1 - alpha) * x) ** 2
                    assert (score > 1 + rho / x) == ((alpha - (1 - alpha) * x) ** 2 > rho)
                    order_zero += 1
        for c in (F(5, 2), F(3), F(4), F(6)):
            for d in (F(1, 50), F(1, 100), F(1, 500)):
                rho, alpha = 1 - c * d, 1 - (c - 1) * d
                assert 0 < rho < alpha < 1 and alpha**2 < rho
                assert 1 + rho * (1 - rho) / (2 * d) <= 1 + c / 2
                upper = -alpha * log_bounds(alpha)[0] - (1 - alpha) * log_bounds(1 - alpha)[0]
                assert upper <= (1 - alpha) * (1 - log_bounds(1 - alpha)[1])
                high_rate += 1
        return order_zero, high_rate


    def stack_rank(B, n, b, orders, p, values, kind):
        """Rows include the mask. There is just one copy of each input column."""
        piv = {}
        maximum = max(orders)
        for a in B:
            images = {}
            for mask, m in enumerate(orders):
                if not m:
                    continue
                terms = {(0, ()): 1}
                for v in range(b):
                    av = a[n * v : n * (v + 1)]
                    if mask >> v & 1:
                        block = col(av, m, values[v], kind)
                    else:
                        block = {(0, av): 1}
                    next_terms = Counter()
                    for (i, u), x in terms.items():
                        for (j, w), y in block.items():
                            if i + j < m:
                                next_terms[(i + j, u + w)] += x * y
                    terms = next_terms
                for (e, v), c in terms.items():
                    if c % p:
                        images[(mask, e, v)] = c % p
            for s in range(maximum):
                row = {
                    (mask, e + s, v): c for (mask, e, v), c in images.items() if e + s < orders[mask]
                }
                put(row, piv, p)
        return len(piv)


    def coupled(B, n, b, h, N, A):
        # Conditional sampling uses the exact intersection lengths of [0,tau)
        # with all the cells of a uniform integer supported on [0,D].
        kept = tuple(i for i in range(n * b) if i % n != h)
        grouped = Counter(tuple(a[i] for i in kept) for a in B)
        states = {(key, (), 0): F(size, len(B)) for key, size in grouped.items()}
        for v in range(b):
            nxt = defaultdict(F)
            numbers = defaultdict(Counter)
            for a in B:
                key = tuple(a[i] for i in kept)
                prefix = tuple(a[i * n + h] for i in range(v))
                numbers[key, prefix][a[v * n + h]] += 1
            for (key, prefix, mask), mass in states.items():
                counts = numbers[key, prefix]
                tau = F(A - bin(mask).count("1"), N - v)
                assert 0 <= tau <= 1
                for D in range(max(counts) + 1):
                    mix = F((D + 1) * (counts[D] - counts[D + 1]), sum(counts.values()))
                    assert mix >= 0
                    if not mix:
                        continue
                    for j in range(D + 1):
                        low = F(j, D + 1)
                        high = F(j + 1, D + 1)
                        hit = max(F(0), min(tau, high) - low)
                        for bit, width in ((1, hit), (0, high - low - hit)):
                            if width:
                                nxt[key, prefix + (j,), mask + (bit << v)] += mass * mix * width
            states = nxt
        masks, all_a = defaultdict(F), defaultdict(F)
        term = F(0)
        for (key, prefix, mask), mass in states.items():
            a = [0] * (b * n)
            for i, z in zip(kept, key):
                a[i] = z
            for v, z in enumerate(prefix):
                a[v * n + h] = z
                if mask >> v & 1:
                    term += z * mass
            masks[mask] += mass
            all_a[tuple(a)] += mass
        assert set(all_a) == B and all(x == F(1, len(B)) for x in all_a.values())
        for mask in range(1 << b):
            need = A - bin(mask).count("1")
            prob = F(comb(N - b, need), comb(N, A)) if 0 <= need <= N - b else F(0)
            assert masks[mask] == prob
        lam = min(F(1), F(A, N - b + 1))
        assert term <= lam**2 * F(sum(sum(a[h::n]) for a in B), len(B))
        return masks


    def binary_downsets():
        """Check the three intervals of (C.25) for every nonempty binary down-set."""
        vectors4 = list(product(range(2), repeat=4))
        # Identify a binary vector with the bit set of its nonzero entries.
        ideals = [()]
        for index, a in enumerate(vectors4):
            predecessors = [vectors4[index ^ (1 << j)] for j in range(4) if index >> j & 1]
            ideals.extend([B + (a,) for B in ideals if all(v in B for v in predecessors)])
        assert len(ideals) == len(set(ideals)) == 168
        comparisons = 0
        for B in ideals[1:]:
            for orders in ((0, 1, 2, 4), (1, 3, 0, 2), (3, 0, 4, 1), (0, 4, 4, 0)):
                for p in (2, 3, 7):
                    R = stack_rank(B, 2, 2, orders, p, [0, 0], "bi")
                    assert R == stack_rank(B, 2, 2, orders, p, [1, 1], "back")
                    for h, j in ((0, 0), (0, 1), (1, 1)):
                        lower = 0
                        for a in B:
                            costs = [sum(v) - sum(v[h:j+1]) + (j-h+1)*v[h]
                                     for v in (a[:2], a[2:])]
                            lower += max(orders[0], orders[1] - costs[0],
                                         orders[2] - costs[1], orders[3] - sum(costs))
                        assert R >= lower
                        comparisons += 1
        assert comparisons == 6012
        return len(ideals) - 1, comparisons


    def folded():
        ranks, inequalities, couplings, tail_checks, holes = 0, 0, 0, 0, 0
        for n, b in ((1, 2), (2, 2), (3, 2), (1, 3), (2, 3)):
            for cap in (2, 3):
                B = {a for a in vectors(n * b, cap) if weight(a) <= n * b + cap - 2}
                mu = [F(sum(sum(a[j::n]) for a in B), len(B)) for j in range(n)]
                N, A = 11, 4
                lam = F(A, N - b + 1)
                alpha = F(A, N)
                for h in range(n):
                    masks = coupled(B, n, b, h, N, A)
                    couplings += 1
                for seed in range(4):
                    orders = tuple(
                        (seed + bin(mask).count("1") * 2 + mask * 3) % 6 for mask in range(1 << b)
                    )
                    reward = sum(prob * orders[mask] for mask, prob in masks.items())
                    R = stack_rank(B, n, b, orders, 17, [0] * b, "bi")
                    assert R == stack_rank(B, n, b, orders, 17, list(range(2, b + 2)), "back")
                    sparse = {a for a in B if (weight(a) + sum(a) + seed) % 3}
                    if sparse:
                        values = list(range(1, b + 1))
                        current = stack_rank(sparse, n, b, orders, 17, values, "bi")
                        for v in range(b):
                            sparse = compress(sparse, n * v)
                            values[v] = 0
                            cost = stack_rank(sparse, n, b, orders, 17, values, "bi")
                            assert cost <= current
                            current = cost
                        for i in range(n * b):
                            if i % n:
                                sparse = compress(sparse, i)
                                cost = stack_rank(sparse, n, b, orders, 17, values, "bi")
                                assert cost <= current
                                current = cost
                        holes += 1
                    if n == 1:
                        exact = sum(
                            max(
                                0,
                                max(
                                    m - sum(a[v] for v in range(b) if mask >> v & 1)
                                    for mask, m in enumerate(orders)
                                ),
                            )
                            for a in B
                        )
                        assert R == exact
                    ranks += 1
                    for h in range(n):
                        for j in range(h, n):
                            width = j - h + 1
                            lower = 0
                            for a in B:
                                cost = [
                                    sum(a[v * n : (v + 1) * n])
                                    - sum(a[v * n + h : v * n + j + 1])
                                    + width * a[v * n + h]
                                    for v in range(b)
                                ]
                                lower += max(
                                    0,
                                    max(
                                        m - sum(cost[v] for v in range(b) if mask >> v & 1)
                                        for mask, m in enumerate(orders)
                                    ),
                                )
                            estimate = (
                                reward
                                - alpha * (sum(mu) - sum(mu[h : j + 1]))
                                - lam**2 * width * mu[h]
                            )
                            assert R >= lower and F(lower, len(B)) >= estimate
                            inequalities += 1
        for N in (8, 11, 30, 100):
            for A in (1, N // 4, N // 2):
                a = F(A, N)
                for t in (F(1, 4), F(1, 2), F(3, 4)):
                    u = a + t * (1 - a)
                    prob = sum(comb(N, i) * u**i * (1 - u) ** (N - i) for i in range(A))
                    assert prob <= u * (1 - u) / (N * (u - a) ** 2)
                    tail_checks += 1
        return ranks, inequalities, couplings, tail_checks, holes


    def reverse_pivots(degree, W):
        """Integer elimination for all grades of one homogeneous slice at once."""
        from math import gcd

        pairs = sorted(
            (
                (a, b)
                for b in range(min(degree, W // 2) + 1)
                for a in range(min(degree - b, W - 2 * b) + 1)
            ),
            key=lambda t: (t[0] + 2 * t[1], t),
        )
        index = {ab: i for i, ab in enumerate(pairs)}
        weights = [a + 2 * b for a, b in pairs]
        piv = {}
        steps = []
        for a, b in reversed(pairs):
            row = {
                index[a - i + j, b - j]: comb(a, i) * comb(b, j)
                for i in range(a + 1)
                for j in range(b + 1)
            }
            while row:
                k = min(row)
                if k not in piv:
                    piv[k] = row
                    steps.append((a + 2 * b, weights[k]))
                    break
                pivot = piv[k]
                u, v = row[k], pivot[k]
                d = gcd(u, v)
                u, v = u // d, v // d
                reduced = {i: v * c for i, c in row.items()}
                for i, c in pivot.items():
                    reduced[i] = reduced.get(i, 0) - u * c
                content = 0
                for c in reduced.values():
                    content = gcd(content, c)
                    if content == 1:
                        break
                assert content
                row = {i: c // content for i, c in reduced.items() if c}
        assert len(steps) == len(pairs)
        return steps


    def all_grade_rank(W, B, m, check_small=False):
        H = E = R = C = 0
        for degree in range(B + 1):
            if degree <= W:
                steps = reverse_pivots(degree, W)
            # The pairs, matrix and their two unshifted weights stop changing.
            H += len(steps)
            E += degree * len(steps)
            val = sum(max(0, m + u - degree - v) for u, v in steps)
            R += val
            if check_small:
                A = {a for a in vectors(3, degree) if sum(a) == degree and weight(a) <= W}
                assert val == rank(A, m, 101, kind="back", graded=True)
            source = Counter(u for u, v in steps)
            target = Counter(
                a + 2 * b + degree for b in range(degree + 1) for a in range(degree - b + 1)
            )
            in_count = out_count = 0
            for g in range(-m + 1, W + 1):
                in_count += source[g + m - 1] - source[g - 1]
                out_count += target[g + m - 1] - target[g - 1]
                C += min(in_count, out_count)
        return H, E, R, C


    def full_support_examples():
        rows = (
            (F(1, 4), F("0.462"), 24, 77, 42, (11154, 493987, 92781, 93122), F("92935.466")),
            (F(1, 2), F("0.6875"), 18, 59, 43, (5100, 172575, 64449, 64565), F("64481.25")),
            (F(1, 8), F("0.312"), 24, 87, 35, (12844, 633412, 60840, 61136), F("61079.98")),
        )
        for W in range(1, 7):
            for m in (3, 6):
                all_grade_rank(W, 9, m, check_small=True)
        for rho, alpha, W, B, m, certificate, budget in rows:
            H, E, R, C = all_grade_rank(W, B, m)
            assert (H, E, R, C) == certificate
            a0 = alpha - F(1, 100000)
            assert rho < a0 < alpha and alpha**2 < rho
            assert B * rho < m * a0
            assert m * H * alpha - rho * E == budget
            assert R < m * H * a0 - rho * E < budget < C
            print(f"  two derivatives: rho={rho} alpha={alpha} H={H} E={E} R={R} C={C}")


    def main():
        print("Two independent local substitutions, grade and interval checks", direct_tests())
        print("Homogeneous example (dimension, true rank, grade count)", example())
        print("Arbitrary supports with compression", test_compressions())
        print("Conditional uniform slices", slice_tests())
        print("Interval and averaged-order comparisons", compare_at_rational_endpoints())
        print("Sparse spatial projections", sparse_spatial())
        print("Shifted cuts and volume comparisons", finite_split())
        print("Rational stationary values", optimize_ratio())
        print("Order-zero and high-rate checks", endpoint_tests())
        print("Folded stacks, interval bounds, coupling laws, tails, compressions", folded())
        print("Binary down-sets and joint interval comparisons", binary_downsets())
        print("Single-factor estimates", asymptotic_inputs())
        print("Full support rank certificates")
        full_support_examples()
        print("Exact certificate checks")
        exponents()
        print("PASS")

    main()



def quarter_and_capacity():
    from fractions import Fraction as Q
    from itertools import combinations, product
    from math import comb, isqrt
    from collections import Counter
    import sys

    if not __debug__:
        raise RuntimeError("Assertions must be enabled.")


    def ceil(x):
        return -(-x.numerator // x.denominator)


    def pos(x):
        return max(x, 0)


    def rank_block(m, b, j):
        return sum(pos(min(m-s, min(j, s)-pos(j-b)+1)) for s in range(m))


    def rank_short(m, b, j):
        u = min(b, j)
        if u <= m-j:
            return (u+1)*(m-j)
        return pos(m-j+u+1)**2 // 4


    def margins(rho, a, cert):
        m, b, B, h = cert
        assert 1 <= b <= B <= h and rho*B < m*a
        rows = [rank_block(m,b,j) for j in range(B+1)]
        assert rows == [rank_short(m,b,j) for j in range(B+1)]
        raw = [(min(b,j)+1)*(m*a-rho*j)-rows[j] for j in range(B+1)]
        surplus = sum(raw)
        moment = sum(j*v for j,v in enumerate(raw))
        assert surplus > 0 and h*surplus >= moment
        for r in (1,2,3,7,65537):
            assert sum(v*(r*(h-j)+1) for j,v in enumerate(raw)) == (r*h+1)*surplus-r*moment > 0
        return sum(rows), surplus, moment


    # Multidegrees are in the order (normalized seed height, total jet degree, V degree).
    def shape(c):
        m,b,B,h = c
        return (h,B,b)


    def meet(w):
        return tuple(map(min,zip(*w)))


    def M(u,v):
        return u[1]*v[2] + v[1]*u[2] - u[2]*v[2]


    def J(u,v,w):
        return u[0]*M(v,w)+v[0]*M(u,w)+w[0]*M(u,v)


    def rec(q,D,major):
        h,B,b=q
        j=2*D if major else pos(2*D-3)
        u=1+j*(B-1)
        return (1+j*h, u, min(u,j*(b-1)+D))


    def res(q,n,major):
        h,B,b=q
        j=2*n if major else 2*n-1
        u=1+j*(B-1)
        return (j*h,u,min(u,j*(b-1)+n+1))


    def price(N,D,A,certs,theta,strong,major=False):
        # major=True uses D=rho*N, A=alpha*N and continuous incidence ratios.
        w=list(map(shape,certs))
        h,B,b=w[0]
        q=meet(w)
        u0=rec(w[0],D,major)
        u=rec(q,D,major)
        chi=Q(N-D,A-D)
        if major:
            la=(chi-theta)/(1-theta)
            tau=chi/theta
        else:
            L=D+ceil(theta*(A-D))
            la=Q(N-L+1,A-L+1)
            tau=Q(N-D,L-D)
        S=max(B,(2*b-1)*B-b*b)
        H=(2*b-1)*h
        ordinary=(2*S-1)*H+la*(S+4*D*H*S)
        mixed=la*sum(J(w[0],w2,u0) for w2 in w[1:])
        graphs=S+sum(M(w[0],w2) for w2 in w[1:])
        if strong:
            f=res(q,D,major)
            g=res(q,D+1,major)
            main=J(q,f,g)
            curves=la*J(q,f,(1,1,1))
            surfaces=chi*la*D*(q[0]+q[1])
            graphs+=M(q,f)+tau*q[2]
        else:
            main=chi*la*J(q,u,u)
            curves=surfaces=0
            graphs+=tau*M(q,u)
        return tuple(Q(x) for x in (ordinary,mixed,main,curves,surfaces,(N-A+1)*graphs))


    def peval(f,x,p):
        v=0
        for c in reversed(f):
            v=(v*x+c)%p
        return v


    def pmul(f,g,p):
        ans=[0]*(len(f)+len(g)-1)
        for i,a in enumerate(f):
            for j,b in enumerate(g):
                ans[i+j]=(ans[i+j]+a*b)%p
        return ans


    def root_poly(roots,p):
        f=[1]
        for a in roots:
            f=pmul(f,[-a,1],p)
        return f


    def check_fixed_rate():
        # All shift pairs at the fixed rate. Equality of the sorted multisets of
        # roots is an independent, exact check of the two-moment test.
        p,e,d,ell=601,1,2,2
        assert all(p%j for j in range(2,25))
        m=2*d*(d+1)*ell**2+d
        N=(p-1)//e
        t=(p-1)//m
        b=t//(d+1)
        K=ell*t-b
        g=b//2
        k=N//4
        A=k+g
        assert (m,N,t,b,g,k,K,A)==(50,600,12,4,2,150,20,152)
        assert A*A<(k-1)*N and Q(g,N)==Q(e,2*(d+1)*m)
        H={x for x in range(1,p) if pow(x,t,p)==1}
        U={pow(x,d,p) for x in range(1,p)}
        shifts=[a for a in range(p) if (-a)%p not in H]
        assert H<=U and len(H)==t and len(shifts)==p-t
        pads=sorted(set(range(1,p))-U)[:k-K]
        assert len(pads)==130
        blocks=[]
        block_sums=[]
        for a in shifts:
            vals=tuple(sorted(u*pow(u+a,d,p)%p for u in H))
            assert set(vals)<=U
            f=root_poly(vals,p)
            assert not any(f[t-b+1:t])
            assert (b*f[t-b]+t)%p==0
            sig=[]
            for j in range(1,b+ell+1):
                moment=sum(pow(v,j,p) for v in vals)%p
                if j<b:assert moment==0
                elif j>b:
                    i=j-b
                    fac=t*comb(d*j,(d+1)*i)%p
                    assert fac and moment==fac*pow(a,(d+1)*i,p)%p
                    sig.append(moment)
            blocks.append(vals)
            block_sums.append(sig)
        unique={}
        multiplicity=Counter()
        collisions=0
        good=strict=0
        for i,j in combinations(range(p-t),2):
            roots=tuple(sorted(blocks[i]+blocks[j]))
            sig=tuple((a+b)%p for a,b in zip(block_sums[i],block_sums[j]))
            assert unique.setdefault(sig,roots)==roots
            counts=Counter(roots)
            loss=ell*t-len(counts)
            c=sum(v*(v-1)//2 for v in counts.values())
            assert loss<=c
            collisions+=c
            if loss<g:
                assert len(counts)+len(pads)>=A+1
                strict+=1
            if loss<=g:
                assert len(counts)+len(pads)>=A
                good+=1
                multiplicity[sig]+=1
        num=comb(p-t,ell)
        print('One further agreement at p=601, qualifying pairs',strict)
        assert len(set(unique.values()))==len(unique)
        assert Q(collisions,num)<=Q(comb(ell*t,2)*d,p-t-1)<Q(g,2)
        assert 2*strict>num and strict<=good
        assert good*2>=num and max(multiplicity.values())<=(d+1)**ell
        assert 2*(d+1)**ell*len(multiplicity)>=num
        assert (num,good,len(multiplicity))==(173166,167202,18578)
        # X^6 - w is irreducible for primitive w here. Independently check
        # X^(p^6)=X and gcd(X^(p^j)-X,X^6-w)=1 for j=2,3 using p=1 mod 6.
        w=next(w for w in range(2,p) if all(pow(w,(p-1)//v,p)!=1 for v in (2,3,5)))
        assert pow(w,(p**6-1)//6,p)==1
        assert all(pow(w,(p**j-1)//6,p)!=1 for j in (2,3))
        # Compute F_J(xi) in the monomial basis modulo xi^6=w. Since
        # G_J(xi)=L(xi)*(xi^(ell*t)-F_J(xi)), this suffices for distinctness.
        seen=set()
        for sig in multiplicity:
            value=[1,0,0,0,0,0]
            for x in unique[sig]:
                value=[(a-b*x)%p for a,b in zip([value[-1]*w]+value[:-1],value)]
            seen.add(tuple(value))
        assert len(seen)==len(multiplicity)
        L=root_poly(pads,p)
        for sig in list(multiplicity)[:4]:
            roots=unique[sig]
            F=root_poly(roots,p)
            P=[(-v)%p for v in F[:-1]]
            assert not any(P[K+1:])
            G=pmul(L,P[:K+1],p)
            assert len(G)==k+1
            lead=ell*t*pow(b,-1,p)%p
            assert G[k]==lead
            correction=[0]*K+[lead*v%p for v in L]
            shifted=[(x-y)%p for x,y in zip(G,correction)]
            assert shifted[-1]==0
            assert all((peval(shifted,x,p)+peval(correction,x,p)-peval(G,x,p))%p==0
                       for x in range(1,p))
            hits={x for x in range(1,p) if peval(G,x,p)==peval(L,x,p)*pow(x,ell*t,p)%p}
            assert hits==set(roots)|set(pads) and len(hits)>=A
        # Proper evaluation subgroups and higher moments. Check all shifts
        # in the first case and deterministic samples in the larger fields.
        for prime,idx,degree,exponent in [(1321,1,2,3),(14561,2,4,3),(56701,2,6,4),(21673,1,3,4)]:
            assert all(prime%j for j in range(2,isqrt(prime)+1))
            mm=2*degree*(degree+1)*exponent**2+degree
            tt=(prime-1)//mm
            bb=tt//(degree+1)
            assert tt*mm==prime-1 and bb%2==0 and bb>exponent
            hh={x for x in range(1,prime) if pow(x,tt,prime)==1}
            dom={pow(x,idx,prime) for x in range(1,prime)}
            sub={pow(x,degree,prime) for x in range(1,prime)}
            assert len(hh)==tt and hh<=sub<=dom
            assert len(dom)-len(sub)>=len(dom)//2
            for a in range(prime if idx==1 and degree==2 else 120):
                if (-a)%prime in hh:continue
                vals=[x*pow(x+a,degree,prime)%prime for x in hh]
                assert set(vals)<=sub
                assert all(sum(pow(v,j,prime) for v in vals)%prime==0 for j in range(1,bb))
                for i in range(1,exponent+1):
                    msum=sum(pow(v,bb+i,prime) for v in vals)
                    c=tt*comb(degree*(bb+i),(degree+1)*i)%prime
                    assert c and msum%prime==c*pow(a,(degree+1)*i,prime)%prime
        # General parameter inequalities, including a proper index-e domain.
        for d in range(2,19):
            for e in range(1,d):
                if d%e:continue
                for ell in [2,3,5,10,50,100]:
                    m=2*d*(d+1)*ell**2+d
                    assert m%d==0 and 2*d*(d+1)*ell**2<m-1 and m<=3*d*(d+1)*ell**2
                    assert Q(e,6*d*(d+1)**2*ell**2)<=Q(e,2*(d+1)*m)
                    t=2*(d+1)*(ell+1)
                    N=m*t//e
                    h=t//(d+1)
                    assert Q(ell*t-h,N)<1-Q(e,d)
                    assert Q(comb(ell*t,2)*d,(m-1)*t)<Q(h,4)
                    for i in range(1,ell+1):assert (d+1)*i<=d*(h+i)<2*t
        print('Fixed rate, all pairs, good pairs, distinct good products, separated values:',
              num,good,len(multiplicity),len(seen))


    def check_cubic_obstruction():
        # At gap 1/660 an infinite family forces a cubic exponent.
        # For the finite member p=1321, shifting by a cube root of unity
        # permutes the block entries. Collapse these orbits before enumerating.
        p=1321
        N=p-1
        t=N//110
        k=N//4
        A=k+N//660
        assert all(p%j for j in range(2,isqrt(p)+1))
        assert N%660==0 and t==12 and (k,A)==(330,332) and A*A<(k-1)*N
        assert t>3*3 and all(t+3*i<2*t for i in (1,2,3))
        assert Q(3*12-4,N)<Q(1,4) and (Q(1,4)+Q(1,660))**2<Q(1,4)-Q(1,N)
        assert Q(comb(3*t,2)*2,p-t-1)==Q(105,109)<1
        H={x for x in range(1,p) if pow(x,t,p)==1}
        rootsets={}
        weight=Counter()
        for a in range(p):
            if (-a)%p in H:continue
            key=pow(a,3,p)
            block=tuple(sorted(u*(u+a)**2%p for u in H))
            assert rootsets.setdefault(key,block)==block
            weight[key]+=1
        assert len(rootsets)==437 and weight[0]==1 and set(weight.values())=={1,3}
        # Different cubes have different blocks by the first shifted moment in (D.3).
        assert len(set(rootsets.values()))==len(rootsets)
        # Selecting two shifts with the same cube loses at least t>2 hits.
        # Otherwise, distinct unordered triples of cubes yield different
        # products by the three power sums. Count the full union with bit sets.
        entries=[(sum(1<<x for x in set(v)),t-len(set(v)),weight[key]) for key,v in rootsets.items()]
        distinct=weighted=strict_distinct=strict_weighted=0
        for i,(u,du,wi) in enumerate(entries):
            for j in range(i+1,len(entries)):
                v,dv,wj=entries[j]
                slack=2-du-dv-bin(u&v).count("1")
                if slack<0:continue
                comb_mask=u|v
                for w,dw,wk in entries[j+1:]:
                    free=slack-dw
                    if free<0:continue
                    overlap=(w&comb_mask).bit_count()
                    if overlap>free:continue
                    if overlap<free:
                        strict_distinct+=1
                        strict_weighted+=wi*wj*wk
                    distinct+=1
                    weighted+=wi*wj*wk
        assert 2*weighted>=comb(p-t,3) and 27*distinct>=weighted
        assert (distinct,weighted)==(13164560,355443120)
        assert 2*strict_weighted>comb(p-t,3) and 27*strict_distinct>=strict_weighted
        print('Cubic obstruction, p=1321, distinct qualifying products, good triples:',distinct,weighted)
        print('One further agreement at p=1321, distinct products and triples',strict_distinct,strict_weighted)

    cs=[(13,5,25,165),(13,3,25,4585),(10,4,18,2257),(18,8,35,126)]
    rho,alpha=Q(1,4),Q(49,100)
    assert [margins(rho,alpha,c) for c in cs]==[
        (406,Q(967,100),Q(15901,10)),(300,Q(13,50),Q(59601,50)),
        (205,Q(1,4),Q(2257,4)),(1095,Q(2433,50),Q(305001,50))]
    assert meet(list(map(shape,cs)))==(126,18,3)
    assert min(c[0] for c in cs)*alpha==Q(49,10)
    for strong,theta,ceiling in [(True,Q(1,100),8135),(False,Q(1,25),82722)]:
        N=2**16
        parts=price(N,N*rho,N*alpha,cs,theta,strong,True)
        upper=sum(parts)/N**2
        assert upper < ceiling <= (8192 if strong else 83000)
        for n in (N,N+1,10**6,2**24):
            for D in (1,n//8,n//4-1):
                vals=price(n,D,ceil(alpha*n),cs,theta,strong)
                assert sum(vals)/n**2 < upper
        print("Quarter-rate quadratic coefficient, residual cut",strong,upper)
    check_fixed_rate()
    check_cubic_obstruction()


def finite_constants():
    additional_checks()
    worked_row()
    assert set(TABLE) == set(RESULTS)
    for (d, n), entry in TABLE.items():
        assert compute(d, n, entry) == RESULTS[d, n]
    fields()
    rank_checks()
    polar_checks()
    taylor_checks()
    graph_check()
    print("PASS", stats)




if __name__ == "__main__":
    import gc
    for suite in (check_descent, ordinary_equations, finite_constants,
                  local_ranks, quarter_and_capacity):
        print("Checking",suite.__name__,flush=True)
        suite()
        gc.collect()
    print("All finite checks passed.")
