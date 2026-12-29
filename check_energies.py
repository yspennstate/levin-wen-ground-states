"""Least energy in every boundary sector of a small patch, computed from the Hamiltonian itself.

The category is that of G-graded vector spaces.  A site is (a, b, c, d) in G^4 with a b = c d
(a left, b bottom, c top, d right), an edge carries one label from each end, A_e asks the two to
agree, and B_f is A_e on the four edges of f times the average over g in G of the gauge action of g
on those edges.  For a patch with unbroken boundary the sectors of the boundary algebra are the
pairs (class of the holonomy x of the outer labels, irreducible representation of the centraliser
of x).  For every set T of faces the program counts, with characters, how often each sector occurs
among the states with B_f = 1 for f in T.  The least energy of the sector is (number of faces) - |T|
for the largest such T.  No skein theory is used.

Run:  python check_energies.py
"""
import itertools
import numpy as np


def compose(p, q):
    return tuple(p[i] for i in q)


def closure(gens):
    n = len(gens[0])
    els = [tuple(range(n))]
    seen = set(els)
    for x in els:
        for g in gens:
            y = compose(x, g)
            if y not in seen:
                seen.add(y)
                els.append(y)
    return els


class Group:
    def __init__(self, name, gens):
        self.name = name
        els = closure([tuple(g) for g in gens])
        idx = {e: i for i, e in enumerate(els)}
        self.n = len(els)
        self.mul = np.array([[idx[compose(a, b)] for b in els] for a in els], dtype=np.int16)
        self.inv = np.array([int(np.where(self.mul[a] == 0)[0][0]) for a in range(self.n)], dtype=np.int16)

    def classes(self, members):
        left, out = list(members), []
        while left:
            a = left[0]
            orbit = sorted({int(self.mul[self.mul[g, a], self.inv[g]]) for g in members})
            out.append(orbit)
            left = [x for x in left if x not in orbit]
        return out

    def characters(self, members):
        """Character table of the subgroup `members`: list of dicts element -> value."""
        cls = self.classes(members)
        r = len(cls)
        where = {x: i for i, c in enumerate(cls) for x in c}
        # class multiplication coefficients: C_i C_j = sum_k M[i][j,k] C_k
        M = np.zeros((r, r, r))
        for i in range(r):
            for j in range(r):
                for x in cls[i]:
                    for y in cls[j]:
                        M[i, j, where[int(self.mul[x, y])]] += 1
        sizes = np.array([len(c) for c in cls], float)
        M = M / sizes[None, None, :]
        rng = np.random.default_rng(1)
        A = sum(c * M[i] for i, c in enumerate(rng.random(r)))
        _, vecs = np.linalg.eig(A)
        table = []
        for v in vecs.T:
            v = v / v[where[0]]                      # v[k] = |C_k| chi(k) / chi(1)
            ratio = v / sizes
            dim = np.sqrt(len(members) / np.sum(sizes * np.abs(ratio) ** 2))
            assert abs(dim - round(dim.real)) < 1e-8, "character table"
            table.append({x: round(dim.real) * ratio[where[x]] for x in members})
        assert sum(int(round(t[0].real)) ** 2 for t in table) == len(members)
        return table


def patch(m, n):
    faces = [(i, j) for j in range(n) for i in range(m)]
    edges = [("h", i, j) for j in range(n + 1) for i in range(m)] + [("v", i, j) for i in range(m + 1) for j in range(n)]

    def face_edges(f):
        i, j = f
        return {("h", i, j): "above", ("h", i, j + 1): "below", ("v", i, j): "right", ("v", i + 1, j): "left"}

    def boundary(e):
        t, i, j = e
        return (t == "h" and j in (0, n)) or (t == "v" and i in (0, m))

    return faces, edges, face_edges, boundary


def solve(G, m, n, T, x, also=()):
    """All inner configurations with outer labels fixed to holonomy x.

    Outer labels are trivial except the bottom one at the vertex (0, 0).  Returns the list of
    variables and an array with one configuration in each row.
    """
    faces, edges, face_edges, boundary = patch(m, n)
    matched = {e for e in edges if boundary(e)}
    for f in T:
        matched |= set(face_edges(f))
    matched |= set(also)                              # further edges whose two ends must agree
    var = {}                                          # (edge, end) -> column
    ncols = 0
    for e in edges:
        if e in matched:
            var[e, 0] = var[e, 1] = ncols
            ncols += 1
        else:
            var[e, 0], var[e, 1] = ncols, ncols + 1
            ncols += 2
    rules = []                                        # a b = c d as four columns or constants
    for i in range(m + 1):
        for j in range(n + 1):
            a = ("col", var[("h", i - 1, j), 1]) if i > 0 else ("const", 0)
            d = ("col", var[("h", i, j), 0]) if i < m else ("const", 0)
            b = ("col", var[("v", i, j - 1), 1]) if j > 0 else ("const", 0)
            c = ("col", var[("v", i, j), 0]) if j < n else ("const", 0)
            if (i, j) == (0, 0):
                b = ("const", int(x))                 # the one nontrivial outer label
            rules.append((a, b, c, d))
    rows = np.zeros((1, ncols), dtype=np.int16)
    done = [False] * ncols
    pending = list(range(len(rules)))
    while True:
        progress = True
        while progress:
            progress = False
            for r in list(pending):
                a, b, c, d = rules[r]
                free = [k for k, t in enumerate(rules[r]) if t[0] == "col" and not done[t[1]]]
                if len(free) > 1:
                    continue

                def val(t):
                    return rows[:, t[1]] if t[0] == "col" else np.full(len(rows), t[1], dtype=np.int16)

                if not free:
                    keep = G.mul[val(a), val(b)] == G.mul[val(c), val(d)]
                    rows = rows[keep]
                else:
                    k = free[0]
                    if k == 0:
                        v = G.mul[G.mul[val(c), val(d)], G.inv[val(b)]]
                    elif k == 1:
                        v = G.mul[G.inv[val(a)], G.mul[val(c), val(d)]]
                    elif k == 2:
                        v = G.mul[G.mul[val(a), val(b)], G.inv[val(d)]]
                    else:
                        v = G.mul[G.inv[val(c)], G.mul[val(a), val(b)]]
                    col = rules[r][k][1]
                    rows[:, col] = v
                    done[col] = True
                pending.remove(r)
                progress = True
        if all(done):
            break
        col = done.index(False)
        rows = np.repeat(rows, G.n, axis=0)
        rows[:, col] = np.tile(np.arange(G.n, dtype=np.int16), len(rows) // G.n)
        done[col] = True
    assert not pending
    return var, rows


def outer_gauge(G, m, n, x, k):
    """Values on the outer faces of the gauge transformation which fixes every outer label."""
    # only the bottom label at (0,0) is nontrivial, and it lies between the corner face SW
    # and the first bottom face: g_bottom0 = x^-1 g_SW x.  All other outer faces agree with g_bottom0.
    g_sw = k
    g_rest = int(G.mul[G.mul[G.inv[x], g_sw], x])
    return g_rest, g_sw


def act(G, m, n, var, rows, T, h, k):
    """Image of every configuration under the face transformations h (on T) and k (outside)."""
    faces, edges, face_edges, boundary = patch(m, n)
    out = rows.copy()
    gauge = dict(zip(T, h))
    for e in edges:
        t, i, j = e
        if t == "h":
            first, second = (i, j), (i, j - 1)        # face above, face below
        else:
            first, second = (i - 1, j), (i, j)        # face to the left, to the right
        for col in {var[e, 0], var[e, 1]}:
            gl = gauge.get(first, k if first not in faces else 0)
            gr = gauge.get(second, k if second not in faces else 0)
            out[:, col] = G.mul[G.mul[gl, rows[:, col]], G.inv[gr]]
    return out


def energies(G, m, n):
    """{(class representative x, index of character): least number of excited faces}."""
    faces = patch(m, n)[0]
    everything = list(range(G.n))
    result, table_size = {}, 0
    for cls in G.classes(everything):
        x = cls[0]
        Z = [g for g in everything if G.mul[g, x] == G.mul[x, g]]
        chars = G.characters(Z)
        table_size += len(chars)
        found = {}
        for size in range(len(faces), -1, -1):
            for T in itertools.combinations(faces, size):
                var, rows = solve(G, m, n, T, x)
                if len(rows) == 0:
                    continue
                trace = {}
                for k in Z:
                    # k sits on the corner face SW, its conjugate x^-1 k x on the other outer faces
                    g_rest, g_sw = outer_gauge(G, m, n, x, k)
                    assert g_rest == k, "k commutes with x"
                    total = 0
                    for h in itertools.product(range(G.n), repeat=size):
                        img = act(G, m, n, var, rows, T, h, k)
                        total += int(np.all(img == rows, axis=1).sum())
                    trace[k] = total / G.n ** size
                for c, chi in enumerate(chars):
                    mult = sum(np.conj(chi[k]) * trace[k] for k in Z) / len(Z)
                    assert abs(mult - round(mult.real)) < 1e-6, "multiplicity is an integer"
                    if round(mult.real) > 0 and c not in found:
                        found[c] = len(faces) - size
            if len(found) == len(chars):
                break
        for c, chi in enumerate(chars):
            trivial = all(abs(chi[k] - 1) < 1e-8 for k in Z)
            result[(x, c)] = (found.get(c), trivial)
    assert len(result) == table_size
    return result


GROUPS = [
    ("Z2", [[1, 0]]),
    ("Z3", [[1, 2, 0]]),
    ("S3", [[1, 0, 2], [1, 2, 0]]),
    ("D4", [[1, 2, 3, 0], [3, 2, 1, 0]]),
    ("Q8", [[1, 4, 3, 6, 5, 0, 7, 2], [2, 7, 4, 1, 6, 3, 0, 5]]),
    ("A4", [[1, 2, 0, 3], [1, 0, 3, 2]]),
    ("S4", [[1, 0, 2, 3], [1, 2, 3, 0]]),
]


def summary(res):
    count = {0: 0, 1: 0, 2: 0}
    bad = []
    for (x, c), (energy, trivial) in res.items():
        expected = 2 if x != 0 else (0 if trivial else 1)
        if energy != expected:
            bad.append((x, c, energy, expected))
        count[energy] = count.get(energy, 0) + 1
    return count, bad


if __name__ == "__main__":
    import sys
    patches = [(2, 1)] if "--small" in sys.argv else [(2, 1), (2, 2)]
    for m, n in patches:
        for name, gens in GROUPS:
            if (m, n) == (2, 2) and name not in ("Z2", "Z3", "S3"):
                continue
            G = Group(name, gens)
            res = energies(G, m, n)
            count, bad = summary(res)
            print("patch %dx%d  %s  order %2d  sectors %2d  energies 0:%d 1:%d 2:%d  disagreements %d"
                  % (m, n, name, G.n, len(res), count[0], count[1], count[2], len(bad)), flush=True)
            if bad:
                print("   ", bad[:6])
