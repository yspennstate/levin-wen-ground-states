"""Least energy of every boundary sector when a broken edge costs J of its own.

H_J = (number of excited faces) + J (number of broken edges), G-graded vector spaces.  For every set U
of broken inner edges and every set T of satisfied faces away from U the program counts, with
characters, how often each boundary sector occurs, and then takes the least value of
(faces - |T|) + J |U|.  The expected value is min(n, J + 2): 0 in the trivial sector, min(1, J + 2)
for trivial flux and a nontrivial representation, J + 2 for nontrivial flux.

Run:  python check_edges.py
"""
import itertools
import numpy as np
from check_energies import Group, GROUPS, patch, solve, outer_gauge, act

VALUES = (0.0, 0.25, 1.0, 3.0, 10.0)


def pairs(G, m, n):
    """{(x, character): (set of (excited faces, broken edges) that occur, trivial representation)}"""
    faces, edges, face_edges, boundary = patch(m, n)
    inner = [e for e in edges if not boundary(e)]
    everything = list(range(G.n))
    out = {}
    for cls in G.classes(everything):
        x = cls[0]
        Z = [g for g in everything if G.mul[g, x] == G.mul[x, g]]
        chars = G.characters(Z)
        found = [set() for _ in chars]
        for b in range(len(inner) + 1):
            for U in itertools.combinations(inner, b):
                free = [f for f in faces if not set(face_edges(f)) & set(U)]
                rest = [e for e in inner if e not in U]
                for size in range(len(free), -1, -1):
                    for T in itertools.combinations(free, size):
                        var, rows = solve(G, m, n, T, x, also=rest)
                        for e in U:
                            rows = rows[rows[:, var[e, 0]] != rows[:, var[e, 1]]]
                        if len(rows) == 0:
                            continue
                        trace = {}
                        for k in Z:
                            g_rest, g_sw = outer_gauge(G, m, n, x, k)
                            total = 0
                            for h in itertools.product(range(G.n), repeat=size):
                                img = act(G, m, n, var, rows, T, h, k)
                                total += int(np.all(img == rows, axis=1).sum())
                            trace[k] = total / G.n ** size
                        for c, chi in enumerate(chars):
                            mult = sum(np.conj(chi[k]) * trace[k] for k in Z) / len(Z)
                            assert abs(mult - round(mult.real)) < 1e-6, "multiplicity is an integer"
                            if round(mult.real) > 0:
                                found[c].add((len(faces) - size, b))
        for c, chi in enumerate(chars):
            out[(x, c)] = (found[c], all(abs(chi[k] - 1) < 1e-8 for k in Z))
    return out


if __name__ == "__main__":
    import sys
    patches = [(2, 1)] if "--small" in sys.argv else [(2, 1), (2, 2)]
    for m, n in patches:
        for name, gens in GROUPS:
            if (m, n) == (2, 2) and name not in ("Z2", "Z3", "S3"):
                continue
            G = Group(name, gens)
            res = pairs(G, m, n)
            bad = []
            for J in VALUES:
                for (x, c), (occ, trivial) in res.items():
                    energy = min(a + J * b for a, b in occ)
                    expected = J + 2 if x != 0 else (0 if trivial else min(1, J + 2))
                    if abs(energy - expected) > 1e-9:
                        bad.append((J, x, c, energy, expected))
            print("patch %dx%d  %s  order %2d  sectors %2d  values of J %d  disagreements %d"
                  % (m, n, name, G.n, len(res), len(VALUES), len(bad)), flush=True)
            if bad:
                print("   ", bad[:6])
