"""The figures of the paper.  Run:  python make_figures.py"""
import itertools
import os
from check_energies import Group, GROUPS, patch, solve, act, energies, summary

HERE = os.path.dirname(os.path.abspath(__file__))


def write(name, lines):
    with open(os.path.join(HERE, name), "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(lines) + "\n")


def spectrum(G, m=2, n=2):
    """{sector: [multiplicity of the eigenvalue E of H_L, E = 0, ..., m n]} for unbroken boundary."""
    faces = patch(m, n)[0]
    out = []
    for cls in G.classes(list(range(G.n))):
        x = cls[0]
        Z = [g for g in range(G.n) if G.mul[g, x] == G.mul[x, g]]
        chars = G.characters(Z)
        atleast = {}
        for size in range(len(faces) + 1):
            for T in itertools.combinations(faces, size):
                var, rows = solve(G, m, n, T, x)
                trace = {}
                for k in Z:
                    total = 0
                    if len(rows):
                        for h in itertools.product(range(G.n), repeat=size):
                            total += int((act(G, m, n, var, rows, T, h, k) == rows).all(axis=1).sum())
                    trace[k] = total / G.n ** size
                vals = [sum(chi[k].conjugate() * trace[k] for k in Z) / len(Z) for chi in chars]
                assert all(abs(v - round(v.real)) < 1e-6 for v in vals)
                atleast[T] = [int(round(v.real)) for v in vals]
        for c, chi in enumerate(chars):
            levels = [0] * (len(faces) + 1)
            for T in atleast:
                exact = sum((-1) ** (len(U) - len(T)) * atleast[U][c] for U in atleast if set(T) <= set(U))
                assert exact >= 0
                levels[len(faces) - len(T)] += exact
            trivial = all(abs(chi[k] - 1) < 1e-8 for k in Z)
            out.append((x, c, len(Z), int(round(chi[0].real)), trivial, levels))
    return out


def figure_spectrum():
    G = Group("S3", GROUPS[2][1])
    data = spectrum(G)
    data.sort(key=lambda r: (r[0] != 0, r[2] if r[0] != 0 else 0, not r[4], r[3], r[1]))
    names = []
    for x, c, z, d, trivial, levels in data:
        if x == 0:
            names.append(r"$\mathbf1$" if trivial else (r"sign" if d == 1 else r"standard"))
        else:
            kind = "rotation" if z == 3 else "reflection"
            names.append(None)
            names[-1] = (kind, trivial, c)
    count = {"rotation": 0, "reflection": 0}
    labels = []
    for r, nm in zip(data, names):
        if isinstance(nm, tuple):
            count[nm[0]] += 1
            labels.append(("$r" if nm[0] == "rotation" else "$s") + "_{%d}$" % count[nm[0]])
        else:
            labels.append(nm)
    top = max(max(r[5]) for r in data)
    import math
    lines = [r"\begin{tikzpicture}[x=1.62cm,y=1.05cm]"]
    for e in range(5):
        lines.append(r"\draw[gray!30] (-0.55,%d)--(7.55,%d); \node[left] at (-0.55,%d) {$%d$};" % (e, e, e, e))
    lines.append(r"\node[rotate=90] at (-1.15,2) {eigenvalue of $H_L$};")
    for i, (r, lab) in enumerate(zip(data, labels)):
        levels = r[5]
        low = next(e for e, v in enumerate(levels) if v)
        for e, v in enumerate(levels):
            if v:
                radius = 1.2 + 5.3 * math.log(1 + v) / math.log(1 + top)
                lines.append(r"\fill[blue!55!black] (%d,%d) circle (%.2fpt);" % (i, e, radius))
                lines.append(r"\node[right,font=\scriptsize] at (%d.22,%d.27) {%d};" % (i, e, v))
        lines.append(r"\draw[red!75!black,very thick] (%d,%d) circle (9.5pt);" % (i, low))
        lines.append(r"\node[font=\small] at (%d,-0.65) {%s};" % (i, lab))
    for a, b, text in ((0, 0, "vacuum"), (1, 2, "charges"), (3, 7, "fluxes")):
        lines.append(r"\draw (%.2f,-1.0)--(%.2f,-1.0); \node[font=\small] at (%.2f,-1.35) {%s};"
                     % (a - 0.35, b + 0.35, (a + b) / 2, text))
    lines.append(r"\end{tikzpicture}")
    write("fig_spectrum.tex", lines)
    for r, lab in zip(data, labels):
        print(lab, r[5])


def figure_groups():
    lines = [r"\begin{tikzpicture}[x=1.55cm,y=0.2cm]"]
    for v in range(0, 26, 5):
        lines.append(r"\draw[gray!30] (-0.6,%d)--(6.6,%d); \node[left] at (-0.6,%d) {$%d$};" % (v, v, v, v))
    lines.append(r"\node[rotate=90] at (-1.2,12) {anyon types};")
    colours = {0: "black", 1: "blue!18", 2: "red!60"}
    for i, (name, gens) in enumerate(GROUPS):
        G = Group(name, gens)
        count, bad = summary(energies(G, 2, 1))
        assert not bad
        base = 0
        for e in (0, 1, 2):
            lines.append(r"\fill[%s] (%.2f,%d) rectangle (%.2f,%d);" % (colours[e], i - 0.3, base, i + 0.3, base + count[e]))
            if count[e] > 1:
                lines.append(r"\node[font=\scriptsize%s] at (%d,%.1f) {%d};"
                             % ("", i, base + count[e] / 2, count[e]))
            base += count[e]
        sub = {"Z2": r"$\mathbb Z_2$", "Z3": r"$\mathbb Z_3$", "S3": "$S_3$", "D4": "$D_4$", "Q8": "$Q_8$",
               "A4": "$A_4$", "S4": "$S_4$"}[name]
        lines.append(r"\node at (%d,-2.2) {%s};" % (i, sub))
    for e, text in ((0, "least energy 0"), (1, "least energy 1"), (2, "least energy 2")):
        lines.append(r"\fill[%s] (6.9,%d) rectangle (7.15,%.1f); \node[right,font=\small] at (7.2,%.1f) {%s};"
                     % (colours[e], 20 - 3 * e, 21.6 - 3 * e, 20.8 - 3 * e, text))
    lines.append(r"\end{tikzpicture}")
    write("fig_groups.tex", lines)


def fusion(j, l, k):
    """Spins (doubled) in j x l at level k."""
    return set(range(abs(j - l), min(j + l, 2 * k - j - l) + 1, 2))


def figure_su2(k=6):
    lines = [r"\begin{tikzpicture}[scale=0.82]"]
    two_far = set()
    for j in range(1, k + 1):
        for l in range(1, k + 1):
            f = fusion(j, l, k)
            two_far |= set(itertools.product(f, f))
    for a in range(k + 1):
        for b in range(k + 1):
            if a == 0 and b == 0:
                col, text = "black!75", r"\color{white}$0$"
            elif a == b:
                col, text = "blue!35", "$1$"
            elif (a, b) in two_far:
                col, text = "red!22", "$2$"
                assert (a - b) % 2 == 0
            else:
                col, text = "red!60", r"$2^{\ast}$"
                assert (a - b) % 2 == 1
            lines.append(r"\filldraw[fill=%s,draw=white,thick] (%.1f,%.1f) rectangle (%.1f,%.1f); \node at (%d,%d) {%s};"
                         % (col, a - 0.5, b - 0.5, a + 0.5, b + 0.5, a, b, text))
    for a in range(k + 1):
        half = str(a // 2) if a % 2 == 0 else r"\tfrac{%d}{2}" % a
        lines.append(r"\node at (%d,-0.95) {$%s$}; \node at (-0.95,%d) {$%s$};" % (a, half, a, half))
    lines.append(r"\node at (%.1f,-1.75) {spin $a$}; \node[rotate=90] at (-1.75,%.1f) {spin $b$};" % (k / 2, k / 2))
    lines.append(r"\end{tikzpicture}")
    write("fig_su2.tex", lines)


def figure_region():
    L = {(1, 1), (2, 1), (3, 1), (1, 2), (2, 2), (1, 3)}
    R = {(i + a, j + b) for i, j in L for a in (0, 1) for b in (0, 1)}
    outer = {(i + a, j + b) for i, j in L for a in (-1, 0, 1) for b in (-1, 0, 1)} - L
    boundary = {(x, y) for x, y in R if any((x - a, y - b) in outer for a in (0, 1) for b in (0, 1))}
    lines = [r"\begin{tikzpicture}[scale=0.82]"]
    for i, j in sorted(outer):
        lines.append(r"\fill[gray!18] (%d,%d) rectangle +(1,1); \node[gray!80] at (%.1f,%.1f) {$h_s$};" % (i, j, i + .5, j + .5))
    for i, j in sorted(L):
        lines.append(r"\fill[blue!20] (%d,%d) rectangle +(1,1); \node[blue!60!black] at (%.1f,%.1f) {$h_t$};" % (i, j, i + .5, j + .5))
    lines.append(r"\draw[gray!60] (0,0) grid (5,5);")
    for x, y in sorted(R):
        col = "red!75!black" if (x, y) in boundary else "black"
        lines.append(r"\fill[%s] (%d,%d) circle (%s);" % (col, x, y, "3pt" if (x, y) in boundary else "2pt"))
    lines.append(r"\fill[blue!20] (5.6,3.6) rectangle +(0.45,0.45); \node[right] at (6.15,3.82) {a term of $L$};")
    lines.append(r"\fill[gray!18] (5.6,2.8) rectangle +(0.45,0.45); \node[right] at (6.15,3.02) {a term outside $L$ which meets $R$};")
    lines.append(r"\fill (5.82,2.22) circle (2pt); \node[right] at (6.15,2.22) {a site of $R$};")
    lines.append(r"\fill[red!75!black] (5.82,1.42) circle (3pt); \node[right] at (6.15,1.42) {a site of $\partial L$};")
    lines.append(r"\end{tikzpicture}")
    write("fig_region.tex", lines)


def figure_ising():
    lines = [r"\begin{tikzpicture}[x=1.0cm,y=0.95cm]"]
    cases = [(1, 1), (0, 0), (1, 0), (0, 1)]
    for row, (left, right) in enumerate(cases):
        y = 3 - row
        spins = [left] * 3 + [right] * 3
        energy = int(left != right)
        for i, sp in enumerate(spins):
            col = "red!75!black" if i in (0, 5) else "black"
            d = ".32" if sp else "-.32"
            lines.append(r"\draw[%s,very thick,-{Stealth}] (%d,%.2f)--(%d,%.2f);" % (col, i, y - float(d), i, y + float(d)))
        if energy:
            lines.append(r"\draw[red!75!black,dashed,thick] (2.5,%.2f)--(2.5,%.2f);" % (y - .42, y + .42))
        lines.append(r"\node[right] at (5.7,%d) {least energy $%d$};" % (y, energy))
    lines.append(r"\end{tikzpicture}")
    write("fig_ising.tex", lines)


def figure_surface():
    scale, width = 2.6, 22.0
    half = width / 2 / 72.27 * 2.54 / scale                    # half width of the thickening, in lattice units
    shape = r"(0,0) rectangle (1,1) (1,0)--(2,0) (1,1)--(2,1)"
    lines = [r"\begin{tikzpicture}[scale=%.1f]" % scale]
    lines.append(r"\draw[black!60,line width=%.1fpt,line cap=round,line join=round] %s;" % (width + 1.2, shape))
    lines.append(r"\draw[gray!20,line width=%.1fpt,line cap=round,line join=round] %s;" % (width, shape))
    lines.append(r"\fill[gray!20] (0,0) rectangle (1,1);")
    lines.append(r"\draw[very thick] %s;" % shape)
    for v in ((0, 0), (1, 0), (0, 1), (1, 1), (2, 0), (2, 1)):
        lines.append(r"\fill (%d,%d) circle (1.2pt);" % v)
    leaving = [(0, 0, -1, 0), (0, 0, 0, -1), (1, 0, 0, -1), (2, 0, 0, -1), (2, 0, 1, 0), (2, 0, 0, 1),
               (2, 1, 0, 1), (2, 1, 1, 0), (2, 1, 0, -1), (1, 1, 0, 1), (0, 1, 0, 1), (0, 1, -1, 0)]
    for x, y, dx, dy in leaving:
        both = (x, y) == (2, 0) and dy == 1 or (x, y) == (2, 1) and dy == -1
        colour = "red!75!black" if both else "blue!70!black"
        lines.append(r"\draw[%s,densely dashed,thick] (%.3f,%.3f)--(%.3f,%.3f);"
                     % (colour, x + half * dx, y + half * dy, x + .34 * dx, y + .34 * dy))
        lines.append(r"\fill[%s] (%.3f,%.3f) circle (1.4pt);" % (colour, x + half * dx, y + half * dy))
    lines.append(r"\node at (0.5,0.5) {a face of $C$};")
    lines.append(r"\node[right] at (2.55,0.8) {edges of $C$, thickened: $\Sigma_C$};")
    lines.append(r"\node[right,blue!70!black] at (2.55,0.5) {one marked point: the edge leaves $C$};")
    lines.append(r"\node[right,red!75!black] at (2.55,0.2) {two: both ends in $C$, the edge not};")
    lines.append(r"\end{tikzpicture}")
    write("fig_surface.tex", lines)


def figure_outer():
    lines = [r"\begin{tikzpicture}[scale=1.55]"]
    for x0, resolved in ((0.0, False), (3.6, True)):
        lines.append(r"\begin{scope}[xshift=%.2fcm]" % (x0 * 1.55))
        lines.append(r"\fill[blue!8] (-0.4,0) rectangle (1.4,0.55);")
        lines.append(r"\draw[very thick] (-0.4,0)--(1.4,0);")
        lines.append(r"\draw[thick] (0,0)--(0,-1) (1,0)--(1,-1) (0,-1)--(1,-1) (0,0)--(0,0.55) (1,0)--(1,0.55);")
        lines.append(r"\fill (0,0) circle (1.5pt) (1,0) circle (1.5pt) (0,-1) circle (1.5pt) (1,-1) circle (1.5pt);")
        lines.append(r"\node[above] at (0.5,0.12) {$L$};")
        if not resolved:
            lines.append(r"\draw[orange!90!black,very thick] (0.5,-0.5) circle (0.32);")
            lines.append(r"\node at (0.5,-0.5) {$s$};")
        else:
            lines.append(r"\draw[orange!90!black,very thick] (0,-0.28) .. controls (0.3,-0.1) and (0.7,-0.1) .. (1,-0.28);")
            lines.append(r"\draw[violet,very thick] (0,-0.42) .. controls (0.25,-0.62) and (0.35,-0.8) .. (0.5,-0.8) .. controls (0.65,-0.8) and (0.75,-0.62) .. (1,-0.42);")
            lines.append(r"\fill[orange!90!black] (0,-0.28) circle (1.5pt) (1,-0.28) circle (1.5pt);")
            lines.append(r"\node[right,orange!80!black] at (1.12,-0.22) {$x\in\mathcal T_\mu$};")
            lines.append(r"\node[right,violet] at (1.12,-0.75) {$y$, outside $V$};")
        lines.append(r"\end{scope}")
    lines.append(r"\node at (2.45,-0.45) {$\to$};")
    lines.append(r"\end{tikzpicture}")
    write("fig_outer.tex", lines)


def figure_arcs():
    n = 6
    cycle = [((i, 0), (i + 1, 0)) for i in range(n)] + [((n, j), (n, j + 1)) for j in range(n)] + \
            [((i + 1, n), (i, n)) for i in reversed(range(n))] + [((0, j + 1), (0, j)) for j in reversed(range(n))]
    broken = [2, 9, 16]
    lines = [r"\begin{tikzpicture}[scale=0.78]"]
    for k in broken:
        (x1, y1), (x2, y2) = cycle[k]
        fx = min(x1, x2) - (1 if x1 == x2 == n else 0)
        fy = min(y1, y2) - (1 if y1 == y2 == n else 0)
        lines.append(r"\fill[red!22] (%d,%d) rectangle +(1,1); \node[red!60!black] at (%.1f,%.1f) {$P_\mu$};" % (fx, fy, fx + .5, fy + .5))
    lines.append(r"\draw[gray!35] (0,0) grid (%d,%d);" % (n, n))
    colours = ["blue!75!black", "teal!80!black", "violet"]
    arcs, start = [], broken[-1] + 1
    for a, k in enumerate(broken):
        edges = []
        e = start % len(cycle)
        while e != k:
            edges.append(e)
            e = (e + 1) % len(cycle)
        arcs.append(edges)
        start = k + 1
    for a, edges in enumerate(arcs):
        for e in edges:
            (x1, y1), (x2, y2) = cycle[e]
            lines.append(r"\draw[%s,line width=1.8pt] (%d,%d)--(%d,%d);" % (colours[a], x1, y1, x2, y2))
    for k in broken:
        (x1, y1), (x2, y2) = cycle[k]
        lines.append(r"\draw[red!75!black,line width=1.2pt] (%d,%d)--(%.2f,%.2f) (%.2f,%.2f)--(%d,%d);"
                     % (x1, y1, x1 + .33 * (x2 - x1), y1 + .33 * (y2 - y1),
                        x1 + .67 * (x2 - x1), y1 + .67 * (y2 - y1), x2, y2))
    for i in range(n + 1):
        lines.append(r"\draw (%d,0)--(%d,-0.35) (%d,%d)--(%d,%.2f) (0,%d)--(-0.35,%d) (%d,%d)--(%.2f,%d);"
                     % (i, i, i, n, i, n + .35, i, i, n, i, n + .35, i))
        for v in ((i, 0), (i, n), (0, i), (n, i)):
            lines.append(r"\fill (%d,%d) circle (1.6pt);" % v)
    for a, edges in enumerate(arcs):
        (x1, y1), (x2, y2) = cycle[edges[len(edges) // 2]]
        xm, ym = (x1 + x2) / 2, (y1 + y2) / 2
        dx = -.75 if xm == 0 else (.75 if xm == n else 0)
        dy = -.75 if ym == 0 else (.75 if ym == n else 0)
        lines.append(r"\node[%s] at (%.2f,%.2f) {arc %d};" % (colours[a], xm + dx, ym + dy, a + 1))
    lines.append(r"\end{tikzpicture}")
    write("fig_arcs.tex", lines)


def figure_cases():
    lines = [r"\begin{tikzpicture}"]
    # left: the annulus
    lines.append(r"\fill[gray!22,rounded corners=14pt] (0,0) rectangle (4,3.2);")
    lines.append(r"\draw[very thick,rounded corners=14pt] (0,0) rectangle (4,3.2);")
    lines.append(r"\fill[white,rounded corners=9pt] (1.2,1.15) rectangle (2.8,2.05);")
    lines.append(r"\draw[very thick,rounded corners=9pt] (1.2,1.15) rectangle (2.8,2.05);")
    lines.append(r"\fill[blue!70!black] (2,2.05) circle (2pt) (2,1.15) circle (2pt);")
    lines.append(r"\node at (2,1.6) {$f_0\cup f_1$};")
    lines.append(r"\node[above,blue!70!black] at (2,2.1) {two halves of $g$};")
    lines.append(r"\node at (2,0.55) {type $X$ and its dual};")
    lines.append(r"\node at (2,-0.5) {$\mu=\emptyset$: an annulus};")
    # right: the corner disc
    lines.append(r"\begin{scope}[xshift=6.6cm,yshift=0.35cm]")
    lines.append(r"\fill[gray!22] (1.2,1.2) circle (1.05); \draw[very thick] (1.2,1.2) circle (1.05);")
    lines.append(r"\fill (1.2,1.2) circle (2.4pt);")
    lines.append(r"\draw (1.2,1.2)--(0.15,1.2) (1.2,1.2)--(1.2,0.15);")
    lines.append(r"\draw[red!75!black,thick] (1.2,1.2)--(2.25,1.2) (1.2,1.2)--(1.2,2.25);")
    lines.append(r"\fill[blue!70!black] (0.15,1.2) circle (2pt) (1.2,0.15) circle (2pt);")
    lines.append(r"\fill[red!75!black] (2.25,1.2) circle (2pt) (1.2,2.25) circle (2pt);")
    lines.append(r"\node[left] at (0.1,1.2) {$\mathbf 1$}; \node[below] at (1.2,0.1) {$w_i$};")
    lines.append(r"\node[above] at (1.2,2.3) {$\mathbf 1$}; \node[right] at (2.3,1.2) {$w_i$};")
    lines.append(r"\node at (1.2,-0.85) {a corner with both edges broken: a disc};")
    lines.append(r"\end{scope}")
    lines.append(r"\end{tikzpicture}")
    write("fig_cases.tex", lines)


def figure_rings():
    n = 7
    lines = [r"\begin{tikzpicture}[scale=0.62]"]
    lines.append(r"\fill[orange!30] (0,0) rectangle (%d,%d);" % (n, n))
    lines.append(r"\fill[blue!18] (1,1) rectangle (%d,%d);" % (n - 1, n - 1))
    lines.append(r"\draw[gray!60] (0,0) grid (%d,%d);" % (n, n))
    lines.append(r"\draw[very thick] (0,0) rectangle (%d,%d);" % (n, n))
    lines.append(r"\node[blue!60!black,fill=blue!18,inner sep=2pt] at (%.1f,%.1f) {$L\setminus Q$, side $n-2$};" % (n / 2, n / 2))
    lines.append(r"\node[right] at (%.1f,%.1f) {$Q$: faces with an edge in $Z$};" % (n + .4, n - 1.0))
    lines.append(r"\node[right] at (%.1f,%.1f) {$\sum_\mu|P_\mu|A_\mu\le\sum_{f\in Q}(\mathbf 1-B_f)$};" % (n + .4, n - 2.4))
    lines.append(r"\node[right] at (%.1f,%.1f) {$\Rightarrow\ \sum_{f\in L\setminus Q}\omega(\mathbf 1-B_f)\le2$};" % (n + .4, n - 3.8))
    lines.append(r"\end{tikzpicture}")
    write("fig_rings.tex", lines)


def figure_flow():
    boxes = [r"a pure ground state lives in one sector representation $\pi_X$\\(\cref{prop:two} and (F4))",
             r"there the ground states are the lowest eigenvectors of $H_X$\\(irreducibility)",
             r"every ground state is a barycentre of pure ones\\(\cref{thm:commuting}, Choquet)",
             r"the lowest eigenvalue $E_X$ is $0$, $1$ or $2$, according to $X$\\((F2), (F3), (F4))"]
    lines = [r"\begin{tikzpicture}[box/.style={draw,rounded corners,align=center,inner sep=5pt,text width=10.4cm,font=\small}]"]
    for i, b in enumerate(boxes):
        lines.append(r"\node[box] (b%d) at (0,%.2f) {%s};" % (i, -1.65 * i, b))
    for i in range(3):
        lines.append(r"\draw[-{Stealth},thick] (b%d)--(b%d);" % (i, i + 1))
    lines.append(r"\end{tikzpicture}")
    write("fig_flow.tex", lines)


if __name__ == "__main__":
    for f in (figure_region, figure_ising, figure_surface, figure_outer, figure_arcs, figure_cases,
              figure_rings, figure_flow, figure_spectrum, figure_groups, figure_su2):
        f()
