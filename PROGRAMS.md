# The ground states of the Levin-Wen string-net models

Yitzchak Shmalo. The paper is `levin-wen-ground-states.pdf` (source `levin-wen-ground-states.tex`, with the figures in `fig_*.tex`).

The programs need Python 3 with numpy.

- `check_energies.py`: for the category of G-graded vector spaces, the least energy in every boundary sector of a
  small patch, counted from the Hamiltonian with characters.
- `make_figures.py`: computes the numbers in the figures and draws eleven of them (`fig_*.tex`). It imports
  `check_energies.py`.
- `check_edges.py`: the same count when a broken edge costs J of its own, as in the section on edge
  constraints: every sector has lowest energy min(n_X, J+2) on the patches tried. It imports
  `check_energies.py`.
