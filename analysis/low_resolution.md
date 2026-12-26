# Finite grids with few braking levels

The exploratory calculation in [coarse.py](../src/coarse.py) compares three placements on the normalized stopping-distance axis. The column `shape` identifies equal spacing (`x`), a density with a lower bound (`bounded`), or the unrestricted solution mixed with 5% uniform density (`mixture`).

In [small_grid.csv](../reference/results/small_grid.csv), `K` counts intervals. The number of available levels is `K + 1`. The calculation uses $\chi=8$, $\gamma=1.25$, $B=2$ s and $r=1$ s with uniform innovations. The noise scale is $\varepsilon=1/\sqrt{8K}$. The transition matrix uses the maximum approach over the full stopping maneuver. The endpoint test supplies a separate diagnostic.

Read `mean` as the expected first failing link. The feasible prefix ends one link earlier. For each family and interval count, `gain_pct` compares the mean with that of equally spaced savings. The [paired simulations](../reference/results/paired_check.csv) use common draws for the placements. The [recorded-gap comparisons](../reference/results/cap_roads.csv) report changes in both directions on identical sets of chains within each road series.
