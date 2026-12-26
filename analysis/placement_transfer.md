# The five-level comparison

The exploratory calculation in [placement_transfer.py](../validation/placement_transfer.py) examines why the ordering of two grids changes with resolution. In [small_grid.csv](../reference/results/small_grid.csv), select `shape = bounded` and compare the following changes in the mean first-failure index relative to equal spacing in stopping-distance savings.

| Intervals | Levels | Constant rate | One switch |
| ---: | ---: | ---: | ---: |
| 4 | 5 | −0.895% | −0.323% |
| 8 | 9 | +1.301% | +1.966% |

The calculation interpolates between the two sets of nodes. It checks the derivative at equal spacing and the finite difference in the mean. A terminal-position calculation helps isolate the effect of contact while the vehicles are still moving.

For five levels, a separate symbolic calculation varies the inner nodes of a symmetric family. The exact brackets in the [certificate](../reference/secondary/placement_transfer.json) refer to the node position. The search covers this family only. See [the validation instructions](../docs/SECOND_IMPLEMENTATIONS.md) for the run command and the scope of the check.
