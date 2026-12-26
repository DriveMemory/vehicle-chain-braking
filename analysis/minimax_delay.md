# Worst-case loss of admissible delay

Consider a chain of $n$ followers at a common initial speed with one inter-onset delay. In the stopping-distance savings coordinate, write $\Delta$ for the largest distance between consecutive grid nodes, expressed in seconds after division by speed. For a weakly braking leader and either profile family in the model, the largest loss of critical delay across positive initial time gaps is

$$
\sup_{h_i>0}\bigl(r_{\mathrm{continuous}}-r_{\mathrm{grid}}\bigr)
=\frac{n-1}{n}\Delta.
$$

For one follower the loss vanishes. With two or more followers, equal spacing in the savings coordinate minimizes the largest cell at a fixed interval count. The placement that maximizes the mean first-passage index under a chosen spacing distribution can differ.

[The implementation](../src/minimax.py) checks tight examples and compares critical delays within each road series. See [numerical checks](../reference/checks/minimax.json) for the analytic comparisons. In [minimax.csv](../reference/results/minimax.csv), `only_shape` and `only_x` count chains that pass at the prescribed delay for just one of the two grids. The mean loss and its bound use seconds.
