"""
Split a matrix into low-rank and sparse pieces
==============================================

This example builds a matrix from pieces we know, and then checks that GODEC can find them
again.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from godec import godec_greedy_semisoft, godec_standard

# %%
# Build some data
# ---------------
# We start with a **low-rank** piece.
# It has 200 rows and 40 columns, but every row is a mix of the same three patterns,
# so its rank is 3.
rng = np.random.default_rng(0)
n_rows, n_columns, rank = 200, 40, 3

true_low_rank = rng.standard_normal((n_rows, rank)) @ rng.standard_normal((rank, n_columns))

# %%
# Next comes a **sparse** piece: 100 large spikes in random places. Everything else is zero.
n_spikes = 100

true_sparse = np.zeros(n_rows * n_columns)
spike_locations = rng.choice(true_sparse.size, size=n_spikes, replace=False)
true_sparse[spike_locations] = rng.choice([-15, 15], size=n_spikes)
true_sparse = true_sparse.reshape(n_rows, n_columns)

# %%
# Finally, we add a little **noise** to every value.
true_noise = 0.1 * rng.standard_normal((n_rows, n_columns))

data = true_low_rank + true_sparse + true_noise

# %%
# Run standard GODEC
# ------------------
# The standard method needs to know the rank of the low-rank piece (``rank``)
# and how many values the sparse piece may hold (``card``).
# Setting ``rng`` makes the result the same every time.
low_rank, sparse, reconstruction, noise, rmse = godec_standard(
    data,
    rank=rank,
    card=n_spikes,
    iterated_power=2,
    max_iter=10,
    rng=0,
)


# %%
# Let's compare the pieces GODEC found (bottom row) with the pieces we built (top row).
def plot_pieces(estimates, title):
    """Show the true pieces above the estimated ones."""
    truths = [data, true_low_rank, true_sparse, true_noise]
    names = ["Data", "Low-rank", "Sparse", "Noise"]

    fig, axes = plt.subplots(nrows=2, ncols=4, figsize=(10, 6), layout="constrained")
    for i_col, (truth, estimate, name) in enumerate(zip(truths, estimates, names, strict=True)):
        vmax = max(np.abs(truth).max(), np.abs(estimate).max())
        for i_row, (arr, label) in enumerate([(truth, "True"), (estimate, "Estimated")]):
            ax = axes[i_row, i_col]
            ax.imshow(arr, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
            ax.set_title(f"{label} {name.lower()}" if i_col else name)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(title)
    return fig


fig = plot_pieces([data, low_rank, sparse, noise], "Standard GODEC")

# %%
# The sparse piece lines up with the spikes we added.
# The low-rank piece is close to the truth, but not perfect:
# some of what belongs there has ended up in the noise piece instead,
# which is why the estimated noise is larger than the noise we added.
#
# We can put a number on this with the correlation between each true piece and its estimate.
for name, truth, estimate in [
    ("Low-rank", true_low_rank, low_rank),
    ("Sparse", true_sparse, sparse),
]:
    correlation = np.corrcoef(truth.ravel(), estimate.ravel())[0, 1]
    print(f"{name}: correlation with the truth = {correlation:.3f}")

# %%
# Run greedy semi-soft GODEC
# --------------------------
# The greedy method does not take a number of sparse values.
# Instead, it keeps every value that is larger than a threshold, ``tau``.
# We pick a threshold well above the noise but well below the spikes.
#
# The rank grows in steps of ``rank_step_size`` until it reaches ``rank``.
# Here, we go straight to a rank of 3 in a single step.
low_rank, sparse, reconstruction, noise, error = godec_greedy_semisoft(
    data,
    rank=rank,
    tau=1,
    iterated_power=20,
    rank_step_size=rank,
    rng=0,
)

fig = plot_pieces([data, low_rank, sparse, noise], "Greedy semi-soft GODEC")

# %%
# On these data, the greedy method recovers both pieces almost perfectly.
for name, truth, estimate in [
    ("Low-rank", true_low_rank, low_rank),
    ("Sparse", true_sparse, sparse),
]:
    correlation = np.corrcoef(truth.ravel(), estimate.ravel())[0, 1]
    print(f"{name}: correlation with the truth = {correlation:.3f}")

# %%
# Watch the error fall
# --------------------
# The last output of the greedy method records the error after each update.
# It drops quickly and then levels off, which tells us that the algorithm has settled.
fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
ax.plot(error, marker="o")
ax.set_xlabel("Update")
ax.set_ylabel("Relative error")
ax.set_title("Greedy semi-soft GODEC")
plt.show()
