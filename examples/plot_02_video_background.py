"""
Separate a moving object from its background
============================================

A classic use of GODEC is pulling a moving object out of a video.
The background barely changes from frame to frame, so it is **low-rank**.
The object covers only a few pixels of each frame, so it is **sparse**.

To keep this example small and quick, we make our own short video.
"""

# %%
import matplotlib.pyplot as plt
import numpy as np

from godec import godec_greedy_semisoft, godec_standard

# %%
# Make a video
# ------------
# The background is a smooth gradient whose brightness slowly rises and falls,
# like a room where the lights flicker.
rng = np.random.default_rng(0)
height, width, n_frames = 40, 60, 50

y, x = np.mgrid[0:height, 0:width]
background = 0.2 + 0.4 * (x / width) + 0.2 * np.sin(y / 6)
brightness = 1 + 0.2 * np.sin(np.linspace(0, 2 * np.pi, n_frames))
video = background[:, :, np.newaxis] * brightness

# %%
# A bright square moves across the scene from left to right.
square_size = 8
is_square = np.zeros(video.shape, dtype=bool)
for i_frame in range(n_frames):
    left = i_frame
    is_square[10 : 10 + square_size, left : left + square_size, i_frame] = True

video[is_square] = 1

# %%
# Last, we add a little grain to every pixel.
video = video + 0.01 * rng.standard_normal(video.shape)

# %%
# Turn the video into a matrix
# ----------------------------
# GODEC works on a two-dimensional matrix.
# We give each pixel its own row and each frame its own column.
data = video.reshape(height * width, n_frames)
print(f"The matrix has {data.shape[0]} rows (pixels) and {data.shape[1]} columns (frames).")

# %%
# Run standard GODEC
# ------------------
# The background is one picture that gets brighter and darker, so a rank of 1 is enough.
# We let the sparse piece hold as many values as the square covers over the whole video.
low_rank, sparse, reconstruction, noise, rmse = godec_standard(
    data,
    rank=1,
    card=int(is_square.sum()),
    iterated_power=2,
    max_iter=10,
    rng=0,
)


# %%
# To look at the result, we turn each piece back into a video and show a few frames.
def plot_frames(pieces, title, frames=(5, 20, 35)):
    """Show a few frames of each piece."""
    fig, axes = plt.subplots(
        nrows=len(pieces),
        ncols=len(frames),
        figsize=(8, 7),
        layout="constrained",
    )
    for i_row, (name, piece) in enumerate(pieces.items()):
        piece_video = piece.reshape(height, width, n_frames)
        for i_col, frame in enumerate(frames):
            ax = axes[i_row, i_col]
            ax.imshow(piece_video[:, :, frame], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([])
            ax.set_yticks([])
            if i_row == 0:
                ax.set_title(f"Frame {frame}")

            if i_col == 0:
                ax.set_ylabel(name)

    fig.suptitle(title)
    return fig


fig = plot_frames(
    {"Video": data, "Low-rank": low_rank, "Sparse": sparse, "Noise": np.abs(noise)},
    "Standard GODEC",
)

# %%
# The low-rank piece holds the background and the sparse piece holds the square.
#
# Run greedy semi-soft GODEC
# --------------------------
# The greedy method picks out the sparse piece with a threshold, ``tau``,
# instead of a number of values.
# Pixel values run from 0 to 1 here, and the grain is about 0.01,
# so a threshold of 0.1 sits safely between the grain and the square.
low_rank, sparse, reconstruction, noise, error = godec_greedy_semisoft(
    data,
    rank=1,
    tau=0.1,
    iterated_power=20,
    rank_step_size=1,
    rng=0,
)

fig = plot_frames(
    {"Video": data, "Low-rank": low_rank, "Sparse": sparse, "Noise": np.abs(noise)},
    "Greedy semi-soft GODEC",
)

# %%
# The square is fainter in the sparse piece than in the video, and a trace of it shows up in
# the noise piece.
# That is the "soft" part of the method at work:
# every value that is kept is also shrunk toward zero by ``tau``,
# and the part that is shaved off is counted as noise.
#
# How well did it find the square?
# --------------------------------
# We know where the square is in every frame, so we can check the sparse piece against it.
found = sparse.reshape(video.shape) != 0
print(f"Share of the square's pixels in the sparse piece: {found[is_square].mean():.0%}")
print(f"Share of the background's pixels in the sparse piece: {found[~is_square].mean():.0%}")

plt.show()
