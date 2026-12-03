"""Shared trajectory animation rendering and video export."""

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from src.dynamics.cr3bp import MU, LU


def render(paths, targets, labels, dest, fps, title, days=None, raw=()):
    n = len(paths[0])
    fig = plt.figure(figsize=(11, 6), layout="constrained")
    ax = fig.add_subplot(121 if days is not None else 111, projection="3d")
    ax.set(
        xlabel="x [LU]",
        ylabel="y [LU]",
        zlabel="z [LU]",
        title="Earth-Moon rotating frame",
    )
    ax.view_init(24, -28)
    ax.scatter(1 - MU, 0, 0, color="gray")
    ax.text(1 - MU, 0, 0, "Moon")
    ax.scatter(*np.asarray(targets).T, marker="*", color="black", label="Arrival")
    lines = []
    dots = []
    error_lines = []
    if days is not None:
        error = fig.add_subplot(122)
        error.set(
            xlabel="Time from departure [days]",
            ylabel="Position separation [km]",
            title="Distance from reference",
        )
    for i, y in enumerate(paths):
        color = plt.colormaps["turbo"](i / max(len(paths) - 1, 1))
        ax.plot(*y.T, color=".85", lw=0.7)
        if len(raw):
            ax.plot(*raw[i].T, "--", color=color, lw=0.8)
        (line,) = ax.plot([], [], [], color=color, label=labels[i])
        (dot,) = ax.plot([], [], [], "o", color=color, ms=4)
        lines.append(line)
        dots.append(dot)
        if days is not None:
            sep = np.linalg.norm(y - paths[0], axis=1) * LU
            error.update_datalim(np.column_stack([days, sep]))
            (e,) = error.plot([], [], color=color)
            error_lines.append((e, sep))
    if days is not None:
        error.autoscale_view()
    ax.set_aspect("equal")
    if len(paths) <= 8:
        ax.legend(fontsize=8)
    fig.suptitle(title)

    def update(i):
        j = min(i + 1, n)
        for k, y in enumerate(paths):
            lines[k].set_data_3d(*y[:j].T)
            dots[k].set_data_3d(*y[j - 1 : j].T)
        for e, sep in error_lines:
            e.set_data(days[:j], sep[:j])

    movie = FuncAnimation(
        fig, update, frames=n + 2 * fps, interval=1000 / fps, repeat=False
    )
    if dest is None:
        plt.show()
    else:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.suffix.lower() == ".gif":
            writer = PillowWriter(fps=fps)
        else:
            import imageio_ffmpeg

            mpl.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
            writer = FFMpegWriter(
                fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"]
            )
        movie.save(dest, writer=writer, dpi=96)
    plt.close(fig)
