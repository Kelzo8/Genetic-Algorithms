"""Figure styling and drawing shared by the analyses."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # write files only; no window needed

from matplotlib.lines import Line2D  # noqa: E402

# Two conditions: the slide colours (teal, coral). More: a categorical palette
# whose order keeps neighbouring boxes and lines apart for colour-blind
# readers. Both were checked with a colour-blindness validator.
CONDITION_COLOURS = ("#2A9D8F", "#E76F51")
MANY_CONDITION_COLOURS = ("#257de0", "#f47230", "#00b894", "#f2a600",
                          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
REFERENCE_GREY = "#8A8A8A"
TEXT_INK = "#264653"


def condition_colours(conditions) -> dict[str, str]:
    """A fixed colour per condition, in the order the experiment defines them."""
    palette = CONDITION_COLOURS if len(conditions) <= 2 else MANY_CONDITION_COLOURS
    if len(conditions) > len(palette):
        raise ValueError(f"figures support at most {len(palette)} conditions")
    return dict(zip(conditions, palette))


def style_axes(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=TEXT_INK)


def grouped_boxplot(ax, values, conditions, colours) -> None:
    """One box per condition side by side at each group's x position.

    values[condition] holds one list of per-run values for each group.
    """
    width = 0.8 / len(conditions)
    for k, condition in enumerate(conditions):
        n_groups = len(values[condition])
        positions = [g + (k - (len(conditions) - 1) / 2) * width for g in range(n_groups)]
        ax.boxplot(
            values[condition],
            positions=positions, widths=width * 0.85, patch_artist=True,
            boxprops={"facecolor": colours[condition], "edgecolor": "white"},
            medianprops={"color": TEXT_INK, "linewidth": 1.5},
            whiskerprops={"color": colours[condition]},
            capprops={"color": colours[condition]},
            flierprops={"marker": "o", "markersize": 4,
                        "markerfacecolor": colours[condition], "markeredgecolor": "white"},
        )


def group_lines(ax, levels, colour, linestyle, label) -> Line2D:
    """A short horizontal line across each group at its level (e.g. a baseline);
    returns a legend handle for it."""
    groups = range(len(levels))
    ax.hlines(levels, [g - 0.45 for g in groups], [g + 0.45 for g in groups],
              colors=colour, linestyles=linestyle, linewidth=1.5, zorder=3)
    return Line2D([], [], color=colour, linestyle=linestyle, linewidth=1.5, label=label)
