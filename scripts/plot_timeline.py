#!/usr/bin/env python3
"""Draw matched, SM-local dependency windows from normalized interval records."""

import argparse
import csv
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median

COLORS = {
    "copy": "#087f6c",
    "shared": "#288bb9",
    "qk": "#6455a2",
    "pv": "#aa58a7",
    "softmax": "#c9751b",
    "fp32": "#b44f64",
    "layout": "#597080",
    "wait": "#9c623b",
}


@dataclass(frozen=True)
class Interval:
    arm: str
    capture: str
    sm: str
    cta: str
    tile: int
    worker: str
    row: str
    operation: str
    kind: str
    begin: int
    end: int

    @classmethod
    def from_csv(cls, row):
        return cls(**{key: int(row[key]) if key in ("tile", "begin", "end") else row[key].strip()
                      for key in cls.__dataclass_fields__})


def select_windows(intervals, spec, tiles, colors):
    groups = defaultdict(list)
    arms = spec["arms"]
    rows = spec["rows"]
    workers = spec["workers"]
    if not arms or not rows or not workers or len(tiles) < 2 or len(tiles) != len(set(tiles)):
        raise ValueError("Specify backends, rows, workers, and at least two distinct anchor tiles.")
    for item in intervals:
        if item.end <= item.begin:
            raise ValueError(f"Interval must have positive duration: {item}")
        if item.arm not in arms or item.row not in rows or item.worker not in workers or item.kind not in colors:
            raise ValueError(f"Unknown backend, row, worker, or kind: {item}")
        groups[item.arm, item.capture].append(item)
    windows = {}
    for arm in arms:
        anchor = spec["anchor"]
        worker = anchor["worker"]
        operation = anchor["operation"]
        captures = []
        skipped = []
        for (name, capture), items in groups.items():
            if name != arm:
                continue
            if len({(item.sm, item.cta) for item in items}) != 1:
                raise ValueError(f"{arm}/{capture} mixes CTA or SM scopes.")
            marks = {}
            for item in items:
                if item.worker == worker and item.operation == operation and item.tile in tiles:
                    if item.tile in marks:
                        raise ValueError(f"{arm}/{capture} repeats anchor for tile {item.tile}.")
                    marks[item.tile] = item.begin
            if len(marks) != len(tiles):
                skipped.append(capture)
                continue
            starts = [marks[tile] for tile in tiles]
            if any(b <= a for a, b in zip(starts, starts[1:])):
                raise ValueError(f"{arm}/{capture} does not follow the requested tile order.")
            span = (starts[-1] - starts[0]) / (len(tiles) - 1)
            captures.append((span, capture, starts, items))
        if not captures:
            raise ValueError(f"{arm} has no complete capture for the requested window.")
        typical = median(entry[0] for entry in captures)
        _, capture, starts, items = min(captures, key=lambda entry: (abs(entry[0] - typical), entry[1]))
        windows[arm] = (starts, items)
        periods = [entry[0] for entry in captures]
        print(f"{arm}: capture {capture}; average per anchor interval across complete captures "
              f"{typical:g} (range {min(periods):g}–{max(periods):g}; n={len(periods)})")
        if skipped:
            print(f"{arm}: ignored incomplete captures {', '.join(skipped)}")
    return windows


def annotate_operations(ax, labels):
    """Place labels above bars, keeping each worker's labels in time order."""
    from matplotlib.font_manager import FontProperties

    renderer = ax.figure.canvas.get_renderer()
    left, right = ax.bbox.xmin + 2, ax.bbox.xmax - 2
    pixels_per_point = ax.figure.dpi / 72
    for y, lane in labels.items():
        bars = sorted(lane)
        font = FontProperties(size=7)
        gap = 3
        for size in (7, 6, 5):
            font.set_size(size)
            widths = [renderer.get_text_width_height_descent(text, font, False)[0]
                      for _, _, text, _ in bars]
            if sum(widths) + gap * (len(widths) - 1) <= right - left:
                break
        else:
            raise ValueError("Operation labels exceed the width of a lane. Use a shorter zoom or shorter operation labels.")
        extents = [(ax.transData.transform((a, y))[0], ax.transData.transform((b, y))[0])
                   for a, b, _, _ in bars]
        centers = [(a + b) / 2 for a, b in extents]
        positions = []
        cursor = left
        for center, width in zip(centers, widths, strict=True):
            position = max(center, cursor + width / 2)
            positions.append(position)
            cursor = position + width / 2 + gap
        cursor = right
        for i in range(len(positions) - 1, -1, -1):
            positions[i] = min(positions[i], cursor - widths[i] / 2)
            cursor = positions[i] - widths[i] / 2 - gap
        for (begin, end, text, color), (a, b), center, position, width in zip(
                bars, extents, centers, positions, widths, strict=True):
            leader = width + 2 > b - a or abs(position - center) > 3
            arrow = dict(arrowstyle="-", color=color, lw=.5, shrinkA=0, shrinkB=0) if leader else None
            ax.annotate(text, ((begin + end) / 2, y),
                        xytext=((position - center) / pixels_per_point, 2.2 if leader else 1.1),
                        textcoords="offset points", ha="center", va="bottom", fontproperties=font,
                        color="#24364a", arrowprops=arrow, annotation_clip=True, zorder=6)


def render(windows, spec, tiles, colors, output, margin, show_operations=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    rows = list(spec["rows"])
    workers = list(spec["workers"])
    figure_width = 22 if show_operations else 14
    row_height = max(.46, .33 * len(workers)) if show_operations else .34
    fig, axes = plt.subplots(
        len(windows), 1, figsize=(figure_width, max(5, 1.9 + len(windows) * (1.1 + row_height * len(rows)))),
        sharex=True, squeeze=False,
    )
    panels = axes[:, 0]
    common_end = max(starts[-1] - starts[0] for starts, _ in windows.values())
    used = {}
    operation_labels = []
    for ax, (arm, (starts, items)) in zip(panels, windows.items(), strict=True):
        start = starts[0]
        stop = starts[-1] - start
        ax.axvspan(0, stop, color="#eef3f9", zorder=0)
        for tile, t in zip(tiles, starts, strict=True):
            x = t - start
            ax.axvline(x, color="#a1adbd", linestyle="--", linewidth=.65, zorder=2)
            ax.annotate(str(tile), (x, -.64), xytext=(4, 0), textcoords="offset points",
                        ha="left", va="center", fontsize=8, color="#344962", clip_on=True)
        height = .75 / len(workers)
        labels = defaultdict(list)
        for item in items:
            begin = max(-margin, item.begin - start)
            end = min(stop + margin, item.end - start)
            if end <= begin:
                continue
            row = rows.index(item.row)
            sublane = workers.index(item.worker)
            y = row - .375 + sublane * height
            color = colors[item.kind]
            top = y + (.49 if show_operations else .07) * height
            bar_height = (.43 if show_operations else .86) * height
            ax.broken_barh([(begin, end - begin)], (top, bar_height),
                           facecolors=color, zorder=3)
            if show_operations:
                text = spec.get("operation_labels", {}).get(item.operation, item.operation)
                if not text.strip():
                    raise ValueError(f"Empty operation label for {item.operation}")
                labels[top].append((begin, end, text, color))
            used[item.kind] = color
        operation_labels.append(labels)
        ax.set_title(spec["arms"][arm], loc="left", fontweight="bold", fontsize=12)
        ax.set_yticks(range(len(rows)), spec["rows"].values())
        ax.set_ylim(len(rows) - .48, -.87)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e7ef", linewidth=.6)
        ax.tick_params(axis="y", length=0)
        for side in ("left", "right", "top"):
            ax.spines[side].set_visible(False)
    panels[-1].set_xlim(-margin, common_end + margin)
    panels[-1].set_xlabel(f"{spec.get('unit', 'SM clock cycles')} from {spec['anchor']['operation']} on tile {tiles[0]}")
    fig.suptitle(spec["title"], x=.19, y=.981, ha="left", fontsize=17, fontweight="bold")
    fig.text(.19, .943, spec.get("scope", ""), fontsize=9, color="#40526b")
    handles = [Patch(color=color, label=spec.get("kinds", {}).get(kind, kind)) for kind, color in used.items()]
    fig.legend(handles=handles, loc="lower center", ncol=min(5, len(handles)), frameon=False,
               bbox_to_anchor=(.57, .060), fontsize=9)
    fig.text(.19, .039, "Sublanes, top to bottom · " + " · ".join(spec["workers"].values()),
             fontsize=9, color="#40526b")
    fig.text(.19, .016, spec.get("note", "Bars show software windows and explicit waits."),
             fontsize=9, color="#40526b")
    fig.subplots_adjust(left=.19, right=.98, top=.876, bottom=.19, hspace=.48)
    if show_operations:
        fig.canvas.draw()
        for ax, labels in zip(panels, operation_labels, strict=True):
            annotate_operations(ax, labels)
    output.parent.mkdir(parents=True, exist_ok=True)
    for suffix in (".pdf", ".png"):
        target = output.with_suffix(suffix)
        fig.savefig(target, dpi=180)
        print(target.resolve())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("intervals", type=Path, help="CSV with normalized CTA intervals")
    parser.add_argument("spec", type=Path, help="JSON comparison specification")
    parser.add_argument("--output", required=True, type=Path, help="output PDF/PNG stem")
    parser.add_argument("--tiles", type=int, nargs="+", help="override the spec's window, in execution order")
    parser.add_argument("--margin", type=int, default=0, help="context on each side in trace units")
    parser.add_argument("--label-operations", action="store_true", help="label every visible bar with its operation")
    args = parser.parse_args()
    try:
        if args.margin < 0:
            raise ValueError("Margin must be nonnegative.")
        spec = json.loads(args.spec.read_text(encoding="utf-8"))
        colors = COLORS | spec.get("colors", {})
        tiles = args.tiles or spec["tiles"]
        with args.intervals.open(encoding="utf-8", newline="") as file:
            intervals = [Interval.from_csv(row) for row in csv.DictReader(file)]
        windows = select_windows(intervals, spec, tiles, colors)
        render(windows, spec, tiles, colors, args.output, args.margin, args.label_operations)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ImportError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
