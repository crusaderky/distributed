"""Regenerate the demo.py RSS plots from the per-env CSVs in logs/demo/.

Outputs (under plots/):
  bytes.png / numpy.png                         -- all envs except gc-mi-collect
  bytes_gc_mi_collect_off.png / numpy_..._off  -- gc-mi-collect envs, flag unset
  bytes_gc_mi_collect_on.png / numpy_..._on    -- gc-mi-collect envs, flag=1
"""

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parent

ALL_SERIES = [
    ("py314", "3.14.11 (GIL)", "#1f77b4"),
    ("py315", "3.15.3 (GIL)", "#ff7f0e"),
    ("py314t", "3.14.11t", "#2ca02c"),
    ("py315t", "3.15.3t", "#d62728"),
    ("py316t", "3.16t", "#9467bd"),
    ("py316t-pr160150", "3.16t + #160150", "#8c564b"),
    ("py316t-pr159718", "3.16t + #159718 (mimalloc v3)", "#17becf"),
]

GC_OFF_SERIES = [
    ("py314t-gc-mi-collect-off", "3.14.11t+ + gc-mi-collect (flag unset)", "#2ca02c"),
    ("py315t-gc-mi-collect-off", "3.15.3t+ + gc-mi-collect (flag unset)", "#d62728"),
    ("py316t-gc-mi-collect-off", "3.16t + gc-mi-collect (flag unset)", "#9467bd"),
]

GC_ON_SERIES = [
    ("py314t-gc-mi-collect-on", "3.14.11t+ + gc-mi-collect (flag=1)", "#2ca02c"),
    ("py315t-gc-mi-collect-on", "3.15.3t+ + gc-mi-collect (flag=1)", "#d62728"),
    ("py316t-gc-mi-collect-on", "3.16t + gc-mi-collect (flag=1)", "#9467bd"),
]


def read(prefix: str, kind: str):
    path = REPO / "logs" / "demo" / f"{prefix}_{kind}.csv"
    if not path.exists():
        return None
    with path.open() as fh:
        rows = list(csv.reader(fh))[1:]
    return [(float(t), float(rss) / 2**30) for t, rss in rows]


def make_plot(series, kind: str, out_name: str, title: str) -> None:
    fig, ax = plt.subplots(figsize=(13, 7.5), dpi=150)
    handles = []
    for prefix, label, colour in series:
        data = read(prefix, kind)
        if not data:
            print(f"skip {prefix}_{kind}.csv (missing)", file=sys.stderr)
            continue
        (line,) = ax.plot(
            [t for t, _ in data],
            [rss for _, rss in data],
            label=label,
            color=colour,
            linewidth=1.1,
        )
        handles.append(line)

    ax.set_title(title)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("RSS (GiB)")
    ax.grid(True, alpha=0.3)
    ax.set_xlim(-10, 210)
    ax.legend(
        handles=handles,
        title="python",
        loc="upper center",
        bbox_to_anchor=(0.5, -0.13),
        ncol=2,
        frameon=True,
    )
    fig.subplots_adjust(bottom=0.26)
    out = REPO / "plots" / out_name
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out} with {len(handles)} series")


if __name__ == "__main__":
    for kind in ("bytes", "numpy"):
        make_plot(
            ALL_SERIES,
            kind,
            f"{kind}.png",
            f"Worker RSS — {kind} (all envs except gc-mi-collect)",
        )
        make_plot(
            GC_OFF_SERIES,
            kind,
            f"{kind}_gc_mi_collect_off.png",
            f"Worker RSS — {kind} — gc-mi-collect envs, PYTHON_GC_MI_COLLECT unset",
        )
        make_plot(
            GC_ON_SERIES,
            kind,
            f"{kind}_gc_mi_collect_on.png",
            f"Worker RSS — {kind} — gc-mi-collect envs, PYTHON_GC_MI_COLLECT=1",
        )
