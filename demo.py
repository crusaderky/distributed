import argparse
import csv
import time

import numpy as np

import distributed
from distributed.diagnostics import MemorySampler


def f(use_case):
    if use_case == "bytes":
        return "x" * 2**30
    assert use_case == "numpy"
    return np.arange(2**27, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("use_case", choices=["bytes", "numpy"])
    parser.add_argument("--duration", type=float, default=300)
    parser.add_argument("--output")
    args = parser.parse_args()

    ms = MemorySampler()
    with (
        distributed.Client(n_workers=1) as c,
        ms.sample("bloat", measure="process", interval=0.2),
    ):
        t_stop = time.perf_counter() + args.duration
        while time.perf_counter() < t_stop:
            x = c.submit(f, args.use_case, pure=False)
            distributed.wait(x)
            del x

    samples = ms.samples["bloat"]
    if args.output:
        t0 = samples[0][0]
        with open(args.output, "w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["t", "rss"])
            writer.writerows((round(t - t0, 3), rss) for t, rss in samples)


if __name__ == "__main__":
    main()
