"""Isolated probe: cross-thread free of 1 GiB buffers on a live thread pool,
with and without an explicit gc.collect().

Usage: python probe_gc.py {bytes,numpy} [--gc] [--threads N]
"""

import argparse
import gc
import time
from concurrent.futures import ThreadPoolExecutor

import psutil

SIZE = 1 << 30


def rss(label):
    print(f"rss={psutil.Process().memory_info().rss >> 20:6d} MiB  {label}", flush=True)


def make(kind):
    if kind == "bytes":
        return b"x" * SIZE
    import numpy as np

    return np.arange(SIZE // 8, dtype=np.int64)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["bytes", "numpy"])
    p.add_argument("--gc", action="store_true")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--rounds", type=int, default=2)
    args = p.parse_args()

    with ThreadPoolExecutor(args.threads) as ex:
        rss("before start")
        for r in range(args.rounds):
            results = list(ex.map(make, [args.kind] * args.threads))
            rss(f"round {r}: {args.threads} buffers live")
            del results  # freed on main, allocated on pool threads
            rss(f"round {r}: freed on main, pool idle")
            if args.gc:
                t0 = time.perf_counter()
                gc.collect()
                print(f"    gc.collect() took {time.perf_counter() - t0:.3f}s", flush=True)
                rss(f"round {r}: after gc.collect() on main")
    rss("pool closed")


if __name__ == "__main__":
    main()
