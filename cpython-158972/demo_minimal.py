import argparse
import gc
import time
from concurrent.futures import ThreadPoolExecutor

import psutil

SIZE = 256 << 20  # 256 MiB per buffer
NTHREADS = 4  # long-lived allocating threads
ROUNDS = 8  # each thread allocates once per round


def print_rss(label):
    rss = psutil.Process().memory_info().rss
    print(f"rss={rss >> 20:4d} MiB  {label}", flush=True)


def make(kind):
    if kind == "bytes":
        return b"x" * SIZE
    import numpy as np

    return np.arange(SIZE // 8, dtype=np.int64)


def churn(seconds):
    """mimalloc only purges freed arena segments from its own allocation paths, and
    only once they have expired; an idle process keeps them forever. Sustained small
    allocations are enough to trigger the purge.
    """
    deadline = time.perf_counter() + seconds
    while time.perf_counter() < deadline:
        junk = [bytearray(1024) for _ in range(100)]
        del junk


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["bytes", "numpy"])
    parser.add_argument("--churn-threads", action="store_true", default=False)
    args = parser.parse_args()

    with ThreadPoolExecutor(NTHREADS) as ex:
        print_rss("Before start")
        for r in range(ROUNDS):
            results = list(
                ex.map(make, [args.kind] * NTHREADS)
            )  # allocated on pool threads
            del results  # freed on the main thread
            print_rss(f"round {r}")

        churn(5)
        print_rss("After churn on main")
        gc.collect()
        print_rss("After gc.collect() on main")
        if args.churn_threads:
            for _ in ex.map(churn, [5] * NTHREADS):
                pass
            print_rss("After churn on threads")

    print_rss("After threads are closed")
    churn(5)
    print_rss("After threads are closed + churn on main")
