# Free-threading: large buffers allocated on one thread and freed on another are never released

## AI disclosure

I used AI to draft this issue and later heavily revised and reworked it by hand. I scrubbed away AI stylomes as much as possible but I'd like to apologise in advance if I missed any.

## Summary

On the free-threaded build (3.14.11t, 3.15.3t and git tip), a huge buffer allocated on one thread and freed on another can be retained indefinitely. It only goes back to the OS after the allocating thread exits or allocates again, and even then only once mimalloc gets round to purging it. Neither happens on a thread that either sits idle (e.g. due to a long-lived thread pool) or a thread that only ever allocates huge buffers, which is a common case in numpy-heavy workloads. The parked memory is not handed out again to later large allocations, on that thread or on any other.

Retention is bounded to roughly one to two buffers per live thread. This however is enough to escalate to tens of GiBs on thread pools with a large number of threads that generate very large objects, e.g. in the use case of Dask (read below).

`MIMALLOC_PURGE_DELAY=0`, `NUMPY_MADVISE_HUGEPAGE=0`, `gc.collect()` and `mi_collect()` make no difference while the allocating thread is alive. #159718, which pulls in microsoft/mimalloc#1422, fixes NumPy buffers, but not `bytes`/`str` buffers.

What constitutes a "huge" buffer changes over versions:

| Python version | mimalloc huge threshold |
| --- | --- |
| 3.14.11t | 16 MiB |
| 3.15.3t | 16 MiB |
| 3.16t main | 4 MiB |
| #159718 | 512 KiB |

## Context

[Dask](http://dask.org/), both with its threaded and its distributed scheduler, works as follows:

1. It keeps a ThreadPoolExecutor (slightly bespoke variant) with 1 thread per core alive indefinitely
2. The main thread submits tasks to the thread pool
3. A thread from the pool executes the task; the task typically allocates and returns a large NumPy or PyArrow object (but it can be anything, i.e. bytes); ~128 MiB is a typical, optimal chunk size
4. The main thread holds a reference of the return value for some time, in order to feed it to dependent tasks and/or to send it over the network
5. As soon as the return value is no longer needed, the main thread dereferences it
6. There are several mechanisms to relieve memory pressure. Beyond specific RSS memory thresholds, a worker's main thread will:
   - spill managed data, i.e. the tasks' return values, to disk (at application level; not OS swap/mmap) and then dereference it
   - start aggressively calling `gc.collect()`
   - stop accepting new tasks and wait for spill and/or for already running tasks to return and release their stack

On Dask, a free-threaded worker with a high threads count can potentially retain tens of gigabytes of data and reach its memory limit. When this happens, the worker is paused until memory pressure eases up, and the main thread starts calling `gc.collect()` at regular intervals while the worker goes idle. If ending all current tasks, spilling to disk all managed data, and calling `gc.collect` is still not enough, the worker will remain in paused state indefinitely. When all workers are paused indefinitely, the computation hangs (there is no failover system from a memory leak).

## Versions tested

Linux x86-64, 32 CPUs, 64 GiB RAM, numpy 2.5.5.

| CPython | vendored mimalloc | env vars | result |
| --- | --- | --- | --- |
| 3.14.11 | n/a | n/a | no leak |
| 3.15.3 | n/a | n/a | no leak |
| 3.14.11t | v2.5.2 | n/a | bounded leak in `bytes` (1-2 buffers per live thread); no numpy leak |
| 3.15.3t | v2.5.2 | n/a | bounded leak in both `bytes` and numpy (regression caused by #144916) |
| 3.16t main | v2.5.2 | n/a | same as 3.15.3t |
| 3.16t + #160150 | v2.5.2 | n/a | same as 3.15.3t |
| 3.16t + #159718 | v3.7.2 | n/a | NumPy leak fixed; same as 3.15.3t for `bytes` |
| 3.14.11t + [`gc-mi-collect`](https://gist.github.com/nascheme/f5b9875e57ab5102176031d3d09e9a07) | v2.5.2 | none | no change from 3.14.11t |
| 3.15.3t + [`gc-mi-collect`](https://gist.github.com/nascheme/f5b9875e57ab5102176031d3d09e9a07) | v2.5.2 | none | no change from 3.15.3t |
| 3.16t + [`gc-mi-collect`](https://gist.github.com/nascheme/f5b9875e57ab5102176031d3d09e9a07) | v2.5.2 | none | no change from 3.16t main |
| 3.14.11t + [`gc-mi-collect`](https://gist.github.com/nascheme/f5b9875e57ab5102176031d3d09e9a07) | v2.5.2 | PYTHON_GC_MI_COLLECT=1 | `gc.collect()` on main thread collects `bytes` from idle threads; numpy unaffected |
| 3.15.3t + [`gc-mi-collect`](https://gist.github.com/nascheme/f5b9875e57ab5102176031d3d09e9a07) | v2.5.2 | PYTHON_GC_MI_COLLECT=1 | `gc.collect()` on main thread collects `bytes` from idle threads; fails to collect numpy buffers |
| 3.16t + [`gc-mi-collect`](https://gist.github.com/nascheme/f5b9875e57ab5102176031d3d09e9a07) | v2.5.2 | PYTHON_GC_MI_COLLECT=1 | `gc.collect()` on main thread collects `bytes` from idle threads; fails to collect numpy buffers |

## Minimal reproducer

**Note:** hosts without enough RAM available to fit the whole leak will swap out and produce incorrect RSS readings.

https://github.com/crusaderky/distributed/blob/py316t/cpython-158972/demo_minimal.py

```python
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
            # allocate on pool threads
            results = list(ex.map(make, [args.kind] * NTHREADS))
            # free on the main thread
            del results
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
```

### Run the reproducer with Pixi

I've set up pixi environments to build all the interpreters listed above:

1. check out https://github.com/crusaderky/distributed/blob/py316t
2. `pixi r -e <env> python cpython-158972/demo_minimal.py <bytes|numpy>` where `<env>` is one of
   - `py314`
   - `py315`
   - `py314t`
   - `py315t`
   - `py316t`
   - `py316t-pr160150`
   - `py316t-pr159718`
   - `py314t-gc-mi-collect`
   - `py315t-gc-mi-collect`
   - `py316t-gc-mi-collect`

I've saved the raw outputs from my Linux box at https://github.com/crusaderky/distributed/blob/py316t/cpython-158972/logs/minimal.

## Dask reproducer

https://github.com/crusaderky/distributed/blob/py316t/cpython-158972/demo.py

```bash
pixi r -e <env> python cpython-158972/demo.py <bytes|numpy> --interactive
pixi r -e <env> python cpython-158972/demo.py <bytes|numpy> --output rss.csv
```

The default uses 32 threads and a memory limit of 16 GiB RSS, which is not enough to show the leak plateau in 3.16t. Reduce the number of threads or increase memory limit to display it. At 80% of the memory limit, or 12.8 GiB RSS (Dask's `pause` threshold), the worker stops receiving more work and starts invoking `gc.collect()` every few seconds.

![bytes](plots/bytes.png) TODO

Same, but the task allocates and returns a 1 GiB `numpy.ndarray` object instead:

![numpy](plots/numpy.png) TODO

`gc-mi-collect` environments, bytes vs. numpy, no environment variables vs. `PYTHON_GC_MI_COLLECT=1`:

![bytes gc-mi-collect flag off](plots/bytes_gc_mi_collect_off.png) TODO
![bytes gc-mi-collect flag on](plots/bytes_gc_mi_collect_on.png) TODO
![numpy gc-mi-collect flag off](plots/numpy_gc_mi_collect_off.png) TODO
![numpy gc-mi-collect flag on](plots/numpy_gc_mi_collect_on.png) TODO

## Workaround

Dask should loudly warn if the user runs free-threading on <3.14.11 or >=3.15.0,<3.15.3, as before #161420 memory retention was unbounded and very quickly sent all workers into paused state.

After #161420, a user should allocate a very generous heap of "waste" memory so that mimalloc can cap out its bounded retention. This is under the understanding that you never have more than a couple of buffers retained at once. However, this can be problematic as it is not uncommon for the less experienced Dask users to transitorily create singular huge buffers.

## Root cause

The owning thread has to collect the block. Freeing a block from a different thread pushes it onto the owning page's `xthread_free` list (v2 `mi_free_block_delayed_mt`, called from `mi_free_block_mt`; v3 collects inside `mi_free_block_mt`). The page stays reserved and committed until the owning thread allocates again or exits.

This is not the QSBR page list that #160150 drains, and it is not the delayed purge from microsoft/mimalloc#1422: a parked block never reaches the purge stage in the first place, which is why `MIMALLOC_PURGE_DELAY=0` changes nothing while the owner is alive.

A huge block (see thresholds above) owns a whole segment, and the huge queue is never searched for free blocks, so a parked block is not reused by the next large allocation.

Since #161420 (backport appears in 3.14.11t and 3.15.3t), RSS levels off at roughly one to two buffers per live thread instead of growing indefinitely.

Retention adds up over buffers and over threads: a thread that returns (1 GiB, 0.5 GiB) and then (1 GiB, 1 GiB) holds on to 3.5 GiB, not 1 GiB.

## Why numpy differs from `bytes`

Different allocator domain and therefore different mimalloc heap:

- `bytes`/`str` → `PyObject_Malloc` → per-thread object heaps (`_Py_MIMALLOC_HEAP_OBJECT/GC/GC_PRE`), which are QSBR-protected.
- `numpy.ndarray` buffer → `PyMem_RawMalloc` / `PyMem_RawFree` (`numpy/_core/src/multiarray/alloc.c`); numpy registers no CPython allocator domain and its own cache is compiled out on free-threaded builds. On 3.15t+, since #144916, the RAW domain is mimalloc's **default** heap: not per-thread state and not QSBR-protected. That is why churn on the owning thread drains `bytes` but not numpy.

On 3.14t the RAW domain is still libc `malloc`, so a large numpy buffer is `mmap`ed and `munmap`ed on free. #144916 moved it to mimalloc in 3.15 and was never backported. The vendored mimalloc tree is identical in 3.14.11 and 3.15.3 (both v2.5.2).

## What does help

- #161420, included in 3.14.11 and 3.15.3, calls `_mi_heap_delayed_free_partial()` on every generic malloc instead of every 100th. That is what bounds retention to one to two buffers per live thread; it does not remove the retention itself. On 3.14.10 and 3.15.2, buffers were retained indefinitely, until after the thread was closed.
- #159718 for non-QSBR heaps: `_mi_page_to_full` abandons full and huge pages unless the heap is QSBR-protected, so a cross-thread free collects immediately. numpy doesn't leak anymore; `bytes` still parks on the QSBR heaps.
- [`nascheme/gc-mi-collect-3.15`](https://gist.github.com/nascheme/f5b9875e57ab5102176031d3d09e9a07) does two things: every collection drains the QSBR page list of every live thread, not just the collecting one. Additionally, only when `PYTHON_GC_MI_COLLECT=1` is set, an explicit `gc.collect()` collects every thread's mimalloc heaps, merges their cross-thread frees and force-purges the freed segments. It cherry-picks cleanly onto main and onto the 3.14 branch, but not on top of #159718.

## Additional resources

Full handover documents for AI agents (_wall of slop - not fit for human consumption_):

https://github.com/crusaderky/distributed/blob/py316t/cpython-158972/HANDOVER.md

## Related

- #160150 — drain each thread's page list during GC
- #159718 — upgrade mimalloc to upstream v3
- #144914 / PR #144916 — use mimalloc for raw allocations on free-threading
- #161420 / PR #161533 — process mimalloc's delayed frees on every generic malloc
- #113141 — tune `MI_SEGMENT_SLICE_SHIFT` to 14
- microsoft/mimalloc#1422 — freed arena memory stays resident in an idle process
- [`nascheme/gc-mi-collect-3.15`](https://gist.github.com/nascheme/f5b9875e57ab5102176031d3d09e9a07)
