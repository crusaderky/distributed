# Free-threading: large buffers allocated on one thread and freed on another are never released

## AI disclosure

I used AI to draft this issue and later heavily revised and reworked it by hand. I scrubbed away AI stylomes as much as possible but I'd like to apologise in advance if I missed any.

## Summary

On the free-threaded build (3.14t, 3.15t and git tip), a huge buffer allocated on one thread and freed on another is retained indefinitely. It only goes back to the OS after the allocating thread exits or allocates again, and even then only once mimalloc gets round to purging it. Neither happens on a thread that sits idle, and on 3.14t/3.15t neither happens on a thread that only ever allocates huge buffers, which is the normal case in numpy workloads. The parked memory is not handed out again to later large allocations, on that thread or on any other.

`MIMALLOC_PURGE_DELAY=0`, `NUMPY_MADVISE_HUGEPAGE=0`, `gc.collect()` and `mi_collect()` make no difference while the allocating thread is alive. #159718, which pulls in microsoft/mimalloc#1422, fixes part of it.

What constitutes a "huge" buffer changes over versions:

| Python version | mimalloc huge threshold |
| --- | --- |
| 3.14.10 | 16 MiB |
| 3.15.2 | 16 MiB |
| 3.16 (2123e523e997f9bfe927b8be730bc8202a8d5cb9) | 4 MiB |
| #159718 | 512 KiB |

## Context

[Dask](http://dask.org/), both with its threaded and its distributed scheduler, works as follows:

1. It keeps a ThreadPoolExecutor (slightly bespoke variant) with 1 thread per core alive indefinitely
2. The main thread submits tasks to the thread pool
3. A thread from the pool executes the task; the task typically allocates and returns a large NumPy or PyArrow object (but it can be anything, i.e.bytes); ~128 MiB is a typical, optimal chunk size
4. The main thread holds a reference of the return value for some time, in order to feed it to dependent tasks and/or to send it over the network
5. As soon as the return value is no longer needed, the main thread dereferences it
6. There are a several mechanisms to relieve memory pressure. Beyond specific RSS memory thresholds, a worker's main thread will:
   - spill managed data, i.e. the tasks' return values, to disk (at application level; not OS swap/mmap) and then dereference it
   - start aggressively calling `gc.collect()`
   - stop accepting new tasks and wait for spill and/or for already running tasks to return and release their stack

On Dask, a free-threaded worker leaks tens of gigabytes of data and very quickly reaches its memory limit. The scheduler eventually restarts it. Before restart it will try moving away the data to other workers, which however will be in the same situation.

## Versions tested

Linux x86-64, 32 CPUs, 64 GiB RAM, numpy 2.5.5.

| CPython | vendored mimalloc | result |
|---|---|---|
| 3.14.10 | n/a | no leak |
| 3.15.2 | n/a | no leak |
| 3.14.10t | v2.5.2 | `bytes` unbounded; no numpy leak |
| 3.15.2t | v2.5.2 | `bytes` and numpy both unbounded (regression caused by #144916) |
| 3.16 main (2123e523e997f9bfe927b8be730bc8202a8d5cb9) | v2.5.2 | bounded, 1~2 buffers per live thread |
| 3.16 main (2123e523e997f9bfe927b8be730bc8202a8d5cb9) + #160150 | v2.5.2 | no change from main |
| 3.16 main (2123e523e997f9bfe927b8be730bc8202a8d5cb9) + #159718 | v3.7.2 | numpy fixed; `bytes` ~2 buffers per live thread |

## Dask reproducer

https://github.com/crusaderky/distributed/tree/py316t
```bash
pixi r -e <environment> python demo.py -o rss.csv
```
where `<environment>` is one of `py314`, `py315`, `py314t`, `py315t`, `py316t`, `py316t-pr160150`, `py316t-pr159718`.

RSS memory on a single worker with a 32 threads ThreadPoolExecutor, running one task at a time on a thread (picked in round-robin) which allocates and returns a single 1GiB `str` object. The main thread receives the return value and shortly afterwards dereferences it before moving on to the next task.

Ran on a 64GB Linux host. 44GB is where the scheduler pauses the worker and starts calling `gc.collect()` aggressively. The drops to zero are where the scheduler kills and restarts the worker. The line for 3.14 (with GIL) perfectly overlaps that of 3.15.

![bytes](bytes.png)

Same, but the task allocates and returns a 1GiB `numpy.ndarray` object instead:

![numpy](numpy.png)

## Minimal reproducer

**TODO** copy-paste demo_minimal.py here when opening the issue

### Measured output

The script allocates 8192 MiB in total (`ROUNDS * NTHREADS * SIZE`). The last column comes from a separate run with `--churn-threads`, where the worker threads churn small python objects, allocating and releasing them quickly in the thread itself. Note that this is NOT something you can rely upon on Dask; it's very common to have a task perform simple NumPy operations where the only memory allocations are NumPy buffers worth tens of MiB each.

| CPython | mode | round 7 | pool idle, after churn on main thread only | pool closed plus churn on main thread | pool idle, after churn on worker threads |
|---|---|---|---|---|---|
| 3.14.10 (GIL) | bytes | 18 MiB | 18 MiB | 18 MiB | 18 MiB |
| 3.14.10 (GIL) | numpy | 32 MiB | 32 MiB | 33 MiB | 33 MiB |
| 3.15.2 (GIL) | bytes | 18 MiB | 18 MiB | 18 MiB | 18 MiB |
| 3.15.2 (GIL) | numpy | 33 MiB | 33 MiB | 33 MiB | 33 MiB |
| 3.14.10t | bytes | **7,704 MiB** | **7,704 MiB** | 23 MiB | 24 MiB |
| 3.14.10t | numpy | 43 MiB | 43 MiB | 41 MiB | 43 MiB |
| 3.15.2t | bytes | **7,959 MiB** | **7,958 MiB** | 21 MiB | 22 MiB |
| 3.15.2t | numpy | **8,235 MiB** | **8,235 MiB** | 40 MiB | **7,978 MiB** |
| 3.16t | bytes | **2,078 MiB** | **2,078 MiB** | 22 MiB | 22 MiB |
| 3.16t | numpy | **1,074 MiB** | **1,074 MiB** | 41 MiB | **1,074 MiB** |
| 3.16t + #160150 | bytes | **2,334 MiB** | **2,078 MiB** | 22 MiB | 22 MiB |
| 3.16t + #160150 | numpy | **1,074 MiB** | **1,074 MiB** | 41 MiB | **1,074 MiB** |
| 3.16t + #159718 | bytes | **1,559 MiB** | **1,558 MiB** | 22 MiB | 23 MiB |
| 3.16t + #159718 | numpy | 42 MiB | 42 MiB | 42 MiB | 42 MiB |

Churn on the worker threads drains the object heap, so `bytes` goes back to baseline while the pool is still alive. numpy does not move: its buffers live on mimalloc's default heap (RAW domain), which the workers' `bytearray` churn never touches. Once the pool is closed, churn on the main thread gets everything back on all interpreter builds.

On 3.16t the residue scales with the thread count. Same script with `NTHREADS = 16` (32768 MiB allocated):

| CPython | mode | round 7 | pool idle, after churn on main thread only | pool closed plus churn on main thread | pool idle, after churn on worker threads |
|---|---|---|---|---|---|
| 3.15.2t | bytes | **32,798 MiB** | **32,797 MiB** | 23 MiB | 27 MiB |
| 3.15.2t | numpy | **26,361 MiB** | **26,361 MiB** | 42 MiB | **26,725 MiB** |
| 3.16t | bytes | **8,219 MiB** | **8,219 MiB** | 23 MiB | 28 MiB |
| 3.16t | numpy | **4,151 MiB** | **4,151 MiB** | 43 MiB | **4,161 MiB** |
| 3.16t + #160150 | bytes | **8,219 MiB** | **8,219 MiB** | 24 MiB | 27 MiB |
| 3.16t + #160150 | numpy | **4,150 MiB** | **4,150 MiB** | 43 MiB | **4,161 MiB** |
| 3.16t + #159718 | bytes | **7,707 MiB** | **7,707 MiB** | 26 MiB | 27 MiB |
| 3.16t + #159718 | numpy | 48 MiB | 47 MiB | 46 MiB | 49 MiB |

At 16 threads the drain takes 2~3s - hence 5s of churn in the script. Retention also varies between runs by more than one buffer per thread: 3.15.2t at 16 threads measured 20,055 between 32,798 MiB after round 7 on different runs.

## Workaround

I'm implementing a Dask policy, active on free-threaded interpreters only. When the worker experiences memory congestion, it will kill all idle threads of the thread pool and mark active ones so that they are killed as soon as their current task ends. Later tasks will start brand new threads.

Additionally, when the worker hits the paused state (RSS pressure is so high that no new tasks can be started), run a churn loop intermittently on a special thread, which will trigger a purge of any memory left over from closed worker threads. This is necessary because a completely idle worker may retain the allocated memory indefinitely, even after all worker threads have been closed, and thus never get out of the paused state.

## Root cause

Two things have to happen before the memory goes back to the OS.

First, the owning thread has to collect the block. Freeing a block from a different thread pushes it onto the owning page's `xthread_free` list (v2 `mi_free_block_delayed_mt`, called from `mi_free_block_mt`; v3 collects inside `mi_free_block_mt`). The page stays reserved and committed until the owning thread allocates again or exits.

Second, mimalloc has to purge it. Once collected, the segment goes back to an arena, still reserved and committed. The purge is delayed and only runs from a later allocation, so a process that has gone quiet never does it (microsoft/mimalloc#1422).

A huge block (see thresholds above) owns a whole segment, and the huge queue is never searched for free blocks, so a parked block is not reused by the next large allocation. On 3.14.10t and 3.15.2t RSS therefore grows by one buffer per thread every round. On 3.16t it levels off at one to two buffers per thread, thanks to #161420.

Retention adds up over buffers and over threads: a thread that returns (1 GiB, 0.5 GiB) and then (1 GiB, 1 GiB) holds on to 3.5 GiB, not 1 GiB.

## Why numpy differs from `bytes`

Different allocator domain and therefore different mimalloc heap:

- `bytes`/`str` → `PyObject_Malloc` → per-thread object heaps (`_Py_MIMALLOC_HEAP_OBJECT/GC/GC_PRE`), which are QSBR-protected.
- `numpy.ndarray` buffer → `PyMem_RawMalloc` / `PyMem_RawFree` (`numpy/_core/src/multiarray/alloc.c`); numpy registers no CPython allocator domain and its own cache is compiled out on free-threaded builds. On 3.15t+, since #144916, the RAW domain is mimalloc's **default** heap: not per-thread state and not QSBR-protected. That is why churn on the owning thread drains `bytes` but not numpy.

On 3.14t the RAW domain is still libc `malloc`, so a large numpy buffer is `mmap`ed and `munmap`ed on free. #144916 moved it to mimalloc in 3.15 and was never backported. The vendored mimalloc tree is identical in 3.14.10 and 3.15.2 (both v2.5.2).

## What does help

- #161420 (on main; backported after 3.14.10/3.15.2) calls `_mi_heap_delayed_free_partial()` on every generic malloc instead of every 100th. That is why 3.16t levels off where 3.15.2t keeps growing.
- #159718 for non-QSBR heaps: `_mi_page_to_full` abandons full and huge pages unless the heap is QSBR-protected, so a cross-thread free collects immediately. numpy doesn't leak anymore; `bytes` still parks on the QSBR heaps.

## Additional resources

Full handover documents for AI agents (_wall of slop - not fit for human consumption_):

https://github.com/crusaderky/distributed/blob/py316t/HANDOVER.md

## Related

- #158972 — free-threaded build never returns freed memory to the OS (umbrella)
- #160150 — drain each thread's page list during GC
- #159718 — upgrade mimalloc to upstream v3
- #144914 / PR #144916 — use mimalloc for raw allocations on free-threading
- #161420 / PR #161533 — process mimalloc's delayed frees on every generic malloc
- #113141 — tune `MI_SEGMENT_SLICE_SHIFT` to 14
- microsoft/mimalloc#1422 — freed arena memory stays resident in an idle process
