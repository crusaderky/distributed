# HANDOVER — free-threaded CPython large-buffer retention

Session findings, for the next agent. Everything below was measured locally on
`/home/crusaderky/github/distributed` unless marked otherwise.

**No GitHub writes were made.** `CPYTHON_ISSUE.md` is a draft only; it is now linked from
the draft as "Additional resources", and still carries a `TODO` to inline
`demo_minimal.py` before filing.

Two sessions contributed. Sections 3-7 are from the first; the release model in §3.6, the
post-shutdown table in §4.1, and the updates flagged "second session" elsewhere are from
the second. Where the two disagree, the second session's measurements win and the older
claim is corrected in place.

---

## 1. The question

A `dask.distributed` worker on a free-threaded CPython build retains tens of GiB of
RSS after repeatedly producing and dropping a 1 GiB task result. Determine:

1. Is it CPython gh-158972?
2. Why does PR gh-160150 not fix it?
3. Why does numpy behave differently from `str`/`bytes`?
4. What caused the numpy regression between 3.14t and 3.15t?
5. Does the demo script tell the whole story (size thresholds, etc.)?

Follow-ups in the same session: exact retention model (per-thread? per-buffer?),
the effect of `secede()`, whether mimalloc PR gh-159718 fixes it, and whether
retiring worker threads is a viable mitigation.

Second session: why RSS stays flat after the thread pool shuts down (answer: the purge
stage, §3.6), what triggers that purge, and whether churn on the owning threads recovers
`bytes` but not numpy. Also a rewrite of the minimal reproducer into `demo_minimal.py` and
a correctness pass over `CPYTHON_ISSUE.md`.

---

## 2. Environments

Pixi envs in `/home/crusaderky/github/distributed/.pixi/envs/`:

| env | CPython | notes |
|---|---|---|
| `py314` | 3.14.10 (GIL) | |
| `py314t` | 3.14.10t | |
| `py315` | 3.15.2 (GIL) | |
| `py315t` | 3.15.2t | |
| `py316t` | 3.16.0a2+dev | main @ `2123e523e9` |
| `py316t-pr160150` | 3.16.0a2+dev | + mpage's gh-160150 |
| `py316t-pr159718` | 3.16.0a2+dev | + DinoV's gh-159718 (mimalloc v3) |

All have numpy 2.5.5 and the local `distributed` checkout. Machine: 32 CPUs, 60 GiB RAM
(`free -g`), so `nthreads` defaults to `CPU_COUNT` = 32. The `demo.py` plots in
`CPYTHON_ISSUE.md` were produced on a 64 GB host, which is why the memory-limit numbers in
§3.5 and §5 are 60.73 GiB / 44 GB.

Vendored mimalloc: **v2.5.2** (`MI_MALLOC_VERSION 20502`) in every env except
`py316t-pr159718`, which is **v3.7.2** (`30702`).

Committed on branch `py316t`, repo root:

| file | purpose |
|---|---|
| `demo.py` | Dask reproducer behind `bytes.png` / `numpy.png` |
| `demo_minimal.py` | minimal reproducer: `python demo_minimal.py {bytes,numpy} [--churn-threads]` |
| `CPYTHON_ISSUE.md` | draft upstream issue |
| `bytes.png`, `numpy.png` | worker RSS plots from `demo.py` |

`demo_minimal.py` is a `ThreadPoolExecutor(NTHREADS=4)` that runs `ROUNDS=8` rounds of
`SIZE = 256 MiB` buffers allocated on pool threads and freed on main, prints RSS via
`psutil`, then churns small objects for 5 s on main (`churn()`), optionally on the pool
threads too (`--churn-threads`), and once more after the pool shuts down. Set `NTHREADS = 16`
for the scaling table in the issue. 5 s rather than 1 s because the post-close purge is
rate-limited: 1 s is not enough at 16 threads, nor on 3.14.10t at 4 threads (§3.6).

**The first session's probes in `/tmp/leak/` are gone** (tmp cleanup), and so are this
session's `/tmp/*.py` scratch scripts. Their measurements survive only in this file. Rewrite
what you need from `demo_minimal.py`; it covers every question they answered except the
size-threshold sweep (§3.5) and the thread-retirement policies (§7).

---

## 3. Conclusions

### 3.1 It is not gh-158972's bug, and not what gh-160150 fixes

gh-158972 is an umbrella. mpage split it into three sub-issues:

1. Empty pages parked for QSBR are not drained by `gc.collect()` → **gh-160150 fixes this**.
2. mimalloc's delayed purges never fire once the process goes quiet (mimalloc#1422).
3. macOS `_mi_prim_decommit` MADV_DONTNEED is a no-op → mimalloc upgrade.

The demo hits **none of (1)**. Verified that gh-160150 *does* work for (1): a thread that
allocates 3M small lists, frees them, then idles in a `time.sleep()` loop retains 359 MiB on
main and 33 MiB on the PR branch. But it makes no difference to the demo
(39.0 vs 39.0 GiB in a controlled repro; 45.7 vs 45.6 GiB in the user's CSVs).

It is not (2) either, *while the owning threads are alive*: `MIMALLOC_PURGE_DELAY=0` leaves
the demo at 7,958 MiB after round 7. It does matter once they exit (see §3.6).

The actual mechanism is **cross-thread free of a mimalloc "huge" object**, followed by a
purge that never comes. See §3.6 for the two-stage model. `MIMALLOC_SHOW_STATS=1` in the
worker:

```
reserved:  peak 33.1 GiB   total 405.5 GiB   current 1.0 GiB
committed: peak 33.1 GiB   total 405.5 GiB   current 1.0 GiB
   purged: 1.3 GiB          mmaps: 442        arenas: 1
```

In that worker run each 1 GiB block was its own direct `mmap` and almost nothing was purged.
That is **not** what `demo_minimal.py` shows: 8 GiB of 256 MiB buffers came out of 10 arenas
and 14 mmaps, with 9.3 GiB purged cumulatively (§3.6). Do not generalise the worker numbers
to the minimal reproducer.

### 3.2 Why gh-160150 does not help — four independent reasons

1. **Wrong heaps.** It drains `tstate->mimalloc.page_list`, populated only by
   `_PyMem_mi_page_maybe_free` for pages with `page->use_qsbr`. `page_use_qsbr = true` is
   set only for `_Py_MIMALLOC_HEAP_OBJECT/GC/GC_PRE` (`Python/pystate.c:3600-3602`).
   numpy's buffer goes through `PyMem_RawMalloc` → `_PyMem_MiRawMalloc` → `mi_malloc()` on
   the thread's **default** heap, `page_use_qsbr = false`
   (`Objects/mimalloc/init.c:106,160`). Nothing is ever parked.
2. **Wrong object class, even for `bytes`.** A 1 GiB block is a huge page occupying a whole
   segment; it never becomes an "empty page parked for QSBR". A 1 GiB `bytes` allocated and
   freed by the *owning* thread returns to the OS immediately on both main and the PR branch.
3. **The drain is gated on global QSBR quiescence.**
   `_PyMem_mi_collect_tstate_page_list` calls `_Py_qsbr_poll(cur->qsbr, page->qsbr_goal)`
   and `return`s on failure, abandoning the whole list. `_Py_qsbr_poll`
   (`Python/qsbr.c:161`) scans every registered thread. Demonstrated: worker blocked in
   `Event.wait()` → `gc.collect()` frees nothing even on the PR branch; the same worker in a
   `time.sleep()` loop → PR branch frees it.
4. **Only live thread states are visited.** `_PyMem_FreeParkedQSBRPages` iterates
   `_Py_FOR_EACH_TSTATE_BEGIN`; pages parked by an exited thread are orphaned
   (measured: 20 GiB still retained after the pool shut down).

### 3.3 numpy vs `str` — different allocator domain

- `bytes`/`str` → `PyObject_Malloc` → object heaps, **QSBR enabled**.
- numpy data buffer → `numpy/_core/src/multiarray/alloc.c:355`
  `_npy_alloc_cache(size, 1, NBUCKETS, datacache, &PyMem_RawMalloc)` → **`PyMem_RawMalloc`**;
  freed via `PyMem_RawFree` (`alloc.c:423`). numpy registers no CPython allocator domain.
  Its own `datacache` is compiled out on free-threaded builds
  (`USE_ALLOC_CACHE 0` under `Py_GIL_DISABLED`, `alloc.c:37-38`) and only ever cached
  blocks < 1024 bytes.

RAW domain routing:

- **3.14t**: `PYRAW_ALLOC = MALLOC_ALLOC` → glibc. 1 GiB = `mmap`, free = `munmap`.
- **3.15t+**: `PYRAW_ALLOC = MIMALLOC_RAWALLOC` → `mi_malloc()` on the default heap, no QSBR,
  not per-tstate.

Ruled out: numpy's `madvise(MADV_HUGEPAGE)` for buffers ≥ 4 MiB (`alloc.c:107-122`).
`NUMPY_MADVISE_HUGEPAGE=0` gives peak 11.7 GiB vs 11.0 GiB — no effect.

### 3.4 The 3.14t → 3.15t numpy regression

**gh-144914 / PR #144916, "use `mimalloc` for raw allocations on free-threading"** —
commit `836f2c97f99`, Kumar Aditya, 2026-02-18. Adds
`_PyMem_MiRaw{Malloc,Calloc,Realloc,Free}` and flips `PYRAW_ALLOC` to `MIMALLOC_RAWALLOC`
under `Py_GIL_DISABLED`. In `Doc/whatsnew/3.15.rst` under Optimizations.

Verified:

```
836f2c97f99 in v3.14.10: no      836f2c97f99 in v3.15.2: yes
v3.14.10:Objects/obmalloc.c  PYRAW_ALLOC = MALLOC_ALLOC    (all 3 branches)
v3.15.2:Objects/obmalloc.c:433 PYRAW_ALLOC = MIMALLOC_RAWALLOC
```

**Not** a mimalloc version change: `git diff --stat v3.14.10 v3.15.2 -- Objects/mimalloc
Include/internal/mimalloc` is empty, both `MI_MALLOC_VERSION 20502`. numpy is 2.5.5 in both.
Direct measurement of the RAW domain (1 GiB, alloc in thread A / free in thread B):
py314t peak 1067 MiB / final 15 MiB; py315t peak 12171 MiB.

### 3.5 What the demo does not show

**Size threshold.** mimalloc size classes:

| | 3.14.10t / 3.15.2t | 3.16t (gh-113141, `4e0677ac610`) | v3 (gh-159718) |
|---|---|---|---|
| `MI_SEGMENT_SLICE_SHIFT` | 16 | 14 | n/a |
| slice size | 64 KiB | 16 KiB | |
| small obj max | 8 KiB | 2 KiB | |
| medium obj max | 64 KiB | 16 KiB | |
| segment size | 32 MiB | 8 MiB | |
| large obj max (huge above) | **16 MiB** | **4 MiB** | **512 KiB** |

Retention on 3.15.2t, 8 GiB allocated total, 32-thread pool:

| size | 64 KiB | 128 KiB | 256 KiB | 1 MiB | 2 MiB | 3 MiB | 4 MiB | 8 MiB | 16 MiB |
|---|---|---|---|---|---|---|---|---|---|
| retained | 4% | 9% | 11% | 41% | 75% | ~100% | ~100% | 82% | 93% |

A ramp, not a step; saturates around 2–4 MiB. On 3.16t the curve is much flatter below
~16 MiB (0.5 MiB → 1.5%, 8 MiB → 7.5%, 64 MiB → 45%).

**Thread count sets the ceiling.** 1 GiB `bytes`, 96 iterations: pool=8 → 12–14 GiB;
pool=32 → 39–43 GiB. That is the observed ~31–45 GiB plateau.

**`measure="process"` is cluster-wide** (`scheduler.memory.process`), nanny + worker.

**The dips to 0 in the plots are worker restarts**, not recovery: distributed kills the
worker at `distributed.worker.memory.terminate` (0.95 × 60.73 GiB) and the nanny restarts it.

**3.16t is better than 3.15.2t** because of gh-161420 (`b8dd06f1d6e`, "Process mimalloc's
delayed frees on every generic malloc again"), which restores
`_mi_heap_delayed_free_partial(heap)` in `_mi_malloc_generic`
(`Objects/mimalloc/page.c:1071-1080`) — previously only once per 100 generic mallocs.
Backported as `d52dd4ae052` (3.15) and `e03963c944d` (3.14), both **after** v3.15.2 /
v3.14.10.

**GIL builds are flat** because mimalloc is linked but unused for the domains
(`PYRAW_ALLOC`/`PYMEM_ALLOC`/`PYOBJ_ALLOC` fall back to `MALLOC_ALLOC`/`PYMALLOC_ALLOC`).

### 3.6 Two-stage release model (second session)

A block must clear two stages before its RSS goes back to the OS.

1. **Collect.** A cross-thread free parks the block on the owning page's `xthread_free` list
   (v2 `mi_free_block_delayed_mt`, called from `mi_free_block_mt`). Only the owning thread
   collects it: by allocating again, or by exiting.
2. **Purge.** The collected segment returns to an arena, still reserved and committed. The
   purge that decommits it is delayed and only runs from a later allocation, so an idle
   process never performs it (mimalloc#1422).

Stage 2 is why "the pool shut down" does not by itself drop RSS. `MIMALLOC_SHOW_STATS=1` at
the end of `demo_minimal.py bytes` on py315t, after the pool exited and RSS is back to
21 MiB:

```
  reserved:    11.0 GiB    11.0 GiB    11.0 GiB
 committed:    11.0 GiB    11.0 GiB    11.0 GiB
  segments:     3          23           1
   threads:     4           4           0
    arenas:    10
     mmaps:    14
    purged:     9.3 GiB
```

Nothing is live, yet 11 GiB stays reserved and committed.

**What triggers the purge** (all on py315t, `bytes`, 4 threads, 8 GiB allocated, RSS after
the pool shut down):

| action | RSS |
|---|---|
| nothing / `gc.collect()` / 6 s idle | 7,957 MiB |
| one 256 MiB alloc+free on main | 7,989 MiB |
| 1 s of 256 MiB alloc+free churn on main | 4,373 MiB |
| 64 × 4 MiB `bytearray` alloc/free on main (0.01 s) | 8,217 MiB |
| 0.05 s of small-object churn (2,000 bursts) on main | 7,957 MiB |
| 1 s of small-object churn on a fresh thread | 20–276 MiB |
| 1 s of small-object churn on main | 19–20 MiB |

Churn has to be **sustained** (1 s works at 4 threads, 0.05 s does nothing) and **small
objects beat huge ones** — a thread that only allocates huge buffers purges slowly and never
fully. The same 1 s of small-object churn flushes py316t to 20–276 MiB.

**Duration scales with the backlog.** The purge does a bounded amount of work per
allocation, so a bigger backlog needs longer. py315t, 16 threads, `bytes`, RSS after each
second of post-close churn: 20,054 → 15,641 → 4,888 → 23 MiB. numpy: 20,869 → 5,163 →
42 MiB. `demo_minimal.py` therefore churns for 5 s, which reaches baseline (21-43 MiB) on
every build and thread count measured — see the §4.1 table. Earlier numbers of 22,810 MiB
and 14,636 MiB on 3.15.2t at 16 threads, and 535 MiB on 3.14.10t at 4 threads, were
artefacts of a 1 s churn, **not** a residue: there is no 20 GiB leak after the pool closes.
Worker-thread churn is duration-limited the same way — 1 s left 20,766 MiB of `bytes` at 16
threads on py315t, 5 s leaves 27 MiB (28 MiB on py316t) — while numpy stays at 26,725 /
4,161 MiB regardless.

**Env vars** (py315t, `bytes`, RSS after the pool shut down, no churn):

| env var | effect |
|---|---|
| `MIMALLOC_PURGE_DELAY=0` | 8,214 → 4,117 MiB at shutdown; no effect while the pool is alive |
| `MIMALLOC_ARENA_RESERVE=0` | 7,957 → 5,909 MiB at shutdown |
| `MIMALLOC_PURGE_DECOMMITS=0` | none |
| `MIMALLOC_ARENA_EAGER_COMMIT=0` | none |

**Who can collect** (the point of `--churn-threads`):

| churn | `bytes` | numpy |
|---|---|---|
| main thread, pool idle | never | never |
| worker threads, pool idle | full release on 3.14.10t / 3.15.2t / 3.16t / #159718 (given 5 s) | never |
| main thread, pool closed | full release on every build measured (given 5 s) | full release on every build measured (given 5 s) |

Worker churn drains the object heap only. numpy buffers sit on mimalloc's **default** heap
(RAW domain, no per-tstate heap, no QSBR), so nothing a worker does with `bytearray` reaches
them — the raw-heap delayed frees are not per-thread state that CPython can drain.

**Rate matters, not just duration.** The purge is not time-driven: `mi_arenas_try_purge`
with `force=false` is only reached from `_mi_arena_free`, i.e. when arena blocks are
actually released; it returns immediately unless the global expire has passed
(`purge_delay` 10 ms × `arena_purge_mult` 10 = 100 ms by default, from `options.c`); and it
visits at most two arenas per pass. Heartbeat-sized allocation recycles the same pages and
never reaches a purge pass, so waiting does not help. Measured on py315t, 4 threads,
`bytes`, ~8 GiB backlog after the pool closed:

| activity per tick | interval | CPU | result |
|---|---|---|---|
| RSS read only | 0.5 s | 0.05% | nothing in 60 s |
| 10 × 64 B objects | 0.5 s | 0.05% | nothing in 60 s |
| 10 × 64 B objects | 0.1 s | 0.18% | nothing in 60 s |
| paused-worker profile (below) | 0.1 s | 0.43% | nothing in 180 s |
| one 4 MiB block | 0.5 s | 0.46% | nothing in 60 s |
| 100 KiB of small objects | 0.5 s | 0.2–1.1% | flushed at 80 s once; a repeat still held 2,324 MiB after 240 s |
| 100 KiB of small objects | 0.1 s | 3.6% | flushed at 27 s |
| one 256 MiB block | 0.5 s | 16.7% | 7.9 → 2.3 GiB in 60 s |
| busy churn, one core | — | 100% | <1 s at 4 threads, 1.3–3.4 s at 16 |

The paused-worker profile is what a paused distributed worker actually does: a memory-monitor
RSS read every 100 ms (`distributed.worker.memory.monitor-interval`), a 1 s heartbeat (small
dict plus pickle, `heartbeat_interval` default `"1s"` in `worker.py:499`) and a 1 s
`gc.collect()`. It held 7,958 MiB on py315t and 2,069 MiB on py316t for the full 180 s, flat
from the first second. At 16 threads, 100 KiB bursts every 0.5 s (1.06% CPU) still held
790 MiB after 300 s.

**Consequence for the thread-retirement mitigation (§7):** closing the pool threads clears
stage 1 only. A paused worker keeps the whole backlog resident — RSS reads and heartbeats
release none of it, and `distributed.worker.memory.terminate` can still fire. It goes away
when the worker resumes and allocates again, or on restart.

**Which thread has to allocate?** Any of them, once the owning threads have exited.
Ownership stops mattering at that point: arenas are process-wide, and both the purge pass
and abandoned-segment reclaim are driven from whichever thread releases arena blocks.
Measured at 16 threads after the pool closed, adaptive churn (0.1 s slices until RSS is
stable for 3 slices):

| build | kind | churn on main | churn in a freshly spawned thread |
|---|---|---|---|
| py315t | bytes | 3.4 s → 21 MiB | 3.4 s → 22 MiB |
| py315t | numpy | 1.6 s → 41 MiB | 2.1 s → 41 MiB |
| py316t | bytes | 1.2 s → 22 MiB | 1.1 s → 22 MiB |
| py316t | numpy | 0.6 s → 41 MiB | 0.7 s → 42 MiB |

The exception is while the owning threads are still alive: then only they can collect, which
is what `--churn-threads` shows. `demo_minimal.py` keeps its fixed 5 s churn; the adaptive
loop above is only a measurement tool (`/tmp/sparse_churn.py`, `/tmp/which_thread.py`).

---

## 4. Exact retention model

```
retained = Σ over live threads T, over T's mimalloc heaps H,
           of (bytes allocated from (T,H) and freed by another thread,
               minus what T has drained since)
```

A thread has up to five heaps: `_Py_MIMALLOC_HEAP_MEM/OBJECT/GC/GC_PRE` plus the mimalloc
default heap. `bytes` → object heap; numpy on 3.15t+ → default heap. A thread returning
both a 1 GiB `bytes` and a 1 GiB `ndarray` retains 2 GiB.

### 4.1 Live threads, not ever-started

1 GiB each, allocated on a worker thread and freed on main:

| scenario | 3.15.2t | 3.16t |
|---|---|---|
| 24 threads, all stay alive, never allocate again | 23 591 MiB (0.96×) | 23 591 MiB (0.96×) |
| 24 threads, each exits after handing off (serialized) | 1 061 MiB (0.04×) | 2 084 MiB (0.08×) |
| 16 threads alive → then all exit | 16 401 → 8 208 MiB | 16 401 → 8 208 MiB |

Thread exit clears stage 1 (`mi_heap_collect(MI_ABANDON)` → `_mi_heap_delayed_free_all`,
`heap.c:167`) but **not** stage 2: RSS stays put until something purges. The "serialized
exit" row above reclaimed because the following thread's allocations purged. Second-session
numbers from `demo_minimal.py` (bytes / numpy, RSS after round 7 → after pool close →
after pool close + main churn):

| build | threads | kind | round 7 | pool closed | + 5 s churn |
|---|---|---|---|---|---|
| 3.14.10t | 4 | bytes | 7,704 | 7,704 | 23 |
| 3.15.2t | 4 | bytes | 7,959 | 7,958 | 21 |
| 3.15.2t | 4 | numpy | 8,235 | 8,235 | 40 |
| 3.15.2t | 16 | bytes | 32,798 | 32,798 | 23 |
| 3.15.2t | 16 | numpy | 26,361 | 26,361 | 42 |
| 3.16t | 4 | bytes | 2,078 | 2,078 | 22 |
| 3.16t | 16 | numpy | 4,151 | 4,151 | 43 |

So mass exit plus churn always completes; it just needs 2-3 s at 16 threads and more than 1 s
on 3.14.10t even at 4 threads (§3.6). The "+ churn" column is the script's current 5 s.

Retention before the pool closes also varies a lot between runs at 16 threads: py315t
measured 20,055-32,798 MiB after round 7 across runs (one run released ~12 GiB mid-run,
around rounds 4-6). Do not treat a single 16-thread number as exact.

### 4.2 Additive over buffers, not max

One thread, one round, freed on main:

| buffers | retained |
|---|---|
| 1 GiB | 1 057 MiB |
| 1 GiB + 512 MiB | 1 570 MiB |
| 1 GiB + 512 MiB + 256 MiB | 1 826 MiB |
| 2 × 1 GiB | 2 081 MiB |
| 4 × 1 GiB | 4 129 MiB |
| 1 GiB + 1 MiB | 1 059 MiB |
| 1 GiB + 16 MiB | 1 074 MiB |
| 1 GiB + 64 MiB | 1 122 MiB |

Additive across size classes too.

### 4.3 Rounds per thread

One thread, 1 GiB per round:

| rounds | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| 3.15.2t retained | 1 057 | 2 082 | 4 130 | 8 226 | 16 418 (retained/freed **1.00**) |
| 3.16t peak | 1 057 | 2 081 | 2 081 | 2 081 | 2 081 (retained/freed 0.06) |

On 3.15.2t the drain needs allocation activity. 16 rounds with N bursts of small
allocations per round: 0 → 100%, 1 → 100%, 5 → 50%, 20 → 13%.

### 4.4 The "(1 GiB, 0.5 GiB) then (1 GiB, 1 GiB)" question

**3.5 GiB** — 3584–3585 MiB measured, reproducible over 3 runs × {3.15.2t, 3.16t,
3.16t+PR160150} × {bytes, ndarray}. Zero until main drops the references; the sum, not the
max.

Control (main allocates *and* frees all four itself):

| | main allocs+frees | worker allocs, main frees |
|---|---|---|
| `bytes`, 3.15.2t | 3 584 MiB | 3 585 MiB |
| `bytes`, 3.16t | 3 584 MiB | 3 584 MiB |
| `ndarray`, 3.15.2t | 512 MiB | 3 585 MiB |
| `ndarray`, 3.16t | **0 MiB** | 3 584 MiB |

So on the object heap, even a **same-thread** free retains when several huge blocks are live
at once. That corrects an earlier over-generalisation: "same-thread alloc/free never
retains" holds only when at most one huge block is live.

### 4.5 What releases pending memory (v2 builds)

After main drops both tuples (3584 MiB pending), bytes:

| action | 3.15.2t | 3.16t |
|---|---|---|
| idle | 3 584 | 3 585 |
| `gc.collect()` on main | 3 584 | 3 584 |
| `gc.collect()` on the owning thread | 3 584 | 3 584 |
| 200 small-alloc bursts on the owning thread | 3 585 | **513** |
| one more 1 GiB alloc on the owning thread | 4 608 (grows) | 4 609 (grows) |
| owning thread exits | **3 584** | **3 585** |

numpy: `gc.collect()` on the owning thread → 512 (3.16t); one huge alloc on the owning
thread → 0 (3.16t); thread exit → 512.

`MIMALLOC_PURGE_DELAY=0` and PR160150 + `gc.collect()` change nothing.

Second session, from `demo_minimal.py` on 3.15.2t: sustained small-object churn on the
owning thread releases `bytes` completely while the pool is still alive (8,216 → 24 MiB on
3.14.10t, 7,703 → 22 MiB on 3.15.2t, 2,070 → 22 MiB on 3.16t, 1,559 → 23 MiB on #159718),
and releases nothing for numpy. See §3.6.

---

## 5. Why distributed triggers it

`distributed/threadpoolexecutor.py:85-95` — `_adjust_thread_count` **drops the stdlib
idle-semaphore check** and spawns a new thread on every `submit` until `max_workers`:

```python
def _adjust_thread_count(self):
    if len(self._threads) < self._max_workers:
        t = threading.Thread(target=_worker, ...)
        t.daemon = True
        self._threads.add(t)
        t.start()
```

`distributed/worker.py:597` — `nthreads = nthreads or CPU_COUNT` = 32.

Instrumented run on 3.16t, 375 iterations: **32 distinct allocating thread ids**. Each 1 GiB
buffer is allocated on a pool thread and freed on the worker's event-loop thread — a
cross-thread free, every iteration.

Not a Python-level leak: `tracemalloc` in the worker reports **1.04 GiB traced while RSS is
21–25 GiB**.

distributed already notices: `distributed.worker.memory` logs
`Unmanaged memory use is high ... Unmanaged memory: 42.60 GiB -- Worker memory limit: 60.73 GiB`.

`secede()`: `distributed/worker.py:2671` calls `tpe_secede()`, then posts a `SecedeEvent`
that flips the task to `long-running`. `distributed/threadpoolexecutor.py:111` sets
`thread_state.proceed = False`, removes the thread from `executor._threads`, and calls
`_adjust_thread_count()`. `_worker`'s `while thread_state.proceed:` (line 44) then exits, so
**the seceded thread exits when its task finishes**. `get_client()` inside a task calls
`secede()` (`client.py:3552`), as does `WorkerClient` (`worker_client.py:72`).

---

## 6. mimalloc PR gh-159718 (v3 upgrade)

Vendors **mimalloc v3.7.2**. Contains the mimalloc#1422 fix (upstream commit `4068384`,
closed 2026-10-15): `mi_option_arena_purge_immediate_size` (default
`(MI_SIZE_SIZE * MI_LARGE_PAGE_SIZE)/KiB` = 32 MiB) and `mi_arenas_purge()`. CPython also
sets `MI_ARENA_PURGE_ON_FREE 1`.

**numpy: fully fixed.** `_PyMem_InitMimalloc` creates the MEM heap with `mi_heap_new()` (no
QSBR). v3's `_mi_page_to_full` (`alloc/page.c:666-671`) abandons full *and huge* pages
unless the heap is QSBR-protected, so `mi_free_block_mt` sees `is_newly_owned == true` and
collects on the spot (`alloc/free.c:157-166`).

**bytes: mitigated, not fixed.** `_PyMem_InitMimalloc` creates the object heaps with
`mi_heap_new_qsbr()`, and v3 refuses to abandon huge pages there:

```c
if (theap->allow_page_abandon && !(mi_heap_qsbr_is_enabled(theap->heap) && mi_page_queue_is_huge(pq))) {
    // abandon full pages (this is the usual case in order to allow for sharing of memory between theaps)
    _mi_page_abandon(page, pq, false);
}
else if (mi_page_queue_is_huge(pq)) {
    // keep huge pages with their owner for QSBR or when abandonment is disabled;
    // the huge queue is never searched for free blocks and is collected before each huge allocation
    _mi_page_update_stats(page);
}
```

The only drain is `_mi_theap_collect_huge_pages`, called from `mi_huge_page_alloc`
(`alloc-generic.c:254-255`) — i.e. **only on the owning thread's next huge allocation**.
`mi_theap_collect_special_pages` visits at most `MI_FULL_COLLECT_MAX_PAGES = 8` pages per
call and rotates (`page.c:797-825`).

Measured on `py316t-pr159718`:

| probe | bytes | numpy |
|---|---|---|
| 1 thread, 16 rounds of 1 GiB | PEAK 1058, retained/freed 0.06 | 34 MiB, 0.00 |
| 24 live idle threads, 1 buffer each | 24 616 MiB, retained/freed **1.00** | 42 MiB, 0.00 |
| two-task (1.5 GiB then 2 GiB) | 3584 retained; **0 after thread exit** | **0** |
| release: idle / gc / small allocs on owner | 3584 / 3585 / 3585 | — |
| release: **one huge alloc on owner** | **1 MiB** | — |

The "small allocs on owner" row used short bursts and did not release; `demo_minimal.py
--churn-threads` on the same env releases `bytes` from 1,559 MiB to 23 MiB with 5 s of
sustained churn (§3.6). Duration is the difference, not the build.

The demo's plateau is exactly 32 threads × 1 GiB. CSV `py316t-pr159718_bytes` after 100 s:
min 32.11, max 33.11, **span exactly 1.00 GiB**, 125 drops of ~0.97 GiB in 200 s — the
per-thread drain-then-reallocate sawtooth. numpy CSV: mean 0.59 GiB, max 2.12 GiB.

Second session, `demo_minimal.py` on `py316t-pr159718`: `bytes` holds 1,559 MiB at 4
threads and 7,451–7,961 MiB at 16 threads while the pool is idle, drops to 1,047 / 4,121 MiB
when the pool exits, and to 22–27 MiB with churn on main or on the workers. numpy is flat at
42–49 MiB throughout. So on v3 the residue is a *bounded* per-thread parking that either a
huge allocation on the owner, thread exit, or churn clears — not an unbounded leak.

Old vs new after 100 s: bytes 41.64 → 32.59 GiB mean, span 4.06 → 1.00 GiB;
numpy 27.39 → 0.59 GiB.

---

## 7. Mitigations measured

### 7.1 Thread retirement policies (1 GiB, 48 tasks, 32 slots)

| build | kind | pool (today) | rotate pool | **close-after-task** |
|---|---|---|---|---|
| 3.15.2t | bytes | peak 44.3 / final 42.6 GiB | peak 16.4 / final 8.2 | **peak 1.06 / final 1.06** |
| 3.16t | bytes | peak 44.4 / final 28.7 | peak 16.4 / final 8.2 | **peak 1.06 / final 0.03** |
| pr159718 | bytes | peak 32.8 / final 0.04 | peak 8.2 / final 0.04 | **peak 1.06 / final 0.04** |
| 3.15.2t | numpy | peak 33.3 | peak 8.2 | **peak 1.06** |
| 3.16t | numpy | peak 32.8 | peak 8.2 | **peak 1.06** |

**Close-after-task is bounded**: 200 tasks (200 GiB allocated), 32 slots → still
1057–1058 MiB on 3.14t / 3.15.2t / 3.16t; numpy on 3.14t → 33 MiB (zero).

**Cost is nil**: 96 tasks wall time — pool 66.5 s, close-after-task 65.3 s,
close-after-free 71.6 s, rotate 72.0 s.

**Ordering barely matters**: close-after-free is better for numpy on 3.15.2t
(peak 34 MiB vs 1058); close-after-task is better for bytes on 3.16t (final 33 vs 1057).

**Caveat from the second session (§3.6)**: these runs kept allocating, so the purge stage
cleared itself. Retiring threads clears stage 1 only; if the worker then goes quiet, the
last buffers stay resident until some allocation happens. Main-thread churn after retirement
does release them (measured on 3.15.2t and 3.16t at 4 threads, §4.1).

### 7.2 Pool rotation over many generations

- numpy, 3.15.2t, 30 generations (180 GiB): RSS back to 80 MiB after *every* generation;
  peak flat at 6225 MiB.
- bytes, 3.14t, 30 generations: floor flat at 5201 MiB, peak flat at 12371 MiB.
- bytes, 3.15.2t, 45 generations (270 GiB): floor flat at ~5200 MiB, peak flat at 12370 MiB.
- Floor **independent of pool size** (4/8/16/32 all ~5.2 GiB floor, ~12.4 GiB peak) —
  consistent with a fixed number of abandoned segments never reclaimed
  (`abandoned_reclaim_on_free: 0`, `max_segment_reclaim: 10` in both v2 builds).
- **No endless leak component** — everything plateaus.
- Rotation + gh-159718 fully closes bytes: peak 3.2 GiB, floor 82 MiB = baseline.

---

## 8. Things that were ruled out

| candidate | result |
|---|---|
| PR gh-160150 (drain QSBR page_list in GC) | no effect on the demo; works only for small/medium object-heap pages with a quiescent owner |
| `MIMALLOC_PURGE_DELAY=0` | no effect while the owners are alive (7,958 MiB after round 7); halves RSS at pool shutdown without churn (8,214 → 4,117 MiB) |
| `MIMALLOC_ARENA_RESERVE=0` | partial release at pool shutdown (7,957 → 5,909 MiB) |
| `MIMALLOC_PURGE_DECOMMITS=0`, `MIMALLOC_ARENA_EAGER_COMMIT=0` | no effect |
| numpy `madvise(MADV_HUGEPAGE)` (`NUMPY_MADVISE_HUGEPAGE=0`) | no effect (11.7 vs 11.0 GiB) |
| `gc.collect()` from main or from the owner | no effect for huge buffers |
| short churn bursts (0.05 s) on main | no effect; 1 s flushes only at 4 threads on 3.15.2t/3.16t, 5 s flushes everything (§3.6) |
| mimalloc version difference 3.14.10 vs 3.15.2 | none — both v2.5.2, byte-identical tree |
| Python-level reference retention | `tracemalloc` 1.04 GiB vs RSS 21–25 GiB |
| distributed spilling | `worker.data` empty; no spill warnings on 3.16t |

---

## 9. Open questions / possible next steps

1. **Upstream CPython issue.** `CPYTHON_ISSUE.md` is drafted but **not filed**, and still has
   a `TODO` to inline `demo_minimal.py`. Before filing, decide whether to file one issue or
   two (unbounded v2 behaviour vs the v3 QSBR huge-page residue).
2. **v3 QSBR huge-page residue.** Keeping huge pages with the owner under QSBR is a
   deliberate v3 choice ("keep huge pages with their owner for QSBR"). A fix would need
   either abandoning QSBR huge pages once the grace period elapses, or letting the
   *freeing* thread reclaim them. Worth raising with DinoV / daanx.
3. **distributed-side mitigation.** Close-after-task is a ~free change using
   `tpe_secede()` directly (not `distributed.secede()`, which also posts a `SecedeEvent`
   and flips the task to `long-running`). Gate it on the existing
   "Unmanaged memory use is high" signal or on result size. Should be benchmarked on a
   small-task workload before enabling by default. Per §3.6, retirement alone clears only
   stage 1; pair it with something that keeps the allocator purging, or accept the last
   buffer per retired thread until the next allocation.
4. **Partly verified since:** `Objects/obmalloc.c` in 3.14 has `_PyMem_mi_heap_collect_qsbr`,
   which returns early unless `heap->page_use_qsbr` and bails out of the whole list on
   `_Py_qsbr_poll` failure — consistent with §3.2 point 3. Still **not** verified: whether
   v3's `mimalloc_collect_qsbr` → `_mi_theap_qsbr_collect_delayed` (`obmalloc.c:259-268`,
   called at `:1635` and `:1652`) drains QSBR-delayed huge pages faster than v2 did.
5. **Not verified:** macOS behaviour. Everything here is Linux x86-64.
6. **Not measured:** whether a workload that only allocates huge buffers on the owning
   thread ever drains on 3.15.2t with sustained activity. §3.6 shows 1 s of huge-only churn
   on main purges only half; the owner-side equivalent was not run.

---

## 10. Key references

CPython:
- gh-158972 (open) — free-threaded build never returns freed memory to the OS
- gh-160150 (open, mpage) — drain each thread's page list during GC
- gh-159718 (open, DinoV) — upgrade mimalloc to upstream v3
- gh-144914 / PR #144916, commit `836f2c97f99` — mimalloc for RAW on free-threading (3.15 only)
- gh-161420 / PR #161533, commit `b8dd06f1d6e` — delayed frees on every generic malloc
  (main; backports `d52dd4ae052` / `e03963c944d` post-date v3.15.2 / v3.14.10)
- gh-113141, commit `4e0677ac610` — `MI_SEGMENT_SLICE_SHIFT` 14 (v3.16.0a2 only)

mimalloc:
- #1422 (closed by `4068384`) — freed arena memory stays resident in an idle process
- vendored v2 at `Objects/mimalloc/`, v3 under `Objects/mimalloc/{alloc,arena,heap,prim,util}/`

Verified in the second session by reading `python/cpython` branches 3.14 and 3.15:
- `Objects/obmalloc.c` 3.15: `#if defined(Py_GIL_DISABLED)` → `PYRAW_ALLOC MIMALLOC_RAWALLOC`,
  `_PyMem_MiRawMalloc`/`_PyMem_MiRawFree` are plain `mi_malloc`/`mi_free` (default heap).
  3.14: same branch has `PYRAW_ALLOC MALLOC_ALLOC`.
- `Objects/obmalloc.c` 3.14: `_PyMem_mi_heap_collect_qsbr` — gated on `heap->page_use_qsbr`,
  returns on `_Py_qsbr_poll` failure.
- `Python/pystate.c` 3.15: `page_use_qsbr = true` for `_Py_MIMALLOC_HEAP_OBJECT/GC/GC_PRE`
  only; `_PyMem_MiMalloc` uses `_Py_MIMALLOC_HEAP_MEM`, `_PyObject_MiMalloc` uses
  `current_object_heap`.
- `Objects/mimalloc/free.c` 3.15: `mi_free_block_mt` ends in `mi_free_block_delayed_mt`,
  which pushes onto `page->xthread_free` / the heap delayed-free list "later collected by
  the owning thread". Both names exist in v2.5.2; do not present them as v2-vs-v3.

numpy 2.5.5:
- `numpy/_core/src/multiarray/alloc.c:33-62` — `USE_ALLOC_CACHE 0` under `Py_GIL_DISABLED`
- `alloc.c:107-122` — `indicate_hugepages` / `madvise(MADV_HUGEPAGE)`, threshold 4 MiB
- `alloc.c:355` / `alloc.c:423` — `PyMem_RawMalloc` / `PyMem_RawFree`

distributed (local checkout):
- `distributed/threadpoolexecutor.py:85-95,111` — `_adjust_thread_count`, `secede`
- `distributed/worker.py:597,2647` — `nthreads`, `secede()`
- `distributed/client.py:3552`, `distributed/worker_client.py:72` — implicit `secede()`
