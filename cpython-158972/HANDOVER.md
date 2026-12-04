# HANDOVER — free-threaded CPython large-buffer retention

Session findings, for the next agent. Everything below was measured locally on
`/home/crusaderky/github/distributed` unless marked otherwise.

**SIXTH SESSION (2026-12-17): read §17 before using any release-build number below.**
The `py314`, `py315`, `py314t` and `py315t` pixi environments now resolve to CPython
3.14.11, 3.15.3, 3.14.11t and 3.15.3t, which contain the gh-161420 backports
(`e03963c944d` and `d52dd4ae052`). Their logs, CSVs, minimal-reproducer output and plots
were regenerated in §17; the previous copies were taken on 3.14.10 / 3.15.2 releases
without gh-161420 and have been discarded. Every other environment used for the experiment
was verified to already contain gh-161420. §17 has the commit audit, the old-vs-new
comparison, and the impact: large in `demo_minimal.py`, negligible in the 16 GiB `demo.py`.

**FIFTH SESSION (2026-12-15): read §16 before any demo.py number below.** Commit
`85c1f1c7` fixed a Dask `ThrottledGC` bug: it compared `thread_time()` (CPU time), so once
a worker paused the clock barely advanced and `gc.collect()` was effectively never called
again. That invalidates every `demo.py` measurement taken before it (including all of
§14.2, §14.5-§14.6 and §15). `demo.py` now uses a 16 GiB worker memory limit and
`demo_minimal.py` now calls `gc.collect()` on main. §16 has the rerun matrix, the six
requested plots, and the revised conclusions; it supersedes the demo results in §§11-15.
The allocator mechanism in §§3-10 and the source reading in §11.2/§12.1 still stand.

**No GitHub posts were made.** `CPYTHON_ISSUE.md` is a draft only, and it will not be
filed as a new issue: it is a **partial duplicate of gh-158972**, so it has been trimmed to
the parts that issue does not already cover and is meant to be posted as a comment there
(§3.7). The `demo_minimal.py` source is now inlined in it, and it still links HANDOVER.md
under "Additional resources". The only GitHub writes in the fourth session were **branch
pushes to the `crusaderky/cpython` fork**, which pixi needs in order to build the
interpreters (§11).

Six sessions contributed. Sections 3-7 are from the first; the release model in §3.6, the
post-shutdown table in §4.1, and the updates flagged "second session" elsewhere are from
the second; §3.7, the upstream status updates and the v3 re-check in §6 are from the third;
§11-§15 are from the fourth, which measures nascheme's experimental `gc-mi-collect` branch
and the 16 GiB-limit demo; §16 is from the fifth, which reruns the demo and minimal
reproducer after the `ThrottledGC` fix; §17 is from the sixth, which audits gh-161420 in
all releases/branches and reruns the `py314t`/`py315t` data on 3.14.11t/3.15.3t. Where
sessions disagree, the later session's measurements win and the older claim is corrected
in place.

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

Third session: whether gh-158972 is a duplicate of `CPYTHON_ISSUE.md` (it is a partial one,
§3.7), which parts of the draft to drop so that it can be posted as a comment there, the
current status of gh-161420 / #161533, and a re-check of the mimalloc v3 PR against an
upstream report that contradicts §6.

---

## 2. Environments

Pixi envs in `/home/crusaderky/github/distributed/.pixi/envs/`:

| env | CPython | notes |
|---|---|---|
| `py314` | 3.14.11 (GIL) | includes gh-161420 (`e03963c944d`); GIL builds don't use mimalloc domains; data regenerated in §17 |
| `py314t` | 3.14.11t | includes gh-161420 (`e03963c944d`); data regenerated in §17 |
| `py315` | 3.15.3 (GIL) | includes gh-161420 (`d52dd4ae052`); GIL builds don't use mimalloc domains; data regenerated in §17 |
| `py315t` | 3.15.3t | includes gh-161420 (`d52dd4ae052`); data regenerated in §17 |
| `py316t` | 3.16.0a2+dev | main @ `f030532b0e`, contains gh-161420 (`b8dd06f1d6e`; earlier sessions saw `2123e523e9`) |
| `py316t-pr160150` | 3.16.0a2+dev | + mpage's gh-160150 (`gh-160150-pixi-abi` @ `d588f1172a`); contains gh-161420 via its base |
| `py316t-pr159718` | 3.16.0a2+dev | + DinoV's gh-159718 (mimalloc v3) @ `42c16b7c0a`; descends from main with gh-161420, though v3 replaces the v2 allocator tree (§17) |
| `py315t-gc-mi-collect` | 3.15.3+dev | 3.15 branch + nascheme's gc-mi-collect (`gc-mi-collect-3.15-pixi-abi` @ `776e80633b5`); contains gh-161420 (`d52dd4ae052`); gated part needs `PYTHON_GC_MI_COLLECT=1` |
| `py315t-base` | 3.15.3+dev | 3.15 branch head **without** gc-mi-collect (`gc-mi-collect-3.15-base-pixi-abi` @ `f37531a162`) — the control for §11; contains gh-161420 |
| `py316t-gc-mi-collect` | 3.16.0a2+dev | main `f030532b0e` + cherry-picked gc-mi-collect (`gc-mi-collect-main-pixi-abi` @ `47a7b5dba89`); contains gh-161420 |
| `py314t-gc-mi-collect` | 3.14.11+ | 3.14 branch + cherry-picked gc-mi-collect (`gc-mi-collect-3.14-pixi-abi` @ `a5b88b27881`); contains gh-161420 (`e03963c944d`) |
| `py314t-base` | 3.14.11+ | 3.14 branch head **without** gc-mi-collect (`gc-mi-collect-3.14-base-pixi-abi` @ `f7a64e897ae`) — the control for §12; contains gh-161420 |

All have numpy 2.5.5 and the local `distributed` checkout. **`.pixi/envs/` had been wiped
before the fourth session**, so every env there was rebuilt from scratch; the CSVs of the
earlier sessions survived and are still the numbers quoted in §3-§7. Machine: 32 CPUs, 60 GiB RAM
(`free -g`), so `nthreads` defaults to `CPU_COUNT` = 32. The `demo.py` plots in
`CPYTHON_ISSUE.md` were produced on a 64 GB host, which is why the memory-limit numbers in
§3.5 and §5 are 60.73 GiB / 44 GB.

Vendored mimalloc: **v2.5.2** (`MI_MALLOC_VERSION 20502`) in every env except
`py316t-pr159718`, which is **v3.7.2** (`30702`).

Committed on branch `py316t`, under `cpython-158972/`:

| file | purpose |
|---|---|
| `demo.py` | Dask reproducer behind `plots/bytes.png` / `plots/numpy.png` |
| `demo_minimal.py` | minimal reproducer: `python demo_minimal.py {bytes,numpy} [--churn-threads]` |
| `CPYTHON_ISSUE.md` | draft upstream issue |
| `plot_demo.py` | regenerates the six plots under `plots/` from `logs/demo/*.csv` |
| `logs/demo/`, `logs/minimal/` | per-env CSV/log output referenced in §§11-17 |
| `plots/bytes.png`, `plots/numpy.png` | worker RSS plots from `demo.py` |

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

gh-158972 is an umbrella. mpage listed three distinct sub-problems in a comment — they are
not separate issues:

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
Backported as `d52dd4ae052` (3.15, #161537) and `e03963c944d` (3.14, #161538), all three
merged 2026-11-07 and therefore **after** v3.15.2 / v3.14.10. gh-161420 is closed.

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

### 3.7 Relation to the upstream issues (third session)

**gh-158972 is a partial duplicate of `CPYTHON_ISSUE.md`.** It is open, titled "Free-threaded
build never returns freed memory to the OS on macOS, even with gc.collect() and
MIMALLOC_PURGE_DELAY=0", last activity 2026-12-07.

Overlapping:

- The draft's stage 2 (purge) **is** mpage's item 2: mimalloc's delayed purge never fires
  once the process goes quiet, microsoft/mimalloc#1422.
- The headline "the free-threaded build never returns freed memory to the OS", and the
  `gc.collect()` / `MIMALLOC_PURGE_DELAY=0` framing, are 158972's title and body.

Not overlapping:

- 158972's reproducer is 4M **small** lists on the **main** thread, and its author states
  that it makes no difference whether the allocation and the free happen on the main thread,
  on a worker that exits, or on a worker that stays alive, and that retention is bounded.
  Both are contradicted here: the cross-thread free of a huge block is the whole bug, and
  on 3.14.10t / 3.15.2t it is unbounded.
- mpage's item 1 (QSBR-parked empty pages → gh-160150) does not apply, see §3.2.
- A parked huge block is never handed back out, because the huge queue is never searched
  for free blocks — neither in 158972 nor in gh-161420.
- numpy's RAW domain on mimalloc's default heap since #144916 — not in 158972.
- The v3 / #159718 QSBR huge-page residue — not in 158972.
- Everything here is Linux x86-64; 158972 is macOS arm64.

Deleted from `CPYTHON_ISSUE.md` so that the rest can be posted as a comment under 158972:

1. Summary: the clause ", and even then only once mimalloc gets round to purging it".
2. Root cause: the whole second paragraph (stage 2 / purge, microsoft/mimalloc#1422),
   replaced by one sentence saying that a parked block never reaches the purge stage and
   pointing at item 2 of the parent issue.
3. Workaround: the second paragraph (churn loop on a special thread to force a purge of
   what closed worker threads left behind) — it only works around item 2.
4. Related: the self-link to #158972.

Kept: everything about cross-thread parking of huge blocks, huge-page non-reuse, numpy vs
`bytes`, the version and size tables, both reproducers, and the Dask thread-retirement
workaround. The draft still needs `demo_minimal.py` inlined before it is posted.

**gh-161420 is a second, separate overlap** and is now closed. It already covers the
unbounded 3.14.10t / 3.15.2t retention of large blocks freed by another thread, with the
model threads × 100 × block size, because `_mi_malloc_generic` drained the delayed-free list
only every 100 calls. Fixed by #161533 (`b8dd06f1d6e`, main) and backported by #161537
(`d52dd4ae052`, 3.15) and #161538 (`e03963c944d`, 3.14), all merged 2026-11-07 — after
v3.14.10 and v3.15.2, which is why the releases measured here still show it. 161420 says
explicitly that #158972 is a different problem and that #160150 does not change it. What
the draft adds beyond 161420: huge-page non-reuse (§4.5 — even on 3.16t, one more 1 GiB
allocation on the owner grows the backlog instead of draining it), the numpy RAW domain,
and the v3 QSBR residue.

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

Third session, read from branch `gh-159718-pixi-abi` @ `42c16b7c0a` and confirmed against
PR head `1feac35d` (2026-12-08):

- `Include/internal/pycore_mimalloc.h` defines `MI_DEFAULT_PAGE_FULL_RETAIN -1` **only** in
  the `#else` branch of `#ifdef Py_GIL_DISABLED` ("Keep full pages in their owning thread's
  allocation statistics"). Free-threaded builds keep mimalloc's default of 2, so
  `theap->allow_page_abandon = (mi_option_get(mi_option_page_full_retain) >= 0)` is true
  (`Objects/mimalloc/heap/theap.c:246`) and `_mi_page_to_full` abandons full and huge pages
  except on QSBR heaps (`Objects/mimalloc/alloc/page.c:660-681`). This resolves maikschulze's
  report on #159718 that the v3 PR makes gh-161420's symptom worse (10.7–17.2 GB "as
  configured"): that holds for a GIL build with `PYTHONMALLOC=mimalloc`, not for the
  free-threaded build. Re-ran `demo_minimal.py numpy` on `py316t-pr159718` today: 42 MiB
  flat at round 7, after churn on main, and after the pool closes. §6 stands.
- `set_mimalloc_defaults()` (`Objects/obmalloc.c:107-113`) sets `purge_delay` 10,
  `arena_purge_mult` **1** and `arena_purge_min_size` 64 KiB. v2's `options.c` has
  `arena_purge_mult` 10, so the 100 ms purge expiry quoted in §3.6 is v2-only; on v3 it is
  10 ms with a 64 KiB minimum range.
- `mimalloc_collect_qsbr` (`Objects/obmalloc.c:259-268`) polls QSBR and calls
  `_mi_theap_qsbr_collect_delayed` on the OBJECT/GC/GC_PRE heaps. It runs from
  `_PyMem_ProcessDelayed` (`:1635`) and `_PyMem_ProcessDelayedNoDealloc` (`:1652`), i.e. off
  the eval-breaker delayed-work path — **not** from `gc.collect()` — and it never touches the
  MEM heap or the default (RAW) heap. That answers the open question in §9.4.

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

1. **Upstream CPython issue — decided, still not posted.** `CPYTHON_ISSUE.md` is a partial
   duplicate of gh-158972 and has been trimmed to the non-overlapping parts so that it can
   be posted as a comment there (§3.7); no new issue will be filed. Its `demo_minimal.py`
   source is now inlined; §16 refreshed its measurements. The unbounded v2 behaviour needs no issue of its
   own: gh-161420 already covers it and is fixed by #161533.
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
4. **Answered since:** `Objects/obmalloc.c` in 3.14 has `_PyMem_mi_heap_collect_qsbr`,
   which returns early unless `heap->page_use_qsbr` and bails out of the whole list on
   `_Py_qsbr_poll` failure — consistent with §3.2 point 3. The v3 equivalent
   (`mimalloc_collect_qsbr` → `_mi_theap_qsbr_collect_delayed`, `obmalloc.c:259-268`) is
   driven by `_PyMem_ProcessDelayed` / `_PyMem_ProcessDelayedNoDealloc`, not by
   `gc.collect()`, and skips the MEM and default heaps — see §6.
5. **Not verified:** macOS behaviour. Everything here is Linux x86-64.
6. **Not measured:** whether a workload that only allocates huge buffers on the owning
   thread ever drains on 3.15.2t with sustained activity. §3.6 shows 1 s of huge-only churn
   on main purges only half; the owner-side equivalent was not run.

---

## 10. Key references

CPython:
- gh-158972 (open, last activity 2026-12-07) — free-threaded build never returns freed
  memory to the OS on macOS, even with gc.collect() and MIMALLOC_PURGE_DELAY=0. Partial
  duplicate of `CPYTHON_ISSUE.md`, see §3.7; mpage's comment of 2026-10-21 lists the three
  sub-problems.
- gh-160150 (open, mpage) — drain each thread's page list during GC
- gh-159718 (open, DinoV, head `1feac35d` 2026-12-08) — upgrade mimalloc to upstream v3
- gh-159111 (closed) — mimalloc 2.1.2 → 2.5.2, the upgrade gh-161420 bisected to
- gh-144914 / PR #144916, commit `836f2c97f99` — mimalloc for RAW on free-threading (3.15 only)
- gh-161420 (closed 2026-11-07) / PR #161533, commit `b8dd06f1d6e` — delayed frees on every
  generic malloc again; backports #161537 (`d52dd4ae052`, 3.15) and #161538 (`e03963c944d`,
  3.14), all merged 2026-11-07, i.e. after v3.15.2 / v3.14.10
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

---

## 11. Fourth session: nascheme's `gc-mi-collect` branch on 3.15

### 11.1 What was built

Source: https://gist.github.com/nascheme/f5b9875e57ab5102176031d3d09e9a07 — points at
`nascheme/cpython` branch `gc-mi-collect-3.15`, one commit `4bb714587c2` (2026-12-09),
"gh-158972: Experimental all-threads mimalloc collect in gc.collect()", which includes
gh-160150. The gist's own reproducer is
https://gist.github.com/nascheme/4d58a73e3cc20c8a2923cbb6d6ebdc36 and its "with fix" column
is that branch **with `PYTHON_GC_MI_COLLECT=1`**.

| cpython branch | head | content |
|---|---|---|
| `gc-mi-collect-3.15-pixi-abi` | `776e80633b5` | `4bb714587c2` + `Tools/pixi-packages/recipe.yaml` python_abi run-dep (+10 lines) |
| `gc-mi-collect-3.15-base-pixi-abi` | `f37531a162` | `4bb714587c2~1` = `0d55dc52656` (v3.15.3-11) + the same recipe hunk — the control |

Both are pushed to `origin` (crusaderky/cpython). Net diff of the first against nascheme's
branch is the recipe hunk only (`git diff --stat gc-mi-collect-3.15 gc-mi-collect-3.15-pixi-abi`
→ `Tools/pixi-packages/recipe.yaml | 10 ++++++++++`); **no CPython C source was touched**.
Two commits were needed because the imported `variants.yaml` carried `version: ["3.16"]`
and had to be put back to `["3.15"]`.

Pixi envs (both reuse the `optional-316t` PyPI feature): `py315t-gc-mi-collect` and
`py315t-base`, interpreters `3.15.3+dev free-threading build`, numpy 2.5.5, psutil 7.2.2.
The first attempt pointed straight at `nascheme/cpython` and failed at the solve step —
its `Tools/pixi-packages` only declares `python_abi` in `run_exports`, so pixi treated the
interpreter as GIL-enabled — which is exactly why the fork branch exists.

New CSVs (uncommitted, repo root): `py315t-gc-mi-collect_{bytes,numpy}.csv` (flag on),
`py315t-gc-mi-collect-off_{bytes,numpy}.csv` (flag off), `py315t-base_{bytes,numpy}.csv`.
`bytes.png` / `numpy.png` were regenerated from all CSVs with `plot_demo.py` (repo root, uncommitted; run it with the system `python3`, which has matplotlib).

### 11.2 What the commit actually does

Two independent pieces:

**Ungated** (always on, every collection, including automatic gen0/1/2):
`_PyMem_FreeParkedQSBRPages(interp)` added to `gc_collect_internal`
(`Python/gc_free_threading.c:2109`). It walks **every live tstate** and drains that
thread's QSBR page list through the new
`_PyMem_mi_collect_tstate_page_list(cur, target)` (`Objects/obmalloc.c`), where `cur` is
the caller (QSBR goals are global, so the caller can poll for any thread) and `target` is
the owner. `_PyMem_mi_heap_collect_qsbr()` was refactored to call the same helper with
`(tstate, tstate)`. `gc_collect_internal` already stops the world on entry
(`gc_free_threading.c:2077`), so the "target must be suspended" requirement holds.

**Gated** (`PYTHON_GC_MI_COLLECT=1`, `=2` also prints `mi_collect_us <stop> <collect>
<start> <total>` to stderr; `_Py_GC_REASON_MANUAL` only, i.e. an explicit `gc.collect()`
or `PyGC_Collect()`): a second stop-the-world in `gc_collect_main` around
`_PyMem_mi_CollectAllThreads(interp)`, which

1. calls the new `_mi_heap_collect_foreign(heap, true)` on all
   `_Py_MIMALLOC_HEAP_COUNT` per-tstate heaps (delayed-free merge, retired pages, page
   collect) — `Objects/mimalloc/heap.c`;
2. `_Py_qsbr_advance(&interp->qsbr)` + `_Py_qsbr_quiescent_state(cur->qsbr)` so the goals
   of the pages emptied in step 1 become reachable while everybody is offline;
3. drains each tstate's page list again and force-purges their segments
   (`_mi_heap_purge_segments` → `_mi_segment_collect(segment, true)`);
4. `_mi_heap_collect_purge(&cur->mimalloc.heaps[_Py_MIMALLOC_HEAP_MEM], true)`
   (`_mi_abandoned_collect` + `_mi_arenas_collect(true)`).

### 11.3 Dask demo (`demo.py`, 300 s, 1 worker, 32 threads, 1 GiB per task)

> **Superseded by §14.2.** The numbers below were taken under host memory pressure
> and are void; the guarded re-measurement shows no difference between any build.

Worker RSS in GiB (min / mean / max):

| env | bytes | numpy |
|---|---|---|
| `py315t` (3.15.2 release) | 0.00 / 37.72 / **41.65** | 0.08 / 40.29 / **41.33** |
| `py315t-base` (3.15 head, no commit) | 0.08 / 6.91 / **9.00** | 0.08 / 3.87 / **4.44** |
| `py315t-gc-mi-collect`, flag off | 0.08 / 1.70 / **2.63** | 0.08 / 1.15 / **1.22** |
| `py315t-gc-mi-collect`, flag on | 0.08 / 1.69 / **2.77** | 0.08 / 1.12 / **1.85** |

Read this carefully, it corrects two natural assumptions:

- **`PYTHON_GC_MI_COLLECT` is irrelevant for the Dask demo.** Flag on and off are within
  noise. A distributed worker only calls `gc.collect()` through `ThrottledGC`
  (`distributed/worker_memory.py:210,324`) — above the 80 % pause threshold, or while
  spilling — so the gated path essentially never runs in this workload.
- **Most of the win over the 3.15.2 release is not this commit.** The 3.15 branch head
  alone takes 41.65 → 9.00 GiB (bytes) and 41.33 → 4.44 GiB (numpy), thanks to the
  allocator backports merged after v3.15.2: `d52dd4ae052` (gh-161420), `04cfecc06b4`
  (gh-158529), `923cdee8d0f` (gh-160267), `a0a5af4b925` (gh-160697), `b61e53854c3`
  (gh-161751), `fc41efc57fd` (gh-162484), `1f92619ff3f` (gh-162764).
- **The commit itself still buys a further ~3×** (9.00 → 2.63 GiB bytes, 4.44 → 1.22 GiB
  numpy), and that comes entirely from the *ungated* all-threads QSBR drain.
- numpy improves in the demo even though the drain only touches QSBR object heaps and
  numpy's buffers live on mimalloc's default heap. The mechanism is not established; in
  the isolated probe (§11.4) numpy does not move at all.

### 11.4 Isolated probe (`probe_gc.py`, repo root, uncommitted)

> **Superseded by §14.3.** Same conclusion, re-measured under guard.

8 long-lived pool threads, 1 GiB per thread per round, 2 rounds, buffers freed on main,
explicit `gc.collect()` on main while the pool stays alive and idle. RSS after the last
round's free + collect:

| env | flag | bytes | numpy |
|---|---|---|---|
| `py315t-base` | off | 7,988 MiB | 8,234 MiB |
| `py315t-base` | on | 8,777 MiB (flag is a no-op without the commit) | 8,234 MiB |
| `py315t-gc-mi-collect` | off | 8,215 MiB | 8,232 MiB |
| `py315t-gc-mi-collect` | **on** | **22 MiB**, pause 0.855 s | 8,232 MiB |

After the pool closes: bytes 6,963–7,191 MiB on base and 6,167 MiB on the branch with the
flag off, **22 MiB** with the flag on; numpy 25–42 MiB in every combination.

So the gated all-threads collect does exactly what the gist claims, for the object heap:
memory parked on **idle** threads is fully released by one explicit `gc.collect()`, which
otherwise needs the owning thread to allocate again or exit. It does nothing for numpy:
`mi_malloc()` (RAW domain, `Objects/obmalloc.c:409-412`) uses mimalloc's own thread-local
default heap, and `_PyMem_mi_CollectAllThreads` only walks `ts->mimalloc.heaps[]`
(`Python/pystate.c:3437-3490` binds those, never the default heap).

### 11.5 `demo_minimal.py` on the branch

> **Superseded by §14.4**, which adds the release and branch-head controls.

No difference between flag on and off, because the script never calls `gc.collect()`.
bytes: 1,702–2,065 MiB after round 7, 1,205–1,903 MiB after churn on main, 21–23 MiB after
the pool closes plus churn. numpy: flat 1,064–1,125 MiB for the whole run, 39–41 MiB after
pool close plus churn. Those are 3.15-head numbers (one round of backlog, §3.5/§4.3), not
the 7,959 / 8,235 MiB of the 3.15.2 release — another reminder that "3.15t" in the older
tables means v3.15.2t.

### 11.6 Review of the upstream commit

No outright bug found; these are the points worth raising upstream:

1. **RAW domain is not covered** (§11.4). If the goal is gh-158972's "memory freed on
   behalf of idle threads", numpy-style `PyMem_RawMalloc` buffers — the common case in
   Dask — are still parked forever.
2. **Pause cost.** 0.855 s for one `gc.collect()` with 8 idle threads holding 8 GiB. The
   second stop-the-world is on top of the one `gc_collect_internal` already did. Not
   measured at 32 threads, and not measured for a heap that is mostly live.
3. **Deadlock risk.** The collector takes mimalloc locks while every other thread is
   parked. Free-threading parks threads at eval-breaker safe points and through detach;
   a thread detached while inside mimalloc (a C extension that allocates and then blocks)
   would hold a mimalloc lock. Not reproduced, but it is the obvious failure mode of
   "collect another thread's heap with the world stopped".
4. **`_Py_qsbr_poll` still aborts the whole list** on failure (`obmalloc.c`, unchanged from
   gh-160150, §3.2 point 3): one unreachable goal abandons the rest of that thread's list.
5. **The ungated drain runs on every collection, gen0 included**, and walks all tstates
   each time. Overhead not measured.
6. `getenv("PYTHON_GC_MI_COLLECT")` per manual collection: negligible, but it is read on
   every `gc.collect()`.

### 11.7 Consequences

> **Superseded by §14.5.** The demo conclusion in this section was wrong.

- The honest statement for upstream: **against the 3.15.2 release the demo improves
  41.65 → ~2.7 GiB, but only the last factor (~3×) is this commit; against the 3.15 branch
  head the commit improves 9.00 → 2.63 GiB (bytes) and 4.44 → 1.22 GiB (numpy), and the
  `PYTHON_GC_MI_COLLECT` switch changes nothing in the demo.** Its unique contribution is
  the explicit-`gc.collect()` path for object-heap memory parked on idle threads
  (8.2 GiB → 22 MiB), which no other build measured here can do.
- For distributed: a worker that calls `gc.collect()` under memory pressure would release
  object-heap memory parked on idle pool threads — but only with the env var set, at
  ~0.9 s per call, and not for numpy buffers.
- §9.1 stays valid: nothing here changes the plan to post a comment on gh-158972 rather
  than a new issue.

---

## 12. Fourth session, part 2: the same commit on 3.16t and 3.14t

### 12.1 What was built

| variant | cpython branch (pushed to `origin`) | head | pixi env |
|---|---|---|---|
| A — stock 3.16t + commit | `gc-mi-collect-main-pixi-abi` | `47a7b5dba89` | `py316t-gc-mi-collect` |
| B — 3.16t + #159718 + commit | — | **aborted** | — |
| C — 3.14t + commit | `gc-mi-collect-3.14-pixi-abi` | `a5b88b27881` | `py314t-gc-mi-collect` |
| C control — 3.14 branch head | `gc-mi-collect-3.14-base-pixi-abi` | `f7a64e897ae` | `py314t-base` |

A is `pixi-python-abi-run-dep` (`f030532b0e9`) + one cherry-pick of `4bb714587c2` that
applied without conflicts; C is `upstream/3.14` (`b1426228071`) + the same cherry-pick
(`edfd4a9b7a4`) + `Tools/pixi-packages` imported from `pixi-python-abi-run-dep` with
`version: ["3.14"]` (`a5b88b2788`). Verified by diffing each picked commit against
`4bb714587c2`: identical content, only hunk offsets differ. **No CPython C source was
modified beyond the cherry-pick, and no branch carries anything else.**

**Variant B was aborted, correctly.** `git cherry-pick 4bb714587c2` onto
`gh-159718-pixi-abi` conflicts three ways: `Objects/mimalloc/heap.c` is modify/delete
(the v3 tree has `Objects/mimalloc/{alloc,arena,heap,prim,util}/` and no v2 `heap.c`),
plus content conflicts in `Include/internal/mimalloc/mimalloc/internal.h` and
`Objects/obmalloc.c`. Independently confirmed: the v3 tree has none of
`_mi_heap_delayed_free_partial`, `mi_heap_visit_pages`, `mi_heap_page_collect`,
`_mi_abandoned_collect`, `page_use_qsbr`, no per-tstate `page_list` / `qsbr_node` /
`qsbr_goal`; its tstate heaps are `mi_theap_t *` with `qsbr_delayed` and
`_mi_theap_qsbr_collect_delayed()`. Porting would mean writing new allocator primitives,
not resolving conflicts. The aborted attempt left no commit and no remote branch; the
stray local branch was deleted.

### 12.2 Dask demo, peak worker RSS (GiB)

> **Superseded by §14.2.**

| build | `bytes` | numpy |
|---|---|---|
| 3.14.10t (release, conda-forge) | 41.74 | 2.09 |
| 3.14 branch head, no commit (`py314t-base`) | 9.50 | 2.13 |
| 3.14t + commit, flag off / on | 3.09 / 2.91 | 1.30 / 1.30 |
| 3.15.2t (release) | 41.65 | 41.33 |
| 3.15 branch head, no commit (`py315t-base`) | 9.00 | 4.44 |
| 3.15t + commit, flag off / on | 2.63 / 2.77 | 1.22 / 1.85 |
| 3.16t @ `2123e523e9` (old CSV) | 42.55 | 32.11 |
| 3.16t @ `f030532b0e` (rebuilt this session) | **10.08** | **5.53** |
| 3.16t + commit, flag off / on | 4.75 / 5.69 | 3.18 / 2.50 |

Means over the 300 s run: 3.14 base 8.13 / 0.60 vs commit 2.67 / 0.60; 3.15 base
6.91 / 3.87 vs commit 1.70 / 1.15; 3.16 base 8.74 / 5.40 vs commit 4.68 / 2.21.

**Superseded — see §14.2.** The `3.16t @ f030532b0e (this session)` row below was measured
under host memory pressure and reads far too low; guarded reruns of the same env peak at
40-45 GiB, matching the old `py316t_*.csv` row. The two commits differ only by the
`Tools/pixi-packages` recipe one-liner, so both rows describe the same interpreter.

Every variant repeats the §11.3 pattern: `PYTHON_GC_MI_COLLECT` on or off changes nothing
measurable in the demo (the worker only calls `gc.collect()` under memory pressure), and
the commit's ungated all-threads QSBR drain is worth roughly a factor of three on top of
the branch head (9.5 → 3.1, 9.0 → 2.7, 10.1 → 5.7 GiB for `bytes`).

### 12.3 Idle-pool probe, `bytes` (8 pool threads, 1 GiB each, freed on main, pool alive)

> **Superseded by §14.3.**

RSS after the explicit `gc.collect()` on main, and how long that collect took:

| build | flag off | flag on |
|---|---|---|
| 3.14 branch head | 8,078–8,874 MiB | (no such code path) |
| 3.14t + commit | 8,217 MiB | **24 MiB**, 0.86 s |
| 3.15 branch head | 7,988 MiB | (no such code path) |
| 3.15t + commit | 8,215 MiB | **22 MiB**, 0.86 s |
| 3.16t @ `f030532b0e` | 8,219–9,580 MiB | (no such code path) |
| 3.16t + commit | 8,052–8,215 MiB | **22 MiB**, 1.16 s |

numpy in the same probe: 8,233–8,240 MiB on 3.16t and 3.15t in **all** combinations
(invariant: the all-threads collect never visits mimalloc's default heap), and 38–52 MiB
on 3.14t in all combinations (there the RAW domain is still glibc, so nothing is parked).
Closing the pool releases everything everywhere.

### 12.4 Review of the subagent's work

- cpython: A = one cherry-pick commit; C = that cherry-pick plus the permitted
  `Tools/pixi-packages` import with the version string fixed to 3.14; B = nothing. All
  three verified by diff, see §12.1. `Tools/pixi-packages` on C is byte-identical to
  `pixi-python-abi-run-dep` except `version: ["3.14"]`.
- Remote: five new branches on `origin` (`gc-mi-collect-{main,3.14,3.14-base,3.15,3.15-base}-pixi-abi`),
  all new, none force-pushed, none deleted.
- distributed: only `pixi.toml` (five features and five environments), `pixi.lock`, eight
  new CSVs (four per variant: bytes/numpy × flag on/off) and the two PNGs. Nothing
  staged, nothing committed, no library source touched. With my own controls and
  re-checks the working tree now holds 18 untracked CSVs, plus uncommitted copies of
  `plot_demo.py` and `probe_gc.py`.
- No GitHub issue, PR, comment or release was created by anyone in this session
  (`gh pr list --author crusaderky` shows nothing newer than 2026-12-10).

### 12.5 What the three variants show

> **Superseded by §14.5.**

- The commit ports unchanged to 3.16t (main) and 3.14t and behaves identically there:
  full release of object-heap memory parked on idle threads on an explicit
  `gc.collect()`, at a cost of 0.86 s (3.14t/3.15t) to 1.16 s (3.16t) for 8 idle threads
  holding 8 GiB, and a ~3× lower plateau in the Dask demo from its ungated half.
- It does **not** port to mimalloc v3 (#159718) without new allocator work, and on v3 the
  numpy half of the problem is already fixed by `_mi_page_to_full` (§6), so the
  combination would only ever address the `bytes` residue.
- numpy is unaffected everywhere the RAW domain is mimalloc (3.15t, 3.16t) — the same
  conclusion as §11.4, now confirmed on three branches.
- Caveat: three of the variant-A/C demo runs logged a nanny worker restart
  (`Restarting worker (status=Status.running)`) even though RSS peaked at 3–6 GiB, far
  below the 60 GiB limit. Cause not established; those CSVs therefore mix two worker
  processes. It does not change the plateaus, but it is unexplained.

---

## 13. Fourth session, part 3: today's measurements were corrupted by host memory pressure

**Read this before trusting any number in §11.3-§11.5 or §12.2-§12.3.**

### 13.1 The check that exposed it

`2123e523e9` and `f030532b0e9` differ by exactly one commit — the `Tools/pixi-packages`
recipe one-liner (`python_abi` in the python output's `run` deps). The interpreter built
from either is the same, so the old `py316t_*.csv` (42.55 / 32.11 GiB) and the recheck
taken earlier today (10.08 / 5.53 GiB) could not both be right.

Re-measured on a quiet host, with a guard recording every python process's `VmRSS` and
`VmSwap` once per second (`measure_guard.py`, repo root):

| run | bytes max | numpy max | worker `VmSwap` |
|---|---|---|---|
| `py316t` stock @ `f030532b0e`, guarded | **45.31 GiB** | 28.68 GiB | 0 MiB throughout |
| `py316t` stock, old CSV (`2123e523e9`) | 42.55 GiB | 32.11 GiB | — |
| `py316t` stock, recheck taken earlier today | 10.08 GiB | 5.53 GiB | — |
| `py315t` release 3.15.2t, guarded | **45.19 GiB** | 27.75 GiB | 0 MiB throughout |

**The old CSVs are sound; the recheck taken earlier today was the bad one**, and so, by
extension, is every other RSS number measured today.

### 13.2 Mechanism

The host has 60.5 GiB of RAM and a single `demo.py` run peaks at ~45 GiB, so there is only
~15 GiB of headroom. During the session other processes were holding memory at the same
time — `free -g` showed 54-56 GiB used and 13-18 GiB of swap in use while demos that peak
at 3 GiB were running, and stray nanny/worker processes from earlier runs were not always
cleaned up. Once the kernel pushes a process's anonymous pages into swap, `psutil`'s RSS
understates what the process holds: a worker holding 45 GiB can report 10 GiB. `MemAvailable`
is not a usable guard here either — it reported 49 GiB while `AnonPages` was 50.7 GiB and
`MemFree` 1.6 GiB. The only trustworthy signals are the per-process `VmRSS` **and**
`VmSwap`.

Two consequences:

- Absolute RSS plateaus measured today are too low, and the gap between the branch-head
  controls and the gc-mi-collect variants may be smaller than §11.3/§12.2 claim.
- The idle-pool probe result (§11.4, §12.3) is probably still valid in its *contrast*: in
  the same session and the same process shape, flag off held 8.2 GiB while flag on dropped
  to 22 MiB, and the `gc.collect()` duration differed by two orders of magnitude
  (0.86-1.16 s vs 0.003-0.011 s), which is a CPU-side effect that swapping cannot fake.

### 13.3 What is being done about it

Every measurement taken today is being re-run under guard, with these rules: no two
measurements concurrently, no leftover demo/nanny/worker processes, other-process RSS
below 4 GiB before each run, and every run validated afterwards by requiring the measured
process's `VmSwap` to stay under 256 MiB (otherwise the run is redone). `measure_guard.py`
in the repo root is the tool; the guard CSVs of the two clean reruns above are
`/tmp/guard_py31{6,5}t_{bytes,numpy}.csv`, and the rerun CSVs are
`py316t-f030532b0e_{bytes,numpy}.csv` and `py315t-rerun_{bytes,numpy}.csv`.

The redo is complete: **§14** has the guarded numbers and the revised conclusions, and
§11.3-§11.5, §11.7, §12.2-§12.3 and §12.5 are marked superseded there. What survives from
the source reading: the commit's ungated all-threads QSBR drain, the gated all-threads
collect releasing idle-thread object-heap memory on an explicit `gc.collect()`, numpy's RAW
buffers being out of reach, and variant B being unportable to mimalloc v3.

---

## 14. Fourth session, part 4: guarded re-measurement and revised conclusions

### 14.1 Method

Every measurement of the session was redone under guard, because of §13. Rules: one
measurement at a time; no leftover demo/nanny/worker processes; other-process RSS below
4 GiB before each run; 20 s cooldown between runs; every run guarded by
`measure_guard.py` (repo root), which samples each python process's `VmRSS` and `VmSwap`
once per second; a run is invalid if the measured process's `VmSwap` exceeded 256 MiB.
Inventory: 18 `demo.py` runs (300 s), 28 `probe_gc.py` runs, 12 `demo_minimal.py` runs.
**All of them passed; none had to be redone.** Raw rows: `/tmp/redo_metrics.md`,
stdout: `/tmp/redo_logs/`, guard CSVs: `/tmp/guard_*.csv` (all under `/tmp`, so they may
be gone by the time you read this — the numbers that matter are below).

### 14.2 Dask demo, guarded (worker `VmSwap` 0 in every run)

Peak / mean worker RSS in GiB over 300 s:

| build | flag | `bytes` | numpy |
|---|---|---|---|
| 3.15.2t release (conda-forge) | — | 45.19 / 39.50 | 27.75 / 27.06 |
| 3.15 branch head (`py315t-base`) | — | 41.91 / 36.02 | 24.82 / 23.91 |
| 3.15t + commit | off | 42.07 / 37.32 | 25.27 / 23.30 |
| 3.15t + commit | on | 42.71 / 36.52 | 26.74 / 24.71 |
| 3.16t stock @ `f030532b0e` (rerun A) | — | 45.31 / 40.32 | 28.68 / 27.14 |
| 3.16t stock @ `f030532b0e` (rerun B) | — | 40.08 / 36.86 | 23.35 / 22.59 |
| 3.16t + commit | off | 40.74 / 36.91 | 23.66 / 22.40 |
| 3.16t + commit | on | 41.64 / 35.31 | 24.56 / 23.74 |
| 3.14t branch head (`py314t-base`) | — | 39.91 / 36.88 | 1.89 / 0.59 |
| 3.14t + commit | off | 39.97 / 36.40 | 2.11 / 0.59 |
| 3.14t + commit | on | 39.95 / 36.19 | 1.90 / 0.58 |

For reference, the old-session CSVs (still valid): 3.14.10t 41.74 / 2.09,
3.15.2t 41.65 / 41.33, 3.16t @ `2123e523e9` 42.55 / 32.11.

**Nothing in this table is distinguishable from anything else.** The commit does not lower
the plateau, the branch heads are not better than the releases, and the flag does not
matter. The ~3× "improvement" reported in §11.3 and §12.2, and the 9-10 GiB branch-head
figures, were swap artefacts. Run-to-run spread for numpy is large (23-41 GiB on 3.15t),
which is why §3-§7 warn against reading a single number.

### 14.3 Idle-pool probe, guarded

8 pool threads, 1 GiB `bytes` each, freed on main, pool left alive and idle, then one
explicit `gc.collect()` on main per round. RSS after each collect, and its duration:

| build | flag | after collect, round 0 / 1 | collect time |
|---|---|---|---|
| 3.15 branch head | — | 8,216 / 16,408 MiB | 0.002 s / 0.002 s |
| 3.15t + commit | off | 8,216 / 8,216 MiB (16,408 before the second) | 0.002 s / 0.741 s |
| 3.15t + commit | **on** | **22 / 22 MiB** | 0.727 s / 0.730 s |
| 3.16t + commit | **on** | **22 / 22 MiB** | 0.814 s / 0.845 s |

numpy in the same probe: 8,232-8,234 MiB after every collect, in every combination on
3.15t and 3.16t; 38-52 MiB on 3.14t in every combination (there the RAW domain is still
glibc, so nothing is ever parked). Closing the pool releases everything everywhere.

### 14.4 `demo_minimal.py`, guarded

4 pool threads, 8 rounds of 256 MiB, **no explicit `gc.collect()` anywhere**. RSS in MiB
(round 7 / after churn on main / after churn on the pool threads / pool closed / final
churn):

| build | flag | churn-threads | kind | round 7 | + main churn | + thread churn | closed | final |
|---|---|---|---|---|---|---|---|---|
| 3.15.2t release | — | no | bytes | **8,215** | 8,214 | — | 8,214 | 21 |
| 3.15.2t release | — | no | numpy | **8,235** | 8,234 | — | 8,234 | 40 |
| 3.15 branch head | — | no | bytes | **2,071** | 2,070 | — | 2,070 | 21 |
| 3.15 branch head | — | no | numpy | **1,065** | 1,064 | — | 1,064 | 39 |
| 3.15t + commit | off | no | bytes | 2,071 | 2,070 | — | 2,070 | 21 |
| 3.15t + commit | on | no | bytes | 2,071 | 2,070 | — | 2,070 | 21 |
| 3.15t + commit | on | yes | bytes | 2,070 | 2,070 | 22 | 22 | 21 |
| 3.15t + commit | on | no | numpy | 1,321 | 1,064 | — | 1,064 | 39 |
| 3.15t + commit | on | yes | numpy | 1,064 | 1,064 | 1,064 | 1,064 | 39 |
| 3.16t + commit | on | no | bytes | 2,070 | 2,070 | — | 2,070 | 21 |
| 3.16t + commit | on | no | numpy | 1,330 | 1,073 | — | 1,073 | 40 |
| 3.14t + commit | on | no | bytes | 2,072 | 2,072 | — | 2,072 | 23 |
| 3.14t + commit | on | no | numpy | 40 | 40 | — | 40 | 39 |

This is the measurement that separates the two effects cleanly:

- **The 3.15 branch head is a large improvement over the 3.15.2 release in this
  reproducer** — 8,215 → 2,071 MiB for `bytes` and 8,235 → 1,065 MiB for numpy — and that
  is entirely due to the allocator backports merged after v3.15.2 (gh-161420 and friends).
  It reproduces the old §4.1 numbers for 3.15.2t (7,959 / 8,235 MiB) and for 3.16t
  (2,078 MiB).
- **The gc-mi-collect commit adds nothing here**, flag on or off, because this script
  never calls `gc.collect()`; the gated path is the only thing that would act.
- numpy on 3.14t never holds anything (RAW domain is still glibc).

### 14.5 Revised conclusions
1. **The commit does not fix the Dask demo on 3.14t, 3.15t or 3.16t.** Every build measured
   plateaus at 40-45 GiB for `bytes`. §11.3, §11.7, §12.2 and §12.5 said otherwise; that
   was wrong, and the ~3x "improvement" was a swap artefact.
2. **The demo plateau is the allocator's steady state, not a Dask threshold.** On this host
   the limits are spill 42.34 GiB, pause 48.38 GiB, terminate 57.46 GiB
   (`memory_limit()` = 60.48 GiB), and the worker plateaus at 40-45 GiB. None of the three
   explains it:
   - **Spill does not cap or relieve memory here.** Spilling writes the result to disk and
     dereferences the in-memory buffer, so the allocator sees exactly the same
     alloc-on-pool-thread / free-on-event-loop pair as below the threshold. It does engage:
     two of the eighteen redo runs logged "Unmanaged memory use is high ... 42.65 GiB", i.e.
     the spill path ran, found nothing to evict (the scheduler had already released the
     result) and gave up. Instrumenting `gc.collect` in every process recorded **zero**
     calls in a clean run, so the spill loop's `ThrottledGC` never ran either.
   - **Pause is not reached** (no "Pausing worker" lines in the default runs), and
     **terminate is not reached either**: it is enforced by the nanny
     (`NannyMemoryManager`, `distributed/worker_memory.py:390`) at 57.46 GiB, while the
     observed "Restarting worker" lines come from `_on_worker_exit`
     (`distributed/nanny.py:546`) at 40-45 GiB, i.e. the worker *process died* — most
     likely a kernel OOM kill, given the host's headroom.
   - **What does bound it** is the number of live pool threads: each of the 32 threads parks
     roughly one 1 GiB buffer (plus the serialization copy) between its own allocations, and
     its next allocation drains its delayed frees (gh-161420), so the parked set saturates
     at about one buffer per live thread — 32 x ~1.3 GiB ~ 42 GiB — instead of growing with
     the number of tasks. The probes agree: 8 threads park exactly 8.2 GiB, 32 threads park
     32,795 MiB after one round and 37,469 MiB after two.
   - A burst pattern recycles worse than the demo's one-task-at-a-time pattern: a Dask-free
     probe where all 32 threads allocate in the same cycle went 32.8 -> 45.5 -> 51.1 GiB over
     three cycles. That is why the demo is flat and that probe is not, and it is also why
     the demo cannot discriminate between builds: every build saturates at the same
     per-thread bound.
   - Residual uncertainty: the per-thread bound is inferred from the probe scaling plus the
     demo's flatness; a small staggered probe (8 threads x 256 MiB, several cycles, no
     Dask) would confirm it cheaply.

3. **What the commit does deliver** is narrow and real: on an explicit `gc.collect()` it
   releases object-heap memory parked on idle threads, 8.2 GiB -> 22 MiB in 0.73-0.85 s,
   where the unpatched build releases nothing at all. With the flag off, the commit's
   ungated all-threads QSBR drain still recovers one round's worth (16.4 -> 8.2 GiB) on a
   later collect.
4. **numpy is out of reach**, as before: `mi_malloc()` uses mimalloc's default heap, which
   `_PyMem_mi_CollectAllThreads` never visits. For Dask, which mostly moves numpy buffers,
   this commit is not a fix.
5. **Why the demo never triggers it**: distributed only calls `gc.collect()` through
   `ThrottledGC` (`distributed/worker_memory.py:210,324`) — above the pause threshold or
   while spilling. The demo plateaus around the spill threshold and never reaches pause, so
   the gated path does not run; the ungated drain does run on automatic collections and
   still does not move the plateau.
6. **The improvement that does exist in this session is the branch heads**, and it shows up
   in the minimal reproducer (§14.4), not in the demo: 3.15 branch head 2,071 MiB versus
   3.15.2t release 8,215 MiB. The earlier claim that the branch head is better *in the
   demo* was an artefact of the same swap distortion.
7. Variant B (mimalloc v3) remains unportable without new allocator code; on v3 the numpy
   half is already fixed by `_mi_page_to_full` (§6), so the combination would only ever
   address the `bytes` residue.
8. The old-session CSVs are sound. Every number measured earlier *today*, before the redo,
   is void.

### 14.6 Follow-up: forcing the worker to call `gc.collect()`

The demo shows no effect because **the worker never calls `gc.collect()` in this workload**.
Wrapping `gc.collect` in every process (a `sitecustomize` patch, inherited by client, nanny
and worker) recorded **zero** calls in a clean 120 s run. Dask only calls it above its pause
threshold (48.4 GiB) or while spilling (42.3 GiB); the plateau sits at 40-45 GiB.

Forcing it — the same demo plus a `WorkerPlugin` that calls `gc.collect()` on the worker's
event loop every 5 s, 180 s, `bytes`, guarded, `py315t-gc-mi-collect`:

| run | collects | peak RSS | mean RSS |
|---|---|---|---|
| stock demo, no periodic collect | 0 | 40-45 GiB | ~36 GiB |
| periodic collect, flag off | 36, 0.26-0.44 s each | 29.11 GiB | 19.27 GiB |
| periodic collect, `PYTHON_GC_MI_COLLECT=1` | 36, 0.54-0.72 s each | **8.10 GiB** | 4.19 GiB |

The flag-on run contains 35 separate drops of 4-6 GiB, one per collect. So an explicit
`gc.collect()` in the worker does exactly what the probe promises — several GiB per call,
tens of GiB in total — and the only reason the demo does not show it is that nothing in Dask
issues the call at this memory level. The price is a 0.5-0.7 s stop-the-world per call, about
12 % of wall time at a 5 s interval. The flag-off row is the commit's ungated all-threads
QSBR drain doing part of the same job.

At demo scale in isolation (32 threads x 1 GiB parked, pool idle) a single collect takes
2.9 s and takes RSS from 32,795 MiB to 24 MiB.

### 14.7 Caution for the next session

Two experiments in this session ran the host into swap and should not be repeated as
written: the round-robin probe above (51 GiB) and a `demo.py` run with
`DASK_DISTRIBUTED__WORKER__MEMORY__SPILL=False` (48.8 GiB, pause engaged). This host has
60.5 GiB of RAM, ~6 GiB of swap is usually already in use, and disabling Dask's spill path
removes the very backstop that keeps a worker from thrashing. For mechanism questions use
small buffers instead — 8 threads x 256 MiB reproduces the same parking behaviour at a
fraction of the cost — and leave the spill, pause and terminate thresholds alone.

---

## 15. Fourth session, part 5: the same demo under a 16 GiB worker limit

> **Superseded by §16.** These runs predate commit `85c1f1c7`; `ThrottledGC` never
> retried `gc.collect()` after a long collect, so the hung/paused behaviour below was an
> artefact. §16 has the rerun with the fix.

### 15.1 What changed

`demo.py` now pins the worker explicitly — `MEMORY_LIMIT = "16GiB"`, `NTHREADS = 32`,
passed to `Client(n_workers=1, threads_per_worker=NTHREADS, memory_limit=MEMORY_LIMIT)`.
The task never holds more than one 1 GiB result at a time, so 16 GiB is ample for *managed*
data; anything above that is unmanaged allocator retention, which is the point of the
reproducer. On this host the derived thresholds become spill 11.2 GiB, pause 12.8 GiB,
terminate 15.2 GiB.

30 runs: 12 environments x {`bytes`, numpy} with `PYTHON_GC_MI_COLLECT` unset, plus
{`bytes`, numpy} with `PYTHON_GC_MI_COLLECT=1` for the three environments carrying the
commit. `--duration 180`, wrapped in `timeout 300`, one run at a time, guarded. New
artefacts only: `<env>-16gib{,-on}{,-guard}_{bytes,numpy}.csv`, `plot_demo_16gib.py`,
`bytes_16gib.png`, `numpy_16gib.png`. Nothing pre-existing was touched.

### 15.2 Results (peak worker RSS, GiB; "hung" = hit the 300 s timeout)

| env | flag | `bytes` | numpy |
|---|---|---|---|
| `py314` (GIL) | — | completed, 1.08 | completed, 1.08 |
| `py315` (GIL) | — | completed, 1.08 | completed, 1.08 |
| `py314t` | off | **hung**, 13.09 | completed, 2.11 |
| `py314t-base` | off | **hung**, 13.09 | completed, 2.14 |
| `py314t-gc-mi-collect` | off | **hung**, 13.09 | completed, 1.96 |
| `py314t-gc-mi-collect` | on | **hung**, 13.10 | completed, 2.01 |
| `py315t` | off | **hung**, 14.09 | **hung**, 13.09 |
| `py315t-base` | off | **hung**, 13.09 | completed in 221 s, 13.10 |
| `py315t-gc-mi-collect` | off | completed in 242 s, 13.10 | completed in 224 s, 13.10 |
| `py315t-gc-mi-collect` | on | **hung**, 14.10 | **hung**, 13.10 |
| `py316t` | off | **hung**, 13.10 | completed in 270 s, 14.10 |
| `py316t-gc-mi-collect` | off | **hung**, 14.10 | **hung**, 13.10 |
| `py316t-gc-mi-collect` | on | **hung**, 13.10 | completed in 182 s, 13.10 |
| `py316t-pr159718` | off | **hung**, 13.10 | completed, 1.98 |
| `py316t-pr160150` | off | **hung**, 14.10 | completed in 210 s, 13.11 |

### 15.3 What it shows

1. **Every free-threaded build that retains memory pins at ~13.1 GiB** — the pause threshold
   — within about 15 s, and stays there. 13 of the 15 `bytes` runs and 3 of the 15 numpy runs
   hit the timeout; the ones that "complete" do so only by trickling (210-270 s of wall time
   for a 180 s loop, because the client keeps blocking in `wait()` while the worker hovers in
   pause).
2. **The commit does not change the plateau**, with or without the flag. The flag does change
   *progress*: flag-on runs log more pause/resume cycles (up to 6), and one of them
   (`py316t-gc-mi-collect` numpy) finished in 181.8 s — full speed — while its flag-off twin
   hung.
3. **The gated collect demonstrably works inside a live worker.** On
   `py315t-gc-mi-collect` `bytes` with the flag on, the log shows
   `gc.collect() took 1.140s` followed by
   `Worker is at 6% memory usage. Resuming worker. Process memory: 1.09 GiB` — memory fell
   from ~13 GiB to 1.09 GiB and the worker resumed. It then climbed back and got stuck at
   14.1 GiB.
4. **Why it gets stuck is a Dask-side throttle.** `ThrottledGC`
   (`distributed/gc.py`, built at `distributed/worker_memory.py:184` with
   `max_in_gc_frac=0.05`) skips `gc.collect()` whenever the previous collect took more than
   5 % of the elapsed time. After a 1.14 s collect the next call needs ~23 s of elapsed
   time, while the memory monitor ticks every 100 ms — so a paused worker can sit at 88 %
   indefinitely. Making that duty cycle configurable is the concrete Dask change this
   experiment points at.
5. **numpy** stays at ~2 GiB and completes on the 3.14t family (RAW is still glibc) and on
   `py316t-pr159718` (mimalloc v3), and pins at 13.1 GiB on 3.15t and 3.16t — consistent with
   RAW living on mimalloc's default heap since #144916, and with v3 fixing it.
6. GIL builds are flat at 1.08 GiB, as always.

### 15.4 Method notes

- The guard had to be fixed mid-run: `measure_guard.py` filtered processes on the command
  line ("python"/"demo"), which silently dropped the worker in several runs — guard peaks of
  ~110 MiB against a 13 GiB worker, and a garbage guard-derived CSV for one hung run. It now
  records every process with RSS >= 32 MiB. Seven runs failed validation and were redone;
  all 30 final runs have worker `VmSwap` 0.
- A run that times out writes no demo CSV (the sampler writes at exit), so those series come
  from the guard (`*-guard_*.csv`) and are labelled as such in the plots.
- This configuration is also the safe way to reproduce the problem on a small host: the
  worker cannot exceed ~15 GiB, so nothing here can push the machine into swap.

---

## 16. Fifth session: rerun after the `ThrottledGC` fix and 16 GiB limit

> **Rows for `py314`, `py315`, `py314t` and `py315t` in §16.2 and §16.3 were measured on
> 3.14.10 / 3.15.2 releases, which lack gh-161420. They are superseded by §17 and their
> CSV/log files have been replaced. All other §16 rows are unaffected (those branches
> already contained gh-161420).**

### 16.1 What changed and method

Commit `85c1f1c7` rewrote `distributed/gc.py::ThrottledGC`:

- elapsed time and collect duration now use `monotonic()` instead of `thread_time()`
  (CPU time). While a worker was paused its event loop spent almost no CPU time, so the
  old throttle check never allowed another `gc.collect()` — the gated/pause-threshold path
  was effectively dead. The default `max_in_gc_frac` is now 0.1 (was 0.05) and the
  logging/RateLimiterFilter wiring was cleaned up.
- `demo.py` defaults are now `--duration 180`, `--nthreads 32`, `--memory-limit 16 GiB`.
  With 16 GiB, spill = 11.2 GiB, pause = 12.8 GiB (observed ~13.1 GiB), nanny terminate
  = 15.2 GiB. Pause is reached ~8 s into all free-threaded runs.
- `demo_minimal.py` now calls `gc.collect()` on main after the 5 s churn and before the
  optional `--churn-threads` stage.

Envs measured (the 10 requested; `py314t-base`/`py315t-base` were not rerun): `py314`,
`py315`, `py314t`, `py315t`, `py316t`, `py316t-pr160150`, `py316t-pr159718`,
`py314t-gc-mi-collect`, `py315t-gc-mi-collect`, `py316t-gc-mi-collect`; each
`gc-mi-collect` env was run both with `PYTHON_GC_MI_COLLECT` unset and `=1`.

All `demo.py` runs used `--output <csv>` and each one produced its own CSV; no guard was
used (`measure_guard.py` and all guard logs were deleted). A paused worker would otherwise
block `distributed.wait()` forever after `--duration` expires, so the runner put a tiny
`sitecustomize.py` on `PYTHONPATH` that passes `timeout=30` to `distributed.wait` and turns
`TimeoutError` into a return. Normal tasks finish far below 30 s and are unaffected; the
paused builds keep their plateau until the loop reaches `t_stop`, exit normally and let
`demo.py` write its own `--output` CSV. Each run was one at a time; all 26 final runs are
in `*.csv` with stdout/stderr in `logs/demo/*.log`. Two initial numpy runs crashed with
SIGSEGV and were rerun clean; the final logs have no SIGSEGV.

### 16.2 `demo.py` results (180 s, 32 threads, 16 GiB worker limit)

Peak / mean worker RSS in GiB over the 180 s run (from the `--output` CSVs):

| env | flag | `bytes` peak / mean | `numpy` peak / mean |
|---|---|---|---|
| `py314` | — | 2.07 / 1.07 | 1.08 / 0.56 |
| `py315` | — | 1.08 / 1.07 | 1.08 / 0.54 |
| `py314t` | — | 13.10 / 12.74 | 2.05 / 0.60 |
| `py315t` | — | 13.10 / 12.75 | 13.10 / 12.96 |
| `py316t` | — | 13.10 / 12.60 | 14.04 / 12.74 |
| `py316t-pr160150` | — | 14.11 / 11.54 | 14.11 / 12.76 |
| `py316t-pr159718` | — | 13.10 / 12.58 | 1.78 / 0.62 |
| `py314t-gc-mi-collect` | off | 13.10 / 11.83 | 2.11 / 0.60 |
| `py314t-gc-mi-collect` | on | 13.10 / **7.35** | 2.08 / 0.60 |
| `py315t-gc-mi-collect` | off | 13.11 / 11.28 | 14.10 / 13.08 |
| `py315t-gc-mi-collect` | on | 13.10 / **7.14** | 14.10 / 13.03 |
| `py316t-gc-mi-collect` | off | 13.11 / 11.35 | 14.10 / 13.80 |
| `py316t-gc-mi-collect` | on | 12.10 / **6.94** | 15.10 / 14.04 |

Log-derived GC activity (per 180 s run):

| env | flag | kind | pause/resume | `gc.collect` calls | max collect | total reported released |
|---|---|---|---|---|---|---|
| `py314t` | — | bytes | 1 / 0 | 880 | 0.03 s | 0 |
| `py315t` | — | bytes | 1 / 0 | 817 | 0.03 s | 0 |
| `py315t` | — | numpy | 1 / 0 | 830 | 0.03 s | 0 |
| `py316t` | — | bytes | 1 / 0 | 601 | 0.03 s | 0 |
| `py316t-pr160150` | — | bytes | 54 / 54 | 139 | 0.50 s | 116 GiB |
| `py316t-pr160150` | — | numpy | 6 / 4 | 627 | 0.08 s | 0 |
| `py316t-pr159718` | — | bytes | 2 / 1 | 604 | 0.12 s | 1 GiB |
| `py314t-gc-mi-collect` | off | bytes | 35 / 35 | 275 | 0.48 s | 82 GiB |
| `py314t-gc-mi-collect` | on | bytes | 11 / 11 | 11 | 1.25 s | 143 GiB |
| `py315t-gc-mi-collect` | off | bytes | 51 / 50 | 141 | 0.48 s | 119 GiB |
| `py315t-gc-mi-collect` | on | bytes | 11 / 11 | 11 | 1.22 s | 142 GiB |
| `py316t-gc-mi-collect` | off | bytes | 51 / 50 | 135 | 0.49 s | 117 GiB |
| `py316t-gc-mi-collect` | on | bytes | 12 / 12 | 11 | 1.30 s | 144 GiB |
| all `gc-mi-collect` numpy | either | numpy | 2-6 | 608-636 | 0.07 s | ~0 |

Key reading:

1. **The `ThrottledGC` fix makes `gc.collect()` run in every free-threaded demo run.**
   Stock builds call it 600-880 times at 0.02-0.03 s each and it releases nothing; the
   worker sits at the ~13.1 GiB pause threshold (10-32 s is spent at 13.1 GiB; 3.14t/3.15t
   bytes never resume). GIL builds never pause and stay flat at ~1.08 GiB.
2. **`gc-mi-collect` with `PYTHON_GC_MI_COLLECT=1` is the only build that clears `bytes`.**
   On each pause it does one ~1.2-1.3 s stop-the-world collect, reports releasing 12-14 GiB,
   drops RSS from ~13.1 GiB to ~1 GiB, resumes, and repeats 11 times in 180 s. Mean RSS
   falls from 12.6-12.8 GiB (stock) and 11.3-11.8 GiB (flag off) to 6.9-7.4 GiB. Peak still
   reaches 13.1 GiB because the pause threshold is what triggers the collect.
3. **With the flag off, the ungated all-threads drain still helps partially**: it releases
   1-5 GiB per collect (82-119 GiB per run), allowing 35-51 pause/resume cycles and mean
   11.3-11.8 GiB on `bytes`, but never clears the backlog. #160150 behaves like the ungated
   half on `bytes` (54 pause/resume cycles, mean 11.54 GiB, 116 GiB released).
4. **numpy is not fixed by `gc-mi-collect`**, with or without the flag: on 3.15t/3.16t it
   pins at 13.1-14.1 GiB (one 15.1 GiB peak on 3.16t flag on), and `gc.collect()` releases
   ~0. On 3.14t numpy is already flat at ~2 GiB (RAW is glibc) and #159718 fixes numpy on
   3.16t (1.78 GiB peak / 0.62 GiB mean).
5. Only `py316t` numpy and `py316t-pr160150` numpy hit a nanny restart at the 95% budget
   (15.2 GiB); every other final run used a single worker process.

### 16.3 `demo_minimal.py` results

RSS in MiB, default 4 pool threads, no `--churn-threads` (all runs had `after churn on
main == round 7`, except the noted 3.16t+#160150 numpy 1,330 -> 1,074):

| env | flag | kind | round 7 | after churn main | after gc.collect() | pool closed | final churn |
|---|---|---|---|---|---|---|---|
| `py314` | — | bytes | 18 | 18 | 18 | 19 | 19 |
| `py314` | — | numpy | 34 | 34 | 34 | 34 | 34 |
| `py315` | — | bytes | 18 | 18 | 18 | 18 | 18 |
| `py315` | — | numpy | 34 | 34 | 34 | 34 | 34 |
| `py314t` | — | bytes | 7,964 | 7,963 | 7,963 | 7,963 | 24 |
| `py314t` | — | numpy | 43 | 43 | 43 | 43 | 42 |
| `py315t` | — | bytes | 8,215 | 8,214 | 8,214 | 8,215 | 21 |
| `py315t` | — | numpy | 8,236 | 8,235 | 8,235 | 8,235 | 41 |
| `py316t` | — | bytes | 2,070 | 2,070 | 2,070 | 2,071 | 22 |
| `py316t` | — | numpy | 1,066 | 1,066 | 1,066 | 1,066 | 41 |
| `py316t-pr160150` | — | bytes | 2,070 | 2,070 | 2,070 | 2,070 | 21 |
| `py316t-pr160150` | — | numpy | 1,330 | 1,074 | 1,074 | 1,074 | 41 |
| `py316t-pr159718` | — | bytes | 1,303 | 1,303 | 1,303 | 1,047 | 23 |
| `py316t-pr159718` | — | numpy | 43 | 42 | 42 | 43 | 43 |
| `py314t-gc-mi-collect` | off | bytes | 2,072 | 2,072 | 2,072 | 2,072 | 23 |
| `py314t-gc-mi-collect` | on | bytes | 2,072 | 2,072 | **23** | 23 | 23 |
| `py314t-gc-mi-collect` | off | numpy | 41 | 41 | 41 | 41 | 40 |
| `py314t-gc-mi-collect` | on | numpy | 41 | 41 | 39 | 39 | 39 |
| `py315t-gc-mi-collect` | off | bytes | 2,071 | 2,070 | 2,070 | 2,070 | 21 |
| `py315t-gc-mi-collect` | on | bytes | 2,071 | 2,070 | **21** | 21 | 21 |
| `py315t-gc-mi-collect` | off | numpy | 1,065 | 1,065 | 1,064 | 1,064 | 39 |
| `py315t-gc-mi-collect` | on | numpy | 1,065 | 1,065 | 1,064 | 1,064 | 39 |
| `py316t-gc-mi-collect` | off | bytes | 2,070 | 2,070 | 2,070 | 2,070 | 21 |
| `py316t-gc-mi-collect` | on | bytes | 2,070 | 2,070 | **21** | 21 | 21 |
| `py316t-gc-mi-collect` | off | numpy | 1,066 | 1,066 | 1,066 | 1,065 | 41 |
| `py316t-gc-mi-collect` | on | numpy | 1,066 | 1,066 | 1,065 | 1,065 | 41 |

With `--churn-threads`, `bytes` drops to ~22-25 MiB on the pool threads for every build
(3.14t: 7,964-8,216 -> 24; 3.15t 8,215 -> 22; 3.16t 2,070 -> 23; #159718 1,303-1,559 -> 23;
all `gc-mi-collect` off/on -> 22-25), while numpy does not move (8,235 on 3.15t, 1,064-1,075
on 3.15t/3.16t, 42-44 on 3.14t/#159718). The added `gc.collect()` on main is a no-op for
bytes on every non-`gc-mi-collect` env and for both flags off, and drops bytes to baseline
only for `gc-mi-collect` with `PYTHON_GC_MI_COLLECT=1` (all three branches).

### 16.4 Plots

Generated by `plot_demo.py` from the 26 `--output` CSVs:

- `bytes.png`, `numpy.png` — the 7 envs excluding `gc-mi-collect`.
- `bytes_gc_mi_collect_off.png`, `numpy_gc_mi_collect_off.png` — the 3 `gc-mi-collect` envs
  with `PYTHON_GC_MI_COLLECT` unset.
- `bytes_gc_mi_collect_on.png`, `numpy_gc_mi_collect_on.png` — the same with
  `PYTHON_GC_MI_COLLECT=1`.

### 16.5 Revised conclusions

1. **The `gc-mi-collect` gated collect works inside a live Dask worker against `bytes`.**
   Earlier §14.5/§15 claimed the demo never calls `gc.collect()` at the threshold and that
   the commit changes nothing; that was an artefact of the `ThrottledGC` clock bug plus the
   old 60 GiB limit. With the fix and 16 GiB limit, flag=1 halves the mean `bytes` RSS
   (6.9-7.4 vs 12.6-12.8 GiB), releases 12-14 GiB per pause cycle in ~1.2 s, and lets the
   worker resume normally; the peak still touches 13.1 GiB before each collect.
2. **numpy remains out of reach of the commit** (RAW default heap, not visited by
   `_PyMem_mi_CollectAllThreads`), on 3.15t/3.16t at every flag setting; #159718 still fixes
   numpy standalone, and 3.14t numpy is already fixed by glibc RAW.
3. **#160150 now has a measurable partial effect** because `gc.collect()` actually runs: on
   `bytes`, 1-5 GiB released per collect (116 GiB/run), 54 pause/resume cycles, mean 11.54
   vs 12.60-12.75 stock; peak still 14.11 and numpy unchanged. The ungated half of
   `gc-mi-collect` (flag off) behaves the same way (means 11.3-11.8 GiB).
4. **The minimal reproducer confirms the same split**: explicit `gc.collect()` on a live
   idle pool drops bytes 2,072->23 MiB on 3.14t, 2,070->21 MiB on 3.15t/3.16t only with
   flag=1, leaves numpy at 1,064-1,065 MiB (3.15t/3.16t), and has no effect on bytes
   without the flag or on the non-`gc-mi-collect` builds. After pool close, main churn
   returns everything to 18-43 MiB baseline in every run.
5. **Dask-side caveat remains**: `ThrottledGC` default `max_in_gc_frac=0.1` means a
   collect that takes 1.2 s is retried only after ~12 s while the worker sits at the pause
   threshold (observed 11 cycles in 180 s, ~7% of wall time in GC). For stock builds a
   collect costs 0.02-0.03 s and is retried every ~0.2-0.3 s while stuck at pause, burning
   ~10-15% CPU without releasing anything. Configuring the duty cycle or avoiding pointless
   collects on builds that cannot release is a remaining Dask-side follow-up.
6. **Plots should be read with the 16 GiB cap in mind**: all free-threaded `bytes` runs
   plateau at the ~13.1 GiB pause threshold rather than at the 40-45 GiB seen under the old
   60 GiB limit; the cap is what lets the gated collect fire repeatedly. GIL runs stay flat
   at ~1 GiB.

### 16.6 Artefacts and provenance

- `logs/demo/*.csv` (26 files) are all produced by `demo.py --output`; `logs/demo/*.log` are
  the matching stdout/stderr. `logs/minimal/*.log` are the 52 `demo_minimal.py` runs (13
  env/flag configs x 2 kinds x default/`--churn-threads`).
- `cpython-158972/plot_demo.py` generates the six PNGs under `cpython-158972/plots/`.
  `probe_gc.py` remains from the fourth session and was not rerun. `measure_guard.py` and
  all guard logs were removed on request.
- The paused-worker exit workaround (`sitecustomize.py` in `/tmp/sc`) is not in the repo;
  it only bounds `distributed.wait(timeout=30)` so that a hung paused run can finish its
  loop and write its own `--output` CSV after 180 s. It does not change the plateau (the
  worker is already paused at 13.1 GiB) and does not touch `demo_minimal.py`.
- In §17, the `py314`, `py315`, `py314t` and `py315t` CSV/log/minimal files were
  regenerated on 3.14.11, 3.15.3, 3.14.11t and 3.15.3t, and the plots were regenerated from
  the updated set.

---

## 17. Sixth session: gh-161420 audit and regeneration of pre-backport data

### 17.1 Which builds contain gh-161420

gh-161420 was merged on main as `b8dd06f1d6e` (PR #161533) and backported as
`d52dd4ae052` (3.15, #161537) and `e03963c944d` (3.14, #161538), all on 2026-11-07.
Checked with `git merge-base --is-ancestor` in `/home/crusaderky/github/cpython`:

| release tag | commit | contains gh-161420 |
|---|---|---|
| `v3.14.10` | `b703b2c5e70` | **no** |
| `v3.14.11` | `28de0e370c6` | **yes**, via `e03963c944d` |
| `v3.15.2` | `5e58eaad7c5` | **no** |
| `v3.15.3` | `3c3c05ec04b` | **yes**, via `d52dd4ae052` |
| `main` / `pixi-python-abi-run-dep` | `f030532b0e9` | **yes**, via `b8dd06f1d6e` |

Local pixi environments and their CPython branches:

| env | CPython / branch head | contains gh-161420 |
|---|---|---|
| `py314t` | 3.14.11t (conda-forge, 2026-12-09) | **yes** (`e03963c944d`) |
| `py315t` | 3.15.3t (conda-forge, 2026-12-13) | **yes** (`d52dd4ae052`) |
| `py314t-gc-mi-collect` | `gc-mi-collect-3.14-pixi-abi` @ `a5b88b27881` (`v3.14.11-25`) | **yes**, branch is after `v3.14.11` and contains `e03963c944d` |
| `py314t-base` | `gc-mi-collect-3.14-base-pixi-abi` @ `f7a64e897ae` (`v3.14.11-24`) | **yes** |
| `py315t-gc-mi-collect` | `gc-mi-collect-3.15-pixi-abi` @ `776e80633b5` (`v3.15.3-14`) | **yes**, branch is after `v3.15.3` and contains `d52dd4ae052` |
| `py315t-base` | `gc-mi-collect-3.15-base-pixi-abi` @ `f37531a1620` (`v3.15.3-12`) | **yes** |
| `py316t` | `pixi-python-abi-run-dep` @ `f030532b0e9` | **yes** (`b8dd06f1d6e`) |
| `py316t-pr160150` | `gh-160150-pixi-abi` @ `d588f1172a7` | **yes**, merges `pixi-python-abi-run-dep` |
| `py316t-pr159718` | `gh-159718-pixi-abi` @ `42c16b7c0a2` | **yes in history** (`b8dd06f1d6e` is an ancestor), but the v3 merge replaces `Objects/mimalloc` — the v2 file touched by gh-161420 no longer exists; the effective allocator is mimalloc v3.7.2 |
| `py316t-gc-mi-collect` | `gc-mi-collect-main-pixi-abi` @ `47a7b5dba89` | **yes**, based on `f030532b0e9` |
| `py314` (GIL) | 3.14.11 | **yes** (`e03963c944d`); GIL builds select `MALLOC_ALLOC`/`PYMALLOC_ALLOC` for RAW/MEM/OBJ even though `WITH_MIMALLOC` is compiled in, so gh-161420 cannot affect their numbers |
| `py315` (GIL) | 3.15.3 | **yes** (`d52dd4ae052`); same allocator-domain caveat |

So every non-release experiment env already contained gh-161420 in its history (with the
v3 caveat for `py316t-pr159718`). Only the old release copies of `py314`, `py315`, `py314t`
and `py315t` were generated without it.

### 17.2 Data discarded and regenerated

Discarded (generated 2026-12-15 on 3.14.10 / 3.14.10t / 3.15.2 / 3.15.2t, without
gh-161420):

- `logs/demo/{py314,py315,py314t,py315t}_{bytes,numpy}.{csv,log}`
- `logs/minimal/{py314,py315,py314t,py315t}{,-churn}_{bytes,numpy}.log`

Regenerated on 2026-12-17 after `pixi install -e py314 -e py315` (their lockfiles were
already on 3.14.11/3.15.3) and on the current `py314t`/`py315t` envs (3.14.11t/3.15.3t),
one run at a time, same parameters as §16: `demo.py` 180 s, 32 threads, 16 GiB worker limit,
`--output` CSV, with the `distributed.wait(timeout=30)` sitecustomize workaround;
`demo_minimal.py` default 4 threads / 8 rounds / 256 MiB, both default and
`--churn-threads`. The GIL envs remain flat because gh-161420 changes only mimalloc, while
GIL builds select `MALLOC_ALLOC`/`PYMALLOC_ALLOC` for all three domains
(`Objects/obmalloc.c`, `#elif defined(WITH_PYMALLOC)`).

Note that 3.14.11 and 3.15.3 also include the other post-release allocator backports
(gh-158529, gh-161751, gh-162484, gh-160697, gh-162764), so the release delta is not
gh-161420 alone; the new numbers match the 3.16t / §14.4 branch-head behaviour expected
from gh-161420. `plot_demo.py` was fixed to read `logs/demo/` and write `plots/` relative
to `cpython-158972/`, its labels were updated to 3.14.11t/3.15.3t, and all six PNGs were
regenerated from the full set of CSVs.

### 17.3 Impact on `demo.py` (16 GiB limit): none measurable

Old (3.14.10t / 3.15.2t) vs new (3.14.11t / 3.15.3t), peak / mean worker-process RSS in GiB
over 180 s:

| env | kind | old peak / mean | new peak / mean | old pause/resume | new pause/resume |
|---|---|---|---|---|---|
| `py314t` | `bytes` | 13.10 / 12.74 | 14.10 / 12.95 | 1 / 0 | 2 / 1 |
| `py314t` | numpy | 2.05 / 0.60 | 2.11 / 0.61 | 0 / 0 | 0 / 0 |
| `py315t` | `bytes` | 13.10 / 12.75 | 13.10 / 12.69 | 1 / 0 | 2 / 1 |
| `py315t` | numpy | 13.10 / 12.96 | 14.11 / 13.61 | 1 / 0 | 4 / 3 |

`gc.collect()` still costs 0.02-0.05 s per call and releases ~0 in every run (601-883 calls
per 180 s); no nanny restarts, no errors. Every build still pins at the ~13.1 GiB pause
threshold. The occasional 14.1 GiB plateau in the new `py314t bytes` and `py315t numpy`
series is one extra in-flight 1 GiB result after a pause/resume cycle (the worker log still
reports pausing at 13.10-13.19 GiB, and the old `py316t-pr160150` numpy run already reached
14.11). It is run-to-run pause-timing noise, not a release of memory. The GIL envs also
stay flat: `py314` bytes/numpy old peak 2.07/1.08 -> new 1.08/1.08 GiB, mean 1.07/0.56 ->
1.07/0.56; `py315` bytes/numpy old peak 1.08/1.08 -> new 1.08/1.08 GiB, mean 1.07/0.54 ->
1.07/0.56. Conclusion: gh-161420 has **no qualitative impact on the 16 GiB Dask demo**;
the §16.5 conclusions and the demo plots stay the same apart from replacing the old series.

### 17.4 Impact on `demo_minimal.py`: large for `bytes` and for 3.15t numpy

RSS in MiB at round 7 (after all 8 rounds of 4 x 256 MiB cross-thread frees), default
`--churn-threads` off; “after gc” is the script's explicit `gc.collect()` on main, “final”
is after pool close + 5 s churn:

| env | kind | old round 7 | new round 7 | old/new after gc | old/new closed | old/new final |
|---|---|---|---|---|---|---|
| `py314t` | `bytes` | 7,964 | **2,071** | 7,963 / 2,072 | 7,963 / 2,072 | 24 / 23 |
| `py314t` | numpy | 43 | 42 | 43 / 42 | 43 / 42 | 42 / 41 |
| `py315t` | `bytes` | 8,215 | **2,070** | 8,214 / 2,069 | 8,215 / 2,070 | 21 / 21 |
| `py315t` | numpy | 8,236 | **1,067** | 8,235 / 1,067 | 8,235 / 1,066 | 41 / 41 |

With `--churn-threads`, the old/new round-7 values are: py314t bytes 8,216 -> 2,071
(churn on threads drops both to 24), py314t numpy 43 -> 42 (43), py315t bytes 7,959 -> 2,070
(22), py315t numpy 8,236 -> 1,067 (no move, 1,067). So:

- **`bytes` on both 3.14t and 3.15t stops growing unbounded**: 7,964/8,215 MiB ->
  2,071/2,070 MiB, matching 3.16t (2,070 MiB) and the §14.4 3.15 branch head (2,071 MiB).
- **numpy on 3.15t also drops 8,236 -> 1,067 MiB**, matching 3.16t (1,066 MiB). On 3.14t
  it remains ~42 MiB because the RAW domain is still glibc there (§3.3/§3.4), so gh-161420
  has nothing to act on.
- The explicit `gc.collect()` on main remains a no-op for these builds (they lack
  `gc-mi-collect`), and the final churn still returns everything to 21-41 MiB baseline.
- The GIL `demo_minimal.py` runs remain flat, as expected: py314 bytes 18-19 -> 24 MiB,
  py315 bytes 18 -> 23 MiB (both constant), numpy 34 -> 37/38 MiB constant; the only
  difference is the interpreter/build RSS baseline, no growth across rounds.

### 17.5 Updated conclusions

1. gh-161420 is present in 3.14.11/3.15.3 (and hence in the updated `py314`, `py315`,
   `py314t`, `py315t` envs) and in every custom free-threaded branch
   (`py314t-gc-mi-collect`, `py315t-gc-mi-collect`, all four 3.16t variants); only the old
   3.14.10/3.15.2 release data lacked it, and that data has been discarded and rerun.
2. Its impact is the expected one: it converts the old unbounded large-buffer growth in
   `demo_minimal.py` into the bounded 3.16t-style retention (about 2 GiB for bytes at 4
   threads, ~1 GiB for 3.15t numpy).
3. It does **not** change the 16 GiB Dask demo plateau: all free-threaded builds still pin
   at the ~13.1 GiB pause threshold and `gc.collect()` still releases ~0; the 32-thread
   per-thread parked set is still larger than the pause budget.
4. All prior mechanism/source conclusions in §§3-14 and the `gc-mi-collect` results in
   §16 remain valid; only the `py314t`/`py315t` rows in §16.2/§16.3 are superseded by §17.
