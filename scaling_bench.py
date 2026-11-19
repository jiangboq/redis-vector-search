"""Redis vector index scaling benchmark: memory, memory amplification and load/index time vs N.

Dimension is fixed (default 768); the number of vectors grows through a list of checkpoints.
For every checkpoint it records:

  - used_memory delta over the empty-server baseline (total memory Redis spent on the data)
  - index memory as reported by FT.INFO (every *_sz_mb / memory field, names vary by version)
  - RSS, fragmentation ratio and peak memory
  - load time (client -> Redis) and time until the index reports 100 % indexed
  - A_memory = delta used_memory / raw vector bytes      (raw = N * dim * bytes_per_element)
  - A_index  = index memory      / raw vector bytes

Two modes:
  --incremental (default)  load once up to the largest N, measuring at each checkpoint.
                           Fast: total cost = one build of the largest size. Times are cumulative.
  --fresh                  FLUSHALL and rebuild from zero for every N. Slower, cleanest per-N numbers.

Two indexing orders (--order):
  index-first   FT.CREATE, then load: vectors are indexed as they are written (typical online ingest)
  backfill      load all hashes, then FT.CREATE: Redis scans and indexes existing keys (bulk import)

--algo HASH_ONLY loads the hashes without creating any index (--order is ignored). This measures
the keyspace cost alone, as a baseline to subtract from the HNSW / FLAT runs.

Example:
  python scaling_bench.py --url redis://redis-host:6379 --dim 768 \
      --sizes 100000 250000 500000 1000000 2000000 5000000 --procs 8 --out results/scaling.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

DTYPES = {"FLOAT32": (np.float32, 4), "FLOAT16": (np.float16, 2)}


# --------------------------------------------------------------------------- data

def vector_chunk(start: int, count: int, dim: int, seed: int, dtype=np.float32,
                 npy: Optional[str] = None) -> np.ndarray:
    """Deterministic vectors for ids [start, start+count): same id -> same vector on any run.

    Synthetic vectors are unit-norm Gaussian. For build-time realism prefer real embeddings
    (--npy), since HNSW insert cost depends on the data distribution.
    """
    if npy:
        arr = np.load(npy, mmap_mode="r")
        out = np.asarray(arr[start:start + count], dtype=np.float32)
        if len(out) < count:
            raise ValueError(f"{npy} has only {len(arr)} vectors, need {start + count}")
    else:
        rng = np.random.default_rng([seed, start])
        out = rng.standard_normal((count, dim), dtype=np.float32)
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out.astype(dtype)


def raw_bytes(n: int, dim: int, bytes_per_elem: int) -> int:
    return n * dim * bytes_per_elem


# --------------------------------------------------------------------------- metrics

def capacity_estimate(ram_bytes: float, headroom: float, a_memory: float, dim: int,
                      bytes_per_elem: int, baseline_bytes: float = 0.0) -> int:
    """Max vectors that fit: usable RAM / (A_memory * raw bytes per vector)."""
    usable = ram_bytes * (1 - headroom) - baseline_bytes
    return max(0, int(usable / (a_memory * dim * bytes_per_elem)))


def fit_bytes_per_vector(ns: Iterable[int], used_deltas: Iterable[float]):
    """Least-squares used_delta = fixed + per_vector * N. Returns (fixed_bytes, per_vector_bytes)."""
    x = np.asarray(list(ns), float)
    y = np.asarray(list(used_deltas), float)
    A = np.vstack([np.ones_like(x), x]).T
    (fixed, per), *_ = np.linalg.lstsq(A, y, rcond=None)
    return float(fixed), float(per)


# --------------------------------------------------------------------------- redis helpers

def connect(url: str):
    import redis
    return redis.Redis.from_url(url, decode_responses=False, socket_timeout=600)


def _s(x):
    return x.decode() if isinstance(x, bytes) else x


def info_memory(r) -> Dict[str, float]:
    m = r.info("memory")
    keys = ("used_memory", "used_memory_rss", "used_memory_peak", "mem_fragmentation_ratio",
            "used_memory_dataset", "allocator_allocated")
    return {k: float(m[k]) for k in keys if k in m}


def ft_info(r, index: str) -> Dict[str, object]:
    raw = r.execute_command("FT.INFO", index)
    if isinstance(raw, dict):
        items = raw.items()
    else:
        items = ((raw[i], raw[i + 1]) for i in range(0, len(raw) - 1, 2))
    return {_s(k): v for k, v in items}


def index_memory_fields(info: Dict[str, object]) -> Dict[str, float]:
    """All size/memory fields FT.INFO reports, converted to bytes. Field names differ across
    Redis versions, so collect every '*_sz_mb' / '*memory*' scalar rather than hard-coding one."""
    out = {}
    for k, v in info.items():
        if isinstance(v, (list, tuple, dict)):
            continue
        kl = k.lower()
        if kl.endswith("_sz_mb") or ("memory" in kl and "mb" in kl):
            try:
                out[f"ft_{k}_bytes"] = float(_s(v)) * 1024 * 1024
            except (TypeError, ValueError):
                pass
    return out


def pick_index_bytes(fields: Dict[str, float]) -> Optional[float]:
    """Best single 'index memory' number: the total if reported, else the vector index size."""
    for name in ("ft_total_index_memory_sz_mb_bytes", "ft_vector_index_sz_mb_bytes"):
        if name in fields:
            return fields[name]
    return None


def create_index(r, index: str, prefix: str, dim: int, dtype: str, algo: str, m: int, efc: int):
    try:
        r.execute_command("FT.DROPINDEX", index)
    except Exception:
        pass
    if algo == "HNSW":
        vec = ["VECTOR", "HNSW", 10, "TYPE", dtype, "DIM", dim, "DISTANCE_METRIC", "COSINE",
               "M", m, "EF_CONSTRUCTION", efc]
    elif algo == "FLAT":
        vec = ["VECTOR", "FLAT", 6, "TYPE", dtype, "DIM", dim, "DISTANCE_METRIC", "COSINE"]
    else:
        raise ValueError(algo)
    r.execute_command("FT.CREATE", index, "ON", "HASH", "PREFIX", 1, prefix, "SCHEMA", "vec", *vec)


def wait_indexed(r, index: str, poll: float = 1.0, timeout: float = 24 * 3600) -> float:
    """Block until the index reports nothing left to index. Returns seconds waited."""
    t0 = time.perf_counter()
    while True:
        info = ft_info(r, index)
        raw_pct = info.get("percent_indexed")
        pct = 1.0 if raw_pct is None else float(_s(raw_pct))
        busy = str(_s(info.get("indexing", 0))) not in ("0", "False", "false")
        if pct >= 1.0 and not busy:
            return time.perf_counter() - t0
        if time.perf_counter() - t0 > timeout:
            raise TimeoutError(f"{index} still indexing after {timeout}s (percent_indexed={pct})")
        time.sleep(poll)


def _load_worker(args):
    url, prefix, start, end, dim, seed, dtype_name, batch, npy = args
    r = connect(url)
    np_dtype, _ = DTYPES[dtype_name]
    pipe = r.pipeline(transaction=False)
    chunk = 10_000
    for c0 in range(start, end, chunk):
        c1 = min(end, c0 + chunk)
        vecs = vector_chunk(c0, c1 - c0, dim, seed, np_dtype, npy)
        for i in range(c1 - c0):
            pipe.hset(f"{prefix}{c0 + i}", "vec", vecs[i].tobytes())
            if (i + 1) % batch == 0:
                pipe.execute()
        pipe.execute()
    return end - start


def load_range(url: str, prefix: str, start: int, end: int, dim: int, seed: int, dtype: str,
               procs: int, batch: int, npy: Optional[str]) -> float:
    """Write ids [start, end) with `procs` parallel clients. Returns wall seconds."""
    n = end - start
    if n <= 0:
        return 0.0
    step = -(-n // procs)
    jobs = [(url, prefix, s, min(end, s + step), dim, seed, dtype, batch, npy)
            for s in range(start, end, step)]
    t0 = time.perf_counter()
    if procs == 1:
        for j in jobs:
            _load_worker(j)
    else:
        with mp.get_context("fork").Pool(len(jobs)) as pool:
            pool.map(_load_worker, jobs)
    return time.perf_counter() - t0


def reset_server(r, restart_cmd: Optional[str] = None, url: Optional[str] = None):
    """Clean slate before a size. With restart_cmd (e.g. 'docker restart redis-bench') the Redis
    process is restarted, so allocator fragmentation from the previous size cannot carry over."""
    if restart_cmd:
        import shlex, subprocess
        subprocess.run(shlex.split(restart_cmd), check=True, capture_output=True)
        r = wait_ready(url)
        time.sleep(3)
        return r
    r.flushall()
    try:
        r.execute_command("MEMORY", "PURGE")  # give freed pages back to the OS (jemalloc)
    except Exception:
        pass
    time.sleep(1)
    return r


def wait_ready(url: str, timeout: float = 60):
    t0 = time.perf_counter()
    while True:
        try:
            r = connect(url)
            if r.ping():
                return r
        except Exception:
            if time.perf_counter() - t0 > timeout:
                raise
        time.sleep(0.5)


# --------------------------------------------------------------------------- experiment

def measure(r, a, n: int, baseline: Dict[str, float], t_load: float, t_index: float,
            t_load_cum: float, t_index_cum: float) -> Dict[str, object]:
    _, bpe = DTYPES[a.dtype]
    mem = info_memory(r)
    ft = {} if a.algo == "HASH_ONLY" else index_memory_fields(ft_info(r, a.index))
    raw = raw_bytes(n, a.dim, bpe)
    used_delta = mem["used_memory"] - baseline["used_memory"]
    idx_bytes = pick_index_bytes(ft)
    vec_idx_bytes = ft.get("ft_vector_index_sz_mb_bytes")
    row = {
        "n": n, "dim": a.dim, "dtype": a.dtype, "algo": a.algo, "m": a.m, "ef_construction": a.efc,
        "order": a.order, "mode": "fresh" if a.fresh else "incremental", "procs": a.procs,
        "raw_bytes": raw, "used_memory": mem["used_memory"], "used_delta_bytes": used_delta,
        "rss_bytes": mem.get("used_memory_rss"), "peak_bytes": mem.get("used_memory_peak"),
        "frag_ratio": mem.get("mem_fragmentation_ratio"), "index_bytes": idx_bytes,
        "vector_index_bytes": vec_idx_bytes,
        "A_memory": used_delta / raw, "A_index": idx_bytes / raw if idx_bytes else None,
        "A_rss": (mem["used_memory_rss"] - baseline.get("used_memory_rss", 0)) / raw
        if "used_memory_rss" in mem else None,
        "bytes_per_vector": used_delta / n,
        "load_s": t_load, "index_wait_s": t_index, "end_to_end_s": t_load + t_index,
        "load_cum_s": t_load_cum, "index_wait_cum_s": t_index_cum,
        "end_to_end_cum_s": t_load_cum + t_index_cum,
        "ingest_vec_per_s": n / max(t_load_cum + t_index_cum, 1e-9),
    }
    row.update(ft)
    return row


def run(a):
    r = connect(a.url)
    sizes = sorted(set(a.sizes))
    rows: List[Dict[str, object]] = []
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    hash_only = a.algo == "HASH_ONLY"

    def emit(row):
        rows.append(row)
        new = not out.exists()
        with out.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()), extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)
        gb = 1024 ** 3
        print(f"N={row['n']:>10,}  raw={row['raw_bytes'] / gb:6.2f} GiB  "
              f"used+={row['used_delta_bytes'] / gb:6.2f} GiB  A_mem={row['A_memory']:.3f}  "
              f"A_idx={row['A_index'] if row['A_index'] is None else round(row['A_index'], 3)}  "
              f"load={row['load_s']:.0f}s index_wait={row['index_wait_s']:.0f}s  "
              f"cum={row['end_to_end_cum_s']:.0f}s", flush=True)

    if a.fresh:
        for n in sizes:
            r = reset_server(r, a.restart_cmd, a.url)
            baseline = info_memory(r)
            if a.order == "index-first" and not hash_only:
                create_index(r, a.index, a.prefix, a.dim, a.dtype, a.algo, a.m, a.efc)
            t_load = load_range(a.url, a.prefix, 0, n, a.dim, a.seed, a.dtype, a.procs, a.batch, a.npy)
            if a.order == "backfill" and not hash_only:
                create_index(r, a.index, a.prefix, a.dim, a.dtype, a.algo, a.m, a.efc)
            t_idx = 0.0 if hash_only else wait_indexed(r, a.index)
            emit(measure(r, a, n, baseline, t_load, t_idx, t_load, t_idx))
    else:
        if a.order == "backfill" and not hash_only:
            sys.exit("--order backfill needs --fresh (an index built once cannot be re-backfilled per N)")
        r = reset_server(r, a.restart_cmd, a.url)
        baseline = info_memory(r)
        if not hash_only:
            create_index(r, a.index, a.prefix, a.dim, a.dtype, a.algo, a.m, a.efc)
        prev, cum_load, cum_idx = 0, 0.0, 0.0
        for n in sizes:
            t_load = load_range(a.url, a.prefix, prev, n, a.dim, a.seed, a.dtype, a.procs, a.batch, a.npy)
            t_idx = 0.0 if hash_only else wait_indexed(r, a.index)
            cum_load += t_load
            cum_idx += t_idx
            emit(measure(r, a, n, baseline, t_load, t_idx, cum_load, cum_idx))
            prev = n

    if len(rows) >= 2:
        fixed, per = fit_bytes_per_vector([x["n"] for x in rows], [x["used_delta_bytes"] for x in rows])
        a_fit = per / (a.dim * DTYPES[a.dtype][1])
        summary = {"fixed_bytes": fixed, "bytes_per_vector_slope": per, "A_memory_marginal": a_fit}
        if a.ram_gb:
            summary["capacity_vectors"] = capacity_estimate(a.ram_gb * 1024 ** 3, a.headroom, a_fit,
                                                            a.dim, DTYPES[a.dtype][1],
                                                            baseline_bytes=fixed)
        print(json.dumps(summary, indent=2))
        out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2))


# --------------------------------------------------------------------------- plots

def plot(csv_path: str, fig_dir: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd

    if not Path(csv_path).exists():
        sys.exit(f"{csv_path} not found: --plot only plots existing results; "
                 f"run the benchmark with --out {csv_path} first")
    df = pd.read_csv(csv_path)
    Path(fig_dir).mkdir(parents=True, exist_ok=True)
    gb = 1024 ** 3
    blue, grey, orange = "#2a78d6", "#8a8984", "#eb6834"
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e4e3de", "font.size": 9, "lines.linewidth": 2})
    for (algo, order, mode), g in df.groupby(["algo", "order", "mode"]):
        g = g.sort_values("n")
        tag = f"{algo}_{order}_{mode}"
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
        ax[0].plot(g.n, g.raw_bytes / gb, color=grey, marker="o", label="raw vectors")
        ax[0].plot(g.n, g.used_delta_bytes / gb, color=blue, marker="o", label="Redis used memory")
        if g.index_bytes.notna().any():
            ax[0].plot(g.n, g.index_bytes / gb, color=orange, marker="s", label="index (FT.INFO)")
        ax[0].set(title="Memory grows linearly with N", xlabel="vectors", ylabel="GiB")
        ax[0].legend(frameon=False)
        ax[1].plot(g.n, g.A_memory, color=blue, marker="o", label="A_memory")
        if g.A_index.notna().any():
            ax[1].plot(g.n, g.A_index, color=orange, marker="s", label="A_index")
        ax[1].set(title="Memory amplification", xlabel="vectors", ylabel="× raw size", ylim=(0, None))
        ax[1].legend(frameon=False)
        ax[2].plot(g.n, g.end_to_end_cum_s / 60, color=blue, marker="o", label="end-to-end")
        ax[2].plot(g.n, g.load_cum_s / 60, color=grey, marker="o", label="load only")
        ax[2].set(title="Load + index time", xlabel="vectors", ylabel="minutes")
        ax[2].legend(frameon=False)
        for x in ax:
            x.set_xscale("log")
        fig.tight_layout()
        fig.savefig(Path(fig_dir) / f"scaling_{tag}.png", dpi=150)
        plt.close(fig)
        print("wrote", Path(fig_dir) / f"scaling_{tag}.png")


# --------------------------------------------------------------------------- cli

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default=os.environ.get("REDIS_URL", "redis://localhost:6379"))
    p.add_argument("--sizes", type=int, nargs="+",
                   default=[100_000, 250_000, 500_000, 1_000_000, 2_000_000, 5_000_000])
    p.add_argument("--dim", type=int, default=768)
    p.add_argument("--dtype", default="FLOAT32", choices=list(DTYPES))
    p.add_argument("--algo", default="HNSW", choices=["HNSW", "FLAT", "HASH_ONLY"])
    p.add_argument("--m", type=int, default=16)
    p.add_argument("--efc", type=int, default=200, help="EF_CONSTRUCTION")
    p.add_argument("--order", default="index-first", choices=["index-first", "backfill"])
    p.add_argument("--fresh", action="store_true", help="rebuild from empty for every N")
    p.add_argument("--procs", type=int, default=8, help="parallel loader processes")
    p.add_argument("--batch", type=int, default=500, help="pipeline batch size")
    p.add_argument("--npy", help="real embeddings (.npy, float32, at least max(sizes) rows)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--index", default="scale_idx")
    p.add_argument("--prefix", default="v:")
    p.add_argument("--restart-cmd", help="command that restarts Redis before each size, "
                   "e.g. 'docker restart redis-bench' (recommended with --fresh)")
    p.add_argument("--ram-gb", type=float, help="server RAM, for the capacity estimate")
    p.add_argument("--headroom", type=float, default=0.25,
                   help="fraction of RAM kept free (OS, fragmentation, fork for persistence)")
    p.add_argument("--out", default="results/scaling.csv")
    p.add_argument("--plot", metavar="FIG_DIR", help="only plot an existing --out CSV into FIG_DIR")
    a = p.parse_args(argv)
    if a.plot:
        plot(a.out, a.plot)
    else:
        run(a)


if __name__ == "__main__":
    main()
