"""Offline tests: pure functions + a full run() against an in-memory fake Redis."""
import csv, json
import numpy as np
import pytest
import scaling_bench as sb


def test_vectors_deterministic_and_normalized():
    a = sb.vector_chunk(1000, 5, 768, seed=1)
    b = sb.vector_chunk(1000, 5, 768, seed=1)
    assert np.array_equal(a, b) and a.dtype == np.float32
    assert np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-5)
    assert sb.vector_chunk(0, 3, 8, 1, np.float16).dtype == np.float16


def test_raw_and_capacity():
    assert sb.raw_bytes(1_000_000, 768, 4) == 3_072_000_000
    # 64 GiB, 25% headroom, A=2.2 -> ~7.6M vectors of 768 float32
    n = sb.capacity_estimate(64 * 1024**3, 0.25, 2.2, 768, 4)
    assert 7_000_000 < n < 8_000_000


def test_fit_bytes_per_vector():
    ns = [1e5, 5e5, 1e6]
    fixed, per = sb.fit_bytes_per_vector(ns, [2e6 + 6900 * n for n in ns])
    assert per == pytest.approx(6900) and fixed == pytest.approx(2e6, rel=1e-6)


def test_index_memory_fields_version_agnostic():
    info = {"index_name": b"x", "vector_index_sz_mb": b"100.5", "inverted_sz_mb": "0.25",
            "total_index_memory_sz_mb": 101, "attributes": [b"a"], "num_docs": b"10"}
    f = sb.index_memory_fields(info)
    assert f["ft_vector_index_sz_mb_bytes"] == 100.5 * 1024**2
    assert "ft_num_docs_bytes" not in f
    assert sb.pick_index_bytes(f) == 101 * 1024**2


class FakeRedis:
    """Just enough of redis-py for run(): hset via pipeline, INFO memory, FT.*."""
    store = {}
    created = False

    def __init__(self, *a, **k): pass

    def pipeline(self, transaction=False):
        outer = self
        class P:
            def __init__(self): self.ops = []
            def hset(self, key, field, value): self.ops.append((key, value))
            def execute(self):
                for k, v in self.ops: FakeRedis.store[k] = v
                self.ops = []
        return P()

    def flushall(self): FakeRedis.store = {}

    def info(self, section):
        data = sum(len(v) for v in FakeRedis.store.values())
        used = 1_000_000 + 2.15 * data          # pretend A_memory = 2.15
        return {"used_memory": used, "used_memory_rss": used * 1.1, "used_memory_peak": used,
                "mem_fragmentation_ratio": 1.1}

    def execute_command(self, *args):
        if args[0] == "FT.INFO":
            data = sum(len(v) for v in FakeRedis.store.values())
            return [b"num_docs", len(FakeRedis.store), b"percent_indexed", b"1", b"indexing", 0,
                    b"vector_index_sz_mb", str(1.08 * data / 1024**2).encode()]
        return b"OK"


def test_run_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "connect", lambda url: FakeRedis())
    out = tmp_path / "s.csv"
    sb.main(["--sizes", "1000", "3000", "6000", "--dim", "32", "--procs", "1",
             "--ram-gb", "16", "--out", str(out)])
    rows = list(csv.DictReader(out.open()))
    assert [int(r["n"]) for r in rows] == [1000, 3000, 6000]
    for r in rows:
        assert float(r["A_memory"]) == pytest.approx(2.15, rel=1e-6)
        assert float(r["A_index"]) == pytest.approx(1.08, rel=1e-6)
        assert int(r["raw_bytes"]) == int(r["n"]) * 32 * 4
    summ = json.loads(out.with_suffix(".summary.json").read_text())
    assert summ["A_memory_marginal"] == pytest.approx(2.15, rel=1e-6)
    sb.main(["--out", str(out), "--plot", str(tmp_path / "figs")])
    assert (tmp_path / "figs" / "scaling_HNSW_index-first_incremental.png").exists()


def test_fresh_backfill(tmp_path, monkeypatch):
    monkeypatch.setattr(sb, "connect", lambda url: FakeRedis())
    out = tmp_path / "f.csv"
    sb.main(["--sizes", "500", "1500", "--dim", "16", "--procs", "1", "--fresh",
             "--order", "backfill", "--out", str(out)])
    rows = list(csv.DictReader(out.open()))
    assert [r["mode"] for r in rows] == ["fresh", "fresh"] and rows[1]["order"] == "backfill"


def test_resp3_ft_info_and_zero_percent(monkeypatch):
    """RESP3 returns FT.INFO as a dict with native numbers; 0.0 % must not read as done."""
    replies = iter([{b"percent_indexed": 0.0, b"indexing": 1},
                    {b"percent_indexed": 0.5, b"indexing": 1},
                    {b"percent_indexed": 1.0, b"indexing": 0, b"vector_index_sz_mb": 12.5}])
    class R:
        def execute_command(self, *a): return next(replies)
    monkeypatch.setattr(sb.time, "sleep", lambda s: None)
    sb.wait_indexed(R(), "idx", poll=0)
    with pytest.raises(StopIteration):
        next(replies)
    f = sb.index_memory_fields({"vector_index_sz_mb": 12.5, "nested": {"x": 1}})
    assert f == {"ft_vector_index_sz_mb_bytes": 12.5 * 1024**2}


def test_restart_cmd(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(sb, "connect", lambda url: FakeRedis())
    monkeypatch.setattr(FakeRedis, "ping", lambda self: True, raising=False)
    monkeypatch.setattr(sb.time, "sleep", lambda s: None)
    import subprocess
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: calls.append(a[0]))
    out = tmp_path / "r.csv"
    sb.main(["--sizes", "200", "400", "--dim", "8", "--procs", "1", "--fresh",
             "--restart-cmd", "docker restart redis-bench", "--out", str(out)])
    assert calls == [["docker", "restart", "redis-bench"]] * 2
