# Redis Vector Scaling Benchmark

**Official Experimental Benchmark & AWS Dataset** for the research paper:  
**"A Mechanism-Driven Memory Estimation Model for Redis Vector Indexes"**  
*Jiangbo Qiu* (Zenodo, December 2026) — [Read Full Paper on Zenodo](https://zenodo.org/records/24937723)  
 
**Summary:** 
This repository provides the reproducible benchmarking suite (`scaling_bench.py`), AWS EC2 environment setup doc (`doc/AWS_SETUP.md`), and empirical AWS EC2 measurement datasets (`results/aws/`) used to validate our analytical memory estimation models for Redis `FLAT` and `HNSW` vector indexes, capturing `jemalloc` size-class rounding discontinuities and memory amplification behavior across vector dimensions and dataset sizes.

## Setup

```bash
docker run -d --name redis-bench -p 6379:6379 redis:8 redis-server --save "" --appendonly no
python3 -m venv .venv && source .venv/bin/activate
pip install redis numpy pandas matplotlib pytest
python -m pytest -q tests          # offline tests, no Redis needed
```

## Local run, in this order

**1. Pilot: does it work end to end?** (~1 minute)
```bash
python scaling_bench.py --sizes 100000 --fresh --restart-cmd "docker restart redis-bench" \
  --procs 4 --out results/pilot.csv
```
Check the printed row: A_memory around 2, A_index present (not None), and load and index times
both non-zero.

**2. Is the loader the bottleneck?** Run 100K with 2, 4 and 8 loader processes:
```bash
for p in 2 4 8; do
  python scaling_bench.py --sizes 100000 --fresh --restart-cmd "docker restart redis-bench" \
    --procs $p --out results/procs_check.csv
done
```
Pick the smallest `--procs` after which end-to-end time stops improving, and keep it fixed.

**3. Local scaling series** (sizes that fit inside Docker's memory limit):
```bash
for run in 1 2 3; do
  python scaling_bench.py --sizes 100000 250000 500000 1000000 --fresh \
    --restart-cmd "docker restart redis-bench" --procs 4 --out results/scaling_local.csv
done
python scaling_bench.py --out results/scaling_local.csv --plot figures
```

**4. Run with fixed size and various dimensions**
```bash
for dim in {760..770}; do                                                
  python scaling_bench.py \
    --sizes 100000 \
    --fresh \
    --algo FLAT \
    --dim "$dim" \
    --restart-cmd "docker restart redis-bench" \
    --procs 4 \
    --out "results/FLAT.csv"
done
```

`--fresh` + `--restart-cmd` = a clean Redis process for every size, as in the experiment design.
Without them (incremental mode) it loads once up to the largest size: faster, good for a quick look.

## Output columns (per size)

| Column | Meaning |
| --- | --- |
| `raw_bytes` | N × dim × 4 (FLOAT32) |
| `used_delta_bytes` | Redis used memory after indexing − empty-server used memory |
| `index_bytes` | Vector index memory reported by FT.INFO |
| `A_memory`, `A_index` | `used_delta_bytes` ÷ raw, `index_bytes` ÷ raw |
| `peak_bytes`, `rss_bytes`, `frag_ratio` | Peak, OS-level memory and fragmentation |
| `load_s`, `index_wait_s`, `end_to_end_s` | Write time, wait until 100 % indexed, their sum |
| `ft_*_bytes` | Every size field FT.INFO reports (names vary by Redis version) |

`results/*.summary.json` holds the fitted bytes per vector and, with `--ram-gb`, a capacity estimate.

## Notes

- Local timings are a dry run: on a laptop the loader and Redis share CPU. Memory numbers are
  reliable locally; take final timings from a dedicated server.
- Docker Desktop (macOS/Windows) caps container memory (Settings → Resources). 1M vectors need
  roughly 6–7 GB inside Docker.
- Use real embeddings with `--npy path/to/vectors.npy` (float32, at least as many rows as the
  largest size). Memory is the same as synthetic; build time may differ.

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
