# AWS EC2 Benchmark Setup

This document describes how to reproduce the Redis vector search memory benchmark on AWS EC2 using Ubuntu Linux 26.04.

## 1. Create EC2 Instances

Launch two EC2 instances in the same VPC, preferably in the same Availability Zone:

- **Redis server instance:** Runs Redis in a Docker container named `redis-bench`.
- **Benchmark client instance:** Runs the built-in Redis `redis-benchmark` utility.
- **Operating system:** Ubuntu Server 26.04 LTS.

No specific EC2 instance type is required for the memory-focused experiments, provided that sufficient memory is available for the dataset and vector index. The Redis build, memory allocator, and allocator size classes are more important to reproducing the memory consumption patterns than the EC2 instance type. Instance type may still affect latency and throughput. Configure the security groups to allow SSH from trusted sources and TCP port 6379 from the benchmark client to the Redis server. Do not expose Redis to the public internet.

Record the Redis version, allocator version, CPU architecture, and EC2 instance specifications for reproducibility.

## 2. Prepare the Environment

On the Redis server instance, install Docker and Python:

```bash
sudo apt update
sudo apt install -y docker.io python3 python3-venv
sudo systemctl enable --now docker
sudo usermod -aG docker "$USER"
```

Log out and reconnect for the Docker group membership to take effect. Start the `redis-bench` container using the repository's Redis configuration and pinned image version. Set up the Python environment and install the benchmark script's dependencies according to the repository instructions.

On the benchmark client instance, install the Redis command-line utilities:

```bash
sudo apt update
sudo apt install -y redis-tools
redis-benchmark --version
```

Use the built-in `redis-benchmark` utility from the EC2 client instance. Verify connectivity using the Redis server's private IP address:

```bash
redis-cli -h <REDIS_PRIVATE_IP> -p 6379 PING
```

Expected response: `PONG`.

## 3. Verify the Memory Allocator

Before running the experiments, confirm that Redis uses jemalloc as its memory allocator. Run the following command on the Redis server instance:

```bash
docker exec redis-bench redis-cli INFO MEMORY | grep mem_allocator
```

Example output:

```text
mem_allocator:jemalloc-5.3.0
```

The exact version depends on the Redis build. Confirm that the reported allocator is jemalloc and record its version. Prefer the same jemalloc version and Redis build as the reference experiments. This is important because allocator size classes affect memory consumption and discontinuities in the measured memory curves.

## 4. Run with Fixed Size and Various Dimensions

Keep the dataset size fixed at 100,000 vectors and vary the vector dimension from 760 to 770, inclusive. Use the FLAT index and four benchmark worker processes.

Run the following commands from the repository root on the Redis server instance, where `docker restart redis-bench` executes locally. The separate EC2 client is used for `redis-benchmark` workloads against the server’s private IP address:

```bash
mkdir -p results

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

Activate the project's Python virtual environment before running the script so that `python` resolves to the appropriate interpreter.

| Parameter | Value |
| --- | --- |
| Dataset size | 100,000 vectors |
| Vector dimensions | 760–770 |
| Index algorithm | FLAT |
| Worker processes | 4 |
| Fresh-run option | Enabled |
| Redis restart command | `docker restart redis-bench` |
| Output path | `results/FLAT.csv` |

This dimension range is intended to capture memory discontinuities associated with Redis storage and memory allocation behavior.

## 5. Collect Experimental Results

Retain the generated CSV output together with the Redis version, allocator version, EC2 instance specifications, and benchmark configuration. Verify that the CSV contains measurements for all 11 dimensions. If the script overwrites rather than appends to the output file, use a separate output file for each dimension (e.g., `results/FLAT_${dim}.csv`).

Keep the Redis server configuration unchanged across runs and avoid unrelated workloads during measurement. Terminate unused EC2 instances after collecting the results to avoid unnecessary AWS charges.
