#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import os
import re
import signal
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark ZeRO-1 with four CUDA GPUs")
    parser.add_argument("--data-path", type=Path, required=True)
    parser.add_argument("--tokenizer-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch-tokens", type=int, nargs="+", required=True)
    parser.add_argument("--zero-stages", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--experts", type=int, default=256)
    parser.add_argument("--iterations", type=int, default=6)
    parser.add_argument("--warmup-steps", type=int, default=1)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--python", default=".venv/bin/python")
    parser.add_argument("--timeout", type=int, default=1800)
    return parser.parse_args()


def last_match(pattern, text, flags=0):
    matches = re.findall(pattern, text, flags)
    return matches[-1] if matches else None


def run_one(args, zero_stage, batch_tokens, run_dir):
    run_name = f"pa_e{args.experts}_zero{zero_stage}_batch{batch_tokens}"
    log_path = run_dir / f"{run_name}.log"
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": args.gpus,
            "WANDB_PROJECT": "",
            "DATA_PATH": str(args.data_path),
            "TOKENIZER_PATH": str(args.tokenizer_path),
            "VOCAB_SIZE": "1024",
            "TRAIN_SEQ_LEN": "1024",
            "TRAIN_BATCH_TOKENS": str(batch_tokens),
            "VAL_BATCH_SIZE": "8192",
            "VAL_MAX_TOKENS": "8192",
            "ITERATIONS": str(args.iterations),
            "WARMUP_STEPS": str(args.warmup_steps),
            "WARMDOWN_ITERS": "0",
            "MAX_WALLCLOCK_SECONDS": "0",
            "ROUTE_METRICS": "1",
            "MUON_3D_IMPL": "batched",
            "MUON_REDUCE_UPDATES": "1",
            "SKIP_FINAL_EVAL": "1",
            "SKIP_POST_TRAINING_EVAL": "1",
            "FINAL_FULL_VAL": "0",
            "SAVE_CHECKPOINT": "0",
            "TRAIN_LOG_EVERY": "1",
            "VAL_LOSS_EVERY": "0",
            "NUM_LAYERS": "8",
            "MODEL_DIM": "512",
            "NUM_HEADS": "8",
            "NUM_KV_HEADS": "4",
            "MLP_ACTIVATION": "relu_square",
            "USE_DENSE_MLP_RESIDUAL": "0",
            "ROUTER_AUX_LOSS_COEF": "0.01",
            "USE_PARAM_AWARE_MOE": "1",
            "MOE_ROUTER_TYPE": "param",
            "MOE_TOP_K": "16",
            "NUM_EXPERTS": str(args.experts),
            "EXPERT_INNER_DIM": "64",
            "ROUTER_M": "4",
            "ROUTER_PRODUCT_DIM": "256" if args.experts >= 64 else "128",
            "SHARE_ROUTER_KEY_PROJ": "1",
            "ROUTER_KEY_DETACH": "1",
            "NUM_MLP_POOLS": "8",
            "USE_EXPERT_PARALLEL": "0",
            "ZERO_STAGE": str(zero_stage),
            "COMPILE_MODEL": "1",
            "COMPILE_FULLGRAPH": "1",
            "WANDB_RUN_NAME": run_name,
        }
    )
    command = [
        args.python,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=4",
        "train_gpt.py",
    ]
    started = time.perf_counter()
    timed_out = False
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command,
            cwd=Path(__file__).resolve().parents[2],
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            return_code = process.wait(timeout=args.timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            os.killpg(process.pid, signal.SIGTERM)
            try:
                return_code = process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                return_code = process.wait()
    wall_seconds = time.perf_counter() - started
    text = log_path.read_text(errors="replace")
    if return_code == 0:
        status = "ok"
    elif timed_out:
        status = "timeout"
    elif "out of memory" in text.lower():
        status = "oom"
    else:
        status = "error"
    step = last_match(r"step:(\d+)/" + str(args.iterations) + r" train_loss:", text)
    train_time = last_match(r"train_time:(\d+)ms step_avg:([0-9.]+)ms", text)
    memory = last_match(r"peak memory allocated: (\d+) MiB reserved: (\d+) MiB", text)
    steps = int(step) if step else 0
    train_time_ms = int(train_time[0]) if train_time else None
    step_avg_ms = float(train_time[1]) if train_time else None
    throughput = batch_tokens * steps * 1000 / train_time_ms if train_time_ms else None
    cumulative_times = [
        int(value)
        for value in re.findall(r"step:\d+/" + str(args.iterations) + r" train_loss:.*?train_time:(\d+)ms", text)
    ]
    step_times_ms = [end - start for start, end in zip(cumulative_times, cumulative_times[1:])]
    median_step_ms = statistics.median(step_times_ms) if step_times_ms else None
    median_tokens_per_second = batch_tokens * 1000 / median_step_ms if median_step_ms else None
    return {
        "run_name": run_name,
        "status": status,
        "return_code": return_code,
        "zero_stage": zero_stage,
        "experts": args.experts,
        "batch_tokens": batch_tokens,
        "steps": steps,
        "train_time_ms": train_time_ms,
        "step_avg_ms": step_avg_ms,
        "tokens_per_second": throughput,
        "step_times_ms": step_times_ms,
        "median_step_ms": median_step_ms,
        "median_tokens_per_second": median_tokens_per_second,
        "peak_allocated_mib": int(memory[0]) if memory else None,
        "peak_reserved_mib": int(memory[1]) if memory else None,
        "wall_seconds": wall_seconds,
        "log": str(log_path),
        "command": command,
        "cuda_visible_devices": args.gpus,
    }


def main():
    args = parse_args()
    if sorted(args.batch_tokens) != args.batch_tokens or any(v <= 0 for v in args.batch_tokens):
        raise ValueError("--batch-tokens must be positive and sorted")
    if any(stage not in {0, 1} for stage in args.zero_stages):
        raise ValueError("--zero-stages supports only 0 and 1")
    run_dir = args.out_dir / datetime.now(timezone.utc).strftime("run_%Y%m%dT%H%M%SZ")
    run_dir.mkdir(parents=True, exist_ok=False)
    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader"],
        text=True,
    )
    torch_info = subprocess.check_output(
        [args.python, "-c", "import torch; print(torch.__version__, torch.version.cuda)"],
        text=True,
    ).strip()
    code_root = Path(__file__).resolve().parents[2]
    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "gpu_info": gpu_info,
        "torch_info": torch_info,
        "train_gpt_sha256": hashlib.sha256((code_root / "train_gpt.py").read_bytes()).hexdigest(),
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "args": {key: str(value) for key, value in vars(args).items()},
    }
    (run_dir / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    results = []
    exhausted = set()
    for batch_tokens in args.batch_tokens:
        for zero_stage in args.zero_stages:
            if zero_stage in exhausted:
                continue
            print(f"START zero={zero_stage} batch={batch_tokens}", flush=True)
            result = run_one(args, zero_stage, batch_tokens, run_dir)
            results.append(result)
            (run_dir / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
            with (run_dir / "summary.csv").open("w", newline="") as f:
                fields = [key for key in result if key != "command"]
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows({key: value for key, value in row.items() if key != "command"} for row in results)
            print(json.dumps({key: value for key, value in result.items() if key != "command"}), flush=True)
            if result["status"] == "oom":
                exhausted.add(zero_stage)
            time.sleep(5)
        if len(exhausted) == len(set(args.zero_stages)):
            break
    print(f"Results: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
