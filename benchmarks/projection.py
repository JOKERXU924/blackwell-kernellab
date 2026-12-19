"""Measure a fixed Qwen3-8B projection on synthetic inputs."""
import argparse
import json
import math
import platform
from pathlib import Path
from statistics import median

import torch

from validate import BATCHES, require_exact, setup_cuda


def rowwise(source, weight):
    return torch.cat([torch.nn.functional.linear(row, weight) for row in source.split(1)])


def summarize(samples):
    if not samples or not all(math.isfinite(t) and t > 0 for t in samples):
        raise ValueError("Expected positive finite timings")
    return dict(samples_us=samples, median_us=median(samples))


def capture(fn, expected):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn()
    output.zero_()
    graph.replay()
    require_exact(output, expected, "captured projection")
    # Keep output storage alive for subsequent replays.
    return graph.replay, output


def measure(left, right, rounds, iterations):
    for _ in range(10):
        left()
        right()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    end.record()
    end.synchronize()
    samples = [[], []]
    for _ in range(rounds):
        for idx in (0, 1, 1, 0):
            fn = (left, right)[idx]
            start.record()
            for _ in range(iterations):
                fn()
            end.record()
            end.synchronize()
            samples[idx].append(start.elapsed_time(end) * 1000 / iterations)
    base, l2 = map(summarize, samples)
    return dict(rowwise=base, l2=l2, speedup=base["median_us"] / l2["median_us"])


def run_batch(data, weight, rounds, iterations):
    from kernel import project

    def left():
        return rowwise(data, weight)

    def right():
        return project(data, weight)

    expected = left()
    require_exact(right(), expected, "eager projection")
    eager = measure(left, right, rounds, iterations)
    replay_left, out_left = capture(left, expected)
    replay_right, out_right = capture(right, expected)
    graph = measure(replay_left, replay_right, rounds, iterations)
    require_exact(out_left, expected, "rowwise replay")
    require_exact(out_right, expected, "L2 replay")
    return dict(batch=len(data), eager=eager, graph=graph)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-uuid", required=True)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.rounds, args.iterations) < 1 or not args.expected_uuid.strip():
        parser.error("Provide a GPU UUID and positive rounds and iterations")
    if args.output and args.output.exists():
        parser.error("Output already exists")
    import triton

    props, source, weight = setup_cuda(args.expected_uuid)
    meta = dict(gpu=props.name, python=platform.python_version(), torch=torch.__version__,
                cuda=torch.version.cuda, triton=triton.__version__, seed=5090,
                rounds=args.rounds, iterations=args.iterations)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        rows = [run_batch(source[:b], weight, args.rounds, args.iterations) for b in BATCHES]
    stream.synchronize()
    report = json.dumps(dict(environment=meta, results=rows), indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            print(report, file=f)
    print(report)


if __name__ == "__main__":
    main()
