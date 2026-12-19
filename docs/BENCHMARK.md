# Projection benchmark

The public baseline runs one PyTorch linear per input row and concatenates the outputs. Its timing includes the split, launches and concatenation. This models the rowwise compatibility strategy. It does not measure the complete L1 engine or a batched GEMM.

| Batch | Eager rowwise µs | Eager L2 µs | Ratio | Graph rowwise µs | Graph L2 µs | Ratio |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 68.65 | 78.01 | 0.88× | 65.80 | 77.41 | 0.85× |
| 3 | 101.92 | 78.53 | 1.30× | 98.70 | 78.02 | 1.27× |
| 4 | 140.02 | 77.88 | 1.80× | 131.93 | 77.09 | 1.71× |
| 5 | 174.74 | 145.34 | 1.20× | 166.05 | 143.16 | 1.16× |
| 6 | 210.07 | 145.70 | 1.44× | 199.92 | 146.77 | 1.36× |
| 7 | 246.69 | 147.71 | 1.67× | 233.99 | 149.25 | 1.57× |
| 8 | 281.58 | 155.51 | 1.81× | 268.05 | 149.90 | 1.79× |

[Raw samples and environment](rtx5090.json) · [Chart](speedup.svg)

## Protocol

- One RTX 5090, synthetic BF16 data seeded with 5090. Each batch uses a prefix of the same eight rows and the same weight matrix. Both paths must produce byte-identical BF16 outputs in eager execution and graph replay.
- Each mode warms up both paths ten times. CUDA events bracket 50 consecutive calls per block on one stream. Five ABBA rounds produce ten block means per path. Each ratio divides the median rowwise block mean by the median L2 block mean, using unrounded times.
- Graph measurements replay a separate captured projection for each path. Compilation, graph capture, checks and file I/O are outside timing. CUDA events measure the stream timeline, including possible launch gaps. Reused inputs can benefit from caching. No cache flush or clock lock is applied.
- B2 fills half of a four-row tile. B5 creates a second tile with only one active row. Masking protects bounds but does not eliminate all work on unused rows. The observed slowdown at B2 and step at B5 are specific to this run. These ratios do not predict serving throughput.

To regenerate the figure without a GPU, run `python -m benchmarks.plot docs/rtx5090.json local.svg`. Choose a new output path for each run.
