# Blackwell-KernelLab

[English](README.md) · v0.2.0 · RTX 5090 / SM120

本项目用 Triton 实现 Qwen3-8B 解码阶段的 BF16 MLP 下投影。输入为连续的 `[B, 12288]` 张量，权重为同一张 GPU 上连续的 `[4096, 12288]` 张量，支持 B2–B8、无偏置。每个程序同时计算四行输入与四个输出通道，复用权重，保留 32 个通道各自的 FP32 累加顺序、归约和 BF16 舍入。调用 `kernel.project(x, w, fp32=True)` 可查看最终舍入前的值。

![逐行基线耗时除以 L2 耗时，超过 1 表示 L2 更快](docs/speedup.svg)

实测 B8 的 Eager 和 CUDA Graph 加速比分别为 **1.81×、1.79×**。B2 只有 **0.88×、0.85×**，逐行基线更快。B5 开始需要第二个四行分组。选用路径前请在目标环境实测。[测量方法与原始数据](docs/BENCHMARK.md)

## 复现

在 Linux x86-64、Python 3.12 上运行，无需模型权重。用 `nvidia-smi -L` 查询 GPU UUID，并通过 `nvidia-smi` 确认显卡空闲。将下面的 UUID 替换为实际值。

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install triton==3.4.0
CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES="" python validate.py cpu
export IDLE_GPU_UUID=GPU-xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx
export CUDA_VISIBLE_DEVICES="$IDLE_GPU_UUID"
python validate.py cuda --expected-uuid "$IDLE_GPU_UUID"
python -m benchmarks.projection --expected-uuid "$IDLE_GPU_UUID" --output run.json
python -m benchmarks.plot run.json run.svg
```

基准使用固定种子的合成张量，对比逐行 PyTorch linear 与 L2。每组预热后按基线、L2、L2、基线的顺序测量 5 轮，每段执行 50 次。图中展示两组耗时中位数的比值。输出文件须使用新文件名。

[历史整模型结果](RESULTS.md)中的 +13.00% 来自另一组固定工作负载。此处只测单算子，未包含引擎、模型权重或真实请求。详见[源码来源](PROVENANCE.md)。
