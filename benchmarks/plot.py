"""Render a projection report with the Python standard library."""
import argparse
import json
from html import escape
from pathlib import Path
from statistics import median


def render(report):
    rows = report["results"]
    if [r["batch"] for r in rows] != list(range(2, 9)):
        raise ValueError("Expected B2 through B8")
    series = {}
    for mode in ("eager", "graph"):
        series[mode] = [median(r[mode]["rowwise"]["samples_us"]) /
                        median(r[mode]["l2"]["samples_us"]) for r in rows]
    scale = 190 / max(2, *series["eager"], *series["graph"])
    gpu = escape(report["environment"]["gpu"])
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 840 360" width="840" height="360">',
        '<title>Rowwise latency divided by L2 latency. Higher is better.</title>',
        '<rect width="840" height="360" rx="12" fill="#f6f8fc"/>',
        '<g font-family="sans-serif" fill="#14263d" font-size="14">',
        '<text x="30" y="34" font-size="21" font-weight="bold">BF16 down projection · speedup</text>',
        f'<text x="30" y="59">{gpu} · rowwise / L2 · higher is better</text>',
    ]
    for i, (mode, color, label) in enumerate([
        ("eager", "#1955ac", "Eager"), ("graph", "#08786a", "CUDA Graph")
    ]):
        svg.append(f'<text x="{580+i*95}" y="38" fill="{color}" font-weight="bold">■ {label}</text>')
        for j, value in enumerate(series[mode]):
            x, h = 95 + j * 106 + i * 42, value * scale
            svg.append(f'<rect x="{x-18}" y="{300-h:.2f}" width="36" height="{h:.2f}" fill="{color}"/>')
            svg.append(f'<text x="{x}" y="{292-h:.2f}" text-anchor="middle">{value:.2f}</text>')
            if i == 0:
                svg.append(f'<text x="{x+21}" y="328" text-anchor="middle">B{j+2}</text>')
    y = 300 - scale
    svg.extend([
        f'<path d="M60 {y:.2f} H810" stroke="#ed8626" stroke-width="2" stroke-dasharray="5 4"/>',
        f'<text x="25" y="{y+5:.2f}">1×</text>',
        '</g></svg>',
    ])
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    chart = render(json.loads(args.report.read_text(encoding="utf-8")))
    with args.output.open("x", encoding="utf-8", newline="\n") as out:
        out.write(chart)
