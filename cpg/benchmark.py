"""Benchmark the CPG against LLM baselines on quality and latency.

    python -m cpg.benchmark                       # all systems, all passages
    python -m cpg.benchmark --runs 5 --llm Qwen/Qwen2.5-1.5B-Instruct

Writes results/results.json (every run), results/summary.md (tables) and
results/samples.md (one output per system for the reference passage).
"""

from __future__ import annotations

import argparse
import gc
import json
import platform
import statistics
from pathlib import Path

import torch

from .generators import LLMParaphraseGenerator, T5ParaphraseGenerator
from .metrics import EVAL_EMBEDDER, score

ROOT = Path(__file__).resolve().parent.parent


def _free(model) -> None:
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_system(make, passages: list[dict], runs: int) -> dict:
    gen = make()
    name = gen.name
    gen.paraphrase(passages[0]["text"])  # warm-up: CUDA kernels, caches
    per_passage = []
    for p in passages:
        timings, outputs = [], []
        for _ in range(runs):
            g = gen.paraphrase(p["text"])
            timings.append(g)
            outputs.append(g.text)
        g0 = timings[0]
        per_passage.append(
            {
                "passage_id": p["id"],
                "output": g0.text,
                "seconds": [t.seconds for t in timings],
                "output_tokens": g0.output_tokens,
                "tokens_per_second": statistics.median(t.output_tokens / t.seconds for t in timings),
                "peak_gpu_mb": max((t.peak_gpu_mb or 0) for t in timings) or None,
                "deterministic": len(set(outputs)) == 1,
            }
        )
        print(f"  {name:32s} {p['id']:18s} {statistics.median(per_passage[-1]['seconds']):6.2f}s")
    _free(gen)
    return {"system": name, "passages": per_passage}


def summarize(results: list[dict]) -> str:
    def mean(xs):
        return sum(xs) / len(xs)

    lines = [
        "| System | Meaning kept (cos sim) ↑ | Sentences entailed (NLI) ↑ | BLEU vs source ↓ | ROUGE-L vs source ↓ | Length ratio | Meets 80% length | Median latency (s) | Output tok/s | Peak GPU (MB) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        ps = r["passages"]
        q = [p["quality"] for p in ps]
        lat = statistics.median(s for p in ps for s in p["seconds"])
        lines.append(
            f"| {r['system']} | {mean([x['semantic_similarity'] for x in q]):.3f} "
            f"| {mean([x['entailment_rate'] for x in q]):.2f} "
            f"| {mean([x['bleu_vs_source'] for x in q]):.1f} "
            f"| {mean([x['rougeL_vs_source'] for x in q]):.3f} "
            f"| {mean([x['length_ratio'] for x in q]):.2f} "
            f"| {sum(x['meets_length_requirement'] for x in q)}/{len(q)} "
            f"| {lat:.2f} "
            f"| {statistics.median(p['tokens_per_second'] for p in ps):.0f} "
            f"| {max((p['peak_gpu_mb'] or 0) for p in ps):.0f} |"
        )
    lines += ["", "Per passage (meaning kept / NLI entailed / BLEU vs source / length ratio / median s):", ""]
    ids = [p["passage_id"] for p in results[0]["passages"]]
    lines.append("| System | " + " | ".join(ids) + " |")
    lines.append("|---|" + "---|" * len(ids))
    for r in results:
        cells = [
            f"{p['quality']['semantic_similarity']:.2f} / {p['quality']['entailment_rate']:.2f} / {p['quality']['bleu_vs_source']:.0f} / "
            f"{p['quality']['length_ratio']:.2f} / {statistics.median(p['seconds']):.1f}"
            for p in r["passages"]
        ]
        lines.append(f"| {r['system']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--passages", default=str(ROOT / "data" / "passages.json"))
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--runs", type=int, default=5, help="timed runs per passage (after one warm-up)")
    ap.add_argument(
        "--llm",
        nargs="*",
        default=["Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-3B-Instruct"],
        help="Hugging Face ids of instruction-tuned LLM baselines",
    )
    args = ap.parse_args()

    passages = json.loads(Path(args.passages).read_text(encoding="utf-8"))
    free_mb = total_mb = None
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        free_mb, total_mb = free / 2**20, total / 2**20
        if free_mb < 0.8 * total_mb:  # ~1 GB is normally held by the driver and display
            print(
                f"WARNING: only {free_mb:.0f} of {total_mb:.0f} MB GPU memory is free; another process "
                "(e.g. an Ollama model) is using the GPU and will distort latency."
            )
    torch.manual_seed(0)
    systems = [lambda: T5ParaphraseGenerator()] + [lambda m=m: LLMParaphraseGenerator(m) for m in args.llm]
    results = []
    for make in systems:
        results.append(run_system(make, passages, args.runs))
    # Score after every generator is unloaded, so the evaluation models never sit in
    # GPU memory while latency and peak memory are being measured.
    text_of = {p["id"]: p["text"] for p in passages}
    for r in results:
        for p in r["passages"]:
            p["quality"] = score(text_of[p["passage_id"]], p["output"])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    env = {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "python": platform.python_version(),
        "eval_embedder": EVAL_EMBEDDER,
        "runs_per_passage": args.runs,
        "gpu_free_mb_at_start": free_mb,
        "gpu_total_mb": total_mb,
    }
    (out / "results.json").write_text(json.dumps({"env": env, "results": results}, indent=2), encoding="utf-8")
    header = f"Hardware: {env['gpu'] or 'CPU'} · torch {env['torch']} · {args.runs} timed runs per passage after a warm-up\n\n"
    (out / "summary.md").write_text(header + summarize(results), encoding="utf-8")

    ref = passages[0]
    samples = [f"# Sample outputs: `{ref['id']}`\n", "## Input\n", ref["text"].strip(), ""]
    for r in results:
        samples += [f"## {r['system']}\n", r["passages"][0]["output"], ""]
    (out / "samples.md").write_text("\n".join(samples), encoding="utf-8")
    print((out / "summary.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
