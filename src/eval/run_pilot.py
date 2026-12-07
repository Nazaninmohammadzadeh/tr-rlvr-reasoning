"""Phase 1 pilot — generation. PILOT ONLY, not used in the paper.

Samples n completions per question with vLLM for ONE member (base or rl) of the
model pair, under every condition in the config, and records speed and GPU
memory. Scoring is separate (src/eval/summarize_pilot.py) so outputs can be
re-scored without re-generating.

Each condition picks the template variant: "plain" = the pair's training
template as is, "boxed" = its variant with a final-answer \\boxed{} line
(see `boxed_variant` in configs/prompt_templates.yaml).

Usage:
    python -m src.eval.run_pilot --config configs/pilot_v2.yaml --pair qwen2.5-0.5b --member base
    python -m src.eval.run_pilot --config configs/pilot_v2.yaml --pair qwen2.5-0.5b --member rl
    # smoke test: 2 questions per set, 2 samples, custom output dir
    python -m src.eval.run_pilot --config configs/pilot_v2.yaml --member base --limit 2 --n 2 --out /tmp/x
"""

import argparse
import json
import platform
import threading
import time
from pathlib import Path

import yaml

from src.eval.prompts import build_prompt, load_templates, stop_sequences

ROOT = Path(__file__).resolve().parents[2]


class GpuMemPoller(threading.Thread):
    """Polls device-level used GPU memory (NVML) and keeps the peak.

    Device level, because per-process memory is not reported under WSL2. It
    includes what vLLM pre-allocates for the KV cache (gpu_memory_utilization)."""

    def __init__(self, interval: float = 0.1):
        super().__init__(daemon=True)
        import pynvml

        pynvml.nvmlInit()
        self._nvml = pynvml
        self._handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        self.interval = interval
        self.baseline_mib = self.used_mib()
        self.peak_mib = self.baseline_mib
        self._stop_event = threading.Event()

    def used_mib(self) -> int:
        return self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used // 2**20

    def run(self) -> None:
        while not self._stop_event.is_set():
            self.peak_mib = max(self.peak_mib, self.used_mib())
            time.sleep(self.interval)

    def stop(self) -> None:
        self._stop_event.set()
        self.join()


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def condition_template(pair_template: str, spec: dict) -> str:
    """Template name for one condition: the pair's training template ("plain",
    default; pilot v1 had no variants) or its \\boxed{} variant ("boxed")."""
    variant = spec.get("variant", "plain")
    if variant == "plain":
        return pair_template
    if variant == "boxed":
        return load_templates("en")[pair_template]["boxed_variant"]
    raise ValueError(f"unknown variant: {variant}")


def load_config(path: str, pair: str | None) -> tuple[dict, str, dict, Path]:
    """(config, pair name, pair spec from configs/models.yaml, default out dir)."""
    cfg = yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))
    pair = pair or cfg["model_pair"]
    spec = yaml.safe_load((ROOT / "configs" / "models.yaml").read_text(encoding="utf-8"))["pairs"][pair]
    return cfg, pair, spec, ROOT / cfg["out_dir"].replace("{pair}", pair)


def build_jobs(cfg: dict, pair_template: str, limit: int | None) -> dict[str, tuple[str, list[tuple[dict, str]]]]:
    """condition -> (template, list of (item, prompt))."""
    sets = {name: read_jsonl(ROOT / path) for name, path in cfg["data"].items()}
    if limit:
        sets = {name: items[:limit] for name, items in sets.items()}
    jobs = {}
    for cond, spec in cfg["conditions"].items():
        template = condition_template(pair_template, spec)
        jobs[cond] = (template, [
            (item, build_prompt(template, spec["template_lang"], item[f"question_{spec['question_lang']}"]))
            for set_name in spec["sets"]
            for item in sets[set_name]
        ])
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--member", required=True, choices=["base", "rl"])
    parser.add_argument("--pair", help="model pair in configs/models.yaml (default: model_pair in config)")
    parser.add_argument("--out", help="output dir (default: out_dir in config)")
    parser.add_argument("--limit", type=int, help="questions per set (smoke test)")
    parser.add_argument("--n", type=int, help="samples per question (default: config)")
    args = parser.parse_args()

    cfg, pair_name, pair, default_out = load_config(args.config, args.pair)
    member = pair[args.member]
    template = pair["prompt_template"]
    out = Path(args.out) if args.out else default_out
    out.mkdir(parents=True, exist_ok=True)
    n = args.n or cfg["sampling"]["n"]
    jobs = build_jobs(cfg, template, args.limit)

    poller = GpuMemPoller()
    poller.start()

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    t0 = time.perf_counter()
    llm = LLM(model=member["repo"], revision=member["revision"], dtype=pair["run_dtype"],
              seed=cfg["seed"], **cfg["engine"])
    load_s = time.perf_counter() - t0

    s = cfg["sampling"]

    def params_for(t: str) -> SamplingParams:
        return SamplingParams(n=n, temperature=s["temperature"], top_p=s["top_p"],
                              max_tokens=s["max_tokens"], stop=stop_sequences(t))

    # Warm-up so the first timed condition does not pay one-off start-up costs.
    llm.generate([build_prompt(template, "en", "1 + 1 = ?")] * 8, SamplingParams(max_tokens=32))

    per_condition = {}
    with open(out / f"samples_{args.member}.jsonl", "w", encoding="utf-8") as f:
        for cond, (cond_template, cond_jobs) in jobs.items():
            spec = cfg["conditions"][cond]
            t0 = time.perf_counter()
            outputs = llm.generate([prompt for _, prompt in cond_jobs], params_for(cond_template))
            seconds = time.perf_counter() - t0
            gen_tokens = 0
            for (item, prompt), result in zip(cond_jobs, outputs):
                for idx, comp in enumerate(result.outputs):
                    gen_tokens += len(comp.token_ids)
                    f.write(json.dumps({
                        "pair": pair_name, "member": args.member, "condition": cond, "template": cond_template,
                        "question_lang": spec["question_lang"], "template_lang": spec["template_lang"],
                        "item_id": item["id"], "set": item["set"], "sample_idx": idx,
                        "prompt_tokens": len(result.prompt_token_ids),
                        "n_tokens": len(comp.token_ids), "finish_reason": comp.finish_reason,
                        # None = end-of-sequence token; else the stop string that matched
                        "stop_reason": comp.stop_reason,
                        "text": comp.text,
                    }, ensure_ascii=False) + "\n")
            per_condition[cond] = {
                "template": cond_template, "prompts": len(cond_jobs), "samples": len(cond_jobs) * n,
                "generated_tokens": gen_tokens, "seconds": round(seconds, 2),
                "tokens_per_second": round(gen_tokens / seconds, 1),
            }
            print(f"[{args.member}] {cond}: {per_condition[cond]}", flush=True)

    poller.stop()
    total_tokens = sum(c["generated_tokens"] for c in per_condition.values())
    total_seconds = sum(c["seconds"] for c in per_condition.values())
    timing = {
        "pair": pair_name, "member": args.member, "repo": member["repo"], "revision": member["revision"],
        "template": template, "n": n, "limit": args.limit,
        "sampling": {**s, "n": n, "stop": stop_sequences(template)}, "engine": cfg["engine"],
        "dtype": pair["run_dtype"], "seed": cfg["seed"],
        "load_seconds": round(load_s, 1),
        "per_condition": per_condition,
        "overall": {"generated_tokens": total_tokens, "seconds": round(total_seconds, 2),
                    "tokens_per_second": round(total_tokens / total_seconds, 1)},
        "gpu_memory_mib": {"baseline_before_load": poller.baseline_mib, "peak_device": poller.peak_mib,
                           "peak_above_baseline": poller.peak_mib - poller.baseline_mib,
                           "total": torch.cuda.get_device_properties(0).total_memory // 2**20},
        "versions": {"python": platform.python_version(), "torch": torch.__version__, "vllm": vllm.__version__},
        "gpu": torch.cuda.get_device_name(0),
    }
    (out / f"timing_{args.member}.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    print(json.dumps(timing["overall"] | {"gpu_memory_mib": timing["gpu_memory_mib"]}), flush=True)


if __name__ == "__main__":
    main()
