"""\\boxed{{}} or \\boxed{}: which qwen-boxed prompt reproduces the authors' result?

Decision 2026-12-07. SimpleRL-Zoo trained Qwen-2.5-7B on prompts containing the
literal text "\\boxed{{}}": all 8523 rows of SimpleRL-Zoo-Data
simplelr_qwen_level3to5 have it, and the training code feeds the text as is
(verl/utils/dataset/rl_dataset.py L144, chat template not applied). Their
evaluation code writes the same template with "\\boxed{{}}" but fills it with
str.format, so at evaluation the model saw "\\boxed{}". The two forms are
different tokens ("{{", "}}", "." vs "{}."). We keep the form that reproduces
the authors' English result on a 100-question MATH-500 subset, and use it for
base/RL and TR/EN alike.

Reference (arXiv 2503.18892, main results table): Qwen-2.5-7B-SimpleRL-Zoo,
MATH500 = 78.2 (temperature 1.0, top_p 0.95, one sample, up to 16K tokens).

Needs Kaggle (2 x T4, fp16, tensor parallel 2): 7B does not fit the laptop.

Usage:
    python -m src.eval.boxed_template_check --out /kaggle/working/boxed_check
    python -m src.eval.boxed_template_check --out /tmp/x --n-questions 5 --samples 1  # smoke test
"""

import argparse
import json
import platform
import random
import time
from importlib.metadata import version
from pathlib import Path

from src.eval.prompts import load_templates

MODELS = {
    "rl": ("hkust-nlp/Qwen-2.5-7B-SimpleRL-Zoo", "d630142f26acc8adf8051298cba8023232169d56"),
    "base": ("Qwen/Qwen2.5-7B", "d149729398750b98c0af14eb82c78cfe92750796"),
}
MATH500 = ("HuggingFaceH4/MATH-500", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be")
PAPER_MATH500 = {"rl": 78.2, "base": 64.6}  # base row of the paper is greedy decoding


def prompts_by_variant() -> dict[str, str]:
    """'eval' = what the eval code renders; 'train' = the training-data literal."""
    text = load_templates("en")["qwen-boxed"]["text"]
    assert text.count("\\boxed{}") == 1
    return {"eval": text, "train": text.replace("\\boxed{}", "\\boxed{{}}")}


def load_math500(n: int, seed: int) -> list[dict]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(MATH500[0], "test.jsonl", repo_type="dataset", revision=MATH500[1])
    rows = [json.loads(line) for line in open(path, encoding="utf-8")]
    return sorted(random.Random(seed).sample(rows, n), key=lambda r: r["unique_id"])


def bootstrap_ci(per_q: list[float], seed: int = 0, reps: int = 10000) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(per_q, k=len(per_q))) / len(per_q) for _ in range(reps))
    return means[int(0.025 * reps)], means[int(0.975 * reps)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--member", default="rl", choices=list(MODELS))
    parser.add_argument("--n-questions", type=int, default=100)
    parser.add_argument("--samples", type=int, default=4, help="samples per question and variant")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--tp", type=int, default=2, help="tensor parallel size (Kaggle: 2 x T4)")
    parser.add_argument("--dtype", default="float16", help="T4 has no bfloat16")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--model-override", nargs=2, metavar=("REPO", "REVISION"),
                        help="code-path test with a small model (e.g. on the laptop); not a result")
    args = parser.parse_args()

    from math_verify import parse, verify
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    questions = load_math500(args.n_questions, args.seed)
    variants = prompts_by_variant()
    jobs = [(v, q, tmpl.replace("{question}", q["problem"])) for v, tmpl in variants.items() for q in questions]

    repo, rev = args.model_override or MODELS[args.member]
    t0 = time.perf_counter()
    llm = LLM(model=repo, revision=rev, dtype=args.dtype, tensor_parallel_size=args.tp, seed=args.seed,
              max_model_len=args.max_tokens + 1024, gpu_memory_utilization=args.gpu_memory_utilization)
    load_s = time.perf_counter() - t0
    spec = load_templates("en")["qwen-boxed"]
    params = SamplingParams(n=args.samples, temperature=1.0, top_p=0.95, max_tokens=args.max_tokens,
                            stop=spec["stop"], stop_token_ids=spec["stop_token_ids"])
    t0 = time.perf_counter()
    results = llm.generate([p for _, _, p in jobs], params)
    gen_s = time.perf_counter() - t0

    per_q = {v: {} for v in variants}
    stats = {v: {"tokens": 0, "truncated": 0, "boxed": 0, "samples": 0} for v in variants}
    with open(out / f"samples_{args.member}.jsonl", "w", encoding="utf-8") as f:
        for (variant, q, prompt), res in zip(jobs, results):
            gold = parse(f"${q['answer']}$")
            scores = []
            for idx, comp in enumerate(res.outputs):
                ok = bool(verify(gold, parse(comp.text)))
                scores.append(ok)
                st = stats[variant]
                st["samples"] += 1
                st["tokens"] += len(comp.token_ids)
                st["truncated"] += comp.finish_reason == "length"
                st["boxed"] += "\\boxed{" in comp.text
                f.write(json.dumps({"variant": variant, "unique_id": q["unique_id"], "level": q["level"],
                                    "sample_idx": idx, "prompt_tokens": len(res.prompt_token_ids),
                                    "n_tokens": len(comp.token_ids), "finish_reason": comp.finish_reason,
                                    "stop_reason": comp.stop_reason,
                                    "gold": q["answer"], "correct": ok, "text": comp.text}, ensure_ascii=False) + "\n")
            per_q[variant][q["unique_id"]] = sum(scores) / len(scores)

    ref = PAPER_MATH500[args.member]
    summary = {"member": args.member, "repo": repo, "revision": rev, "math500": MATH500,
               "n_questions": args.n_questions, "samples": args.samples, "max_tokens": args.max_tokens,
               "dtype": args.dtype, "seed": args.seed, "paper_math500": ref,
               "sampling": {"temperature": 1.0, "top_p": 0.95, "stop": spec["stop"],
                            "stop_token_ids": spec["stop_token_ids"]},
               "variants": {}}
    for v in variants:
        scores = list(per_q[v].values())
        lo, hi = bootstrap_ci(scores, args.seed)
        st = stats[v]
        summary["variants"][v] = {
            "accuracy": round(100 * sum(scores) / len(scores), 1), "ci95": [round(100 * lo, 1), round(100 * hi, 1)],
            "paper_in_ci": 100 * lo <= ref <= 100 * hi,
            "mean_tokens": round(st["tokens"] / st["samples"], 1),
            "truncated_rate": round(st["truncated"] / st["samples"], 4),
            "boxed_rate": round(st["boxed"] / st["samples"], 4)}
    diff = [per_q["train"][k] - per_q["eval"][k] for k in per_q["eval"]]
    lo, hi = bootstrap_ci(diff, args.seed)
    summary["train_minus_eval"] = {"points": round(100 * sum(diff) / len(diff), 1), "ci95": [round(100 * lo, 1), round(100 * hi, 1)]}
    summary["timing"] = {"load_seconds": round(load_s, 1), "generate_seconds": round(gen_s, 1)}
    summary["versions"] = {"python": platform.python_version(), "torch": torch.__version__, "vllm": vllm.__version__,
                           "math_verify": version("math-verify"), "cuda_runtime": torch.version.cuda,
                           "gpu": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    (out / f"summary_{args.member}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
