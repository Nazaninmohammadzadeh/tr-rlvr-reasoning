"""Environment smoke test for the laptop (WSL2) setup.

1. PyTorch: CUDA is available, prints GPU name/memory, runs a small matmul.
2. vLLM: loads a small model and generates a short greedy completion.

Usage:
    python scripts/check_env.py
    python scripts/check_env.py --model Qwen/Qwen2.5-0.5B --gpu-mem 0.6 --no-eager
"""

import argparse
import platform
import sys
import time


def check_torch() -> None:
    import torch

    print(f"python       : {platform.python_version()}")
    print(f"torch        : {torch.__version__} (built for CUDA {torch.version.cuda})")
    if not torch.cuda.is_available():
        sys.exit("FAIL: torch.cuda.is_available() is False")
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    print(f"gpu          : {props.name} (compute capability {props.major}.{props.minor})")
    print(f"gpu memory   : {free / 2**30:.2f} GiB free / {total / 2**30:.2f} GiB total")
    print(f"bf16 support : {torch.cuda.is_bf16_supported()}")
    x = torch.randn(2048, 2048, device="cuda")
    torch.cuda.synchronize()
    print(f"matmul test  : ok (checksum {(x @ x).float().abs().mean().item():.3f})")


def check_vllm(model: str, gpu_mem: float, eager: bool) -> None:
    import vllm
    from vllm import LLM, SamplingParams

    print(f"vllm         : {vllm.__version__}")
    t0 = time.perf_counter()
    llm = LLM(
        model=model,
        gpu_memory_utilization=gpu_mem,
        max_model_len=2048,
        enforce_eager=eager,
        seed=0,
    )
    print(f"model load   : {time.perf_counter() - t0:.1f} s ({model}, eager={eager})")

    prompts = [
        "The capital of Turkey is",
        "Türkiye'nin başkenti",
    ]
    params = SamplingParams(temperature=0.0, max_tokens=40)
    t0 = time.perf_counter()
    outputs = llm.generate(prompts, params)
    elapsed = time.perf_counter() - t0
    n_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)

    for o in outputs:
        print(f"\n--- prompt: {o.prompt!r}\n{o.prompt}{o.outputs[0].text}")
    print(f"\ngenerated    : {n_tokens} tokens in {elapsed:.2f} s ({n_tokens / elapsed:.1f} tok/s, batch of {len(prompts)})")
    if n_tokens == 0:
        sys.exit("FAIL: vLLM generated no tokens")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B")
    # Windows itself keeps ~0.7 GB of the 8 GB GPU, so vLLM's default of 0.9 may not fit.
    parser.add_argument("--gpu-mem", type=float, default=0.6, help="vLLM gpu_memory_utilization")
    parser.add_argument("--no-eager", action="store_true", help="enable torch.compile + CUDA graphs")
    parser.add_argument("--skip-vllm", action="store_true")
    args = parser.parse_args()

    print("== PyTorch ==")
    check_torch()
    if not args.skip_vllm:
        print("\n== vLLM ==")
        check_vllm(args.model, args.gpu_mem, eager=not args.no_eager)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
