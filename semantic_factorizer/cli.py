"""Command-line interface for Semantic-Factorizer"""

import sys
from typing import List, Optional, Tuple

from .config import Config
from .processor import SemanticFactorizerProcessor


def _extract_flag_with_value(args: List[str], flag: str) -> Tuple[List[str], Optional[str]]:
    """Pop `--flag VALUE` from args if present; return (new_args, value or None)."""
    if flag not in args:
        return args, None
    idx = args.index(flag)
    if idx + 1 >= len(args):
        print(f"Error: {flag} requires a value")
        sys.exit(1)
    value = args[idx + 1]
    new_args = args[:idx] + args[idx + 2:]
    return new_args, value


def _extract_boolean_flag(args: List[str], flag: str) -> Tuple[List[str], bool]:
    """Pop a bare `--flag` from args if present; return (new_args, was_present)."""
    if flag in args:
        return [a for a in args if a != flag], True
    return args, False


def parse_arguments(args: List[str]) -> dict:
    """Parse command line arguments.

    Examples:
        python -m semantic_factorizer --model gemma_4_31b aaai
        python -m semantic_factorizer --model gpt_oss_120b aaai 2020 2021
    """
    def _int_flag(name: str) -> Optional[int]:
        nonlocal args
        args, v = _extract_flag_with_value(args, name)
        if v is None:
            return None
        try:
            return int(v)
        except ValueError:
            print(f"Error: {name} requires an integer")
            sys.exit(1)

    def _float_flag(name: str) -> Optional[float]:
        nonlocal args
        args, v = _extract_flag_with_value(args, name)
        if v is None:
            return None
        try:
            return float(v)
        except ValueError:
            print(f"Error: {name} requires a number")
            sys.exit(1)

    args, model = _extract_flag_with_value(args, "--model")
    max_papers = _int_flag("--max-papers")
    max_attempts = _int_flag("--max-attempts")
    args, retry_exhausted = _extract_boolean_flag(args, "--retry-exhausted")
    checkpoint_every = _int_flag("--checkpoint-every")

    # gpt-oss server-path knobs
    args, vllm_base_url = _extract_flag_with_value(args, "--vllm-base-url")
    concurrency = _int_flag("--concurrency")
    vllm_max_output_tokens = _int_flag("--vllm-max-output-tokens")
    args, reasoning_effort = _extract_flag_with_value(args, "--reasoning-effort")

    # offline-engine (gemma) knobs
    gemma_gpus = _int_flag("--gemma-gpus")
    gemma_max_model_len = _int_flag("--gemma-max-model-len")
    gemma_max_output_tokens = _int_flag("--gemma-max-output-tokens")
    gemma_gpu_mem_util = _float_flag("--gemma-gpu-mem-util")
    gemma_chunk_size = _int_flag("--gemma-chunk-size")
    gemma_max_num_seqs = _int_flag("--gemma-max-num-seqs")
    args, gemma_quantization = _extract_flag_with_value(args, "--gemma-quantization")

    # Positional: conference + optional years
    conference: Optional[str] = None
    years: List[int] = []
    if args:
        conference = args[0].lower()
        for arg in args[1:]:
            try:
                years.append(int(arg))
            except ValueError:
                print(f"Warning: '{arg}' is not a valid year, skipping...")

    return {
        "conference": conference,
        "years": years if years else None,
        "model": model,
        "max_papers": max_papers,
        "max_attempts": max_attempts,
        "retry_exhausted": retry_exhausted,
        "checkpoint_every": checkpoint_every,
        "vllm_base_url": vllm_base_url,
        "concurrency": concurrency,
        "vllm_max_output_tokens": vllm_max_output_tokens,
        "reasoning_effort": reasoning_effort,
        "gemma_gpus": gemma_gpus,
        "gemma_max_model_len": gemma_max_model_len,
        "gemma_max_output_tokens": gemma_max_output_tokens,
        "gemma_gpu_mem_util": gemma_gpu_mem_util,
        "gemma_chunk_size": gemma_chunk_size,
        "gemma_max_num_seqs": gemma_max_num_seqs,
        "gemma_quantization": gemma_quantization,
    }


def print_usage():
    config = Config()
    print("=" * 60)
    print("Semantic-Factorizer — Usage")
    print("=" * 60)
    print()
    print("Usage:")
    print("  python -m semantic_factorizer                          # all conferences, all years")
    print("  python -m semantic_factorizer <conf>                   # one conference, all years")
    print("  python -m semantic_factorizer <conf> <y1> [y2] ...     # specific years")
    print()
    print("Model selection:")
    print("  --model gemma_4_31b      google/gemma-4-31B-it via OFFLINE vLLM engine (default, no server)")
    print("  --model gpt_oss_120b     openai/gpt-oss-120b via local vLLM SERVER")
    print("                           Start the server first:")
    print("                             vllm serve openai/gpt-oss-120b --tensor-parallel-size 1 \\")
    print("                               --gpu-memory-utilization 0.90 --max-model-len 8192 --port 8000")
    print("  --model <hf-repo-id>     any open-weight model (offline engine)")
    print()
    print("Run control:")
    print("  --max-papers <n>         cap papers processed this run")
    print("  --max-attempts <n>       per-paper retry ceiling (default 5; 0 = retry forever)")
    print("  --retry-exhausted        ignore the attempt ceiling for this run only")
    print("  --checkpoint-every <n>   report completion % + elapsed time every n")
    print("                           successful JSONs (default 500; 0 disables)")
    print()
    print("gpt-oss server-path flags (--model gpt_oss_120b):")
    print("  --vllm-base-url <url>          server endpoint (default http://localhost:8000/v1)")
    print("  --concurrency <n>              in-flight requests (default 64)")
    print("  --vllm-max-output-tokens <n>   per-call output cap (default 2048)")
    print("  --reasoning-effort <e>         low|medium|high|none (default low)")
    print()
    print("Offline-engine flags (--model gemma_4_31b or raw HF id):")
    print("  --gemma-gpus <n>               tensor_parallel_size (default 1)")
    print("  --gemma-max-model-len <n>      context length (default 8192)")
    print("  --gemma-gpu-mem-util <f>       gpu_memory_utilization (default 0.9)")
    print("  --gemma-max-output-tokens <n>  per-call output cap (default 2048)")
    print("  --gemma-chunk-size <n>         prompts per LLM.chat() call (default 250;")
    print("                                  JSONs are flushed after each chunk — smaller")
    print("                                  = finer resume granularity, bigger = slightly")
    print("                                  better GPU utilisation)")
    print("  --gemma-quantization <q>       awq|fp8|nvfp4|… (unset = auto-detect)")
    print("  --gemma-max-num-seqs <n>       cap concurrent seqs (hybrid models only)")
    print()
    print("Examples:")
    print("  python -m semantic_factorizer --model gemma_4_31b aaai")
    print("  python -m semantic_factorizer --model gpt_oss_120b aaai 2020 2021")
    print("  python -m semantic_factorizer --model gpt_oss_120b --max-papers 200 icml 2025")
    print()
    print("Supported conferences:")
    for i, conf in enumerate(config.CONFERENCES, 1):
        end = "\n" if i % 5 == 0 else ", "
        print(f"  {conf}", end=end)
    print()
    print("Input:")
    print(f"  Metadata : {config.METADATA_BASE}")
    print("Output:")
    print(f"  JSONs    : {config.OUTPUT_BASE}/<conf>/<year>/<paper_id>.json")
    print()
    print("Features:")
    print("  • Paper-level resume — existing output JSONs are skipped; re-run to continue")
    print("  • Invalid/failed responses stay todo and are retried next run (attempt ceiling 5)")
    print("  • Checkpoint every 500 JSONs: completion %, elapsed time, rate, ETA")
    print("  • Atomic writes — a killed run never leaves a half-written JSON")
    print("=" * 60)


def main():
    args = sys.argv[1:]

    if args and args[0] in ("-h", "--help", "help"):
        print_usage()
        return

    try:
        parsed = parse_arguments(args)

        config = Config()
        if parsed["model"]:
            config.MODEL = parsed["model"]
        if parsed["max_papers"] is not None:
            config.MAX_PAPERS = parsed["max_papers"]

        # Attempt ceiling. --retry-exhausted wins for this run.
        if parsed["retry_exhausted"]:
            config.MAX_ATTEMPTS_PER_PAPER = None
        elif parsed["max_attempts"] is not None:
            config.MAX_ATTEMPTS_PER_PAPER = (
                None if parsed["max_attempts"] <= 0 else parsed["max_attempts"])

        if parsed["checkpoint_every"] is not None:
            config.CHECKPOINT_EVERY = max(0, parsed["checkpoint_every"])

        if parsed["vllm_base_url"]:
            config.VLLM_BASE_URL = parsed["vllm_base_url"]
        if parsed["concurrency"] is not None:
            config.VLLM_CONCURRENCY = parsed["concurrency"]
        if parsed["vllm_max_output_tokens"] is not None:
            config.VLLM_MAX_OUTPUT_TOKENS = parsed["vllm_max_output_tokens"]
        if parsed["reasoning_effort"]:
            config.VLLM_REASONING_EFFORT = parsed["reasoning_effort"].lower()

        if parsed["gemma_gpus"] is not None:
            config.GEMMA_GPUS = parsed["gemma_gpus"]
        if parsed["gemma_max_model_len"] is not None:
            config.GEMMA_MAX_MODEL_LEN = parsed["gemma_max_model_len"]
        if parsed["gemma_max_output_tokens"] is not None:
            config.GEMMA_MAX_OUTPUT_TOKENS = parsed["gemma_max_output_tokens"]
        if parsed["gemma_gpu_mem_util"] is not None:
            config.GEMMA_GPU_MEM_UTIL = parsed["gemma_gpu_mem_util"]
        if parsed["gemma_chunk_size"] is not None:
            config.GEMMA_CHUNK_SIZE = max(1, parsed["gemma_chunk_size"])
        if parsed["gemma_max_num_seqs"] is not None:
            config.GEMMA_MAX_NUM_SEQS = parsed["gemma_max_num_seqs"] or None
        if parsed["gemma_quantization"] is not None:
            config.GEMMA_QUANTIZATION = parsed["gemma_quantization"] or None

        processor = SemanticFactorizerProcessor(config=config)

        conference = parsed["conference"]
        years = parsed["years"]

        if conference is None and years is None:
            processor.process_all()
        elif conference:
            processor.process_conference(conference, years)
        else:
            print_usage()

    except KeyboardInterrupt:
        print("\n\nProcessing interrupted by user.")
        print("Progress has been saved. Re-run the same command to resume.")
        sys.exit(0)
    except Exception as e:  # noqa: BLE001
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
