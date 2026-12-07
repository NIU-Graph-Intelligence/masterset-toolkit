"""Configuration settings for Semantic-Factorizer"""

import os
import uuid
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # dotenv is optional
    pass


class Config:
    """Configuration class for Semantic-Factorizer"""

    # Same root convention as the other toolkit packages: set ROOT_DIR in .env
    ROOT_DIR = Path(os.getenv("ROOT_DIR", "/home/ratul/mustcite/"))

    # =========================================================
    # Input: paper metadata, same layout as dataframe_builder:
    #   ROOT_DIR/data/metadata/<conf>/<conf>_<year>.json
    # (one JSON list per conference-year)
    # =========================================================
    METADATA_BASE = ROOT_DIR / "data/metadata"

    # =========================================================
    # Output: one factorization JSON per paper
    # ROOT_DIR/data/semantic_factors/<conf>/<year>/<paper_id>.json
    # paper_id is the SAME deterministic UUID5 as dataframe_builder,
    # so outputs join 1:1 with all_papers.parquet.
    # =========================================================
    OUTPUT_BASE = ROOT_DIR / "data/semantic_factors"

    # Namespace UUID for deterministic paper ID generation — MUST match
    # dataframe_builder (fixed, never change this).
    _FALLBACK_NAMESPACE = "f47ac10b-58cc-4372-a567-0d02b2c3d479"
    PAPER_UUID_NAMESPACE = uuid.UUID(
        os.environ.get("PAPER_UUID_NAMESPACE", _FALLBACK_NAMESPACE))

    # =========================================================
    # Prompt version — recorded in every output JSON so a later
    # prompt revision can be told apart from v1 outputs.
    # =========================================================
    PROMPT_VERSION = "v1"

    # =========================================================
    # Models. --model <alias> picks the alias; the alias fixes
    # both the backend path and the HF repo id.
    #
    #   gpt_oss_120b  -> vLLM OpenAI SERVER path (Harmony parser
    #                    runs server-side; content = clean JSON).
    #                    Same request path as run_on_prompts
    #                    --backend vllm.
    #   gemma_4_31b   -> OFFLINE in-process vllm.LLM engine, the
    #                    same path as run_on_prompts --backend
    #                    gemma (no server; system role folded
    #                    into the user turn).
    # =========================================================
    MODEL_ALIASES = {
        "gpt_oss_120b": ("server", "openai/gpt-oss-120b"),
        "gemma_4_31b":  ("offline", "google/gemma-4-31B-it"),
    }
    MODEL = "gemma_4_31b"  # default

    # =========================================================
    # Run limits / resume
    # =========================================================
    MAX_PAPERS = None            # cap papers considered this run (None = all)
    MAX_ATTEMPTS_PER_PAPER = 5   # stop queueing a paper after N failed attempts
                                 # (--retry-exhausted bypasses for one run)

    # =========================================================
    # Progress checkpoints: after every N successful JSON
    # creations, print completion % of the run + elapsed time
    # (+ rate and ETA) and flush the progress file.
    # =========================================================
    CHECKPOINT_EVERY = 500

    # =========================================================
    # gpt-oss server-path client settings
    # (mirrors run_on_prompts vllm backend / judge_selection)
    # Start the server first:
    #   vllm serve openai/gpt-oss-120b --tensor-parallel-size 1 \
    #     --gpu-memory-utilization 0.90 --max-model-len 8192 --port 8000
    # =========================================================
    VLLM_BASE_URL = os.environ.get("LOCAL_OPENAI_BASE_URL", "http://localhost:8000/v1")
    VLLM_API_KEY = os.environ.get("LOCAL_OPENAI_API_KEY", "EMPTY")  # ignored by vLLM
    VLLM_CONCURRENCY = int(os.environ.get("VLLM_CONCURRENCY", "64"))
    VLLM_MAX_OUTPUT_TOKENS = 2048       # JSON needs headroom (digit tasks used 4)
    VLLM_REASONING_EFFORT = "low"       # Harmony level, matches validated config

    # =========================================================
    # Gemma offline-engine settings
    # (mirrors run_on_prompts gemma backend / judge_selection)
    # =========================================================
    GEMMA_GPUS = int(os.environ.get("GEMMA_GPUS", "1"))
    GEMMA_MAX_MODEL_LEN = int(os.environ.get("GEMMA_MAX_MODEL_LEN", "8192"))
    GEMMA_GPU_MEM_UTIL = float(os.environ.get("GEMMA_GPU_MEM_UTIL", "0.9"))
    GEMMA_MAX_OUTPUT_TOKENS = int(os.environ.get("GEMMA_MAX_OUTPUT_TOKENS", "2048"))
    # Prompts per LLM.chat() call. IMPORTANT: results (and therefore JSON
    # writes + [checkpoint] lines) only appear after a chunk COMPLETES —
    # LLM.chat() blocks for the whole chunk. 250 keeps GPU utilisation high
    # while flushing JSONs to disk every few minutes, so a killed run loses
    # at most one chunk. Raise via env/flag if you prefer bigger batches.
    GEMMA_CHUNK_SIZE = int(os.environ.get("GEMMA_CHUNK_SIZE", "250"))
    GEMMA_QUANTIZATION = os.environ.get("GEMMA_QUANTIZATION", "") or None
    GEMMA_MAX_NUM_SEQS = int(os.environ.get("GEMMA_MAX_NUM_SEQS", "0")) or None

    # =========================================================
    # Supported conferences
    # =========================================================
    CONFERENCES = [
        "aaai", "acl", "aistats", "colt", "cvpr",
        "eccv", "emnlp", "iccv", "iclr", "icml",
        "ijcai", "jmlr", "naacl", "neurips", "uai",
    ]

    # =========================================================
    # Directory helpers
    # =========================================================
    @classmethod
    def get_metadata_dir(cls, conference: str, year=None):
        if year:
            return cls.METADATA_BASE / conference / str(year)
        return cls.METADATA_BASE / conference

    @classmethod
    def get_output_dir(cls, conference: str, year=None):
        if year:
            return cls.OUTPUT_BASE / conference / str(year)
        return cls.OUTPUT_BASE / conference

    @classmethod
    def validate_conference(cls, conference: str) -> bool:
        return conference.lower() in cls.CONFERENCES

    def resolve_model(self):
        """Return (backend, hf_model_id) for the configured MODEL.

        MODEL may be an alias from MODEL_ALIASES, or a raw HF repo id —
        raw ids run on the offline engine unless they contain 'gpt-oss'
        (which needs the server's Harmony parser)."""
        alias = (self.MODEL or "").lower()
        if alias in self.MODEL_ALIASES:
            return self.MODEL_ALIASES[alias]
        if "gpt-oss" in alias:
            return ("server", self.MODEL)
        return ("offline", self.MODEL)
