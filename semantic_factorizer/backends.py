"""Model backends.

Two paths, both ported from run_on_prompts so the settings that affect outputs
are identical to the validated configurations:

  GptOssServerBackend  — vLLM OpenAI-compatible SERVER path (gpt-oss-120b).
      The server runs the Harmony reasoning parser, so message.content is the
      CLEAN final answer (here: the JSON object). temperature 0.0,
      reasoning_effort "low", ThreadPoolExecutor concurrency.
      Start the server first:
        vllm serve openai/gpt-oss-120b --tensor-parallel-size 1 \
          --gpu-memory-utilization 0.90 --max-model-len 8192 --port 8000

  OfflineVllmBackend   — in-process vllm.LLM engine (Gemma 4 31B and other
      open-weight models). temperature 0.0, chunked LLM.chat() batching,
      Gemma's [SYSTEM] block folded into the [USER] turn (Gemma's chat
      template raises "System role not supported"), reasoning-preamble
      stripper kept as a no-op safety net for other model families.

Both expose:
    iter_generate(requests) -> Iterator[(index, text_or_None)]
where `requests` is a list of message lists and results stream back as each
completes (order not guaranteed for the server path). A failed item yields
None so the caller can record the attempt and retry on a later run.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Iterator, List, Optional, Tuple

from .config import Config

logger = logging.getLogger(__name__)

Messages = List[Dict[str, str]]


def _is_gemma(model_id: str) -> bool:
    m = (model_id or "").lower()
    return "/gemma-" in m or m.startswith("gemma-") or "google/gemma" in m


def _strip_reasoning(raw: str) -> str:
    """Strip a reasoning preamble (gpt-oss 'assistantfinal', R1 '</think>').
    No-op for Gemma; kept so the offline backend stays a drop-in for any
    local open-weight model."""
    if not raw:
        return raw
    marker = "assistantfinal"
    idx = raw.lower().rfind(marker)
    if idx != -1:
        return raw[idx + len(marker):].strip()
    idx = raw.lower().rfind("</think>")
    if idx != -1:
        return raw[idx + len("</think>"):].strip()
    return raw


class GptOssServerBackend:
    """OpenAI-client path against a local vLLM server (gpt-oss-120b)."""

    def __init__(self, config: Config, model_id: str):
        self.config = config
        self.model_id = model_id
        from openai import OpenAI  # lazy import
        self._client = OpenAI(base_url=config.VLLM_BASE_URL,
                              api_key=config.VLLM_API_KEY)
        self._concurrency = int(config.VLLM_CONCURRENCY)

    def describe(self) -> str:
        return (f"vLLM server @ {self.config.VLLM_BASE_URL}  |  "
                f"effort {self.config.VLLM_REASONING_EFFORT}  |  "
                f"max_tokens {self.config.VLLM_MAX_OUTPUT_TOKENS}  |  "
                f"concurrency {self._concurrency}")

    def _one(self, messages: Messages) -> str:
        effort = (self.config.VLLM_REASONING_EFFORT or "").lower()
        send_effort = effort and effort != "none" and "gpt-oss" in self.model_id.lower()
        variants: List[dict] = []
        if send_effort:
            variants.append({"reasoning_effort": effort})
        variants.append({})
        last_exc: Optional[Exception] = None
        for i, extra in enumerate(variants):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model_id,
                    messages=messages,
                    temperature=0.0,
                    max_tokens=self.config.VLLM_MAX_OUTPUT_TOKENS,
                    **extra,
                )
                if i > 0 and send_effort:
                    logger.warning("reasoning_effort=%r rejected; used server "
                                   "default for one call", effort)
                if not resp.choices:
                    raise RuntimeError("no choices in response")
                msg = resp.choices[0].message
                content = (getattr(msg, "content", None) or "").strip()
                if not content:
                    content = (getattr(msg, "reasoning_content", None)
                               or getattr(msg, "reasoning", None) or "").strip()
                return content
            except Exception as e:  # noqa: BLE001
                last_exc = e
                continue
        raise last_exc  # type: ignore[misc]

    def iter_generate(self, requests: List[Messages]
                      ) -> Iterator[Tuple[int, Optional[str]]]:
        with ThreadPoolExecutor(max_workers=self._concurrency) as pool:
            futures = {pool.submit(self._one, msgs): i
                       for i, msgs in enumerate(requests)}
            for fut in as_completed(futures):
                idx = futures[fut]
                try:
                    yield idx, fut.result()
                except Exception as e:  # noqa: BLE001
                    logger.warning("request %d failed: %s", idx, e)
                    yield idx, None


class OfflineVllmBackend:
    """In-process vllm.LLM engine (Gemma 4 31B path)."""

    # Class-level engine cache — the engine is heavy (~30 s+ load), so one
    # engine per model id is reused across conference/year loops.
    _llm = None
    _llm_model_id: Optional[str] = None
    _sampling = None

    def __init__(self, config: Config, model_id: str):
        self.config = config
        self.model_id = model_id

    def describe(self) -> str:
        return (f"offline vLLM engine  |  tp={self.config.GEMMA_GPUS}  |  "
                f"max_model_len {self.config.GEMMA_MAX_MODEL_LEN}  |  "
                f"max_tokens {self.config.GEMMA_MAX_OUTPUT_TOKENS}  |  "
                f"chunk {self.config.GEMMA_CHUNK_SIZE:,}"
                + ("  |  system-role folded into user turn"
                   if _is_gemma(self.model_id) else ""))

    def _prepare(self, messages: Messages) -> Messages:
        system_text = ""
        user_text = ""
        for msg in messages:
            if msg.get("role") == "system":
                system_text = msg.get("content", "")
            else:
                user_text = msg.get("content", "")
        if _is_gemma(self.model_id):
            combined = (f"{system_text}\n\n{user_text}"
                        if system_text else user_text)
            return [{"role": "user", "content": combined}]
        out: Messages = []
        if system_text:
            out.append({"role": "system", "content": system_text})
        out.append({"role": "user", "content": user_text})
        return out

    def _ensure_loaded(self) -> None:
        cls = OfflineVllmBackend
        if cls._llm is not None and cls._llm_model_id == self.model_id:
            return
        if cls._llm is not None:
            print(f"  [offline] Switching model {cls._llm_model_id!r} -> "
                  f"{self.model_id!r}; reloading the vLLM engine.")
            cls._llm = None
            cls._llm_model_id = None

        from vllm import LLM, SamplingParams  # heavy import

        kw = dict(
            model=self.model_id,
            tensor_parallel_size=int(self.config.GEMMA_GPUS),
            gpu_memory_utilization=float(self.config.GEMMA_GPU_MEM_UTIL),
            max_model_len=int(self.config.GEMMA_MAX_MODEL_LEN),
            trust_remote_code=True,
        )
        if self.config.GEMMA_QUANTIZATION:
            kw["quantization"] = self.config.GEMMA_QUANTIZATION
        if self.config.GEMMA_MAX_NUM_SEQS:
            kw["max_num_seqs"] = int(self.config.GEMMA_MAX_NUM_SEQS)

        print(f"  [offline] Loading {self.model_id}  "
              f"(tp={kw['tensor_parallel_size']}, "
              f"max_model_len={kw['max_model_len']}, "
              f"gpu_mem_util={kw['gpu_memory_utilization']}) — takes ~30 s+.")
        cls._llm = LLM(**kw)
        cls._llm_model_id = self.model_id
        cls._sampling = SamplingParams(
            temperature=0.0,
            max_tokens=int(self.config.GEMMA_MAX_OUTPUT_TOKENS),
        )

    def iter_generate(self, requests: List[Messages]
                      ) -> Iterator[Tuple[int, Optional[str]]]:
        self._ensure_loaded()
        chunk_size = max(1, int(self.config.GEMMA_CHUNK_SIZE))
        for start in range(0, len(requests), chunk_size):
            chunk = requests[start:start + chunk_size]
            conversations = [self._prepare(m) for m in chunk]
            try:
                outputs = OfflineVllmBackend._llm.chat(
                    messages=conversations,
                    sampling_params=OfflineVllmBackend._sampling,
                )
            except Exception as e:  # noqa: BLE001
                logger.error("chunk failed (%d items): %s", len(chunk), e)
                for i in range(len(chunk)):
                    yield start + i, None
                continue
            for i, out in enumerate(outputs):
                raw = ""
                try:
                    if out.outputs:
                        raw = (out.outputs[0].text or "").strip()
                        if not raw:
                            raw = (getattr(out.outputs[0], "reasoning_content", None)
                                   or getattr(out.outputs[0], "reasoning", None)
                                   or "").strip()
                except Exception:  # noqa: BLE001
                    raw = ""
                yield start + i, (_strip_reasoning(raw) or None)


def make_backend(config: Config):
    """Instantiate the backend implied by config.MODEL."""
    backend_kind, model_id = config.resolve_model()
    if backend_kind == "server":
        return GptOssServerBackend(config, model_id)
    return OfflineVllmBackend(config, model_id)
