# Semantic-Factorizer

Decomposes each paper's **title + abstract** into a structured facet JSON
(semantic factorization): `paper_type`, `task`, `method`, `datasets_benchmarks`,
`key_terms`, `expected_baselines`, `contribution_summary`. One JSON per paper.

## How the released facets were produced

Everything in `semantic_factors/` (166,794 JSONs, all 15 conferences) came
from **one configuration**, and every output JSON records it
(`"model": "google/gemma-4-31B-it"`, `"prompt_version": "v1"`):

| Item | Value |
|---|---|
| Input | The **raw metadata JSON files** (`metadata/<conf>/<conf>_<year>.json`), read directly. **Not** the dataframe / `all_papers.parquet`. Every paper with a non-empty title and abstract is processed. The outputs join to the dataframe on `paper_id` (same UUID5). |
| Prompt | **v1**, `prompts.py`: `SYSTEM_PROMPT` (task definition, 7-field schema, grounding and output rules, **2 few-shot examples**) + `USER_TEMPLATE` |
| Title/abstract insertion | `USER_TEMPLATE` = `Title: {title}\nYear: {year}\nAbstract: {abstract}\n\nJSON:`. Title and abstract are `.strip()`ped and otherwise verbatim (no truncation or cleaning). `year` is the paper-level year from the metadata. |
| Message layout | Gemma's chat template has no system role, so the system prompt and user message are joined as `SYSTEM_PROMPT + "\n\n" + user message` and sent as **one user turn** (`backends.py`, `OfflineVllmBackend._prepare`). vLLM's `LLM.chat()` applies the model's chat template. |
| Model / runtime | `google/gemma-4-31B-it`, offline in-process vLLM engine (`--model gemma_4_31b`), tensor_parallel 1, `max_model_len` 8192, gpu_mem_util 0.9, no quantization |
| Sampling | `temperature = 0.0` (greedy), `max_tokens = 2048`, everything else at the vLLM defaults |
| JSON / structured output | **Not used**: no guided decoding, no `response_format`, no JSON mode. The prompt asks for bare JSON, then `schema.py` takes the first `{...}` object (removing any markdown fences) and validates it: all 7 keys, a valid `paper_type`, correct types, `key_terms` ≥ 3. An invalid response is not written and is retried in a later run, up to 5 attempts per paper. |

The `gpt_oss_120b` server path below exists in the code but was **not** used
for the released facets.

**Prompt versions:** only v1 exists. There is no v2 prompt, and none was run.

## Setup

```bash
pip install vllm openai tqdm python-dotenv
export ROOT_DIR=/path/to/mustcite/   # or set ROOT_DIR in .env (same convention as the other toolkit packages)
```

Input : `$ROOT_DIR/data/metadata/<conf>/<conf>_<year>.json` (same layout as
dataframe_builder — one JSON list per conference-year)
Output: `$ROOT_DIR/data/semantic_factors/<conf>/<year>/<paper_id>.json`

`paper_id` is the **same deterministic UUID5** as dataframe_builder (namespace
`PAPER_UUID_NAMESPACE`, key `title|venue|year|original_id`), so outputs join
1:1 with `all_papers.parquet` on `paper_id`. Note: papers are NOT filtered on
`pdf_path`/citation contexts — every paper with title+abstract gets a JSON
(a superset of the dataframe; the join ignores extras).

## Usage

```bash
# One conference, all years (default model: gemma_4_31b)
python -m semantic_factorizer aaai

# Specific years
python -m semantic_factorizer --model gemma_4_31b aaai 2020 2021

# gpt-oss-120b (vLLM server path — start the server first, see below)
python -m semantic_factorizer --model gpt_oss_120b aaai

# All conferences, all years
python -m semantic_factorizer

# Help / full flag list
python -m semantic_factorizer --help


CUDA_VISIBLE_DEVICES=0 nohup python -m semantic_factorizer --model gemma_4_31b naacl > not_needed_anymore/logs/logs_factoring_2/naacl.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup python -m semantic_factorizer --model gemma_4_31b neurips > not_needed_anymore/logs/logs_factoring_2/neurips.log 2>&1 &

```



### Models

| `--model` | Backend | Notes |
|---|---|---|
| `gemma_4_31b` (default) | **offline** in-process vLLM engine | No server. System block folded into user turn (Gemma has no system role). |
| `gpt_oss_120b` | local vLLM **server** | Harmony parser runs server-side → clean JSON in `content`. Start first: `vllm serve openai/gpt-oss-120b --tensor-parallel-size 1 --gpu-memory-utilization 0.90 --max-model-len 8192 --port 8000` |
| any HF repo id | offline engine | For the model-swap ablation. |

Both run `temperature 0.0`; gpt-oss uses `reasoning_effort low` — the same
validated settings as `run_on_prompts`.

### Common flags

```
--max-papers <n>         cap papers this run (pilot runs)
--max-attempts <n>       per-paper retry ceiling (default 5)
--retry-exhausted        ignore the ceiling for this run
--checkpoint-every <n>   checkpoint interval (default 500)
--concurrency <n>        server path in-flight requests (default 64)
--gemma-gpus <n>         offline path tensor_parallel_size (default 1)
```

## Progress & resume

- **Checkpoint every 500 successful JSONs**: prints run completion %, elapsed
  time, rate (JSONs/min), and ETA; flushes the progress file.
- **Resume**: a paper is done iff its output JSON exists on disk. Re-running
  the same command skips finished papers and retries failures (invalid JSON,
  inference errors) up to the attempt ceiling.
- **Ctrl-C safe**: atomic writes (tmp + rename); interrupt flushes progress.

Example checkpoint line:

```
[checkpoint] 1,500 JSONs created  |  run 12.2% complete (1,500/12,340)  |  elapsed 0:42:10  |  35.6 JSONs/min  |  ETA 5:04:00
```

## Output format

```json
{
  "paper_id": "…", "conference": "aaai", "year": 2021, "file_year": 2021, "title": "…",
  "model": "google/gemma-4-31B-it", "prompt_version": "v1",
  "generated_at": "2026-07-30T12:00:00",
  "factors": {
    "paper_type": "method",
    "task": "…", "method": "…",
    "datasets_benchmarks": ["…"], "key_terms": ["…"],
    "expected_baselines": ["…"],
    "contribution_summary": "…"
  }
}
```

Responses failing JSON parsing or schema validation (7 required keys, valid
`paper_type`, list/prose type checks) are not written; they stay todo.

## Package layout

```
config.py            paths, model aliases, engine/server settings
prompts.py           factorization prompt v1 (SYSTEM + USER template)
schema.py            output JSON extraction + validation
metadata_reader.py   metadata traversal (dataframe_builder layout + UUID5 ids)
backends.py          gpt-oss server path / offline vLLM engine
processor.py         orchestration: discover → infer → validate → write
progress_tracker.py  resume state + 500-JSON checkpoints
cli.py               argument parsing + usage
```
