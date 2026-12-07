"""Core processor — traverses metadata, runs the chosen LLM, writes one
factorization JSON per paper. Resume-safe and Ctrl-C-safe."""

import json
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

from .backends import make_backend
from .config import Config
from .metadata_reader import PaperRecord, iter_papers
from .progress_tracker import ProgressTracker
from .prompts import build_messages
from .schema import parse_and_validate


class SemanticFactorizerProcessor:
    """Generate semantic factorization JSONs for paper metadata."""

    def __init__(self, config: Optional[Config] = None):
        self.config = config or Config()
        self.backend = None
        self.progress_tracker: Optional[ProgressTracker] = None

    # ---------------------------------------------------------
    # Lazy backend loading
    # ---------------------------------------------------------
    def _ensure_backend(self):
        if self.backend is None:
            self.backend = make_backend(self.config)

    # ---------------------------------------------------------
    # Progress tracker initialisation
    # ---------------------------------------------------------
    def _initialize_progress_tracker(self, conference: str,
                                     years: Optional[List[int]] = None):
        if years:
            years_str = "_".join(map(str, sorted(years)))
            filename = f"semantic_factorizer_progress_{conference}_{years_str}.json"
        else:
            filename = f"semantic_factorizer_progress_{conference}_all.json"
        self.progress_tracker = ProgressTracker(
            Path(filename), checkpoint_every=self.config.CHECKPOINT_EVERY)

    # ---------------------------------------------------------
    # Output helpers
    # ---------------------------------------------------------
    def _output_path(self, record: PaperRecord) -> Path:
        # Grouped by the metadata FILE year, so `<conf> <year>` runs and
        # resume checks always line up with the metadata files on disk.
        out_dir = self.config.get_output_dir(record.conference, record.file_year)
        return out_dir / f"{record.paper_id}.json"

    @staticmethod
    def _paper_key(record: PaperRecord) -> str:
        return f"{record.conference}/{record.file_year}/{record.paper_id}"

    def _write_output(self, record: PaperRecord, factors: dict) -> None:
        """Atomic write: tmp file + rename, matching the run_on_prompts
        on-disk contract."""
        _, model_id = self.config.resolve_model()
        payload = {
            "paper_id": record.paper_id,
            "conference": record.conference,
            "year": record.year,            # paper-level year (used in prompt + UUID)
            "file_year": record.file_year,  # metadata file year (output grouping)
            "title": record.title,
            "model": model_id,
            "prompt_version": self.config.PROMPT_VERSION,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "factors": factors,
        }
        out_path = self._output_path(record)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        tmp.replace(out_path)

    # ---------------------------------------------------------
    # Work discovery
    # ---------------------------------------------------------
    def _collect_todo(self, conference: str,
                     years: Optional[List[int]]) -> Tuple[int, List[PaperRecord]]:
        """Return (total_papers_found, records_still_todo).

        A paper is done if its output JSON already exists on disk (the disk is
        the source of truth; the progress file only carries errors/attempts),
        and skipped if its attempt count reached MAX_ATTEMPTS_PER_PAPER."""
        max_attempts = self.config.MAX_ATTEMPTS_PER_PAPER
        total = 0
        todo: List[PaperRecord] = []
        exhausted = 0
        for _year, records in iter_papers(self.config, conference, years):
            for rec in records:
                total += 1
                if self._output_path(rec).exists():
                    continue
                if self.progress_tracker.is_exhausted(self._paper_key(rec),
                                                      max_attempts):
                    exhausted += 1
                    continue
                todo.append(rec)
        if exhausted:
            print(f"  Exhausted     : {exhausted:,}  (attempt ceiling "
                  f"{max_attempts} reached — skipped; use --retry-exhausted)")
        return total, todo

    # ---------------------------------------------------------
    # Main pipeline
    # ---------------------------------------------------------
    def process_conference(self, conference: str,
                           years: Optional[List[int]] = None) -> None:
        conference = conference.lower()
        if not self.config.validate_conference(conference):
            print(f"Error: unknown conference '{conference}'.")
            print(f"Supported: {', '.join(self.config.CONFERENCES)}")
            return

        self._initialize_progress_tracker(conference, years)
        backend_kind, model_id = self.config.resolve_model()

        print(f"\n{'=' * 60}")
        print(f"  SEMANTIC FACTORIZATION  —  {conference}"
              f"{' ' + ', '.join(map(str, years)) if years else ' (all years)'}")
        print(f"  Model    : {model_id}  ({backend_kind} path)")
        print(f"  Prompt   : {self.config.PROMPT_VERSION}")
        print(f"  Output   : {self.config.get_output_dir(conference)}")
        print(f"{'=' * 60}")

        total, todo = self._collect_todo(conference, years)
        done = total - len(todo)
        pct = f"  ({done / total * 100:.1f}%)" if total else ""
        print(f"  Papers total  : {total:,}")
        print(f"  Already done  : {done:,}{pct}")
        print(f"  To process    : {len(todo):,}")
        if not todo:
            print("  ✓ Nothing to do.")
            return

        # Cap to MAX_PAPERS (same rule as run_on_prompts)
        if self.config.MAX_PAPERS is not None and len(todo) > self.config.MAX_PAPERS:
            print(f"  ⚠️  MAX_PAPERS={self.config.MAX_PAPERS}: capping this run")
            todo = todo[: self.config.MAX_PAPERS]

        # Build requests
        requests = [build_messages(rec.title, rec.year, rec.abstract)
                    for rec in todo]

        self._ensure_backend()
        print(f"\n  Backend  : {self.backend.describe()}")
        if self.config.CHECKPOINT_EVERY:
            print(f"  Checkpoint every {self.config.CHECKPOINT_EVERY:,} "
                  f"successful JSONs (completion % + elapsed time).")
        print()

        self.progress_tracker.start_run(len(todo))
        parse_failures = 0
        try:
            for idx, raw in self.backend.iter_generate(requests):
                rec = todo[idx]
                key = self._paper_key(rec)
                if raw is None:
                    self.progress_tracker.record_failure(key, "inference failed")
                    continue
                factors, errors = parse_and_validate(raw)
                if factors is None:
                    parse_failures += 1
                    self.progress_tracker.record_failure(
                        key, f"invalid output: {'; '.join(errors)}")
                    continue
                self._write_output(rec, factors)
                self.progress_tracker.record_success(key)
        except KeyboardInterrupt:
            print("\n\nInterrupted — flushing progress…")
            self.progress_tracker.checkpoint(final=True)
            print("Re-run the same command to resume (completed JSONs are kept).")
            raise

        self.progress_tracker.checkpoint(final=True)
        if parse_failures:
            print(f"  ⚠️  {parse_failures:,} responses failed JSON parsing/"
                  f"validation — they stay todo and are retried on the next run.")
        print(f"  ✓ Conference {conference} finished.")

    def process_all(self) -> None:
        for conference in self.config.CONFERENCES:
            self.process_conference(conference)
