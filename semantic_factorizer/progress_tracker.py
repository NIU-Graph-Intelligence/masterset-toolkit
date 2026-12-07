"""Progress tracking: resume capability + periodic run checkpoints."""

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Set


def _fmt_hms(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}"


class ProgressTracker:
    """Track processed/errored papers for resume, plus per-run checkpoints.

    Checkpoint contract: after every `checkpoint_every` SUCCESSFUL JSON
    creations, print the completion percentage of the run and the elapsed
    time (plus rate and ETA), and flush the progress file to disk."""

    def __init__(self, progress_file: Path, checkpoint_every: int = 500):
        self.progress_file = progress_file
        self.checkpoint_every = max(0, int(checkpoint_every))
        self.processed: Set[str] = set()
        self.error_files: Dict[str, str] = {}   # {paper_key: last_error}
        self.attempts: Dict[str, int] = {}      # {paper_key: attempt_count}
        self.stats: Dict[str, Any] = {}

        # Per-run counters (not persisted)
        self._run_start = time.monotonic()
        self._run_total = 0
        self._run_success = 0
        self._run_failed = 0

        self.load_progress()

    # ---------------------------------------------------------
    # Persistence
    # ---------------------------------------------------------
    def load_progress(self):
        if self.progress_file.exists():
            try:
                with open(self.progress_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.processed = set(data.get("processed_files", []))
                self.error_files = data.get("error_files", {})
                self.attempts = data.get("attempts", {})
                self.stats = data.get("stats", {})
                print(f"Loaded progress: {len(self.processed)} processed, "
                      f"{len(self.error_files)} errors")
            except Exception as e:  # noqa: BLE001
                print(f"Warning: Could not load progress file: {e}")
                print("Starting fresh...")

    def save_progress(self):
        try:
            data = {
                "processed_files": sorted(self.processed),
                "error_files": self.error_files,
                "attempts": self.attempts,
                "stats": self.stats,
                "last_updated": datetime.now().isoformat(),
            }
            self.progress_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.progress_file.with_suffix(".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            tmp.replace(self.progress_file)
        except Exception as e:  # noqa: BLE001
            print(f"Warning: Could not save progress: {e}")

    # ---------------------------------------------------------
    # Run lifecycle
    # ---------------------------------------------------------
    def start_run(self, total_todo: int):
        self._run_start = time.monotonic()
        self._run_total = total_todo
        self._run_success = 0
        self._run_failed = 0

    def record_success(self, paper_key: str):
        self.processed.add(paper_key)
        self.error_files.pop(paper_key, None)
        self._run_success += 1
        if self.checkpoint_every and self._run_success % self.checkpoint_every == 0:
            self.checkpoint()

    def record_failure(self, paper_key: str, error: str):
        self.error_files[paper_key] = error
        self.attempts[paper_key] = self.attempts.get(paper_key, 0) + 1
        self._run_failed += 1

    def checkpoint(self, final: bool = False):
        """Print completion % of the run + elapsed time; flush progress file."""
        elapsed = time.monotonic() - self._run_start
        done = self._run_success + self._run_failed
        pct = (done / self._run_total * 100.0) if self._run_total else 100.0
        rate = (self._run_success / elapsed * 60.0) if elapsed > 0 else 0.0
        remaining = self._run_total - done
        eta = (remaining / (done / elapsed)) if done and elapsed > 0 else 0.0
        tag = "final" if final else "checkpoint"
        print(f"  [{tag}] {self._run_success:,} JSONs created"
              f"{f', {self._run_failed:,} failed' if self._run_failed else ''}"
              f"  |  run {pct:.1f}% complete ({done:,}/{self._run_total:,})"
              f"  |  elapsed {_fmt_hms(elapsed)}"
              f"  |  {rate:.1f} JSONs/min"
              + (f"  |  ETA {_fmt_hms(eta)}" if not final and remaining else ""))
        self.save_progress()

    # ---------------------------------------------------------
    # Queries
    # ---------------------------------------------------------
    def is_processed(self, paper_key: str) -> bool:
        return paper_key in self.processed

    def is_exhausted(self, paper_key: str, max_attempts) -> bool:
        if max_attempts is None:
            return False
        return self.attempts.get(paper_key, 0) >= max_attempts

    def get_processed_count(self) -> int:
        return len(self.processed)

    def get_error_count(self) -> int:
        return len(self.error_files)

    def update_stats(self, key: str, value: Any):
        self.stats[key] = value
