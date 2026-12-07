"""Metadata directory traversal — pinned to the MasterSet pipeline layout.

Layout (same as dataframe_builder / 1-dataframe-builder.py):

    ROOT_DIR/data/metadata/<conf>/<conf>_<year>.json

Each file is a JSON list of paper dicts with (at least):
    id, title, abstract, authors, year, conference, pdf_path

paper_id is the SAME deterministic UUID5 used by dataframe_builder
(namespace PAPER_UUID_NAMESPACE, key "title|venue|year|original_id"),
so factorization JSONs join 1:1 with all_papers.parquet on paper_id.

Unlike dataframe_builder, papers are NOT filtered on pdf_path / citation
contexts: factorization needs only title + abstract, so every metadata
paper with both fields gets a JSON (a superset of the dataframe — joining
on paper_id simply ignores the extras).
"""

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

from .config import Config


@dataclass
class PaperRecord:
    conference: str      # venue used for the UUID key (paper's own, else conf)
    file_year: int       # year of the metadata file — used for output grouping
    year: int            # paper-level year — used in the prompt and the UUID key
    paper_id: str        # deterministic UUID5, identical to dataframe_builder
    title: str
    abstract: str


def generate_paper_id(config: Config, title: str, venue: str, year,
                      original_id: str) -> str:
    """Byte-for-byte port of dataframe_builder.generate_paper_id."""
    key = (f"{title.strip().lower()}|{venue.strip().lower()}|"
           f"{int(year)}|{original_id.strip().lower()}")
    return str(uuid.uuid5(config.PAPER_UUID_NAMESPACE, key))


def discover_years(config: Config, conference: str) -> List[int]:
    """List years for a conference from <conf>_<year>.json files present."""
    conf_dir = config.get_metadata_dir(conference)
    years = set()
    if conf_dir.exists():
        for f in conf_dir.glob(f"{conference}_*.json"):
            suffix = f.stem[len(conference) + 1:]
            if suffix.isdigit():
                years.add(int(suffix))
    return sorted(years)


def _load_year(config: Config, conference: str, year: int) -> List[PaperRecord]:
    metadata_file = config.get_metadata_dir(conference) / f"{conference}_{year}.json"
    if not metadata_file.is_file():
        print(f"  [SKIP] Metadata not found: {metadata_file}")
        return []
    try:
        papers = json.loads(metadata_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as e:
        print(f"  Warning: could not read {metadata_file}: {e}")
        return []
    if not isinstance(papers, list):
        print(f"  Warning: {metadata_file} is not a JSON list; skipping")
        return []

    records: List[PaperRecord] = []
    skipped = 0
    for paper in papers:
        if not isinstance(paper, dict):
            continue
        title = (paper.get("title") or "").strip()
        abstract = (paper.get("abstract") or "").strip()
        if not title or not abstract:
            skipped += 1  # factorization is meaningless without both
            continue
        original_id = str(paper.get("id", ""))
        # Same precedence as dataframe_builder: paper-level year/venue win,
        # falling back to the file's year / the conference name.
        paper_year = paper.get("year", year)
        venue = paper.get("conference", conference)
        try:
            paper_year_int = int(paper_year)
        except (TypeError, ValueError):
            paper_year_int = year
        paper_id = generate_paper_id(config, title, venue, paper_year_int,
                                     original_id)
        records.append(PaperRecord(
            conference=conference,
            file_year=year,
            year=paper_year_int,
            paper_id=paper_id,
            title=title,
            abstract=abstract,
        ))
    if skipped:
        print(f"    ({skipped} papers without title/abstract skipped)")
    return records


def iter_papers(config: Config, conference: str,
                years: Optional[List[int]] = None
                ) -> Iterator[Tuple[int, List[PaperRecord]]]:
    """Yield (file_year, records) for the requested conference/years."""
    if not years:
        years = discover_years(config, conference)
        if not years:
            print(f"  Warning: no metadata files found under "
                  f"{config.get_metadata_dir(conference)}")
            return
    for year in years:
        records = _load_year(config, conference, year)
        print(f"  Found {len(records)} papers in {conference}/{year}")
        yield year, records
