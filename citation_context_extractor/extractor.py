"""
Extractor wrapper — uses the internal ref_utils, ctx_utils, and grobid_utils
modules that are all bundled inside this package.

This package is fully self-contained. No external preprocessing scripts needed.
"""

from .ref_utils import (
    extract_references as _extract_references_raw,
    extract_reference_section,
    split_references,
)
from .ctx_utils import (
    extract_citation_contexts as _extract_citation_contexts_raw,
    find_reference_section_bounds,
    get_body_text,
    has_alpha_tag_numeric_mismatch,
)
from .grobid_utils import (
    extract_citation_contexts_from_grobid as _extract_grobid_raw,
)


# ----------------------------------------------------------------
# Helpers: filter out non-reference entries, then renumber targets
# ----------------------------------------------------------------
def _renumber_targets(filtered: list) -> list:
    """Renumber `target` sequentially (b0, b1, ...) so there are no gaps."""
    for i, r in enumerate(filtered):
        r['target'] = f'b{i}'
    return filtered


def _has_title(r: dict) -> bool:
    title = r.get('title') or ''
    return len(title.strip()) > 3


def _filter_grobid_entries(results: list) -> list:
    """GROBID filter: drop only entries with neither a year nor a title.

    Unlike Nougat, GROBID's listBibl entries are real references, so a
    missing year is not a sign of noise. Year-less entries with a title are
    kept because they can still be matched by title (find_match skips the
    year window when year is None). Entries with no year and no title can't
    be matched, so they are dropped. `target` is renumbered as in
    `_filter_null_years`; `tei_id` keeps the original GROBID id.
    """
    filtered = [r for r in results if r.get('year') is not None or _has_title(r)]
    return _renumber_targets(filtered)


def _filter_null_years(results: list) -> list:
    """Nougat filter: remove entries where year could not be determined,
    then renumber targets.

    These are typically figures, captions, or other non-reference content
    that Nougat misplaced into the reference section. GROBID output uses
    `_filter_grobid_entries` instead.

    After removing invalid entries, the remaining ones are renumbered
    sequentially: b0, b1, b2, ... so there are no gaps.

    Only `target` is renumbered. For GROBID output, the "(citation #<id>)"
    markers in `cite` and in the context strings keep GROBID's original
    xml:id, which is preserved in each entry's `tei_id` field. Use `tei_id`
    (not `target`) to resolve those markers or to find the entry in the TEI
    file. Nougat output has no such markers and no `tei_id`.
    """
    filtered = [r for r in results if r.get('year') is not None]
    return _renumber_targets(filtered)


# ----------------------------------------------------------------
# Public API — thin wrappers around the internal functions
# ----------------------------------------------------------------

def extract_references(file_path: str) -> list:
    """Extract reference titles and years from a .md file.

    Returns list of dicts: [{'target': 'b0', 'title': '...', 'year': 2017}, ...]

    NOTE: References where the year could not be determined (year=None)
    are filtered out, as they are likely figures, captions, or other
    non-reference content that Nougat misplaced into the reference section.
    """
    return _filter_null_years(_extract_references_raw(file_path))


def extract_citation_contexts(file_path: str, exclude_appendix: bool = False) -> list:
    """Extract references with citation contexts from a .md file.

    Returns list of dicts with 'target', 'title', 'year', 'cite', 'contexts' keys.
    Returns an EMPTY list when the file is skipped (alpha-tag mismatch, etc.).

    NOTE: References where the year could not be determined (year=None)
    are filtered out.
    """
    return _filter_null_years(
        _extract_citation_contexts_raw(file_path, exclude_appendix)
    )


def extract_citation_contexts_grobid(file_path: str, exclude_appendix: bool = False) -> list:
    """Extract references with citation contexts from a GROBID TEI XML file.

    Returns list of dicts with 'target', 'title', 'year', 'cite', 'contexts' keys.

    NOTE: Only references with neither a year nor a title are filtered out.
    Year-less references with a title are kept with year=None.
    """
    return _filter_grobid_entries(
        _extract_grobid_raw(file_path, exclude_appendix)
    )


def is_alpha_tag_mismatch(file_path: str) -> bool:
    """Check if a nougat file has the alpha-tag / numeric citation mismatch.

    When True, the file should be skipped entirely (no reliable context extraction).
    """
    with open(file_path, 'r', encoding='utf-8', errors='replace') as f:
        text = f.read()

    ref_section_text = extract_reference_section(text)
    raw_refs = split_references(ref_section_text)

    ref_start, ref_end = find_reference_section_bounds(text)
    body = get_body_text(text, ref_start, ref_end, False)

    return has_alpha_tag_numeric_mismatch(raw_refs, body)
