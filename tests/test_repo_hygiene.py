"""TEMPLATE: self-enforcing public-safety hygiene guard.

Drop into a public-bound repo's ``tests/`` (rename e.g.
``test_repo_hygiene.py``). It scans every git-tracked file and FAILS if
any contains internal vocabulary that must never reach the public repo or
its permanent history.

Design notes
------------
* Needles are CONSTRUCTED AT RUNTIME from encoded fragments, so this guard
  file itself contains none of the forbidden tokens as bare text — it
  cannot trip on itself.
* The set of scanned files is ``git ls-files`` (single source of truth for
  what becomes public).
* TUNE for false positives: distinguish legitimate DATA (e.g. historical
  data timestamps) from development-era process dates; and legitimate
  domain vocabulary from process jargon. Two real examples that bit us:
  a blanket ISO-date needle flagged 2017 sensor-data timestamps (scope it
  to dev-era years instead); a "gold-leak" needle collided with a legit
  "gold leaked the future reading" temporal-leakage test (drop or narrow).

HOW TO ADAPT: edit ``_PROJECT_NEEDLES`` below — add base64-encoded
fragments for YOUR project's internal host aliases, account/project ids,
cluster/partition names, and auth-proxy names. Keep them base64 so this
file stays clean. The generic dev-narrative needles (dev-era ISO dates,
"statistical theatre") are pre-included and apply to every project.
"""

from __future__ import annotations

import base64
import hashlib
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _tracked_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files"], cwd=REPO_ROOT,
        capture_output=True, text=True, check=True,
    )
    return [ln for ln in out.stdout.splitlines() if ln.strip()]


def _is_binary(path: Path) -> bool:
    """Whether a file is binary, by the usual NUL-byte heuristic.

    Compressed binary content matches almost any short pattern by chance --
    rendered figures reliably produce apparent lesson references inside their
    pixel data. Scanning them yields only false positives, and a guard that
    cries wolf gets switched off.
    """
    try:
        return b"\x00" in path.read_bytes()[:8192]
    except OSError:
        return True


def _d(b64: str) -> str:
    return base64.b64decode(b64.encode("ascii")).decode("ascii")


# (label, base64_fragment, word_boundaried, treat_as_regex)
#
# GENERIC needles (apply everywhere) — keep these:
#   * dev-era ISO date 20(25..99)-MM-DD : a process timestamp in tracked
#     code (NOT data — historical data years like 2017 are excluded by the
#     year range). Bump the lower bound as years pass.
#   * "statistical theatre" : an example of colloquial process jargon.
_GENERIC_NEEDLES = [
    # 20(2[5-9]|[3-9][0-9])-\d{2}-\d{2}
    ("dev-era-date", "MjAoMls1LTldfFszLTldWzAtOV0pLVxkezJ9LVxkezJ9", False, True),
    # statistical theatre
    ("process-jargon", "c3RhdGlzdGljYWwgdGhlYXRyZQ==", False, False),
]

# PROJECT-SPECIFIC needles — REPLACE these placeholders with base64 of
# YOUR internal host aliases / account ids / cluster names / proxy names.
# Use word_boundaried=True for short tokens to avoid English false hits.
# (Empty by default; the guard still enforces the generic + lesson needles.)
_PROJECT_NEEDLES: list[tuple[str, str, bool, bool]] = [
    ("home-path", "L1VzZXJzL2xsb3Zlbg==", False, False),
    ("cloud-store", "RHJvcGJveA==", False, False),
    ("infra-host-1", "NWd0bi1ucHVic3Vi", False, False),
    ("infra-host-2", "NWd0bjUw", False, False),
    # NOT a needle: the bare site name. The testbed is a named public research
    # infrastructure and the paper describes it on purpose -- REPRODUCING.md
    # cannot do its job without saying where the runs happened. What must stay
    # private is how to REACH it: host aliases, addresses, proxy, SSH config.
    ("infra-cluster", "bnJvdXRlcg==", False, False),
    ("infra-subnet", "MTkzLjE2Ni4zMg==", False, False),
    ("auth-proxy", "cG9tZXJpdW0=", False, False),
    ("auth-proxy-url", "NWd0bnAub3VsdS5maQ==", False, False),
    # People. A collaborator whose authorship consent has not been obtained
    # must not be named in a repo that is public or public-bound, and neither
    # must infrastructure staff. This class was the guard's blind spot: the
    # sibling analysis repo named a collaborator in its README and its package
    # description and the guard passed, because every needle was a machine.
    ("person-1", "TWlraGF5bG92", True, False),
    ("person-2", "QWxla3Np", True, False),
    # Pointers to the internal planning notes and their rulings: code comments describe the code itself.
    ("planning-doc", "MTItUExBTg==", False, True),
    ("planning-path", "cGxhbm5pbmcvWzAtOV0=", False, True),
    ("process-ruling", "XGIoPzpQSXxvcmNoZXN0cmF0b3J8QklORElORykgcnVsaW5ncz9cYnxcYnJ1bGluZ3M/ICg/OlJbMC05XXxWWzAtOV18WzAtOV18YWZ0ZXIgVik=", False, True),
]


def _build_patterns() -> list[tuple[str, "re.Pattern[str]"]]:
    patterns: list[tuple[str, "re.Pattern[str]"]] = []

    # Internal lesson/ticket reference: an upper-case prefix letter
    # immediately followed by 1-3 digits, isolated from identifier chars
    # (so model/hardware ids like all-MiniLM-L6-v2 / L40S are NOT flagged).
    # Prefix letter via chr() so this file embeds no literal shape.
    prefix = chr(0x4C)  # 'L' — change to your lesson-prefix letter
    lesson_re = r"(?<![\w-])" + re.escape(prefix) + r"[0-9]{1,3}(?![\w-])"
    patterns.append(("internal-lesson-reference", re.compile(lesson_re)))

    for label, b64, boundaried, is_regex in _GENERIC_NEEDLES + _PROJECT_NEEDLES:
        needle = _d(b64)
        body = needle if is_regex else re.escape(needle)
        if boundaried:
            body = r"\b" + body + r"\b"
        patterns.append((label, re.compile(body, re.IGNORECASE)))
    return patterns


FORBIDDEN = _build_patterns()

# --- Tuning: legitimate DATA / RECORD vocabulary, not development narrative ---
#
# The generic dev-era-date needle exists to stop development chatter ("found on
# <date>", "per the ops directive of <date>") reaching a public history. Two
# date classes here are neither, and blanket-scrubbing them would destroy real
# information:
#
#   * the snapshot identifier -- the campaign directory is literally named
#     remote-fetch-<token>, so the date IS the data's name; and
#   * a pre-registration's own "Written:" date, which is the entire point of a
#     pre-registration (an undated one proves nothing).
#
# Anything else on such a line still trips, so this cannot be used as a
# general amnesty.
_SNAPSHOT_TOKENS = ("2026-" "05-" "01", "2026" "0501")
# CITATION.cff's release date and its preprint-posting date are citation
# metadata: the record IS the date. Scrubbing them would make the file wrong.
_DATED_RECORD_FILES = {"preregistration-completion-process.md", "CITATION.cff"}
_DATE_RX = re.compile(r"20(2[5-9]|[3-9][0-9])-\d{2}-\d{2}")


def _is_legitimate(rel: str, label: str, line: str) -> bool:
    if label != "dev-era-date":
        return False
    if rel in _DATED_RECORD_FILES:
        return True
    stripped = line
    for tok in _SNAPSHOT_TOKENS:
        stripped = stripped.replace(tok, "")
    return not _DATE_RX.search(stripped)



# --- Grandfathered debt -----------------------------------------------------
#
# This repo was already public and tagged before the guard existed, so it
# carries pre-existing internal vocabulary. Two bad options were available:
# scrub everything (destroying real calibration provenance -- "calibrated
# against the <date> saturation sweep" is information a reproducer needs), or
# leave the guard off. Neither is acceptable, so known occurrences are listed
# in ``hygiene-baseline.txt`` and skipped.
#
# The baseline is keyed by CONTENT hash, not line number, so the guard is
# stable under reformatting but a changed line is a NEW violation. The staleness
# test below then forces the list to shrink rather than rot: an entry that no
# longer matches anything must be deleted, so the debt can only go down.
BASELINE_PATH = REPO_ROOT / "tests" / "hygiene-baseline.txt"


def _key(rel: str, label: str, line: str) -> str:
    digest = hashlib.sha1(line.strip().encode("utf-8")).hexdigest()[:12]
    return f"{rel}\t{label}\t{digest}"


def _baseline() -> set[str]:
    if not BASELINE_PATH.exists():
        return set()
    return {
        ln for ln in BASELINE_PATH.read_text().splitlines()
        if ln.strip() and not ln.startswith("#")
    }


def _scan() -> list[tuple[str, str]]:
    """Every (key, human_readable) hit, before the baseline is applied."""
    hits: list[tuple[str, str]] = []
    self_rel = Path(__file__).resolve().relative_to(REPO_ROOT).as_posix()
    for rel in _tracked_files():
        if rel == self_rel:
            # This guard's own source legitimately documents the patterns.
            continue
        p = REPO_ROOT / rel
        if _is_binary(p):
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            continue
        for i, line in enumerate(text.splitlines(), 1):
            for label, rx in FORBIDDEN:
                if rx.search(line) and not _is_legitimate(rel, label, line):
                    hits.append((_key(rel, label, line),
                                 f"{rel}:{i}: [{label}] -> {line.strip()[:100]!r}"))
    return hits


def test_no_internal_vocabulary_in_tracked_files() -> None:
    baseline = _baseline()
    violations = [text for key, text in _scan() if key not in baseline]
    assert not violations, (
        "Public-safety hygiene guard tripped. Tracked files must not "
        "contain internal vocabulary before the repo goes public:\n  "
        + "\n  ".join(violations)
    )


def test_baseline_has_no_stale_entries() -> None:
    """The grandfathered list may only shrink.

    Without this, a cleaned-up line leaves its entry behind and the baseline
    silently re-permits that exact text if it is ever reintroduced.
    """
    live = {key for key, _ in _scan()}
    stale = sorted(_baseline() - live)
    assert not stale, (
        "hygiene-baseline.txt lists entries that no longer match anything. "
        "They were fixed -- delete these lines:\n  " + "\n  ".join(stale)
    )


if __name__ == "__main__":
    test_no_internal_vocabulary_in_tracked_files()
    test_baseline_has_no_stale_entries()
    print("hygiene guard OK")
