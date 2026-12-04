"""Shared text helpers: any-of matching, similarity, Markdown links, language."""

import re
from difflib import SequenceMatcher
from urllib.parse import unquote, urlsplit

_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_CJK = re.compile(r"[\u4e00-\u9fff]")


def normalize(text):
    """Casefold and drop whitespace/punctuation for robust substring checks."""
    return re.sub(r"[\s\u3000]+", "", (text or "").casefold())


def contains_term(text, term):
    """Contains term."""
    return normalize(str(term)) in normalize(text)


def match_groups(text, groups):
    """groups = list of any-of lists; returns (hit_count, total, missed_groups)."""
    if not groups:
        return 0, 0, []
    normalized = normalize(text)
    missed = []
    hits = 0
    for group in groups:
        terms = group if isinstance(group, (list, tuple)) else [group]
        if any(normalize(str(term)) in normalized for term in terms):
            hits += 1
        else:
            missed.append([str(term) for term in terms])
    return hits, len(groups), missed


def similarity(left, right):
    """Cheap deterministic 0..1 similarity for repetition checks."""
    left, right = normalize(left), normalize(right)
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    return SequenceMatcher(None, left, right).ratio()


def max_similarity(text, others):
    """Max similarity."""
    return max((similarity(text, other) for other in others), default=0.0)


def markdown_links(text):
    """Local Markdown link targets (skip URLs, anchors, absolute paths kept)."""
    targets = []
    for target in _LINK.findall(text or ""):
        parts = urlsplit(target)
        if parts.scheme or parts.netloc or not parts.path:
            continue
        targets.append(unquote(parts.path))
    return targets


def cjk_ratio(text):
    """Cjk ratio."""
    text = text or ""
    letters = re.findall(r"[A-Za-z\u4e00-\u9fff]", text)
    if not letters:
        return 0.0
    return len(_CJK.findall(text)) / len(letters)


def language_matches(text, expected):
    """Language matches."""
    if not expected:
        return True
    ratio = cjk_ratio(text)
    if str(expected).lower().startswith("zh"):
        return ratio >= 0.3
    return ratio <= 0.3


def clamp(value, low=0.0, high=1.0):
    """Clamp."""
    return max(low, min(high, value))


def weighted(sub_scores, weights):
    """Weighted mean over non-null sub-scores; renormalize missing weights."""
    total, weight_sum = 0.0, 0.0
    for key, weight in weights.items():
        value = sub_scores.get(key)
        if value is None or weight <= 0:
            continue
        total += weight * value
        weight_sum += weight
    return total / weight_sum if weight_sum else None
