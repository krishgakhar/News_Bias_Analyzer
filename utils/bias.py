import re
from typing import List, Dict, Tuple

LEFT_INDICATORS: List[Tuple[str, float]] = [
    # Economic / social-justice framing
    ("systemic racism", 3.0),
    ("income inequality", 2.5),
    ("wealth gap", 2.5),
    ("living wage", 2.0),
    ("workers' rights", 2.0),
    ("universal healthcare", 2.5),
    ("gun control", 2.0),
    ("climate crisis", 2.5),
    ("climate change", 1.5),
    ("social justice", 2.5),
    ("reproductive rights", 2.0),
    ("defund the police", 3.0),
    ("police brutality", 2.5),
    ("marginalized communities", 2.0),
    ("undocumented immigrants", 2.0),
    ("undocumented", 1.5),
    ("affordable housing", 1.5),
    ("green new deal", 3.0),
    ("corporate greed", 2.5),
    ("big corporations", 1.5),
    ("tax the rich", 2.5),
    ("progressive", 1.5),
    ("equity", 1.2),
    ("diversity", 1.0),
    ("inclusion", 1.0),
    ("oppression", 2.0),
    ("exploitation", 2.0),
    ("welfare", 1.0),
    ("refugees", 1.0),
    ("asylum seekers", 1.5),
    ("far-right", 2.0),
    ("right-wing extremist", 2.5),
    ("disinformation", 1.5),
    ("misinformation", 1.0),
    ("accountability", 1.0),
    ("community", 0.8),
    ("public option", 2.0),
    ("protest", 1.0),
    ("activist", 1.2),
    ("organizing", 1.0),
]

RIGHT_INDICATORS: List[Tuple[str, float]] = [
    ("border security", 2.5),
    ("illegal immigrants", 2.5),
    ("illegal aliens", 3.0),
    ("open borders", 3.0),
    ("second amendment", 2.5),
    ("gun rights", 2.0),
    ("law and order", 2.0),
    ("tough on crime", 2.0),
    ("free market", 2.0),
    ("small government", 2.0),
    ("low taxes", 1.5),
    ("tax relief", 1.5),
    ("traditional values", 2.5),
    ("family values", 2.0),
    ("pro-life", 3.0),
    ("religious freedom", 2.0),
    ("socialist", 2.5),
    ("socialism", 2.5),
    ("radical left", 3.0),
    ("far-left", 2.0),
    ("deep state", 3.0),
    ("fake news", 2.5),
    ("mainstream media", 1.5),
    ("america first", 2.5),
    ("make america great", 2.5),
    ("patriot", 1.5),
    ("constitutional rights", 1.5),
    ("job creators", 2.0),
    ("overregulation", 2.0),
    ("government overreach", 2.5),
    ("energy independence", 1.5),
    ("drill baby drill", 3.0),
    ("critical race theory", 2.5),
    ("woke", 2.0),
    ("cancel culture", 2.5),
    ("political correctness", 2.0),
    ("globalist", 2.0),
    ("elites", 1.2),
    ("swamp", 2.0),
    ("crooked", 1.5),
    ("mainstream media bias", 2.5),
    ("freedom", 0.8),
    ("liberty", 0.8),
    ("patriotism", 1.0),
]


def _build_pattern(indicators: List[Tuple[str, float]]):
    """Build a compiled regex that matches all indicator phrases (longest first)."""
    # Sort by phrase length descending so longer phrases match first
    sorted_phrases = sorted(indicators, key=lambda x: len(x[0]), reverse=True)
    patterns = [re.escape(phrase) for phrase, _ in sorted_phrases]
    return re.compile(r"\b(" + "|".join(patterns) + r")\b", re.IGNORECASE), dict(indicators)


_LEFT_RE, _LEFT_WEIGHTS = _build_pattern(LEFT_INDICATORS)
_RIGHT_RE, _RIGHT_WEIGHTS = _build_pattern(RIGHT_INDICATORS)


def score_sentence(sentence: str) -> Dict:
    """
    Compute left/right raw scores for a single sentence.

    Returns:
        {
          "left_score": float,
          "right_score": float,
          "left_hits": [str, ...],
          "right_hits": [str, ...],
        }
    """
    left_hits = [m.group().lower() for m in _LEFT_RE.finditer(sentence)]
    right_hits = [m.group().lower() for m in _RIGHT_RE.finditer(sentence)]

    left_score = sum(_LEFT_WEIGHTS.get(h, 1.0) for h in left_hits)
    right_score = sum(_RIGHT_WEIGHTS.get(h, 1.0) for h in right_hits)

    return {
        "left_score": left_score,
        "right_score": right_score,
        "left_hits": list(set(left_hits)),
        "right_hits": list(set(right_hits)),
    }


def compute_bias(sentences: List[str]) -> Dict:
    """
    Compute overall bias for a list of sentences.

    Returns:
        {
          "bias_score": int,          # 0-100, 0=left, 100=right
          "label": str,               # "Left-Leaning" | "Neutral" | "Right-Leaning"
          "left_total": float,
          "right_total": float,
          "sentence_scores": [dict],  # per-sentence breakdown
          "top_left_terms": [str],
          "top_right_terms": [str],
        }
    """
    sentence_scores = [score_sentence(s) for s in sentences]

    left_total = sum(s["left_score"] for s in sentence_scores)
    right_total = sum(s["right_score"] for s in sentence_scores)
    total = left_total + right_total

    if total == 0:
        # No bias indicators found — true neutral
        bias_score = 50
    else:
        # right fraction → map to 0-100
        bias_score = int((right_total / total) * 100)

    if bias_score < 40:
        label = "Left-Leaning"
    elif bias_score > 60:
        label = "Right-Leaning"
    else:
        label = "Neutral"

    # Collect all unique hit terms across article
    all_left = []
    all_right = []
    for s in sentence_scores:
        all_left.extend(s["left_hits"])
        all_right.extend(s["right_hits"])

    return {
        "bias_score": bias_score,
        "label": label,
        "left_total": left_total,
        "right_total": right_total,
        "sentence_scores": sentence_scores,
        "top_left_terms": list(dict.fromkeys(all_left))[:10],
        "top_right_terms": list(dict.fromkeys(all_right))[:10],
    }
