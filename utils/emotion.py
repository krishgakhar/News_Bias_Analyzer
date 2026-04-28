import re
from typing import List, Dict, Tuple

FEAR_INDICATORS: List[Tuple[str, float]] = [
    ("threat", 2.0), ("threatens", 2.0), ("threatened", 2.0),
    ("danger", 2.5), ("dangerous", 2.5), ("deadly", 3.0),
    ("alarming", 2.0), ("alarmed", 1.5), ("alarm", 1.5),
    ("crisis", 2.0), ("catastrophe", 3.0), ("catastrophic", 3.0),
    ("disaster", 2.5), ("devastating", 2.5), ("devastating blow", 3.0),
    ("imminent", 2.0), ("collapse", 2.5), ("breakdown", 2.0),
    ("panic", 2.5), ("fear", 2.0), ("terrifying", 3.0),
    ("horrifying", 3.0), ("shocking", 2.0), ("stunned", 1.5),
    ("violence", 2.0), ("attack", 1.5), ("invasion", 2.5),
    ("epidemic", 2.0), ("pandemic", 2.0), ("outbreak", 2.0),
    ("escalate", 1.5), ("escalating", 2.0), ("spiral", 1.5),
    ("out of control", 2.5), ("emergency", 2.0), ("urgent", 1.5),
    ("warning", 1.5), ("warned", 1.5), ("risks", 1.2),
    ("risk", 1.2), ("vulnerable", 1.5), ("exposed", 1.2),
    ("under siege", 3.0), ("chaos", 2.5),
]

ANGER_INDICATORS: List[Tuple[str, float]] = [
    ("outrage", 3.0), ("outrageous", 3.0), ("outraged", 3.0),
    ("furious", 3.0), ("fury", 3.0), ("anger", 2.5), ("angry", 2.5),
    ("corrupt", 2.5), ("corruption", 2.5), ("scandal", 2.5),
    ("betrayal", 3.0), ("betrayed", 3.0), ("betrays", 3.0),
    ("disgraceful", 3.0), ("disgusting", 3.0), ("shameful", 2.5),
    ("injustice", 2.5), ("unjust", 2.5), ("unfair", 2.0),
    ("exploit", 2.0), ("exploited", 2.5), ("exploitation", 2.5),
    ("liar", 3.0), ("lies", 2.0), ("lie", 1.5), ("lying", 2.0),
    ("hypocrite", 3.0), ("hypocrisy", 3.0),
    ("manipulate", 2.0), ("manipulation", 2.0), ("manipulated", 2.0),
    ("crimes", 2.0), ("criminal", 2.0), ("illegally", 1.5),
    ("abuse", 2.0), ("abused", 2.0), ("abusive", 2.0),
    ("greed", 2.5), ("greedy", 2.5),
    ("incompetent", 2.5), ("incompetence", 2.5),
    ("failed", 1.5), ("failure", 1.5), ("disaster", 1.5),
    ("refuse", 1.2), ("refused", 1.2), ("ignoring", 1.5),
    ("demand", 1.5), ("demands", 1.5), ("accused", 1.5),
    ("slammed", 2.0), ("blasted", 2.0), ("attacked", 1.5),
]

SADNESS_INDICATORS: List[Tuple[str, float]] = [
    ("tragedy", 2.5), ("tragic", 2.5), ("devastated", 2.5),
    ("heartbreaking", 3.0), ("heartbroken", 3.0),
    ("loss", 2.0), ("lost", 1.5), ("losing", 1.5),
    ("suffering", 2.5), ("suffer", 2.0), ("suffered", 2.0),
    ("grief", 2.5), ("grieving", 2.5), ("mourning", 2.5),
    ("sorrow", 2.5), ("sorrowful", 2.5),
    ("victims", 2.0), ("victim", 2.0),
    ("hopeless", 2.5), ("hopelessness", 3.0),
    ("despair", 2.5), ("desperate", 2.0), ("desperation", 2.5),
    ("pain", 1.5), ("painful", 2.0), ("hurt", 1.5),
    ("tears", 1.5), ("crying", 1.5), ("wept", 2.0),
    ("abandoned", 2.5), ("neglected", 2.0), ("forgotten", 1.5),
    ("decline", 1.5), ("deteriorate", 2.0), ("deteriorating", 2.0),
]


def _build_pattern(indicators: List[Tuple[str, float]]):
    sorted_phrases = sorted(indicators, key=lambda x: len(x[0]), reverse=True)
    patterns = [re.escape(p) for p, _ in sorted_phrases]
    rx = re.compile(r"\b(" + "|".join(patterns) + r")\b", re.IGNORECASE)
    weights = dict(indicators)
    return rx, weights


_FEAR_RE, _FEAR_W = _build_pattern(FEAR_INDICATORS)
_ANGER_RE, _ANGER_W = _build_pattern(ANGER_INDICATORS)
_SADNESS_RE, _SADNESS_W = _build_pattern(SADNESS_INDICATORS)


def _score_text(text: str, pattern, weights: Dict) -> Tuple[float, List[str]]:
    hits = [m.group().lower() for m in pattern.finditer(text)]
    score = sum(weights.get(h, 1.0) for h in hits)
    return score, list(set(hits))


def analyse_emotion(sentences: List[str]) -> Dict:
    full_text = " ".join(sentences)

    fear_raw, fear_terms = _score_text(full_text, _FEAR_RE, _FEAR_W)
    anger_raw, anger_terms = _score_text(full_text, _ANGER_RE, _ANGER_W)
    sadness_raw, sadness_terms = _score_text(full_text, _SADNESS_RE, _SADNESS_W)

    total_raw = fear_raw + anger_raw + sadness_raw

    if total_raw == 0:
        pct = {"fear": 0.0, "anger": 0.0, "sadness": 0.0, "neutral": 100.0}
        dominant = "Neutral"
        intensity = "Low"
    else:
        pct = {
            "fear": round((fear_raw / total_raw) * 100, 1),
            "anger": round((anger_raw / total_raw) * 100, 1),
            "sadness": round((sadness_raw / total_raw) * 100, 1),
            "neutral": 0.0,
        }
        # Map dominant
        top = max(pct, key=pct.get)
        dominant = top.capitalize()

        word_count = len(full_text.split())
        density = total_raw / max(word_count, 1)
        if density < 0.03:
            intensity = "Low"
        elif density < 0.08:
            intensity = "Moderate"
        else:
            intensity = "High"

    explanation_parts = []
    if fear_raw > 0:
        explanation_parts.append(
            f"Fear signals detected (score {fear_raw:.1f}) via terms like: "
            f"{', '.join(fear_terms[:5]) if fear_terms else 'none'}."
        )
    if anger_raw > 0:
        explanation_parts.append(
            f"Anger signals detected (score {anger_raw:.1f}) via terms like: "
            f"{', '.join(anger_terms[:5]) if anger_terms else 'none'}."
        )
    if sadness_raw > 0:
        explanation_parts.append(
            f"Sadness signals detected (score {sadness_raw:.1f}) via terms like: "
            f"{', '.join(sadness_terms[:5]) if sadness_terms else 'none'}."
        )
    if not explanation_parts:
        explanation_parts.append("No strong emotional language detected; tone appears factual/neutral.")

    return {
        "dominant": dominant,
        "scores": {"fear": fear_raw, "anger": anger_raw, "sadness": sadness_raw},
        "percentages": pct,
        "fear_terms": fear_terms,
        "anger_terms": anger_terms,
        "sadness_terms": sadness_terms,
        "explanation": " ".join(explanation_parts),
        "intensity": intensity,
    }
