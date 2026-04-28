from typing import List, Dict
import re


def split_sentences(text: str) -> List[str]:
    text = re.sub(r"\b(Mr|Mrs|Dr|Prof|Sr|Jr|vs|etc|U\.S|U\.K|e\.g|i\.e)\.", r"\1<ABBR>", text)
    # Split on sentence-ending punctuation followed by whitespace + capital
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z\"\'])', text)
    # Restore abbreviations
    sentences = [s.replace("<ABBR>", ".") for s in sentences]
    # Remove empty strings and strip
    sentences = [s.strip() for s in sentences if s.strip()]
    return sentences


def annotate_sentences(
    sentences: List[str],
    sentence_scores: List[Dict],       # from bias.compute_bias
    emotion_result: Dict,              # from emotion.analyse_emotion
) -> List[Dict]:
    """
    Pair each sentence with its bias scores and an annotation tag.

    Returns a list of:
        {
          "text": str,
          "left_score": float,
          "right_score": float,
          "bias_tag": "left" | "right" | "neutral",
          "bias_strength": "strong" | "moderate" | "weak" | "none",
          "left_hits": [str],
          "right_hits": [str],
          "is_emotional": bool,
          "emotion_hits": [str],
        }
    """
    # Collect ALL emotion terms for quick lookup
    fear_set = set(t.lower() for t in emotion_result.get("fear_terms", []))
    anger_set = set(t.lower() for t in emotion_result.get("anger_terms", []))
    sadness_set = set(t.lower() for t in emotion_result.get("sadness_terms", []))
    all_emotion_terms = fear_set | anger_set | sadness_set

    annotated = []
    for sentence, scores in zip(sentences, sentence_scores):
        ls = scores["left_score"]
        rs = scores["right_score"]
        net = rs - ls  # positive = right-leaning, negative = left-leaning

        # Determine tag
        if ls == 0 and rs == 0:
            bias_tag = "neutral"
            bias_strength = "none"
        elif abs(net) < 1.0:
            bias_tag = "neutral"
            bias_strength = "weak"
        elif net > 0:
            bias_tag = "right"
            bias_strength = "strong" if abs(net) >= 3 else "moderate"
        else:
            bias_tag = "left"
            bias_strength = "strong" if abs(net) >= 3 else "moderate"

        # Check for emotional content in this sentence
        sentence_lower = sentence.lower()
        emotion_hits = [t for t in all_emotion_terms if re.search(r"\b" + re.escape(t) + r"\b", sentence_lower)]
        is_emotional = len(emotion_hits) > 0

        annotated.append({
            "text": sentence,
            "left_score": ls,
            "right_score": rs,
            "bias_tag": bias_tag,
            "bias_strength": bias_strength,
            "left_hits": scores["left_hits"],
            "right_hits": scores["right_hits"],
            "is_emotional": is_emotional,
            "emotion_hits": emotion_hits[:5],
        })

    return annotated


def get_highlighted_sentences(annotated: List[Dict]) -> List[Dict]:
    """
    Filter to only sentences worth highlighting (biased or emotionally charged).
    Returns the same dict structure, sorted by absolute bias strength.
    """
    highlighted = [
        s for s in annotated
        if s["bias_tag"] != "neutral" or s["is_emotional"]
    ]

    # Sort: strong bias first
    strength_order = {"strong": 0, "moderate": 1, "weak": 2, "none": 3}
    highlighted.sort(key=lambda x: strength_order.get(x["bias_strength"], 3))

    return highlighted
