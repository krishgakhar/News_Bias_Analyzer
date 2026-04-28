import json
import re
import urllib.request
import urllib.error
from typing import Dict, Optional

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3"       # Override via analyse() call
FALLBACK_MODEL = "mistral"
REQUEST_TIMEOUT = 120          # seconds


def _call_ollama(prompt: str, model: str = DEFAULT_MODEL, system: str = "") -> str:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": True,
    }
    if system:
        payload["system"] = system

    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        full_response = []
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                    full_response.append(chunk.get("response", ""))
                    if chunk.get("done", False):
                        break
                except json.JSONDecodeError:
                    continue
        return "".join(full_response).strip()

    except urllib.error.URLError as e:
        raise ConnectionError(
            f"Cannot reach Ollama at {OLLAMA_URL}. "
            "Is Ollama running? Start it with: ollama serve"
        ) from e


def check_ollama_available() -> bool:
    """Return True if Ollama is reachable."""
    try:
        urllib.request.urlopen("http://localhost:11434", timeout=3)
        return True
    except Exception:
        return False


def get_available_models() -> list:
    """Return list of locally installed Ollama model names."""
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5) as resp:
            data = json.loads(resp.read().decode())
            return [m["name"] for m in data.get("models", [])]
    except Exception:
        return []


SYSTEM_PROMPT = """You are a political media analyst who produces concise, structured analysis.
You do NOT write introductions like "Sure!" or "Of course!".
You output ONLY the structured content requested.
Be specific, cite evidence from the text, and stay under 300 words total."""


def _prompt_bias_explanation(
    article_text: str,
    bias_label: str,
    bias_score: int,
    left_terms: list,
    right_terms: list,
) -> str:
    terms_info = ""
    if left_terms:
        terms_info += f"Left-leaning terms found: {', '.join(left_terms[:6])}\n"
    if right_terms:
        terms_info += f"Right-leaning terms found: {', '.join(right_terms[:6])}\n"

    return f"""ARTICLE TEXT:
\"\"\"{article_text[:1500]}\"\"\"

RULE-BASED ANALYSIS RESULT:
- Bias label: {bias_label}
- Bias score: {bias_score}/100 (0=hard left, 100=hard right, 50=neutral)
{terms_info}

TASK: Explain in 3-5 bullet points WHY this article leans {bias_label}.
Reference specific phrases, framing choices, or omissions from the text.
Format exactly as:
• [reason 1]
• [reason 2]
• [reason 3]
(add more if needed, but no intro text, no conclusion paragraph)"""


def _prompt_opposite_perspective(article_text: str, bias_label: str) -> str:
    opposite = "Right-Leaning" if "Left" in bias_label else "Left-Leaning" if "Right" in bias_label else "Alternative"
    return f"""ARTICLE TEXT:
\"\"\"{article_text[:1200]}\"\"\"

TASK: Write 3-4 bullet points showing how a {opposite} outlet would cover the SAME story differently.
Focus on: different word choices, omitted facts, alternative framing, different sources they'd cite.
Format exactly as:
• [point 1]
• [point 2]
• [point 3]
(no intro text, no conclusion)"""


def _prompt_summary(article_text: str) -> str:
    return f"""ARTICLE TEXT:
\"\"\"{article_text[:1500]}\"\"\"

TASK: Summarise this article in EXACTLY 2 sentences. Be factual and neutral.
Output only the 2 sentences, nothing else."""


def _prompt_verdict(
    bias_label: str,
    bias_score: int,
    dominant_emotion: str,
    emotion_intensity: str,
    highlighted_count: int,
) -> str:
    return f"""Based on these analysis results:
- Political bias: {bias_label} ({bias_score}/100)
- Dominant emotion: {dominant_emotion} ({emotion_intensity} intensity)
- Number of biased/emotional sentences: {highlighted_count}

TASK: Write a final verdict in this EXACT format (fill in the brackets):

VERDICT:
Bias Direction: [Left-Leaning / Neutral / Right-Leaning]
Confidence: [Low / Medium / High]
Emotional Manipulation: [None / Mild / Moderate / Heavy]
Overall Assessment: [1-2 sentence plain English assessment]
Reader Advisory: [1 sentence advice to the reader]"""

def analyse_with_llm(
    article_text: str,
    bias_result: Dict,
    emotion_result: Dict,
    highlighted_sentences: list,
    model: str = DEFAULT_MODEL,
) -> Dict:
    """
    Run all four LLM tasks and return a dict of results.

    Returns:
        {
          "summary": str,
          "bias_explanation": str,
          "opposite_perspective": str,
          "verdict": str,
          "model_used": str,
          "error": str | None,
        }
    """
    result = {
        "summary": "",
        "bias_explanation": "",
        "opposite_perspective": "",
        "verdict": "",
        "model_used": model,
        "error": None,
    }

    # Check connectivity first
    if not check_ollama_available():
        result["error"] = (
            "Ollama is not running. Start it with `ollama serve`, "
            "then pull a model with `ollama pull llama3`."
        )
        _fill_fallback(result, bias_result, emotion_result, highlighted_sentences)
        return result

    # Attempt chosen model; fall back if needed
    available = get_available_models()
    if model not in available and available:
        model = available[0]
        result["model_used"] = model
    elif not available:
        result["error"] = "No Ollama models installed. Run: ollama pull llama3"
        _fill_fallback(result, bias_result, emotion_result, highlighted_sentences)
        return result

    tasks = [
        ("summary",              _prompt_summary(article_text)),
        ("bias_explanation",     _prompt_bias_explanation(
                                    article_text,
                                    bias_result["label"],
                                    bias_result["bias_score"],
                                    bias_result["top_left_terms"],
                                    bias_result["top_right_terms"],
                                )),
        ("opposite_perspective", _prompt_opposite_perspective(article_text, bias_result["label"])),
        ("verdict",              _prompt_verdict(
                                    bias_result["label"],
                                    bias_result["bias_score"],
                                    emotion_result["dominant"],
                                    emotion_result["intensity"],
                                    len(highlighted_sentences),
                                )),
    ]

    for key, prompt in tasks:
        try:
            result[key] = _call_ollama(prompt, model=model, system=SYSTEM_PROMPT)
        except ConnectionError as e:
            result["error"] = str(e)
            _fill_fallback(result, bias_result, emotion_result, highlighted_sentences)
            return result
        except Exception as e:
            result[key] = f"[LLM error for {key}: {e}]"

    return result


def _fill_fallback(result: Dict, bias_result: Dict, emotion_result: Dict, highlighted_sentences: list):
    """Fill rule-based fallback text when Ollama is unavailable."""
    label = bias_result.get("label", "Unknown")
    score = bias_result.get("bias_score", 50)
    emotion = emotion_result.get("dominant", "Neutral")
    intensity = emotion_result.get("intensity", "Low")
    left_terms = bias_result.get("top_left_terms", [])
    right_terms = bias_result.get("top_right_terms", [])

    result["summary"] = (
        "(LLM unavailable — rule-based fallback) "
        f"The article leans {label} with a bias score of {score}/100. "
        f"The dominant emotional tone is {emotion} at {intensity} intensity."
    )

    if left_terms:
        terms_str = ", ".join(left_terms[:5])
        result["bias_explanation"] = (
            f"• The article uses left-coded language including: {terms_str}.\n"
            "• This framing tends to align with progressive or liberal perspectives.\n"
            "• (Full explanation requires Ollama — run `ollama serve` to enable.)"
        )
    elif right_terms:
        terms_str = ", ".join(right_terms[:5])
        result["bias_explanation"] = (
            f"• The article uses right-coded language including: {terms_str}.\n"
            "• This framing tends to align with conservative perspectives.\n"
            "• (Full explanation requires Ollama — run `ollama serve` to enable.)"
        )
    else:
        result["bias_explanation"] = "• No strong bias indicators detected by the rule-based system."

    opposite = "a conservative outlet" if "Left" in label else "a progressive outlet"
    result["opposite_perspective"] = (
        f"• {opposite.capitalize()} might frame this story with different emphasis.\n"
        "• (Full opposite-perspective analysis requires Ollama — run `ollama serve`.)"
    )

    result["verdict"] = (
        f"VERDICT:\n"
        f"Bias Direction: {label}\n"
        f"Confidence: Medium (rule-based only)\n"
        f"Emotional Manipulation: {intensity}\n"
        f"Overall Assessment: The article scores {score}/100 on the bias scale with {emotion.lower()} emotional tone.\n"
        f"Reader Advisory: Cross-reference with sources from multiple perspectives."
    )
