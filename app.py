"""
app.py — Explainable News Bias Analyzer
Streamlit frontend that orchestrates the full hybrid pipeline.

Run with:  streamlit run app.py
"""

import streamlit as st
import time
from typing import Dict, Optional

# Internal modules
from utils.highlighter import split_sentences, annotate_sentences, get_highlighted_sentences
from utils.bias import compute_bias
from utils.emotion import analyse_emotion
from utils.llm import analyse_with_llm, check_ollama_available, get_available_models

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="News Bias Analyzer",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS  (dark editorial aesthetic)
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@700;900&family=IBM+Plex+Sans:wght@300;400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap');

/* ── Base ──────────────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}
.stApp {
    background: #0d0f14;
    color: #e8e6e1;
}

/* ── Headlines ─────────────────────────────────────────── */
h1 { font-family: 'Playfair Display', serif !important; font-size: 2.6rem !important; color: #f5f0e8 !important; letter-spacing: -0.02em !important; }
h2 { font-family: 'Playfair Display', serif !important; font-size: 1.5rem !important; color: #c9b99a !important; }
h3 { font-family: 'IBM Plex Sans', sans-serif !important; font-weight: 600 !important; color: #e8e6e1 !important; font-size: 0.95rem !important; text-transform: uppercase !important; letter-spacing: 0.1em !important; }

/* ── Sidebar ────────────────────────────────────────────── */
[data-testid="stSidebar"] { background: #13161d !important; border-right: 1px solid #1f2330; }
[data-testid="stSidebar"] * { color: #c5c2bb !important; }

/* ── Cards ─────────────────────────────────────────────── */
.card {
    background: #151820;
    border: 1px solid #1f2330;
    border-radius: 8px;
    padding: 1.4rem 1.6rem;
    margin-bottom: 1rem;
}
.card-accent-left  { border-left: 4px solid #4a9eff; }
.card-accent-right { border-left: 4px solid #ff6b4a; }
.card-accent-neutral { border-left: 4px solid #6bcf7f; }
.card-accent-emotion { border-left: 4px solid #bf7fff; }
.card-accent-llm   { border-left: 4px solid #ffd84a; }

/* ── Bias meter ─────────────────────────────────────────── */
.bias-bar-wrapper {
    position: relative;
    height: 28px;
    background: linear-gradient(to right, #1a4fa0, #1f2330 45%, #1f2330 55%, #a03020);
    border-radius: 14px;
    overflow: hidden;
    margin: 0.8rem 0;
    border: 1px solid #2a2f3e;
}
.bias-bar-needle {
    position: absolute;
    top: 0; bottom: 0;
    width: 4px;
    background: #f5f0e8;
    border-radius: 2px;
    box-shadow: 0 0 8px rgba(245,240,232,0.8);
}
.bias-labels {
    display: flex;
    justify-content: space-between;
    font-size: 0.72rem;
    color: #888;
    font-family: 'IBM Plex Mono', monospace;
    margin-top: 0.3rem;
}

/* ── Emotion bars ─────────────────────────────────────────── */
.emotion-row { margin: 0.5rem 0; }
.emotion-label { font-size: 0.8rem; color: #aaa; font-family: 'IBM Plex Mono', monospace; text-transform: uppercase; letter-spacing: 0.07em; margin-bottom: 0.2rem; }
.emotion-bar-bg { background: #1a1e28; border-radius: 4px; height: 10px; overflow: hidden; }
.emotion-bar-fill { height: 100%; border-radius: 4px; }
.fear-fill   { background: linear-gradient(to right, #7a2020, #ff4a4a); }
.anger-fill  { background: linear-gradient(to right, #7a4a00, #ff9900); }
.sadness-fill { background: linear-gradient(to right, #1a3a6a, #4a8aff); }

/* ── Sentence highlights ─────────────────────────────────── */
.sent-left-strong  { background: rgba(74,158,255,0.18); border-left: 3px solid #4a9eff; padding: 0.5rem 0.8rem; border-radius: 0 6px 6px 0; margin: 0.4rem 0; font-size: 0.9rem; line-height: 1.6; }
.sent-left-moderate { background: rgba(74,158,255,0.09); border-left: 2px solid #3a7acc; padding: 0.5rem 0.8rem; border-radius: 0 6px 6px 0; margin: 0.4rem 0; font-size: 0.9rem; line-height: 1.6; }
.sent-right-strong  { background: rgba(255,107,74,0.18); border-left: 3px solid #ff6b4a; padding: 0.5rem 0.8rem; border-radius: 0 6px 6px 0; margin: 0.4rem 0; font-size: 0.9rem; line-height: 1.6; }
.sent-right-moderate { background: rgba(255,107,74,0.09); border-left: 2px solid #cc4a2a; padding: 0.5rem 0.8rem; border-radius: 0 6px 6px 0; margin: 0.4rem 0; font-size: 0.9rem; line-height: 1.6; }
.sent-emotional { background: rgba(191,127,255,0.09); border-left: 2px solid #bf7fff; padding: 0.5rem 0.8rem; border-radius: 0 6px 6px 0; margin: 0.4rem 0; font-size: 0.9rem; line-height: 1.6; }
.sent-tag { display: inline-block; font-size: 0.65rem; font-family: 'IBM Plex Mono', monospace; letter-spacing: 0.08em; text-transform: uppercase; padding: 0.1rem 0.4rem; border-radius: 3px; margin-right: 0.5rem; vertical-align: middle; }
.tag-left   { background: #1a3a6a; color: #4a9eff; }
.tag-right  { background: #4a1a10; color: #ff6b4a; }
.tag-emotion { background: #2a1a4a; color: #bf7fff; }

/* ── LLM sections ─────────────────────────────────────────── */
.llm-content { font-size: 0.9rem; line-height: 1.75; color: #d0cdc5; white-space: pre-wrap; }
.llm-content p { margin: 0.4rem 0; }

/* ── Verdict box ──────────────────────────────────────────── */
.verdict-box {
    background: linear-gradient(135deg, #15181e 0%, #1a1f2e 100%);
    border: 1px solid #2f3548;
    border-radius: 10px;
    padding: 1.6rem 2rem;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.85rem;
    color: #e8e6e1;
    line-height: 2;
}

/* ── Compare mode ─────────────────────────────────────────── */
.compare-header {
    font-family: 'Playfair Display', serif;
    font-size: 1.1rem;
    color: #c9b99a;
    border-bottom: 1px solid #2a2f3e;
    padding-bottom: 0.5rem;
    margin-bottom: 1rem;
}

/* ── Status pill ──────────────────────────────────────────── */
.status-pill {
    display: inline-block;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 0.25rem 0.7rem;
    border-radius: 20px;
    margin-right: 0.5rem;
}
.pill-ok  { background: #0d2b1a; color: #4caf7a; border: 1px solid #1e5534; }
.pill-err { background: #2b0d0d; color: #ff6b6b; border: 1px solid #5c1a1a; }
.pill-warn { background: #2b200d; color: #ffb84a; border: 1px solid #5c4010; }

/* ── Divider ──────────────────────────────────────────────── */
hr { border-color: #1f2330 !important; }

/* ── Streamlit overrides ──────────────────────────────────── */
.stTextArea textarea { background: #151820 !important; color: #e8e6e1 !important; border: 1px solid #2a2f3e !important; border-radius: 8px !important; font-family: 'IBM Plex Sans', sans-serif !important; font-size: 0.9rem !important; }
.stTextArea textarea:focus { border-color: #4a9eff !important; box-shadow: 0 0 0 2px rgba(74,158,255,0.15) !important; }
.stButton > button { background: linear-gradient(135deg, #1a3a6a, #2a5aaa) !important; color: #f0eee8 !important; border: none !important; border-radius: 6px !important; font-family: 'IBM Plex Sans', sans-serif !important; font-weight: 600 !important; font-size: 0.9rem !important; letter-spacing: 0.04em !important; padding: 0.6rem 1.8rem !important; transition: all 0.2s !important; }
.stButton > button:hover { background: linear-gradient(135deg, #2a5aaa, #3a7acc) !important; transform: translateY(-1px) !important; }
.stSelectbox > div > div { background: #151820 !important; color: #e8e6e1 !important; border-color: #2a2f3e !important; }
[data-testid="stMetricValue"] { color: #f5f0e8 !important; font-family: 'IBM Plex Mono', monospace !important; }

/* ── Info box ─────────────────────────────────────────────── */
.info-box { background: #0d1520; border: 1px solid #1a3050; border-radius: 6px; padding: 0.8rem 1rem; font-size: 0.82rem; color: #8ab0d0; line-height: 1.6; font-family: 'IBM Plex Mono', monospace; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------

def render_bias_bar(score: int) -> str:
    """Generate the HTML for the custom bias meter."""
    left_pct = score  # needle position as percentage
    return f"""
    <div class="bias-bar-wrapper">
        <div class="bias-bar-needle" style="left: calc({left_pct}% - 2px);"></div>
    </div>
    <div class="bias-labels">
        <span>◀ LEFT (0)</span>
        <span>NEUTRAL (50)</span>
        <span>RIGHT (100) ▶</span>
    </div>
    """


def render_emotion_bars(pct: Dict) -> str:
    """Generate HTML emotion bar chart."""
    fear = pct.get("fear", 0)
    anger = pct.get("anger", 0)
    sadness = pct.get("sadness", 0)

    return f"""
    <div class="emotion-row">
        <div class="emotion-label">Fear &nbsp; {fear:.0f}%</div>
        <div class="emotion-bar-bg"><div class="emotion-bar-fill fear-fill" style="width:{min(fear,100)}%;"></div></div>
    </div>
    <div class="emotion-row">
        <div class="emotion-label">Anger &nbsp; {anger:.0f}%</div>
        <div class="emotion-bar-bg"><div class="emotion-bar-fill anger-fill" style="width:{min(anger,100)}%;"></div></div>
    </div>
    <div class="emotion-row">
        <div class="emotion-label">Sadness &nbsp; {sadness:.0f}%</div>
        <div class="emotion-bar-bg"><div class="emotion-bar-fill sadness-fill" style="width:{min(sadness,100)}%;"></div></div>
    </div>
    """


def render_highlighted_sentence(s: Dict) -> str:
    """Render a single highlighted sentence as HTML."""
    text = s["text"]
    tag = s["bias_tag"]
    strength = s["bias_strength"]
    is_emotional = s["is_emotional"]

    if tag == "left":
        css_class = f"sent-left-{strength}" if strength in ("strong", "moderate") else "sent-left-moderate"
        tag_html = '<span class="sent-tag tag-left">◀ LEFT</span>'
        if strength == "strong":
            tag_html = '<span class="sent-tag tag-left">◀◀ STRONG LEFT</span>'
        terms = ", ".join(s.get("left_hits", [])[:3])
        detail = f'<span style="font-size:0.72rem; color:#6688aa; font-family:monospace;"> [{terms}]</span>' if terms else ""
    elif tag == "right":
        css_class = f"sent-right-{strength}" if strength in ("strong", "moderate") else "sent-right-moderate"
        tag_html = '<span class="sent-tag tag-right">RIGHT ▶</span>'
        if strength == "strong":
            tag_html = '<span class="sent-tag tag-right">STRONG RIGHT ▶▶</span>'
        terms = ", ".join(s.get("right_hits", [])[:3])
        detail = f'<span style="font-size:0.72rem; color:#aa6644; font-family:monospace;"> [{terms}]</span>' if terms else ""
    else:
        css_class = "sent-emotional"
        tag_html = '<span class="sent-tag tag-emotion">⚡ EMOTIONAL</span>'
        terms = ", ".join(s.get("emotion_hits", [])[:3])
        detail = f'<span style="font-size:0.72rem; color:#8866aa; font-family:monospace;"> [{terms}]</span>' if terms else ""

    return f'<div class="{css_class}">{tag_html}{text}{detail}</div>'


def run_full_analysis(article_text: str, model: str) -> Dict:
    """
    Execute the complete hybrid pipeline:
    Text → Sentence split → Rule-based (bias + emotion) → Highlight → LLM

    Returns a dict with all result sub-dicts.
    """
    # 1. Split into sentences
    sentences = split_sentences(article_text)

    # 2. Rule-based bias scoring
    bias_result = compute_bias(sentences)

    # 3. Emotion analysis
    emotion_result = analyse_emotion(sentences)

    # 4. Annotate sentences and get highlights
    annotated = annotate_sentences(sentences, bias_result["sentence_scores"], emotion_result)
    highlighted = get_highlighted_sentences(annotated)

    # 5. LLM analysis
    llm_result = analyse_with_llm(article_text, bias_result, emotion_result, highlighted, model=model)

    return {
        "sentences": sentences,
        "bias": bias_result,
        "emotion": emotion_result,
        "annotated": annotated,
        "highlighted": highlighted,
        "llm": llm_result,
    }


def render_analysis_panel(results: Dict, label: str = ""):
    """Render the full analysis for one article."""
    bias = results["bias"]
    emotion = results["emotion"]
    highlighted = results["highlighted"]
    llm = results["llm"]

    if label:
        st.markdown(f'<div class="compare-header">📄 {label}</div>', unsafe_allow_html=True)

    # ── Row 1: Bias Score + Emotion ──────────────────────────
    col_bias, col_emotion = st.columns(2)

    with col_bias:
        score = bias["bias_score"]
        label_color = "#4a9eff" if bias["label"] == "Left-Leaning" else "#ff6b4a" if bias["label"] == "Right-Leaning" else "#6bcf7f"
        accent = "left" if "Left" in bias["label"] else "right" if "Right" in bias["label"] else "neutral"
        st.markdown(f"""
        <div class="card card-accent-{accent}">
            <h3>⚖ Political Bias</h3>
            <div style="font-size:2rem; font-weight:700; color:{label_color}; font-family:'IBM Plex Mono',monospace; margin:0.3rem 0;">
                {score}/100
            </div>
            <div style="color:{label_color}; font-size:1rem; font-weight:600; margin-bottom:0.8rem;">
                {bias['label']}
            </div>
            {render_bias_bar(score)}
        </div>
        """, unsafe_allow_html=True)

    with col_emotion:
        dom_color = {"Fear": "#ff4a4a", "Anger": "#ff9900", "Sadness": "#4a8aff", "Neutral": "#6bcf7f"}.get(emotion["dominant"], "#aaa")
        intensity_color = {"High": "#ff4a4a", "Moderate": "#ffb84a", "Low": "#6bcf7f"}.get(emotion["intensity"], "#aaa")
        st.markdown(f"""
        <div class="card card-accent-emotion">
            <h3>🎭 Emotional Tone</h3>
            <div style="font-size:1.7rem; font-weight:700; color:{dom_color}; font-family:'IBM Plex Mono',monospace; margin:0.3rem 0;">
                {emotion['dominant']}
            </div>
            <div style="color:{intensity_color}; font-size:0.85rem; margin-bottom:0.8rem;">
                Intensity: <strong>{emotion['intensity']}</strong>
            </div>
            {render_emotion_bars(emotion['percentages'])}
        </div>
        """, unsafe_allow_html=True)

    # ── Emotion Explanation ──────────────────────────────────
    st.markdown(f"""
    <div class="card">
        <h3>💬 Emotion Explanation</h3>
        <div class="llm-content" style="color:#b0acaa;">{emotion['explanation']}</div>
    </div>
    """, unsafe_allow_html=True)

    # ── LLM Error Warning ────────────────────────────────────
    if llm.get("error"):
        st.markdown(f"""
        <div class="info-box">
            ⚠ <strong>LLM Note:</strong> {llm['error']}<br>
            Showing rule-based fallback analysis below.
        </div>
        <br>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div style="font-size:0.72rem; color:#555; font-family:monospace; margin-bottom:0.5rem;">
            🤖 LLM analysis via model: <strong style="color:#888;">{llm.get('model_used','')}</strong>
        </div>
        """, unsafe_allow_html=True)

    # ── Article Summary ──────────────────────────────────────
    if llm.get("summary"):
        st.markdown(f"""
        <div class="card card-accent-llm">
            <h3>📋 Article Summary (AI)</h3>
            <div class="llm-content">{llm['summary']}</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Highlighted Sentences ────────────────────────────────
    if highlighted:
        sentences_html = "".join(render_highlighted_sentence(s) for s in highlighted[:15])
        st.markdown(f"""
        <div class="card">
            <h3>🔦 Highlighted Biased/Emotional Sentences ({len(highlighted)} found)</h3>
            <div style="margin-top:0.8rem;">
                {sentences_html}
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="card">
            <h3>🔦 Highlighted Sentences</h3>
            <div style="color:#666; font-size:0.88rem;">No strongly biased or emotional sentences detected.</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Bias Explanation (LLM) ───────────────────────────────
    if llm.get("bias_explanation"):
        st.markdown(f"""
        <div class="card card-accent-llm">
            <h3>🧠 Why Is This Article Biased? (AI Reasoning)</h3>
            <div class="llm-content">{llm['bias_explanation']}</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Opposite Perspective ─────────────────────────────────
    if llm.get("opposite_perspective"):
        opp_color = "#ff6b4a" if "Left" in bias["label"] else "#4a9eff" if "Right" in bias["label"] else "#6bcf7f"
        opp_label = "Right-Leaning Counter" if "Left" in bias["label"] else "Left-Leaning Counter" if "Right" in bias["label"] else "Alternative Perspective"
        st.markdown(f"""
        <div class="card" style="border-left: 4px solid {opp_color};">
            <h3>🔄 Opposite Perspective: {opp_label}</h3>
            <div class="llm-content">{llm['opposite_perspective']}</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Final Verdict ────────────────────────────────────────
    if llm.get("verdict"):
        st.markdown(f"""
        <div class="verdict-box">
            <div style="font-size:0.7rem; letter-spacing:0.15em; color:#888; margin-bottom:0.8rem;">FINAL ANALYSIS VERDICT</div>
            {llm['verdict']}
        </div>
        """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")

    # Mode selector
    mode = st.radio(
        "Analysis Mode",
        ["Single Article", "Compare Two Articles"],
        index=0,
    )

    st.markdown("---")
    st.markdown("### 🤖 LLM Model")

    # Ollama status
    ollama_ok = check_ollama_available()
    if ollama_ok:
        available_models = get_available_models()
        if available_models:
            st.markdown('<span class="status-pill pill-ok">● OLLAMA ONLINE</span>', unsafe_allow_html=True)
            selected_model = st.selectbox("Model", available_models, index=0)
        else:
            st.markdown('<span class="status-pill pill-warn">● OLLAMA: NO MODELS</span>', unsafe_allow_html=True)
            st.caption("Run: `ollama pull llama3`")
            selected_model = "llama3"
    else:
        st.markdown('<span class="status-pill pill-err">● OLLAMA OFFLINE</span>', unsafe_allow_html=True)
        st.caption("Run: `ollama serve`")
        selected_model = "llama3"

    st.markdown("---")
    st.markdown("### 📌 About")
    st.markdown("""
    <div style="font-size:0.78rem; color:#888; line-height:1.7;">
    Hybrid pipeline:<br>
    <strong style="color:#aaa;">Rule-Based</strong> → keyword scoring<br>
    <strong style="color:#aaa;">LLM (Ollama)</strong> → reasoning, perspective<br><br>
    Score legend:<br>
    <span style="color:#4a9eff;">■</span> 0–39 = Left-Leaning<br>
    <span style="color:#6bcf7f;">■</span> 40–60 = Neutral<br>
    <span style="color:#ff6b4a;">■</span> 61–100 = Right-Leaning
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Main Header
# ---------------------------------------------------------------------------

st.markdown("""
<div style="margin-bottom:2rem;">
    <h1>🔍 News Bias Analyzer</h1>
    <div style="font-size:1rem; color:#888; font-family:'IBM Plex Sans',sans-serif; margin-top:-0.5rem;">
        Explainable political bias & emotional tone analysis — hybrid rule-based + LLM pipeline
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# ---------------------------------------------------------------------------
# SINGLE ARTICLE MODE
# ---------------------------------------------------------------------------

if mode == "Single Article":

    st.markdown("### 📰 Paste Your News Article")

    article_input = st.text_area(
        label="Article text",
        height=250,
        placeholder="Paste the full text of a news article here...\n\nExample: 'The government's latest budget proposal has sparked outrage among progressive groups, who warn that deep cuts to social welfare programs will devastate vulnerable communities...'",
        label_visibility="collapsed",
    )

    col_btn, col_count = st.columns([1, 3])
    with col_btn:
        analyze_btn = st.button("🔍 Analyze Article", use_container_width=True)
    with col_count:
        if article_input:
            word_count = len(article_input.split())
            sent_count = len([s for s in article_input.split('.') if s.strip()])
            st.markdown(
                f'<div style="font-size:0.78rem; color:#666; font-family:monospace; padding-top:0.7rem;">'
                f'~{word_count} words · ~{sent_count} sentences</div>',
                unsafe_allow_html=True
            )

    if analyze_btn:
        if not article_input or len(article_input.strip()) < 50:
            st.warning("Please paste a news article with at least 50 characters.")
        else:
            with st.spinner("Running hybrid analysis pipeline…"):
                t0 = time.time()
                results = run_full_analysis(article_input.strip(), model=selected_model)
                elapsed = time.time() - t0

            st.markdown(f"""
            <div style="font-size:0.72rem; color:#444; font-family:monospace; margin-bottom:1.5rem;">
                ✓ Analysis completed in {elapsed:.1f}s &nbsp;|&nbsp;
                {len(results['sentences'])} sentences processed &nbsp;|&nbsp;
                {len(results['highlighted'])} flagged sentences
            </div>
            """, unsafe_allow_html=True)

            st.markdown("---")
            render_analysis_panel(results)


# ---------------------------------------------------------------------------
# COMPARE MODE
# ---------------------------------------------------------------------------

else:
    st.markdown("### 📰 Compare Two Articles Side-by-Side")
    st.markdown(
        '<div style="font-size:0.82rem; color:#666; margin-bottom:1rem;">Paste two different articles covering the same topic to compare their bias profiles.</div>',
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div style="color:#4a9eff; font-weight:600; font-size:0.85rem; margin-bottom:0.3rem; font-family:monospace;">ARTICLE A</div>', unsafe_allow_html=True)
        article_a = st.text_area(
            "Article A",
            height=200,
            placeholder="Paste Article A here…",
            label_visibility="collapsed",
            key="article_a",
        )

    with col_b:
        st.markdown('<div style="color:#ff6b4a; font-weight:600; font-size:0.85rem; margin-bottom:0.3rem; font-family:monospace;">ARTICLE B</div>', unsafe_allow_html=True)
        article_b = st.text_area(
            "Article B",
            height=200,
            placeholder="Paste Article B here…",
            label_visibility="collapsed",
            key="article_b",
        )

    compare_btn = st.button("⚖️ Compare Articles", use_container_width=False)

    if compare_btn:
        if not article_a or not article_b:
            st.warning("Please provide both articles.")
        elif len(article_a.strip()) < 50 or len(article_b.strip()) < 50:
            st.warning("Each article must be at least 50 characters long.")
        else:
            with st.spinner("Analyzing both articles…"):
                t0 = time.time()
                results_a = run_full_analysis(article_a.strip(), model=selected_model)
                results_b = run_full_analysis(article_b.strip(), model=selected_model)
                elapsed = time.time() - t0

            st.markdown(f'<div style="font-size:0.72rem; color:#444; font-family:monospace; margin-bottom:1rem;">✓ Comparison completed in {elapsed:.1f}s</div>', unsafe_allow_html=True)

            # ── Quick Comparison Summary Bar ─────────────────
            ba = results_a["bias"]
            bb = results_b["bias"]
            ea = results_a["emotion"]
            eb = results_b["emotion"]

            st.markdown("""
            <div class="card">
                <h3>⚡ Quick Comparison</h3>
            """, unsafe_allow_html=True)

            qcol1, qcol2, qcol3 = st.columns(3)
            with qcol1:
                delta = bb["bias_score"] - ba["bias_score"]
                direction = "→ B more right" if delta > 0 else "← B more left" if delta < 0 else "= Equal"
                st.metric("Bias Score A", f"{ba['bias_score']}/100", label_visibility="visible")
                st.metric("Bias Score B", f"{bb['bias_score']}/100", delta=f"{delta:+d} pts ({direction})", label_visibility="visible")
            with qcol2:
                st.metric("Article A Emotion", ea["dominant"], ea["intensity"])
                st.metric("Article B Emotion", eb["dominant"], eb["intensity"])
            with qcol3:
                st.metric("A Flagged Sentences", len(results_a["highlighted"]))
                st.metric("B Flagged Sentences", len(results_b["highlighted"]))

            st.markdown("</div>", unsafe_allow_html=True)

            st.markdown("---")

            # ── Side-by-side panels ──────────────────────────
            col_panel_a, col_panel_b = st.columns(2)
            with col_panel_a:
                render_analysis_panel(results_a, label="Article A")
            with col_panel_b:
                render_analysis_panel(results_b, label="Article B")
