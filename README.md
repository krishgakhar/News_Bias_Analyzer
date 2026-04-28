# 🔍 Explainable News Bias Analyzer

A production-quality Streamlit application that analyses political bias and emotional tone in news articles using a **hybrid rule-based + LLM pipeline**.

---

## 🚀 Quick Start

### 1. Clone / copy the project

```
project/
├── app.py
├── requirements.txt
├── README.md
└── utils/
    ├── __init__.py
    ├── bias.py
    ├── emotion.py
    ├── highlighter.py
    └── llm.py
```

### 2. Install Python dependencies

```bash
pip install -r requirements.txt
```

Only **Streamlit** is needed from PyPI. Everything else uses the Python standard library.

### 3. Install and start Ollama (for LLM features)

> The app works without Ollama — it falls back to rule-based analysis only.

```bash
# Install Ollama: https://ollama.com
# macOS / Linux:
curl -fsSL https://ollama.com/install.sh | sh

# Pull a model (llama3 recommended, ~4 GB)
ollama pull llama3

# Start the Ollama server (keep this running in a separate terminal)
ollama serve
```

Supported models: `llama3`, `mistral`, `gemma`, any model you have pulled locally.

### 4. Run the app

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 🧠 How It Works

```
Input Text
    │
    ▼
┌────────────────────────────────┐
│  Text Preprocessing            │  split_sentences()
│  (sentence splitting)          │
└────────────────┬───────────────┘
                 │
    ┌────────────┴────────────┐
    ▼                         ▼
┌─────────────┐         ┌────────────────┐
│ Bias Scorer │         │ Emotion Scorer │
│ (bias.py)   │         │ (emotion.py)   │
│             │         │                │
│ Weighted    │         │ Weighted       │
│ keyword     │         │ keyword        │
│ lexicons    │         │ lexicons       │
│ Left/Right  │         │ Fear/Anger/    │
│ 0–100 score │         │ Sadness        │
└──────┬──────┘         └───────┬────────┘
       │                        │
       └──────────┬─────────────┘
                  ▼
    ┌─────────────────────────────┐
    │  Sentence Annotator         │  highlighter.py
    │  Tag biased sentences       │
    │  Left / Right / Emotional   │
    └─────────────┬───────────────┘
                  │
                  ▼
    ┌─────────────────────────────┐
    │  Ollama LLM                 │  llm.py
    │  (llama3 / mistral / etc.)  │
    │                             │
    │  • Article summary          │
    │  • Bias explanation         │
    │  • Opposite perspective     │
    │  • Final verdict            │
    └─────────────┬───────────────┘
                  │
                  ▼
    ┌─────────────────────────────┐
    │  Streamlit UI               │  app.py
    │  Bias meter                 │
    │  Emotion bars               │
    │  Highlighted sentences      │
    │  AI explanations            │
    │  Verdict                    │
    └─────────────────────────────┘
```

---

## 📊 Bias Score Interpretation

| Score Range | Label         | Colour |
|-------------|---------------|--------|
| 0 – 39      | Left-Leaning  | 🔵     |
| 40 – 60     | Neutral       | 🟢     |
| 61 – 100    | Right-Leaning | 🔴     |

The score is computed deterministically from a weighted keyword lexicon — not random, not black-box.

---

## 🎭 Emotion Detection

Three emotion dimensions are measured independently:

- **Fear** — crisis language, danger, threats, panic
- **Anger** — outrage, corruption, betrayal, injustice
- **Sadness** — tragedy, loss, grief, despair

Each returns a weighted raw score → normalised to percentages → dominant emotion identified.

---

## 🔦 Sentence Highlighting

Every sentence is scored individually. Sentences are highlighted if:
- They contain **left or right bias indicators** (strong / moderate / weak)
- They contain **emotional language** (fear / anger / sadness terms)

Colour coding:
- 🔵 Blue border = Left-leaning
- 🔴 Red/orange border = Right-leaning
- 🟣 Purple border = Emotionally charged

---

## ⚖️ Compare Mode

Paste two articles about the **same topic** from different outlets to compare:
- Bias scores side-by-side
- Emotion profiles
- Number of flagged sentences
- LLM-generated perspectives for each

---

## 📁 File Reference

| File | Purpose |
|------|---------|
| `app.py` | Streamlit UI, orchestration, HTML rendering |
| `utils/bias.py` | Weighted keyword lexicons, 0-100 bias scoring |
| `utils/emotion.py` | Fear/anger/sadness detection and scoring |
| `utils/highlighter.py` | Sentence splitting and bias annotation |
| `utils/llm.py` | Ollama REST API client, prompt engineering, fallback logic |

---

## 🛠 Troubleshooting

**"Ollama is not running"**
```bash
ollama serve
```

**"No models installed"**
```bash
ollama pull llama3      # ~4 GB, recommended
# or
ollama pull mistral     # ~4 GB, faster
```

**LLM response is slow**
- Normal for first request (model loads into RAM)
- Subsequent requests are faster
- Reduce `REQUEST_TIMEOUT` in `utils/llm.py` if needed

**Bias score seems off**
- The rule-based lexicon covers common political framing
- Very specialised articles (science, sports, entertainment) may score near 50
- LLM explanation will note when rule-based signals are weak

---

## 📜 License

MIT — free to use, modify, and distribute.
