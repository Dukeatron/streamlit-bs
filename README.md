# The Always-On Concierge

A retrieval-augmented (RAG) chatbot that answers hotel guests' questions from the hotel's own documents,
and hands off to the front desk when it can't. Built from `Concierge_EndTerm_Submission_PDF.pdf` ("the report").

> **Hotel Aurelia Grand is fictional.** Every document in `data/` is synthetic and was written by an AI tool
> (Claude) for this project.

## Set up

Needs Python 3.12.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
```

Get a free Gemini key at <https://aistudio.google.com/apikey> and paste it into `.env`.

## Host it on Streamlit Community Cloud

1. Push this folder to GitHub. `.env` is never uploaded, so the key has to be added in step 3.
2. At <https://share.streamlit.io>, choose **Create app**, pick the repository, branch `main` and file `app.py`.
3. Open **Advanced settings**, choose **Python 3.12**, and paste this under **Secrets**:
   ```toml
   GEMINI_API_KEY = "your key"
   ```
4. Deploy. The first start takes a few minutes; later pushes update the app by themselves.

If the sidebar says "Gemini is not connected", the secret is missing: **Manage app > Settings > Secrets**, then **Reboot**.

## Run

| Command | What it does |
|---|---|
| `streamlit run app.py` | Opens the chatbot |
| `python scripts/evaluate.py` | Runs the 30-query evaluation and writes `results/EVALUATION.md` |
| `python scripts/compare_prompts.py` | Runs prompts v1, v2 and v3 on three questions and writes `results/prompt_comparison.md` |
| `python scripts/build_index.py` | Rebuilds the index and prints document, page and chunk counts |
| `python scripts/make_pdfs.py` | Regenerates the hotel PDFs from `data/source/` |
| `pytest` | Runs the tests (no API key needed) |

### Finishing the evaluation

1. Add the API key and run `python scripts/evaluate.py`. If the free tier runs out, run it again later; it carries on.
2. Open `results/judging.csv`. For each answer, put `y` or `n` under **correct** (matches the expected answer) and
   **grounded** (every claim appears in the retrieved chunks), and your name under **judge**.
3. Run `python scripts/evaluate.py` again. All four metrics are now in `results/EVALUATION.md`.

## How it works

| Step in the report (3.1) | Code |
|---|---|
| 1. Indexing: clean, chunk, embed, store | `concierge/preprocess.py`, `chunking.py`, `store.py` |
| 2. Retrieval: fix typos, then find the 4 most similar chunks | `concierge/spelling.py`, `store.py` |
| 3. Relevance gate, then off-topic or front desk | `concierge/bot.py`, `scope.py` |
| 4. Generation with the v3 prompt | `concierge/llm.py` |
| 5. Interface | `app.py` |
| 6. Evaluation | `eval/queries.json`, `scripts/evaluate.py` |

Greetings, thanks and similar messages get a fixed reply from `concierge/smalltalk.py` and skip all of these steps.

Every design value (chunk size, threshold, model and so on) is in `concierge/config.py`.

## Where the build differs from the report

| Report says | Built | Why |
|---|---|---|
| Gemini 2.5 Flash | Gemini 3.5 Flash-Lite | [Google retired 2.5 Flash on 1 December 2026](https://ai.google.dev/gemini-api/docs/deprecations) and silently sends its requests to 3.5 Flash-Lite. Naming the real model keeps the results honest. |
| Temperature 0.1 | Not set | [3.5 Flash-Lite ignores temperature](https://ai.google.dev/gemini-api/docs/whats-new-gemini-3.6#sampling-parameter-deprecation). |
| Threshold 0.45 (starting value) | 0.39 | Re-set from the test-set scores, as the report planned. See `results/EVALUATION.md`. |
| Nothing about typos | Spelling is corrected before searching | The embedding model cannot read misspelled words, so "wen is brekfast" was refused. Corrections only go towards words in the hotel's documents. Gemini still sees what the guest typed. |
| Nothing about small talk | Fixed replies to greetings, thanks and goodbyes | The relevance gate was sending "hello" to the front desk. No LLM call, so nothing can be invented. |
| One vector per chunk | Also one per table row and per question heading | A whole menu or FAQ answer in one vector was too diluted to match "how much is a beer" or "i'm hungry", so the gate refused them. Tables still stay in one chunk, as planned. |
| Every decline goes to the front desk | Off-topic questions are politely declined instead | Reception cannot help with "who won the cricket?". Guests with a hotel need the documents don't cover, including emergencies, still get the front desk. |
| About 10 documents, 30 pages, 110 chunks | 11 documents, 30 pages, 127 chunks | Final counts from the indexing script. A rooms guide and five FAQ entries were added after testing, because "Where can I sleep?" had no answer. |
| 40-token overlap | Built, but never triggered | Every section fits within 220 tokens, so none is split. |

The follow-up question for vague queries ("Is it open?") is not built, because the report lists it as planned only.
