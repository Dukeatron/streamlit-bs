"""Every design value from Section 3.2 of the report, in one place."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = ROOT / "data" / "documents"
INDEX_DIR = ROOT / "index"
RESULTS_DIR = ROOT / "results"
QUERIES_FILE = ROOT / "eval" / "queries.json"

# Chunking. Sizes are in the embedding model's own tokens.
CHUNK_TOKENS = 220
CHUNK_OVERLAP = 40
MODEL_MAX_TOKENS = 256  # MiniLM silently drops everything after this (AI error E1)

# Retrieval
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 4

# Relevance gate: if the best chunk scores below this, decline without calling the LLM.
# The report's starting value was 0.45 (assumption A2). Re-set to 0.39 from the test-set score
# distribution, as the report planned; see results/EVALUATION.md.
STARTING_THRESHOLD = 0.45
THRESHOLD = 0.39

# If Gemini fails, show the guest only passages at least this similar. Between this and THRESHOLD a
# match can be unrelated: "where can I sleep tonight" once matched the bar at 0.43.
FALLBACK_THRESHOLD = 0.50

# Generation.
# The report specifies Gemini 2.5 Flash at temperature 0.1. Google retired that model on
# 1 December 2026: requests to "gemini-2.5-flash" are now silently answered by
# gemini-3.5-flash-lite. We name the real model so our results are honest about what ran.
# That model ignores `temperature`, so we do not send it.
# Source: https://ai.google.dev/gemini-api/docs/deprecations
GEMINI_MODEL = "gemini-3.5-flash-lite"

# For questions that have nothing to do with the hotel, which reception could not help with either.
OFF_TOPIC_MESSAGE = ("I can only help with questions about your stay at Hotel Aurelia Grand, so I'm unable to answer that. "
                     "Is there anything you'd like to know about the hotel?")

DECLINE_MESSAGE = "I don't have that information. Please contact the front desk (dial 0)."
