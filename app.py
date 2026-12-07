"""Step 5 - The guest-facing chat.    streamlit run app.py"""
import hashlib
import html
import os

import streamlit as st

from concierge import bot, config, llm

st.set_page_config(page_title="The Always-On Concierge", page_icon="🛎️", layout="centered")

EXAMPLES = ["What time is checkout?", "How do I connect to the Wi-Fi?", "When is breakfast?",
            "Is the pool open late, and do I need a towel?", "How much does it cost to bring my dog?",
            "How do I get to the airport?"]

st.html("""<style>
.masthead { border-bottom: 3px solid #C9A25B; padding-bottom: .9rem; }
.masthead .eyebrow { color: #86662B; letter-spacing: .14em; font-size: .78rem; text-transform: uppercase; }
.masthead h1 { font-family: Georgia, serif; font-weight: 400; font-size: 2.4rem; margin: .2rem 0 .3rem; padding: 0; color: #0B1320; }
.masthead h1 em { color: #9C7A3C; }
.masthead p { color: #4A5568; margin: 0; }
.synthetic { background: #FAF7F0; border-left: 4px solid #C9A25B; padding: .5rem .9rem; font-size: .85rem; margin-top: .9rem; color: #0B1320; }
.declined { background: #0B1320; color: #FFFFFF; border-radius: 8px; padding: .9rem 1.1rem; }
.declined strong { color: #E5C583; display: block; margin-bottom: .25rem; }
</style>
<div class="masthead">
  <div class="eyebrow">Hotel Aurelia Grand</div>
  <h1>The Always-On <em>Concierge</em></h1>
  <p>Ask about your stay. Answers come only from the hotel's own documents.</p>
</div>
<div class="synthetic"><b>Synthetic demo.</b> Hotel Aurelia Grand is fictional, and so is all the information about it.</div>""")


if not llm.api_key():       # hosted: the key comes from Streamlit's Secrets, because .env is never uploaded
    try:
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
    except (KeyError, FileNotFoundError):
        pass


def version() -> str:
    """Changes when the code or the hotel's documents do, so that pushing an update replaces the cached bot."""
    files = sorted([*(config.ROOT / "concierge").glob("*.py"), *config.DOCUMENTS_DIR.glob("*.pdf")])
    return hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()


@st.cache_resource(show_spinner="Opening the concierge desk…", max_entries=1)
def load_concierge(version: str) -> bot.Concierge:
    return bot.Concierge()


def concierge() -> bot.Concierge:
    return load_concierge(version())


def show_sources(reply: bot.Reply, label: str) -> None:
    with st.expander(label):
        for chunk, score in reply.sources:
            st.markdown(f"**{chunk.file}** · {chunk.section} · score {score:.2f} · effective {chunk.effective}")
            st.text(chunk.text)


def show(reply: bot.Reply) -> None:
    passages = [chunk for chunk, score in reply.sources[:2] if score >= config.FALLBACK_THRESHOLD]
    if reply.status == bot.ERROR and passages:
        # Gemini failed, but the search worked: show the guest the hotel's own words instead.
        st.markdown("Here is what the hotel's documents say:")
        for chunk in passages:
            st.markdown(f"**{chunk.section}** · {chunk.file}")
            st.markdown(chunk.text.replace("\n", "  \n"))
        st.caption("Still unsure? Dial 0 for the front desk.")
        with st.expander("Details for staff"):
            st.text(f"The AI model could not be reached, so the documents are shown instead. {reply.error}")
    elif reply.status == bot.ERROR:
        st.error("Sorry, something went wrong and I can't answer right now. Please contact the front desk (dial 0).")
        with st.expander("Details for staff"):
            st.text(reply.error)
    elif reply.status == bot.OFF_TOPIC:
        st.markdown(reply.text)
    elif reply.declined:
        st.html(f'<div class="declined"><strong>Passed to the front desk</strong>{html.escape(reply.text)}</div>')
        with st.expander("Why was this passed to the front desk?"):
            if reply.status == bot.DECLINED_BY_GATE:
                st.write(f"Nothing in the hotel's documents was similar enough to the question. The best match scored "
                         f"{reply.best_score:.2f}, below the {config.THRESHOLD:.2f} threshold, so the AI model was not called.")
            else:
                st.write("The hotel's documents mention related topics, but the AI model did not find the answer in them.")
    else:
        st.markdown(reply.text)
        if reply.sources:       # small talk has none
            show_sources(reply, f"Sources ({len(reply.sources)})")


# --- The conversation --------------------------------------------------------------------

st.session_state.setdefault("history", [])
typed = st.chat_input("Ask the concierge a question")
question = st.session_state.pop("example", None) or (typed or "").strip()

if not st.session_state.history and not question:      # empty state
    st.subheader("Good day. How may I help?")
    st.caption("Typical questions (illustrative)")
    columns = st.columns(2)
    for i, example in enumerate(EXAMPLES):
        columns[i % 2].button(example, width="stretch", on_click=st.session_state.__setitem__, args=("example", example))

for past_question, past_reply in st.session_state.history:
    with st.chat_message("user", avatar="🧳"):
        st.text(past_question)
    with st.chat_message("assistant", avatar="🛎️"):
        show(past_reply)

if question:
    with st.chat_message("user", avatar="🧳"):
        st.text(question)
    with st.chat_message("assistant", avatar="🛎️"):
        with st.spinner("Checking the hotel's documents…"):     # loading state
            try:
                reply = concierge().ask(question)
            except Exception as e:      # e.g. the index is missing or the embedding model cannot be downloaded
                reply = bot.Reply(bot.ERROR, "", error=f"{type(e).__name__}: {e}")
        show(reply)
    st.session_state.history.append((question, reply))
    gemini = f"replied ({reply.model})" if reply.model else "failed" if reply.status == bot.ERROR else "not called"
    print(f"{question!r}: {reply.status}, best score {reply.best_score:.2f}, Gemini {gemini}", flush=True)     # in the terminal

with st.sidebar:
    if not llm.api_key():
        st.warning("Gemini is not connected, so answers are limited. Add GEMINI_API_KEY in this app's Settings > Secrets.")
    st.subheader("Need a person?")
    st.write("Dial **0** from your room. The front desk is open 24 hours.")
    if st.button("Start a new conversation", disabled=not st.session_state.history):
        st.session_state.history = []
        st.rerun()
