"""Web page: ask a question about the textbook and get an answer with page citations.

Run from the project folder:  streamlit run app.py
The colours come from .streamlit/config.toml.

Streamlit re-runs this whole file from the top on every click. Anything that must
survive between clicks (the prepared answer, the money spent) is kept in st.session_state.
"""

import streamlit as st

from src import config
from src.retrieval import load_vector_store
from src.generation import prepare_answer, stream_model

EXAMPLE_QUESTIONS = [
    "What is regression testing and why do you use it?",
    "In Scrum, what are 'pigs' and 'chickens'?",
    "What does the 'D' in SOLID stand for?",
    "What is a burndown chart and how is it used?",
]

st.set_page_config(page_title="Ask my course notes", page_icon="📘")

@st.cache_resource
def get_db():
    """Open the vector store once, not on every re-run"""
    return load_vector_store()

def use_example(question):
    """Example button clicked: put its question in the box and ask it.

    This runs before the page re-runs, which is the only time Streamlit allows
    changing a text box's value from code.
    """
    st.session_state.question = question
    st.session_state.ask_now = True

st.session_state.setdefault("total_cost", 0.0)
st.session_state.setdefault("questions_answered", 0)

# 1. sidebar: the settings in use and the money spent this session
with st.sidebar:
    st.header("Settings")
    st.markdown(f"**Chat model:** `{config.CHAT_MODEL}`  \n"
                f"**Embeddings:** `{config.EMBEDDING_MODEL}`  \n"
                f"**Top-k:** {config.TOP_K} chunks  \n"
                f"**Threshold:** {config.RELEVANCE_THRESHOLD}  \n"
                f"**Max answer:** {config.CHAT_MAX_TOKENS} tokens")
    st.divider()
    st.header("This session")
    spend_box = st.empty()  # a placeholder, refilled after each answer

def show_spend():
    """Show the session's total spend in the sidebar placeholder"""
    with spend_box.container():
        st.metric("Spent", f"${st.session_state.total_cost:.5f}")
        st.metric("Answers from the model", st.session_state.questions_answered)

show_spend()

# 2. header
st.title("📘 Ask my course notes")
st.caption("Answers from the CSC3003S Advanced Software Development textbook, with page citations")

# 3. the question box and example questions
with st.form("ask"):
    question = st.text_input("Your question", key="question")
    asked = st.form_submit_button("Ask", type="primary")

st.caption("Or try an example:")
example_columns = st.columns(2)
for i, example in enumerate(EXAMPLE_QUESTIONS):
    example_columns[i % 2].button(example, on_click=use_example, args=(example,),
                                  width="stretch")

# 4. Ask (or an example) clicked: retrieve and estimate, no model call yet
if asked or st.session_state.pop("ask_now", False):
    if question.strip():
        st.session_state.result = prepare_answer(question.strip(), db=get_db())
    else:
        st.warning("Type a question first.")

result = st.session_state.get("result")
if result is None:
    st.stop()  # nothing asked yet

st.subheader(result["question"])

# 5. waiting for Confirm: show the estimate, call the model only when clicked
confirmed_now = False
if result["answer"] is None:
    est_input_tokens, est_cost = result["estimate"]
    confirm_box = st.empty()  # a placeholder, so the estimate can be removed after Confirm
    with confirm_box.container():
        st.info(f"About to ask {config.CHAT_MODEL}: ~{est_input_tokens:,} input tokens, "
                f"at most ~${est_cost:.5f}")
        clicked = st.button("Confirm", type="primary")
    if not clicked:
        st.stop()
    confirm_box.empty()
    confirmed_now = True

# 6. the answer card: answer, page chips and cost
with st.container(border=True):
    if confirmed_now:
        st.write_stream(stream_model(result))  # shows the words as they arrive
        st.session_state.total_cost += result["cost"]
        st.session_state.questions_answered += 1
        show_spend()
    else:
        st.markdown(result["answer"])

    if result["used_model"]:
        chips = " ".join(f":green-badge[p. {page}]" for page in result["pages"])
        st.markdown(f"**Sources:** {chips}")
        if result["usage"]:
            st.caption(f"{result['usage']['input_tokens']} input + "
                       f"{result['usage']['output_tokens']} output tokens, ${result['cost']:.5f}")

# 7. the retrieved chunks, for checking what the answer was based on
with st.expander("Retrieved chunks"):
    for i, (doc, score) in enumerate(result["chunks"], 1):
        st.markdown(f"**Source {i} | p. {doc.metadata['page_label']} | score {score:.3f}**")
        st.text(doc.page_content)
