"""Web page: ask a question about the textbook and get an answer with page citations.

Run from the project folder:  streamlit run app.py

Streamlit re-runs this whole file from the top on every click. Anything that must
survive between clicks (the prepared answer) is kept in st.session_state.
"""

import streamlit as st

from src import config
from src.retrieval import load_vector_store
from src.generation import prepare_answer, call_model

st.set_page_config(page_title="Ask my course notes")

@st.cache_resource
def get_db():
    """Open the vector store once, not on every re-run"""
    return load_vector_store()

st.title("Ask my course notes")
st.caption("CSC3003S Advanced Software Development textbook")

# 1. the question box
with st.form("ask"):
    question = st.text_input("Your question")
    asked = st.form_submit_button("Ask")

# 2. Ask clicked: retrieve and estimate (no model call yet), keep it for the Confirm click
if asked:
    if question.strip():
        st.session_state.result = prepare_answer(question.strip(), db=get_db())
    else:
        st.warning("Type a question first.")

result = st.session_state.get("result")
if result is None:
    st.stop()  # nothing asked yet

st.subheader(result["question"])

# 3. waiting for Confirm: show the estimate, call the model only when clicked
if result["answer"] is None:
    est_input_tokens, est_cost = result["estimate"]
    st.info(f"About to ask {config.CHAT_MODEL}: ~{est_input_tokens:,} input tokens, "
            f"at most ~${est_cost:.5f}")
    if not st.button("Confirm"):
        st.stop()
    with st.spinner("Asking the model..."):
        call_model(result)

# 4. the answer, its sources and its cost
st.markdown(result["answer"])
if result["used_model"]:
    st.markdown(f"**Sources:** pp. {', '.join(result['pages'])}")
    if result["usage"]:
        st.caption(f"{result['usage']['input_tokens']} input + "
                   f"{result['usage']['output_tokens']} output tokens, ${result['cost']:.5f}")

# 5. the retrieved chunks, for checking what the answer was based on
with st.expander("Retrieved chunks"):
    for i, (doc, score) in enumerate(result["chunks"], 1):
        st.markdown(f"**Source {i} | p. {doc.metadata['page_label']} | score {score:.3f}**")
        st.text(doc.page_content)
