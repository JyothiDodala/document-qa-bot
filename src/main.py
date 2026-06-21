"""
main.py
Streamlit web interface for the Document Q&A Bot.

Run with:
    streamlit run src/main.py
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
from query import query_rag_pipeline

st.set_page_config(page_title="Document Q&A Bot", page_icon="book", layout="centered")

st.title("Document Q&A Bot")
st.caption("Ask questions about your indexed documents. Answers are grounded strictly in the source material with citations.")

if "history" not in st.session_state:
    st.session_state.history = []

user_query = st.chat_input("Ask a question about your documents...")

for entry in st.session_state.history:
    with st.chat_message("user"):
        st.write(entry["question"])
    with st.chat_message("assistant"):
        st.write(entry["answer"])
        if entry["citations"]:
            with st.expander("Sources"):
                for c in entry["citations"]:
                    st.markdown(f"- {c}")

if user_query:
    with st.chat_message("user"):
        st.write(user_query)

    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating answer..."):
            try:
                result = query_rag_pipeline(user_query)
            except RuntimeError as e:
                st.error(str(e))
                st.stop()

        st.write(result["answer"])
        if result["citations"]:
            with st.expander("Sources"):
                for c in result["citations"]:
                    st.markdown(f"- {c}")

    st.session_state.history.append({
        "question": user_query,
        "answer": result["answer"],
        "citations": result["citations"]
    })
