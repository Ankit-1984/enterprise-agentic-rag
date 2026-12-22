"""Web UI. Run: streamlit run ui/streamlit_app.py  (API must be running)."""
import os

import httpx
import streamlit as st

API = os.getenv("RAG_API_URL", "http://localhost:8000")
st.set_page_config(page_title="Enterprise Agentic RAG")
st.title("Enterprise Agentic RAG")

if "token" not in st.session_state:
    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        if st.form_submit_button("Sign in"):
            r = httpx.post(f"{API}/login", json={"username": username, "password": password})
            if r.status_code == 200:
                st.session_state.token = r.json()["access_token"]
                st.rerun()
            st.error("Invalid credentials")
    st.stop()

headers = {"Authorization": f"Bearer {st.session_state.token}"}
if st.sidebar.button("Sign out"):
    del st.session_state.token
    st.rerun()

question = st.chat_input("Ask about your documents")
if question:
    st.chat_message("user").write(question)
    r = httpx.post(f"{API}/ask", json={"question": question}, headers=headers, timeout=180)
    if r.status_code == 401:
        del st.session_state.token
        st.rerun()
    if r.status_code != 200:
        st.error(f"Request failed ({r.status_code})")
        st.stop()
    result = r.json()
    with st.chat_message("assistant"):
        st.text(result["answer"])
        for c in result["citations"]:
            with st.expander(f"[{c['number']}] {c['title']}"):
                st.text(c["snippet"])
        with st.expander("Agent trace"):
            st.text("\n".join(result["trace"]))
