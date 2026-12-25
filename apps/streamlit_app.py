"""Web chat that talks to the API: streamlit run apps/streamlit_app.py"""
import os

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000")


def call(path: str, body: dict | None = None) -> dict | None:
    try:
        response = httpx.post(f"{API_URL}{path}", json=body, timeout=90)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPError:
        st.error("The chat service isn't available right now. Please call our office on 020 7946 0100.")
        return None


def show(role: str, text: str) -> None:
    with st.chat_message(role):
        st.markdown(text.replace("$", r"\$").replace("\n", "  \n"))


st.set_page_config(page_title="Ashcombe & Rowe Estates", page_icon="🏡")
st.title("Ashcombe & Rowe Estates")
st.caption("AI assistant. We only use your details to respond to your enquiry.")

if st.sidebar.button("Start a new chat"):
    st.session_state.clear()

if "session_id" not in st.session_state:
    started = call("/sessions")
    if not started:
        st.stop()
    st.session_state.session_id = started["session_id"]
    st.session_state.messages = [("assistant", started["reply"])]

for role, text in st.session_state.messages:
    show(role, text)

if message := st.chat_input("Type your message", max_chars=1000):
    st.session_state.messages.append(("user", message))
    show("user", message)
    with st.spinner("Typing…"):
        answer = call(f"/sessions/{st.session_state.session_id}/messages", {"message": message})
    if answer:
        st.session_state.messages.append(("assistant", answer["reply"]))
        show("assistant", answer["reply"])
