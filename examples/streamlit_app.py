"""A minimal OrcaRouter chatbot built with st-orcarouter.

Run it with:

    pip install st-orcarouter
    streamlit run examples/streamlit_app.py

Put your API key in .streamlit/secrets.toml (see secrets.toml.example):

    [connections.orcarouter]
    api_key = "sk-orca-..."

Get a key at https://www.orcarouter.ai/console.
"""

import streamlit as st

from st_orcarouter import OrcaRouterConnection

st.set_page_config(page_title="OrcaRouter chatbot", page_icon="🐳")
st.title("🐳 OrcaRouter chatbot")

conn = st.connection("orcarouter", type=OrcaRouterConnection)

# Model picker, populated from the models this key can actually use.
# orcarouter/auto (adaptive routing) is offered first.
with st.sidebar:
    try:
        models = conn.list_models()
    except Exception:  # noqa: BLE001 - show every model if listing fails
        models = []
    options = ["orcarouter/auto", *[m for m in models if m != "orcarouter/auto"]]
    model = st.selectbox("Model", options)
    if st.button("Clear chat"):
        st.session_state.messages = []

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

if prompt := st.chat_input("Ask anything"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    with st.chat_message("assistant"):
        reply = st.write_stream(conn.stream(st.session_state.messages, model=model))
    st.session_state.messages.append({"role": "assistant", "content": reply})
