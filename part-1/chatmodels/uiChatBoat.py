from dotenv import load_dotenv
import streamlit as st

load_dotenv()

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage


# --- Model setup (cached so it is created once, not on every rerun) ---
@st.cache_resource
def load_model():
    return init_chat_model("mistral-small-2506")


model = load_model()

# --- Page setup ---
st.set_page_config(page_title="AI Chat Boat", page_icon="🤖")
st.title("🤖 AI Chat Boat")
st.caption("Your funny AI agent")

if "messages" not in st.session_state:
    st.session_state.messages = [
        SystemMessage(content="You are a funny ai agent.")
    ]

# --- Sidebar ---
with st.sidebar:
    # Web equivalent of typing "stop" and starting a fresh session
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = [
            SystemMessage(content="You are a funny ai agent.")
        ]
        st.rerun()

    # Parity with the original `print(messages)`
    with st.expander("Message history"):
        st.write(st.session_state.messages)

# --- Show the conversation so far (skip the system message) ---
for message in st.session_state.messages:
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.write(message.content)
    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.write(message.content)

# --- Chat input (replaces input("you : ")) ---
query = st.chat_input("you :")

if query:
    # Show and store the user's message
    with st.chat_message("user"):
        st.write(query)
    st.session_state.messages.append(HumanMessage(content=query))

    # Get the reply using the full history (same as model.invoke(messages))
    with st.chat_message("assistant"):
        with st.spinner("thinking..."):
            response = model.invoke(st.session_state.messages)
        st.write(response.content)

    st.session_state.messages.append(AIMessage(content=response.content))