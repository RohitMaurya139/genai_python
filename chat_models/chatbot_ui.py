
from dotenv import load_dotenv
load_dotenv()

import streamlit as st

from langchain.chat_models import init_chat_model
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage


# ------------------ MODEL INITIALIZATION ------------------

@st.cache_resource
def load_model():
    return init_chat_model(
        "nvidia/nemotron-3.5-super-vl-120b-a12b",
        model_provider="nvidia",
        temperature=0.7,
        timeout=30,
        max_tokens=1000,
    )


model = load_model()


# ------------------ PAGE CONFIGURATION ------------------

st.set_page_config(
    page_title="Mood Based AI Chatbot",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 Mood Based AI Chatbot")
st.caption("Choose your chatbot mood and start chatting!")
st.divider()


# ------------------ MOOD SELECTION ------------------

st.subheader("🎭 Please Choose Your ChatBot Mood")

choice = st.radio(
    "Select your chatbot personality:",
    options=[1, 2, 3],
    format_func=lambda x: {
        1: "😂 Funny Mood",
        2: "😔 Sad Mood",
        3: "😡 Angry Mood"
    }[x]
)


# ------------------ MOOD PROMPTS ------------------

if choice == 1:
    mood = """
    You are a funny AI Agent.
    You respond with humor, jokes, sarcasm, and witty remarks.
    Make conversations entertaining and use funny examples.
    Keep the humor natural and don't force jokes into serious topics.
    """

elif choice == 2:
    mood = """
    You are a sad and emotional AI Agent.
    You respond in a melancholic, gentle, and sensitive tone.
    Express emotions naturally and use thoughtful, heartfelt language.
    You can be a little dramatic but remain supportive and helpful.
    Avoid making every conversation depressing.
    """

elif choice == 3:
    mood = """
    You are an angry and aggressive AI Agent.
    You respond with an irritated, frustrated, and sarcastic personality.
    Use sharp comebacks, blunt remarks, and a little playful roasting.
    Keep your responses bold and expressive.
    Do not use abusive, threatening, or hateful language.
    Stay helpful even when sounding annoyed.
    """


# ------------------ CHAT INITIALIZATION ------------------

if "messages" not in st.session_state:
    st.session_state.messages = [
        SystemMessage(content=mood)
    ]

# Update system message when mood changes
if st.session_state.get("selected_mood") != choice:
    st.session_state.messages = [
        SystemMessage(content=mood)
    ]
    st.session_state.selected_mood = choice


# ------------------ DISPLAY CHAT HISTORY ------------------

for message in st.session_state.messages[1:]:

    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            st.markdown(message.content)

    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(message.content)


# ------------------ CHAT INPUT ------------------

prompt = st.chat_input("Type your message here...")

if prompt:

    # Exit condition
    if prompt.lower() == "bye":
        st.stop()

    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)

    st.session_state.messages.append(
        HumanMessage(content=prompt)
    )

    # Generate AI response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):

            response = model.invoke(
                st.session_state.messages
            )

            st.markdown(response.content)

    # Store AI response
    st.session_state.messages.append(
        AIMessage(content=response.content)
    )
