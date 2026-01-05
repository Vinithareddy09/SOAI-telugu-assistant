import streamlit as st
import requests

# Load secrets from .streamlit/secrets.toml
DIFY_API_KEY = st.secrets["DIFY_API_KEY"]
DIFY_API_URL = st.secrets.get("DIFY_API_URL", "https://api.dify.ai/v1/chat-messages")

st.set_page_config(page_title="Telugu Assistant", page_icon="💬", layout="centered")

st.title("💬 Telugu Assistant")
st.write("Talk to your multilingual assistant (Telugu + English + Code-mixed).")

# Store chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# User input
if prompt := st.chat_input("Type your message here..."):
    # Add user message to history
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Send to Dify API
    headers = {
        "Authorization": f"Bearer {DIFY_API_KEY}",
        "Content-Type": "application/json; charset=utf-8",  # force UTF-8
    }
    payload = {
        "inputs": {},   # free text only
        "query": prompt,
        "response_mode": "blocking",
        "user": "vin_user"
    }

    try:
        response = requests.post(DIFY_API_URL, headers=headers, json=payload)

        if response.status_code == 200:
            data = response.json()
            print("RAW RESPONSE:", data)  # log to terminal

            # Try to get assistant's reply
            reply = data.get("answer") or data.get("message")

            # If API gave nothing back → use fallback rules
            if not reply:
                if "నమస్కారం" in prompt or "namaskaram" in prompt or "namaste" in prompt:
                    reply = "🙏 నమస్కారం! How are you today?"
                elif "hi" in prompt.lower():
                    reply = "👋 Hi! How can I help you?"
                elif "happy" in prompt.lower():
                    reply = "😊 Glad to hear you’re happy!"
                else:
                    reply = "⚠️ Sorry, I didn’t understand. Please try again."
        else:
            reply = f"⚠️ Error {response.status_code}: {response.text}"

    except Exception as e:
        reply = f"⚠️ Request failed: {str(e)}"

    # Add assistant reply to history
    st.session_state.messages.append({"role": "assistant", "content": reply})
    with st.chat_message("assistant"):
        st.markdown(reply)
