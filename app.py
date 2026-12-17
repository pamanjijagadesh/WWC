# ==========================================
#   FRONTEND: STREAMLIT
# ==========================================

import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/chat"

st.title("Study Chatbot")
st.caption("Ask about Machine Learning, Python or Data Visualization.")

# Keep the messages on screen (Streamlit reruns the file after every action)
if "messages" not in st.session_state:
    st.session_state.messages = []

# Show the earlier messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["text"])

# Input box at the bottom
question = st.chat_input("Type your question")

if question:
    # Show the user's question
    st.session_state.messages.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.write(question)
    # Send the question to FastAPI
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(API_URL, json={"question": question}, timeout=60)
                response.raise_for_status()
                data = response.json()
                text = f"{data['answer']}\n\n*Tool used: {data['tool_used']}*"
            except requests.RequestException:
                text = "No answer received. Check that the FastAPI server is running, then ask again."
        st.write(text)
    st.session_state.messages.append({"role": "assistant", "text": text})