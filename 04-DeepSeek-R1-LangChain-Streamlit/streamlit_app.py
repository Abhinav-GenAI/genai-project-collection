import streamlit as st
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain.callbacks.base import BaseCallbackHandler

# Custom Callback to stream reasoning steps
class ReasoningStreamHandler(BaseCallbackHandler):
    def __init__(self, container):
        self.container = container
        self.text = ""

    def on_llm_new_token(self, token: str, **kwargs) -> None:
        self.text += token
        self.container.markdown(self.text)

st.set_page_config(page_title="DeepSeek-R1 Reasoning App", layout="wide")
st.title("🧠 DeepSeek-R1 Reasoning Assistant")

with st.sidebar:
    st.info("This app uses DeepSeek-R1 for high-quality logical reasoning.")

# Initialize Model
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat Input
if prompt := st.chat_input("Ask me a logical or math problem..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        thought_container = st.expander("Thought Process", expanded=True)
        response_placeholder = st.empty()
        
        # Note: Ollama integration usually requires local setup.
        # This is a conceptual implementation for the project structure.
        llm = Ollama(model="deepseek-r1") 
        
        full_response = ""
        # Here we would typically use a stream handler or standard invoke
        # For simplicity in this demo template:
        try:
            response = llm.invoke(prompt)
            # In DeepSeek-R1, the <think> tags wrap the reasoning
            if "<think>" in response and "</think>" in response:
                parts = response.split("</think>")
                thought = parts[0].replace("<think>", "").strip()
                answer = parts[1].strip()
                thought_container.markdown(thought)
                response_placeholder.markdown(answer)
                full_response = answer
            else:
                response_placeholder.markdown(response)
                full_response = response
        except Exception as e:
            st.error(f"Error connecting to Ollama: {e}")
            full_response = "Sorry, I couldn't connect to the local model."

    st.session_state.messages.append({"role": "assistant", "content": full_response})
