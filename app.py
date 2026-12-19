import streamlit as st
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

# Load .env file
load_dotenv()

# ✅ Fetch key safely from environment
groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    st.error("❌ GROQ_API_KEY not found. Please add it in your .env file.")
    st.stop()

# Langsmith tracking (optional)
if os.getenv("LANGCHAIN_API_KEY"):
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_PROJECT"] = "Simple Q&A Chatbot With GROQ"

# Prompt template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant. Please respond clearly and accurately to the user queries."),
    ("user", "Question: {question}")
])

# Generate response
def generate_response(question, engine, temperature, max_tokens):
    llm = ChatGroq(
        model=engine,
        groq_api_key=groq_api_key,
        temperature=temperature,
        max_tokens=max_tokens
    )

    output_parser = StrOutputParser()
    chain = prompt | llm | output_parser
    answer = chain.invoke({'question': question})
    return answer

# Streamlit UI
st.title("💬 Simple Q&A Chatbot with GROQ")

st.sidebar.title("⚙️ Settings")
engine = st.sidebar.selectbox("Select model", ["llama-3.1-8b-instant", "mixtral-8x7b"])
temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.7)
max_tokens = st.sidebar.slider("Max Tokens", 50, 300, 150)

user_input = st.text_input("You:")

if user_input:
    response = generate_response(user_input, engine, temperature, max_tokens)
    st.markdown("**Assistant:** " + response)
else:
    st.info("💡 Type a question above to start chatting.")
