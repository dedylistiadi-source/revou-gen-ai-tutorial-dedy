import streamlit as st
import os
import uuid
from dotenv import load_dotenv

# Import the agent logic from the previous script
# Ensure the previous script is saved as agent_backend.py in the same folder
from agents.agent_backend import setup_vector_database, build_agent_graph

# Load environment variables (triggers LangSmith tracing automatically)
load_dotenv()

st.set_page_config(page_title="Self-RAG Assistant", layout="wide")

# ==========================================
# 1. Initialize Backend (Cached)
# ==========================================
@st.cache_resource
def init_agent():
    # Replace with your actual PDF path
    pdf_path = "./docs/FAQ Dexa Medica.pdf" 
    if not os.path.exists(pdf_path):
        st.error(f"Please place {pdf_path} in the directory.")
        st.stop()
    retriever = setup_vector_database(pdf_path)
    return build_agent_graph(retriever)

agent = init_agent()

# ==========================================
# 2. Session State Management
# ==========================================
if "threads" not in st.session_state:
    # Dictionary to store thread_id -> list of messages
    # Defaulting with one initial thread
    initial_thread = str(uuid.uuid4())
    st.session_state.threads = {initial_thread: []}
    st.session_state.current_thread = initial_thread

# ==========================================
# 3. Sidebar: Conversation History
# ==========================================
with st.sidebar:
    st.title("💬 Chat Sessions")
    
    if st.button("➕ New Chat"):
        new_thread = str(uuid.uuid4())
        st.session_state.threads[new_thread] = []
        st.session_state.current_thread = new_thread
        st.rerun()
    
    st.divider()
    
    # Display list of threads (simulating ChatGPT sidebar)
    for thread_id in list(st.session_state.threads.keys()):
        # Create a display name based on the first message or a default
        messages = st.session_state.threads[thread_id]
        display_name = messages[0]["content"][:20] + "..." if messages else f"Chat {thread_id[:5]}"
        
        if st.button(display_name, key=thread_id):
            st.session_state.current_thread = thread_id
            st.rerun()

    st.divider()
    if st.button("🗑️ Clear Current Chat"):
        # Clears messages in the UI for the current thread
        st.session_state.threads[st.session_state.current_thread] = []
        st.rerun()

# ==========================================
# 4. Main Chat Interface
# ==========================================
st.title("Document Q&A Agent")
current_thread = st.session_state.current_thread
current_messages = st.session_state.threads[current_thread]

# Display chat messages from history
for msg in current_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Accept user input
if prompt := st.chat_input("Ask a question about the document..."):
    # Add user message to state and display it
    st.session_state.threads[current_thread].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Configure the LangGraph thread
    config = {"configurable": {"thread_id": current_thread}}
    inputs = {"question": prompt, "messages": []}

    # Generate response
    with st.chat_message("assistant"):
        with st.spinner("Thinking & searching documents..."):
            # We run the graph. LangSmith traces this automatically because of the env vars!
            final_state = agent.invoke(inputs, config=config)
            answer = final_state["generation"]
            st.markdown(answer)
            
    # Save assistant response to state
    st.session_state.threads[current_thread].append({"role": "assistant", "content": answer})