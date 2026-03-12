import os
from langchain_groq import ChatGroq
from typing import List, TypedDict
from pydantic import BaseModel, Field
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
#from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph, START
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv
load_dotenv(override=True)  # take environment variables

# --- CONFIGURATION ---
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
MODEL_NAME = "llama-3.3-70b-versatile"  # Or "mixtral-8x7b-32768", "gemma2-9b-it", etc.

# ==========================================
# 1. PDF Extraction & ChromaDB Setup
# ==========================================
def setup_vector_database(pdf_path: str, persist_directory: str = "./chroma_agent_db"):
    """Extracts PDF, chunks text, and stores in Chroma DB. Loads existing DB if available."""
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(model_name=model_name)

    # Load existing vector store if it already has data
    db_file = os.path.join(persist_directory, "chroma.sqlite3")
    if os.path.exists(db_file):
        print(f"Loading existing vector store from '{persist_directory}'...")
        vectorstore = Chroma(
            persist_directory=persist_directory,
            embedding_function=embeddings
        )
        doc_count = vectorstore._collection.count()
        if doc_count > 0:
            print(f"Vector store loaded with {doc_count} documents.")
            return vectorstore.as_retriever()
        print("Existing vector store is empty. Re-embedding from PDF...")

    # Create new vector store by embedding from PDF
    print(f"Loading PDF: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)

    print(f"Embedding {len(splits)} document chunks into Chroma DB...")
    vectorstore = Chroma.from_documents(
        documents=splits,
        embedding=embeddings,
        persist_directory=persist_directory
    )

    print(f"Vector store created with {vectorstore._collection.count()} documents.")
    return vectorstore.as_retriever()

# ==========================================
# 2. Define the Graph State
# ==========================================
class GraphState(TypedDict):
    """
    Represents the state of our graph.
    """
    question: str
    generation: str
    documents: List[str]
    messages: List  # For conversational memory
    loop_count: int # To prevent infinite query-rewriting loops

# ==========================================
# 3. Define the LLMs and Tools
# ==========================================
llm = ChatGroq(
    model=MODEL_NAME,
    api_key=GROQ_API_KEY,
    temperature=0,
)

# Structured output for the grading node
class GradeDocuments(BaseModel):
    """Binary score for relevance check on retrieved documents."""
    binary_score: str = Field(
        description="Documents are relevant to the question, 'yes' or 'no'"
    )

structured_llm_grader = llm.with_structured_output(GradeDocuments)

system_grader_prompt = """You are a grader assessing relevance of a retrieved document to a user question. \n 
    If the document contains keyword(s) or semantic meaning related to the question, grade it as relevant. \n
    Give a binary score 'yes' or 'no' score to indicate whether the document is relevant to the question."""
grade_prompt = ChatPromptTemplate.from_messages([
    ("system", system_grader_prompt),
    ("human", "Retrieved document: \n\n {document} \n\n User question: {question}"),
])
retrieval_grader = grade_prompt | structured_llm_grader

# ==========================================
# 4. Define Graph Nodes
# ==========================================
def retrieve(state: GraphState, retriever):
    """Node: Retrieve documents based on the question."""
    print("---RETRIEVE---")
    question = state["question"]
    documents = retriever.invoke(question)
    
    # Initialize loop count if not present
    loop_count = state.get("loop_count", 0)
    
    return {"documents": documents, "question": question, "loop_count": loop_count}

def grade_documents(state: GraphState):
    """Node: Check if retrieved documents contain the answer/are relevant."""
    print("---CHECK DOCUMENT RELEVANCE---")
    question = state["question"]
    documents = state["documents"]
    
    filtered_docs = []
    for d in documents:
        score = retrieval_grader.invoke({"question": question, "document": d.page_content})
        grade = score.binary_score
        if grade == "yes":
            print("---GRADE: DOCUMENT RELEVANT---")
            filtered_docs.append(d)
        else:
            print("---GRADE: DOCUMENT NOT RELEVANT---")
            
    return {"documents": filtered_docs, "question": question}

def generate(state: GraphState):
    """Node: Generate the final answer."""
    print("---GENERATE---")
    question = state["question"]
    documents = state["documents"]
    messages = state.get("messages", [])
    
    # Combine context
    context = "\n\n".join(doc.page_content for doc in documents)
    
    system_prompt = f"""You are an assistant for question-answering tasks. 
    Use the following pieces of retrieved context to answer the question. 
    If you don't know the answer, just say that you don't know. Use three sentences maximum and keep the answer concise.
    
    Context: {context}"""
    
    # Include memory (messages) in the prompt
    prompt_messages = [SystemMessage(content=system_prompt)] + messages + [HumanMessage(content=question)]
    response = llm.invoke(prompt_messages)
    
    # Update messages memory
    messages.append(HumanMessage(content=question))
    messages.append(response)
    
    return {"generation": response.content, "messages": messages}

def transform_query(state: GraphState):
    """Node: Modify the prompt to get a better search query."""
    print("---MODIFY QUERY PROMPT---")
    question = state["question"]
    loop_count = state.get("loop_count", 0)
    
    system_prompt = """You are a question re-writer that converts an input question to a better version that is optimized 
    for vectorstore retrieval. Look at the input and try to reason about the underlying semantic intent / meaning."""
    
    rewrite_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", f"Here is the initial question: \n\n {question} \n Formulate an improved question."),
    ])
    
    question_rewriter = rewrite_prompt | llm
    response = question_rewriter.invoke({})
    
    return {"question": response.content, "loop_count": loop_count + 1}

# ==========================================
# 5. Define Routing Logic (Conditional Edges)
# ==========================================
def decide_to_generate(state: GraphState):
    """Determines whether to generate an answer, or re-generate a query."""
    print("---ASSESS GRADED DOCUMENTS---")
    filtered_documents = state["documents"]
    loop_count = state.get("loop_count", 0)
    
    if not filtered_documents:
        # If we've rewritten the query 3 times and still fail, force generation to say "I don't know"
        if loop_count >= 3:
            print("---MAX LOOPS REACHED: FORCING GENERATION---")
            return "generate"
        print("---DECISION: ALL DOCUMENTS ARE NOT RELEVANT, REWRITE QUERY---")
        return "transform_query"
    else:
        print("---DECISION: GENERATE---")
        return "generate"

# ==========================================
# 6. Build the LangGraph
# ==========================================
def build_agent_graph(retriever):
    workflow = StateGraph(GraphState)

    # Define the nodes
    # We pass the retriever into the retrieve node using a lambda or partial
    workflow.add_node("retrieve", lambda state: retrieve(state, retriever)) 
    workflow.add_node("grade_documents", grade_documents)
    workflow.add_node("generate", generate)
    workflow.add_node("transform_query", transform_query)

    # Build the graph flow
    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "grade_documents")
    
    # Conditional edge after grading
    workflow.add_conditional_edges(
        "grade_documents",
        decide_to_generate,
        {
            "transform_query": "transform_query",
            "generate": "generate",
        }
    )
    
    workflow.add_edge("transform_query", "retrieve")
    workflow.add_edge("generate", END)

    # Add memory checkpointer
    memory = MemorySaver()
    
    # Compile the graph
    app = workflow.compile(checkpointer=memory)
    return app

# ==========================================
# 7. Execution and Test
# ==========================================
if __name__ == "__main__":
    # Create a dummy PDF for testing if you don't have one
    sample_pdf = "./docs/FAQ Dexa Medica.pdf"

    if not os.path.exists(sample_pdf):
        print(f"Please provide a valid PDF file named '{sample_pdf}' in the directory.")
    else:
        # 1. Setup DB
        retriever = setup_vector_database(sample_pdf)
        
        # 2. Build Agent
        agent = build_agent_graph(retriever)
        
        # 3. Thread configuration for memory tracking
        config = {"configurable": {"thread_id": "user_session_1"}}
        
        # 4. Interactive Loop
        print("\nAgent ready! Type 'quit' to exit.")
        while True:
            user_input = input("\nUser: ")
            if user_input.lower() == 'quit':
                break
                
            inputs = {
                "question": user_input,
                "messages": [] # Graph memory will automatically append to this based on thread_id
            }
            
            # Stream the graph execution
            for output in agent.stream(inputs, config=config):
                for key, value in output.items():
                    # Just printing the node names as they execute
                    pass 
            
            # Retrieve the final state to get the generated answer
            final_state = agent.get_state(config).values
            print(f"\nAgent: {final_state['generation']}")