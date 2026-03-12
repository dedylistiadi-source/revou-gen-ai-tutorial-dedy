import os
from langsmith import Client
from langsmith.evaluation import evaluate
from langchain_groq import ChatGroq
from dotenv import load_dotenv
load_dotenv(override=True)  # take environment variables

# Import your agent setup
from agents.agent_backend import setup_vector_database, build_agent_graph

# --- CONFIGURATION ---
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
MODEL_NAME = "llama-3.3-70b-versatile"  # Or "mixtral-8x7b-32768", "gemma2-9b-it", etc.

# 1. Initialize Client and Agent
client = Client()
pdf_path = "./docs/FAQ Dexa Medica.pdf" # Make sure this is the same document
retriever = setup_vector_database(pdf_path)
agent = build_agent_graph(retriever)

# 2. Create a Evaluation Dataset in LangSmith
dataset_name = "PDF_QA_Ground_Truth"

# Only create the dataset if it doesn't exist
if not client.has_dataset(dataset_name=dataset_name):
    dataset = client.create_dataset(
        dataset_name=dataset_name,
        description="Q&A pairs from the sample PDF for evaluation."
    )
    
    # Add your Ground Truth pairs here based on your specific PDF!
    qa_pairs = [
        {"inputs": {"question": "Apa itu Dexa Medica?"}, 
         "outputs": {"answer": "Dexa Medica adalah salah satu perusahaan farmasi terbesar di Indonesia yang didirikan pada tahun 1969 di Palembang oleh Letkol apt. Drs. Rudy Soetikno. Perusahaan ini berfokus pada penelitian, pengembangan, dan produksi obat-obatan berkualitas tinggi untuk meningkatkan kesehatan masyarakat."}},
        {"inputs": {"question": "Apa yang dimaksud dengan OGBdexa?"}, 
         "outputs": {"answer": "OGBdexa adalah lini produk Obat Generik Berlogo yang diproduksi oleh Dexa Medica dan tersedia luas di Indonesia, termasuk dalam Jaminan Kesehatan Nasional (JKN)."}}
    ]
    
    for pair in qa_pairs:
        client.create_example(
            inputs=pair["inputs"],
            outputs=pair["outputs"],
            dataset_id=dataset.id,
        )

# 3. Define the wrapper to pass inputs to our graph
def predict_for_eval(inputs: dict) -> dict:
    """Wrapper function to adapt dataset inputs to LangGraph."""
    question = inputs["question"]
    # We use a static thread_id for evaluation to keep it contained, or generate a random one
    config = {"configurable": {"thread_id": "eval_thread"}}
    
    # Run the graph
    result = agent.invoke({"question": question, "messages": []}, config=config)
    
    # Return the generated answer so the evaluator can grade it
    return {"output": result["generation"]}

# 4. Configure the Evaluator
# We use an LLM-as-a-judge (QA evaluator) to compare the graph's output to the dataset's reference answer
eval_llm = ChatGroq(model=MODEL_NAME, api_key=GROQ_API_KEY, temperature=0)

def qa_evaluator(outputs: dict, reference_outputs: dict) -> dict:
    """LLM-as-a-judge: compare predicted answer against reference answer."""
    predicted = outputs.get("output", "")
    reference = reference_outputs.get("answer", "")

    prompt = (
        f"You are grading a QA response.\n\n"
        f"Reference answer: {reference}\n"
        f"Predicted answer: {predicted}\n\n"
        f"Is the predicted answer correct and semantically equivalent to the reference? "
        f"Reply with only 'correct' or 'incorrect'."
    )
    response = eval_llm.invoke(prompt)
    is_correct = "correct" in response.content.lower() and "incorrect" not in response.content.lower()
    return {"key": "correctness", "score": 1 if is_correct else 0}

# 5. Run the Experiment
print(f"Running evaluation on dataset: {dataset_name}...")
experiment_results = evaluate(
    predict_for_eval,
    data=dataset_name,
    evaluators=[qa_evaluator],
    experiment_prefix="Self-RAG-Eval",
)

print("Evaluation complete! Check your LangSmith dashboard to see the accuracy scores.")