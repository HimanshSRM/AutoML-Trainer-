import os
import pandas as pd
from llama_index.core import (
    VectorStoreIndex, 
    Document
)
from llama_index.core.settings import Settings
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# --- Configure LlamaIndex to use Local Models ---

# 1. Set up the LLM (Llama 3 via Ollama)
#    Ensure 'ollama serve' or the Ollama app is running!
#    Increase timeout as local models can sometimes be slow.
try:
    Settings.llm = Ollama(model="llama3", request_timeout=360.0)
    print("Ollama LLM (llama3) configured.")
except Exception as e:
    print(f"Error configuring Ollama LLM. Is Ollama running? Error: {e}")
    # Fallback or raise error depending on desired behavior
    Settings.llm = None 

# 2. Set up the Embedding Model (Runs locally on CPU/GPU)
#    Downloads the model automatically on first run.
try:
    Settings.embed_model = HuggingFaceEmbedding(
        model_name="BAAI/bge-small-en-v1.5" # A good, small default
    )
    print("HuggingFace Embedding model configured.")
except Exception as e:
    print(f"Error configuring HuggingFace Embedding model. Do you have internet? Error: {e}")
    Settings.embed_model = None

# --- LlamaIndex Helper Functions ---

def build_index_from_text(report_text: str, index_dir="explain_index"):
    """
    Builds a LlamaIndex VectorStoreIndex from a single string of text.

    Args:
        report_text (str): The combined text report from the training process.
        index_dir (str): Directory to persist the index (optional, useful for caching).
    """
    if not Settings.llm or not Settings.embed_model:
        print("LLM or Embedding Model not configured. Skipping index build.")
        return None
        
    os.makedirs(index_dir, exist_ok=True)
    
    # Create a single LlamaIndex Document
    doc = Document(text=report_text, doc_id="training_report")
    docs = [doc]

    print(f"Building index from training report...")
    
    # Create the index using the globally configured LLM and Embed Model
    index = VectorStoreIndex.from_documents(docs)
    
    # Persist the index to disk (optional but good practice)
    # index.storage_context.persist(index_dir) 
    # Persisting might be overkill if report changes every run. 
    # We'll keep it in memory for this example.
    
    print(f"✅ Index built successfully.")
    return index

def ask_explainability(index, query: str):
    """
    Queries the built index using the configured LLM (Llama 3).

    Args:
        index (VectorStoreIndex): The index containing the report data.
        query (str): The natural language question.

    Returns:
        str: The model's response, or an error message.
    """
    if not index or not Settings.llm:
        return "Error: Index or LLM not available for querying."
        
    # Create a query engine from the index
    # This automatically uses the Llama 3 model via Ollama
    query_engine = index.as_query_engine()
    
    print(f"Querying index with Llama 3: '{query}'")
    try:
        response = query_engine.query(query)
        return str(response)
    except Exception as e:
        print(f"Error during LlamaIndex query: {e}")
        return f"Error generating explanation: {e}"

# --- Main Function Called by Orchestrator ---

def format_report_for_llm(report: dict) -> str:
    """Converts the report dictionary into a readable text format for the LLM."""
    
    text = f"AutoML Training Report:\n"
    text += f"Task Detected: {report.get('task', 'N/A')}\n"
    text += f"Best Model Found: {report.get('best_model_name', 'N/A')}\n"
    
    score = report.get('validation_score')
    if isinstance(score, (int, float)):
        score_type = "Accuracy" if report.get('task') == 'classification' else "R2 Score"
        text += f"Validation {score_type}: {score:.4f}\n"
        
    preprocessing = report.get('preprocessing_used', {})
    if preprocessing:
        text += "Preprocessing Steps Used:\n"
        for key, value in preprocessing.items():
            text += f"- {key}: {value}\n"
            
    best_params = report.get('best_params', {})
    if best_params:
        text += "Best Hyperparameters Found:\n"
        # Exclude model_type as it's already mentioned
        for key, value in best_params.items():
            if key != 'model_type':
                 # Format floats nicely
                 param_val = f"{value:.4f}" if isinstance(value, float) else value
                 text += f"- {key}: {param_val}\n"

    data_shape = report.get('final_data_shape')
    if data_shape:
         text += f"Training Data Shape (after cleaning target): {data_shape[0]} rows, {data_shape[1]} columns\n"
         
    return text

def generate_explanations(report: dict) -> str:
    """
    Orchestrates building the index and querying Llama 3 for explanations.
    """
    print("Generating Explanations using LlamaIndex and Ollama...")

    # 1. Format the report dictionary into a single text string
    report_text = format_report_for_llm(report)
    print("\n--- Formatted Report for LLM ---")
    print(report_text)
    print("---------------------------------\n")

    # 2. Build the LlamaIndex index from this text
    index = build_index_from_text(report_text)

    if not index:
        return "Could not generate explanation due to configuration error."

    # 3. Define the query for Llama 3
    #    This prompt asks Llama 3 to act as an analyst and summarize the report.
    query = f"""
    Based *only* on the provided AutoML Training Report context:
    1. Summarize the key findings in one simple sentence for a non-technical user.
    2. Briefly explain what the best model does and its performance score.
    3. Mention the main preprocessing steps applied.
    Keep the entire explanation concise (2-4 sentences total).
    """

    # 4. Ask Llama 3 via LlamaIndex
    explanation = ask_explainability(index, query)
    
    print("\n--- Explanation Received from Llama 3 ---")
    print(explanation)
    print("--------------------------------------\n")

    return explanation

# --- Example of direct testing (optional) ---
if __name__ == '__main__':
    # You can run this file directly `python explain/llama_index_docs.py` 
    # to test the Ollama connection and explanation generation.
    
    # Create a dummy report similar to what the trainer produces
    dummy_report = {
        'best_model_name': 'RandomForestRegressor', 
        'task': 'regression', 
        'validation_score': 0.841795246095745, 
        'best_params': {
            'model_type': 'RandomForestRegressor', 
            'n_estimators': 102, 
            'max_depth': 23
        }, 
        'preprocessing_used': {
            'numeric_imputer': 'median', 
            'categorical_imputer': 'most_frequent', 
            'scaler': 'StandardScaler'
        },
        'final_data_shape': (18, 6) # Example shape
    }

    # Generate explanation using the main function
    explanation = generate_explanations(dummy_report)
    
    print("\n--- Final Explanation ---")
    print(explanation)

