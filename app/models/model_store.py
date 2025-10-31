import joblib
import os
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
import torch # <<<--- Import torch

MODEL_DIR = "saved_models"
os.makedirs(MODEL_DIR, exist_ok=True)

def save_artifact(artifact: any, filename: str):
    """
    Saves any Python object (model, scaler, vectorizer, list, dict)
    to a file in the MODEL_DIR. Uses torch.save for .pth, joblib otherwise.
    """
    path = os.path.join(MODEL_DIR, filename)
    print(f"Saving artifact to {path}")
    try:
        if filename.endswith(".pth"):
            # Ensure we are saving the state_dict if it's a model artifact
            if isinstance(artifact, torch.nn.Module):
                 torch.save(artifact.state_dict(), path)
                 print(f"Saved PyTorch model state_dict via torch.save.")
            elif isinstance(artifact, dict): # Assume it's already a state_dict
                 torch.save(artifact, path)
                 print(f"Saved PyTorch state_dict via torch.save.")
            else:
                 print(f"Warning: Attempting to save non-dict/non-model artifact as .pth: {type(artifact)}")
                 torch.save(artifact, path) # Attempt save anyway
        else:
            joblib.dump(artifact, path)
            print(f"Saved artifact via joblib.dump.")
    except Exception as e:
        print(f"❌ Error saving artifact {filename}: {e}")
        # Optionally re-raise the exception if saving is critical
        # raise e

def load_artifact(filename: str) -> any:
    """
    Loads any Python object from a file.
    Uses torch.load for .pth files, joblib.load otherwise.
    """
    path = os.path.join(MODEL_DIR, filename)
    if not os.path.exists(path):
        print(f"Artifact {filename} not found at {path}.")
        return None

    print(f"Loading artifact from {path}")
    try:
        # --- NEW: Check file extension ---
        if filename.endswith(".pth"):
            # Load using torch.load, map_location handles CPU/GPU differences
            # If you train on GPU and predict on CPU, 'map_location=torch.device('cpu')' is crucial
            try:
                # Check if CUDA is available, otherwise map to CPU
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                artifact = torch.load(path, map_location=device)
                print(f"Loaded PyTorch artifact via torch.load (device: {device}).")
                return artifact
            except Exception as torch_load_err:
                 print(f"❌ torch.load failed for {filename}: {torch_load_err}")
                 return None # Return None if torch loading fails
        else:
            # Load other files using joblib
            artifact = joblib.load(path)
            print(f"Loaded artifact via joblib.load.")
            return artifact
        # --- END Check ---
    except FileNotFoundError: # Catch specific error again just in case
        print(f"Artifact {filename} not found during load attempt at {path}.")
        return None
    except Exception as e:
        # Catch other errors during loading (joblib or general)
        print(f"❌ Error loading artifact {filename}: {e}")
        import traceback
        traceback.print_exc() # Print traceback for debugging loading errors
        return None


def create_dummy_artifacts():
    """Creates placeholder artifacts for the API to load on startup."""
    # Only create if the files DO NOT exist
    sklearn_pipeline_path = os.path.join(MODEL_DIR, "model_pipeline.pkl")
    features_path = os.path.join(MODEL_DIR, "feature_list.pkl")

    if not os.path.exists(sklearn_pipeline_path):
        print("Creating dummy sklearn pipeline...")
        dummy_model = Pipeline([('model', LogisticRegression())])
        save_artifact(dummy_model, "model_pipeline.pkl")

    if not os.path.exists(features_path):
        print("Creating dummy feature list...")
        dummy_features = ["feature1", "feature2"]
        save_artifact(dummy_features, "feature_list.pkl")

    # Optionally create dummy SNN files if needed for initial startup testing,
    # but it's better to let a real training run create them.
    # snn_model_path = os.path.join(MODEL_DIR, "snn_model.pth")
    # snn_config_path = os.path.join(MODEL_DIR, "snn_config.joblib")
    # if not os.path.exists(snn_model_path) or not os.path.exists(snn_config_path):
    #     print("Note: Dummy SNN artifacts not created. Run SNN training to generate them.")


# Create dummy artifacts on first import if they are missing
create_dummy_artifacts()

