from fastapi import FastAPI, UploadFile, File, Form
from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional # Added Optional
import pandas as pd
import io
import os # Added
import torch # Added
import joblib # Added
import numpy as np # Added for SNN prediction processing
import traceback # Import traceback

from app.orchestrator import run_training_pipeline
from app.models import model_store
# --- NEW: Import SNN Class Definition ---
# Make sure the snn directory is structured correctly relative to app
try:
    # Adjust path if snn is inside app, e.g., from .snn.snn_trainer import ...
    from snn.snn_trainer import SimpleSNN, NUM_STEPS # Import class and config needed for prediction
    SNN_AVAILABLE_PREDICT = True
    print("Successfully imported SimpleSNN for prediction.")
except ImportError as e:
    print(f"Warning: Could not import SimpleSNN class for prediction: {e}. SNN predictions will fail.")
    SNN_AVAILABLE_PREDICT = False
    SimpleSNN = None # Placeholder if import fails
    NUM_STEPS = 25 # Default placeholder

app = FastAPI(
    title="AutoML Trainer API",
    description="API for training models and getting predictions."
)

# --- Global variables for loaded artifacts ---
# Standard ML
SKLEARN_PIPELINE = None
FEATURE_LIST = None # Shared original feature list

# SNN
SNN_MODEL: Optional[SimpleSNN] = None # Hold the instantiated SNN model object
SNN_PREPROCESSOR = None
SNN_CONFIG = None # Holds input_size, hidden_size, output_size, task, class_labels

# Active Model Type Flag
# ACTIVE_MODEL_TYPE = "sklearn" # REMOVED - No longer needed


@app.on_event("startup")
def load_artifacts_on_startup():
    """Load all necessary artifacts for both model types when the API starts."""
    global SKLEARN_PIPELINE, FEATURE_LIST
    global SNN_MODEL, SNN_PREPROCESSOR, SNN_CONFIG
    # global ACTIVE_MODEL_TYPE # REMOVED

    print("--- Loading Artifacts on Startup ---")

    # --- Load Common Feature List ---
    # Load this first as it's needed by both
    FEATURE_LIST = model_store.load_artifact("feature_list.pkl")
    if not FEATURE_LIST:
         print("⚠️ CRITICAL: Could not load feature_list.pkl. Predictions will likely fail.")
         # Allow startup to continue, but prediction endpoint will check FEATURE_LIST

    # --- Load Standard ML Artifacts ---
    SKLEARN_PIPELINE = model_store.load_artifact("model_pipeline.pkl")

    if SKLEARN_PIPELINE and FEATURE_LIST: # Check feature list again
        print("✅ Standard ML artifacts loaded successfully.")
    else:
        print("⚠️ Could not load all standard ML artifacts (pipeline or feature list). Sklearn predictions may fail.")

    # --- Load SNN Artifacts ---
    if SNN_AVAILABLE_PREDICT: # Only try if class import succeeded
        # Use updated model_store which handles .pth correctly
        snn_state_dict = model_store.load_artifact("snn_model.pth")
        SNN_PREPROCESSOR = model_store.load_artifact("snn_preprocessor.pkl")
        SNN_CONFIG = model_store.load_artifact("snn_config.joblib") # Changed from .pkl to .joblib based on orchestrator save

        # Check if all necessary components were loaded successfully
        if snn_state_dict and SNN_PREPROCESSOR and SNN_CONFIG and FEATURE_LIST:
            try:
                # Reconstruct the model using saved config
                print("Reconstructing SNN model...")
                # Ensure SimpleSNN is the actual class, not None
                if SimpleSNN is not None:
                    SNN_MODEL = SimpleSNN(
                        input_size=SNN_CONFIG['input_size'],
                        hidden_size=SNN_CONFIG['hidden_size'],
                        output_size=SNN_CONFIG['output_size'],
                        task=SNN_CONFIG['task']
                    )
                    # Load the saved weights
                    SNN_MODEL.load_state_dict(snn_state_dict)
                    SNN_MODEL.eval() # Set to evaluation mode
                    print("✅ SNN artifacts loaded and model reconstructed successfully.")
                else:
                    raise ImportError("SimpleSNN class definition is not available.")
            except ImportError as e: # Catch specific import error
                 print(f"❌ Error reconstructing SNN model: {e}. SNN predictions unavailable.")
                 SNN_MODEL = None
            except KeyError as e: # Catch missing keys in config
                 print(f"❌ Error reconstructing SNN model: Missing key '{e}' in snn_config.joblib. SNN predictions unavailable.")
                 SNN_MODEL = None
            except Exception as e: # Catch other potential errors during state dict loading etc.
                print(f"❌ Error reconstructing/loading SNN model state: {e}")
                SNN_MODEL = None # Ensure model is None if reconstruction fails
        else:
            # Print which specific SNN artifact failed to load
            missing_snn = []
            if not snn_state_dict: missing_snn.append("snn_model.pth")
            if not SNN_PREPROCESSOR: missing_snn.append("snn_preprocessor.pkl")
            if not SNN_CONFIG: missing_snn.append("snn_config.joblib") # Changed extension
            if not FEATURE_LIST and SNN_AVAILABLE_PREDICT: missing_snn.append("feature_list.pkl (needed for SNN)")
            print(f"⚠️ Could not load all SNN artifacts ({', '.join(missing_snn)}). SNN predictions will be unavailable.")
            SNN_MODEL = None
    else:
        print("ℹ️ SNN components (SimpleSNN class) not found, SNN predictions disabled.")
        SNN_MODEL = None

    # --- REMOVED Active Model Flag Loading ---

    print("--- Artifact Loading Complete ---")


# --- Response model for dual prediction ---
class PredictResponseDual(BaseModel):
    sklearn_prediction: Optional[List[Any]] = None
    sklearn_error: Optional[str] = None
    snn_prediction: Optional[List[Any]] = None
    snn_error: Optional[str] = None

class PredictRequest(BaseModel):
    data: List[Dict[str, Any]]


@app.post("/train")
async def train(
    file: UploadFile = File(...),
    target_column: str = Form(...),
    models: List[str] = Form(...),
    numeric_imputer: str = Form(...),
    categorical_imputer: str = Form(...),
    scaler: str = Form(...)
):
    """
    Upload CSV, run training synchronously, save artifacts,
    reload them, and return the final combined report or error.
    """
    # global ACTIVE_MODEL_TYPE # REMOVED
    try:
        contents = await file.read()
        data = pd.read_csv(io.BytesIO(contents))

        if target_column not in data.columns:
            return {"status": "error", "message": f"Target column '{target_column}' not found."}

        print(f"Starting synchronous training for target: {target_column}...")
        preprocessing_params = {
            'numeric_imputer': numeric_imputer,
            'categorical_imputer': categorical_imputer,
            'scaler': scaler
        }

        combined_report = run_training_pipeline(data, target_column, models, preprocessing_params)

        overall_status = combined_report.get("status", "error")
        if "success" in overall_status:
            print("Training completed with success status. Reloading artifacts...")
            load_artifacts_on_startup() # Rerun the startup loading function
        else:
             print("Training did not complete successfully. Not reloading artifacts.")

        return combined_report

    except Exception as e:
        traceback.print_exc()
        print(f"❌ Error during /train request processing: {e}")
        return { "status": "error", "message": f"An unexpected error occurred in API: {e}" }


@app.post("/predict", response_model=PredictResponseDual) # Use new response model
def predict(req: PredictRequest):
    """
    Serve predictions using both Sklearn and SNN models if available.
    """
    global FEATURE_LIST
    global SKLEARN_PIPELINE, SNN_MODEL, SNN_PREPROCESSOR, SNN_CONFIG

    print("Received prediction request.")
    response = PredictResponseDual() # Initialize response object

    if FEATURE_LIST is None:
         response.sklearn_error = "Feature list not loaded."
         response.snn_error = "Feature list not loaded."
         return response

    # --- Prepare Input Data ---
    try:
        input_df = pd.DataFrame(req.data)
        missing_cols = set(FEATURE_LIST) - set(input_df.columns)
        if missing_cols:
             err_msg = f"Input data missing required columns: {missing_cols}"
             response.sklearn_error = err_msg
             response.snn_error = err_msg
             return response
        input_df_prepared = input_df[FEATURE_LIST]
    except Exception as e:
        err_msg = f"Error preparing input data: {e}"
        response.sklearn_error = err_msg
        response.snn_error = err_msg
        return response

    # --- Sklearn Prediction ---
    if SKLEARN_PIPELINE:
        print("Attempting Sklearn prediction...")
        try:
            sklearn_preds = SKLEARN_PIPELINE.predict(input_df_prepared)
            response.sklearn_prediction = sklearn_preds.tolist() if isinstance(sklearn_preds, np.ndarray) else [sklearn_preds]
            print("✅ Sklearn prediction successful.")
        except Exception as e:
            print(f"❌ Sklearn prediction failed: {e}")
            # traceback.print_exc() # Uncomment for detailed debug
            response.sklearn_error = f"Sklearn prediction failed: {e}"
    else:
        print("ℹ️ Sklearn pipeline not loaded, skipping prediction.")
        response.sklearn_error = "Sklearn model not available."

    # --- SNN Prediction ---
    if SNN_MODEL and SNN_PREPROCESSOR and SNN_CONFIG:
        print("Attempting SNN prediction...")
        try:
            # 1. Preprocess
            input_processed = SNN_PREPROCESSOR.transform(input_df_prepared)
            # 2. Convert to Tensor
            if isinstance(input_processed, pd.DataFrame):
                 input_tensor = torch.tensor(input_processed.values, dtype=torch.float32)
            elif isinstance(input_processed, np.ndarray):
                 input_tensor = torch.tensor(input_processed, dtype=torch.float32)
            else:
                 input_tensor = torch.tensor(input_processed, dtype=torch.float32)
            # 3. Predict
            with torch.no_grad():
                 snn_outputs = SNN_MODEL(input_tensor)
            # 4. Process Output
            if SNN_CONFIG['task'] == 'classification':
                pred_indices = snn_outputs.argmax(dim=1).cpu().numpy()
                class_labels = SNN_CONFIG.get('class_labels')
                if class_labels:
                     pred_indices = np.clip(pred_indices, 0, len(class_labels) - 1)
                     snn_preds = [class_labels[i] for i in pred_indices]
                else:
                     snn_preds = pred_indices.tolist()
            else: # Regression
                snn_preds = snn_outputs.cpu().squeeze().numpy()
                if snn_preds.ndim == 0: snn_preds = [snn_preds.item()]
                else: snn_preds = snn_preds.tolist()

            response.snn_prediction = snn_preds
            print("✅ SNN prediction successful.")

        except Exception as e:
            print(f"❌ SNN prediction failed: {e}")
            # traceback.print_exc() # Uncomment for detailed debug
            response.snn_error = f"SNN prediction failed: {e}"
    else:
        print("ℹ️ SNN artifacts not fully loaded, skipping prediction.")
        response.snn_error = "SNN model not available."

    return response


if __name__ == "__main__":
    import uvicorn
    # Important: Use string format for app path when using reload=True
    uvicorn.run("app.api:app", host="0.0.0.0", port=8000, reload=True)

