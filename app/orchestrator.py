import pandas as pd
from app.models import model_store
from training.trainer import train_best_model
from explain.llama_index_docs import generate_explanations
from typing import List, Dict, Tuple
import torch
import os
import copy
import traceback # Import traceback

# --- SNN Trainer Import ---
try:
    from snn.snn_trainer import train_snn_model
    SNN_AVAILABLE = True
except ImportError:
    print("Warning: snn_trainer module not found. SNN training will be disabled.")
    SNN_AVAILABLE = False
    def train_snn_model(data, target_column, preprocessing_params):
        print("SNN Trainer not available.")
        return {}, {"status": "error", "message": "SNN components not found or installed incorrectly."}
# --- END SNN Import ---


def run_training_pipeline(
    data: pd.DataFrame,
    target_column: str,
    models: List[str],
    preprocessing_params: Dict[str, str]
) -> Dict:
    """
    Runs standard ML HPO and optionally SNN training. Saves artifacts.
    Returns a combined report.
    """
    standard_ml_models = [m for m in models if m != "SNN (Experimental)"]
    snn_selected = "SNN (Experimental)" in models

    final_report = {
        "status": "pending",
        "standard_ml_report": None,
        "snn_report": None
    }
    all_artifacts = {}
    # last_successful_model_type = None # REMOVED

    # --- 1. Run Standard ML Training ---
    if standard_ml_models:
        print(f"Standard ML models selected ({standard_ml_models}). Running HPO workflow...")
        try:
            ml_artifacts, ml_report = train_best_model(data, target_column, standard_ml_models, preprocessing_params)
            # Ensure ml_report is a dict, even on error from trainer
            if not isinstance(ml_report, dict):
                 print(f"Warning: Standard ML trainer returned non-dict: {type(ml_report)}")
                 ml_report = {"status":"error", "message":"Trainer returned invalid format"}

            if ml_report.get("status") == "success":
                print("✅ Standard ML Training Completed.")
                final_report["standard_ml_report"] = ml_report
                all_artifacts.update(ml_artifacts)
                # last_successful_model_type = "sklearn" # REMOVED
                try:
                    if all(k in ml_report for k in ['task', 'best_model_name', 'validation_score', 'preprocessing_used', 'best_params']):
                         explanation = generate_explanations(ml_report)
                         final_report["standard_ml_report"]["explanation_text"] = explanation
                    else:
                         final_report["standard_ml_report"]["explanation_text"] = "Explanation N/A (missing report details)."
                except Exception as e:
                    print(f"Failed to generate explanation for ML report: {e}")
                    final_report["standard_ml_report"]["explanation_text"] = f"Error generating explanation: {e}"
            else:
                print(f"❌ Standard ML Training Reported Error: {ml_report.get('message')}")
                final_report["standard_ml_report"] = ml_report # Store error
        except Exception as e:
             print(f"❌ Unexpected Error during Standard ML Training: {e}")
             traceback.print_exc() # Print full traceback here too
             final_report["standard_ml_report"] = {"status": "error", "message": f"Standard ML training failed unexpectedly: {e}"}
    else:
        print("No standard ML models selected. Skipping HPO workflow.")
        final_report["standard_ml_report"] = {"status": "skipped", "message": "No standard ML models were selected."}

    # --- 2. Run SNN Training ---
    if snn_selected:
        print("SNN model selected. Running SNN training workflow...")
        if not SNN_AVAILABLE:
            final_report["snn_report"] = {"status": "error", "message": "SNN selected, but SNN components are not available."}
        else:
            try:
                snn_artifacts, snn_report_raw = train_snn_model(data, target_column, preprocessing_params)
                if not isinstance(snn_report_raw, dict):
                     print(f"Warning: SNN trainer returned non-dict: {type(snn_report_raw)}")
                     snn_report_raw = {"status":"error", "message":"SNN Trainer returned invalid format"}
                if "status" not in snn_report_raw: snn_report_raw["status"] = "unknown"

                if snn_report_raw.get("status") == "success":
                     print("✅ SNN Training Completed.")
                     final_report["snn_report"] = snn_report_raw
                     all_artifacts.update(snn_artifacts)
                     # last_successful_model_type = "snn" # REMOVED
                else:
                     print(f"❌ SNN Training Reported Error: {snn_report_raw.get('message')}")
                     final_report["snn_report"] = snn_report_raw
            except Exception as e:
                traceback.print_exc()
                print(f"❌ Unexpected Error during SNN Training: {e}")
                final_report["snn_report"] = {"status": "error", "message": f"SNN training failed unexpectedly: {e}"}
    else:
        print("SNN model not selected. Skipping SNN workflow.")


    # --- 3. Determine Overall Status and Save Artifacts ---
    # --- SAFER STATUS CHECK ---
    ml_report_data = final_report.get("standard_ml_report")
    ml_status = ml_report_data.get("status", "not_run") if isinstance(ml_report_data, dict) else "not_run"

    snn_report_data = final_report.get("snn_report")
    snn_status = snn_report_data.get("status", "not_run") if isinstance(snn_report_data, dict) else "not_run"
    # --- END SAFER STATUS CHECK ---

    last_successful_model_type = None # Determine this *after* checking status
    if ml_status == "success":
        last_successful_model_type = "sklearn"
    if snn_status == "success":
        last_successful_model_type = "snn" # SNN overrides if it also succeeds

    if ml_status == "success" or snn_status == "success":
        if ml_status == "success" and snn_status == "success":
             final_report["status"] = "success"
             final_report["message"] = "Both Standard ML and SNN training succeeded."
        elif ml_status == "success":
             final_report["status"] = "success_partial"
             final_report["message"] = "Standard ML training succeeded, but SNN training did not run or failed."
        else: # Only SNN succeeded
             final_report["status"] = "success_partial"
             final_report["message"] = "SNN training succeeded, but Standard ML training did not run or failed."

        if all_artifacts:
            print(f"Saving {len(all_artifacts)} total artifacts...")
            print(f"DEBUG: Artifact keys TO BE SAVED: {list(all_artifacts.keys())}")
            active_model_flag_path = os.path.join(model_store.MODEL_DIR, "active_model_type.txt") # Still save flag if needed elsewhere
            for filename, artifact_object in all_artifacts.items():
                print(f"Attempting to save artifact: {filename} (Type: {type(artifact_object)})")
                try:
                    model_store.save_artifact(artifact_object, filename)
                except Exception as save_err:
                     print(f"❌❌❌ CRITICAL Error saving artifact {filename}: {save_err}")
                     traceback.print_exc()
                     final_report["message"] = final_report.get("message", "") + f" Warning: Failed to save {filename}."

            # --- Save the active model flag (based on last success) ---
            # Although API is predicting both, flag might be useful for UI hints
            if last_successful_model_type:
                 try:
                      with open(active_model_flag_path, "w") as f:
                           f.write(last_successful_model_type)
                      print(f"Saved active model type: {last_successful_model_type}")
                 except Exception as flag_err:
                      print(f"❌ Error saving active model flag: {flag_err}")
                      final_report["message"] = final_report.get("message", "") + " Warning: Failed to save active model flag."
            else:
                 print("No successful model trained, not saving active model flag.")


    else: # Neither succeeded or ran
        final_report["status"] = "error"
        ml_err = ""
        if isinstance(ml_report_data, dict): ml_err = ml_report_data.get("message", "")

        snn_err = ""
        if isinstance(snn_report_data, dict): snn_err = snn_report_data.get("message", "")

        error_msgs = [msg for msg in [ml_err, snn_err] if msg and isinstance(msg, str)]
        if error_msgs:
             final_report["message"] = "Training failed. " + " | ".join(error_msgs)
        else:
             final_report["message"] = "Training failed for unknown reasons or no models selected."

    print(f"✅ Orchestration Completed. Overall Status: {final_report['status']}")
    return final_report