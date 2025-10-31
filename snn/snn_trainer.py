import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate
from snntorch import functional as SF # SNN loss functions
# from snntorch import spikeplot as splt # Keep commented if not used yet

from torch.utils.data import DataLoader, TensorDataset, Subset # Added Subset
from sklearn.model_selection import train_test_split # Added for plot data split
from sklearn.metrics import confusion_matrix # Added for CM plot data
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple
import os # For saving model
import traceback # For detailed error printing

# Import standard preprocessing definition logic
try:
    # Assuming snn folder is at the same level as 'training' folder
    from training.trainer import AutoMLTrainer # Import to reuse _define_preprocessor, _detect_task
except ImportError:
     print("Could not import AutoMLTrainer from training.trainer for preprocessing definitions.")
     # Define dummy class or raise error if necessary
     class AutoMLTrainer: # Dummy class if import fails
          def _define_preprocessor(self, X): raise NotImplementedError("Preprocessing unavailable")
          def _detect_task(self, y): raise NotImplementedError("Task detection unavailable")

# Import model_store path configuration (adjust path if needed)
try:
    from app.models import model_store
except ImportError:
    print("Could not import model_store path. Defaulting save location.")
    # Define a default path if import fails
    class model_store:
         MODEL_DIR = "saved_models" # Default save directory


# --- Configuration ---
NUM_STEPS = 25  # Simulation time steps
BETA = 0.95    # Membrane potential decay rate (leak)
NUM_EPOCHS = 10 # Training epochs (keep low for speed)
BATCH_SIZE = 32
HIDDEN_SIZE = 64 # Define hidden size here

# --- Define a Simple Feedforward SNN ---
# This class definition needs to be accessible by app/api.py as well
class SimpleSNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, task='regression'):
        super().__init__()
        self.task = task
        spike_grad = surrogate.atan() # Or fast_sigmoid()

        # Initialize layers
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.lif1 = snn.Leaky(beta=BETA, spike_grad=spike_grad)
        self.fc2 = nn.Linear(hidden_size, output_size)
        # Output layer neuron type depends on task
        if self.task == 'regression':
            self.lif2 = snn.Leaky(beta=BETA, spike_grad=spike_grad, reset_mechanism="none") # Integrate output
        else: # Classification
            self.lif2 = snn.Leaky(beta=BETA, spike_grad=spike_grad)

    def forward(self, x):
        # Initialize hidden states at t=0
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()

        spk2_rec = []
        mem2_rec = []

        for step in range(NUM_STEPS):
            cur1 = self.fc1(x)
            spk1, mem1 = self.lif1(cur1, mem1)
            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)

            spk2_rec.append(spk2)
            mem2_rec.append(mem2)

        if self.task == 'regression':
            # Average membrane potential over time for regression output
            return torch.mean(torch.stack(mem2_rec), dim=0) # Average potential
        else: # Classification
            # Return spike counts over time for classification
            # Sum spikes over time before returning for prediction convenience
            return torch.stack(spk2_rec, dim=0).sum(dim=0) # Sum spikes -> [batch_size, output_size]


# --- Training Loop ---
def train_snn(model, train_loader, optimizer, criterion, task='regression'):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for data, targets in train_loader:
        data = data.float()
        targets = targets.float() # Ensure targets are float

        optimizer.zero_grad()
        outputs = model(data) # Shape: [batch_size, output_size] for classification (summed spikes), [batch_size, output_size] for regression (avg potential)

        if task == 'regression':
            # Ensure target shape matches output shape [batch_size, output_size] or [batch_size]
            if outputs.shape != targets.shape:
                 # Try squeezing output if target is 1D and output is 2D with size 1, or vice versa
                 if targets.ndim == 1 and outputs.ndim == 2 and outputs.shape[1] == 1:
                      outputs = outputs.squeeze(1)
                 elif targets.ndim == 2 and targets.shape[1] == 1 and outputs.ndim == 1:
                      targets = targets.squeeze(1)
                 # Recheck after potential squeeze
                 if outputs.shape != targets.shape:
                      # If still mismatch, add dimension to target (common case)
                      if outputs.ndim > targets.ndim:
                           targets = targets.unsqueeze(-1)
                      # If after adding dim it still doesn't match, log error and skip batch
                      if outputs.shape != targets.shape:
                           print(f"Shape mismatch in regression loss: outputs {outputs.shape}, targets {targets.shape}. Skipping batch.")
                           continue

            loss = criterion(outputs, targets)
        else: # Classification
            # outputs are already spike_counts [batch_size, output_size]
            targets_long = targets.long()
            if targets_long.ndim == 2 and targets_long.shape[-1] == 1: targets_long = targets_long.squeeze(-1) # Ensure target is 1D for CE Loss

            if outputs.shape[0] != targets_long.shape[0]:
                 print(f"Shape mismatch in classification loss: outputs {outputs.shape}, targets {targets_long.shape}. Skipping batch.")
                 continue

            loss = criterion(outputs, targets_long)
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets_long).sum().item()

        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg_loss = total_loss / len(train_loader) if len(train_loader) > 0 else 0
    accuracy = 100. * correct / total if total > 0 else 0
    return avg_loss, accuracy

# --- Function to Generate Plot Data for SNN ---
def generate_snn_plot_data(model, X_tensor, y_tensor, task, class_labels=None, feature_names_out=None):
    """Generates plot data (CM/Regression, Feature Importance) for SNN."""
    plot_data = {}
    model.eval() # Set model to evaluation mode

    with torch.no_grad():
        try:
            indices = np.arange(len(X_tensor))
            stratify_option = y_tensor.numpy() if task == 'classification' else None
            test_size = 0.25
            if int(len(y_tensor) * test_size) < 1: test_size = max(1 / len(y_tensor), 0.1)

            try:
                train_idx, test_idx = train_test_split(indices, test_size=test_size, random_state=42, stratify=stratify_option)
            except ValueError: # Fallback if stratification fails
                 print("SNN Plot Data: Stratification failed, using non-stratified split.")
                 train_idx, test_idx = train_test_split(indices, test_size=test_size, random_state=42)


            X_test_tensor = X_tensor[test_idx]
            y_test_tensor = y_tensor[test_idx]
             # Squeeze y_test_tensor before numpy conversion if it's 2D with size 1
            y_test_np_base = y_test_tensor.numpy()
            y_test_np = y_test_np_base.squeeze() if y_test_np_base.ndim > 1 and y_test_np_base.shape[-1] == 1 else y_test_np_base


            print(f"SNN Plot Data: Using test set shape X={X_test_tensor.shape}")

            # Get model predictions on the test set
            outputs_test = model(X_test_tensor) # Shape [n_test, n_classes] or [n_test, 1] or [n_test]

            if task == 'classification':
                # outputs_test are spike counts
                _, y_pred_indices = outputs_test.max(1)
                y_pred_np = y_pred_indices.cpu().numpy() # Ensure on CPU

                # Ensure y_test_np is also 1D for comparison
                if y_test_np.ndim > 1: y_test_np = y_test_np.squeeze()

                # Calculate confusion matrix
                if class_labels is None: # Generate default labels if needed
                     unique_labels_numeric = sorted(list(np.unique(np.concatenate((y_test_np, y_pred_np)))))
                     class_labels = [str(lbl) for lbl in unique_labels_numeric]

                # Ensure labels used in confusion_matrix match the range of indices
                cm_labels_indices = np.arange(outputs_test.shape[1]) # Use number of output neurons
                cm = confusion_matrix(y_test_np, y_pred_np, labels=cm_labels_indices)
                plot_data['confusion_matrix'] = cm.tolist()
                plot_data['class_labels'] = class_labels # Use original string labels for display
                print("Generated SNN confusion matrix data.")

            elif task == 'regression':
                # outputs_test is avg membrane potential
                y_pred_np = outputs_test.cpu().squeeze().numpy() # Ensure CPU and squeeze
                # Ensure y_test_np is also 1D
                if y_test_np.ndim > 1: y_test_np = y_test_np.squeeze()

                plot_data['y_true'] = y_test_np.tolist()
                plot_data['y_pred'] = y_pred_np.tolist()
                print("Generated SNN true vs predicted data for regression plot.")

            # --- SNN Feature Importance (Weight-based Proxy) ---
            try:
                # Use absolute mean of first layer weights
                weights = model.fc1.weight.data.cpu().abs().mean(dim=0).numpy() # Shape [input_size]
                if feature_names_out and len(weights) == len(feature_names_out):
                    importance_df = pd.DataFrame({'feature': feature_names_out, 'importance': weights})
                    importance_df = importance_df.sort_values('importance', ascending=False).head(15)
                    plot_data['feature_importance'] = importance_df.to_dict('records')
                    print("Generated SNN feature importance data (proxy).")
                else:
                    num_feat_names = len(feature_names_out) if feature_names_out else 0
                    print(f"SNN Feature Importance: Mismatch between weights ({len(weights)}) and names ({num_feat_names}). Skipping.")
            except Exception as e:
                print(f"Could not calculate SNN feature importance proxy: {e}")

        except Exception as e:
            print(f"Error generating SNN plot data: {e}")
            # import traceback # Already imported
            # traceback.print_exc() # Print traceback for plot data errors
            return {} # Return empty on error

    return plot_data
# --- END Plot Data Function ---


# --- Main SNN Training Function ---
def train_snn_model(data: pd.DataFrame, target_column: str, preprocessing_params: Dict[str, str]) -> Tuple[Dict, Dict]:
    """
    Trains an experimental SNN model.
    Returns artifacts dict and report dict including plot data.
    """
    print("--- SNN Training Workflow Started ---")
    artifacts = {}
    report = {}
    original_feature_list = list(data.drop(columns=[target_column], errors='ignore').columns)
    feature_names_out = None
    class_labels_for_report = None
    input_size_save = None
    output_size_save = None
    preprocessor = None # Define preprocessor variable in the main scope

    try:
        # --- 1. Data Cleaning and Preprocessing ---
        print(f"Original data shape: {data.shape}")
        data_clean = data.dropna(subset=[target_column]).copy()
        data_clean.reset_index(drop=True, inplace=True)
        print(f"Data shape after dropping missing targets: {data_clean.shape}")

        if data_clean.empty:
            raise ValueError("No data remaining after dropping missing target values.")

        X = data_clean.drop(columns=[target_column])
        y = data_clean[target_column]
        original_feature_list = list(X.columns) # Update

        if y.isnull().any():
             raise ValueError("NaN values still present in target 'y' after cleaning.")

        temp_trainer = AutoMLTrainer(preprocessing_params=preprocessing_params)
        task = temp_trainer._detect_task(y)
        # --- SAVE THE FITTED PREPROCESSOR ---
        preprocessor = temp_trainer._define_preprocessor(X) # Define
        print(f"SNN Task Detected: {task}")
        print("Preprocessing data for SNN...")
        X_processed = preprocessor.fit_transform(X) # Fit and transform here
        # --- END ---
        try: # Get feature names
             feature_names_out = list(preprocessor.get_feature_names_out())
        except Exception as name_err:
             print(f"Warning: could not get feature names out: {name_err}")
             # Generate default names if needed, based on the shape of X_processed
             num_cols = X_processed.shape[1]
             feature_names_out = [f"feature_{i}" for i in range(num_cols)]

        print(f"Data preprocessed. Shape: {X_processed.shape}")

        if isinstance(X_processed, pd.DataFrame):
            X_tensor = torch.tensor(X_processed.values, dtype=torch.float32)
        else: # Handle numpy array output
             X_tensor = torch.tensor(X_processed, dtype=torch.float32)

        if task == 'regression':
            y_tensor = torch.tensor(y.values, dtype=torch.float32).unsqueeze(1)
            criterion = nn.MSELoss()
            output_size = 1
        else: # Classification
            y_numeric, class_labels = pd.factorize(y)
            y_tensor = torch.tensor(y_numeric, dtype=torch.long)
            criterion = nn.CrossEntropyLoss() # Use standard CE loss with summed spike counts
            output_size = len(class_labels)
            class_labels_for_report = list(class_labels) # Factorize returns Index, convert to list

        train_dataset = TensorDataset(X_tensor, y_tensor)
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

        # --- 2. Define and Train SNN ---
        input_size = X_processed.shape[1]
        # Store config for saving
        input_size_save = input_size
        output_size_save = output_size

        model = SimpleSNN(input_size, HIDDEN_SIZE, output_size, task=task)
        optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)

        print(f"Starting SNN training for {NUM_EPOCHS} epochs...")
        final_loss = np.inf
        final_accuracy = 0.0
        for epoch in range(NUM_EPOCHS):
            epoch_loss, epoch_accuracy = train_snn(model, train_loader, optimizer, criterion, task)
            final_loss = epoch_loss
            final_accuracy = epoch_accuracy
            print(f"Epoch {epoch+1}/{NUM_EPOCHS}, Loss: {epoch_loss:.4f}" + (f", Accuracy: {epoch_accuracy:.2f}%" if task=='classification' else ""))

        # --- 3. Generate Plot Data ---
        snn_plot_data = generate_snn_plot_data(model, X_tensor, y_tensor, task, class_labels_for_report, feature_names_out)
        # --- End Generate Plot Data ---


        # --- 4. Prepare Artifacts and Report ---
        print("SNN training finished.")
        model_filename = "snn_model.pth"
        model_state_dict = model.state_dict()
        preprocessor_filename = "snn_preprocessor.pkl"
        config_filename = "snn_config.joblib" # Save config separately

        # --- SNN Model Configuration ---
        snn_config = {
            "input_size": input_size_save,
            "hidden_size": HIDDEN_SIZE,
            "output_size": output_size_save,
            "task": task,
            "class_labels": class_labels_for_report # Include labels if classification
        }

        # --- FIX: Ensure config_filename is included in artifacts ---
        artifacts = {
            model_filename: model_state_dict,
            preprocessor_filename: preprocessor, # Save the FITTED preprocessor
            config_filename: snn_config, # <<<--- THIS WAS MISSING
            "feature_list.pkl": original_feature_list # Keep original features for consistency
        }
        # --- END FIX ---


        score_label = "Accuracy (Train)" if task == 'classification' else "Loss (MSE Train)"
        score_value = final_accuracy if task == 'classification' else final_loss

        report = {
            "status": "success",
            "best_model_name": "SNN (Experimental)",
            "task": task,
            "validation_score": score_value,
            "score_label": score_label,
            "best_params": {"epochs": NUM_EPOCHS, "hidden_size": HIDDEN_SIZE, "beta": BETA, "num_steps": NUM_STEPS}, # SNN specific params
            "preprocessing_used": preprocessing_params,
            "final_data_shape": data_clean.shape,
            "original_feature_list": original_feature_list,
            "plot_data": snn_plot_data,
            "class_labels": class_labels_for_report # Add top-level class labels if needed
        }


    except Exception as e:
        print(f"❌ SNN Training Failed Unexpectedly: {e}")
        # Include traceback for debugging
        # import traceback # Already imported
        traceback.print_exc()
        report = {
            "status": "error",
            "message": f"SNN training failed: {e}",
            "original_feature_list": original_feature_list,
            "preprocessing_used": preprocessing_params,
            }
        artifacts = {}


    print("--- SNN Training Workflow Finished ---")
    return artifacts, report

