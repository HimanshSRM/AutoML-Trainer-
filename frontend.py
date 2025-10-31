import streamlit as st
import pandas as pd
import requests
import io
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix # Import for plotting CM

# --- Page Configuration ---
st.set_page_config(page_title="AutoML Trainer", page_icon="🤖", layout="wide")

# --- App Title ---
st.title("🤖 AutoML Trainer")
st.write("Upload your dataset, select your target, and train a model with no code.")

# --- FastAPI Backend URLs ---
TRAIN_URL = "http://127.0.0.1:8000/train"
PREDICT_URL = "http://127.0.0.1:8000/predict"

# --- Plotting Functions ---
# [Plotting functions remain unchanged - code omitted for brevity]
def plot_target_distribution(df, target_column):
    """Plots the distribution of the target variable."""
    if target_column not in df.columns:
        st.warning(f"Target column '{target_column}' not found for distribution plot.")
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    target_series = df[target_column].dropna() # Drop NaNs before plotting distribution
    if target_series.empty:
         st.warning("Target column has no valid data to plot distribution.")
         plt.close(fig) # Close the empty figure
         return

    try:
        # Check if target is likely categorical or numeric for plotting
        if pd.api.types.is_numeric_dtype(target_series) and target_series.nunique() > 20: # Heuristic for regression
            sns.histplot(target_series, kde=True, ax=ax)
            ax.set_title(f"Distribution of Target: {target_column} (Regression?)")
        else: # Treat as classification
            sns.countplot(x=target_series.astype(str), ax=ax, order = target_series.astype(str).value_counts().index) # Convert to str for countplot
            ax.set_title(f"Distribution of Target: {target_column} (Classification?)")
            plt.xticks(rotation=45, ha='right') # Improve label readability

        plt.tight_layout()
        st.pyplot(fig)
    except Exception as e:
        st.error(f"Error plotting target distribution: {e}")
    finally:
        plt.clf() # Clear the figure after displaying or on error
        plt.close(fig) # Ensure figure is closed

def plot_correlation_heatmap(df):
    """Plots the correlation heatmap for numeric features."""
    numeric_df = df.select_dtypes(include=np.number)
    if numeric_df.shape[1] < 2:
        st.write("Not enough numeric columns (need >= 2) for correlation heatmap.")
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    try:
        correlation_matrix = numeric_df.corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
        ax.set_title("Correlation Heatmap of Numeric Features")
        plt.xticks(rotation=45, ha='right'); plt.yticks(rotation=0)
        plt.tight_layout()
        st.pyplot(fig)
    except Exception as e:
        st.error(f"Error plotting correlation heatmap: {e}")
    finally:
        plt.clf()
        plt.close(fig)


# --- Result Plotting Functions ---
def plot_confusion_matrix_chart(cm_data, labels):
    """Plots a confusion matrix heatmap."""
    if not cm_data or not labels:
        st.write("Confusion matrix data not available.")
        return
    cm = np.array(cm_data)
    # Ensure labels are strings
    labels = [str(lbl) for lbl in labels]
    fig, ax = plt.subplots(figsize=(6, 5))
    try:
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_xlabel('Predicted labels')
        ax.set_ylabel('True labels')
        ax.set_title('Confusion Matrix')
        plt.tight_layout()
        st.pyplot(fig)
    except Exception as e:
        st.error(f"Error plotting confusion matrix: {e}")
    finally:
        plt.clf()
        plt.close(fig)


def plot_regression_predictions_chart(y_true, y_pred):
    """Plots true vs. predicted values for regression."""
    if not isinstance(y_true, list) or not isinstance(y_pred, list) or len(y_true) == 0 or len(y_true) != len(y_pred):
        st.write("Regression prediction data not available or invalid.")
        return

    # Convert to numpy arrays and remove potential NaNs introduced during processing/prediction
    y_true_np = np.array(y_true)
    y_pred_np = np.array(y_pred)
    valid_indices = ~np.isnan(y_true_np) & ~np.isnan(y_pred_np)
    y_true_clean = y_true_np[valid_indices]
    y_pred_clean = y_pred_np[valid_indices]

    if len(y_true_clean) == 0:
        st.write("No valid regression prediction data points to plot.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    try:
        ax.scatter(y_true_clean, y_pred_clean, alpha=0.6)
        # Calculate min/max based on cleaned data
        min_val = 0
        max_val = 1
        if len(y_true_clean) > 0: # Avoid errors on empty arrays
            min_val = min(min(y_true_clean), min(y_pred_clean))
            max_val = max(max(y_true_clean), max(y_pred_clean))
        ax.plot([min_val, max_val], [min_val, max_val], '--', color='red', label='Ideal') # Add diagonal line
        ax.set_xlabel('True Values')
        ax.set_ylabel('Predicted Values')
        ax.set_title('Regression: True vs. Predicted Values')
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
    except Exception as e:
        st.error(f"Error plotting regression predictions: {e}")
    finally:
        plt.clf()
        plt.close(fig)


def plot_feature_importance_chart(importance_data):
    """Plots feature importances as a bar chart."""
    if not importance_data:
        st.write("Feature importance data not available for the model.") # Generic message
        return

    try:
        df_importance = pd.DataFrame(importance_data)
        # Ensure importance is numeric before plotting
        df_importance['importance'] = pd.to_numeric(df_importance['importance'], errors='coerce')
        df_importance = df_importance.dropna(subset=['importance'])

        if df_importance.empty:
             st.write("No valid feature importance values to plot.")
             return

        df_importance = df_importance.sort_values('importance', ascending=True) # Horizontal plot looks better ascending

        fig, ax = plt.subplots(figsize=(10, max(6, len(df_importance)*0.4))) # Dynamic height
        ax.barh(df_importance['feature'], df_importance['importance'])
        ax.set_xlabel('Importance Score')
        ax.set_ylabel('Feature')
        ax.set_title('Top Feature Importances')
        plt.tight_layout()
        st.pyplot(fig)
    except Exception as e:
        st.error(f"Error plotting feature importance: {e}")
    finally:
        plt.clf()
        plt.close(fig)

# --- END Plotting Functions ---


# --- Initialize Session State ---
if 'training_results' not in st.session_state:
    st.session_state.training_results = None
if 'last_uploaded_filename' not in st.session_state:
     st.session_state.last_uploaded_filename = None
if 'original_dataframe' not in st.session_state: # Store original df for prediction form
     st.session_state.original_dataframe = None

# --- Main App Logic ---
uploaded_file = st.file_uploader("1. Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    # Clear previous results if a new file is uploaded
    if st.session_state.last_uploaded_filename != uploaded_file.name:
         st.session_state.training_results = None
         st.session_state.last_uploaded_filename = uploaded_file.name
         st.session_state.original_dataframe = None # Clear df too
         print("New file uploaded, clearing previous results.")

    buffer = io.BytesIO(uploaded_file.getvalue())
    try:
        # Load and store the original dataframe in session state
        if st.session_state.original_dataframe is None:
             st.session_state.original_dataframe = pd.read_csv(buffer)
        df = st.session_state.original_dataframe # Use the stored df
        st.success("CSV file loaded successfully!")
    except Exception as e:
        st.error(f"Error reading CSV: {e}")
        st.session_state.original_dataframe = None # Clear df on error
        st.stop()

    st.subheader("Data Preview")
    st.dataframe(df.head())

    columns = list(df.columns)

    st.subheader("2. Select Target Column")
    target_column = st.selectbox(
        label="Select the target variable",
        options=columns,
        index=len(columns)-1 # Default to last column
    )

    st.subheader("Visualizations (EDA)")
    with st.expander("📊 View Data Plots"):
        st.write("Basic plots based on uploaded data and selected target.")
        show_target_dist = st.checkbox("Show Target Distribution", value=True, key='eda_target')
        show_heatmap = st.checkbox("Show Correlation Heatmap", value=True, key='eda_heatmap')
        if show_target_dist:
            st.write(f"**Plot 1: Target Variable ('{target_column}') Distribution**")
            plot_target_distribution(df.copy(), target_column)
        if show_heatmap:
             st.write("**Plot 2: Correlation Heatmap (Numeric Features Only)**")
             plot_correlation_heatmap(df.copy())

    st.subheader("3. Preprocessing Options")
    col1, col2, col3 = st.columns(3)
    with col1:
        numeric_imputer = st.selectbox("Missing Numeric:", options=['median', 'mean', 'most_frequent'], index=0)
    with col2:
        categorical_imputer = st.selectbox("Missing Categorical:", options=['most_frequent', 'constant'], index=0)
    with col3:
        scaler = st.selectbox("Scale Numeric:", options=['StandardScaler', 'MinMaxScaler', 'None'], index=0)

    st.subheader("4. Select Models")
    # Add SNN option here
    ALL_MODELS = ['LogisticRegression', 'RandomForest', 'LGBM', 'XGBoost', 'Ridge', 'RandomForestRegressor', 'SNN (Experimental)']
    selected_models = st.multiselect("Select models:", options=ALL_MODELS, default=['LogisticRegression', 'RandomForest', 'LGBM', 'XGBoost', 'Ridge', 'RandomForestRegressor']) # Default to standard models

    st.subheader("5. Start Training")
    if st.button("🚀 Train Model", type="primary"):
        st.session_state.training_results = None # Clear old results before starting
        if not selected_models:
            st.error("Please select at least one model to train.")
        else:
            files = {'file': (uploaded_file.name, uploaded_file.getvalue(), 'text/csv')}
            data = {
                'target_column': target_column,
                'models': selected_models,
                'numeric_imputer': numeric_imputer,
                'categorical_imputer': categorical_imputer,
                'scaler': scaler
            }
            try:
                with st.spinner("Training in progress... This may take several minutes (SNN can be slow)."):
                    response = requests.post(TRAIN_URL, files=files, data=data, timeout=900) # Increased timeout

                if response.status_code == 200:
                    st.session_state.training_results = response.json()
                    # Determine overall success based on the new combined report structure
                    overall_status = st.session_state.training_results.get("status", "unknown")
                    if "success" in overall_status: # Catches "success" and "success_partial"
                         st.success(f"✅ Training Job Completed (Status: {overall_status})!")
                         # Add warning message if partial success
                         if overall_status == "success_partial":
                              st.warning(st.session_state.training_results.get("message", "Partial success, check details below."))
                         st.rerun() # Re-run to display results immediately
                    elif overall_status == "error":
                         st.error(f"❌ Training Failed: {st.session_state.training_results.get('message', 'Unknown backend error')}")
                    else:
                         st.warning(f"Training completed with unknown status: {overall_status}")

                else:
                    st.error(f"❌ Error communicating with backend: {response.status_code} - {response.text}")
                    st.session_state.training_results = {"status": "error", "message": f"HTTP Error {response.status_code}"}
            except requests.exceptions.Timeout:
                 st.error("❌ Backend connection timed out. The training process might be taking too long or crashed.")
                 st.session_state.training_results = {"status": "error", "message": "Request timed out"}
            except requests.exceptions.RequestException as e:
                st.error(f"❌ Failed to connect to backend: {e}")
                st.session_state.training_results = {"status": "error", "message": f"Connection Error: {e}"}

# --- Display Results and Plots AFTER training ---
# Check if results exist (could be success, partial success, or error)
if st.session_state.training_results:
    st.divider()
    st.subheader("6. Training Results & Visualizations")
    results_data = st.session_state.training_results
    overall_status = results_data.get("status", "unknown")
    overall_message = results_data.get("message", "") # Get top-level message if present

    # Display overall status message if it indicates partial success or specific errors
    if overall_status == "success_partial":
         st.warning(overall_message)
    elif overall_status == "error" and overall_message: # Show top-level error only if specific reports aren't available below
         if not results_data.get("standard_ml_report") and not results_data.get("snn_report"):
              st.error(f"Training failed: {overall_message}")

    # --- Display Standard ML Results ---
    ml_report_data = results_data.get("standard_ml_report")
    if ml_report_data and isinstance(ml_report_data, dict):
        ml_status = ml_report_data.get("status")
        st.write("### Standard ML Model Results")
        if ml_status == "success":
            report = ml_report_data # Use the nested report

            col1_res, col2_res = st.columns(2)
            with col1_res:
                 st.metric("Best Model Found", report.get('best_model_name', 'N/A'))
            with col2_res:
                score = report.get('validation_score', 'N/A')
                score_label = "CV Accuracy" if report.get('task') == 'classification' else "CV R² Score"
                score_value = "N/A"
                if isinstance(score, (int, float)) and np.isfinite(score):
                     score_value = f"{score*100:.2f}%" if report.get('task') == 'classification' else f"{score:.4f}"
                st.metric(score_label, score_value)

            # --- NEW: Model Comparison Table ---
            st.write("#### Model Comparison (HPO Trials)")
            all_trials = report.get("all_trials_results")
            if all_trials and isinstance(all_trials, list):
                try:
                    trials_display_df = pd.DataFrame(all_trials)
                    # Display relevant columns
                    display_cols = ["Trial", "Model", f"Validation_{score_label.split(' ')[1]}", "State", "Params"] # Adjust score label dynamically
                    # Ensure the score column exists before trying to display it
                    score_col_name_display = f"Validation_{score_label.split(' ')[1]}"
                    if score_col_name_display not in trials_display_df.columns:
                        # Fallback if the score column name is different
                        potential_score_cols = [col for col in trials_display_df.columns if col.startswith("Validation_")]
                        if potential_score_cols:
                            display_cols[2] = potential_score_cols[0] # Use the first one found
                        else:
                            display_cols.pop(2) # Remove score column if not found

                    # Ensure all display_cols actually exist in the DataFrame before selecting
                    final_display_cols = [col for col in display_cols if col in trials_display_df.columns]

                    st.dataframe(trials_display_df[final_display_cols], use_container_width=True)
                except Exception as table_e:
                    st.warning(f"Could not display trial comparison table: {table_e}")
            else:
                st.write("Detailed trial results not available in the report.")
            # --- END NEW ---


            explanation = report.get("explanation_text")
            if explanation:
                 st.write("#### Explanation (from Llama 3 via Ollama)")
                 st.markdown(explanation)

            st.write("#### Evaluation Plots (on Test Split)")
            plot_data = report.get("plot_data", {})
            task = report.get("task")
            plot_col1, plot_col2 = st.columns(2)
            with plot_col1:
                if task == 'classification':
                    st.write("**Confusion Matrix**")
                    plot_confusion_matrix_chart(plot_data.get('confusion_matrix'), plot_data.get('class_labels'))
                elif task == 'regression':
                     st.write("**True vs. Predicted Values**")
                     plot_regression_predictions_chart(plot_data.get('y_true'), plot_data.get('y_pred'))
                else:
                     st.write("Task type unknown, cannot display primary evaluation plot.")
            with plot_col2:
                 st.write("**Feature Importance**")
                 plot_feature_importance_chart(plot_data.get('feature_importance'))

            with st.expander("View Standard ML Report Details (JSON)"):
                st.json(report)

        elif ml_status == "skipped":
             st.info("Standard ML training was skipped.")
        else: # Handle error status for standard ML
             st.error(f"Standard ML training failed: {ml_report_data.get('message', 'Unknown error')}")
             with st.expander("View Standard ML Error Details (JSON)"):
                  st.json(ml_report_data)

    # --- Display SNN Results ---
    snn_report_data = results_data.get("snn_report")
    if snn_report_data and isinstance(snn_report_data, dict):
        st.divider(); st.write("### SNN (Experimental) Results")
        snn_status = snn_report_data.get("status")
        if snn_status == "success":
            report = snn_report_data
            col1_snn, col2_snn = st.columns(2)
            with col1_snn: st.metric("SNN Model", report.get('best_model_name', 'SNN'))
            with col2_snn:
                score = report.get('validation_score', 'N/A')
                score_label = report.get('score_label', "Score")
                score_value = "N/A"
                if isinstance(score, (int, float)) and np.isfinite(score):
                     if "accuracy" in score_label.lower(): score_value = f"{score:.2f}%"
                     else: score_value = f"{score:.4f}"
                st.metric(score_label, score_value)
            st.write("#### Evaluation Plots (on Test Split)")
            plot_data = report.get("plot_data", {})
            task = report.get("task")
            plot_col1_snn, plot_col2_snn = st.columns(2)
            with plot_col1_snn:
                if task == 'classification':
                    st.write("**Confusion Matrix**")
                    plot_confusion_matrix_chart(plot_data.get('confusion_matrix'), plot_data.get('class_labels'))
                elif task == 'regression':
                     st.write("**True vs. Predicted Values**")
                     plot_regression_predictions_chart(plot_data.get('y_true'), plot_data.get('y_pred'))
                else: st.write("Task type unknown.")
            with plot_col2_snn:
                 st.write("**Feature Importance (Proxy)**")
                 plot_feature_importance_chart(plot_data.get('feature_importance'))
            with st.expander("View SNN Report Details (JSON)"): st.json(report)
        else:
             st.error(f"SNN training failed: {snn_report_data.get('message', 'Unknown error')}")
             with st.expander("View SNN Error Details (JSON)"): st.json(snn_report_data)

    # --- Comparison Section ---
    if ml_report_data and ml_report_data.get("status") == "success" and \
       snn_report_data and snn_report_data.get("status") == "success":
        st.divider(); st.subheader("Comparison")
        try:
             ml_score = ml_report_data.get('validation_score')
             snn_score = snn_report_data.get('validation_score')
             ml_task = ml_report_data.get('task')
             snn_task = snn_report_data.get('task')
             ml_score_label = "CV Accuracy" if ml_task == 'classification' else "CV R² Score"
             snn_score_label = snn_report_data.get('score_label', "Score")
             if isinstance(ml_score, (int, float)) and np.isfinite(ml_score) and \
                isinstance(snn_score, (int, float)) and np.isfinite(snn_score) and \
                ml_task == snn_task:
                 ml_higher_is_better = (ml_task == 'classification' or ml_task == 'regression')
                 snn_higher_is_better = "accuracy" in snn_score_label.lower()
                 ml_val = ml_score * 100 if ml_task == 'classification' else ml_score
                 snn_val = snn_score
                 if ml_higher_is_better == snn_higher_is_better:
                     winner = "Standard ML" if (ml_higher_is_better and ml_val > snn_val) or (not ml_higher_is_better and ml_val < snn_val) else "SNN (Experimental)"
                     comparison_text = f"🏆 **{winner}** performed better based on this metric."
                 else: comparison_text = "Cannot directly compare scores (metrics differ)."
                 st.write(f"Comparing **{ml_score_label}** vs. **{snn_score_label}**:")
                 st.write(f"- Standard ML Score: **{ml_val:.4f}**")
                 st.write(f"- SNN Score: **{snn_val:.4f}**")
                 st.info(comparison_text)
             else:
                  st.write("Cannot directly compare scores (tasks/metrics differ or scores invalid).")
                  st.write(f"- Standard ML Score ({ml_score_label}): {ml_score}")
                  st.write(f"- SNN Score ({snn_score_label}): {snn_score}")
        except Exception as comp_err: st.warning(f"Could not generate comparison: {comp_err}")

    # --- Prediction Section ---
    st.divider(); st.subheader("7. Make a Prediction")
    feature_list_for_pred = None
    pred_task = None
    pred_target_col = target_column
    if ml_report_data and ml_report_data.get("status") == "success":
        feature_list_for_pred = ml_report_data.get("original_feature_list")
        pred_task = ml_report_data.get("task")
    elif snn_report_data and snn_report_data.get("status") == "success":
        feature_list_for_pred = snn_report_data.get("original_feature_list")
        pred_task = snn_report_data.get("task")
    st.info(f"Prediction uses artifacts loaded by the backend. Results from all available models will be shown.")
    if ("success" in overall_status) and feature_list_for_pred and isinstance(feature_list_for_pred, list):
        st.write("Enter values for a single instance:")
        input_data = {}
        cols_per_row = 3
        form_cols = st.columns(cols_per_row)
        col_index = 0
        if st.session_state.original_dataframe is not None:
            original_df_inputs = st.session_state.original_dataframe[feature_list_for_pred]
            for feature in feature_list_for_pred:
                current_col = form_cols[col_index % cols_per_row]
                with current_col:
                    col_dtype = original_df_inputs[feature].dtype
                    unique_vals = original_df_inputs[feature].dropna().unique()
                    if pd.api.types.is_numeric_dtype(col_dtype) and len(unique_vals) > 20:
                        min_val = float(original_df_inputs[feature].min()) if not pd.isna(original_df_inputs[feature].min()) else 0.0
                        max_val = float(original_df_inputs[feature].max()) if not pd.isna(original_df_inputs[feature].max()) else min_val + 10.0
                        if max_val <= min_val: max_val = min_val + 1.0
                        mean_val = float(original_df_inputs[feature].mean()) if not pd.isna(original_df_inputs[feature].mean()) else min_val
                        value_to_use = max(min_val, min(max_val, mean_val))
                        input_data[feature] = st.number_input(
                            label=f"{feature}", min_value=min_val, max_value=max_val,
                            value=value_to_use, step= (max_val - min_val) / 100 if (max_val-min_val)>0 else 1.0,
                            key=f"predict_{feature}"
                        )
                    else: # Categorical
                        options = sorted([str(val) for val in unique_vals])
                        has_nulls = original_df_inputs[feature].isnull().any()
                        if has_nulls and "None" not in options: options.insert(0, "None")
                        default_index = 0
                        try:
                            mode_result = original_df_inputs[feature].mode()
                            if not mode_result.empty:
                                mode_val = str(mode_result[0])
                                if mode_val in options: default_index = options.index(mode_val)
                                elif pd.isna(mode_result[0]) and "None" in options: default_index = options.index("None")
                        except Exception: pass
                        selected_option = st.selectbox(
                            label=f"{feature}", options=options, index=default_index, key=f"predict_{feature}"
                        )
                        input_data[feature] = None if selected_option == "None" else selected_option
                col_index += 1
            if st.button("🔮 Predict", key="predict_button"):
                prediction_payload = {"data": [input_data]}
                st.write("Sending data to prediction endpoint:")
                st.json(prediction_payload)
                try:
                    predict_response = requests.post(PREDICT_URL, json=prediction_payload, timeout=30)
                    if predict_response.status_code == 200:
                        predict_result = predict_response.json()
                        st.write("### Prediction Results")
                        sklearn_pred = predict_result.get("sklearn_prediction")
                        sklearn_err = predict_result.get("sklearn_error")
                        if sklearn_pred is not None and len(sklearn_pred) > 0:
                             pred_display = f"{sklearn_pred[0]:.2f}" if isinstance(sklearn_pred[0], (int, float)) else sklearn_pred[0]
                             st.success(f"**Standard ML Prediction:** `{pred_display}`")
                        elif sklearn_err: st.warning(f"**Standard ML Prediction:** {sklearn_err}")
                        else: st.warning(f"**Standard ML Prediction:** Not available.")
                        snn_pred = predict_result.get("snn_prediction")
                        snn_err = predict_result.get("snn_error")
                        if snn_pred is not None and len(snn_pred) > 0:
                             pred_display = f"{snn_pred[0]:.2f}" if isinstance(snn_pred[0], (int, float)) else snn_pred[0]
                             st.info(f"**SNN Prediction:** `{pred_display}`")
                        elif snn_err: st.warning(f"**SNN Prediction:** {snn_err}")
                        else: st.warning(f"**SNN Prediction:** Not available.")
                    else: st.error(f"Error from prediction endpoint: {predict_response.status_code} - {predict_response.text}")
                except requests.exceptions.RequestException as e: st.error(f"Failed to connect: {e}")
        else: st.warning("Original data needed in session state for prediction form.")
    else: st.info("Train a model successfully to enable prediction.")

# --- Display overall error message if training failed completely ---
elif st.session_state.training_results and isinstance(st.session_state.training_results, dict) and "success" not in st.session_state.training_results.get("status",""):
    st.divider(); st.subheader("6. Training Results")
    overall_message = st.session_state.training_results.get('message', 'Unknown training error')
    st.error(f"Training failed: {overall_message}")
    ml_report_data = st.session_state.training_results.get("standard_ml_report")
    if ml_report_data and ml_report_data.get("status") == "error":
         with st.expander("View Standard ML Error Details (JSON)"): st.json(ml_report_data)
    snn_report_data = st.session_state.training_results.get("snn_report")
    if snn_report_data and snn_report_data.get("status") == "error":
         with st.expander("View SNN Error Details (JSON)"): st.json(snn_report_data)

