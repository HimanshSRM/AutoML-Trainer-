import pandas as pd
import numpy as np
import optuna
import joblib
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score, confusion_matrix # Added confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from typing import List, Dict, Tuple
import traceback # Import traceback

# Model Imports
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import lightgbm as lgb
import xgboost as xgb

# --- The Core AutoMLTrainer Class ---

class AutoMLTrainer:
    def __init__(self, n_trials=20, model_choices: List[str] = None, preprocessing_params: Dict[str, str] = None):
        self.n_trials = n_trials

        # All models supported
        self.ALL_CLASSIFICATION_MODELS = ['LogisticRegression', 'RandomForest', 'LGBM', 'XGBoost']
        self.ALL_REGRESSION_MODELS = ['Ridge', 'RandomForestRegressor'] # Add LGBMRegressor etc. here

        self.model_choices = model_choices if model_choices else []
        self.preprocessing_params = preprocessing_params if preprocessing_params else {}

        self.task = None
        self.preprocessor = None # Will store the *definition*
        self.best_model = None
        self.best_params = None
        self.artifacts = {}
        self.report = {}
        self.feature_names_out = None # To store feature names after preprocessing
        self.y_nunique = 0 # Store target unique count for model logic

    def fit(self, data: pd.DataFrame, target_column: str):
        """
        Public method to run the entire AutoML pipeline.
        Now includes returning all trial results.
        """
        print("--- AutoML Pipeline Started ---")

        # --- Clean Target Variable ---
        print(f"Original data shape: {data.shape}")
        data_clean = data.dropna(subset=[target_column]).copy() # Use copy to avoid SettingWithCopyWarning
        print(f"Data shape after dropping missing targets: {data_clean.shape}")

        # Reset index after dropping rows to prevent alignment issues later
        data_clean.reset_index(drop=True, inplace=True)

        if data_clean.empty:
             raise ValueError("No data remaining after dropping missing target values.")

        X = data_clean.drop(columns=[target_column])
        y = data_clean[target_column]
        feature_list = list(X.columns) # Original feature names

        # Check for NaNs in y after cleaning (should be 0)
        print(f"Checking for NaNs in y after cleaning and reset: {y.isnull().sum()}")
        if y.isnull().any():
             raise ValueError("NaN values still present in target variable 'y' after cleaning.")

        self.task = self._detect_task(y)
        self.y_nunique = y.nunique() # Store unique count for use in objective/model init
        print(f"Detected Task: {self.task}")

        # Define preprocessor based on user's choices
        # We define it here but fit it later inside the objective/final fit
        self.preprocessor = self._define_preprocessor(X)

        print(f"Starting HPO with {self.n_trials} trials...")
        study = optuna.create_study(direction="maximize")
        # Pass clean X and y to objective
        # Add catch=(Exception,) to handle trial failures gracefully
        study.optimize(lambda trial: self._objective(trial, X, y), self.n_trials, catch=(Exception,))

        # --- Get All Trial Results --- # <<<--- UPDATED SECTION ---
        all_trials_data = []
        # Define score metric name based on task *after* task detection
        score_metric_name = "Accuracy" if self.task == 'classification' else "R2"

        try:
            # Filter out pruned/failed trials if necessary, or keep them to show failures
            all_trials = study.get_trials(deepcopy=False) # Get all trials

            for trial in all_trials:
                # Handle failed/pruned trials gracefully
                score = trial.value if trial.value is not None and np.isfinite(trial.value) else 'Failed/Pruned'
                formatted_score = f"{score:.4f}" if isinstance(score, (int, float)) else score

                # Safely get params, ensure it's a dict
                trial_params = trial.params if trial.params is not None else {}

                trial_info = {
                    "Trial": trial.number,
                    "Model": trial_params.get('model_type', 'N/A'),
                    f"Validation_{score_metric_name}": formatted_score, # Use formatted score
                    # Format float params nicely, handle non-dict params gracefully
                    "Params": {k: (f"{v:.4f}" if isinstance(v, float) else v)
                               for k, v in trial_params.items() if k != 'model_type'},
                    "State": trial.state.name # COMPLETE, FAIL, PRUNED
                }
                all_trials_data.append(trial_info)

            # Convert to DataFrame for easier handling later
            trials_df = pd.DataFrame(all_trials_data)
            # Sort by score (handle 'Failed/Pruned' values)
            if not trials_df.empty: # Check if dataframe is not empty
                try:
                     # Convert score column to numeric, coercing errors
                     score_col_name = f'Validation_{score_metric_name}'
                     trials_df[f'{score_col_name}_numeric'] = pd.to_numeric(trials_df[score_col_name], errors='coerce')
                     # Sort descending, putting NaNs (failures) last
                     trials_df = trials_df.sort_values(f'{score_col_name}_numeric', ascending=False, na_position='last').drop(columns=[f'{score_col_name}_numeric'])
                except Exception as sort_e:
                     print(f"Warning: Could not sort trial results by score: {sort_e}")
            else:
                 print("Warning: No trial data collected.")


        except Exception as e:
            print(f"Error retrieving Optuna trial data: {e}")
            trials_df = pd.DataFrame() # Return empty dataframe on error
        # <<<--- END UPDATED SECTION ---


        # Handle case where no trials completed successfully
        # Check if study has trials and if the best_trial exists and score is valid
        if not study.trials or study.best_trial is None or study.best_value == -np.inf or np.isnan(study.best_value):
             print("❌ HPO failed: No successful trials completed or best score is invalid.")
             raise RuntimeError("HPO failed to find a valid model configuration for this data.")
        else:
            self.best_params = study.best_params
            self.best_score = study.best_value

        score_display = f"{self.best_score:.4f}" if isinstance(self.best_score, (int, float)) and np.isfinite(self.best_score) else "N/A (HPO Failed)"
        print(f"HPO Finished. Best Score ({score_metric_name}): {score_display}")
        print(f"Best Params: {self.best_params}")

        print("Training final model on all data...")
        self.best_model = self._get_model_from_params(self.best_params)

        if self.best_model is None:
             print("❌ Cannot train final model because best parameters are invalid or model creation failed.")
             raise RuntimeError("Model creation failed after HPO.")

        final_pipeline = Pipeline([
            ('preprocessor', self._define_preprocessor(X)), # Use the defined preprocessor again for the final pipeline
            ('model', self.best_model)
        ])

        # Fit final pipeline on the clean data
        final_pipeline.fit(X, y)

        # --- Generate data for plots ---
        plot_data = self._generate_plot_data(final_pipeline, X, y)
        # --- END Generate Plot Data ---

        # Get feature names after preprocessing (for importance plot)
        try:
             # Use the fitted pipeline to get names
             fitted_preprocessor = final_pipeline.named_steps['preprocessor']
             self.feature_names_out = list(fitted_preprocessor.get_feature_names_out())
             # Add feature names to plot_data ONLY if needed by _generate_plot_data (it currently recalculates)
             # plot_data['feature_names_out'] = self.feature_names_out
             print(f"Generated {len(self.feature_names_out)} feature names after preprocessing.")
        except Exception as e:
            print(f"Could not get feature names from preprocessor: {e}")
            self.feature_names_out = feature_list # Fallback
            # plot_data['feature_names_out'] = feature_list # Use original if failed

        self.artifacts = {
            "model_pipeline.pkl": final_pipeline,
            "feature_list.pkl": feature_list # Save original feature list for prediction API
        }

        self.report = {
            "status": "success", # Ensure status is success if we reach here
            "best_model_name": self.best_params.get('model_type', 'N/A'),
            "task": self.task,
            "validation_score": self.best_score if isinstance(self.best_score, (int, float)) and np.isfinite(self.best_score) else "N/A",
            "best_params": self.best_params,
            "preprocessing_used": self.preprocessing_params,
            "final_data_shape": data_clean.shape, # Shape used for training
            "original_feature_list": feature_list, # For prediction UI
            "all_trials_results": trials_df.to_dict('records') if not trials_df.empty else [], # <<<--- ADDED/UPDATED THIS LINE
            "plot_data": plot_data # Add plot data to report
        }

        print("--- AutoML Pipeline Finished ---")
        return self.artifacts, self.report


    def _detect_task(self, y: pd.Series):
        """More robust task detection."""
        num_unique = y.nunique()
        total_count = len(y)
        dtype = y.dtype

        print(f"Target unique values: {num_unique}, total count: {total_count}, dtype: {dtype}")

        # If clearly non-numeric, it's classification
        if pd.api.types.is_categorical_dtype(dtype) or pd.api.types.is_string_dtype(dtype) or pd.api.types.is_object_dtype(dtype):
            return 'classification'

        # If numeric (int or float)
        if pd.api.types.is_numeric_dtype(dtype):
            # If it's float OR if it's int but has MANY unique values relative to size -> regression
            # Increased thresholds: >40% unique or >150 unique values likely regression
            if pd.api.types.is_float_dtype(dtype) or (pd.api.types.is_integer_dtype(dtype) and (num_unique / total_count > 0.4 or num_unique > 150)):
                 print("Treating as regression due to float type or high integer cardinality.")
                 return 'regression'
            else:
                 # Otherwise (int with fewer unique values) -> classification
                 print("Treating as classification due to low integer cardinality.")
                 return 'classification'
        else:
             # Fallback for other types (boolean, datetime etc.) -> treat as classification for now
             print("Treating as classification due to fallback (boolean/datetime/other).")
             return 'classification'


    def _define_preprocessor(self, X: pd.DataFrame):
        """
        Defines the ColumnTransformer pipeline based on user's choices. Does NOT fit it.
        """
        num_imputer_strategy = self.preprocessing_params.get('numeric_imputer', 'median')
        cat_imputer_strategy = self.preprocessing_params.get('categorical_imputer', 'most_frequent')
        scaler_choice = self.preprocessing_params.get('scaler', 'StandardScaler')

        print(f"Defining preprocessor with: {num_imputer_strategy}, {cat_imputer_strategy}, {scaler_choice}")

        if scaler_choice == 'MinMaxScaler':
            scaler = MinMaxScaler()
        elif scaler_choice == 'None':
            scaler = 'passthrough'
        else:
            scaler = StandardScaler()

        numeric_features = X.select_dtypes(include=np.number).columns
        categorical_features = X.select_dtypes(exclude=np.number).columns

        print(f"Numeric features for preprocessor: {list(numeric_features)}")
        print(f"Categorical features for preprocessor: {list(categorical_features)}")

        # Handle case where there are no features of a certain type
        transformers_list = []

        if len(numeric_features) > 0:
            numeric_transformer = Pipeline(steps=[
                ('imputer', SimpleImputer(strategy=num_imputer_strategy)),
                ('scaler', scaler)
            ])
            transformers_list.append(('num', numeric_transformer, numeric_features))

        if len(categorical_features) > 0:
            # Adjust strategy for constant imputer
            cat_impute_fill = 'missing' if cat_imputer_strategy == 'constant' else None
            categorical_transformer = Pipeline(steps=[
                ('imputer', SimpleImputer(strategy=cat_imputer_strategy, fill_value=cat_impute_fill)),
                ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)) # Use sparse_output=False
            ])
            transformers_list.append(('cat', categorical_transformer, categorical_features))

        if not transformers_list:
             raise ValueError("No numeric or categorical features found to preprocess.")


        preprocessor = ColumnTransformer(
            transformers=transformers_list,
            remainder='passthrough', # Keep any columns not explicitly handled
            verbose_feature_names_out=False # Keep feature names simpler
        )
        preprocessor.set_output(transform="pandas") # Ensure output is pandas DF
        return preprocessor

    def _get_model_from_params(self, params):
        model_type = params.get('model_type') # Use .get for safety

        if model_type is None:
             print("Warning: model_type missing in best_params. Cannot create model.")
             return None

        if self.task == 'classification':
            if model_type == 'RandomForest':
                return RandomForestClassifier(
                    n_estimators=params.get('n_estimators', 100),
                    max_depth=params.get('max_depth'), # None is default if not found
                    random_state=42,
                    n_jobs=-1
                )
            elif model_type == 'LGBM':
                return lgb.LGBMClassifier(
                    n_estimators=params.get('n_estimators', 100),
                    learning_rate=params.get('learning_rate', 0.1),
                    num_leaves=params.get('num_leaves', 31),
                    random_state=42, verbose=-1, n_jobs=-1
                )
            elif model_type == 'XGBoost':
                 # Use stored y_nunique if available
                 is_multiclass = self.y_nunique > 2
                 objective = 'multi:softprob' if is_multiclass else 'binary:logistic'
                 eval_metric = 'mlogloss' if is_multiclass else 'logloss'
                 return xgb.XGBClassifier(
                     n_estimators=params.get('n_estimators', 100),
                     learning_rate=params.get('learning_rate', 0.1),
                     max_depth=params.get('max_depth', 6),
                     objective=objective,
                     eval_metric=eval_metric,
                     use_label_encoder=False, # Deprecated
                     random_state=42, n_jobs=-1
                 )
            elif model_type == 'LogisticRegression':
                 return LogisticRegression(
                     C=params.get('C', 1.0),
                     max_iter=1000,
                     random_state=42,
                     n_jobs=-1
                 )

        elif self.task == 'regression':
            if model_type == 'RandomForestRegressor':
                 return RandomForestRegressor(
                     n_estimators=params.get('n_estimators', 100),
                     max_depth=params.get('max_depth'),
                     random_state=42,
                     n_jobs=-1
                 )
            elif model_type == 'Ridge':
                 return Ridge(
                     alpha=params.get('alpha', 1.0),
                     random_state=42
                 )

        raise ValueError(f"Unknown model type '{model_type}' for task '{self.task}'")


    def _objective(self, trial, X, y):
        """Objective function for Optuna HPO. Uses cross-validation."""

        # --- Define model choices based on task ---
        if self.task == 'classification':
            valid_model_choices = [m for m in self.model_choices if m in self.ALL_CLASSIFICATION_MODELS]
            scoring = 'accuracy'
            if not valid_model_choices: # Fallback
                 print("Warning: User classification model choices invalid/empty. Falling back.")
                 valid_model_choices = [self.ALL_CLASSIFICATION_MODELS[0]]
        else: # regression
            valid_model_choices = [m for m in self.model_choices if m in self.ALL_REGRESSION_MODELS]
            scoring = 'r2'
            if not valid_model_choices: # Fallback
                print("Warning: User regression model choices invalid/empty. Falling back.")
                valid_model_choices = [self.ALL_REGRESSION_MODELS[0]]

        model_type = trial.suggest_categorical('model_type', valid_model_choices)

        # --- Define hyperparameters ---
        params = {'model_type': model_type}
        # Reduced ranges slightly for faster HPO during debugging/demo
        if model_type in ['RandomForest', 'RandomForestRegressor']:
            params['n_estimators'] = trial.suggest_int('n_estimators', 50, 200, step=50) # Faster steps
            params['max_depth'] = trial.suggest_int('max_depth', 3, 15) # Shallower max
        elif model_type == 'LGBM':
            params['n_estimators'] = trial.suggest_int('n_estimators', 50, 200, step=50)
            params['learning_rate'] = trial.suggest_float('learning_rate', 0.01, 0.2)
            params['num_leaves'] = trial.suggest_int('num_leaves', 10, 40)
        elif model_type == 'XGBoost':
            params['n_estimators'] = trial.suggest_int('n_estimators', 50, 200, step=50)
            params['learning_rate'] = trial.suggest_float('learning_rate', 0.01, 0.2)
            params['max_depth'] = trial.suggest_int('max_depth', 2, 7) # Shallower max
        elif model_type == 'LogisticRegression':
            params['C'] = trial.suggest_float('C', 0.01, 10, log=True) # Use log scale for C
        elif model_type == 'Ridge':
            params['alpha'] = trial.suggest_float('alpha', 0.01, 10, log=True) # Use log scale for alpha

        # --- Create pipeline FOR THIS TRIAL ---
        model = self._get_model_from_params(params)
        if model is None:
             print(f"Trial {trial.number} failed: Could not instantiate model {model_type}")
             return -np.inf

        trial_preprocessor = self._define_preprocessor(X) # Re-define preprocessor *inside* objective
        trial_pipeline = Pipeline([
            ('preprocessor', trial_preprocessor),
            ('model', model)
        ])

        # --- Evaluate using cross-validation ---
        print(f"Running CV for Trial {trial.number} ({model_type})...")
        try:
            import warnings
            with warnings.catch_warnings():
                 # Filter the specific warning about least populated class
                 warnings.filterwarnings(
                      "ignore",
                      message="The least populated class in y has only.*less than n_splits=.*",
                      category=UserWarning
                 )
                 # Also filter potential OneHotEncoder future warnings if needed
                 warnings.filterwarnings(
                      "ignore",
                      message="`sparse` was renamed to `sparse_output`",
                      category=FutureWarning
                 )
                 # Use error_score=np.nan to handle folds that fail validation gracefully
                 scores = cross_val_score(trial_pipeline, X, y, n_jobs=1, cv=3, scoring=scoring, error_score=np.nan)

            # Check if any fold produced NaN before calculating mean
            if np.isnan(scores).any():
                print(f"Trial {trial.number} ({model_type}) resulted in NaN score during CV. Penalizing.")
                score = -np.inf # Penalize heavily if any fold failed
            else:
                score = np.mean(scores)
                print(f"Trial {trial.number} ({model_type}) Score: {score:.4f}")

        except Exception as e:
            # Catch broad Exception during CV
            print(f"Trial {trial.number} ({model_type}) failed during CV: {e}")
            # traceback.print_exc() # Uncomment for full traceback during debugging
            return -np.inf # Return negative infinity for failed trials

        # Ensure we don't return NaN from the objective function itself
        # If score became -np.inf above, return that, otherwise return the valid score
        return score if np.isfinite(score) else -np.inf


    def _generate_plot_data(self, final_pipeline, X, y):
        """Generates data needed for frontend plots after final model training."""
        plot_data = {}
        print("Generating data for plots...")

        try:
            stratify_option = None
            test_size = 0.25

            if self.task == 'classification':
                 min_class_count = y.value_counts().min()
                 n_splits = 3 # Match CV splits roughly
                 if min_class_count >= n_splits:
                      stratify_option = y
                      print("Using stratified train/test split for plot data.")
                 else:
                      print(f"Warning: Minimum class count ({min_class_count}) < n_splits={n_splits}. Using non-stratified split.")

            if int(len(y) * test_size) < 1:
                 print("Warning: Dataset too small for test_size. Adjusting.")
                 test_size = max(1 / len(y), 0.1)

            try:
                 X_train, X_test, y_train, y_test = train_test_split(
                     X, y, test_size=test_size, random_state=42, stratify=stratify_option
                 )
            except ValueError as e:
                 print(f"Stratified split failed: {e}. Falling back to non-stratified.")
                 X_train, X_test, y_train, y_test = train_test_split(
                     X, y, test_size=test_size, random_state=42
                 )

            print(f"Using test set shape for plot data: X={X_test.shape}, y={y_test.shape}")

            y_pred = final_pipeline.predict(X_test)

            if self.task == 'classification':
                unique_labels = sorted(list(y.unique()))
                cm = confusion_matrix(y_test, y_pred, labels=unique_labels)
                plot_data['confusion_matrix'] = cm.tolist()
                plot_data['class_labels'] = [str(lbl) for lbl in unique_labels]
                print("Generated confusion matrix data.")

            elif self.task == 'regression':
                plot_data['y_true'] = y_test.tolist()
                plot_data['y_pred'] = y_pred.tolist()
                print("Generated true vs predicted data for regression plot.")

            # --- Feature Importance ---
            try:
                model_step = final_pipeline.named_steps.get('model')
                importances = None
                feature_names = None # Initialize feature names

                # Get feature names *after* preprocessing using the fitted pipeline
                try:
                     fitted_preprocessor = final_pipeline.named_steps['preprocessor']
                     feature_names = list(fitted_preprocessor.get_feature_names_out())
                     print(f"Got {len(feature_names)} feature names from fitted preprocessor.")
                except Exception as fn_err:
                     print(f"Could not get feature names from final pipeline preprocessor: {fn_err}")
                     # Fallback to self.feature_names_out if calculated earlier
                     if self.feature_names_out:
                          feature_names = list(self.feature_names_out)
                          print("Falling back to feature names stored in self.")
                     else:
                          print("No feature names available for importance plot.")


                if feature_names: # Proceed only if we have feature names
                    if hasattr(model_step, 'feature_importances_'):
                        importances = model_step.feature_importances_
                    elif hasattr(model_step, 'coef_'):
                         coefs = model_step.coef_
                         if coefs.ndim > 1:
                              importances = np.mean(np.abs(coefs), axis=0)
                         else:
                              importances = np.abs(coefs)

                    if importances is not None:
                         print(f"Attempting to match {len(importances)} importances with {len(feature_names)} feature names.")
                         if len(importances) == len(feature_names):
                             importance_df = pd.DataFrame({'feature': feature_names, 'importance': importances})
                             importance_df['importance'] = importance_df['importance'].apply(lambda x: x.real if isinstance(x, complex) else x)
                             importance_df = importance_df.dropna(subset=['importance'])
                             importance_df = importance_df.sort_values('importance', ascending=False).head(15)
                             plot_data['feature_importance'] = importance_df.to_dict('records')
                             print("Generated feature importance data.")
                         else:
                              print(f"Mismatch: Importances ({len(importances)}) vs Feature names ({len(feature_names)}). Skipping.")
                    else:
                         print("Model type does not support feature importance extraction.")
                # else: # Already printed warning about no feature names

            except Exception as e:
                print(f"Could not extract feature importance: {e}")

        except Exception as e:
            print(f"Error generating plot data: {e}")
            return {} # Return empty dict on error

        return plot_data

# --- Wrapper Function for Orchestrator ---
def train_best_model(
    data: pd.DataFrame,
    target_column: str,
    models: List[str],
    preprocessing_params: Dict[str, str]
) -> Tuple[Dict, Dict]: # Return type hint
    """
    Main function called by the orchestrator. Includes try-except block.
    """
    trainer = AutoMLTrainer( # Instantiate trainer here
        n_trials=25, # Keep HPO trials reasonable
        model_choices=models,
        preprocessing_params=preprocessing_params
    )
    try:
        artifacts, report = trainer.fit(data, target_column)
        return artifacts, report
    except Exception as e:
         print(f"❌ AutoMLTrainer fit failed: {e}")
         # import traceback # Already imported
         traceback.print_exc() # Print full traceback when fit fails
         error_report = {
              "status": "error",
              "message": f"Training process failed: {e}",
              "task": getattr(trainer, 'task', 'unknown'), # Get task if detected
              "preprocessing_used": preprocessing_params,
         }
         return {}, error_report # Return empty artifacts and the error report

