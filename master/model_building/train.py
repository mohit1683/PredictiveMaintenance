# for data manipulation
import pandas as pd
# for building the preprocessing and modeling pipeline
from sklearn.compose import make_column_transformer
from sklearn.pipeline import make_pipeline
import xgboost as xgb
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report
from sklearn.preprocessing import OneHotEncoder, StandardScaler
# for model serialization and experiment tracking
import joblib
import mlflow
# Set the tracking URL for MLflow
mlflow.set_tracking_uri("http://localhost:5000")

# Set the name for the experiment
mlflow.set_experiment("predcitive_analysis")

# Xtrain/Xtest/ytrain/ytest are downloaded from the previous job's artifact
Xtrain = pd.read_csv("PredictiveMaintenance/master/data/Xtrain.csv")
Xtest  = pd.read_csv("PredictiveMaintenance/master/data/Xtest.csv")
ytrain = pd.read_csv("PredictiveMaintenance/master/data/ytrain.csv").squeeze()
ytest  = pd.read_csv("PredictiveMaintenance/master/data/ytest.csv").squeeze()

#Define the param_grid_xg as per the best parameters we got during tunning XGBoost classifier
param_grid_xg = {
    'n_estimators': [100],
    'learning_rate': [0.01],
    'max_depth': [3],
    'subsample': [0.8],
    'colsample_bytree': [0.8],
}


with mlflow.start_run(run_name="Tuned_XGBoost"):
    print("\n--- Starting Hyperparameter Tuning for XGBoost ---")

    # Initialize the GridSearchCV with the defined param_grid_xg
    xg_grid = GridSearchCV(
        estimator=XGBClassifier(random_state=1, eval_metric='logloss'),
        param_grid=param_grid_xg,
        scoring='f1',
        cv=5,
        n_jobs=-1,
        verbose=1
    )
    xg_grid.fit(X_train, y_train)

    # Retrieve best estimator and parameters
    best_xg_model = xg_grid.best_estimator_
    best_params_xg = xg_grid.best_params_
    print(f"Best Parameters for XGBoost: {best_params_xg}")

    # Evaluate Tuned XGBoost model
    xg_tuned_train_perf = model_performance_classification_sklearn(best_xg_model, X_train, y_train)
    xg_tuned_test_perf = model_performance_classification_sklearn(best_xg_model, X_test, y_test)

    print("\n--- Tuned XGBoost Training Performance ---")
    display(xg_tuned_train_perf)
    print("\n--- Tuned XGBoost Testing Performance ---")
    display(xg_tuned_test_perf)

    # Log validation performance metrics to MLflow
    mlflow.log_metric("train_accuracy", xg_tuned_train_perf["Accuracy"].values[0])
    mlflow.log_metric("train_recall", xg_tuned_train_perf["Recall"].values[0])
    mlflow.log_metric("train_precision", xg_tuned_train_perf["Precision"].values[0])
    mlflow.log_metric("train_f1", xg_tuned_train_perf["F1"].values[0])

    mlflow.log_metric("test_accuracy", xg_tuned_test_perf["Accuracy"].values[0])
    mlflow.log_metric("test_recall", xg_tuned_test_perf["Recall"].values[0])
    mlflow.log_metric("test_precision", xg_tuned_test_perf["Precision"].values[0])
    mlflow.log_metric("test_f1", xg_tuned_test_perf["F1"].values[0])

    # Infer schema signature using training features and predictions
    signature = infer_signature(X_train, best_xg_model.predict(X_train))

    # Register the best model under the current MLflow run
    mlflow.xgboost.log_model(
        xgb_model=best_xg_model,
        artifact_path="xgboost-model",
        signature=signature,
        input_example=X_train.head(1)
    )
     # Save the model next to app.py so the Streamlit app can load it directly,
    # and log it as an MLflow artifact for traceability
    model_path = "PredictiveMaintenance/master/deployment/best_engine_prediction_model_v1.joblib"
    joblib.dump(best_xg_model, model_path)
    mlflow.log_artifact(model_path, artifact_path="model")
    print(f"Model saved to {model_path}")

    print("\n--- XGBoost Training and MLflow Logging Completed Successfully ---")
