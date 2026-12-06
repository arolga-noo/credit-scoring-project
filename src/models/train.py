import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, RocCurveDisplay
from scipy.stats import randint, uniform, loguniform
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from src.models.pipeline import create_pipeline
from sklearn.pipeline import Pipeline

def train_model():
    train_df = pd.read_csv('data/processed/train.csv')
    test_df = pd.read_csv('data/processed/test.csv')
    
    X_train = train_df.drop('default', axis=1)
    y_train = train_df['default']
    X_test = test_df.drop('default', axis=1)
    y_test = test_df['default']
    
    numeric_features = ['LIMIT_BAL', 'AGE', 'BILL_AMT1', 'BILL_AMT2', 'PAY_AMT1', 'PAY_AMT2', 'AVG_PAY_AMT', 'PAY_TO_BILL_RATIO']
    categorical_features = ['SEX', 'EDUCATION', 'MARRIAGE', 'PAY_0', 'PAY_2', 'PAY_3', 'AGE_BIN']

    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("Credit_Default_Prediction")

    base_pipeline = create_pipeline(numeric_features, categorical_features)
    preprocessor = base_pipeline.named_steps['preprocessor']

    models = {
        "LogisticRegression": {
            "model": LogisticRegression(max_iter=1000, random_state=42),
            "params": {
                'classifier__C': loguniform(1e-3, 1e2),
                'classifier__solver': ['liblinear', 'lbfgs']
            }
        },
        "RandomForest": {
            "model": RandomForestClassifier(random_state=42),
            "params": {
                'classifier__n_estimators': randint(50, 200),
                'classifier__max_depth': randint(3, 15)
            }
        },
        "GradientBoosting": {
            "model": GradientBoostingClassifier(random_state=42),
            "params": {
                'classifier__n_estimators': randint(50, 200),
                'classifier__max_depth': randint(3, 8),
                'classifier__learning_rate': uniform(0.01, 0.2)
            }
        }
    }

    best_overall_model = None
    best_overall_auc = 0

    for model_name, config in models.items():
        print(f"Запуск эксперимента: {model_name}")
        
        with mlflow.start_run(run_name=f"{model_name}_RandomSearch"):
            pipeline = Pipeline(steps=[
                ('preprocessor', preprocessor),
                ('classifier', config["model"])
            ])
            
            search = RandomizedSearchCV(
                pipeline, 
                param_distributions=config["params"], 
                n_iter=5, 
                cv=3, 
                scoring='roc_auc', 
                random_state=42, 
                n_jobs=-1
            )
            
            search.fit(X_train, y_train)
            best_model = search.best_estimator_

            y_pred_proba = best_model.predict_proba(X_test)[:, 1]
            y_pred = best_model.predict(X_test)
            
            metrics = {
                "roc_auc": roc_auc_score(y_test, y_pred_proba),
                "precision": precision_score(y_test, y_pred, zero_division=0),
                "recall": recall_score(y_test, y_pred, zero_division=0),
                "f1_score": f1_score(y_test, y_pred, zero_division=0)
            }

            mlflow.log_param("model_type", model_name)
            mlflow.log_params(search.best_params_)
            mlflow.log_metrics(metrics)
            
            mlflow.sklearn.log_model(
                best_model, 
                "model", 
                skops_trusted_types=["sklearn.tree._tree.Tree", "numpy.dtype"]
            )

            fig, ax = plt.subplots()
            RocCurveDisplay.from_estimator(best_model, X_test, y_test, ax=ax)
            plt.title(f"ROC Curve - {model_name}")
            plt.savefig(f"roc_curve_{model_name}.png")
            mlflow.log_artifact(f"roc_curve_{model_name}.png")
            plt.close()
            
            print(f"Метрики для {model_name}: {metrics}")

            if metrics["roc_auc"] > best_overall_auc:
                best_overall_auc = metrics["roc_auc"]
                best_overall_model = best_model

    print(f"\nЛучшая модель: ROC-AUC = {best_overall_auc:.4f}")
    os.makedirs("models", exist_ok=True)
    joblib.dump(best_overall_model, "models/model.pkl")

    with open("metrics.json", "w") as f:
        json.dump({"best_roc_auc": best_overall_auc}, f, indent=4)
        
    print("Обучение всех моделей завершено!")

if __name__ == "__main__":
    train_model()