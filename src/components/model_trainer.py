import os
import sys

import shap
import numpy as np
import pandas as pd

from dataclasses import dataclass

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score

from sklearn.linear_model import (
    LinearRegression,
    Ridge,
    Lasso
)

from sklearn.tree import DecisionTreeRegressor

from sklearn.ensemble import (
    RandomForestRegressor,
    VotingRegressor,
    StackingRegressor
)

from sklearn.svm import SVR

from sklearn.neighbors import KNeighborsRegressor

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object, evaluate_models


@dataclass
class ModelTrainerConfig:
    trained_model_file_path = os.path.join(
        "artifacts",
        "model.pkl"
    )

    shap_explainer_path = os.path.join(
        "artifacts",
        "shap_explainer.pkl"
    )


class ModelTrainer:

    def __init__(self):

        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(
        self,
        train_array,
        test_array
    ):

        try:

            logging.info(
                "Splitting training and testing input data"
            )

            X_train, y_train, X_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1]
            )

            # =========================
            # Base Models
            # =========================

            models = {

                "Linear Regression": LinearRegression(),

                "Ridge Regression": Ridge(),

                "Lasso Regression": Lasso(),

                "Decision Tree": DecisionTreeRegressor(random_state=42),

                "Random Forest": RandomForestRegressor(random_state=42),

                "Support Vector Machine": SVR(),

                "XGBoost": XGBRegressor(
                    objective="reg:squarederror",
                    random_state=42,
                    verbosity=0
                ),

                "LightGBM": LGBMRegressor(random_state=42, verbose=-1)
            }

            # =========================
            # Hyperparameters
            # =========================

            params = {

                "Linear Regression": {},

                "Ridge Regression": {
                    "alpha": [0.01, 0.1, 1, 10]
                },

                "Lasso Regression": {
                    "alpha": [0.001, 0.01, 0.1, 1]
                },

                "Decision Tree": {
                    "max_depth": [5, 10, 20],
                    "min_samples_split": [2, 5, 10]
                },

                "Random Forest": {
                    "n_estimators": [50, 100],
                    "max_depth": [10, 20]
                },

                "Support Vector Machine": {
                    "C": [0.1, 1, 10],
                    "kernel": ["linear", "rbf"]
                },

                "XGBoost": {
                    "learning_rate": [0.01, 0.1],
                    "n_estimators": [100, 200]
                },

                "LightGBM": {
                    "learning_rate": [0.01, 0.1],
                    "n_estimators": [100, 200]
                }
            }

            # =========================
            # Evaluate Models
            # =========================

            model_report = evaluate_models(
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                models=models,
                param=params
            )

            logging.info(f"Model Report: {model_report}")

            # =========================
            # Ensemble candidates
            # =========================

            voting_regressor = VotingRegressor(
                estimators=[
                    ("rf", RandomForestRegressor(random_state=42)),
                    ("xgb", XGBRegressor(
                        objective="reg:squarederror",
                        random_state=42,
                        verbosity=0
                    )),
                    ("lgbm", LGBMRegressor(random_state=42, verbose=-1))
                ]
            )

            stacking_regressor = StackingRegressor(
                estimators=[
                    ("rf", RandomForestRegressor(random_state=42)),
                    ("xgb", XGBRegressor(
                        objective="reg:squarederror",
                        random_state=42,
                        verbosity=0
                    )),
                    ("lgbm", LGBMRegressor(random_state=42, verbose=-1))
                ],
                final_estimator=LinearRegression()
            )

            # Score the ensembles with the same 3-fold CV used for the base
            # models, so every candidate is compared on training data only.
            for name, ensemble in [
                ("Voting Regressor", voting_regressor),
                ("Stacking Regressor", stacking_regressor),
            ]:
                cv_scores = cross_val_score(
                    ensemble, X_train, y_train, cv=3, scoring="r2"
                )
                model_report[name] = {
                    "cv_r2_score": float(cv_scores.mean()),
                    "best_params": {},
                }
                models[name] = ensemble

            logging.info(f"Full model report (CV): {model_report}")

            # =========================
            # Best Model Selection (by CV score, never by test score)
            # =========================

            best_model_name = max(
                model_report,
                key=lambda x: model_report[x]["cv_r2_score"]
            )
            best_cv_score = model_report[best_model_name]["cv_r2_score"]
            best_model = models[best_model_name]

            logging.info(f"Best Model Found: {best_model_name}")
            logging.info(f"Best Model CV R2 Score: {best_cv_score}")

            best_model.fit(X_train, y_train)

            # =========================
            # Honest test metrics (test set used once, after selection)
            # =========================

            predicted = best_model.predict(X_test)
            test_r2 = r2_score(y_test, predicted)
            test_rmse = float(mean_squared_error(y_test, predicted) ** 0.5)
            test_mae = float(mean_absolute_error(y_test, predicted))

            logging.info(f"Test R2 Score: {test_r2}")
            logging.info(f"Test RMSE: {test_rmse}")
            logging.info(f"Test MAE: {test_mae}")

            # =========================
            # Save Final Model
            # =========================

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            logging.info("Final model saved successfully")

            # =========================
            # SHAP Explainer
            # =========================

            logging.info(
                "Creating SHAP explainer"
            )

            explainer = shap.Explainer(
                best_model.predict,
                X_train[:200]
            )

            save_object(
                file_path=self.model_trainer_config.shap_explainer_path,
                obj=explainer
            )

            logging.info(
                "SHAP explainer saved successfully"
            )

            return {
                "best_model": best_model_name,
                "cv_r2": float(best_cv_score),
                "test_r2": float(test_r2),
                "test_rmse": test_rmse,
                "test_mae": test_mae,
                "model_report": model_report,
            }

        except Exception as e:

            raise CustomException(e, sys)