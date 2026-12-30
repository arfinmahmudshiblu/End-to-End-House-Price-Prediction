"""Training pipeline entry point.

Run from the repository root:

    python -m src.pipeline.train_pipeline

It runs data ingestion, data transformation and model training in order and
prints the honest metrics (cross-validation R2 for model selection, then
test R2/RMSE/MAE measured once on the held-out test set).
"""

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.logger import logging


def run_training():
    logging.info("Training pipeline started")

    ingestion = DataIngestion()
    train_data, test_data = ingestion.initiate_data_ingestion()

    transformation = DataTransformation()
    train_arr, test_arr, _ = transformation.initiate_data_transformation(
        train_data, test_data
    )

    trainer = ModelTrainer()
    results = trainer.initiate_model_trainer(train_arr, test_arr)

    logging.info(f"Training pipeline finished: {results}")
    return results


if __name__ == "__main__":
    outcome = run_training()
    print(f"Best model : {outcome['best_model']}")
    print(f"CV R2      : {outcome['cv_r2']:.4f}")
    print(f"Test R2    : {outcome['test_r2']:.4f}")
    print(f"Test RMSE  : {outcome['test_rmse']:,.0f}")
    print(f"Test MAE   : {outcome['test_mae']:,.0f}")
