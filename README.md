# End-to-End House Price Prediction

Predicting house sale prices in Ames, Iowa, with a modular machine-learning
pipeline and a Flask web app, deployed live on Render with Docker. Training,
preprocessing and prediction all use the same 14 input features (see
`src/features.py`), so the web form and the saved model always agree.

**Live demo:** https://end-to-end-house-price-prediction-2ax9.onrender.com
(prediction form:
https://end-to-end-house-price-prediction-2ax9.onrender.com/predictdata)

Note: this runs on Render's free tier, so the app sleeps after inactivity
and the first load can take about 50 seconds.

**Tech stack:** Python · scikit-learn · XGBoost · SHAP · Flask · Docker · Render

## Objective

- Predict `SalePrice` for houses in Ames, Iowa from property features.
- Compare regression models honestly: select the best model by cross-validation
  on the training data, then measure the held-out test set once.
- Serve predictions through a simple Flask form, deployed live on Render
  with Docker (see Deployment).

## Dataset

- Ames Housing dataset: 2,930 houses, 80+ columns in the raw file
  (`notebook/data/ames_housing.csv`).
- Target: `SalePrice` (regression).
- Features used by the model and the web form (14): Overall Qual, Overall
  Cond, Total Bsmt SF, 1st Flr SF, Gr Liv Area, Garage Area, MS Zoning,
  Neighborhood, House Style, Heating QC, Central Air, Kitchen Qual,
  Garage Type, Sale Condition. ID columns (Order, PID) are excluded.
- Split: 80% train / 20% test, `random_state=42`.

## Workflow

1. Data ingestion (`src/components/data_ingestion.py`) loads the dataset and
   saves train/test splits to `artifacts/`.
2. Data transformation (`src/components/data_transformation.py`) builds a
   `ColumnTransformer`: median imputation + scaling for numeric features,
   most-frequent imputation + one-hot encoding for categorical features.
   It is fitted on the training data only.
3. Model training (`src/components/model_trainer.py`) tunes 8 regressors with
   `GridSearchCV` (3-fold) and also scores Voting and Stacking ensembles with
   the same cross-validation. The best model by CV R2 is saved to
   `artifacts/model.pkl`, with a SHAP explainer in
   `artifacts/shap_explainer.pkl`.
4. Prediction (`src/pipeline/predict_pipeline.py`) loads the preprocessor and
   model and predicts from the 14 form features.
5. The Flask app (`app.py`) validates the form input and shows the predicted
   price. Debug mode is off unless `FLASK_DEBUG=1` is set locally.

## Results

Retrained and verified locally on 2026-12-30 with the 14-feature pipeline.
Model selection by 3-fold CV R2 on the training set; test metrics measured
once on the held-out 20% test set.

| Model | CV R2 | Test R2 |
|---|---|---|
| Linear Regression | 0.833 | 0.857 |
| Ridge Regression | 0.833 | 0.858 |
| Lasso Regression | 0.833 | 0.857 |
| Decision Tree | 0.813 | 0.782 |
| Random Forest | 0.869 | 0.900 |
| Support Vector Machine | 0.507 | 0.583 |
| **XGBoost (selected)** | **0.885** | **0.918** |
| LightGBM | 0.867 | 0.899 |
| Voting Regressor | 0.882 | - |
| Stacking Regressor | 0.881 | - |

Selected model: **XGBoost** - CV R2 0.885, test R2 0.918,
test RMSE about $25,604, test MAE about $16,874.

Example check: a 1,500 sq ft house (Overall Qual 7, NAmes, 1Story) predicted
about $175,757 through the Flask form.

## Deployment

The Flask app is **deployed live on Render** as a free Docker Web Service:

- Live app: https://end-to-end-house-price-prediction-2ax9.onrender.com
- Prediction form:
  https://end-to-end-house-price-prediction-2ax9.onrender.com/predictdata

The `Dockerfile` in this repository builds the image (Python, pinned
requirements, committed `artifacts/*.pkl`) and serves the app with gunicorn.
Because it is on Render's free tier, the instance sleeps after inactivity,
so the first request can take about 50 seconds to wake up.

You can also run it locally: after training (see How to run below), start it
with `python app.py` and open http://127.0.0.1:5000/predictdata.

## Tools and Technologies

- Python, Pandas, NumPy, scikit-learn, XGBoost, LightGBM, SHAP
- Flask (web app), Matplotlib and Seaborn (notebook EDA)
- Exact versions are pinned in `requirements.txt`.

## Acknowledgments

Independent study project on machine learning and model deployment. Thanks to
the data science community for the Ames Housing dataset and to the Flask
developers for the web framework.

## References

- De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an
  End of Semester Regression Project. *Journal of Statistics Education*, 19(3).
- Ames Housing dataset on Kaggle:
  https://www.kaggle.com/datasets/prevek18/ames-housing-dataset
- scikit-learn documentation: https://scikit-learn.org/stable/
- XGBoost documentation: https://xgboost.readthedocs.io/
- Flask documentation: https://flask.palletsprojects.com/

## How to run?

```bash
git clone https://github.com/arfinmahmudshiblu/End-to-End-House-Price-Prediction.git
```


```bash
conda create -n webapp python=3.12 -y
```

```bash
conda activate webapp
```

```bash
pip install -r requirements.txt
```

```bash
python -m src.components.data_ingestion
```

## Project Structure

```text
House Price Prediction/
│
├── artifacts/
│   ├── model.pkl
│   ├── preprocessor.pkl
│   ├── shap_explainer.pkl
│   ├── train.csv
│   └── test.csv
│
├── notebook/
│   ├── data
│   │    └── ames_housing.csv
│   └── House_Price_Prediction.ipynb
│
├── src/
│   ├── __init__.py
│   │
│   ├── components/
│   │   ├── __init__.py
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│   │
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── predict_pipeline.py
│   │   └── train_pipeline.py
│   │
│   ├── logger.py
│   ├── exception.py
│   └── utils.py
│
├── templates/
│   ├── index.html
│   └── home.html
│
├── logs/
│   └── logging.log
│
├── app.py
├── requirements.txt
├── setup.py
├── README.md
├── .gitignore
└── LICENSE
