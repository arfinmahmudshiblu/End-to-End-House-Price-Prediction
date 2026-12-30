"""Single source of truth for the features used by training and the Flask form.

Training, preprocessing and prediction must all use exactly these 14 columns,
in this order, so the saved preprocessor always matches what the web form sends.
ID-like columns from the raw dataset (Order, PID) are deliberately excluded.
"""

NUMERIC_FEATURES = [
    "Overall Qual",
    "Overall Cond",
    "Total Bsmt SF",
    "1st Flr SF",
    "Gr Liv Area",
    "Garage Area",
]

CATEGORICAL_FEATURES = [
    "MS Zoning",
    "Neighborhood",
    "House Style",
    "Heating QC",
    "Central Air",
    "Kitchen Qual",
    "Garage Type",
    "Sale Condition",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

TARGET_COLUMN = "SalePrice"
