import os

from flask import Flask, request, render_template

from src.pipeline.predict_pipeline import PredictPipeline, CustomData

application = Flask(__name__)
app = application

NUMERIC_FIELDS = [
    "Overall Qual",
    "Overall Cond",
    "Total Bsmt SF",
    "1st Flr SF",
    "Gr Liv Area",
    "Garage Area",
]

CATEGORICAL_FIELDS = [
    "MS Zoning",
    "Neighborhood",
    "House Style",
    "Heating QC",
    "Central Air",
    "Kitchen Qual",
    "Garage Type",
    "Sale Condition",
]


def parse_form(form):
    """Validate the submitted form. Returns (values, error_message)."""
    values = {}

    for field in NUMERIC_FIELDS:
        raw = (form.get(field) or "").strip()
        if not raw:
            return None, f"Please fill in '{field}'."
        try:
            number = float(raw)
        except ValueError:
            return None, f"'{field}' must be a number."
        if number < 0:
            return None, f"'{field}' cannot be negative."
        values[field] = number

    for field in CATEGORICAL_FIELDS:
        raw = (form.get(field) or "").strip()
        if not raw:
            return None, f"Please select '{field}'."
        values[field] = raw

    return values, None


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():

    if request.method == 'GET':
        return render_template('home.html')

    values, error = parse_form(request.form)
    if error:
        return render_template('home.html', results=error), 400

    data = CustomData(
        overall_qual=int(values["Overall Qual"]),
        overall_cond=int(values["Overall Cond"]),
        total_bsmt_sf=values["Total Bsmt SF"],
        first_flr_sf=values["1st Flr SF"],
        gr_liv_area=values["Gr Liv Area"],
        garage_area=values["Garage Area"],
        ms_zoning=values["MS Zoning"],
        neighborhood=values["Neighborhood"],
        house_style=values["House Style"],
        heating_qc=values["Heating QC"],
        central_air=values["Central Air"],
        kitchen_qual=values["Kitchen Qual"],
        garage_type=values["Garage Type"],
        sale_condition=values["Sale Condition"],
    )

    pred_df = data.get_data_as_dataframe()

    predict_pipeline = PredictPipeline()
    results = predict_pipeline.predict(pred_df)

    return render_template(
        "home.html",
        results=round(float(results[0]), 2)
    )


if __name__ == "__main__":
    # Debug stays off unless explicitly enabled for local development.
    debug = os.environ.get("FLASK_DEBUG", "").lower() in ("1", "true", "yes")
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=debug)
