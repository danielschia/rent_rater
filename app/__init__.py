from pathlib import Path

import joblib
from flask import Flask, render_template, request

from app.estimates import format_brl, load_rent_estimates
from app.prediction import predict_rent_range
from app.validation import parse_property_form


def create_app(test_config=None):
    """Cria a aplicação e carrega o pipeline treinado uma única vez."""
    app = Flask(__name__)
    app.config.from_mapping(
        MODEL_PATH=Path(app.root_path).parent / "model" / "modelo_aluguel.joblib",
        DATASET_PATH=Path(app.root_path).parent / "houses_to_rent.csv",
    )
    if test_config:
        app.config.update(test_config)

    artifact = joblib.load(app.config["MODEL_PATH"])
    model = artifact["modelo"]
    categorical_encoder = model.named_steps["prep"].named_transformers_["cat"]
    cities, animals, furniture = categorical_encoder.categories_

    app.extensions["rent_artifact"] = artifact
    app.config.update(
        CITY_OPTIONS=cities.tolist(),
        ANIMAL_OPTIONS=animals.tolist(),
        FURNITURE_OPTIONS=furniture.tolist(),
        RENT_ESTIMATES=load_rent_estimates(app.config["DATASET_PATH"]),
    )

    @app.get("/")
    def home():
        return render_template("index.html")

    @app.post("/predict")
    def predict():
        property_data, errors = parse_property_form(
            request.form,
            categorical_options={
                "city": app.config["CITY_OPTIONS"],
                "animal": app.config["ANIMAL_OPTIONS"],
                "furniture": app.config["FURNITURE_OPTIONS"],
            },
        )
        if errors:
            return render_template("index.html", errors=errors), 400

        prediction = predict_rent_range(
            app.extensions["rent_artifact"],
            property_data,
        )
        labels = {"barato": "Barato", "medio": "Médio", "caro": "Caro"}
        estimated_rent = format_brl(app.config["RENT_ESTIMATES"][prediction])
        return render_template(
            "index.html",
            prediction=prediction,
            prediction_label=labels[prediction],
            estimated_rent=estimated_rent,
        )

    return app
