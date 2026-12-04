from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "model" / "modelo_aluguel.joblib"
DATA_PATH = BASE_DIR / "houses_to_rent.csv"
MINIMUM_ACCURACY = 0.65
MINIMUM_MACRO_F1 = 0.65


def build_holdout():
    """Reproduz a limpeza e a separação de teste utilizadas no notebook."""
    dataframe = pd.read_csv(DATA_PATH)
    dataframe["faixa"] = pd.qcut(
        dataframe["rent amount (R$)"],
        q=3,
        labels=["barato", "medio", "caro"],
    )
    dataframe = dataframe.drop(
        columns=[
            "rent amount (R$)",
            "total (R$)",
            "fire insurance (R$)",
            "hoa (R$)",
            "property tax (R$)",
        ]
    )
    dataframe["floor"] = dataframe["floor"].replace("-", 0).astype(int)
    dataframe = dataframe[
        (dataframe["area"] <= 1000) & (dataframe["floor"] <= 60)
    ].copy()

    features = dataframe.drop(columns=["faixa"])
    target = dataframe["faixa"]
    return train_test_split(
        features,
        target,
        test_size=0.20,
        stratify=target,
        random_state=42,
    )


@pytest.fixture(scope="module")
def model_metrics():
    artifact = joblib.load(MODEL_PATH)
    _, features_test, _, target_test = build_holdout()
    predictions = artifact["modelo"].predict(features_test)
    return {
        "accuracy": accuracy_score(target_test, predictions),
        "macro_f1": f1_score(target_test, predictions, average="macro"),
    }


def test_model_accuracy_meets_minimum_requirement(model_metrics):
    accuracy = model_metrics["accuracy"]
    assert accuracy >= MINIMUM_ACCURACY, (
        f"Acurácia {accuracy:.2%} abaixo do mínimo "
        f"de {MINIMUM_ACCURACY:.2%}."
    )


def test_model_macro_f1_meets_minimum_requirement(model_metrics):
    macro_f1 = model_metrics["macro_f1"]
    assert macro_f1 >= MINIMUM_MACRO_F1, (
        f"F1 macro {macro_f1:.2%} abaixo do mínimo "
        f"de {MINIMUM_MACRO_F1:.2%}."
    )
