import pytest

from app import create_app

VALID_PROPERTY = {
    "city": "São Paulo",
    "area": "70",
    "rooms": "2",
    "bathroom": "1",
    "parking spaces": "1",
    "floor": "7",
    "animal": "acept",
    "furniture": "furnished",
}


@pytest.fixture()
def app():
    return create_app({"TESTING": True})


@pytest.fixture()
def client(app):
    return app.test_client()


def submit_valid_property(client):
    return client.post("/predict", data=VALID_PROPERTY)


def test_home_displays_rent_classification_form(client):
    response = client.get("/")

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "Classificar faixa de aluguel" in html
    for field_name in (
        "city",
        "area",
        "rooms",
        "bathroom",
        "parking spaces",
        "floor",
        "animal",
        "furniture",
    ):
        assert f'name="{field_name}"' in html


def test_form_submission_displays_real_model_prediction(client):
    response = submit_valid_property(client)

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "Faixa prevista" in html
    assert "Médio" in html


def test_form_submission_displays_estimated_rent(client):
    response = submit_valid_property(client)

    assert response.status_code == 200
    html = response.get_data(as_text=True)
    assert "Valor estimado do aluguel" in html
    assert "R$ 2.690,00" in html
    assert "mediana" in html.lower()


def test_result_uses_prediction_specific_colors(client):
    response = submit_valid_property(client)

    html = response.get_data(as_text=True)
    assert 'class="result medio"' in html

    css_response = client.get("/static/style.css")
    css = css_response.get_data(as_text=True)
    assert css_response.status_code == 200
    for class_name in ("barato", "medio", "caro"):
        assert f".result.{class_name}" in css


def test_out_of_range_area_returns_validation_error(client):
    response = client.post(
        "/predict",
        data={**VALID_PROPERTY, "area": "0"},
    )

    assert response.status_code == 400
    html = response.get_data(as_text=True)
    assert "Revise os dados informados" in html
    assert "A área deve estar entre 11 e 1000 m²" in html


def test_unknown_city_returns_validation_error(client):
    response = client.post(
        "/predict",
        data={**VALID_PROPERTY, "city": "Santos"},
    )

    assert response.status_code == 400
    assert "Selecione uma cidade válida" in response.get_data(as_text=True)
