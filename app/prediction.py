import pandas as pd


def predict_rent_range(artifact, property_data):
    """Executa a predição usando os mesmos nomes e ordem de colunas do treino."""
    model = artifact["modelo"]
    input_frame = pd.DataFrame(
        [property_data],
        columns=model.feature_names_in_,
    )
    return str(model.predict(input_frame)[0])
