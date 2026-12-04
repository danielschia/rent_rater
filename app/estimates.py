import pandas as pd

CLASS_NAMES = ("barato", "medio", "caro")


def load_rent_estimates(dataset_path):
    """Calcula a mediana histórica do aluguel em cada faixa do dataset."""
    dataframe = pd.read_csv(
        dataset_path,
        usecols=["area", "floor", "rent amount (R$)"],
    )
    dataframe["faixa"] = pd.qcut(
        dataframe["rent amount (R$)"],
        q=3,
        labels=CLASS_NAMES,
    )
    dataframe["floor"] = dataframe["floor"].replace("-", 0).astype(int)
    dataframe = dataframe[
        (dataframe["area"] <= 1000) & (dataframe["floor"] <= 60)
    ]

    medians = dataframe.groupby("faixa", observed=False)[
        "rent amount (R$)"
    ].median()
    return {class_name: float(medians[class_name]) for class_name in CLASS_NAMES}


def format_brl(value):
    """Formata um número como moeda brasileira."""
    formatted = f"{value:,.2f}"
    formatted = formatted.replace(",", "_").replace(".", ",").replace("_", ".")
    return f"R$ {formatted}"
