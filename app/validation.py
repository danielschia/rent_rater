NUMERIC_FIELDS = {
    "area": ("A área", 11, 1000, "m²"),
    "rooms": ("A quantidade de quartos", 1, 13, ""),
    "bathroom": ("A quantidade de banheiros", 1, 10, ""),
    "parking spaces": ("A quantidade de vagas", 0, 12, ""),
    "floor": ("O andar", 0, 60, ""),
}


def parse_property_form(form, categorical_options):
    """Valida e converte os dados antes de entregá-los ao pipeline."""
    property_data = form.to_dict()
    errors = []

    for field, (label, minimum, maximum, unit) in NUMERIC_FIELDS.items():
        try:
            value = int(form.get(field, ""))
        except (TypeError, ValueError):
            errors.append(f"{label} deve ser um número inteiro.")
            continue

        if not minimum <= value <= maximum:
            suffix = f" {unit}" if unit else ""
            errors.append(
                f"{label} deve estar entre {minimum} e {maximum}{suffix}."
            )
        property_data[field] = value

    category_errors = {
        "city": "Selecione uma cidade válida.",
        "animal": "Selecione uma opção válida para animais.",
        "furniture": "Selecione uma opção válida para mobiliário.",
    }
    for field, allowed_values in categorical_options.items():
        if form.get(field) not in allowed_values:
            errors.append(category_errors[field])

    return property_data, errors
