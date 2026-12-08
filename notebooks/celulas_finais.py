# Células de código para colar no Colab, na ordem.
# As células markdown correspondentes estão em celulas_finais.md.

# --- célula 2 ---
import joblib
import json
import sklearn
from pathlib import Path

from IPython.display import display
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import GridSearchCV

kfold_busca = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

grades = {
    "KNN": {
        "modelo__n_neighbors": [3, 5, 7],
        "modelo__weights": ["uniform", "distance"],
    },
    "CART": {
        "modelo__max_depth": [None, 5, 10],
        "modelo__min_samples_split": [2, 5],
    },
    "NB": {
        "modelo__var_smoothing": [1e-9, 1e-8, 1e-7],
    },
    "SVM": {
        "modelo__C": [1, 10, 100],
        "modelo__gamma": [0.001, 0.01, 0.1],
    },
}

buscas = {}

for nome, algoritmo in algoritmos:
    pipeline = Pipeline([
        ("prep", monta_preprocessador(StandardScaler())),
        ("modelo", algoritmo),
    ])
    busca = GridSearchCV(
        estimator=pipeline,
        param_grid=grades[nome],
        scoring="accuracy",
        cv=kfold_busca,
        n_jobs=-1,
        error_score="raise",
        refit=True,
    )
    busca.fit(X_train, y_train)
    buscas[nome] = busca
    print(
        f"{nome}: melhor CV = {busca.best_score_:.4f} | "
        f"parâmetros = {busca.best_params_}"
    )

melhor_nome = max(buscas, key=lambda nome: buscas[nome].best_score_)
melhor_modelo = buscas[melhor_nome].best_estimator_
print(f"\nMelhor algoritmo por validação cruzada: {melhor_nome}")

# --- célula 4 ---
classes = ["barato", "medio", "caro"]
resultados_finais = []
relatorios = {}

for nome, busca in buscas.items():
    y_pred = busca.best_estimator_.predict(X_test)
    acuracia = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average="macro")
    relatorio = classification_report(
        y_test,
        y_pred,
        labels=classes,
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )
    relatorios[nome] = relatorio
    resultados_finais.append({
        "algoritmo": nome,
        "melhor_cv": float(busca.best_score_),
        "acuracia_teste": float(acuracia),
        "f1_macro_teste": float(f1_macro),
        "parametros": {chave: str(valor) for chave, valor in busca.best_params_.items()},
    })

resultados_df = pd.DataFrame(resultados_finais)
resultados_df = resultados_df.sort_values("melhor_cv", ascending=False).reset_index(drop=True)
display(resultados_df)

y_pred_melhor = melhor_modelo.predict(X_test)
acuracia_melhor = accuracy_score(y_test, y_pred_melhor)
f1_macro_melhor = f1_score(y_test, y_pred_melhor, average="macro")

print(f"\nMelhor modelo: {melhor_nome}")
print(f"Acurácia no holdout: {acuracia_melhor:.4f}")
print(f"F1 macro no holdout: {f1_macro_melhor:.4f}\n")
print(
    classification_report(
        y_test,
        y_pred_melhor,
        labels=classes,
        target_names=classes,
        digits=4,
        zero_division=0,
    )
)

matriz = confusion_matrix(y_test, y_pred_melhor, labels=classes)
matriz_df = pd.DataFrame(matriz, index=classes, columns=classes)
print("Matriz de confusão (linhas = reais, colunas = previstas):")
display(matriz_df)

relatorio_melhor = relatorios[melhor_nome]
f1_por_classe = {
    classe: float(relatorio_melhor[classe]["f1-score"])
    for classe in classes
}
pior_classe = min(f1_por_classe, key=f1_por_classe.get)
pior_f1 = f1_por_classe[pior_classe]

MODELO_PATH = Path("modelo_aluguel.joblib")
RESUMO_PATH = Path("metricas_resumo.json")

resumo = {
    "melhor_algoritmo_cv": melhor_nome,
    "melhor_score_cv": float(buscas[melhor_nome].best_score_),
    "melhores_parametros": {
        chave: str(valor)
        for chave, valor in buscas[melhor_nome].best_params_.items()
    },
    "acuracia_holdout": float(acuracia_melhor),
    "f1_macro_holdout": float(f1_macro_melhor),
    "pior_classe": pior_classe,
    "pior_f1": float(pior_f1),
    "tabela_resultados": resultados_df.to_dict(orient="records"),
    "matriz_confusao": matriz.tolist(),
    "classes": classes,
    "limites": [float(valor) for valor in limites],
    "amostras_treino": int(len(X_train)),
    "amostras_teste": int(len(X_test)),
    "url_dataset": URL,
    "seed": SEED,
    "versao_sklearn": sklearn.__version__,
    "modelo_path": str(MODELO_PATH.resolve()),
}
RESUMO_PATH.write_text(
    json.dumps(resumo, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
print(f"Resumo salvo em: {RESUMO_PATH.resolve()}")

# --- célula 6 ---
metadados = {
    "algoritmo": melhor_nome,
    "parametros": resumo["melhores_parametros"],
    "classes": list(melhor_modelo.classes_),
    "colunas_entrada": list(melhor_modelo.feature_names_in_),
    "limites_faixas": resumo["limites"],
    "metricas_holdout": {
        "acuracia": resumo["acuracia_holdout"],
        "f1_macro": resumo["f1_macro_holdout"],
    },
    "amostras_treino": resumo["amostras_treino"],
    "amostras_teste": resumo["amostras_teste"],
    "url_dataset": resumo["url_dataset"],
    "seed": resumo["seed"],
    "versao_sklearn": resumo["versao_sklearn"],
}

artefato = {
    "modelo": melhor_modelo,
    "limites": limites,
    "metadados": metadados,
}

joblib.dump(artefato, MODELO_PATH, compress=3)
print(f"Modelo exportado em: {MODELO_PATH.resolve()}")
print(f"Tamanho: {MODELO_PATH.stat().st_size:,} bytes")
print(f"Scikit-Learn: {resumo['versao_sklearn']}")

try:
    from google.colab import files
    files.download(str(MODELO_PATH))
except ImportError:
    print("Ambiente local detectado: download automático do Colab não foi executado.")
