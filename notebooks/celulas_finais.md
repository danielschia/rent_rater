# Células finais para colar no Colab

## Célula 1 — markdown

## 10. Otimização de hiperparâmetros

O melhor algoritmo da etapa anterior é o SVM com padronização. Ainda assim, todos
os quatro algoritmos recebem uma busca pequena de hiperparâmetros com
`GridSearchCV`, sempre dentro de um `Pipeline`. A seleção usa apenas validação
cruzada sobre `X_train`; o conjunto de teste continua reservado para a avaliação
final. Isso evita escolher o modelo usando justamente os dados que mediriam sua
capacidade de generalização.

## Célula 2 — código

```python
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
```

## Célula 3 — markdown

## 11. Avaliação final no holdout

O melhor pipeline é escolhido pela maior acurácia média de validação cruzada.
Em seguida, todos os modelos otimizados são avaliados uma única vez em `X_test`.
Além da acurácia, usamos F1 macro para verificar o equilíbrio entre as três
classes e `classification_report` para identificar qual faixa é mais difícil.

## Célula 4 — código

```python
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
```

## Célula 5 — markdown

## 12. Exportação do modelo

O artefato reúne o pipeline ajustado e os limites usados para criar as faixas.
Também guardamos métricas, classes, colunas de entrada, semente e versão do
Scikit-Learn. Esses metadados ajudam a rastrear o modelo e a diagnosticar
incompatibilidades ao carregá-lo na aplicação Flask.

## Célula 6 — código

```python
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
```

## Célula 7 — markdown

## 13. Análise dos resultados

A comparação inicial com 10 folds já indicava o SVM padronizado como a opção mais
consistente. Após a busca de hiperparâmetros, o melhor algoritmo por validação
cruzada foi **SVM**, com acurácia média de **73.07%**.
Os melhores parâmetros foram `modelo__C=10`, `modelo__gamma=0.1`.

No holdout de 2.137 amostras, esse modelo alcançou **70.10%**
de acurácia e **69.91%** de F1 macro. A tabela abaixo resume os quatro
algoritmos otimizados:

| Algoritmo | Melhor CV | Acurácia teste | F1 macro teste |
|---|---:|---:|---:|
| SVM | 73.07% | 70.10% | 69.91% |
| KNN | 70.36% | 68.60% | 68.26% |
| CART | 70.01% | 68.83% | 68.66% |
| NB | 67.86% | 67.34% | 66.89% |

Principais achados e pontos de atenção:

- A classe **medio** apresentou o menor F1, de **55.42%**. Ela é a
  faixa intermediária e naturalmente se confunde com as vizinhas, porque os
  limites foram definidos por tercis do aluguel.
- A remoção de `rent amount`, `total`, `fire insurance`, `hoa` e `property tax`
  evitou vazamento de dados. Sem esse cuidado, a acurácia seria artificialmente alta.
- O filtro de `area <= 1000` e `floor <= 60` reduziu apenas 10 registros, mas
  outliers extremos ainda podem influenciar aplicações futuras.
- Há diferença clara entre cidades: São Paulo concentra mais imóveis `caro`,
  enquanto Campinas e Porto Alegre concentram mais imóveis `barato`. O modelo
  aprende esse padrão e pode não generalizar para cidades fora do dataset.
- O modelo classifica faixas; ele não produz um valor monetário exato. O valor
  estimado exibido na aplicação é uma mediana histórica da faixa prevista.
- Limites das faixas no dataset: R$ 450,00 a R$ 1.850,00 para `barato`; acima de R$ 1.850,00 até R$ 3.983,33 para `medio`; acima de R$ 3.983,33 para `caro`.

## Célula 8 — markdown

## 14. Conclusão

O MVP percorreu carga por URL, criação equilibrada do alvo, limpeza, holdout,
pré-processamento, pipelines, quatro algoritmos clássicos, validação cruzada,
otimização, avaliação final e exportação do modelo. O resultado é um classificador
de três faixas de aluguel, com desempenho próximo de 70% e limites claros de uso.

O notebook foi executado com Scikit-Learn 1.6.1. A aplicação Flask
fixa `scikit-learn==1.6.1`; ao reexportar o modelo em outra versão, atualize as
dependências e execute novamente os testes. O artefato `modelo_aluguel.joblib` gerado na pasta atual de execução deve
ser copiado para `model/modelo_aluguel.joblib` no repositório. Para a entrega,
salve também uma cópia deste notebook no GitHub e verifique se o link público
abre sem login.

## Célula 9 — markdown

## 15. Segurança e privacidade

O dataset contém características agregadas de anúncios, sem nomes, telefones,
e-mails, endereços ou identificadores de pessoas. Ainda assim, em um cenário com
dados reais de clientes, seriam necessárias minimização, remoção de
identificadores diretos, generalização de localização, controle de retenção e
anonimização antes de publicar qualquer base.

A aplicação não persiste os valores enviados pelo formulário, valida intervalos e
categorias no back-end e usa o escape automático do Jinja. Como o modelo é um
arquivo Joblib/Pickle, apenas artefatos de origem confiável devem ser carregados:
a desserialização pode executar código. Essas práticas reduzem riscos de vazamento,
injeção e execução indevida, mas não substituem revisão de segurança em produção.

## Célula 10 — markdown

## 16. Fonte, licença e reprodutibilidade

- Dataset: Brazilian Houses to Rent, versão `houses_to_rent_v2`, originário do
  Kaggle.
- URL usada neste notebook: https://raw.githubusercontent.com/danielschia/rent_rater/refs/heads/main/houses_to_rent.csv.
- Espelho OpenML: `Brazilian_houses`, com licença indicada como pública.
- Confirme a licença na página oficial do Kaggle antes da submissão.
- Semente: 42.
- Separação: 80% treino e 20% teste, estratificada.
- Scikit-Learn: 1.6.1.

O notebook pode ser executado de forma independente da aplicação Flask: ele depende
apenas da URL pública do CSV e das bibliotecas Python/Scikit-Learn.
