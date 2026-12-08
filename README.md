# Rent Rater

Aplicação full stack simples para classificar a faixa de aluguel de um imóvel como **barato**, **médio** ou **caro**. O back-end Flask carrega o pipeline treinado no notebook, recebe os dados de um formulário HTML e exibe a predição na própria página.

O dataset Brazilian Houses to Rent contém anúncios de cinco cidades: Belo Horizonte, Campinas, Porto Alegre, Rio de Janeiro e São Paulo.

## Estrutura

- `app/__init__.py`: criação da aplicação, carga do modelo e rotas.
- `app/estimates.py`: cálculo das medianas de aluguel e formatação em reais.
- `app/prediction.py`: montagem da entrada e execução da predição.
- `app/validation.py`: validação dos campos numéricos e categóricos.
- `app/templates/index.html`: formulário e apresentação do resultado.
- `app/static/style.css`: estilo responsivo da página.
- `model/modelo_aluguel.joblib`: pipeline e limites das faixas exportados pelo notebook.
- `tests/test_app.py`: testes do formulário, predição e validação.
- `tests/test_model_performance.py`: teste de desempenho no holdout.
- `houses_to_rent.csv`: dataset utilizado no treinamento e no teste.
- `notebooks/mvp_aluguel_completo.ipynb`: notebook completo do modelo de machine learning.
- `notebooks/celulas_finais.md`: células finais separadas para colar no Colab.
- `notebooks/celulas_finais.py`: código das células finais separadas.

## Notebook no Colab

O notebook completo pode ser aberto diretamente no Google Colab após a publicação
deste repositório:

https://colab.research.google.com/github/danielschia/rent_rater/blob/main/notebooks/mvp_aluguel_completo.ipynb

O arquivo `notebooks/celulas_finais.md` contém apenas as células acrescentadas
à versão anterior, caso você prefira atualizar o Colab original manualmente.

## Como executar

Requisito: Python 3.12. As dependências foram testadas nessa versão.

```bash
git clone https://github.com/danielschia/rent_rater.git
cd rent_rater
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

Abra http://127.0.0.1:5001 no navegador.

O modelo precisa existir em `model/modelo_aluguel.joblib`. O arquivo já está incluído nesta aplicação inicial. Ele deve ser substituído somente por um artefato confiável e compatível: arquivos Joblib/Pickle podem executar código durante a carga.

## Campos de entrada

- Cidade;
- área entre 11 e 1000 m²;
- quartos entre 1 e 13;
- banheiros entre 1 e 10;
- vagas entre 0 e 12;
- andar entre 0 e 60, usando 0 para casas;
- aceitação de animais;
- mobiliado ou não mobiliado.

Os valores categóricos internos (`acept`, `not acept`, `furnished` e `not furnished`) preservam a grafia do dataset para manter compatibilidade com o pipeline.

## Resultado e estimativa

Além da faixa, a página apresenta um valor estimado de aluguel baseado na mediana dos imóveis da mesma faixa no dataset:

- `barato`: R$ 1.250,00, com cartão verde;
- `medio`: R$ 2.690,00, com cartão amarelo;
- `caro`: R$ 6.760,00, com cartão vermelho.

Essa estimativa é uma referência aproximada derivada da classificação. O modelo atual é um classificador SVM, não um modelo de regressão, portanto o valor exibido não deve ser interpretado como uma avaliação imobiliária exata.

## Testes automatizados

```bash
source .venv/bin/activate
python -m pytest tests -v
```

O teste de desempenho reproduz a limpeza e o holdout do notebook (`test_size=0.20`, `random_state=42`, separação estratificada). Os critérios mínimos são:

- acurácia de pelo menos 65%;
- F1 macro de pelo menos 65%.

Na execução local, o modelo atual obteve aproximadamente **70,10% de acurácia** e **69,91% de F1 macro** nas 2.137 amostras de teste. O modelo foi selecionado por validação cruzada e usa SVM padronizado com `C=10` e `gamma=0.1`. Os thresholds ficam bem acima do baseline de uma classe majoritária, próximo de 33% nesse conjunto balanceado. Se um modelo substituto ficar abaixo de um dos limites, o PyTest falha e sinaliza que ele não deve ser implantado.

## Compatibilidade do modelo

O `scikit-learn` está fixado em `1.6.1` porque o pipeline foi serializado nessa versão. Versões posteriores podem falhar ao carregar o `ColumnTransformer` devido a mudanças internas de serialização. Ao reexecutar o notebook e exportar um novo modelo, atualize e teste as dependências em conjunto.

## Boas práticas de segurança e privacidade

- O dataset contém características de anúncios, sem nomes, contatos ou endereços de pessoas.
- A aplicação não persiste nem registra os valores enviados no formulário.
- O back-end valida intervalos e categorias antes de chamar o modelo.
- O front-end usa o escape automático do Jinja para os textos exibidos.
- Em um cenário com dados reais de clientes, deve-se aplicar minimização, remover identificadores diretos, generalizar localizações e definir prazo de retenção. Dados sensíveis não devem ser enviados ao repositório público.
- Somente arquivos de modelo de origem confiável devem ser carregados com Joblib.
