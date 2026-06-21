# Detecção de Anomalias em Transações

Desafio de projeto da [DIO](https://www.dio.me/) que consiste em construir um pipeline completo de **detecção de fraude em transações de cartão de crédito**, cobrindo desde a análise exploratória até a explicabilidade do modelo final.

## 📌 Sobre o desafio

Detectar anomalias em transações significa identificar padrões incomuns ou inesperados que possam indicar comportamento fraudulento. Como esse tipo de evento é raro em relação ao volume total de transações, o problema é tratado como uma **classificação binária extremamente desbalanceada** — o que exige técnicas específicas tanto na hora de treinar quanto na hora de avaliar os modelos.

## 🗂️ Dataset

[Credit Card Fraud Detection](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv) — transações de cartão de crédito, onde:

- `V1` a `V28`: variáveis numéricas já transformadas via PCA (anonimizadas por questões de privacidade)
- `Amount`: valor da transação
- `Time`: tempo (em segundos) desde a primeira transação do dataset
- `Class`: variável alvo — `0` = transação normal, `1` = fraude

> ⚠️ Menos de 1% das transações do dataset são fraudulentas, o que torna esse um problema clássico de classes desbalanceadas.

## 🚀 Pipeline implementado

1. **Carga e exploração dos dados** — análise da distribuição da variável alvo
2. **Feature engineering** — transformação logarítmica (`Amount_log`) e padronização (`Amount_scaled`) do valor da transação
3. **Split treino/teste estratificado** — preserva a proporção de fraudes em ambos os conjuntos
4. **Modelo baseline** — Logistic Regression, com curvas ROC e Precision-Recall
5. **Balanceamento de classes**
   - Undersampling (redução da classe majoritária)
   - Oversampling com **SMOTE** (geração de exemplos sintéticos da classe minoritária)
6. **Random Forest** treinado com dados balanceados
7. **Pipeline** (scaler + modelo) para evitar vazamento de dados
8. **Threshold customizado** — ajuste do ponto de corte da probabilidade para priorizar recall
9. **XGBoost** — modelo de gradient boosting treinado sobre os dados balanceados
10. **Importância das variáveis** — ranking de features mais relevantes para o XGBoost
11. **Ajuste de hiperparâmetros** com `RandomizedSearchCV` (otimizando AUC)
12. **Explicabilidade com SHAP** — interpretação global (`summary_plot`) e individual (`force_plot`) das previsões

## 🧠 Por que múltiplos modelos e técnicas?

| Etapa | Motivo |
|---|---|
| Logistic Regression | Baseline simples e interpretável para comparação |
| SMOTE / Undersampling | Sem balanceamento, o modelo tende a ignorar a classe minoritária (fraude) |
| Random Forest | Captura relações não-lineares que a regressão linear não enxerga |
| XGBoost | Estado da arte em dados tabulares; usado como modelo final |
| Threshold customizado | Em fraude, deixar passar um caso real custa mais que investigar um falso positivo |
| Importância de variáveis | Valida o modelo e gera insights de negócio |
| RandomizedSearchCV | Encontra uma combinação de hiperparâmetros melhor que a escolha manual |
| SHAP | Explica decisões individuais — essencial para áreas de risco e compliance |

## 📊 Métricas utilizadas

Por se tratar de um problema desbalanceado, **acurácia não é uma métrica confiável** (um modelo que sempre prevê "normal" já acertaria mais de 99% das vezes). Por isso, o projeto prioriza:

- **Precision** e **Recall** (via `classification_report`)
- **AUC-ROC**
- **Curva Precision-Recall**
- **Importância de variáveis** e **SHAP** para interpretabilidade

## 🛠️ Tecnologias e bibliotecas

- Python 3
- [pandas](https://pandas.pydata.org/) / [numpy](https://numpy.org/)
- [scikit-learn](https://scikit-learn.org/)
- [imbalanced-learn](https://imbalanced-learn.org/) (SMOTE)
- [XGBoost](https://xgboost.readthedocs.io/)
- [SHAP](https://shap.readthedocs.io/)
- [matplotlib](https://matplotlib.org/)

## ▶️ Como executar

```bash
# Instalar dependências
pip install pandas numpy scikit-learn imbalanced-learn xgboost shap matplotlib

# Executar o script
python detect_corrigido.py
```

> 💡 O SHAP pode ser lento em datasets grandes. Se a execução demorar muito, rode-o sobre uma amostra menor do conjunto de teste (ex: `x_test_res.sample(500, random_state=42)`).

## 📁 Estrutura do repositório

```
.
├── detect_corrigido.py   # Script principal com todo o pipeline
└── README.md             # Este arquivo
```

## ✅ Resultados esperados

- O modelo final (XGBoost com hiperparâmetros ajustados) deve atingir **AUC próximo de 0.97–0.99** nesse dataset, valor típico reportado na literatura para esse problema.
- O ranking de importância de variáveis tende a destacar `V14`, `V4`, `V12` e `V10` como as mais discriminativas, além de validar se `Amount_log` agregou valor em relação à variável original `Amount`.

## 📚 Aprendizados

Este desafio trabalha, na prática, conceitos centrais de projetos de detecção de fraude:

- Lidar com **classes extremamente desbalanceadas**
- Escolher **métricas adequadas** ao problema (não só acurácia)
- Comparar modelos de complexidade crescente (linear → ensemble → boosting)
- Ajustar o **threshold de decisão** de acordo com o custo de negócio de cada tipo de erro
- Buscar **interpretabilidade** (importância de variáveis + SHAP), essencial em modelos que impactam decisões financeiras reais

---

Desenvolvido como parte do desafio de projeto da [Digital Innovation One (DIO)](https://www.dio.me/).
