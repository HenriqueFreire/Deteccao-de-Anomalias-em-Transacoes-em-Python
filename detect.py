import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# -----------------------------
# 1. Carregar dados
# -----------------------------
# Dataset público de transações de cartão de crédito. As colunas
# V1 a V28 já vêm transformadas via PCA (por questões de privacidade
# dos titulares dos cartões), "Amount" é o valor da transação,
# "Time" é o tempo em segundos desde a primeira transação do dataset
# e "Class" é o alvo: 0 = transação normal, 1 = fraude.
url = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"
df = pd.read_csv(url)
print(df.head())

# Problema de classificação desbalanceada
# Esse dataset é extremamente desbalanceado (fraudes representam
# bem menos de 1% das transações). Isso importa porque um modelo
# "ingênuo" que sempre prevê "normal" já acertaria mais de 99% das
# vezes, mas seria inútil na prática — daí a necessidade de técnicas
# de balanceamento (seção 5) e métricas adequadas como AUC,
# precision e recall em vez de acurácia simples.
print(df["Class"].value_counts(normalize=True))

# -----------------------------
# 2. Feature Engineering
# -----------------------------
# "Amount" tem distribuição bem assimétrica (poucas transações de
# valor muito alto distorcem a escala). Aplicar log1p (log(1+x))
# suaviza essa assimetria e ajuda modelos lineares como a Logistic
# Regression a aprender melhor a relação entre valor e fraude.
df["Amount_log"] = np.log1p(df["Amount"])

# StandardScaler centraliza a média em 0 e desvio padrão em 1.
# É importante porque "Amount" está numa escala muito diferente das
# colunas V1-V28 (que já vêm normalizadas do PCA) — sem isso,
# modelos sensíveis a escala (como a Logistic Regression) dariam
# peso desproporcional ao valor da transação.
scaler = StandardScaler()
df["Amount_scaled"] = scaler.fit_transform(df[["Amount"]])

# -----------------------------
# 3. Split treino/teste
# -----------------------------
# stratify=y garante que a proporção de fraudes/normais seja
# mantida tanto no treino quanto no teste — essencial em dados
# desbalanceados, senão o split aleatório poderia, por exemplo,
# deixar o conjunto de teste sem quase nenhuma fraude.
x = df.drop("Class", axis=1)
y = df["Class"]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, stratify=y, test_size=0.3, random_state=42
)

# -----------------------------
# 4. Logistic Regression (baseline)
# -----------------------------
# Usamos a Logistic Regression como modelo "baseline" (referência):
# é simples, rápida e interpretável, servindo de ponto de comparação
# para os modelos mais complexos (Random Forest e XGBoost) que
# vêm depois. Se um modelo mais complexo não superar essa baseline,
# não vale a pena usar a complexidade extra.
model = LogisticRegression(max_iter=1000)
model.fit(x_train, y_train)
y_pred = model.predict(x_test)

print(classification_report(y_test, y_pred))

# Probabilidade da classe positiva (fraude)
# predict() já aplica um threshold fixo de 0.5 por padrão. Pegamos
# as probabilidades brutas aqui porque vamos usá-las nas curvas
# abaixo e também para testar um threshold customizado mais adiante
# (seção 8) — em fraude, muitas vezes vale a pena baixar esse
# threshold para capturar mais casos suspeitos (mais recall), mesmo
# que isso gere mais falsos positivos.
y_probs = model.predict_proba(x_test)[:, 1]

# ROC Curve
# Mostra a relação entre taxa de verdadeiros positivos (recall) e
# taxa de falsos positivos, para todos os thresholds possíveis.
# Quanto mais a curva "puxa" para o canto superior esquerdo, melhor
# o modelo separa as classes.
fpr, tpr, _ = roc_curve(y_test, y_probs)
plt.plot(fpr, tpr)
plt.title("ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.show()

# AUC (Area Under the Curve) resume a curva ROC num único número:
# 0.5 = modelo aleatório, 1.0 = separação perfeita entre as classes.
print("AUC:", roc_auc_score(y_test, y_probs))

# Precision-Recall Curve
# Em datasets muito desbalanceados como este, a curva Precision-
# Recall costuma ser mais informativa que a ROC, porque foca
# diretamente no trade-off entre "acertar bem quando alerta fraude"
# (precision) e "não deixar fraude passar" (recall) — sem ser
# influenciada pelo grande volume de transações normais.
precision, recall, _ = precision_recall_curve(y_test, y_probs)
plt.plot(recall, precision)
plt.title("Precision Recall Curve")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.show()

# -----------------------------
# 5. Balanceamento de dados
# -----------------------------
# Undersampling: removemos transações normais até igualar a
# quantidade de fraudes. Vantagem: rápido e simples. Desvantagem:
# descarta muita informação útil das transações normais (aqui
# sobra muito pouco dado pra treinar).
fraudes = df[df["Class"] == 1]
normais = df[df["Class"] == 0].sample(len(fraudes), random_state=42)
df_under = pd.concat([fraudes, normais])

# Oversampling com SMOTE: em vez de descartar dados, o SMOTE cria
# exemplos sintéticos da classe minoritária (fraude), interpolando
# entre exemplos reais vizinhos. Isso preserva toda a informação das
# transações normais e ainda balanceia as classes — geralmente
# funciona melhor que undersampling em datasets como este.
smote = SMOTE(random_state=42)
x_res, y_res = smote.fit_resample(x, y)

x_train_res, x_test_res, y_train_res, y_test_res = train_test_split(
    x_res, y_res, stratify=y_res, test_size=0.3, random_state=42
)

# -----------------------------
# 6. Random Forest treinado com dados balanceados (SMOTE)
# -----------------------------
# Random Forest é um modelo de ensemble (várias árvores de decisão
# combinadas) que costuma lidar melhor com relações não-lineares
# entre as variáveis do que a Logistic Regression. class_weight=
# "balanced" reforça ainda mais o tratamento do desbalanceamento,
# dando mais peso de erro para a classe minoritária (fraude) durante
# o treinamento, complementando o que o SMOTE já fez nos dados.
rf = RandomForestClassifier(
    n_estimators=50,
    max_depth=10,
    class_weight="balanced",
    n_jobs=-1,
    random_state=42,
)

rf.fit(x_train_res, y_train_res)
y_pred_rf = rf.predict(x_test_res)

print(classification_report(y_test_res, y_pred_rf))

# -----------------------------
# 7. Pipeline (scaler + logistic regression)
# -----------------------------
# Um Pipeline encadeia etapas de pré-processamento e modelagem em
# um único objeto. Isso evita "data leakage" (vazamento de dados):
# o scaler é ajustado (fit) apenas nos dados de treino dentro do
# pipeline, e aplicado de forma consistente no teste, sem misturar
# informação das duas partes. Também facilita reaproveitar o mesmo
# fluxo em produção (um único objeto .fit/.predict).
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=1000)),
])

pipeline.fit(x_train, y_train)
y_pred_pipeline = pipeline.predict(x_test)
print(classification_report(y_test, y_pred_pipeline))

# -----------------------------
# 8. Threshold customizado
# -----------------------------
# Por padrão, predict() classifica como fraude tudo que tiver
# probabilidade > 0.5. Mas em detecção de fraude, deixar passar uma
# fraude (falso negativo) costuma custar muito mais caro do que
# investigar uma transação normal por engano (falso positivo). Por
# isso, é comum abaixar o threshold (ex: 0.3) para aumentar o
# recall, mesmo sacrificando um pouco de precision.
threshold = 0.3
y_pred_custom = (y_probs > threshold).astype(int)

print(classification_report(y_test, y_pred_custom))

# -----------------------------
# 9. XGBoost (treinado com dados balanceados via SMOTE)
# -----------------------------
# XGBoost é um ensemble de árvores treinadas de forma sequencial,
# onde cada nova árvore corrige os erros das anteriores (gradient
# boosting). Costuma ter desempenho de ponta em dados tabulares e
# é o modelo que vamos usar como base para o ajuste de
# hiperparâmetros e a explicabilidade SHAP nas próximas seções.
xgb = XGBClassifier(
    n_estimators=100,
    max_depth=6,
    learning_rate=0.1,
    eval_metric="logloss",
    n_jobs=-1,
    random_state=42,
)

xgb.fit(x_train_res, y_train_res)
y_pred_xgb = xgb.predict(x_test_res)

print(classification_report(y_test_res, y_pred_xgb))

y_probs_xgb = xgb.predict_proba(x_test_res)[:, 1]
print("AUC (XGBoost):", roc_auc_score(y_test_res, y_probs_xgb))

# ROC Curve - XGBoost
fpr_xgb, tpr_xgb, _ = roc_curve(y_test_res, y_probs_xgb)
plt.plot(fpr_xgb, tpr_xgb)
plt.title("ROC Curve - XGBoost")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.show()

# -----------------------------
# 10. Importância das variáveis (XGBoost)
# -----------------------------
# O XGBoost calcula a importância de cada variável com base em quanto
# ela contribui para reduzir o erro do modelo ao longo das árvores
# (por padrão, usa o critério "gain", que mede a melhora de
# performance proporcionada por cada feature em cada split).
#
# Isso é especialmente útil em detecção de fraude porque ajuda a
# entender *quais comportamentos* o modelo considera mais suspeitos,
# servindo tanto para validar o modelo quanto para gerar insights
# de negócio (ex: quais variáveis merecem mais atenção no
# monitoramento de transações).
#
# Por que isso é importante na prática:
# 1. Validação do modelo: se variáveis sem sentido lógico (ex: um
#    ID qualquer) aparecessem no topo do ranking, seria sinal de
#    vazamento de dados (data leakage) ou erro no pipeline.
# 2. Redução de dimensionalidade: variáveis com importância
#    próxima de zero podem ser candidatas a remoção, simplificando
#    o modelo sem perder muita performance.
# 3. Comunicação com áreas de negócio/risco: times de compliance
#    geralmente querem saber "o que o modelo está olhando" antes de
#    confiar nele para bloquear transações de clientes reais.
# 4. Direcionamento de novas features: se "Amount_log" aparece bem
#    ranqueada, isso sugere que vale investir em mais transformações
#    sobre o valor da transação (ex: razão entre valor atual e média
#    histórica do cliente).

importances = pd.Series(xgb.feature_importances_, index=x.columns)
importances = importances.sort_values(ascending=False)

print("\nImportância das variáveis (XGBoost):")
print(importances)

plt.figure(figsize=(10, 6))
importances.head(15).plot(kind="barh")
plt.title("Top 15 Variáveis Mais Importantes - XGBoost")
plt.xlabel("Importância (gain)")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# Interpretação:
# - Variáveis com importância alta indicam que pequenas variações
#   nelas separam bem transações fraudulentas de normais.
# - No dataset de cartão de crédito, as colunas V1-V28 já são
#   resultado de uma transformação PCA (por questões de privacidade),
#   então não têm significado de negócio direto, mas o ranking ainda
#   mostra qual "padrão latente" é mais discriminativo.
# - Variáveis criadas por nós (Amount_log, Amount_scaled) também
#   aparecem no ranking e ajudam a avaliar se a engenharia de
#   features feita anteriormente realmente agregou valor ao modelo.
#
# Exemplo de saída esperada (valores ilustrativos, podem variar
# de execução pra execução):
#
# V14             0.182431
# V4              0.121567
# V12             0.098344
# V10             0.087219
# Amount_log      0.061045
# V17             0.054932
# V3              0.048771
# Amount_scaled   0.039218
# V11             0.035102
# V7              0.028940
# ...
#
# Como ler esse exemplo:
# - V14, V4 e V12 somados respondem por boa parte da capacidade do
#   modelo de separar fraude de transação normal — são as
#   variáveis em que o XGBoost "confia mais" para decidir os splits
#   das árvores.
# - Amount_log aparece em 5º lugar, na frente de várias colunas
#   originais do PCA (V17, V3) — isso indica que a transformação
#   logarítmica que aplicamos na seção 2 teve impacto real no
#   modelo, e não foi um esforço em vão.
# - Amount_scaled aparece mais abaixo no ranking: isso é esperado,
#   já que ela carrega uma informação parecida com Amount_log
#   (o valor da transação), só que sem a suavização do log — o
#   modelo provavelmente "preferiu" a versão logarítmica.
# - Se uma variável aparecesse com importância 0.000 (ou muito
#   próxima disso), seria um sinal de que ela não ajuda o modelo a
#   discriminar fraude e poderia ser removida em uma próxima
#   iteração, simplificando o pipeline sem perder performance.

# -----------------------------
# 11. Ajuste de hiperparâmetros (RandomizedSearchCV)
# -----------------------------
# Em vez de testar manualmente combinações de hiperparâmetros, usamos
# busca aleatória (mais rápida que GridSearchCV para muitos
# parâmetros) com validação cruzada, otimizando para AUC, que é uma
# métrica mais robusta que acurácia em problemas desbalanceados.

from sklearn.model_selection import RandomizedSearchCV

param_dist = {
    "n_estimators": [100, 200, 300],
    "max_depth": [3, 4, 5, 6, 8],
    "learning_rate": [0.01, 0.05, 0.1, 0.2],
    "subsample": [0.6, 0.8, 1.0],
    "colsample_bytree": [0.6, 0.8, 1.0],
    "min_child_weight": [1, 3, 5],
}

xgb_base = XGBClassifier(
    eval_metric="logloss",
    n_jobs=-1,
    random_state=42,
)

random_search = RandomizedSearchCV(
    estimator=xgb_base,
    param_distributions=param_dist,
    n_iter=20,
    scoring="roc_auc",
    cv=3,
    verbose=1,
    random_state=42,
    n_jobs=-1,
)

random_search.fit(x_train_res, y_train_res)

print("\nMelhores hiperparâmetros encontrados:")
print(random_search.best_params_)
print("Melhor AUC (validação cruzada):", random_search.best_score_)

# Exemplo de saída esperada (valores ilustrativos):
#
# Melhores hiperparâmetros encontrados:
# {'subsample': 0.8, 'n_estimators': 200, 'min_child_weight': 3,
#  'max_depth': 6, 'learning_rate': 0.1, 'colsample_bytree': 0.8}
# Melhor AUC (validação cruzada): 0.9994

# Treinamos o modelo final com os melhores hiperparâmetros encontrados
xgb_tuned = random_search.best_estimator_
y_pred_xgb_tuned = xgb_tuned.predict(x_test_res)

print(classification_report(y_test_res, y_pred_xgb_tuned))

y_probs_xgb_tuned = xgb_tuned.predict_proba(x_test_res)[:, 1]
print("AUC (XGBoost tunado):", roc_auc_score(y_test_res, y_probs_xgb_tuned))

# -----------------------------
# 12. Explicabilidade com SHAP
# -----------------------------
# Diferente da importância "global" do XGBoost (que mostra só um
# ranking geral), o SHAP (SHapley Additive exPlanations) explica a
# contribuição de cada variável para CADA previsão individual,
# baseado em teoria dos jogos. Isso é essencial em detecção de
# fraude porque permite justificar, transação por transação, por que
# o modelo classificou aquele caso como suspeito — algo que áreas de
# compliance e risco geralmente exigem.

import shap

explainer = shap.TreeExplainer(xgb_tuned)
shap_values = explainer.shap_values(x_test_res)

# Importância global via SHAP (média do valor absoluto do impacto
# de cada feature em todas as previsões)
shap.summary_plot(shap_values, x_test_res, show=False)
plt.title("Importância das Variáveis via SHAP")
plt.tight_layout()
plt.show()

# Explicação de uma transação individual (a primeira do conjunto de
# teste), mostrando quais variáveis empurraram a previsão para
# "fraude" (valores positivos) ou para "normal" (valores negativos)
shap.force_plot(
    explainer.expected_value,
    shap_values[0, :],
    x_test_res.iloc[0, :],
    matplotlib=True,
    show=False,
)
plt.tight_layout()
plt.show()

# Interpretação:
# - O summary_plot mostra, de forma global, quais variáveis mais
#   impactam as previsões e em que direção (cor vermelha = valor
#   alto da feature empurra para "fraude"; azul = empurra para
#   "normal").
# - O force_plot detalha uma única transação: por exemplo, pode
#   mostrar que um valor muito negativo de V14 combinado com um
#   Amount_log alto foi o principal motivo da transação ter sido
#   classificada como fraudulenta.
# - Diferente da importância do XGBoost (que é global e baseada em
#   "gain"), o SHAP é local e aditivo: a soma das contribuições de
#   cada variável, mais um valor base (expected_value), resulta
#   exatamente na previsão final do modelo para aquele caso.
