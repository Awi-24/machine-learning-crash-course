# Machine Learning Crash Course

> Material de estudos completo e progressivo sobre Machine Learning — do zero ao avançado, com fundamentos matemáticos, implementações práticas e análises comparativas.

---

## Sobre este repositório

Este repositório é um guia de aprendizado **autocontido e rigoroso** sobre Machine Learning, com **58 notebooks** cobrindo do zero ao avançado. O conteúdo foi organizado para que alguém sem experiência prévia na área consiga acompanhar desde os fundamentos matemáticos até técnicas avançadas de modelagem, interpretabilidade e produção de modelos.

Cada módulo é composto por **notebooks Jupyter (`.ipynb`)** com:
- Explicações teóricas detalhadas
- Derivações matemáticas passo a passo
- Implementações do zero (usando apenas NumPy) e com bibliotecas de alto nível
- Experimentos práticos com datasets reais
- Comparações entre modelos e abordagens
- Referências a artigos seminais

---

## Estrutura do curso

```
machine-learning-crash-course/
│
├── 00_fundamentos_matematicos/
│   ├── 01_algebra_linear.ipynb
│   ├── 02_calculo_e_otimizacao.ipynb
│   ├── 03_probabilidade_e_estatistica.ipynb
│   └── 04_teoria_da_informacao.ipynb
│
├── 01_introducao_ao_ml/
│   ├── 01_o_que_e_machine_learning.ipynb
│   ├── 02_pipeline_ml_completo.ipynb
│   └── 03_ferramentas_e_ecossistema.ipynb
│
├── 02_pre_processamento/
│   ├── 01_tipos_de_dados_e_normalizacao.ipynb
│   ├── 02_dados_categoricos.ipynb
│   ├── 03_dados_faltantes_e_desbalanceados.ipynb
│   ├── 04_feature_engineering.ipynb
│   └── 05_selecao_de_features.ipynb
│
├── 03_aprendizado_supervisionado/
│   ├── regressao/
│   │   ├── 01_regressao_linear.ipynb
│   │   ├── 02_regressao_polinomial.ipynb
│   │   ├── 03_regularizacao_ridge_lasso_elasticnet.ipynb
│   │   └── 04_comparativo_regressores.ipynb
│   └── classificacao/
│       ├── 01_regressao_logistica.ipynb
│       ├── 02_knn.ipynb
│       ├── 03_naive_bayes.ipynb
│       ├── 04_svm.ipynb
│       ├── 05_arvores_de_decisao.ipynb
│       ├── 06_random_forest.ipynb
│       ├── 07_gradient_boosting.ipynb
│       ├── 08_xgboost_lightgbm_catboost.ipynb
│       └── 09_comparativo_classificadores.ipynb
│
├── 04_aprendizado_nao_supervisionado/
│   ├── 01_kmeans_e_variantes.ipynb
│   ├── 02_clustering_hierarquico.ipynb
│   ├── 03_dbscan_e_hdbscan.ipynb
│   ├── 04_pca.ipynb
│   ├── 05_tsne_e_umap.ipynb
│   └── 06_modelos_de_mistura_gaussiana.ipynb
│
├── 05_avaliacao_e_selecao/
│   ├── 01_metricas_regressao.ipynb
│   ├── 02_metricas_classificacao.ipynb
│   ├── 03_cross_validation.ipynb
│   ├── 04_bias_variance_tradeoff.ipynb
│   ├── 05_hyperparameter_tuning.ipynb
│   └── 06_learning_curves.ipynb
│
├── 06_redes_neurais/
│   ├── 01_perceptron_e_mlp.ipynb
│   ├── 02_funcoes_de_ativacao.ipynb
│   ├── 03_backpropagation.ipynb
│   ├── 04_otimizadores.ipynb
│   ├── 05_regularizacao_em_redes.ipynb
│   ├── 06_cnn.ipynb
│   ├── 07_rnn_lstm_gru.ipynb
│   └── 08_introducao_ao_pytorch.ipynb
│
├── 07_topicos_avancados/
│   ├── 01_transformers_e_atencao.ipynb
│   ├── 02_transfer_learning.ipynb
│   ├── 03_aprendizado_por_reforco.ipynb
│   ├── 04_modelos_generativos.ipynb
│   └── 05_interpretabilidade.ipynb
│
├── 08_projetos_aplicados/
│   ├── 01_churn_prediction.ipynb
│   ├── 02_deteccao_de_fraude.ipynb
│   ├── 03_previsao_de_series_temporais.ipynb
│   ├── 04_nlp_analise_sentimentos.ipynb
│   └── 05_visao_computacional.ipynb
│
└── 09_tensorflow_e_keras/
    ├── 01_introducao_ao_tensorflow_e_keras.ipynb
    ├── 02_apis_do_keras_e_treinamento.ipynb
    └── 03_recursos_avancados_e_producao.ipynb
```

---

## Módulos em detalhe

### 00 — Fundamentos Matemáticos

Pré-requisito para entender o que acontece "por baixo do capô" de qualquer algoritmo de ML. Você aprenderá:

| Notebook | Conteúdo principal |
|---|---|
| Álgebra Linear | Vetores, matrizes, produto interno, autovalores, SVD, decomposição de matrizes |
| Cálculo e Otimização | Derivadas parciais, gradiente, jacobiano, hessiana, descida do gradiente |
| Probabilidade e Estatística | Distribuições, MLE, MAP, intervalos de confiança, testes de hipótese |
| Teoria da Informação | Entropia, KL-divergência, informação mútua, cross-entropy |

### 01 — Introdução ao ML

Panorama geral da área, tipos de aprendizado, fluxo de um projeto real e as principais bibliotecas do ecossistema Python (NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn).

### 02 — Pré-processamento

Tópico mais subestimado e mais importante na prática. Cobrimos:

- **Tipos de dados e normalização**: Min-Max Scaling, Z-score, Robust Scaler — quando usar cada um
- **Dados categóricos**: Label Encoding, One-Hot Encoding, Target Encoding, Embeddings
- **Dados faltantes e desbalanceados**: MCAR, MAR, MNAR — imputação simples, KNN, MICE; Oversampling (SMOTE, ADASYN), Undersampling, class_weight, threshold tuning
- **Feature Engineering**: criação de variáveis, interações, transformações (log, Box-Cox)
- **Seleção de Features**: Filter, Wrapper, Embedded methods, SHAP-based selection

### 03 — Aprendizado Supervisionado

Cada algoritmo é apresentado com:
1. Intuição geométrica / probabilística
2. Formulação matemática completa
3. Processo de treinamento (como os parâmetros são aprendidos)
4. Hiperparâmetros e como tunálos
5. Pontos fortes, fraquezas e quando usar
6. Implementação do zero e com Scikit-learn

**Comparativos** analisam velocidade de treino/predição, consumo de memória, comportamento com dados ruidosos, alta dimensionalidade e tamanhos variados de dataset.

### 04 — Aprendizado Não-Supervisionado

Clustering, redução de dimensionalidade e modelagem de densidade. Incluímos métricas de avaliação específicas para cenários sem rótulo (Silhouette Score, Davies-Bouldin, ARI).

### 05 — Avaliação e Seleção de Modelos

Como medir corretamente o desempenho de um modelo, evitar data leakage, entender o tradeoff viés-variância e otimizar hiperparâmetros com Optuna e GridSearch.

### 06 — Redes Neurais

Da álgebra do perceptron ao backpropagation, das funções de ativação (ReLU, GELU, Swish, Sigmoid, Tanh, Softmax) aos otimizadores modernos (SGD, Adam, AdamW, RMSProp). Incluímos CNNs para visão e RNNs/LSTMs para séries temporais em PyTorch. Para TensorFlow/Keras, veja o módulo `09_tensorflow_e_keras/`.

### 07 — Tópicos Avançados

Mecanismo de atenção, arquitetura Transformer, Transfer Learning, Aprendizado por Reforço (Q-Learning, PPO), modelos generativos (VAE, GANs, Diffusion) e interpretabilidade (SHAP, LIME, Grad-CAM).

### 08 — Projetos Aplicados

Projetos end-to-end conectando todos os tópicos anteriores em problemas reais de indústria.

### 09 — TensorFlow e Keras

Aprofundamento no ecossistema TensorFlow/Keras, complementando o PyTorch do módulo 06:

| Notebook | Conteúdo principal |
|---|---|
| Introdução | História TF/Keras, tensores, `GradientTape`, `@tf.function`, comparação com PyTorch |
| APIs e Treinamento | Sequential API, Functional API, `compile`/`fit`/`evaluate`, classificação prática |
| Recursos Avançados | `tf.data`, callbacks, loop customizado, salvar modelos, TFLite, TensorBoard |

---

## Comparativos entre modelos

Um diferencial deste repositório é a presença de análises comparativas sistemáticas. Cada comparativo avalia:

| Critério | Descrição |
|---|---|
| Velocidade de treino | Tempo em função do tamanho do dataset (n e p) |
| Velocidade de inferência | Latência por amostra |
| Dados numéricos | Comportamento e necessidade de transformações |
| Dados categóricos | Suporte nativo vs. encoding obrigatório |
| Dados faltantes | Suporte nativo ou necessidade de imputação |
| Dados desbalanceados | Estratégias nativas e externas |
| Alta dimensionalidade | Desempenho com p >> n |
| Overfitting | Tendência e mecanismos de regularização |
| Interpretabilidade | Caixa branca vs. caixa preta |
| Escalabilidade | Comportamento com datasets grandes |

---

## Pré-requisitos

- Python 3.10+
- Conhecimento básico de programação em Python (listas, funções, loops)
- Matemática do ensino médio (o repositório constrói o resto do zero)

### Instalação

```bash
# Clone o repositório
git clone https://github.com/AdrianWidmer/machine-learning-crash-course.git
cd machine-learning-crash-course

# Crie um ambiente virtual
python -m venv .venv
source .venv/bin/activate       # Linux/macOS
.venv\Scripts\activate          # Windows

# Instale as dependências
pip install -r requirements.txt

# Abra o Jupyter
jupyter lab
```

---

## Referências e artigos seminais

Ao longo dos notebooks, referenciamos os artigos que deram origem a cada técnica. Alguns dos mais citados:

- **Gradient Boosting** — Friedman (2001). *Greedy function approximation: a gradient boosting machine.*
- **Random Forest** — Breiman (2001). *Random forests.*
- **XGBoost** — Chen & Guestrin (2016). *XGBoost: A scalable tree boosting system.*
- **LightGBM** — Ke et al. (2017). *LightGBM: A highly efficient gradient boosting decision tree.*
- **Dropout** — Srivastava et al. (2014). *Dropout: A simple way to prevent neural networks from overfitting.*
- **Batch Normalization** — Ioffe & Szegedy (2015). *Batch normalization: Accelerating deep network training.*
- **Adam** — Kingma & Ba (2014). *Adam: A method for stochastic optimization.*
- **Attention** — Bahdanau et al. (2014). *Neural machine translation by jointly learning to align and translate.*
- **Transformer** — Vaswani et al. (2017). *Attention is all you need.*
- **SMOTE** — Chawla et al. (2002). *SMOTE: Synthetic minority over-sampling technique.*
- **SHAP** — Lundberg & Lee (2017). *A unified approach to interpreting model predictions.*
- **t-SNE** — Van der Maaten & Hinton (2008). *Visualizing data using t-SNE.*

---

## Como usar este repositório

**Iniciante absoluto** → Comece em `00_fundamentos_matematicos`, depois siga para `01_introducao_ao_ml` e `02_pre_processamento`. Não pule os fundamentos matemáticos; eles tornam todo o resto muito mais claro.

**Praticante com experiência** → Use os comparativos (`*_comparativo_*.ipynb`) e os tópicos avançados (`07_topicos_avancados`) como referência rápida.

**Revisão de um tópico específico** → Cada notebook é autocontido com referências cruzadas para módulos relacionados.

---

## Progresso do conteúdo

Todos os **58 notebooks** do curso foram concluídos e estão disponíveis para estudo.

| Módulo | Notebooks | Status |
|---|---|---|
| 00 — Fundamentos Matemáticos | 4 | ✅ Completo |
| 01 — Introdução ao ML | 3 | ✅ Completo |
| 02 — Pré-processamento | 5 | ✅ Completo |
| 03 — Aprendizado Supervisionado | 13 | ✅ Completo |
| 04 — Aprendizado Não-Supervisionado | 6 | ✅ Completo |
| 05 — Avaliação e Seleção de Modelos | 6 | ✅ Completo |
| 06 — Redes Neurais | 8 | ✅ Completo |
| 07 — Tópicos Avançados | 5 | ✅ Completo |
| 08 — Projetos Aplicados | 5 | ✅ Completo |
| 09 — TensorFlow e Keras | 3 | ✅ Completo |

---

## Licença

MIT License. Fique à vontade para usar, adaptar e compartilhar o material com atribuição.
