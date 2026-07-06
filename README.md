# 🎧 Playcatch - Sistema de Recomendação Musical com Machine Learning

![Python](https://img.shields.io/badge/Python-3.14-blue?style=for-the-badge&logo=python)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?style=for-the-badge&logo=MLflow&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-FF7C00?style=for-the-badge&logo=gradio&logoColor=white)

## 📌 O Desafio de Negócio
A Playcatch, uma plataforma fictícia de streaming de música, buscava aumentar o engajamento e a retenção de seus usuários oferecendo uma experiência altamente personalizada. O objetivo deste projeto foi desenvolver um sistema de recomendação capaz de sugerir novas faixas com base no histórico de reprodução e na similaridade de perfis, replicando o comportamento de motores de busca líderes de mercado.

## 🏗️ Arquitetura da Solução
O projeto foi estruturado utilizando boas práticas de Engenharia de Software e separação de responsabilidades:

* `data/`: Armazenamento isolado da base de interações (usuário vs. música).
* `notebooks/`: 
  * **EDA:** Limpeza, agrupamento de dados e tratamento de duplicatas.
  * **Modelagem:** Construção da matriz transposta, normalização L2 e treinamento.
  * **MLOps:** Rastreamento de hiperparâmetros (k-vizinhos) e métricas (Hit Rate@K).
* `src/`: Código-fonte da aplicação em produção, otimizado para inferência rápida.
* `mlflow.db`: Banco de dados relacional (SQLite) para versionamento do modelo e logs de experimentos.

## 🧠 O Motor de Inteligência Artificial
Foi implementado um modelo colaborativo **Item-Based**. Em vez de buscar usuários similares, o algoritmo calcula a distância geométrica entre as músicas (itens) utilizando **K-Nearest Neighbors (KNN)** com métrica de similaridade de cosseno. 

**Decisões Técnicas:**
- **Normalização L2:** Aplicada aos vetores de interação para garantir que músicas virais (com alto volume absoluto de reproduções) não ofuscassem faixas de nicho na recomendação.
- **Validação (Leave-One-Out):** Utilização da métrica Hit Rate@K para garantir que o modelo consegue prever a música favorita do usuário com base no restante do seu histórico.

