# Air Crash Analyses and Cause Prediction System

This is a comprehensive data science project that covers the entire lifecycle—from raw data ingestion and complex cleaning to Natural Language Processing (NLP) and predictive modeling.
To impress a recruiter, the README focuses on your ability to handle unstructured data, feature engineering, and multi-label classification.

AeroGuard is an end-to-end data science project that analyzes over a century of global aviation accident data. The project leverages Natural Language Processing (NLP) and Machine Learning to quantify flight route risks and automatically classify the underlying causes of accidents from textual summaries.

## Key Features

* **Automated Data Pipeline**: Downloads and cleans historical airplane crash data using `kagglehub` and `pandas`.
* **Geospatial Cleaning**: Resolves inconsistent location naming (states vs. countries) using `pycountry` and `geopy` to allow for accurate regional analysis.
* **NLP Text Mining**: Performs Sentiment Analysis, N-gram exploration, and Latent Dirichlet Allocation (LDA) Topic Modeling on accident summaries.
* **Predictive Risk Modeling**: Features a custom Linear Regression model to calculate a "Risk Score" based on fatality rates, survival rates, and crash frequency.
* **Multi-Label Classification**: Implements a `TfidfVectorizer` + `LogisticRegression` pipeline to predict multiple concurrent causes (e.g., Weather, Mechanical, Pilot Error) from unstructured text.

## Tech Stack

* **Languages**: Python
* **Data Manipulation**: Pandas, NumPy
* **Visualization**: Matplotlib, Seaborn, WordCloud
* **NLP**: NLTK, TextBlob, Scikit-learn (Tfidf, LDA)
* **Machine Learning**: Scikit-learn (Linear Regression, OneVsRest Logistics, MultiLabelBinarizer)
* **Geospatial**: Geopy, PyCountry, US

## Data Engineering & EDA

The project addresses significant data quality issues common in historical datasets:

* **Feature Disentanglement**: Identified that the `Route` column contained both physical routes (e.g., New York to London) and flight purposes (e.g., Training, Sightseeing). These were separated into distinct datasets for specialized analysis.
* **Temporal Analysis**: Visualized crash trends by year, month, and hour to identify peak accident periods.
* **Text Preprocessing**: Built a robust cleaning pipeline involving regex-based noise removal, tokenization, stop-word removal, and lemmatization.

## Machine Learning Models

### 1. Flight Route Risk Model

We developed a composite `RiskScore` normalized between 0 and 1.

* **Features**: Fatality Rate, Crash Frequency, Survival Rate, and Recency.
* **Metrics**: Evaluated using $R^2$ Score, MSE, and MAE.
* **Insight**: The model identifies high-risk routes by balancing historical volume with severity.

### 2. Crash Cause Classifier

A multi-label classification system that reads a text summary and tags it with relevant categories.

* **Technique**: TF-IDF Vectorization with a One-Vs-Rest Logistic Regression strategy.
* **Evaluation**: Evaluated using ROC-AUC curves and Confusion Matrices for each category (Weather, Mechanical, Pilot Error, etc.).
* **Performance**: Achieved high precision in identifying "Mechanical" and "Weather" related incidents.
