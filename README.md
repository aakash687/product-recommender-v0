# AI Recommender System for E-commerce

## Overview

This project provides a ready-to-run AI-powered recommendation system for e-commerce products. It demonstrates two popular recommendation techniques:

1.  **Semantic Similarity:** Uses Sentence Transformers to find and recommend products with similar descriptions. This approach understands the *meaning* behind the text, going beyond simple keyword matching.

2.  **Neural Collaborative Filtering (NCF):** A deep learning-based method that learns from user-item interactions (ratings) to predict and recommend products that a user might like.

The project includes a sample dataset, a main script to train models and get recommendations, and an interactive Streamlit web app to explore the recommendations.

## Tech Stack

- Python 3.10+
- Pandas & NumPy for data manipulation
- Scikit-learn for similarity calculation and evaluation
- Sentence-transformers for semantic embeddings
- TensorFlow/Keras for the NCF model
- Streamlit for the interactive web app

## Installation

1.  **Clone the repository or download the project files.**

2.  **Create and activate a virtual environment (recommended):**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install the required libraries:**
    ```bash
    pip install -r requirements.txt
    ```

## How to Run

### 1. Run the Main Script

The `main.py` script trains the models, evaluates them, and prints sample recommendations to the console.

```bash
python main.py
```

This will output:
- The Root Mean Squared Error (RMSE) of the NCF model.
- Top 3 similar products for a sample item based on semantic search.
- Top 3 related products for a sample user based on collaborative filtering.

### 2. Run the Streamlit Web App

The `app.py` script launches an interactive web application where you can select a product and see its recommendations in real-time.

```bash
streamlit run app.py
```

Open your web browser and navigate to the local URL provided by Streamlit (usually `http://localhost:8501`).
