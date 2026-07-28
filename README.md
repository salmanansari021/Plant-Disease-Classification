# Plant Disease Classification using K-Nearest Neighbors (KNN)

## Project Overview

This project predicts whether a plant is Healthy or Diseased using environmental features and the K-Nearest Neighbors (KNN) machine learning algorithm.

## Features

- KNN Classification
- Data Preprocessing
- StandardScaler
- Model Evaluation
- Streamlit Web Application

## Technologies

- Python
- Scikit-learn
- Pandas
- NumPy
- Streamlit
- Joblib

## Dataset Features

- Temperature
- Humidity
- Rainfall
- Soil pH

**Target**

- Healthy
- Diseased

## Project Structure

```text
data/
models/
results/
src/
app.py
requirements.txt
README.md
```

## Run

Install packages

```bash
pip install -r requirements.txt
```

Train the model

```bash
python src/train.py
```

Run the Streamlit application

```bash
streamlit run app.py
```

## Model

- **Algorithm:** K-Nearest Neighbors (KNN)
- **Accuracy:** 83.45%

## Author

**Salman Ansari**

BSc (Hons) Computer Science with Artificial Intelligence
