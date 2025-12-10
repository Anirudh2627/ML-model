# API Documentation - TV Purchase Prediction Dashboard

## Overview

The API provides RESTful endpoints for managing the machine learning workflow, including data loading, preprocessing, model training, evaluation, and making predictions.

## Base URL

```
http://localhost:5000/api
```

## Content Type

All requests should use `Content-Type: application/json` unless specified otherwise.

---

## Endpoints

### 1. Load Data

**Endpoint:** `POST /api/load-data`

**Description:** Load data from the default dataset or upload a custom CSV file.

**Request Format:**

Option A: Load default dataset
```bash
curl -X POST http://localhost:5000/api/load-data
```

Option B: Upload custom CSV file
```bash
curl -X POST http://localhost:5000/api/load-data \
  -F "file=@yourfile.csv"
```

**Request Body:**
- `file` (optional): CSV file with columns `age`, `salary`, `bought_TV`

**Response:**
```json
{
  "success": true,
  "data": {
    "shape": [400, 3],
    "columns": ["age", "salary", "bought_TV"],
    "dtypes": {
      "age": "float64",
      "salary": "float64",
      "bought_TV": "int64"
    },
    "statistics": {...},
    "missing_values": {...},
    "target_distribution": {
      "0": 200,
      "1": 200
    },
    "training_log": [
      "[12:30:45] Data loaded successfully"
    ]
  }
}
```

**Status Codes:**
- `200 OK`: Data loaded successfully
- `400 Bad Request`: Invalid file format or missing required columns

---

### 2. Preprocess Data

**Endpoint:** `POST /api/preprocess`

**Description:** Clean data, remove outliers, and split into train/test sets.

**Request Body:**
```json
{
  "iqr_multiplier": 1.5,
  "test_size": 0.25
}
```

**Parameters:**
- `iqr_multiplier` (float, optional): IQR multiplier for outlier detection (default: 1.5)
- `test_size` (float, optional): Test set proportion (default: 0.25)

**Example Request:**
```bash
curl -X POST http://localhost:5000/api/preprocess \
  -H "Content-Type: application/json" \
  -d '{
    "iqr_multiplier": 1.5,
    "test_size": 0.25
  }'
```

**Response:**
```json
{
  "success": true,
  "data": {
    "train_size": 300,
    "test_size": 100,
    "train_ratio": "75.0%",
    "target_distribution_train": {
      "No": 150,
      "Yes": 150
    },
    "target_distribution_test": {
      "No": 50,
      "Yes": 50
    },
    "training_log": [
      "[12:30:50] Starting preprocessing...",
      "[12:30:51] Removed 5 outliers from age"
    ]
  }
}
```

**Status Codes:**
- `200 OK`: Preprocessing completed successfully
- `400 Bad Request`: No data loaded or invalid parameters

---

### 3. Train Models

**Endpoint:** `POST /api/train-models`

**Description:** Train and tune three ML models using GridSearchCV.

**Request:**
```bash
curl -X POST http://localhost:5000/api/train-models
```

**Response:**
```json
{
  "success": true,
  "data": {
    "model_info": {
      "LogisticRegression": {
        "best_params": {
          "clf__C": 1,
          "clf__penalty": "l2",
          "clf__solver": "lbfgs"
        },
        "best_score": 0.8523
      },
      "DecisionTree": {
        "best_params": {
          "max_depth": 5,
          "min_samples_leaf": 2,
          "min_samples_split": 5
        },
        "best_score": 0.8401
      },
      "RandomForest": {
        "best_params": {
          "max_depth": 10,
          "min_samples_leaf": 1,
          "min_samples_split": 2,
          "n_estimators": 300
        },
        "best_score": 0.8634
      }
    },
    "training_log": [
      "[12:31:00] Starting model training and tuning...",
      "[12:31:05] Tuning LogisticRegression..."
    ]
  }
}
```

**Status Codes:**
- `200 OK`: Models trained successfully
- `400 Bad Request`: No preprocessed data available

---

### 4. Evaluate Models

**Endpoint:** `POST /api/evaluate-models`

**Description:** Evaluate trained models on the test set.

**Request:**
```bash
curl -X POST http://localhost:5000/api/evaluate-models
```

**Response:**
```json
{
  "success": true,
  "data": {
    "metrics": {
      "LogisticRegression": {
        "accuracy": 0.85,
        "precision": 0.82,
        "recall": 0.88,
        "f1": 0.85,
        "roc_auc": 0.89,
        "confusion_matrix": [
          [40, 8],
          [5, 47]
        ]
      },
      "DecisionTree": {
        "accuracy": 0.83,
        "precision": 0.81,
        "recall": 0.86,
        "f1": 0.83,
        "roc_auc": 0.84,
        "confusion_matrix": [
          [38, 10],
          [6, 46]
        ]
      },
      "RandomForest": {
        "accuracy": 0.87,
        "precision": 0.86,
        "recall": 0.89,
        "f1": 0.87,
        "roc_auc": 0.91,
        "confusion_matrix": [
          [42, 6],
          [4, 48]
        ]
      }
    },
    "roc_chart": "iVBORw0KGgoAAAA...",
    "training_log": [
      "[12:32:00] Evaluating models on test set..."
    ]
  }
}
```

**Response Fields:**
- `metrics`: Dictionary with metrics for each model
- `roc_chart`: Base64 encoded PNG image of ROC curves
- `training_log`: List of log messages

**Metric Details:**
- `accuracy`: (TP + TN) / (TP + TN + FP + FN)
- `precision`: TP / (TP + FP)
- `recall`: TP / (TP + FN)
- `f1`: 2 × (precision × recall) / (precision + recall)
- `roc_auc`: Area under ROC curve
- `confusion_matrix`: [[TN, FP], [FN, TP]]

**Status Codes:**
- `200 OK`: Models evaluated successfully
- `400 Bad Request`: No trained models available

---

### 5. Feature Importance

**Endpoint:** `GET /api/feature-importance`

**Description:** Get feature importance scores or coefficients from trained models.

**Request:**
```bash
curl -X GET http://localhost:5000/api/feature-importance
```

**Response:**
```json
{
  "success": true,
  "data": {
    "LogisticRegression": {
      "type": "Coefficients",
      "features": ["age", "salary"],
      "values": [0.0234, -0.0000512],
      "intercept": -1.2345
    },
    "DecisionTree": {
      "type": "Feature Importance",
      "features": ["age", "salary"],
      "values": [0.65, 0.35]
    },
    "RandomForest": {
      "type": "Feature Importance",
      "features": ["age", "salary"],
      "values": [0.58, 0.42]
    }
  }
}
```

**Response Fields:**
- `type`: "Coefficients" for Logistic Regression, "Feature Importance" for tree models
- `features`: List of feature names
- `values`: Importance/coefficient values
- `intercept`: Only present for Logistic Regression

**Status Codes:**
- `200 OK`: Feature importance retrieved successfully
- `400 Bad Request`: No trained models available

---

### 6. Make Predictions

**Endpoint:** `POST /api/predict`

**Description:** Make predictions for a new customer.

**Request Body:**
```json
{
  "age": 35,
  "salary": 50000
}
```

**Parameters:**
- `age` (float): Customer age in years
- `salary` (float): Customer annual salary

**Example Request:**
```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 35,
    "salary": 50000
  }'
```

**Response:**
```json
{
  "success": true,
  "data": {
    "LogisticRegression": {
      "prediction": "Will buy TV",
      "confidence": 0.72
    },
    "DecisionTree": {
      "prediction": "Will buy TV",
      "confidence": 1.0
    },
    "RandomForest": {
      "prediction": "Will not buy TV",
      "confidence": 0.68
    }
  }
}
```

**Response Fields:**
- `prediction`: "Will buy TV" or "Will not buy TV"
- `confidence`: Probability of the predicted class (0-1)

**Status Codes:**
- `200 OK`: Prediction made successfully
- `400 Bad Request`: No trained models or invalid parameters

---

### 7. Data Summary

**Endpoint:** `GET /api/data-summary`

**Description:** Get summary statistics of the loaded data.

**Request:**
```bash
curl -X GET http://localhost:5000/api/data-summary
```

**Response:**
```json
{
  "success": true,
  "data": {
    "total_records": 400,
    "age_stats": {
      "min": 18,
      "max": 85,
      "mean": 42.5,
      "median": 42
    },
    "salary_stats": {
      "min": 15000,
      "max": 150000,
      "mean": 65320,
      "median": 62500
    },
    "target_distribution": {
      "bought": 200,
      "not_bought": 200,
      "percentage_bought": 50.0
    }
  }
}
```

**Status Codes:**
- `200 OK`: Summary retrieved successfully
- `400 Bad Request`: No data loaded

---

## Complete Workflow Example

Here's a complete example of using the API:

```bash
#!/bin/bash
BASE_URL="http://localhost:5000/api"

# 1. Load data
echo "Loading data..."
curl -X POST $BASE_URL/load-data

# 2. Preprocess
echo "Preprocessing..."
curl -X POST $BASE_URL/preprocess \
  -H "Content-Type: application/json" \
  -d '{"iqr_multiplier": 1.5, "test_size": 0.25}'

# 3. Train models
echo "Training models..."
curl -X POST $BASE_URL/train-models

# 4. Evaluate
echo "Evaluating models..."
curl -X POST $BASE_URL/evaluate-models

# 5. Get feature importance
echo "Getting feature importance..."
curl -X GET $BASE_URL/feature-importance

# 6. Make prediction
echo "Making prediction..."
curl -X POST $BASE_URL/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 35, "salary": 50000}'
```

---

## Error Handling

All error responses follow this format:

```json
{
  "success": false,
  "error": "Error message describing what went wrong"
}
```

**Common Error Status Codes:**
- `400 Bad Request`: Invalid parameters or missing required data
- `500 Internal Server Error`: Server-side error (check logs)

---

## Notes

1. **State Management**: The API maintains state in memory. All data and models are stored per session.
2. **Sequential Requirements**: Endpoints must be called in order:
   - Load Data → Preprocess → Train Models → Evaluate → Predict
3. **File Size Limit**: Maximum upload file size is 16 MB
4. **CSV Format**: Custom CSV files must have columns: `age`, `salary`, `bought_TV`
5. **Performance**: Training and evaluation can take time depending on data size and model complexity

---

## Python SDK Example

```python
import requests
import json

BASE_URL = "http://localhost:5000/api"

# Load data
response = requests.post(f"{BASE_URL}/load-data")
print(response.json())

# Preprocess
response = requests.post(f"{BASE_URL}/preprocess", json={
    "iqr_multiplier": 1.5,
    "test_size": 0.25
})
print(response.json())

# Train models
response = requests.post(f"{BASE_URL}/train-models")
print(response.json())

# Evaluate models
response = requests.post(f"{BASE_URL}/evaluate-models")
print(response.json())

# Make prediction
response = requests.post(f"{BASE_URL}/predict", json={
    "age": 35,
    "salary": 50000
})
predictions = response.json()
print(predictions)
```

---

## Rate Limiting

Currently, there is no rate limiting implemented. For production deployment, consider implementing rate limiting to protect the API from abuse.

---

## CORS

CORS is currently not enabled. To enable CORS, install `flask-cors` and modify `app.py`:

```python
from flask_cors import CORS
CORS(app)
```
