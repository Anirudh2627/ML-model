# TV Purchase Prediction - ML Dashboard

Predict whether customers will purchase a TV based on age and salary using machine learning.

## Project Overview

This project provides a complete machine learning workflow with an interactive web dashboard for:
- **Data Management**: Load, clean, and preprocess customer data
- **Model Training**: Train and tune three ML models (Logistic Regression, Decision Tree, Random Forest)
- **Model Evaluation**: View comprehensive performance metrics, confusion matrices, and ROC curves
- **Predictions**: Make predictions for new customers with confidence scores

## Features

✨ **Key Capabilities:**
- **Data Loading & Cleaning**: Automatically removes invalid values and outliers using IQR method
- **Train-Test Splitting**: Configurable data split with stratification
- **GridSearchCV Tuning**: Automatic hyperparameter optimization for all models
- **Comprehensive Metrics**: Accuracy, Precision, Recall, F1-Score, ROC-AUC
- **Visual Analysis**: ROC curves, confusion matrices, and feature importance charts
- **Real-time Predictions**: Make instant predictions for individual customers
- **Interactive Dashboard**: Modern, responsive web interface

## Project Structure

```
.
├── app.py                 # Flask backend application
├── ml.py                  # Original ML script
├── templates/
│   └── index.html         # Interactive dashboard UI
├── dataset.csv            # Sample dataset
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Installation

1. **Install Dependencies**
```bash
pip install -r requirements.txt
```

2. **Run the Application**
```bash
python app.py
```

3. **Access the Dashboard**
Open your browser and navigate to:
```
http://localhost:5000
```

## Usage Guide

### Step 1: Load Data
- Click **"Load Default Dataset"** to use the sample data
- Or upload a custom CSV file with columns: age, salary, bought_TV

### Step 2: Preprocess Data
- Adjust IQR multiplier to control outlier removal (1.5 is standard)
- Set test set size (typically 20-30%)
- Click **"Preprocess Data"**

### Step 3: Train Models
- Click **"Train Models"** to start hyperparameter tuning
- Models trained:
  - Logistic Regression (with StandardScaler)
  - Decision Tree Classifier
  - Random Forest Classifier

### Step 4: Evaluate Models
- Click **"Evaluate Models"** to see performance metrics
- View:
  - Accuracy, Precision, Recall, F1-Score, ROC-AUC
  - Confusion matrices
  - ROC curves
  - Feature importance/coefficients

### Step 5: Make Predictions
- Enter customer age and salary
- Click **"Predict"** to get predictions from all models
- View confidence scores and predictions

## Dashboard Sections

### 📥 Load Data
- Upload custom CSV or load default dataset
- View data statistics and distribution

### 🔧 Preprocessing
- Configure outlier detection parameters
- Split data into training and test sets
- View preprocessing logs

### 🤖 Model Training
- Tune three ML models using GridSearchCV
- View best hyperparameters and validation scores

### 📈 Model Evaluation
- Performance metrics for all models
- Confusion matrices
- ROC curves for model comparison

### 🔮 Predictions
- Input customer demographics
- Get predictions with confidence scores from all models

### 📊 Analysis Results
- **Metrics Tab**: Detailed performance metrics
- **ROC Curves Tab**: Visual comparison of models
- **Feature Importance Tab**: Feature coefficients and importances

## Dataset Format

Expected CSV columns:
- `age`: Customer age (numeric)
- `salary`: Customer salary (numeric)
- `bought_TV`: Purchase indicator (0 or 1)

## Technologies Used

- **Backend**: Flask, scikit-learn, pandas, numpy
- **Frontend**: HTML5, CSS3, JavaScript
- **ML Libraries**: scikit-learn, pandas, numpy, matplotlib
- **Visualization**: Matplotlib (backend), JavaScript (frontend)

## Model Details

### Logistic Regression
- Pipeline with StandardScaler for feature normalization
- Parameters tuned: C, penalty, solver
- Best for interpretability via coefficients

### Decision Tree Classifier
- Parameters tuned: max_depth, min_samples_split, min_samples_leaf
- Good baseline with feature importance

### Random Forest Classifier
- Ensemble of decision trees
- Parameters tuned: n_estimators, max_depth, min_samples_split
- Often provides best accuracy

## Performance Metrics

- **Accuracy**: Overall correctness of predictions
- **Precision**: Accuracy of positive predictions
- **Recall**: Coverage of actual positives
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Model's ability to distinguish classes

## API Endpoints

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/` | GET | Dashboard UI |
| `/api/load-data` | POST | Load dataset |
| `/api/preprocess` | POST | Preprocess data |
| `/api/train-models` | POST | Train ML models |
| `/api/evaluate-models` | POST | Evaluate on test set |
| `/api/feature-importance` | GET | Get model interpretability |
| `/api/predict` | POST | Make new predictions |
| `/api/data-summary` | GET | Data statistics |

## Tips for Best Results

1. **Data Quality**: Ensure input data has no missing values in key features
2. **Outlier Handling**: Adjust IQR multiplier based on your data distribution
3. **Train-Test Split**: Use 20-30% for test size to ensure reliable evaluation
4. **Model Selection**: Compare all three models using ROC-AUC for best generalization
5. **Feature Scaling**: Logistic Regression automatically scales features; others may benefit too

## Troubleshooting

**Models not training?**
- Ensure data is preprocessed first
- Check browser console for error messages

**Predictions not working?**
- Make sure models are trained and evaluated
- Verify input values are within reasonable ranges

**Data upload failing?**
- Ensure CSV has correct column names
- File should be less than 16 MB

## License

This project is provided as-is for educational purposes.
