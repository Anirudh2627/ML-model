"""
Flask web application for TV Purchase Prediction using Machine Learning models.
Provides interactive model training, evaluation, and prediction capabilities.
"""

import os
import json
import pickle
import io
import base64
from datetime import datetime
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from flask import Flask, render_template, request, jsonify
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix
)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# Global variables to store data and models
state = {
    'df': None,
    'X_train': None,
    'X_test': None,
    'y_train': None,
    'y_test': None,
    'best_models': {},
    'metrics': {},
    'model_info': {},
    'training_log': [],
    'feature_columns': [],
    'target_column': None
}


def log_message(message):
    """Add a message to the training log"""
    timestamp = datetime.now().strftime("%H:%M:%S")
    state['training_log'].append(f"[{timestamp}] {message}")
    print(f"[{timestamp}] {message}")


def load_data_from_csv(file_path):
    """Load and preprocess data from CSV file"""
    try:
        if file_path == 'default':
            file_path = 'dataset.csv'
        
        raw = pd.read_csv(file_path, skiprows=1)
        raw.columns = ["index", "id", "age", "salary", "bought_TV"]
        df = raw.drop(columns=["index", "id"]).copy()
        
        # Clean numeric values
        df["age"] = pd.to_numeric(df["age"], errors="coerce")
        df["salary"] = pd.to_numeric(df["salary"], errors="coerce")
        df["bought_TV"] = pd.to_numeric(df["bought_TV"], errors="coerce").astype("Int64")
        
        # Remove NA values
        initial_rows = len(df)
        df = df.dropna().reset_index(drop=True)
        df["bought_TV"] = df["bought_TV"].astype(int)
        log_message(f"Removed {initial_rows - len(df)} rows with missing values")
        
        # Remove invalid values
        df = df[(df["age"] > 0) & (df["salary"] > 0)]
        log_message(f"Data shape after removing invalid values: {df.shape}")
        
        return df
    except Exception as e:
        log_message(f"Error loading data: {str(e)}")
        raise


def remove_outliers(df, col, iqr_multiplier=1.5):
    """Remove outliers using IQR method"""
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - iqr_multiplier * IQR
    upper = Q3 + iqr_multiplier * IQR
    initial_count = len(df)
    result = df[(df[col] >= lower) & (df[col] <= upper)]
    log_message(f"Removed {initial_count - len(result)} outliers from {col}")
    return result


def create_chart(fig):
    """Convert matplotlib figure to base64 PNG"""
    img = io.BytesIO()
    fig.savefig(img, format='png', bbox_inches='tight', dpi=100)
    img.seek(0)
    chart_data = base64.b64encode(img.getvalue()).decode()
    plt.close(fig)
    return chart_data


@app.route('/')
def index():
    """Render the main dashboard"""
    return render_template('index.html')


@app.route('/api/load-data', methods=['POST'])
def api_load_data():
    """Load data from uploaded file or default dataset"""
    try:
        state['training_log'] = []
        log_message("Starting data loading process...")
        
        if 'file' in request.files and request.files['file'].filename:
            file = request.files['file']
            file_path = f"temp_{datetime.now().timestamp()}.csv"
            file.save(file_path)
            df = load_data_from_csv(file_path)
            os.remove(file_path)
        else:
            df = load_data_from_csv('default')
        
        state['df'] = df
        state['feature_columns'] = ['age', 'salary']
        state['target_column'] = 'bought_TV'
        
        # Collect data statistics
        stats = {
            'shape': df.shape,
            'columns': df.columns.tolist(),
            'dtypes': df.dtypes.astype(str).to_dict(),
            'statistics': df.describe().to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'target_distribution': df['bought_TV'].value_counts().to_dict(),
            'training_log': state['training_log']
        }
        
        return jsonify({'success': True, 'data': stats})
    except Exception as e:
        log_message(f"Data loading error: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/preprocess', methods=['POST'])
def api_preprocess():
    """Preprocess data: remove outliers and split into train/test"""
    try:
        if state['df'] is None:
            return jsonify({'success': False, 'error': 'No data loaded'}), 400
        
        state['training_log'] = []
        log_message("Starting preprocessing...")
        
        data = request.json
        iqr_mult = data.get('iqr_multiplier', 1.5)
        test_size = data.get('test_size', 0.25)
        
        df = state['df'].copy()
        
        # Remove outliers
        initial_count = len(df)
        df = remove_outliers(df, "age", iqr_mult)
        df = remove_outliers(df, "salary", iqr_mult)
        log_message(f"Data shape after outlier removal: {df.shape}")
        
        # Prepare features and target
        X = df[['age', 'salary']].values
        y = df['bought_TV'].values
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=42, stratify=y
        )
        
        state['X_train'] = X_train
        state['X_test'] = X_test
        state['y_train'] = y_train
        state['y_test'] = y_test
        
        log_message(f"Train set size: {X_train.shape[0]}, Test set size: {X_test.shape[0]}")
        
        return jsonify({
            'success': True,
            'data': {
                'train_size': X_train.shape[0],
                'test_size': X_test.shape[0],
                'train_ratio': f"{(len(y_train)/len(y))*100:.1f}%",
                'target_distribution_train': {
                    'No': int((y_train == 0).sum()),
                    'Yes': int((y_train == 1).sum())
                },
                'target_distribution_test': {
                    'No': int((y_test == 0).sum()),
                    'Yes': int((y_test == 1).sum())
                },
                'training_log': state['training_log']
            }
        })
    except Exception as e:
        log_message(f"Preprocessing error: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/train-models', methods=['POST'])
def api_train_models():
    """Train and tune ML models"""
    try:
        if state['X_train'] is None:
            return jsonify({'success': False, 'error': 'No preprocessed data'}), 400
        
        state['training_log'] = []
        log_message("Starting model training and tuning...")
        
        X_train = state['X_train']
        y_train = state['y_train']
        
        param_grids = {
            "LogisticRegression": {
                "clf__C": [0.01, 0.1, 1, 10],
                "clf__penalty": ["l2"],
                "clf__solver": ["lbfgs", "liblinear"]
            },
            "DecisionTree": {
                "max_depth": [3, 5, 10, None],
                "min_samples_split": [2, 5, 10],
                "min_samples_leaf": [1, 2, 5]
            },
            "RandomForest": {
                "n_estimators": [100, 300, 500],
                "max_depth": [5, 10, None],
                "min_samples_split": [2, 5],
                "min_samples_leaf": [1, 2]
            }
        }
        
        models = {
            "LogisticRegression": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000))
            ]),
            "DecisionTree": DecisionTreeClassifier(random_state=42),
            "RandomForest": RandomForestClassifier(random_state=42)
        }
        
        state['best_models'] = {}
        state['model_info'] = {}
        
        for name, model in models.items():
            log_message(f"Tuning {name}...")
            grid = GridSearchCV(model, param_grids[name], cv=5, scoring="roc_auc", n_jobs=-1)
            grid.fit(X_train, y_train)
            state['best_models'][name] = grid.best_estimator_
            state['model_info'][name] = {
                'best_params': grid.best_params_,
                'best_score': float(grid.best_score_)
            }
            log_message(f"{name} - Best ROC-AUC: {grid.best_score_:.4f}")
        
        log_message("Model training completed successfully!")
        
        return jsonify({
            'success': True,
            'data': {
                'model_info': state['model_info'],
                'training_log': state['training_log']
            }
        })
    except Exception as e:
        log_message(f"Training error: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/evaluate-models', methods=['POST'])
def api_evaluate_models():
    """Evaluate trained models on test set"""
    try:
        if not state['best_models']:
            return jsonify({'success': False, 'error': 'No trained models'}), 400
        
        state['training_log'] = []
        log_message("Evaluating models on test set...")
        
        X_test = state['X_test']
        y_test = state['y_test']
        
        state['metrics'] = {}
        roc_data = {}
        
        for name, model in state['best_models'].items():
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else np.zeros_like(y_pred)
            
            metrics = {
                'accuracy': float(accuracy_score(y_test, y_pred)),
                'precision': float(precision_score(y_test, y_pred, zero_division=0)),
                'recall': float(recall_score(y_test, y_pred, zero_division=0)),
                'f1': float(f1_score(y_test, y_pred, zero_division=0)),
                'roc_auc': float(roc_auc_score(y_test, y_proba))
            }
            
            state['metrics'][name] = metrics
            
            fpr, tpr, _ = roc_curve(y_test, y_proba)
            roc_data[name] = {'fpr': fpr.tolist(), 'tpr': tpr.tolist()}
            
            cm = confusion_matrix(y_test, y_pred)
            state['metrics'][name]['confusion_matrix'] = cm.tolist()
            
            log_message(f"{name} - Accuracy: {metrics['accuracy']:.4f}, ROC-AUC: {metrics['roc_auc']:.4f}")
        
        # Generate ROC Curves Chart
        fig, ax = plt.subplots(figsize=(8, 6))
        for name, data in roc_data.items():
            ax.plot(data['fpr'], data['tpr'], label=name, linewidth=2)
        ax.plot([0, 1], [0, 1], linestyle="--", color='gray', label='Random')
        ax.set_title("ROC Curves (Tuned Models)", fontsize=14, fontweight='bold')
        ax.set_xlabel("False Positive Rate", fontsize=12)
        ax.set_ylabel("True Positive Rate", fontsize=12)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        roc_chart = create_chart(fig)
        
        log_message("Model evaluation completed!")
        
        return jsonify({
            'success': True,
            'data': {
                'metrics': state['metrics'],
                'roc_chart': roc_chart,
                'training_log': state['training_log']
            }
        })
    except Exception as e:
        log_message(f"Evaluation error: {str(e)}")
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/feature-importance', methods=['GET'])
def api_feature_importance():
    """Get feature importance/coefficients from trained models"""
    try:
        if not state['best_models']:
            return jsonify({'success': False, 'error': 'No trained models'}), 400
        
        importance_data = {}
        
        # Logistic Regression Coefficients
        if 'LogisticRegression' in state['best_models']:
            lr = state['best_models']["LogisticRegression"].named_steps["clf"]
            importance_data['LogisticRegression'] = {
                'type': 'Coefficients',
                'features': ['age', 'salary'],
                'values': [float(coef) for coef in lr.coef_[0]],
                'intercept': float(lr.intercept_[0])
            }
        
        # Decision Tree & Random Forest Feature Importances
        for name in ["DecisionTree", "RandomForest"]:
            if name in state['best_models']:
                model = state['best_models'][name]
                importance_data[name] = {
                    'type': 'Feature Importance',
                    'features': ['age', 'salary'],
                    'values': [float(imp) for imp in model.feature_importances_]
                }
        
        return jsonify({'success': True, 'data': importance_data})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """Make predictions on new data"""
    try:
        if not state['best_models']:
            return jsonify({'success': False, 'error': 'No trained models'}), 400
        
        data = request.json
        age = float(data.get('age'))
        salary = float(data.get('salary'))
        
        X_new = np.array([[age, salary]])
        
        predictions = {}
        for name, model in state['best_models'].items():
            pred_class = int(model.predict(X_new)[0])
            pred_proba = model.predict_proba(X_new)[0] if hasattr(model, "predict_proba") else None
            
            predictions[name] = {
                'prediction': 'Will buy TV' if pred_class == 1 else 'Will not buy TV',
                'confidence': float(pred_proba[pred_class]) if pred_proba is not None else None
            }
        
        return jsonify({'success': True, 'data': predictions})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


@app.route('/api/data-summary', methods=['GET'])
def api_data_summary():
    """Get summary statistics of loaded data"""
    try:
        if state['df'] is None:
            return jsonify({'success': False, 'error': 'No data loaded'}), 400
        
        df = state['df']
        summary = {
            'total_records': len(df),
            'age_stats': {
                'min': float(df['age'].min()),
                'max': float(df['age'].max()),
                'mean': float(df['age'].mean()),
                'median': float(df['age'].median())
            },
            'salary_stats': {
                'min': float(df['salary'].min()),
                'max': float(df['salary'].max()),
                'mean': float(df['salary'].mean()),
                'median': float(df['salary'].median())
            },
            'target_distribution': {
                'bought': int((df['bought_TV'] == 1).sum()),
                'not_bought': int((df['bought_TV'] == 0).sum()),
                'percentage_bought': float((df['bought_TV'] == 1).mean() * 100)
            }
        }
        
        return jsonify({'success': True, 'data': summary})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400


if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
