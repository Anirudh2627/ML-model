# Quick Start Guide

Get up and running with the TV Purchase Prediction Dashboard in 5 minutes!

## Prerequisites

- Python 3.7 or higher
- pip (Python package manager)

## Installation

### Option 1: Using the Run Script (Recommended)

```bash
# Make the script executable
chmod +x run.sh

# Run it
./run.sh
```

The script will:
1. Create a virtual environment
2. Install all dependencies
3. Start the Flask app

### Option 2: Manual Installation

```bash
# Create virtual environment
python3 -m venv venv

# Activate it
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the app
python app.py
```

## Access the Dashboard

Once the app is running, open your browser and go to:

```
http://localhost:5000
```

You should see the dashboard with sections for:
- 📥 Load Data
- 🔧 Preprocessing
- 🤖 Model Training
- 📈 Model Evaluation
- 🔮 Make Predictions
- 📊 Analysis Results

## Basic Workflow (5 Steps)

### Step 1: Load Data (30 seconds)
Click **"Load Default Dataset"** to load the sample TV purchase data.
- **What it does**: Loads 400 customer records with age, salary, and purchase history

### Step 2: Preprocess (1 minute)
Click **"Preprocess Data"** to clean the data and split into train/test sets.
- **What it does**: 
  - Removes outliers using the IQR method
  - Splits data: 75% training, 25% testing
  - Preserves class balance

### Step 3: Train Models (2-3 minutes)
Click **"Train Models"** to tune 3 different ML models.
- **What it does**:
  - Trains Logistic Regression with feature scaling
  - Trains Decision Tree Classifier
  - Trains Random Forest Classifier
  - Uses GridSearchCV to find best hyperparameters

### Step 4: Evaluate (1 minute)
Click **"Evaluate Models"** to see how well each model performs.
- **What it does**:
  - Calculates accuracy, precision, recall, F1-score, ROC-AUC
  - Shows confusion matrices
  - Generates ROC curves
  - Shows feature importance

### Step 5: Make Predictions (30 seconds)
Enter a customer's age and salary, then click **"Predict"**.
- **What it does**:
  - All 3 models make a prediction
  - Shows confidence for each model
  - Tells you if the customer will likely buy a TV

## Example Predictions

Try these to see different outcomes:

| Age | Salary | Expected |
|-----|--------|----------|
| 25 | 30000 | Unlikely to buy |
| 45 | 80000 | Likely to buy |
| 55 | 100000 | Likely to buy |
| 35 | 50000 | Mixed results |

## Tips & Tricks

### 💡 Customizing Parameters

**Before preprocessing**, you can adjust:
- **IQR Multiplier**: Controls outlier detection (1.5 is standard, increase for stricter filtering)
- **Test Size**: Controls train/test split percentage (25% is good default)

### 📊 Understanding the Metrics

- **Accuracy**: Overall correctness (aim for 70%+)
- **ROC-AUC**: Model discrimination ability (closer to 1.0 is better)
- **Precision**: Accuracy of positive predictions
- **Recall**: Coverage of actual positives
- **F1-Score**: Balance between precision and recall

### 🎯 Model Comparison

Look at the **ROC Curves** tab to compare models:
- Higher curves = better model
- Diagonal line = random guessing
- Area under curve (AUC) score shown in metrics

### 📈 Feature Importance

Check which features matter most:
- **Logistic Regression**: Shows coefficients (positive = increases purchase likelihood)
- **Decision Tree & Random Forest**: Show importance scores (higher = more important)

## Uploading Custom Data

1. Click the file input in "Load Data" section
2. Select your CSV file
3. Click **"Load Custom Data"**

**CSV Format Required:**
```
age,salary,bought_TV
35,50000,1
42,65000,0
...
```

## Troubleshooting

### Port Already in Use
If port 5000 is already in use, edit `app.py`:
```python
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5001)  # Change to 5001
```

### Module Not Found
Make sure you activated the virtual environment:
```bash
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows
```

### Permission Denied (run.sh)
```bash
chmod +x run.sh
```

### Out of Memory
If training takes too long or crashes, the data might be too large. Try:
1. Using a smaller dataset
2. Reducing the number of CV folds in `app.py`

## Next Steps

### 📚 Learn More
- Read [API_DOCUMENTATION.md](API_DOCUMENTATION.md) for detailed API usage
- Check [README.md](README.md) for complete documentation
- Review the original [ml.py](ml.py) for ML implementation details

### 🚀 Advanced Usage
- **Integrate with other apps**: Use the API endpoints
- **Batch predictions**: Call `/api/predict` programmatically
- **Export results**: Screenshot or save the ROC curves and metrics

### 💾 Save Your Work
Models and data are stored in memory during the session. To persist:
- Take screenshots of results
- Save the metrics as JSON (currently shown in browser)
- Run the complete workflow regularly

## Common Questions

**Q: Can I upload my own dataset?**
A: Yes! As long as it has columns: age, salary, bought_TV

**Q: How long does training take?**
A: Usually 2-3 minutes for 400 records with default parameters

**Q: Can I use this in production?**
A: The dashboard is great for analysis. For production, consider:
- Saving trained models to disk
- Adding authentication
- Setting up monitoring
- Using a production WSGI server (gunicorn, etc.)

**Q: What if I want to retrain?**
A: Just reload the page or run through the workflow again

**Q: Can I download the trained models?**
A: Currently, models are stored in memory. For saving, you'd need to modify the app to use pickle or joblib

---

## Quick API Example

Want to use the API directly? Try this:

```bash
# Load data
curl -X POST http://localhost:5000/api/load-data

# Make a prediction
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 35, "salary": 50000}'
```

---

## Performance Tips

- **Faster training**: Reduce grid search parameters in `app.py`
- **Larger datasets**: Increase CV folds for better validation
- **Better accuracy**: Get more training data (current: 400 records)

---

Enjoy using the TV Purchase Prediction Dashboard! 🎉
