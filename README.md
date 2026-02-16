Predicting TV Purchase
 Dataset contains information about a group of customers, including features such as age, salary, and whether they purchased a TV. The dataset captures patterns of customer behavior and demographics that may influence purchasing decisions.
 develop a machine learning solution to predict whether a customer is likely to purchase a TV. The goal is to explore the data, understand the relationships between features, and build predictive models to classify customer behavior accurately.

📊 Project Overview

This project builds and compares multiple classification models to predict customer TV purchase behavior using:
Age
Salary
The objective is to:
Perform data cleaning and preprocessing
Remove outliers using IQR
Tune models using GridSearchCV
Compare performance using ROC-AUC
Interpret feature importance

🧠 Models Used
Logistic Regression (with StandardScaler)
Decision Tree Classifier
Random Forest Classifier
Hyperparameter tuning was performed using 5-fold Cross Validation with ROC-AUC as scoring metric.

🔬 Workflow
Data Cleaning
Removed invalid values
Converted columns to numeric
Dropped missing values
Outlier Removal (IQR Method)
Train-Test Split (Stratified)
Model Training with GridSearchCV

Evaluation Metrics:
Accuracy
Precision
Recall
F1-score
ROC-AUC
Feature Importance Analysis
ROC Curve Comparison


📊 Visualizations
ROC Curves Comparison
Confusion Matrices
Feature Importance Analysis

⚙️ Tech Stack
Python
Pandas
NumPy
Scikit-Learn
Matplotlib

🚀 Key Learnings
Importance of ROC-AUC in classification
Effect of scaling on Logistic Regression
Bias-variance tradeoff (Tree vs Forest)
Importance of stratified splitting
Feature importance interpretation

📌 Future Improvements
Add more customer features
Deploy using Streamlit
Add SHAP explainability
Convert to production API
