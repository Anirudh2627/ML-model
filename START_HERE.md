# 🚀 START HERE - TV Purchase Prediction Dashboard

Welcome! This guide will help you get started with the ML Dashboard in just 5 minutes.

## What is This?

A modern web dashboard for building machine learning models to predict customer TV purchases based on age and salary. It includes:
- Interactive data management
- Automatic model training & tuning
- Comprehensive model evaluation
- Real-time predictions
- Beautiful visualization dashboard

## ⚡ Quick Setup (5 minutes)

### Option 1: Automatic Setup (Recommended)
```bash
chmod +x run.sh
./run.sh
```
Then open: **http://localhost:5000**

### Option 2: Manual Setup
```bash
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
python app.py
```
Then open: **http://localhost:5000**

## 📚 Documentation Guide

### For Different Users:

**👤 First Time Users** → Read [QUICKSTART.md](QUICKSTART.md)
- 5-minute workflow guide
- Step-by-step instructions
- Example predictions

**👨‍💻 Developers** → Read [API_DOCUMENTATION.md](API_DOCUMENTATION.md)
- REST API endpoints
- cURL examples
- Python SDK examples
- Complete request/response formats

**🏗️ Technical Details** → Read [FRONTEND_SUMMARY.md](FRONTEND_SUMMARY.md)
- Architecture overview
- File structure
- Technology stack
- Performance notes
- Production deployment tips

**✨ Features List** → Read [FEATURES.md](FEATURES.md)
- Complete feature list (100+)
- UI capabilities
- API features
- Data processing features

**📖 Full Documentation** → Read [README.md](README.md)
- Complete project overview
- Installation instructions
- Usage guide
- Troubleshooting
- Tips for best results

## 🎯 Quick Workflow (5 Steps)

1. **Load Data** (30 sec)
   - Click "Load Default Dataset"
   - View statistics and distribution

2. **Preprocess** (1 min)
   - Configure outlier detection
   - Click "Preprocess Data"

3. **Train Models** (2-3 min)
   - Click "Train Models"
   - Watch the training logs

4. **Evaluate** (1 min)
   - Click "Evaluate Models"
   - View metrics and ROC curves

5. **Predict** (30 sec)
   - Enter age and salary
   - Get predictions from all models

## 🎨 What You'll See

The dashboard has 6 main sections:

| Section | Purpose |
|---------|---------|
| 📥 Load Data | Upload or load datasets |
| 🔧 Preprocessing | Clean and split data |
| 🤖 Model Training | Train ML models |
| 📈 Model Evaluation | View performance metrics |
| 🔮 Predictions | Make new predictions |
| 📊 Results | Visualizations & analysis |

## 🤖 Machine Learning Models

Three models are trained and compared:

1. **Logistic Regression** - Fast, interpretable, with coefficients
2. **Decision Tree** - Easy to understand, shows feature importance
3. **Random Forest** - Ensemble method, usually most accurate

All models are tuned automatically using GridSearchCV!

## 📊 Metrics You'll See

- **Accuracy**: Overall correctness (aim for 70%+)
- **Precision**: Accuracy of positive predictions
- **Recall**: Coverage of actual positives
- **F1-Score**: Balance of precision/recall
- **ROC-AUC**: Model discrimination ability (closer to 1 = better)

## 🔌 API Access

Want to use the models programmatically? All endpoints are available:

```bash
# Load data
curl -X POST http://localhost:5000/api/load-data

# Make prediction
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 35, "salary": 50000}'
```

See [API_DOCUMENTATION.md](API_DOCUMENTATION.md) for full details.

## 🐛 Troubleshooting

**"Address already in use"?**
- Edit `app.py` and change port from 5000 to 5001

**"Module not found"?**
- Make sure you activated the virtual environment:
  ```bash
  source venv/bin/activate
  ```

**"Training takes forever"?**
- The default data has 400 records. This is normal (2-3 min)

**"File upload failed"?**
- Ensure your CSV has columns: age, salary, bought_TV
- File must be less than 16 MB

See [QUICKSTART.md](QUICKSTART.md) for more troubleshooting.

## 📁 Project Files Explained

```
project/
├── app.py                  ← Flask backend (DO NOT EDIT for beginners)
├── ml.py                   ← Original ML script
├── templates/index.html    ← Dashboard UI
├── requirements.txt        ← Python packages
├── config.py              ← Configuration
├── run.sh                 ← Launch script
├── dataset.csv            ← Sample data
└── Documentation Files:
    ├── README.md              ← Full documentation
    ├── QUICKSTART.md          ← 5-minute guide
    ├── API_DOCUMENTATION.md   ← API reference
    ├── FEATURES.md            ← Feature list
    ├── FRONTEND_SUMMARY.md    ← Technical details
    └── START_HERE.md          ← This file
```

## 💡 Pro Tips

1. **Adjust Preprocessing**
   - Lower IQR multiplier = stricter outlier removal
   - Higher test size = more data for validation

2. **Compare Models**
   - Look at ROC curves to pick the best model
   - Check feature importance to understand predictions

3. **Try Different Inputs**
   - Young + Low salary = Unlikely to buy
   - Middle-aged + High salary = Likely to buy
   - Experiment to find the cutoff!

4. **Use the API**
   - Integrate with your own applications
   - Make batch predictions programmatically

## 🚀 Next Steps

1. **Run the app** using the setup instructions above
2. **Follow the workflow** in [QUICKSTART.md](QUICKSTART.md)
3. **Explore the API** using [API_DOCUMENTATION.md](API_DOCUMENTATION.md)
4. **Try custom data** by uploading your own CSV

## 📞 Need Help?

- **Dashboard not working?** → Check [QUICKSTART.md](QUICKSTART.md) Troubleshooting
- **Want to use the API?** → Read [API_DOCUMENTATION.md](API_DOCUMENTATION.md)
- **Need full details?** → See [README.md](README.md)
- **Want to understand code?** → Check [FRONTEND_SUMMARY.md](FRONTEND_SUMMARY.md)

## ⏱️ Time Estimates

| Task | Time |
|------|------|
| Installation | 2-5 min |
| Loading data | 30 sec |
| Preprocessing | 1 min |
| Training models | 2-3 min |
| Evaluation | 1 min |
| Making predictions | < 1 sec |
| **Total workflow** | **~7-10 min** |

## 🎓 What You'll Learn

- ✅ How machine learning models work
- ✅ How to prepare data for ML
- ✅ How to train and tune models
- ✅ How to evaluate model performance
- ✅ How to make predictions
- ✅ How to interpret model results

## 🎯 Common Use Cases

- **Business**: Predict which customers to target for TV sales
- **Education**: Learn how ML works in practice
- **Research**: Experiment with different model architectures
- **Portfolio**: Showcase ML skills with a professional dashboard

## ✨ Features Highlights

- 🎨 Beautiful, modern UI
- 📱 Responsive design (works on mobile!)
- ⚙️ Automatic hyperparameter tuning
- 📊 Rich visualizations
- 🔍 Feature importance analysis
- 🔮 Real-time predictions
- 📡 REST API for programmatic access
- 📚 Comprehensive documentation

## 🏁 Ready?

1. Run the setup command above
2. Open http://localhost:5000
3. Click "Load Default Dataset"
4. Follow the 5-step workflow

**Enjoy!** 🎉

---

**Questions or issues?** Check the documentation files listed above. They have detailed guides, troubleshooting, and examples.

**Want to learn more?** Visit [README.md](README.md) for the complete documentation.
