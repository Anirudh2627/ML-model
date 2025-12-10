#!/bin/bash
# Startup script for TV Purchase Prediction ML Dashboard

set -e

echo "🚀 Starting TV Purchase Prediction Dashboard..."
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3.7 or higher."
    exit 1
fi

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "📦 Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "🔌 Activating virtual environment..."
source venv/bin/activate

# Install/upgrade dependencies
echo "📚 Installing dependencies..."
pip install --quiet --upgrade pip
pip install --quiet -r requirements.txt

# Check if dataset exists
if [ ! -f "dataset.csv" ]; then
    echo "⚠️  Warning: dataset.csv not found. The app will fail to load default data."
fi

# Start the Flask app
echo ""
echo "✅ Setup complete!"
echo ""
echo "🌐 Dashboard is starting on http://localhost:5000"
echo "📊 Open this URL in your browser to access the application"
echo ""
echo "Press Ctrl+C to stop the server"
echo ""

python app.py
