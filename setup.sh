#!/bin/bash
# ============================================================================
# DR Classification System - Linux/Mac Setup Script
# Installs all dependencies and prepares the environment
# ============================================================================

echo ""
echo "============================================================================"
echo "   DR Classification System - Demo Setup"
echo "============================================================================"
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "[ERROR] Python 3 is not installed!"
    echo ""
    echo "Please install Python 3.8+ from https://www.python.org/"
    exit 1
fi

echo "[1/5] Python detected..."
python3 --version

# Create virtual environment
echo ""
echo "[2/5] Creating virtual environment..."
if [ -d "venv" ]; then
    echo "Virtual environment already exists. Skipping..."
else
    python3 -m venv venv
    echo "Virtual environment created successfully!"
fi

# Activate virtual environment
echo ""
echo "[3/5] Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo ""
echo "[4/5] Upgrading pip..."
python -m pip install --upgrade pip

# Install dependencies
echo ""
echo "[5/5] Installing dependencies..."
echo "This may take 5-10 minutes on first run..."
echo ""

pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install streamlit pandas numpy matplotlib seaborn scikit-learn
pip install pillow opencv-python plotly tqdm jupyter ipykernel

echo ""
echo "============================================================================"
echo "   Setup Complete!"
echo "============================================================================"
echo ""
echo "Next steps:"
echo "  1. Run Streamlit App:  ./run_app.sh"
echo "  2. Open Jupyter:       jupyter notebook"
echo ""
echo "For detailed instructions, see Documentation/START_HERE.md"
echo ""
