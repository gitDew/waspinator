#!/bin/bash
#
# Setup script for Velutina Classifier training environment
# Creates a Python virtual environment and installs dependencies
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_DIR="${SCRIPT_DIR}/venv"

echo "=============================================="
echo "Velutina Classifier - Environment Setup"
echo "=============================================="
echo

# Check Python version
PYTHON_CMD=""
if command -v python3 &> /dev/null; then
    PYTHON_CMD="python3"
elif command -v python &> /dev/null; then
    PYTHON_CMD="python"
else
    echo "ERROR: Python not found. Please install Python 3.8 or higher."
    exit 1
fi

PYTHON_VERSION=$($PYTHON_CMD -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
echo "Found Python: $PYTHON_CMD (version $PYTHON_VERSION)"

# Check if venv already exists
if [ -d "$VENV_DIR" ]; then
    echo
    read -p "Virtual environment already exists. Recreate? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        echo "Removing existing virtual environment..."
        rm -rf "$VENV_DIR"
    else
        echo "Using existing virtual environment."
        source "${VENV_DIR}/bin/activate"
        echo "Upgrading pip and installing dependencies..."
        pip install --upgrade pip
        pip install -r "${SCRIPT_DIR}/requirements.txt"
        echo
        echo "Setup complete! Virtual environment is active."
        echo "To activate later: source ${VENV_DIR}/bin/activate"
        exit 0
    fi
fi

# Create virtual environment
echo
echo "Creating virtual environment at: ${VENV_DIR}"
$PYTHON_CMD -m venv "$VENV_DIR"

# Activate venv
echo "Activating virtual environment..."
source "${VENV_DIR}/bin/activate"

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo
echo "Installing dependencies from requirements.txt..."
pip install -r "${SCRIPT_DIR}/requirements.txt"

# Verify installation
echo
echo "Verifying TensorFlow installation..."
python -c "import tensorflow as tf; print(f'TensorFlow version: {tf.__version__}')"

echo
echo "=============================================="
echo "Setup complete!"
echo "=============================================="
echo
echo "To activate the virtual environment:"
echo "  source ${VENV_DIR}/bin/activate"
echo
echo "To train the model:"
echo "  python train_velutina_classifier.py \\"
echo "      --velutina_train /path/to/velutina_train \\"
echo "      --velutina_val /path/to/velutina_val \\"
echo "      --other_train /path/to/other_train \\"
echo "      --other_val /path/to/other_val \\"
echo "      --output ./output"
echo
