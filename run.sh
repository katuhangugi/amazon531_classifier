#!/bin/bash

# Amazon-531 Classifier Runner Script

set -e  # Exit on error

DATA_DIR="./data"
OUTPUT_DIR="./models"
VENV_DIR="venv"
export HF_HUB_OFFLINE=1

# 1. Environment Setup
setup_env() {
    echo "Checking environment..."
    
    if [ ! -d "$VENV_DIR" ] || [ ! -f "$VENV_DIR/bin/pip" ]; then
        echo "Virtual environment missing or broken. Creating..."
        rm -rf "$VENV_DIR"
        
        # Check for python3-venv
        if ! dpkg -s python3-venv >/dev/null 2>&1; then
            echo "Installing python3-venv (requires sudo)..."
            sudo apt update && sudo apt install -y python3-venv
        fi
        
        python3 -m venv "$VENV_DIR"
        echo "Virtual environment created."
    fi

    # Activate
    source "$VENV_DIR/bin/activate"
    
    # Install dependencies
    echo "Installing dependencies..."
    pip install -r requirements.txt
}

# 2. Main Training Loop
train() {
    echo "Starting training..."
    python main.py train \
        --data_data_dir "$DATA_DIR" \
        --output_output_dir "$OUTPUT_DIR" \
        --training_num_epochs 10 \
        --training_batch_size 16 \
        --training_use_amp
}

# 3. Prediction Example
predict() {
    if [ ! -f "$OUTPUT_DIR/best_model.pt" ]; then
        echo "No model found at $OUTPUT_DIR/best_model.pt. Train first."
        exit 1
    fi
    
    echo "Running simple prediction..."
    python main.py predict \
        --predict_model_path "$OUTPUT_DIR/best_model.pt" \
        --predict_text "This shampoo leaves my hair very soft."
}

# Main Dispatch
case "$1" in
    setup)
        setup_env
        ;;
    train)
        setup_env
        train
        ;;
    predict)
        setup_env
        predict
        ;;
    *)
        echo "Usage: $0 {setup|train|predict}"
        echo "  setup   : Setup virtual environment and install dependencies"
        echo "  train   : Setup env and run training"
        echo "  predict : Setup env and run example prediction"
        echo "Defaulting to 'train'..."
        setup_env
        train
        ;;
esac
