# Amazon Reviews Sentiment Analysis with RNN Deep Learning Pipeline

## 📋 Project Overview

This project implements a comprehensive **Deep Learning Pipeline** for sentiment analysis of Amazon product reviews using Recurrent Neural Networks (RNN). The pipeline processes large-scale text data, performs advanced preprocessing, and trains a robust RNN model to classify reviews as positive or negative with high accuracy.

## 🎯 Problem Statement

Sentiment analysis is crucial for understanding customer satisfaction and product perception. This pipeline addresses the challenge of processing and analyzing millions of Amazon product reviews to extract meaningful sentiment insights using state-of-the-art deep learning techniques.

## 🏗️ Architecture Overview

### Model Architecture

The pipeline employs a **Sequential RNN Architecture** with the following components:

```
Input Layer (Text) 
    ↓
Embedding Layer (100 dimensions)
    ↓
SimpleRNN Layer (64 units)
    ↓
Dropout Layer (0.5)
    ↓
Dense Layer (32 units, ReLU activation)
    ↓
Dropout Layer (0.5)
    ↓
Output Layer (1 unit, Sigmoid activation)
```

### Key Architectural Features:

- **Embedding Layer**: Converts text tokens to 100-dimensional dense vectors
- **SimpleRNN**: Captures sequential dependencies in text with 64 hidden units
- **Dropout Layers**: Prevents overfitting with 50% dropout rate
- **Dense Layers**: Non-linear transformations for feature learning
- **Sigmoid Activation**: Binary classification output (0-1 probability)

## 📊 Dataset Information

### Dataset Requirements

The pipeline requires an Amazon reviews dataset with the following structure:

**Training Data (`train.csv`):**
- `label`: Sentiment label (1 = Positive, 2 = Negative)
- `title`: Product title (optional)
- `review`: Review text content

**Test Data (`test.csv`):**
- Same structure as training data

### Dataset Statistics

- **Training Set**: 3,600,000 reviews
- **Test Set**: 400,000 reviews
- **Class Distribution**: Balanced (50% positive, 50% negative)
- **Average Review Length**: Variable (processed to max 200 tokens)

### Dataset Link

**⚠️ IMPORTANT: Dataset Access Required**

To use this pipeline, you need to obtain the Amazon reviews dataset. The dataset should be placed in the following structure:

```
project_root/
├── data/
│   ├── train.csv
│   └── test.csv
├── models/
├── notebooks/
└── README.md
```

**Dataset Source**: [Amazon Reviews Dataset](https://www.kaggle.com/datasets/kritanjalijain/amazon-reviews) - Please download and place in the `data/` directory.

## 📈 Performance Results

### Model Performance Metrics

- **Test Accuracy**: 88.70%
- **Test Loss**: 0.2733
- **Precision**: 89% (both classes)
- **Recall**: 89% (both classes)
- **F1-Score**: 89% (both classes)

### Training Progress

| Epoch | Training Accuracy | Validation Accuracy | Training Loss | Validation Loss |
|-------|------------------|-------------------|---------------|-----------------|
| 1     | 83.00%          | 86.79%           | 0.3812       | 0.3112         |
| 2     | 87.60%          | 88.35%           | 0.3058       | 0.2812         |
| 3     | 88.66%          | 88.64%           | 0.2839       | 0.2726         |
| 4     | 89.40%          | 88.85%           | 0.2689       | 0.2693         |
| 5     | 89.88%          | 88.71%           | 0.2587       | 0.2737         |

## 🛠️ Installation and Setup

### Prerequisites

- Python 3.8+
- TensorFlow 2.x
- CUDA-compatible GPU (recommended for faster training)

### Environment Setup

1. **Clone the repository:**
```bash
git clone https://github.com/Pradeesh1108/rnn-sentiment-analysis.git
cd rnn-model
```

2. **Create virtual environment:**
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

## 🚀 Usage Instructions

### 1. Data Preparation

Place your dataset files in the `data/` directory:
```
data/
├── train.csv
└── test.csv
```

### 2. Running the Pipeline

**Option A: Jupyter Notebook**
```bash
jupyter notebook "RNN Model.ipynb"
```

**Option B: Python Script**
```bash
python run_pipeline.py
```

### 3. Model Training

The pipeline will automatically:
- Load and preprocess the data
- Train the RNN model
- Evaluate performance
- Save the trained model

### 4. Model Loading and Inference

```python
import tensorflow as tf

# Load the trained model
model = tf.keras.models.load_model('Amazon RNN Model.keras')

# Make predictions
predictions = model.predict(new_data)
```

## 📁 Project Structure

```
rnn-model/
├── README.md                    # This file
├── requirements.txt             # Python dependencies
├── RNN Model.ipynb             # Main Jupyter notebook
├── Amazon RNN Model.keras      # Trained model file
├── data/                       # Dataset directory (create this)
│   ├── train.csv              # Training data
│   └── test.csv               # Test data
└── .venv/                     # Virtual environment
```
## 🎯 Use Cases

This pipeline is suitable for:
- **E-commerce**: Product review sentiment analysis
- **Customer Service**: Automated feedback classification
- **Market Research**: Consumer sentiment tracking
- **Social Media**: Post and comment sentiment analysis
- **Business Intelligence**: Customer satisfaction monitoring

## 🚨 Important Notes

1. **Dataset Requirements**: Ensure your dataset follows the specified format
2. **Memory Requirements**: Large datasets require sufficient RAM (8GB+ recommended)
3. **GPU Acceleration**: CUDA-compatible GPU recommended for faster training
4. **Model Size**: The trained model is ~12MB and requires TensorFlow 2.x

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

