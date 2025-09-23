# SvaraAI Reply Classifier

An AI-powered email reply classification system that categorizes prospect responses as positive, negative, or neutral for sales teams.

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip package manager

### Installation

1. **Clone/Download the project files**
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure your dataset is in the correct location:**
   - Place `reply_classification_dataset.csv` in the same directory as the notebook

### Running the Complete Solution

1. **Execute the Jupyter notebook:**
   ```bash
   jupyter notebook svaraai_solution.ipynb
   ```

2. **Run all cells** to:
   - Load and preprocess data
   - Train all models (Logistic Regression, LightGBM, DistilBERT)
   - Compare performance and select best model
   - Create and test the API

3. **Start the API server:**
   ```bash
   # After running the notebook, start the API
   uvicorn app:app --host 0.0.0.0 --port 8000
   ```

## 📊 Model Performance

Based on your dataset, the models achieved:

| Model | Accuracy | F1 Score |
|-------|----------|----------|
| DistilBERT | 0.970 | 0.970 |
| Logistic Regression | 0.954 | 0.954 |
| LightGBM | 0.938 | 0.938 |

**Selected Model:** DistilBERT (Best F1 Score: 0.970 - Excellent Performance!)

## 🗂️ Model Files

**Note:** Large model files are excluded from this repository due to GitHub size limits.

### Option 1: Retrain Models Locally
Run the notebook `svaraai_solution.ipynb` to retrain all models including DistilBERT.

### Option 2: Download Pre-trained Models
Models will be available for download from:
- [Google Drive Link] (to be added)
- [Dropbox Link] (to be added)

Place downloaded models in the following directories:
```
best_transformer_model/     # DistilBERT model files (SELECTED)
best_model.pkl              # Logistic Regression model
best_vectorizer.pkl         # TF-IDF vectorizer
```

## 🔗 API Usage

### Single Prediction
```bash
curl -X POST "http://localhost:8000/predict"      -H "Content-Type: application/json"      -d '{"text": "Thanks for reaching out! I'd love to schedule a demo."}'
```

**Response:**
```json
{
  "label": "positive",
  "confidence": 0.87
}
```

### Batch Prediction
```bash
curl -X POST "http://localhost:8000/batch_predict"      -H "Content-Type: application/json"      -d '{"texts": ["I'm interested", "Not for us", "Maybe later"]}'
```

### Health Check
```bash
curl http://localhost:8000/health
```

## 📁 Project Structure

```
svaraai-reply-classifier/
├── svaraai_solution.ipynb    # Main notebook with everything
├── app.py                     # FastAPI application
├── reply_classification_dataset.csv   # Your dataset
├── best_model.pkl             # Trained model (auto-generated)
├── best_vectorizer.pkl        # Text vectorizer (auto-generated)
├── best_transformer_model/    # Transformer model (if selected)
├── README.md                  # This file
├── answers.md                 # Strategic answers
├── requirements.txt           # Dependencies
└── Dockerfile                 # Container configuration
```

## 🎯 Key Features

- **Comprehensive Pipeline**: Data exploration, preprocessing, multiple model training
- **Model Comparison**: Automatic selection of best performing model
- **Production Ready**: FastAPI with proper error handling and documentation
- **Flexible**: Works with any email reply dataset format
- **Efficient**: Optimized for both accuracy and inference speed

## 🛠️ Technical Details

### Text Preprocessing
- Email signature removal
- URL and email address cleaning
- Special character normalization
- Feature engineering (length, punctuation counts)

### Models Implemented
1. **Logistic Regression** - Fast baseline with TF-IDF features
2. **LightGBM** - Gradient boosting for better performance
3. **DistilBERT** - Transformer for state-of-the-art accuracy

### API Features
- Single and batch prediction endpoints
- Health monitoring
- Automatic model loading
- Error handling and validation

## 🎥 Video Demonstration

**Demo Video**:

The video demonstrates:
- Complete ML pipeline execution
- API server startup and testing
- Single and batch email classification
- Interactive API documentation usage
- Model performance discussion

**Video Link**: https://drive.google.com/file/d/1o8LON24lZgep7hJollFL_tYgnEZAk5Et/view?usp=sharing

---


