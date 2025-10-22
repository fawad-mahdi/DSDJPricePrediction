# Mercari Price Prediction API - Production Ready

A production-ready machine learning API for predicting product prices based on item details. This project converts the Jupyter notebook analysis into a scalable, maintainable FastAPI service.

## Features

- **RESTful API** with FastAPI
- **Automated text preprocessing** (stemming, stop word removal, punctuation handling)
- **Advanced feature engineering** (TF-IDF, CountVectorizer, Label Encoding)
- **Ridge regression** model with log-transformed targets for RMSLE optimization
- **Request validation** with Pydantic
- **Comprehensive logging** and error handling
- **Health check** endpoint
- **Batch prediction** support
- **CORS enabled** for web integration

## Project Structure

```
DSDJPricePrediction/
├── api/
│   ├── __init__.py
│   ├── main.py              # FastAPI application
│   └── schemas.py           # Request/response models
├── src/
│   ├── __init__.py
│   ├── config.py            # Configuration settings
│   ├── preprocessing.py     # Data preprocessing utilities
│   ├── feature_engineering.py  # Feature extraction
│   └── model.py             # ML model wrapper
├── models/                  # Saved model artifacts (generated)
├── data/                    # Training data directory
├── train_model.py          # Model training script
├── requirements.txt        # Python dependencies
└── README.md               # Original project README
```

## Installation

### 1. Clone the repository

```bash
git clone <repository-url>
cd DSDJPricePrediction
```

### 2. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Download NLTK data

```python
python -c "import nltk; nltk.download('stopwords')"
```

## Training the Model

Before running the API, you need to train the model on your dataset.

### Prepare your data

Place your training data (TSV format) in the `data/` directory. The data should have these columns:
- `name`: Product name/title
- `item_condition_id`: Condition (1-5)
- `category_name`: Category in format "Main/Sub1/Sub2"
- `brand_name`: Brand name
- `shipping`: 0 (buyer pays) or 1 (seller pays)
- `item_description`: Product description
- `price`: Price in USD (target variable)

### Train the model

```bash
# Full training
python train_model.py --data data/train.tsv

# Quick training with 30% sample
python train_model.py --data data/train.tsv --sample 0.3

# Custom test split
python train_model.py --data data/train.tsv --test-size 0.2
```

This will:
1. Load and preprocess the data
2. Train a Ridge regression model
3. Evaluate on test set (RMSE, MAE, RMSLE)
4. Save model artifacts to `models/`

## Running the API

### Start the server

```bash
# Development mode (with auto-reload)
python api/main.py

# Or using uvicorn directly
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### Production deployment

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 4
```

The API will be available at `http://localhost:8000`

## API Endpoints

### 1. Root - `GET /`

Basic information about the API.

**Response:**
```json
{
  "message": "Mercari Price Prediction API",
  "version": "1.0.0",
  "endpoints": {
    "health": "/health",
    "predict": "/predict",
    "batch_predict": "/predict/batch",
    "docs": "/docs"
  }
}
```

### 2. Health Check - `GET /health`

Check if the API and model are ready.

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_info": {
    "model_type": "Ridge Regression",
    "alpha": 1.0,
    "is_fitted": true,
    "features_count": 70000
  }
}
```

### 3. Predict Price - `POST /predict`

Predict price for a single item.

**Request Body:**
```json
{
  "name": "Nike Air Max Running Shoes",
  "item_condition_id": 2,
  "category_name": "Men/Shoes/Athletic",
  "brand_name": "Nike",
  "shipping": 0,
  "item_description": "Gently used Nike Air Max running shoes in excellent condition. Size 10."
}
```

**Response:**
```json
{
  "predicted_price": 45.50,
  "confidence_interval": null
}
```

### 4. Batch Predict - `POST /predict/batch`

Predict prices for multiple items at once.

**Request Body:**
```json
{
  "items": [
    {
      "name": "Nike Air Max",
      "item_condition_id": 2,
      "category_name": "Men/Shoes/Athletic",
      "brand_name": "Nike",
      "shipping": 0,
      "item_description": "Used running shoes"
    },
    {
      "name": "iPhone Case",
      "item_condition_id": 1,
      "category_name": "Electronics/Cell Phones & Accessories/Cases",
      "brand_name": "Apple",
      "shipping": 1,
      "item_description": "Brand new case"
    }
  ]
}
```

**Response:**
```json
{
  "predictions": [
    {"predicted_price": 45.50, "confidence_interval": null},
    {"predicted_price": 12.30, "confidence_interval": null}
  ]
}
```

### 5. Interactive Documentation - `GET /docs`

Swagger UI with interactive API documentation at `http://localhost:8000/docs`

## Using the API

### cURL Examples

```bash
# Health check
curl http://localhost:8000/health

# Single prediction
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "name": "Nike Running Shoes",
    "item_condition_id": 2,
    "category_name": "Men/Shoes/Athletic",
    "brand_name": "Nike",
    "shipping": 0,
    "item_description": "Used Nike shoes in good condition"
  }'
```

### Python Example

```python
import requests

# API endpoint
url = "http://localhost:8000/predict"

# Item data
item = {
    "name": "Nike Air Max Running Shoes",
    "item_condition_id": 2,
    "category_name": "Men/Shoes/Athletic",
    "brand_name": "Nike",
    "shipping": 0,
    "item_description": "Gently used running shoes, excellent condition"
}

# Make request
response = requests.post(url, json=item)
result = response.json()

print(f"Predicted price: ${result['predicted_price']:.2f}")
```

### JavaScript Example

```javascript
const item = {
  name: "Nike Air Max Running Shoes",
  item_condition_id: 2,
  category_name: "Men/Shoes/Athletic",
  brand_name: "Nike",
  shipping: 0,
  item_description: "Gently used running shoes"
};

fetch('http://localhost:8000/predict', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(item)
})
  .then(response => response.json())
  .then(data => console.log('Predicted price:', data.predicted_price));
```

## Configuration

Edit `src/config.py` to customize:

- **Model paths**: Where to save/load model artifacts
- **Feature engineering**: TF-IDF parameters, n-gram ranges
- **API settings**: Host, port, workers
- **Logging**: Log level and format

## Environment Variables

```bash
export API_HOST=0.0.0.0
export API_PORT=8000
export API_WORKERS=4
export LOG_LEVEL=INFO
```

## Model Details

### Preprocessing
- Missing value imputation
- Category splitting (Main/Sub1/Sub2)
- Text normalization (lowercase, punctuation removal, stop words)
- Stemming (Porter Stemmer)

### Feature Engineering
- **TF-IDF** on item descriptions (55,000 features, 1-2 grams)
- **CountVectorizer** on names and categories
- **Label encoding** for brand names
- **One-hot encoding** for condition and shipping

### Model
- **Algorithm**: Ridge Regression (L2 regularization)
- **Target**: Log-transformed prices (for RMSLE optimization)
- **Prediction**: Exponentiated back to original scale

### Evaluation Metrics
- **RMSE**: Root Mean Squared Error
- **MAE**: Mean Absolute Error
- **RMSLE**: Root Mean Squared Logarithmic Error

## Performance Optimization

### For Production

1. **Use multiple workers**:
   ```bash
   uvicorn api.main:app --workers 4
   ```

2. **Enable caching** for frequent requests

3. **Use a reverse proxy** (Nginx, Traefik)

4. **Deploy with Docker**:
   ```dockerfile
   FROM python:3.10-slim
   WORKDIR /app
   COPY requirements.txt .
   RUN pip install --no-cache-dir -r requirements.txt
   COPY . .
   RUN python -c "import nltk; nltk.download('stopwords')"
   CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
   ```

5. **Monitor with logging** and metrics

## Development

### Running tests

```bash
pytest tests/
```

### Code formatting

```bash
black src/ api/
```

### Type checking

```bash
mypy src/ api/
```

## Troubleshooting

### Model not loaded
- Ensure you've trained the model first: `python train_model.py --data data/train.tsv`
- Check that `models/price_prediction_model.pkl` and `models/vectorizers.pkl` exist

### NLTK stopwords error
- Download stopwords: `python -c "import nltk; nltk.download('stopwords')"`

### Import errors
- Ensure you're in the project root directory
- Activate virtual environment
- Install requirements: `pip install -r requirements.txt`

## License

See original repository for license information.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## Contact

For issues and questions, please open a GitHub issue.
