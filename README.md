# Finance AI Assistant

An intelligent stock market analysis tool that combines Vietnamese stock data with NLP-driven analysis.

## Features

- **Stock Data Retrieval**: Real-time Vietnamese stock market data via vnstock API
- **Technical Analysis**: SMA, EMA, RSI, MACD indicators
- **NLP Intent Recognition**: Understand user queries in Vietnamese and English
- **REST API**: Flask-based API for easy integration

## Project Structure

```
Finance/
├─ app.py                 # Main Flask application
├─ requirements.txt       # Python dependencies
├─ .env.example          # Environment variables template
├─ tools/
│  ├─ vnstock_client.py  # Stock data API client
│  └─ indicators.py      # Technical indicators calculation
└─ nlp/
   └─ intent.py          # NLP intent recognition
```

## Setup

1. **Create virtual environment**:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment**:
   ```bash
   copy .env.example .env
   ```

4. **Run application**:
   ```bash
   python app.py
   ```

## API Endpoints

### Health Check
```
GET /health
```

### Analyze Stock
```
POST /analyze
Content-Type: application/json

{
  "query": "Phân tích cổ phiếu VNM",
  "stock_code": "VNM"
}
```

## Examples

### Python Client
```python
import requests

response = requests.post('http://localhost:5000/analyze', json={
    'query': 'Cổ phiếu VNM sẽ đi lên hay xuống?',
    'stock_code': 'VNM'
})

print(response.json())
```

## Technologies

- **vnstock**: Vietnamese stock market data
- **Flask**: Web framework
- **pandas/numpy**: Data processing
- **scikit-learn**: Machine learning utilities
- **NLTK**: Natural language processing

## License

MIT
