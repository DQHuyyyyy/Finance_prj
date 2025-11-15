# AI Coding Agent Instructions for Finance Project

## Project Overview
This is a Vietnamese stock market analysis application combining real-time data retrieval, technical indicators, and NLP intent recognition into a Flask REST API.

## Architecture

### Three Core Components:
1. **Data Layer** (`tools/vnstock_client.py`): Fetches Vietnamese stock data via vnstock library
2. **Analysis Layer** (`tools/indicators.py`): Calculates technical indicators (SMA, EMA, RSI, MACD)
3. **NLP Layer** (`nlp/intent.py`): Recognizes user intent from Vietnamese/English queries
4. **API Layer** (`app.py`): Flask application orchestrating the above

### Data Flow:
```
User Query → IntentRecognizer → VNStockClient → TechnicalIndicators → JSON Response
```

## Critical Patterns & Conventions

### Error Handling
- All modules use logging (see `logger = logging.getLogger(__name__)`)
- Exceptions are caught and logged at module level, then re-raised for caller handling
- API endpoints return `(dict, status_code)` tuples

### Stock Code Format
- Vietnamese stock codes are 1-4 uppercase letters: `VNM`, `FPT`, `VIC`, etc.
- Always validate stock codes exist before API calls

### Intent Classification
- Keyword-based approach in `IntentRecognizer.recognize()`
- Returns predefined intent from `INTENT_KEYWORDS` dict or `'general_inquiry'`
- Future enhancement: Replace with ML model from scikit-learn

### DataFrame Operations
- Stock data is `pd.DataFrame` with columns: `open`, `high`, `low`, `close`, `volume`
- Indicators return Series/lists matching data length
- Handle NaN values from early periods (e.g., SMA requires `period` warmup days)

## Essential Workflows

### Adding New Indicators
1. Add static method to `TechnicalIndicators` class
2. Update `calculate()` to include new indicator
3. Test with historical data (30+ days minimum)

### Adding New Intents
1. Add intent name and keywords to `IntentRecognizer.INTENT_KEYWORDS` dict
2. Update entity extraction logic if needed
3. Update `app.py` to handle new intent responses

### Debugging Stock Data Issues
- Check `.env` configuration
- Verify stock code exists in Vietnam market (VNX lists all codes)
- Review vnstock version compatibility in `requirements.txt`

## Dependencies & External Services

- **vnstock 4.1.1**: Requires internet; handles API rate limiting internally
- **Flask 2.3.2**: Lightweight; runs on port 5000 by default
- **pandas/numpy**: Use for all data manipulation (no manual loops)
- **NLTK**: For future NLP enhancements (currently using simple keyword matching)

## Project-Specific Notes

- All modules support Vietnamese text; maintain UTF-8 encoding
- Technical indicators follow standard financial definitions
- API assumes single request = single stock analysis (extend `app.py` for batch requests)
- No authentication layer yet; add middleware for production deployment
