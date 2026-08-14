# Quant

QQQ and a user-selected Nasdaq stock are compared over a recent six-month daily
window, then a model predicts the stock's five-trading-day forward return.

This is research code, not financial advice. Do not trade live capital from this
model without backtesting, risk controls, and paper-trading validation.

## Security

Do not commit Alpaca API keys. Put them in environment variables or a local
`.env` file:

```powershell
$env:APCA_API_KEY_ID="your-key"
$env:APCA_API_SECRET_KEY="your-secret"
```

The previously pasted credentials should be rotated in Alpaca because they were
exposed in plaintext.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` with your real Alpaca credentials.

## Train

The default universe is a Nasdaq-100 ticker list in `config/nasdaq100.csv`.
Training samples random stocks and random continuous six-month windows, using
the five-trading-day future return as the target.

```powershell
python -m quant.cli train --samples 300 --symbols 30 --start 2018-01-01
```

Train the GRU sequence model instead of the RandomForest baseline:

```powershell
python -m quant.cli train --model-type gru --samples 300 --symbols 30 --start 2018-01-01
```

## Predict

```powershell
python -m quant.cli predict AAPL
```

For the GRU model:

```powershell
python -m quant.cli predict AAPL --model-type gru
```

Output includes the predicted five-trading-day return and the implied direction.

## One Command

```powershell
python -m quant.cli train-and-predict AAPL --samples 300 --symbols 30
```
