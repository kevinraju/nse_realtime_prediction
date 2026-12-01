# NSE Realtime Stock Direction Prediction

An experimental machine learning project for predicting the short-term direction of NSE stocks using historical market data, Python, Random Forest and AWS SageMaker.

## Project Workflow

![NSE Prediction Workflow](docs/images/workflow.png)

## Project Overview

This project explores whether historical stock market patterns can help predict price direction over a five-minute horizon.

The model supports three prediction classes:

- **DOWN** – Expected negative price movement.
- **NEUTRAL** – Price movement within a defined threshold.
- **UP** – Expected positive price movement.

## Technology Stack

- Python
- Pandas and NumPy
- Scikit-learn
- Random Forest
- FastAPI
- AWS SageMaker
- HTML, CSS and JavaScript
- Postman

## Data

The initial experiments use historical NSE one-minute candle data obtained from Kaggle.

The primary experimental instrument is RELIANCE.

## Machine Learning

The project includes:

- Historical data preparation
- Technical indicator and feature engineering
- Three-class classification
- Random Forest training
- Class-weight experiments
- Feature ablation experiments
- Hyperparameter tuning
- Walk-forward validation

The three-class target uses a five-minute future return threshold of +5 and -5 basis points.

## API and Dashboard

The project includes a FastAPI application for serving predictions and a web dashboard for displaying prediction results.

API testing is performed using Postman.

## Project Structure

```text
nse_realtime_prediction/
├── src/
├── static/
├── data/
├── models/
├── sagemaker_test_output/
├── README.md
├── requirements.txt
├── .env.example
└── .gitignore
```

## Setup

Create and activate a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Disclaimer

This project is intended for educational and research purposes only.

Predictions are experimental and are not financial advice or guaranteed trading signals. Do not use this model for real-money trading without rigorous independent validation.

## Future Improvements

- Real-time market data integration
- Improved model validation
- AWS SageMaker deployment
- Real-time inference API
- Interactive prediction dashboard
- Prediction monitoring and performance analysis

## Dashboard Preview

![NSE Realtime Prediction Dashboard](https://raw.githubusercontent.com/kevinraju/nse_realtime_prediction/main/docs/images/nse-dashboard.png)