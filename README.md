# Loan Prediction API

A simple API to predict loan approval based on financial details using Python, FastAPI, and Scikit-Learn.

## Prerequisites

- **Python 3.8+**: Make sure Python is installed and added to your PATH.
  - Download from [python.org](https://www.python.org/downloads/)
  - Check installation: `python --version`

## Setup

1.  **Create a virtual environment** (recommended):
    ```bash
    python -m venv venv
    ```

2.  **Activate the virtual environment**:
    - **Windows**:
      ```bash
      .\venv\Scripts\activate
      ```
    - **Mac/Linux**:
      ```bash
      source venv/bin/activate
      ```

3.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## Usage

1.  **Train the model**:
    Run this script once to generate the `loan_model.pkl` file.
    ```bash
    python train_model.py
    ```

2.  **Start the API**:
    ```bash
    uvicorn main:app --reload
    ```
    The API will be running at [http://127.0.0.1:8000](http://127.0.0.1:8000).

3.  **Test the API**:
    - Open your browser and go to [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) to see the interactive Swagger UI.
    - Or send a POST request to `/predict`:
      ```json
      {
        "income": 5000,
        "credit_score": 700,
        "loan_amount": 1000
      }
      ```
