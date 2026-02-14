import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

def train():
    print("Training model...")
    # Create dummy data for demonstration
    # In a real scenario, you would load this from a CSV or database
    data = {
        'income': [2500, 3000, 8000, 2000, 4000, 9000, 3000, 6000, 2500, 10000, 1500, 5000],
        'credit_score': [600, 600, 750, 500, 650, 800, 550, 720, 580, 850, 400, 700],
        'loan_amount': [1000, 500, 2000, 300, 800, 2500, 400, 1200, 600, 3000, 200, 1000],
        'approved': [0, 0, 1, 0, 0, 1, 0, 1, 0, 1, 0, 1]  # 1: Yes, 0: No
    }

    df = pd.DataFrame(data)

    X = df[['income', 'credit_score', 'loan_amount']]
    y = df['approved']

    # Train model
    # Random Forest is robust and good for this type of tabular data
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X, y)

    # Save model
    joblib.dump(clf, 'loan_model.pkl')
    print("Model trained and saved as 'loan_model.pkl'")

if __name__ == "__main__":
    train()
