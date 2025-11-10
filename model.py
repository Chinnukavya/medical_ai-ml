import joblib
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

def train_and_save_model():
    data = load_diabetes()
    X, y = data.data, (data.target > 140).astype(int)  # Binary classification

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    joblib.dump((model, scaler), "model.joblib")
    print("✅ Model trained and saved successfully.")

if __name__ == "__main__":
    train_and_save_model()
