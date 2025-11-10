from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("model.joblib")

# Define feature names
FEATURES = [
    "Pregnancies",
    "Glucose Level",
    "Blood Pressure",
    "Skin Thickness",
    "Insulin",
    "BMI",
    "Diabetes Pedigree Function",
    "Age"
]

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        try:
            # Collect user inputs
            input_data = [float(request.form.get(f)) for f in FEATURES]
            input_array = np.array([input_data])
            
            # Predict
            result = model.predict(input_array)[0]
            prediction = "Diabetic 😔" if result == 1 else "Not Diabetic 😊"
        except:
            prediction = "⚠️ Please enter valid numeric values."
    
    return render_template('index.html', features=FEATURES, prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)



