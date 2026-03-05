# app.py

from flask import Flask, render_template, request
import pickle
import numpy as np

# ===== Load trained model and polynomial transformer =====
with open('model.pkl', 'rb') as f:
    data = pickle.load(f)
model = data['model']
poly = data['poly']

# Initialize Flask app
app = Flask(__name__)

# ===== Home route =====
@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    error_msg = None
    
    if request.method == 'POST':
        temp_input = request.form.get('temperature')
        if temp_input:
            try:
                temp = float(temp_input)
                # Predict price
                prediction = model.predict(poly.transform([[temp]]))[0][0]
                prediction = round(prediction, 2)
            except ValueError:
                error_msg = "Invalid input! Please enter a number."
    
    return render_template('index.html', prediction=prediction, error_msg=error_msg)

# ===== Run the app =====
if __name__ == '__main__':
    app.run(debug=True)