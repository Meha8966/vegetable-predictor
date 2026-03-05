from flask import Flask, render_template, request

app = Flask(__name__)

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    if request.method == 'POST':
        # Get input value from form
        user_input = request.form.get('feature')  # replace 'feature' with your input name
        # Simple mock prediction logic (replace with your ML model)
        try:
            value = float(user_input)
            prediction = value * 2  # example: dummy prediction
        except:
            prediction = "Invalid input"

    return render_template('index.html', prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)