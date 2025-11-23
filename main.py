from flask import Flask, render_template, request, redirect
import joblib
import numpy as np

app = Flask(__name__)

# Load the trained model
model = joblib.load('traffic_model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input values from the form
        city = request.form['city']
        temp = float(request.form['temp'])
        rain = float(request.form['rain'])
        snow = float(request.form['snow'])
        hour = int(request.form['hour'])
        day = int(request.form['day'])
        month = int(request.form['month'])
        is_holiday = int(request.form['is_holiday'])
        weather_description = int(request.form['weather_description'])

        # Create feature array
        input_data = np.array([[temp, rain, snow, hour, day, month, is_holiday, weather_description]])

        # Predict traffic volume
        prediction = model.predict(input_data)[0]

        # Generate message
        if prediction > 4000:
            message = f"🟥 Heavy traffic expected in {city} – around {int(prediction)} vehicles. Better avoid this time!"
        elif prediction < 2000:
            message = f"🟩 Low traffic in {city} — chill time to travel! Only ~{int(prediction)} vehicles."
        else:
            message = f"🟨 Moderate traffic in {city} – estimated volume: {int(prediction)} vehicles."

        return redirect(f"/?prediction={message}")

    except Exception as e:
        return redirect(f"/?prediction=Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
