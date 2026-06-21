from flask import Flask, render_template, request
import pandas as pd
import joblib

app = Flask(__name__)

model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")
country_encoder = joblib.load("country_encoder.pkl")
continent_encoder = joblib.load("continent_encoder.pkl")


@app.route('/')
def home():
    countries = list(country_encoder.classes_)
    continents = list(continent_encoder.classes_)

    return render_template(
        'index.html',
        countries=countries,
        continents=continents
    )


@app.route('/predict', methods=['POST'])
def predict():

    country = request.form['country']
    continent = request.form['continent']

    beer = float(request.form['beer_servings'])
    spirit = float(request.form['spirit_servings'])
    wine = float(request.form['wine_servings'])

    country_encoded = country_encoder.transform([country])[0]
    continent_encoded = continent_encoder.transform([continent])[0]

    data = pd.DataFrame({
        'country': [country_encoded],
        'beer_servings': [beer],
        'spirit_servings': [spirit],
        'wine_servings': [wine],
        'continent': [continent_encoded]
    })

    data_scaled = scaler.transform(data)

    prediction = model.predict(data_scaled)[0]

    return render_template(
        'result.html',
        prediction=round(prediction, 2)
    )


if __name__ == "__main__":
    app.run(port=8000)