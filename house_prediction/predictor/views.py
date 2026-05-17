from django.shortcuts import render
import joblib
import numpy as np
import os

# Load model
model_path = os.path.join(
    os.path.dirname(__file__),
    'model',
    'house_price_model.pkl'
)

model = joblib.load(model_path)


def home(request):

    prediction = None

    if request.method == 'POST':

        longitude = float(request.POST['longitude'])
        latitude = float(request.POST['latitude'])
        housing_median_age = float(request.POST['housing_median_age'])
        total_rooms = float(request.POST['total_rooms'])
        total_bedrooms = float(request.POST['total_bedrooms'])
        population = float(request.POST['population'])
        households = float(request.POST['households'])
        median_income = float(request.POST['median_income'])
        ocean_proximity = float(request.POST['ocean_proximity'])

        features = np.array([[

            longitude,
            latitude,
            housing_median_age,
            total_rooms,
            total_bedrooms,
            population,
            households,
            median_income,
            ocean_proximity


        ]])

        result = model.predict(features)

        prediction = round(result[0], 2)

    return render(request, 'predictor/home.html', {
        'prediction': prediction
    })