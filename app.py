from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

# Load model
model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get form values
        vehicle_age = int(request.form["vehicle_age"])
        km_driven = int(request.form["km_driven"])
        mileage = float(request.form["mileage"])
        engine = int(request.form["engine"])
        max_power = float(request.form["max_power"])
        seats = int(request.form["seats"])

        # Categorical Encoding (IMPORTANT 🔥)
        seller_type = request.form["seller_type"]
        fuel_type = request.form["fuel_type"]
        transmission = request.form["transmission_type"]

        # Seller Type
        seller_type = 1 if seller_type == "Dealer" else 0

        # Fuel Type
        fuel_map = {"Petrol":0, "Diesel":1, "CNG":2, "LPG":3}
        fuel_type = fuel_map.get(fuel_type, 0)

        # Transmission
        transmission = 1 if transmission == "Automatic" else 0

        # Final input array (ORDER IMPORTANT ⚠️)
        features = np.array([[vehicle_age, km_driven, seller_type, fuel_type,
                              transmission, mileage, engine, max_power, seats]])

        prediction = model.predict(features)

        return render_template("index.html",
                               prediction_text=f"Estimated Price: ₹ {round(prediction[0],2)}")

    except Exception as e:
        return render_template("index.html", prediction_text="Error: Check input values")


if __name__ == "__main__":
    app.run(debug=True)