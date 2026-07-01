from flask import Flask, render_template, request
import pandas as pd
import numpy as np
import joblib

app = Flask(__name__)

# Load trained model
model = joblib.load(r"model\model.pkl")

# Destination ID to Name
reverse_destination = {
    1: "Kasol",
    2: "Shimla",
    3: "Auli",
    4: "Darjeeling",
    5: "Spiti",
    6: "Rishikesh",
    7: "Kodaikanal",
    8: "Manali",
    9: "Coorg",
    10: "Andaman",
    11: "Leh",
    12: "Ooty",
    13: "Udaipur",
    14: "Nainital",
    15: "Munnar",
    16: "Mussoorie",
    17: "Goa",
    18: "Jaisalmer",
    19: "Jaipur",
    20: "Kerala"
}

# Destination Images & Description
destination_info = {

    "Kasol":{
        "image":"kasol.jpg",
        "description":"A beautiful hill station for trekking and camping."
    },

    "Shimla":{
        "image":"shimla.jpg",
        "description":"Famous for snowfall and scenic beauty."
    },

    "Auli":{
        "image":"Auli.jpg",
        "description":"India's skiing paradise."
    },

    "Darjeeling":{
        "image":"Darjeeling.jpg",
        "description":"Known for tea gardens and Himalayan views."
    },

    "Spiti":{
        "image":"Spiti.jpg",
        "description":"Perfect destination for adventure lovers."
    },

    "Rishikesh":{
        "image":"Rishikesh.jpg",
        "description":"Yoga capital with river rafting."
    },

    "Kodaikanal":{
        "image":"Kodaikanal.jpg",
        "description":"Beautiful lakes and forests."
    },

    "Manali":{
        "image":"Manali.jpg",
        "description":"Snowy mountains and adventure sports."
    },

    "Coorg":{
        "image":"Coorg.jpg",
        "description":"Coffee plantations and waterfalls."
    },

    "Andaman":{
        "image":"Andman.jpg",
        "description":"Crystal clear beaches and scuba diving."
    },

    "Leh":{
        "image":"Leh.jpg",
        "description":"High mountains and breathtaking landscapes."
    },

    "Ooty":{
        "image":"Ooty.jpg",
        "description":"Queen of Hill Stations."
    },

    "Udaipur":{
        "image":"Udaipur.jpg",
        "description":"The City of Lakes."
    },

    "Nainital":{
        "image":"Nainital (2).jpg",
        "description":"Beautiful lake surrounded by hills."
    },

    "Munnar":{
        "image":"Munnar.jpg",
        "description":"Tea gardens and cool weather."
    },

    "Mussoorie":{
        "image":"Mussoorie (2).jpg",
        "description":"Queen of Hills."
    },

    "Goa":{
        "image":"Goa.jpg",
        "description":"India's most popular beach destination."
    },

    "Jaisalmer":{
        "image":"Jaisalmer.jpg",
        "description":"Golden Fort and desert safari."
    },

    "Jaipur":{
        "image":"Jaipur.jpg",
        "description":"The Pink City of India."
    },

    "Kerala":{
        "image":"Kerala.jpg",
        "description":"Backwaters, beaches and greenery."
    }
}


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    budget = int(request.form["User_Budget"])
    season = int(request.form["Season"])
    climate = int(request.form["Climate"])
    interest = int(request.form["Interest"])
    travel = int(request.form["Travel_Type"])
    duration = int(request.form["Duration"])
    transport = int(request.form["Transport_Type"])

    user_input = pd.DataFrame({
        
        "User_Budget":[budget],
        "Season":[season],
        "Climate":[climate],
        "Interest":[interest],
        "Travel_Type":[travel],
        "Duration":[duration],
        "Transport_Type":[transport]
    })

    probabilities = model.predict_proba(user_input)[0]

    top3 = np.argsort(probabilities)[::-1][:3]

    recommendations = []

    for i in top3:

        destination = reverse_destination[model.classes_[i]]

        recommendations.append({
            "destination": destination,
            "confidence": round(probabilities[i]*100,2),
            "image": destination_info[destination]["image"],
            "description": destination_info[destination]["description"]
        })

    return render_template(
        "result.html",
        recommendations=recommendations
    )


@app.route("/about")
def about():
    return render_template("about.html")


@app.route("/contact")
def contact():
    return render_template("contact.html")


if __name__ == "__main__":
    app.run(debug=True)