import os
import time
import joblib
import numpy as np
from flask import Flask, request, render_template
from tensorflow.keras.models import load_model
from PIL import Image
import io

# === App Initialization ===
app = Flask(__name__)
ROOT = os.path.dirname(os.path.abspath(__file__))

# === Model File Paths ===
paths = {
    "crop_model": os.path.join(ROOT, "new_model/crop_model.pkl"),
    "crop_encoder": os.path.join(ROOT, "new_model/label_encoder.pkl"),
    "disease_model": os.path.join(ROOT, "new_model/disease_model_30_epoc.h5"),
    "disease_encoder": os.path.join(ROOT, "new_model/disease_rb_label_encoder_30_epoc.pkl")
}

# === Load Models ===
try:
    crop_clf = joblib.load(paths["crop_model"])
    crop_encoder = joblib.load(paths["crop_encoder"])
    disease_clf = load_model(paths["disease_model"])
    try:
        disease_encoder = joblib.load(paths["disease_encoder"])
    except:
        import pickle
        with open(paths["disease_encoder"], 'rb') as f:
            disease_encoder = pickle.load(f)
    print("✔️ Models loaded successfully.")
except Exception as err:
    print(f"❌ Model loading failed: {err}")
    crop_clf = crop_encoder = disease_clf = disease_encoder = None

# === Treatment Info with Wikipedia Links ===
treatment_guide = {
    "Apple___Apple_scab": {
        "treatment": "Apply fungicides like captan or mancozeb. Prune for airflow. Remove fallen leaves.",
        "link": "https://en.wikipedia.org/wiki/Apple_scab"
    },
    "Apple___Black_rot": {
        "treatment": "Remove infected fruit and prune cankers. Use myclobutanil or captan sprays.",
        "link": "https://en.wikipedia.org/wiki/Black_rot_(grape_disease)"
    },
    "Apple___Cedar_apple_rust": {
        "treatment": "Remove nearby junipers. Apply fungicides like myclobutanil during early growth.",
        "link": "https://en.wikipedia.org/wiki/Cedar_apple_rust"
    },
    "Apple___healthy": {
        "treatment": "No treatment needed. Maintain regular monitoring and pruning.",
        "link": "https://en.wikipedia.org/wiki/Apple"
    },
    "Blueberry___healthy": {
        "treatment": "No treatment needed. Ensure proper soil pH and watering practices.",
        "link": "https://en.wikipedia.org/wiki/Blueberry"
    },
    "Cherry_(including_sour)___healthy": {
        "treatment": "No visible disease. Maintain airflow and proper sanitation.",
        "link": "https://en.wikipedia.org/wiki/Cherry"
    },
    "Cherry_(including_sour)___Powdery_mildew": {
        "treatment": "Use sulfur or potassium bicarbonate sprays. Prune infected shoots.",
        "link": "https://en.wikipedia.org/wiki/Powdery_mildew"
    },
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "treatment": "Use fungicides like strobilurins. Practice crop rotation.",
        "link": "https://en.wikipedia.org/wiki/Gray_leaf_spot_(maize)"
    },
    "Corn_(maize)___Common_rust_": {
        "treatment": "Apply fungicides like propiconazole. Plant resistant varieties.",
        "link": "https://en.wikipedia.org/wiki/Common_rust"
    },
    "Corn_(maize)___healthy": {
        "treatment": "No treatment required. Ensure balanced fertilization and pest monitoring.",
        "link": "https://en.wikipedia.org/wiki/Maize"
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "treatment": "Use fungicides like azoxystrobin. Rotate crops and select resistant hybrids.",
        "link": "https://en.wikipedia.org/wiki/Northern_corn_leaf_blight"
    },
    "Grape___Black_rot": {
        "treatment": "Remove infected grapes. Spray with myclobutanil or mancozeb during early stages.",
        "link": "https://en.wikipedia.org/wiki/Black_rot_(grape_disease)"
    },
    "Grape___Esca_(Black_Measles)": {
        "treatment": "No effective chemical treatment. Remove affected vines and improve drainage.",
        "link": "https://en.wikipedia.org/wiki/Esca_(grape)"
    },
    "Grape___healthy": {
        "treatment": "No disease detected. Regular pruning and monitoring are advised.",
        "link": "https://en.wikipedia.org/wiki/Grape"
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "treatment": "Apply mancozeb or captan. Prune infected leaves and improve air circulation.",
        "link": "https://grapes.extension.org/isariopsis-leaf-spot-of-grape/"  # No Wikipedia page
    },
    "Orange___Haunglongbing_(Citrus_greening)": {
        "treatment": "No cure. Remove infected trees. Control psyllid insects and monitor trees regularly.",
        "link": "https://en.wikipedia.org/wiki/Citrus_greening_disease"
    },
    "Peach___Bacterial_spot": {
        "treatment": "Use copper-based sprays. Avoid overhead irrigation. Plant resistant varieties.",
        "link": "https://en.wikipedia.org/wiki/Bacterial_spot"
    },
    "Peach___healthy": {
        "treatment": "Healthy plant. Keep up with pruning and pest management.",
        "link": "https://en.wikipedia.org/wiki/Peach"
    },
    "Pepper,_bell___Bacterial_spot": {
        "treatment": "Apply copper-based fungicides. Remove infected plants and avoid overhead watering.",
        "link": "https://en.wikipedia.org/wiki/Bacterial_spot"
    },
    "Pepper,_bell___healthy": {
        "treatment": "No signs of disease. Continue good irrigation and monitoring practices.",
        "link": "https://en.wikipedia.org/wiki/Bell_pepper"
    },
    "Potato___Early_blight": {
        "treatment": "Spray mancozeb/chlorothalonil-based fungicides. Rotate crops and remove debris.",
        "link": "https://en.wikipedia.org/wiki/Early_blight"
    },
    "Potato___healthy": {
        "treatment": "Healthy plant. Maintain crop rotation and monitor regularly.",
        "link": "https://en.wikipedia.org/wiki/Potato"
    },
    "Potato___Late_blight": {
        "treatment": "Use metalaxyl or chlorothalonil. Ensure air flow and destroy infected parts.",
        "link": "https://en.wikipedia.org/wiki/Late_blight"
    },
    "Raspberry___healthy": {
        "treatment": "Healthy condition. Provide adequate sunlight and prune to prevent crowding.",
        "link": "https://en.wikipedia.org/wiki/Raspberry"
    },
    "Soybean___healthy": {
        "treatment": "No treatment needed. Monitor for signs of fungal or pest infestation.",
        "link": "https://en.wikipedia.org/wiki/Soybean"
    },
    "Squash___Powdery_mildew": {
        "treatment": "Apply sulfur or neem oil. Increase spacing and air movement between plants.",
        "link": "https://en.wikipedia.org/wiki/Powdery_mildew"
    },
    "Strawberry___healthy": {
        "treatment": "Healthy plant. Keep area weed-free and water at soil level.",
        "link": "https://en.wikipedia.org/wiki/Strawberry"
    },
    "Strawberry___Leaf_scorch": {
        "treatment": "Remove infected leaves. Improve air circulation. Apply fungicides like myclobutanil.",
        "link": "https://en.wikipedia.org/wiki/Leaf_scorch"
    },
    "Tomato___Bacterial_spot": {
        "treatment": "Use copper sprays. Avoid contact with wet plants. Use certified seeds.",
        "link": "https://en.wikipedia.org/wiki/Bacterial_spot"
    },
    "Tomato___Early_blight": {
        "treatment": "Use chlorothalonil or copper fungicides. Prune lower leaves for airflow.",
        "link": "https://en.wikipedia.org/wiki/Early_blight"
    },
    "Tomato___healthy": {
        "treatment": "No disease detected. Monitor growth and water consistently.",
        "link": "https://en.wikipedia.org/wiki/Tomato"
    },
    "Tomato___Late_blight": {
        "treatment": "Spray mancozeb/copper-based fungicides. Ensure spacing between plants.",
        "link": "https://en.wikipedia.org/wiki/Late_blight"
    },
    "Tomato___Leaf_Mold": {
        "treatment": "Reduce humidity. Use copper or mancozeb fungicides. Stake plants.",
        "link": "https://en.wikipedia.org/wiki/Tomato_leaf_mold"
    },
    "Tomato___Septoria_leaf_spot": {
        "treatment": "Remove affected leaves. Use mancozeb/chlorothalonil fungicides.",
        "link": "https://en.wikipedia.org/wiki/Septoria_lycopersici"
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "treatment": "Apply abamectin or spiromesifen. Spray water to deter mites.",
        "link": "https://en.wikipedia.org/wiki/Two-spotted_spider_mite"
    },
    "Tomato___Target_Spot": {
        "treatment": "Apply chlorothalonil/mancozeb. Mulch plants and increase air circulation.",
        "link": "https://en.wikipedia.org/wiki/Corynespora_cassiicola"
    },
    "Tomato___Tomato_mosaic_virus": {
        "treatment": "No cure. Remove infected plants. Control spread via insects and hygiene.",
        "link": "https://en.wikipedia.org/wiki/Tomato_mosaic_virus"
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "treatment": "Control whiteflies. Use reflective mulch. Remove infected plants early.",
        "link": "https://en.wikipedia.org/wiki/Tomato_yellow_leaf_curl_virus"
    },
    "default": {
        "treatment": "This plant seems healthy or no treatment data is available. Consult a local expert for guidance.",
        "link": "https://en.wikipedia.org/wiki/Plant_disease"
    }
}

# === Web Routes ===
@app.route('/')
def homepage():
    return render_template("home.html")

@app.route('/crop_form')
def crop_input_page():
    return render_template("crop_form.html")

@app.route('/disease_form')
def disease_input_page():
    return render_template("disease_form.html")

# === Crop Prediction ===
@app.route('/predict_crop', methods=['POST'])
def handle_crop_prediction():
    if not crop_clf or not crop_encoder:
        return render_template('result.html', crop="⚠️ Model not loaded.")

    try:
        features = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
        data = [float(request.form[f]) for f in features]

        # === Validation Checks ===
        if not (0 <= data[0] <= 500):  # N
            raise ValueError("Nitrogen (N) should be between 0 and 500.")
        if not (0 <= data[1] <= 500):  # P
            raise ValueError("Phosphorus (P) should be between 0 and 500.")
        if not (0 <= data[2] <= 500):  # K
            raise ValueError("Potassium (K) should be between 0 and 500.")
        if not (0 <= data[3] <= 60):   # Temperature in °C
            raise ValueError("Temperature should be between 0°C and 60°C.")
        if not (0 <= data[4] <= 100):  # Humidity in %
            raise ValueError("Humidity should be between 0% and 100%.")
        if not (0 <= data[5] <= 14):   # pH level
            raise ValueError("pH should be between 0 and 14.")
        if not (0 <= data[6] <= 1000):  # Rainfall in mm
            raise ValueError("Rainfall should be between 0 and 1000 mm.")

        # === Prediction ===
        pred_idx = crop_clf.predict([data])
        pred_label = crop_encoder.inverse_transform(pred_idx)
        return render_template('result.html', crop=pred_label[0])

    except ValueError as ve:
        return render_template('result.html', crop=f"⚠️ Please enter normal values. {ve}")
    except Exception as e:
        return render_template('result.html', crop=f"⚠️ Error: {e}")

# === Disease Prediction ===
@app.route('/predict_disease', methods=['POST'])
def handle_disease_prediction():
    if not disease_clf or not disease_encoder:
        return render_template("result.html", disease="⚠️ Model not loaded.")

    try:
        file = request.files.get("leaf_image")
        if not file:
            return render_template("result.html", disease="⚠️ No image uploaded.")

        # Resize and preprocess image
        input_shape = disease_clf.input_shape
        target_size = (input_shape[1], input_shape[2])
        image = Image.open(io.BytesIO(file.read())).convert("RGB").resize(target_size)
        img_arr = np.array(image) / 255.0
        img_arr = np.expand_dims(img_arr, axis=0)

        start = time.time()
        prediction = disease_clf.predict(img_arr)
        elapsed = time.time() - start
        print(f"🧠 Prediction time: {elapsed:.2f}s")

        pred_idx = np.argmax(prediction)
        label = disease_encoder.classes_[pred_idx]
        info = treatment_guide.get(label, treatment_guide["default"])

        return render_template("result.html", disease=label, treatment_en=info["treatment"], wiki_link=info["link"])
    except Exception as e:
        print("⚠️ Exception:", e)
        return render_template("result.html", disease=f"⚠️ Error: {e}")

# === Run Server ===
if __name__ == '__main__':
    app.run(debug=True)