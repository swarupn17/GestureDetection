# Flex Sensor + Camera Gesture Recognition System

## 📖 Theory

Human–Computer Interaction (HCI) increasingly relies on **natural modalities** like gestures for seamless communication between humans and machines.  
This project demonstrates a **gesture recognition system** that combines:

- **Flex Sensors + IMU (Accelerometer & Gyroscope)**: capture finger bending and wrist movement, giving a unique signal pattern per gesture.  
- **Camera (OpenCV-based)**: parallel vision-based module (not covered in this repo’s backend).  
- **Machine Learning (Random Forest Classifier)**: trained on extracted statistical features (mean, std, min, max of flex sensor + IMU signals).  
- **Gesture Mapping Layer**: maps recognized gestures to actionable commands like “water”, “medicine”, “stop”, “yes/no”, etc.  
- **Web-based Demo UI**: provides a professor-friendly interface for testing gestures, generating synthetic windows, and visualizing model predictions in real-time.  

This system illustrates the **pipeline from raw biosignals → preprocessing → feature extraction → ML inference → mapped command/message**.  
It is directly relevant to **assistive technology** for patients (gesture → urgent need), as well as **IoT/home automation** where gestures can trigger controls.

---

## ⚙️ Environment Setup (with Conda)

Make sure you have **Conda (Anaconda or Miniconda)** installed. Then:


# Create environment
~~~
conda create -n flexpy python=3.12 -y
~~~
# Activate environment
~~~
conda activate flexpy
~~~
# Install dependencies
~~~ 
pip install -r requirements.txt 
~~~

If requirements.txt is missing, the minimal set is:
~~~
pip install fastapi uvicorn joblib scikit-learn pandas numpy
~~~
🚀 Running the Backend (FastAPI)

Start the API server:
~~~
cd flex
python -m uvicorn app:app --host 127.0.0.1 --port 8000
~~~

The ML model is loaded from models_rf/rf_gesture_pipeline.joblib.

Feature statistics are expected in models_rf/feature_stats_by_label.json.

🌐 Running the Frontend (Web UI)

The frontend lives under the static/ folder.
To run it:
~~~
# Make sure backend is already running
# Then open static/index.html in a browser
~~~

If you use VS Code, you can install the Live Server extension and right-click → Open with Live Server.
Alternatively, you can serve the static/ folder from the backend automatically (already configured in app.py).

🧪 Usage / Testing

Health Check
~~~
curl http://127.0.0.1:8000/health
~~~

Should return {"ok": true, "model_loaded": true, ...}.

Generate + Predict a Gesture
~~~
curl http://127.0.0.1:8000/gen_and_predict/3
~~~

→ Generates a synthetic “food” gesture window, runs preprocessing, and returns prediction.

Test Raw Window
~~~
curl -X POST http://127.0.0.1:8000/predict_raw \
     -H "Content-Type: application/json" \
     -d '{"samples":[[1.2,1.3,1.5,1.6,1.1,1.65,0.01],[... more rows ...]]}'
~~~

Check Gesture Mapping
~~~
curl http://127.0.0.1:8000/gesture_mapping
~~~

Returns JSON mapping label → command (e.g., 3: "food").

Open Web UI
~~~
Visit: http://127.0.0.1:8000/s
~~~
Choose a gesture label, generate prediction, see results + mapped message.

The gesture mapping is stored in:
data/gesture_mapping.json.


