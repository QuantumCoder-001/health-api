from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# 1. Load the Brain and the Dictionary
model = joblib.load('health_model.pkl')
encoder = joblib.load('disease_encoder.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    # 2. Get the list of 25 numbers from your friend
    data = request.json
    input_list = data['features'] 
    
    # 3. Convert to the format the model expects
    final_features = np.array(input_list).reshape(1, -1)
    
    # 4. Get Percentages for all diseases
    probs = model.predict_proba(final_features)[0]
    
    # 5. Build the Risk Profile
    risk_profile = {}
    for i, disease_name in enumerate(encoder.classes_):
        risk_profile[disease_name] = f"{round(float(probs[i] * 100), 2)}%"

    # 6. Hybrid Rules (Dengue, Hypertension, Flu)
    extra_alerts = []
    if input_list[3] < 0.2 and (input_list[18] > 0.6 or input_list[19] > 0.6):
        extra_alerts.append("High Risk: Dengue")
    if input_list[12] > 0.7 or input_list[13] > 0.7:
        extra_alerts.append("High Risk: Hypertension")

    # 7. Send everything back to the frontend
    return jsonify({
        "full_risk_profile": risk_profile,
        "specific_alerts": extra_alerts,
        "recommendation": "Consult a doctor for detailed analysis."
    })

if __name__ == '__main__':
    app.run(debug=True, port=5000)