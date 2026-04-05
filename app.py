from flask import Flask, request, jsonify
from flask_cors import CORS  # Isay install karna lazmi hai
from transformers import pipeline

app = Flask(__name__)
CORS(app) # 1. Ye line mobile aur browser ki blocks khatam kar degi

# Load BERT emotion model
print("Loading Model... Please wait.")
classifier = pipeline(
    "text-classification",
    model="j-hartmann/emotion-english-distilroberta-base"
)

@app.route('/')
def home():
    return "BERT API is running on Port 8080"

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # 2. force=True se Flutter ki JSON request sahi pakri jayegi
        data = request.get_json(force=True) 
        
        # 3. Key check: Flutter 'message' bhej raha hai ya 'text'? 
        # Hum dono ko handle kar letay hain
        text = data.get('message') or data.get('text')
        
        if not text:
            return jsonify({'error': 'No text provided'}), 400

        result = classifier(text)[0]

        # 4. JSON Response (Emotion label aur score)
        return jsonify({
            'emotion': result['label'],
            'confidence': float(result['score'])
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # 5. Debug=False rakhein jab mobile se connect kar rahe hon
    app.run(host='0.0.0.0', port=8080, debug=True)