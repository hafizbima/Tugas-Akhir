from flask import Flask
from flask import Flask, render_template, request
import joblib
import numpy as np

# .venv\Scripts\activate
# Load model dan vectorizer
model = joblib.load('model/naive_bayes_model.pkl')
tfidf = joblib.load('model/tfidf_vectorizer.pkl')

print("Model classes:", model.classes_)  #

# label_mapping = {0: 'Bidang', 1: 'Non Bidang'}
label_mapping = {
    'bidang': 'Bidang',
    'non bidang': 'Non Bidang'
}

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/checker",methods=['GET', 'POST'])
def checker():
    prediction = None
    probabilities = None
    user_input = ""

    if request.method == 'POST':
        user_input = request.form.get('text_input', "")

        if user_input.strip():
            # Transform input to TF-IDF
            tfidf_input = tfidf.transform([user_input])
            
            # Predict
            pred_class = model.predict(tfidf_input)[0]
            probas = model.predict_proba(tfidf_input)[0]

            prediction = label_mapping[pred_class]
            probabilities = {
                label_mapping[cls]: f"{probas[i]*100:.2f}%" 
                for i, cls in enumerate(model.classes_)
            }

    return render_template('checker.html',
                        prediction=prediction,
                        probabilities=probabilities,
                        user_input=user_input)

@app.route("/validation")
def visualisasi():
    return render_template("validation.html")

if __name__ == "__main__":
    app.run(debug=True)
    