from flask import Flask, render_template, request, url_for
import pickle
import numpy as np
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score
import matplotlib.pyplot as plt
import seaborn as sns
import os
from datetime import datetime

app = Flask(__name__)

# Load scaler and model
scaler = pickle.load(open("Models/scaler.pkl", 'rb'))
model = pickle.load(open("Models/model.pkl", 'rb'))

# Load saved metrics
with open("Models/metrics.pkl", "rb") as f:
    saved_metrics = pickle.load(f)
saved_accuracy = saved_metrics['accuracy']
saved_precision = saved_metrics['precision']
saved_confusion_matrix = saved_metrics['confusion_matrix']

# Define class labels
class_names = ['Lawyer', 'Doctor', 'Government Officer', 'Artist', 'Unknown',
               'Software Engineer', 'Teacher', 'Business Owner', 'Scientist',
               'Banker', 'Writer', 'Accountant', 'Designer',
               'Construction Engineer', 'Game Developer', 'Stock Investor',
               'Real Estate Developer']


# Recommendation logic
def Recommendations(gender, part_time_job, extracurricular_activities,
                    weekly_self_study_hours, math_score, history_score, physics_score,
                    chemistry_score, biology_score, english_score, geography_score,
                    total_score, average_score):

    # Encode categorical inputs
    gender_encoded = 1 if gender.lower() == 'female' else 0
    part_time_job_encoded = 1 if part_time_job else 0
    extracurricular_activities_encoded = 1 if extracurricular_activities else 0

    # Create input feature array
    feature_array = np.array([[gender_encoded, part_time_job_encoded, extracurricular_activities_encoded,
                               weekly_self_study_hours, math_score, history_score, physics_score,
                               chemistry_score, biology_score, english_score, geography_score,
                               total_score, average_score]])

    # Scale input
    scaled_features = scaler.transform(feature_array)

    # Predict top 3 career recommendations
    probabilities = model.predict_proba(scaled_features)
    top_classes_idx = np.argsort(-probabilities[0])[:3]
    top_classes_names_probs = [(class_names[idx], round(probabilities[0][idx], 2)) for idx in top_classes_idx]

    # Load metrics
    acc = saved_accuracy * 100
    prec = saved_precision * 100
    cm = np.array(saved_confusion_matrix)

    # Plot and save the confusion matrix
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    cm_filename = f"cm_{timestamp}.png"
    cm_path = os.path.join("static", cm_filename)

    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(cm_path)
    plt.close()

    return top_classes_names_probs, cm_filename, acc, prec


# Routes
@app.route('/')
def home():
    return render_template('home.html')

@app.route('/recommend')
def recommend():
    return render_template('recommend.html')

@app.route('/pred', methods=['POST', 'GET'])
def pred():
    if request.method == 'POST':
        gender = request.form['gender']
        part_time_job = request.form['part_time_job'] == 'true'
        extracurricular_activities = request.form['extracurricular_activities'] == 'true'
        weekly_self_study_hours = int(request.form['weekly_self_study_hours'])
        math_score = int(request.form['math_score'])
        history_score = int(request.form['history_score'])
        physics_score = int(request.form['physics_score'])
        chemistry_score = int(request.form['chemistry_score'])
        biology_score = int(request.form['biology_score'])
        english_score = int(request.form['english_score'])
        geography_score = int(request.form['geography_score'])
        total_score = float(request.form['total_score'])
        average_score = float(request.form['average_score'])

        recommendations, cm_filename, acc, prec = Recommendations(
            gender, part_time_job, extracurricular_activities,
            weekly_self_study_hours, math_score, history_score, physics_score,
            chemistry_score, biology_score, english_score, geography_score,
            total_score, average_score
        )

        return render_template('results.html',
                               recommendations=recommendations,
                               cm_image=cm_filename,
                               accuracy=acc,
                               precision=prec)

    return render_template('home.html')

if __name__ == '__main__':
    app.run(debug=True)
