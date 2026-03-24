from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

with open('placement_model.pkl', 'rb') as file:
    model = pickle.load(file)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Grab the numbers from your HTML form
    cgpa = float(request.form['cgpa'])
    coding = float(request.form['coding_skill_score'])
    internships = int(request.form['internships_count'])
    projects = int(request.form['projects_count'])
    hackathons = int(request.form['hackathons_participated'])

    # --- THE BUSINESS LOGIC GUARDRAIL ---
    # If the stats are critically low, then bypass the AI and automatically return "Not Placed"
    if cgpa < 5.0 or coding < 30:
        result = "Warning: Student Might Not Be Placed ⚠️"
        return render_template('index.html', prediction_text=result)
    # ------------------------------------

    # If the student has realistic stats, put them in a DataFrame for the AI
    input_data = pd.DataFrame([[cgpa, coding, internships, projects, hackathons]], 
                              columns=[
                                  'cgpa', 
                                  'coding_skill_score', 
                                  'internships_count', 
                                  'projects_count', 
                                  'hackathons_participated'
                              ])

    # Asking the AI to predict
    prediction = model.predict(input_data)[0]

    if prediction == 'Placed':
        result = "Great News! Student Will be Placed 🎉"
    else:
        result = "Warning: Student Might Not Be Placed ⚠️"

    return render_template('index.html', prediction_text=result)

if __name__ == '__main__':
    app.run(debug=True)