# 🎓 Campus Placement Predictor AI

**Live Demo:** [Click here to view the live web app](https://campus-placement-predictor-r9mk.onrender.com)

## 📌 About the Project
This is an end-to-end Machine Learning web application developed as part of an MCA academic project. It predicts the likelihood of a student securing a campus placement based on their academic and extracurricular metrics. 

The core AI model is trained on a robust dataset of 100,000 student records and has been optimized to focus on the top 5 most impactful hiring features.

## 🚀 Key Features
* **Machine Learning Engine:** Powered by a `RandomForestClassifier` for high-accuracy predictions.
* **Feature Selection:** Optimized to process core metrics (CGPA, Coding Skills, Internships, Projects, and Hackathons).
* **Business Logic Guardrails:** Implemented custom backend logic to handle Out-Of-Distribution (OOD) inputs and extreme edge cases (e.g., preventing the AI from hallucinating on 0.0 CGPA inputs).
* **Web Interface:** A responsive, user-friendly HTML/CSS frontend form.
* **Cloud Deployment:** Fully containerized and deployed on Render using a production-ready Gunicorn server.

## 💻 Tech Stack
* **Language:** Python 3.14
* **Machine Learning:** Scikit-Learn, Pandas
* **Backend Framework:** Flask
* **Production Server:** Gunicorn
* **Frontend:** HTML5, CSS3
* **Deployment:** Render, GitHub

## 🛠️ How to Run Locally

If you want to run this project on your own machine, follow these steps:

1. Clone the repository:
   `git clone https://github.com/piyalib02/Campus-Placement-Predictor.git`

2. Navigate into the directory:
   `cd Campus-Placement-Predictor`

3. Install the required dependencies:
   `pip install -r requirements.txt`

4. Start the Flask server:
   `python app.py`

5. Open your browser and go to `http://127.0.0.1:5000`
