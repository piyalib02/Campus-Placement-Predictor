import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import pickle

print("1. Loading the FULL dataset...")
# FIX 1:removed nrows=5000 and letting the AI see the whole 1 Lakh rows!
# (PC might freeze for 1-2 minutes here, just let it run)
df = pd.read_csv('student_data.csv')

print("2. Selecting the Top 5 Features...")
features = [
    'cgpa', 
    'coding_skill_score', 
    'internships_count', 
    'projects_count', 
    'hackathons_participated'
]

X = df[features]
y = df['placement_status']              

print("3. Splitting and Training...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# FIX 2: Added 'class_weight=balanced' to stop the AI from blindly guessing "Placed"
# FIX 3: Added 'max_depth=10' so it doesn't overthink the synthetic data
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced', max_depth=10)
model.fit(X_train, y_train)

print("4. Saving the optimized AI...")
with open('placement_model.pkl', 'wb') as file:
    pickle.dump(model, file)

print("Done! 'placement_model.pkl' is updated and strictly trained!")