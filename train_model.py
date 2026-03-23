import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import pickle

print("1. Loading the dataset...")
df = pd.read_csv('student_data.csv', nrows=5000)

print("2. Cleaning and Encoding data...")
# Updated to match the lowercase 'student_id' in your CSV
if 'student_id' in df.columns:
    df = df.drop('student_id', axis=1)

# --- THE BULLETPROOF ENCODER ---
encoders = {}
for column in df.columns:
    if not pd.api.types.is_numeric_dtype(df[column]):
        le = LabelEncoder()
        df[column] = le.fit_transform(df[column].astype(str))
        encoders[column] = le
# -------------------------------

print("3. Splitting the data...")
# Updated to match the lowercase target column
# (Assuming the final column is named 'placement_status'. If it is just 'placement', change it here)
target_column = 'placement_status' 

X = df.drop(target_column, axis=1) 
y = df[target_column]              

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("4. Training the AI Model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

print("5. Testing Accuracy...")
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"Success! Model Accuracy: {accuracy * 100:.2f}%")

print("6. Saving the AI to a file...")
with open('placement_model.pkl', 'wb') as file:
    pickle.dump({'model': model, 'encoders': encoders}, file)

print("Done! 'placement_model.pkl' is ready for the web server.")