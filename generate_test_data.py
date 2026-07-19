import os
import json
import random
import pandas as pd
import numpy as np

# Ensure data directory exists
os.makedirs("data", exist_ok=True)

# Load feature names
with open("model/feature_names.json", "r") as f:
    feature_names = json.load(f)

def generate_student(student_id):
    student = {"student_id": student_id}
    
    # 1. Binary features (0 or 1)
    binary_feats = [
        "Tuition fees up to date", "Debtor", "Scholarship holder", 
        "Displaced", "International", "Educational special needs", 
        "Gender", "Daytime/evening attendance"
    ]
    for feat in binary_feats:
        if feat in feature_names:
            student[feat] = random.choice([0, 1])
            
    # Some logical overrides for realism:
    if student.get("Scholarship holder") == 1:
        student["Tuition fees up to date"] = 1
        student["Debtor"] = 0
        
    # 2. Categorical/Ordinal
    cat_feats = [
        "Marital Status", "Application mode", "Application order", 
        "Course", "Previous qualification", "Mother's qualification", 
        "Father's qualification", "Mother's occupation", "Father's occupation"
    ]
    for feat in cat_feats:
        if feat in feature_names:
            # Random category IDs (typical of UCI dataset)
            student[feat] = random.randint(1, 15)
            
    # 3. Age
    if "Age at enrollment" in feature_names:
        student["Age at enrollment"] = int(np.random.normal(22, 5))
        student["Age at enrollment"] = max(18, student["Age at enrollment"])
        
    # 4. Grades (UCI dataset uses 0-200 scale usually, or 0-20)
    # Let's use 100-180 for realism
    grade_feats = ["Previous qualification (grade)", "Admission grade"]
    for feat in grade_feats:
        if feat in feature_names:
            student[feat] = round(random.uniform(100.0, 180.0), 1)

    # 5. Coursework (Units)
    enrolled_1 = random.randint(5, 8)
    evals_1 = enrolled_1 + random.randint(0, 4)
    approved_1 = random.randint(0, enrolled_1)
    grade_1 = random.uniform(10, 18) if approved_1 > 0 else 0.0

    enrolled_2 = random.randint(5, 8)
    evals_2 = enrolled_2 + random.randint(0, 4)
    approved_2 = random.randint(0, enrolled_2)
    grade_2 = random.uniform(10, 18) if approved_2 > 0 else 0.0

    units_logic = {
        "Curricular units 1st sem (enrolled)": enrolled_1,
        "Curricular units 1st sem (evaluations)": evals_1,
        "Curricular units 1st sem (approved)": approved_1,
        "Curricular units 1st sem (grade)": round(grade_1, 1),
        "Curricular units 1st sem (without evaluations)": random.randint(0, 2),
        "Curricular units 2nd sem (enrolled)": enrolled_2,
        "Curricular units 2nd sem (evaluations)": evals_2,
        "Curricular units 2nd sem (approved)": approved_2,
        "Curricular units 2nd sem (grade)": round(grade_2, 1),
        "Curricular units 2nd sem (without evaluations)": random.randint(0, 2)
    }
    
    for feat, val in units_logic.items():
        if feat in feature_names:
            student[feat] = val

    # 6. Macro Economics
    macro = {
        "Unemployment rate": round(random.uniform(7.0, 16.0), 1),
        "Inflation rate": round(random.uniform(0.5, 3.5), 1),
        "GDP": round(random.uniform(-3.0, 3.5), 2)
    }
    for feat, val in macro.items():
        if feat in feature_names:
            student[feat] = val
            
    # Make sure all features exist (fallback to 0)
    for f in feature_names:
        if f not in student:
            student[f] = 0.0

    return student

# Generate 50 students
print("Generating 50 synthetic students for testing...")
students = [generate_student(f"STU{str(i).zfill(4)}") for i in range(1, 51)]

df = pd.DataFrame(students)
# Ensure columns match exact order of feature_names + student_id
cols = ["student_id"] + feature_names
df = df[cols]

out_path = "data/sample_students.csv"
df.to_csv(out_path, index=False)
print(f"✅ Generated {len(df)} records at {out_path}")
print("You can now upload this file in the 'Upload & Predict' page.")
