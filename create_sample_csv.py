import csv
import os
import random

folder_path = os.path.join(os.getcwd(), "data")
os.makedirs(folder_path, exist_ok=True)
file_path = os.path.join(folder_path, "data/large_sample_students_100.csv")

attendance_cols = [f"attendance_{m}" for m in ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"]]
subjects = ["math","science","english","history","geography"]
score_cols = [f"score_{s}" for s in subjects]

headers = ["student_id"] + attendance_cols + score_cols + ["fees_pending", "dropout"]
data = [headers]

for i in range(1, 101):
    attendance_vals = [random.randint(40,100) for _ in range(12)]
    score_vals = [random.randint(30,100) for _ in range(5)]
    fees_pending = random.choice([0,1])
    avg_attendance = sum(attendance_vals)/12
    avg_score = sum(score_vals)/5
    dropout = 1 if avg_attendance < 60 or avg_score < 50 or fees_pending==1 else 0
    data.append([f"S{i:03d}"] + attendance_vals + score_vals + [fees_pending, dropout])

with open(file_path, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerows(data)

print(f"Large sample CSV created at {file_path}")