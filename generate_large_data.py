import pandas as pd
import numpy as np
import random

# --- Configuration ---
NUM_ROWS = 1200  # Generate 1200 entries
OUTPUT_FILENAME = "large_test_data.csv"

# --- Possible Values ---
departments = ["Sales", "Engineering", "Marketing", "HR", "Finance", "Support"]
genders = ["Male", "Female", "Other", None] # Include None for missing values
performance_ratings = [1, 2, 3, 4, 5, None] # Include None for missing values
education_levels = ["High School", "Bachelor's", "Master's", "PhD", None]

# --- Generate Data ---
data = []
for i in range(NUM_ROWS):
    dept = random.choice(departments)
    
    # Base experience and salary based on department (with noise)
    if dept == "Engineering":
        base_exp = random.uniform(1, 15)
        base_salary = 60000 + base_exp * 4000 + random.gauss(0, 10000)
    elif dept == "Sales":
        base_exp = random.uniform(1, 20)
        base_salary = 50000 + base_exp * 2000 + random.gauss(0, 8000)
    elif dept == "Marketing":
        base_exp = random.uniform(1, 10)
        base_salary = 55000 + base_exp * 3000 + random.gauss(0, 9000)
    else: # HR, Finance, Support
        base_exp = random.uniform(1, 18)
        base_salary = 52000 + base_exp * 2500 + random.gauss(0, 7000)
        
    experience = round(base_exp, 1)
    salary = round(max(40000, base_salary), 0) # Ensure minimum salary
    
    age = round(22 + experience + random.uniform(0, 10) + random.gauss(0, 3))
    age = max(18, age) # Ensure minimum age
    
    gender = random.choice(genders)
    
    rating = random.choice(performance_ratings)
    
    education = random.choice(education_levels)
    
    # Simulate leaving company (more likely with lower salary/rating, higher experience)
    leave_prob = 0.05
    if salary < 60000: leave_prob += 0.1
    if rating is not None and rating < 3: leave_prob += 0.15
    if experience > 10: leave_prob += 0.05
    left = "Yes" if random.random() < leave_prob else "No"

    # Introduce some missing values randomly
    if random.random() < 0.05: age = None
    if random.random() < 0.08: experience = None
    # Gender and Rating already have Nones
    if random.random() < 0.03: education = None
    # Don't make salary None often, as it's a likely target
    if random.random() < 0.01: salary = None 
        
    data.append({
        "Department": dept,
        "Age": age,
        "Experience_Years": experience,
        "Gender": gender,
        "Education_Level": education,
        "Performance_Rating": rating,
        "Salary": salary,
        "Left_Company": left
    })

# --- Create DataFrame and Save ---
df = pd.DataFrame(data)

# Shuffle rows
df = df.sample(frac=1).reset_index(drop=True)

df.to_csv(OUTPUT_FILENAME, index=False)

print(f"Successfully generated {NUM_ROWS} entries and saved to '{OUTPUT_FILENAME}'")
print("\nFirst 5 rows:")
print(df.head())
print("\nInfo:")
df.info()
print("\nMissing Values Count:")
print(df.isnull().sum())

