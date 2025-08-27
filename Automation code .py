#!/usr/bin/env python
# coding: utf-8

# In[2]:



import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from scipy.stats import chi2_contingency

# Load datasets
fall_enrollment = pd.read_csv("fall_enrollment.csv").drop_duplicates(subset=["id", "census"])
grades = pd.read_csv("grades.csv")
program_data = pd.read_csv("program_data.csv")

# === Step 1: Clean fall_enrollment ===
fall_enrollment['birth_date'] = pd.to_datetime(fall_enrollment['birth_date'], errors='coerce')
fall_enrollment['age'] = fall_enrollment['birth_date'].apply(lambda x: 2021 - x.year if pd.notnull(x) else None)

def compute_race_ethnicity(row):
    visa = row['visa_desc']
    ethn = str(row['ethn_desc']).strip().lower()
    race = row['race_desc']
    if pd.notnull(visa) and visa not in ['PR', 'RF', 'AS']:
        return 'International'
    elif ethn == 'hispanic or latino':
        return 'Hispanic or Latino'
    elif pd.notnull(race):
        return race
    else:
        return 'Unknown'

fall_enrollment['race_ethnicity'] = fall_enrollment.apply(compute_race_ethnicity, axis=1)

# === Step 2: GPA Calculation ===
gpa_scale = {
    "A": 4.0, "A-": 3.7, "B+": 3.3, "B": 3.0, "B-": 2.7,
    "C+": 2.3, "C": 2.0, "C-": 1.7, "D+": 1.3, "D": 1.0, "F": 0.0
}
grades['gpa'] = grades['final_course_grade'].map(gpa_scale)
student_gpa = grades.groupby("id", as_index=False)["gpa"].mean().rename(columns={"gpa": "avg_gpa"})

# === Step 3: Merge datasets ===
wk3 = fall_enrollment[fall_enrollment['census'] == 'WK3']
eot = fall_enrollment[fall_enrollment['census'] == 'EOT']
eot_renamed = eot.rename(columns={'college': 'college_eot', 'degr': 'degree_eot', 'majr': 'major_eot'})
merged_enrollment = wk3.merge(eot_renamed[['id', 'college_eot', 'degree_eot', 'major_eot']], on='id', how='left')
merged = merged_enrollment.merge(student_gpa, on='id', how='left')
program_data.columns = ["college", "degree", "major", "program"]
merged = merged.merge(program_data, left_on=["college", "degr", "majr"], right_on=["college", "degree", "major"], how="left")

student_level_df = merged[[
    'id', 'legal_sex_desc', 'race_ethnicity', 'age', 'college', 'degr', 'majr',
    'college_eot', 'degree_eot', 'major_eot', 'avg_gpa', 'program'
]]

# Add persistence column
student_level_df['persisted'] = student_level_df['college_eot'].notna().astype(int)

# === Save output ===
student_level_df.to_csv("student_level.csv", index=False)


# In[ ]:




