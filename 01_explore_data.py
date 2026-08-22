# Line 1: Import pandas for working with data tables
import pandas as pd

# Line 2: Read the student information file and store it in a variable
df_student_info = pd.read_csv('data/studentInfo.csv')

# Line 3: Display the first 5 rows to understand the structure of the data
print("--- First 5 rows of the student information table ---")
print(df_student_info.head())

# Line 4: Display information about the dataset size and columns
print("\n--- Dataset size and column information ---")
print(df_student_info.info())

# Line 5: Count students by their final result
print("\n--- Distribution of students by final result ---")
print(df_student_info['final_result'].value_counts())

# Line 6: Read the student assessment data
df_student_assess = pd.read_csv('data/studentAssessment.csv')

# Line 7: Display the first 5 rows of the assessment data
print("\n--- First 5 rows of the assessment data ---")
print(df_student_assess.head())

# Line 8: Show statistics for student scores
print("\n--- Score statistics ---")
print(df_student_assess['score'].describe())

# Line 9: Read student interaction data from the online learning platform
df_student_vle = pd.read_csv('data/studentVle.csv')

# Line 10: Show statistics for student activity (clicks)
print("\n--- Student engagement statistics (sum_click) ---")
print(df_student_vle['sum_click'].describe())