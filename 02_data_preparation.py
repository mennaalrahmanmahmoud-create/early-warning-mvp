import pandas as pd
import numpy as np

# 1. Read the required OULAD files
df_student = pd.read_csv('data/studentInfo.csv')
df_vle = pd.read_csv('data/studentVle.csv')
df_student_assess = pd.read_csv('data/studentAssessment.csv')
df_assess = pd.read_csv('data/assessments.csv')

# 2. Define the early-warning cutoff point
CUTOFF_DAY = 30

# 3. Create the prediction target
# 1 = Withdrawn or Fail, 0 = Pass or Distinction
df_student['target'] = df_student['final_result'].apply(
    lambda x: 1 if x in ['Withdrawn', 'Fail'] else 0
)

# 4. Calculate early student engagement
# Only activity during the first 30 days is used
vle_early = df_vle[df_vle['date'] <= CUTOFF_DAY]

early_clicks = (
    vle_early
    .groupby(['code_module', 'code_presentation', 'id_student'])['sum_click']
    .sum()
    .reset_index()
)

early_clicks.rename(
    columns={'sum_click': 'early_clicks'},
    inplace=True
)

# 5. Identify assessments that were due during the first 30 days
assess_early = df_assess[df_assess['date'] <= CUTOFF_DAY]

# Keep only student assessment records for these early assessments
student_assess_early = df_student_assess[
    df_student_assess['id_assessment'].isin(assess_early['id_assessment'])
]

# Add module and presentation information
student_assess_early = student_assess_early.merge(
    df_assess[['id_assessment', 'code_module', 'code_presentation']],
    on='id_assessment',
    how='left'
)

# Calculate each student's average early assessment score
early_scores = (
    student_assess_early
    .groupby(['code_module', 'code_presentation', 'id_student'])['score']
    .mean()
    .reset_index()
)

early_scores.rename(
    columns={'score': 'early_score'},
    inplace=True
)

# 6. Merge student information with early engagement and early scores
df_master = df_student.merge(
    early_clicks,
    on=['code_module', 'code_presentation', 'id_student'],
    how='left'
)

df_master = df_master.merge(
    early_scores,
    on=['code_module', 'code_presentation', 'id_student'],
    how='left'
)

# 7. Handle missing engagement values
# No recorded activity means zero recorded clicks
df_master['early_clicks'] = df_master['early_clicks'].fillna(0)

# Keep missing early scores as missing for now.
# A missing score does not necessarily mean the student scored zero.

# 8. Select the features needed for the MVP
selected_features = [
    'id_student',
    'code_module',
    'code_presentation',
    'highest_education',
    'num_of_prev_attempts',
    'studied_credits',
    'early_clicks',
    'early_score',
    'target'
]

df_mvp = df_master[selected_features]

# 9. Save the prepared dataset
df_mvp.to_csv('data/mvp_prepared_data.csv', index=False)

# 10. Display the results
print("--- Data preparation completed successfully! ---")
print(f"Final dataset shape: {df_mvp.shape}")
print("\n--- First 5 rows ---")
print(df_mvp.head())

print("\n--- Missing values ---")
print(df_mvp.isnull().sum())