import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix

# 1. Load the prepared dataset
df = pd.read_csv('data/mvp_prepared_data.csv')

# 2. Create an indicator for students who had an early assessment
df['has_early_assessment'] = df['early_score'].notnull().astype(int)

# Replace missing early scores with -1
df['early_score'] = df['early_score'].fillna(-1)

# 3. Convert categorical features into numerical columns
df_encoded = pd.get_dummies(
    df,
    columns=['highest_education', 'code_module', 'code_presentation'],
    drop_first=True
)

# 4. Define the features (X) and target (y)
X = df_encoded.drop(columns=['id_student', 'target'])
y = df_encoded['target']

# 5. Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 6. Create and train the Random Forest model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    max_depth=10
)

model.fit(X_train, y_train)

# 7. Make predictions on the test set
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

# 8. Display model performance
print("--- Model trained successfully! ---")
print(f"Training set size: {X_train.shape[0]} students")
print(f"Test set size: {X_test.shape[0]} students\n")

print("--- Classification Report ---")
print(classification_report(y_test, y_pred))

print(f"ROC-AUC Score: {roc_auc_score(y_test, y_proba):.4f}")

# 9. Display the most important features
feature_importances = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\n--- Top 5 factors contributing to risk prediction ---")
print(feature_importances.head(5))

# 10. Save the trained model and feature list for future use
joblib.dump(model, 'data/model.joblib')
joblib.dump(X.columns.tolist(), 'data/model_columns.joblib')

print("\n--- Model and feature columns saved successfully in data/ folder! ---")