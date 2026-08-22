import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Set page configuration
st.set_page_config(
    page_title="Early Warning Risk Tool",
    layout="wide"
)

# Title and description
st.title("🎓 Student Dropout Early Warning Tool")
st.write(
    "MVP Tool for Early Risk Prediction and Explanation "
    "(First 30 Days Activity)"
)

# Load the trained model and feature columns
@st.cache_resource
def load_assets():
    model = joblib.load('data/model.joblib')
    columns = joblib.load('data/model_columns.joblib')
    return model, columns


# Try to load the model files
try:
    model, model_columns = load_assets()
except Exception:
    st.error(
        "Error loading model files. "
        "Please ensure step 03 was executed successfully."
    )
    st.stop()


# Sidebar for student data input
st.sidebar.header("📋 Student Profile & Early Activity")

selected_module = st.sidebar.selectbox(
    "Course Module",
    ['AAA', 'BBB', 'CCC', 'DDD', 'EEE', 'FFF', 'GGG']
)

selected_presentation = st.sidebar.selectbox(
    "Presentation",
    ['2013J', '2013B', '2014J', '2014B']
)

education = st.sidebar.selectbox(
    "Highest Education",
    [
        'HE Qualification',
        'A Level or Equivalent',
        'Lower Than A Level',
        'Post Graduate Qualification',
        'No Formal Quals'
    ]
)

studied_credits = st.sidebar.number_input(
    "Studied Credits",
    min_value=30,
    max_value=300,
    value=60,
    step=30
)

num_prev_attempts = st.sidebar.number_input(
    "Previous Attempts",
    min_value=0,
    max_value=10,
    value=0
)


# Early activity during the first 30 days
st.sidebar.subheader("Early Activity (First 30 Days)")

early_clicks = st.sidebar.number_input(
    "Early VLE Clicks",
    min_value=0,
    max_value=5000,
    value=50
)

has_assessment = st.sidebar.checkbox(
    "Has taken an early assessment?",
    value=True
)

if has_assessment:
    early_score = st.sidebar.slider(
        "Early Assessment Score",
        min_value=0,
        max_value=100,
        value=70
    )
else:
    early_score = -1


# Run the analysis when the button is clicked
if st.sidebar.button("Analyze Risk", type="primary"):

    # Prepare the student's input data
    raw_input = {
        'studied_credits': studied_credits,
        'num_of_prev_attempts': num_prev_attempts,
        'early_clicks': early_clicks,
        'early_score': early_score,
        'has_early_assessment': 1 if has_assessment else 0,
        'code_module': selected_module,
        'code_presentation': selected_presentation,
        'highest_education': education
    }

    # Convert the input into a DataFrame
    input_df = pd.DataFrame([raw_input])

    # Convert categorical values into numerical columns
    input_encoded = pd.get_dummies(input_df)

    # Match the input columns with the columns used during model training
    full_input = input_encoded.reindex(
        columns=model_columns,
        fill_value=0
    )

    # Calculate the risk probability
    risk_proba = model.predict_proba(full_input)[0][1]
    risk_percentage = round(risk_proba * 100, 2)


    # ---------------------------------------------------------
    # Risk Prediction
    # ---------------------------------------------------------

    st.subheader("🎯 Risk Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            label="Calculated Risk Score",
            value=f"{risk_percentage}%"
        )

    with col2:

        if risk_percentage >= 50:
            st.error(
                "⚠️ **Status: High Risk**"
            )
            risk_status = "High Risk"

        elif risk_percentage >= 30:
            st.warning(
                "🟡 **Status: Moderate Risk**"
            )
            risk_status = "Moderate Risk"

        else:
            st.success(
                "✅ **Status: Low Risk / On Track**"
            )
            risk_status = "Low Risk"


    st.divider()


    # ---------------------------------------------------------
    # Main Risk Drivers
    # ---------------------------------------------------------

    st.subheader("🔎 Main Risk Drivers")

    st.write(
        "The following early indicators are the main areas "
        "to review for this student:"
    )

    risk_drivers = []

    # Early engagement driver
    if early_clicks < 20:
        risk_drivers.append(
            (
                "🔴 Low Early Engagement",
                f"The student recorded only {early_clicks} VLE clicks "
                "during the first 30 days."
            )
        )
    elif early_clicks < 50:
        risk_drivers.append(
            (
                "🟡 Moderate Early Engagement",
                f"The student recorded {early_clicks} VLE clicks "
                "during the first 30 days."
            )
        )

    # Early assessment driver
    if not has_assessment:
        risk_drivers.append(
            (
                "🔴 No Early Assessment",
                "No assessment result is available from the first 30 days."
            )
        )
    elif early_score < 50:
        risk_drivers.append(
            (
                "🔴 Low Early Assessment Score",
                f"The student's early assessment score is {early_score}/100."
            )
        )
    elif early_score < 70:
        risk_drivers.append(
            (
                "🟡 Moderate Early Assessment Score",
                f"The student's early assessment score is {early_score}/100."
            )
        )

    # Previous attempts driver
    if num_prev_attempts >= 2:
        risk_drivers.append(
            (
                "🟡 Previous Attempts",
                f"The student has {num_prev_attempts} previous attempts."
            )
        )

    # If there are no obvious risk indicators
    if not risk_drivers:
        risk_drivers.append(
            (
                "🟢 No Major Early Warning Indicators",
                "The available early activity and assessment indicators "
                "do not show a major warning sign."
            )
        )

    # Show only the top 3 drivers
    for title, description in risk_drivers[:3]:
        st.warning(f"**{title}**  \n{description}")


    st.divider()


    # ---------------------------------------------------------
    # Detailed Explanation
    # ---------------------------------------------------------

    st.subheader("💡 Detailed Risk Explanation")

    col_exp1, col_exp2 = st.columns(2)

    # Engagement details
    with col_exp1:

        st.write("#### 📊 Engagement Breakdown")

        st.write(
            f"**Early VLE Clicks:** {early_clicks}"
        )

        if early_clicks < 20:
            st.warning(
                "Low VLE activity during the first 30 days."
            )
        else:
            st.info(
                "The student shows active engagement with the platform."
            )

        st.write(
            f"**Early Assessment:** "
            f"{early_score if has_assessment else 'Not available'}"
        )

        if not has_assessment:
            st.warning(
                "No early assessment data is available."
            )
        elif early_score < 50:
            st.warning(
                "The early assessment score is below the warning threshold."
            )
        else:
            st.info(
                "The early assessment performance is satisfactory."
            )


    # Academic background details
    with col_exp2:

        st.write("#### 📚 Academic Background")

        st.write(
            f"**Previous Attempts:** {num_prev_attempts}"
        )

        st.write(
            f"**Registered Credits:** {studied_credits}"
        )

        st.write(
            f"**Education Level:** {education}"
        )

        st.write(
            f"**Course Module:** {selected_module}"
        )

        st.write(
            f"**Presentation:** {selected_presentation}"
        )

  # Recommended Actions Section
        st.write("---")
        st.write("### 🛠️ Recommended Actions / Interventions")
        
        recommendations = []

        if early_clicks < 100:
            st.info("📩 **Follow-up on Engagement:** Reach out to the student to encourage interaction.")
            
        if early_score < 60:
            st.info("📚 **Academic Support:** Offer additional tutoring resources to support academic performance.")
            
        if early_clicks >= 100 and early_score >= 60:
            st.success("✅ **No Immediate Action Required:** Student is meeting engagement and academic expectations.")
      
      
else:

    # Display an instruction before the analysis button is clicked
    st.info(
        "👈 Set student attributes in the sidebar "
        "and click **Analyze Risk** to view prediction and explanation."
    )

    