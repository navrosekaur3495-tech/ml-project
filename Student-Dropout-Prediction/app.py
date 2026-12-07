
import gradio as gr
import pandas as pd
import joblib

# =========================================================
# 1. LOAD TRAINED MODEL AND SAVED FILES
# =========================================================

model = joblib.load("models/best_student_dropout_model.pkl")
target_mapping = joblib.load("models/target_mapping.pkl")
features = list(joblib.load("models/feature_columns.pkl"))
metadata = joblib.load("models/feature_metadata.pkl")

reverse_mapping = {
    value: key for key, value in target_mapping.items()
}

# =========================================================
# 2. CUSTOM CSS
# =========================================================

custom_css = """
.gradio-container {
    max-width: 1250px !important;
    margin: auto !important;
}

.hero {
    background: linear-gradient(120deg, #142640, #24558a);
    color: white;
    padding: 32px;
    border-radius: 16px;
    margin-bottom: 18px;
}

.hero h1 {
    color: white !important;
    font-size: 30px !important;
}

.hero p {
    color: #dce8f7 !important;
    font-size: 15px;
}

.section-heading {
    color: #24558a;
    font-weight: 600;
}

"""

# =========================================================
# 3. PREDICTION FUNCTION
# =========================================================

def predict_student(*values):

    student = pd.DataFrame(
        [values],
        columns=features
    )

    prediction = model.predict(student)[0]

    probabilities = model.predict_proba(student)[0]

    outcome = reverse_mapping[int(prediction)]

    probability_dict = {
        reverse_mapping[int(class_id)]: float(probability)
        for class_id, probability in zip(
            model.classes_,
            probabilities
        )
    }

    result = f"""
    ## Prediction Result

    ### {outcome}

    The trained machine learning model predicts this student's
    academic outcome as **{outcome}**.
    """

    return result, probability_dict


# =========================================================
# 4. FEATURE IMPORTANCE
# =========================================================

def get_feature_importance():

    estimator = model

    # Support models stored inside a Scikit-learn Pipeline
    if hasattr(model, "named_steps"):
        for step in reversed(list(model.named_steps.values())):
            if hasattr(step, "feature_importances_"):
                estimator = step
                break

    if hasattr(estimator, "feature_importances_"):

        importance = pd.DataFrame({
            "Feature": features,
            "Importance": estimator.feature_importances_
        })

        importance = importance.sort_values(
            by="Importance",
            ascending=False
        ).head(10)

        importance["Importance"] = importance["Importance"].round(4)

        return importance

    return pd.DataFrame(
        columns=["Feature", "Importance"]
    )


importance_df = get_feature_importance()

# =========================================================
# 5. BUILD APPLICATION
# =========================================================

with gr.Blocks(
    title="StudentInsight | Academic Outcome Prediction",
    theme=gr.themes.Soft(
        primary_hue="blue",
        neutral_hue="slate"
    ),
    css=custom_css
) as demo:

    # -----------------------------------------------------
    # HEADER
    # -----------------------------------------------------

    gr.HTML("""
    <div class="hero">
        <h1>StudentInsight</h1>
        <p>STUDENT ACADEMIC OUTCOME PREDICTION SYSTEM</p>
        <p>
        An intelligent machine learning application designed
        to predict student academic outcomes using academic,
        demographic and economic information.
        </p>
    </div>
    """)

    # =====================================================
    # TAB 1: OVERVIEW
    # =====================================================

    with gr.Tab("Overview"):

        gr.Markdown("## Project Overview")

        gr.Markdown("""
        StudentInsight is a machine learning based project
        that predicts student academic outcomes.

        The system analyses student-related information and
        classifies the predicted outcome into one of three
        categories:

        - **Dropout:** Student is predicted to discontinue studies.
        - **Enrolled:** Student is predicted to remain enrolled.
        - **Graduate:** Student is predicted to successfully graduate.

        The objective is to demonstrate how machine learning
        can help educational institutions understand patterns
        associated with student academic outcomes.
        """)

        with gr.Row():

            with gr.Column():
                gr.Markdown("### 4,424")
                gr.Markdown("Student Records")

            with gr.Column():
                gr.Markdown(f"### {len(features)}")
                gr.Markdown("Input Features")

            with gr.Column():
                gr.Markdown("### 3")
                gr.Markdown("Prediction Classes")

        gr.Markdown("---")

        gr.Markdown("### Machine Learning Workflow")

        gr.Markdown("""
        **1. Data Collection** → Student academic dataset

        **2. Data Preprocessing** → Cleaning, encoding and scaling

        **3. Model Training** → Logistic Regression, Decision Tree
        and Random Forest

        **4. Model Evaluation** → Performance metrics and comparison

        **5. Prediction** → Predicting student academic outcomes
        """)

        gr.Markdown("---")

        gr.Markdown("### Technologies Used")

        gr.Markdown("""
        Python | Pandas | NumPy | Scikit-learn | Gradio | Joblib
        """)

    # =====================================================
    # TAB 2: PREDICT STUDENT
    # =====================================================

    with gr.Tab("Predict Student"):

        gr.Markdown("## Predict Student Academic Outcome")

        gr.Markdown("""
        Enter the student's information below.
        All input fields are initially set to their saved
        metadata default values.
        """)

        inputs = []

        # PERSONAL AND ADMISSION INFORMATION

        with gr.Accordion(
            "01. Demographic and Admission Details",
            open=True
        ):

            with gr.Row():

                with gr.Column():

                    for col in features[:10]:

                        component = gr.Dropdown(
                            choices=metadata[col]["values"],
                            value=metadata[col]["median"],
                            label=col
                        )

                        inputs.append(component)

                with gr.Column():

                    for col in features[10:19]:

                        component = gr.Dropdown(
                            choices=metadata[col]["values"],
                            value=metadata[col]["median"],
                            label=col
                        )

                        inputs.append(component)

        # ACADEMIC INFORMATION

        with gr.Accordion(
            "02. Academic Performance",
            open=True
        ):

            with gr.Row():

                with gr.Column():

                    for col in features[19:25]:

                        component = gr.Slider(
                            minimum=metadata[col]["minimum"],
                            maximum=metadata[col]["maximum"],
                            value=metadata[col]["median"],
                            step=1 if metadata[col]["integer"] else 0.1,
                            label=col
                        )

                        inputs.append(component)

                with gr.Column():

                    for col in features[25:31]:

                        component = gr.Slider(
                            minimum=metadata[col]["minimum"],
                            maximum=metadata[col]["maximum"],
                            value=metadata[col]["median"],
                            step=1 if metadata[col]["integer"] else 0.1,
                            label=col
                        )

                        inputs.append(component)

        # ECONOMIC INFORMATION

        with gr.Accordion(
            "03. Economic and Macroeconomic Details",
            open=True
        ):

            with gr.Row():

                for col in features[31:]:

                    component = gr.Slider(
                        minimum=metadata[col]["minimum"],
                        maximum=metadata[col]["maximum"],
                        value=metadata[col]["median"],
                        step=1 if metadata[col]["integer"] else 0.1,
                        label=col
                    )

                    inputs.append(component)

        gr.Markdown("---")

        predict_button = gr.Button(
            "Predict Student Outcome",
            variant="primary",
            size="lg"
        )

        outcome_output = gr.Markdown()

        probability_output = gr.Label(
            label="Prediction Probabilities",
            num_top_classes=3
        )

        predict_button.click(
            fn=predict_student,
            inputs=inputs,
            outputs=[
                outcome_output,
                probability_output
            ]
        )

    # =====================================================
    # TAB 3: MODEL INSIGHTS
    # =====================================================

    with gr.Tab("Model Insights"):

        gr.Markdown("## Model Insights and Evaluation")

        gr.Markdown("""
        This section presents information about the trained
        Random Forest model and its important input features.
        """)

        gr.Markdown("### Selected Prediction Model")

        gr.Markdown(f"""
        **Model:** {type(model).__name__}

        **Number of input features:** {len(features)}

        **Prediction classes:** Dropout, Enrolled and Graduate
        """)

        gr.Markdown("---")

        gr.Markdown("### Top 10 Important Features")

        if not importance_df.empty:

            gr.Dataframe(
                value=importance_df,
                interactive=False,
                label="Feature Importance"
            )

        else:

            gr.Markdown(
                "Feature importance is not available "
                "for the loaded model."
            )

        gr.Markdown("---")

        gr.Markdown("""
        ### Understanding Model Evaluation

        The project evaluates classification models using:

        - Accuracy
        - Precision
        - Recall
        - Macro F1-score
        - Confusion Matrix
        - ROC-AUC, where applicable

        Model comparison results and evaluation visualisations
        will be added using the verified results from the
        training experiments.
        """)

    # =====================================================
    # TAB 4: ABOUT PROJECT
    # =====================================================

    with gr.Tab("About Project"):

        gr.Markdown("## About the Project")

        gr.Markdown("""
        ### Project Title

        Early Prediction of Student Academic Dropout and Success

        ### Problem Statement

        Student dropout is an important challenge faced by
        educational institutions. Analysing student academic
        and demographic information can help identify patterns
        associated with different academic outcomes.

        ### Project Objective

        To develop a machine learning classification system
        capable of predicting whether a student is likely to
        Dropout, remain Enrolled, or Graduate.

        ### Dataset

        The project uses the Predict Students' Dropout and
        Academic Success dataset.

        ### Algorithms

        1. Logistic Regression
        2. Decision Tree
        3. Random Forest

        ### Tools and Technologies

        - Python
        - Pandas and NumPy
        - Scikit-learn
        - Gradio
        - Joblib

        ### Conclusion

        This project demonstrates how machine learning can
        be applied to student academic data to identify
        patterns and predict academic outcomes.
        """)


# =========================================================
# 6. LAUNCH APPLICATION
# =========================================================

if __name__ == "__main__":

    demo.launch()
