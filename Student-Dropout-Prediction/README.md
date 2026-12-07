
# Early Prediction of Student Academic Dropout and Success

## Project Overview

This project uses Machine Learning algorithms to predict student academic outcomes. It classifies students into three categories:

- Dropout
- Enrolled
- Graduate

The objective is to use student academic, demographic, and socioeconomic information to identify patterns associated with academic success and dropout.

## Dataset

Dataset: Predict Students' Dropout and Academic Success

Source: UCI Machine Learning Repository

- Total records: 4,424
- Input features used: 34
- Target classes: 3

## Machine Learning Algorithms

Three algorithms were implemented:

1. Logistic Regression
2. Decision Tree Classifier
3. Random Forest Classifier

Random Forest was selected as the best-performing model based on Macro F1-score.

## Model Performance

| Metric | Random Forest |
|---|---:|
| Training Accuracy | 100% |
| Testing Accuracy | 78.2% |
| Precision | 74.0% |
| Recall | 69.5% |
| Macro F1-score | 70.7% |

## Technologies Used

- Python
- Google Colab
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Gradio
- Joblib

## Project Features

- Data exploration and preprocessing
- Training and comparison of three ML models
- Confusion matrix visualization
- ROC curve and AUC evaluation
- Random Forest feature importance
- Interactive prediction interface
- Saved model for independent predictions

## Project Structure

```text
Student-Dropout-Prediction/
│
├── app.py
├── requirements.txt
├── README.md
│
└── models/
    ├── best_student_dropout_model.pkl
        ├── target_mapping.pkl
            ├── feature_columns.pkl
                └── feature_metadata.pkl
                ```

                ## How to Run the Project

                1. Install Python.
                2. Install the required libraries:

                   pip install -r requirements.txt

                   3. Run the application:

                      python app.py

                      4. Open the local Gradio URL displayed in the terminal.

                      ## Limitations

                      - The model uses second-semester academic information, so it is not an admission-stage early-warning model.
                      - The current interface uses encoded categorical values.
                      - The training accuracy is higher than the testing accuracy, indicating possible overfitting.
                      - Predictions are estimates and should not be used as definitive academic decisions.

                      ## Future Scope

                      - Develop an earlier-warning model using admission and first-semester data.
                      - Improve prediction performance for the Enrolled category.
                      - Add more user-friendly categorical input options.
                      - Deploy the application online.

                      ## Conclusion

                      This project demonstrates how machine learning can be applied to student academic data to identify patterns and predict academic outcomes.
                      
