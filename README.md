# Triage Explorer

Out of the 26 cases labelled red, my XGBoost model identified 25. What did it predict for the one it missed?

**Green.**

I built this project to classify patient records into four triage levels using the [Patient Priority Classification dataset](https://www.kaggle.com/datasets/hossamahmedaly/patient-priority-classification). When I compared the six models, XGBoost had the highest macro F1. Random forest, however, picked up all 26 red cases. So which model would I choose?

That depends on what we want to measure. Macro F1 gives each class equal weight, which helps when 1,128 of the 1,311 test cases are yellow. If we look at red recall alone, a red case classified as orange and a red case classified as green both count as one miss. This is where the confusion matrix helped me understand what the score was missing.

## Try it out

From the project folder, run the following commands. I tested the app with Python 3.14.

```bash
python -m pip install streamlit==1.57.0 xgboost==3.2.0 pandas==3.0.3 numpy==2.4.6 scikit-learn==1.8.0
python -m streamlit run app.py
```

Pick a fictional case from the dropdown. Change the chest pain code and open **Which inputs influenced this prediction?** You can see how each feature moves the predicted class's raw score up or down. The app uses XGBoost's Tree SHAP contributions, so the values add up to the raw score when we include the base value.

The other two tabs show the results from the test set. You can run the demo without downloading the dataset.

## How did I get here?

I started with 6,962 rows. After dropping records with a missing triage label or gender, I had 6,551 left. I one-hot encoded smoking status and residence type, then used a stratified 80/20 split.

I used random forest feature importance to narrow the 20 input columns down to eight. These were plasma glucose, age, BMI, chest pain type, blood pressure, cholesterol, skin thickness and maximum heart rate. The app scales those eight inputs in the same order the model saw during training.

| Model | Macro F1 | Macro recall | Red recall |
|---|---:|---:|---:|
| Logistic regression | 0.8089 | 0.9342 | 0.9615 |
| Logistic regression with feature selection | 0.7889 | 0.9182 | 0.9231 |
| L1 regularisation | 0.6964 | 0.9068 | 0.9615 |
| L2 regularisation | 0.7620 | 0.9355 | 1.0000 |
| Tuned random forest | 0.9567 | 0.9956 | 1.0000 |
| Tuned XGBoost | 0.9861 | 0.9861 | 0.9615 |

[See the notebook](ManaswiniS_MLProject.ipynb) for the EDA, training experiments and SHAP plots.

## Why are the scores so high?

I tried a simpler experiment. How well could a single decision tree do on the same split?

With a maximum depth of eight, it scored **0.9981 macro F1** using all 20 features and **0.9865** using the eight selected features. Even a single tree could separate the classes very well here. I also checked for exact matches between training and test inputs and found none with either set of features.

That still leaves a question about how the original labels were assigned. I couldn't verify the labelling process or rule out related records across the split. I also used the same test set to compare models, so I'd want a fresh dataset before drawing conclusions about performance elsewhere.

### A second look at validation

In the original notebook, I applied SMOTE before running the grid search. This means the validation folds could contain synthetic examples related to the training folds.

For a separate check, I kept the chosen XGBoost settings fixed and ran five-fold cross-validation on the training portion. This time, I fitted the scaler, selected the features and applied SMOTE within each training fold. The mean macro F1 was **0.9893**, with individual scores ranging from 0.9720 to 0.9953. This checks the selected settings and leaves the original tuning process unchanged.

### What about the age groups?

There were 352 test cases over age 65. How many were labelled red? Zero. Reporting 0% red recall here would suggest the model missed every red case in that group. There were none to evaluate, so the app displays N/A.

## Reproduce the checks

Download and extract `patient_priority.csv` from the dataset linked above into the project folder. With the app dependencies installed, run the following commands.

```bash
python -m pip install jupyter imbalanced-learn==0.14.2 matplotlib seaborn shap
python -m jupyter notebook ManaswiniS_MLProject.ipynb
```

You can run the last two sections independently. The first compares all 1,311 predictions and probabilities against the notebook's preprocessing, checks for duplicate inputs, fits the decision trees and tests the Streamlit interface. The second runs the five-fold validation.

The app uses the five pickle files in this folder. Only load pickle files you trust. The scaler was saved with scikit-learn 1.6.1. Version 1.8.0 warns about the difference, so I checked the transformed values against a freshly fitted scaler. The notebook leaves the bundled files alone unless you enable `EXPORT_MODEL`.

This is an educational ML project. I haven't validated it for clinical use.
