# Triage Explorer

## Why I chose this project

I started this as part of my Machine Learning course. I wanted to explore how ML and AI could be used in healthcare, and one question I kept coming back to was how frontline health workers decide whom to attend to first when several patients arrive at the same time.

I was particularly interested in rural healthcare. The [World Health Organization's guideline on rural and remote health workers](https://www.who.int/publications/i/item/9789240024229) discusses the difficulty of recruiting and retaining enough staff in these areas. Even running a digital tool can be a challenge. [WHO's report on electricity in healthcare facilities](https://www.who.int/news-room/fact-sheets/detail/electricity-in-health-care-facilities/) describes how rural facilities often have less reliable power than urban facilities in the same country.

That got me thinking. Given a set of measurements, could I build a preliminary model that assigns a priority level to a patient record? And if it predicts a case as critical, can I see which inputs influenced that prediction?

I used the [Patient Priority Classification dataset on Kaggle](https://www.kaggle.com/datasets/hossamahmedaly/patient-priority-classification). These are the four categories I used in my [notebook](ManaswiniS_MLProject.ipynb).

| Triage level | Meaning in this project | Records after cleaning |
|---|---|---:|
| 🟢 Green | Routine | 440 |
| 🟡 Yellow | Low urgency | 5,636 |
| 🟠 Orange | Urgent | 346 |
| 🔴 Red | Critical | 129 |

Rural healthcare motivated the project. I haven't established that the dataset represents rural clinics or that all eight inputs would be available when a patient arrives. **This is a coursework prototype for exploring ML. It hasn't been validated for patient care.**

## How I approached the problem

1. **Clean the data.** I removed the index column and dropped records with a missing triage label or gender. That left 6,551 of the original 6,962 rows.
2. **Explore the class distribution.** Around 86% of the records were yellow. A model that predicted yellow every time would get roughly 86% accuracy and miss every critical case. That's why I tracked recall for red separately.
3. **Prepare the inputs.** I one-hot encoded smoking status and residence type. I then split the data into 5,240 training and 1,311 test records, keeping the class proportions similar, and fitted the scaler on the training set.
4. **Build a baseline.** I used SMOTE to generate additional examples of the less frequent classes in the training data. I trained logistic regression on all 20 features to see how far a linear model could take me.
5. **Select features and test regularisation.** I ranked the inputs using random forest feature importance. I retrained logistic regression with the top eight features, then tried L1 and L2 regularisation to see how penalising the coefficients affected performance.
6. **Compare tree-based models.** I tuned random forest and XGBoost using grid search with three-fold stratified cross-validation. I used macro F1 to compare the models because it gives each class equal weight.

The final eight inputs were plasma glucose, age, BMI, chest pain type, blood pressure, cholesterol, skin thickness and maximum heart rate.

## What influenced the prediction?

Feature importance helped me choose the inputs. I still wanted to know why the model predicted red for one particular case. That's where I used SHAP (SHapley Additive exPlanations).

In the notebook, I used SHAP summary plots to look at patterns across the test set. In the Streamlit app, you can explore one prediction at a time.

Try **04 · Red** and open **Which inputs influenced this prediction?** For this fictional case, chest pain type made the largest positive contribution to the model's red score, followed by age and blood pressure. Change an input and see how the explanation changes.

The [Tree SHAP](https://shap.readthedocs.io/en/latest/generated/shap.TreeExplainer.html) values add up with the base value to give the model's raw score for that class. They explain the model's calculation. They don't tell us what caused a patient's condition.

## Results

| Model | Macro F1 | Macro recall | Red recall |
|---|---:|---:|---:|
| Logistic regression, all features | 0.8089 | 0.9342 | 0.9615 |
| Logistic regression, eight features | 0.7889 | 0.9182 | 0.9231 |
| Logistic regression with L1 | 0.6964 | 0.9068 | 0.9615 |
| Logistic regression with L2 | 0.7620 | 0.9355 | 1.0000 |
| Tuned random forest | 0.9567 | **0.9956** | 1.0000 |
| Tuned XGBoost | **0.9861** | 0.9861 | 0.9615 |

I used XGBoost in the app because it had the highest macro F1 among the six experiments. But when I looked at the confusion matrix, one prediction stood out. **XGBoost identified 25 of the 26 red cases and classified the remaining one as green.** Random forest and L2 logistic regression identified all 26.

With just 26 red cases, one miss changes red recall by almost four percentage points. The subgroup analysis brought up a similar issue. Among the 352 test records for people over 65, there were no red cases at all. The app shows N/A for red recall in that group because there's nothing to measure.

### Why are the scores so close to 1?

I went back and tried a single decision tree with a maximum depth of eight. On the same test split, it scored **0.9981 macro F1** with all 20 features and **0.9865** with the selected eight. Even this simpler model could separate the labels remarkably well. I found no exact matches between training and test inputs in either experiment, although I couldn't verify how the labels were originally assigned or rule out related records across the split.

The dataset size alone doesn't explain the high scores. Adding more records could raise, lower or barely change them. I'd use [learning curves](https://scikit-learn.org/stable/modules/learning_curve.html) to see how performance changes with training set size. To find out how well the model transfers to a different setting, I'd need to test it on independently collected data.

I also revisited my validation process. In the original grid search, I applied SMOTE before dividing the training data into folds. That could put related synthetic examples on both sides of a fold. I repeated validation with the chosen XGBoost settings fixed, fitting the scaler, selecting features and applying SMOTE separately inside each training fold. The five-fold mean macro F1 was **0.9893**. This checks the chosen settings on the same data source. It doesn't repeat the entire tuning process.

## Running the app

From the project folder, run

```bash
streamlit run app.py
```

Choose one of the four fictional cases, edit the inputs or select **Reset case**. The **Model comparison** and **Subgroup analysis** tabs show the original test results. The app runs without the Kaggle CSV.

<details>
<summary>Setting up a new environment or running the notebook</summary>

I tested the app with Python 3.14 and these package versions.

```bash
python -m pip install streamlit==1.57.0 xgboost==3.2.0 pandas==3.0.3 numpy==2.4.6 scikit-learn==1.8.0
```

The saved scaler uses scikit-learn 1.6.1, so 1.8.0 displays a version warning. I checked the scaled inputs against a freshly fitted scaler and verified that the app reproduced the notebook pipeline's predictions and probabilities for all 1,311 test records.

For the notebook, download and extract `patient_priority.csv` from Kaggle into the project folder, then run

```bash
python -m pip install jupyter imbalanced-learn==0.14.2 matplotlib seaborn shap
python -m jupyter notebook ManaswiniS_MLProject.ipynb
```

The last two sections run independently of the training cells. They check the app against the test split and run five-fold validation. Leave `EXPORT_MODEL` set to `False` to keep the bundled model files unchanged.

</details>

## What's in the codebase?

| File | Purpose |
|---|---|
| [ManaswiniS_MLProject.ipynb](ManaswiniS_MLProject.ipynb) | Data exploration, model training, SHAP plots, subgroup analysis and verification |
| [app.py](app.py) | Streamlit interface, preprocessing, predictions and explanations |
| `best_model.pkl` | Trained XGBoost classifier |
| `scaler.pkl` | Scaling parameters fitted on the training data |
| `model_features.pkl` | Original 20 input columns in the order expected by the scaler |
| `top_features.pkl` | Eight selected features in the order expected by XGBoost |
| `class_mapping.pkl` | Mapping from numeric predictions to the four colours |
| `README.md` and `.gitignore` | Project documentation and rules for keeping local files out of Git |

## Where I'd take this next

The first thing I'd ask a frontline health worker is **which of these eight measurements do you actually have when someone walks in?** If cholesterol or plasma glucose results aren't available, I'd train a second model using only the information available at intake and compare how often each model misses a red case.

I'd also like to work with clinicians to define the cost of different errors. A red case predicted as orange and one predicted as green both count as a single miss in red recall. I'd like to evaluate those errors separately, then test the models on independent records with enough critical cases to compare age groups.

Finally, I'd test whether the app can run reliably on the hardware available at a rural facility, including when internet access is intermittent.
