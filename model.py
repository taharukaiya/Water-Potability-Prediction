import pandas as pd
import numpy as np
import pickle
import gradio as gr
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
import warnings
warnings.filterwarnings('ignore')



df = pd.read_csv('water_potability.csv')
print(df.head())
print(f"\nDataset Shape: {df.shape}")
print(f"  - Rows: {df.shape[0]}")
print(f"  - Columns: {df.shape[1]}")
print(f"\nColumn Names: {list(df.columns)}")
print(f"\nData Types:\n{df.dtypes}")
print(f"\nBasic Statistics:\n{df.describe()}")



# Identifying Missing Values
print(df.isnull().sum())
print(f"Total missing values: {df.isnull().sum().sum()}")

# Handling Missing Values using Median Imputation
imputer = SimpleImputer(strategy='median')
df_imputed = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)
print(f"Missing values imputed using median strategy")
print(f"Missing values after imputation: {df_imputed.isnull().sum().sum()}")

# Outlier Detection and Removal (IQR Method)
Q1 = df_imputed.quantile(0.25)
Q3 = df_imputed.quantile(0.75)
IQR = Q3 - Q1
outlier_condition = ~((df_imputed < (Q1 - 1.5 * IQR)) | (df_imputed > (Q3 + 1.5 * IQR))).any(axis=1)
df_clean = df_imputed[outlier_condition].copy()
print(f"Outliers removed using IQR method")
print(f"Original dataset size: {df_imputed.shape[0]}")
print(f"Dataset size after outlier removal: {df_clean.shape[0]}")
print(f"Outliers removed: {df_imputed.shape[0] - df_clean.shape[0]}")

# Feature Engineering (Creating new features)
df_clean['Sulfate_Hardness_Ratio'] = df_clean['Sulfate'] / (df_clean['Hardness'] + 1e-5)
df_clean['pH_Turbidity_Interaction'] = df_clean['ph'] * df_clean['Turbidity']
print(f"Created new feature: Sulfate_Hardness_Ratio")
print(f"Created new feature: pH_Turbidity_Interaction")
print(f"Total features after engineering: {df_clean.shape[1]}")

# Separating Features and Target Variable
X = df_clean.drop('Potability', axis=1)
y = df_clean['Potability']
print(f"Features (X) shape: {X.shape}")
print(f"Target (y) shape: {y.shape}")
print(f"Target distribution:\n{y.value_counts()}")
print(f"  Class 0 (Not Potable): {(y == 0).sum()} ({(y == 0).sum()/len(y)*100:.2f}%)")
print(f"  Class 1 (Potable): {(y == 1).sum()} ({(y == 1).sum()/len(y)*100:.2f}%)")

# Train-Test Split with Stratification
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"Training set size: {X_train.shape[0]} samples")
print(f"Testing set size: {X_test.shape[0]} samples")



pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', RandomForestClassifier(random_state=42))
])

print("\nPipeline structure:")
for idx, (name, transformer) in enumerate(pipeline.steps, 1):
    print(f"  {idx}. {name}: {type(transformer).__name__}")

pipeline.fit(X_train, y_train)
print("Model training completed successfully!")

# Get training accuracy
train_predictions = pipeline.predict(X_train)
train_accuracy = accuracy_score(y_train, train_predictions)
print(f"\nTraining Accuracy: {train_accuracy:.4f} ({train_accuracy*100:.2f}%)")



print("\nPerforming 5-Fold Cross-Validation...")
cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring='accuracy')

print(f"\nCross-Validation Results (5-Fold):")
for fold, score in enumerate(cv_scores, 1):
    print(f"  Fold {fold}: {score:.4f} ({score*100:.2f}%)")

print(f"\nAverage CV Score: {cv_scores.mean():.4f} ({cv_scores.mean()*100:.2f}%)")
print(f"Standard Deviation: {cv_scores.std():.4f} (±{cv_scores.std()*100:.2f}%)")
print(f"Score Range: [{cv_scores.min():.4f}, {cv_scores.max():.4f}]")

print("\nInterpretation:")
print(f"  The model shows {'good' if cv_scores.std() < 0.05 else 'moderate'} consistency across folds")
print(f"  with a standard deviation of {cv_scores.std():.4f}.")



param_grid = {
    'classifier__n_estimators': [100, 200, 300],
    'classifier__max_depth': [10, 20, 30, None],
    'classifier__min_samples_split': [2, 5, 10],
    'classifier__min_samples_leaf': [1, 2, 4]
}

print("\nHyperparameter Grid for GridSearchCV:")
for param, values in param_grid.items():
    print(f"  {param}: {values}")

total_combinations = np.prod([len(v) for v in param_grid.values()])
print(f"\nTotal parameter combinations to test: {total_combinations}")
print(f"With 5-fold CV, total model fits: {total_combinations * 5}")

print("\nRunning GridSearchCV (this may take a few minutes)...")
grid_search = GridSearchCV(
    pipeline, 
    param_grid, 
    cv=5, 
    n_jobs=-1, 
    scoring='accuracy',
    verbose=1
)
grid_search.fit(X_train, y_train)

print("\nHyperparameter tuning completed!")
print(f"\nBest Parameters Found:")
for param, value in grid_search.best_params_.items():
    print(f"  {param}: {value}")

print(f"\nBest Cross-Validation Score: {grid_search.best_score_:.4f} ({grid_search.best_score_*100:.2f}%)")

# Display top 5 parameter combinations
print("\nTop 5 Parameter Combinations:")
results_df = pd.DataFrame(grid_search.cv_results_)
top_5 = results_df.nsmallest(5, 'rank_test_score')[['params', 'mean_test_score', 'std_test_score']]
for idx, row in top_5.iterrows():
    print(f"  Rank {row.name + 1}: Score={row['mean_test_score']:.4f} (±{row['std_test_score']:.4f})")



best_model = grid_search.best_estimator_
print("\nBest model selected from hyperparameter tuning results!")
print("\nFinal Model Configuration:")
print(f"  Pipeline Steps: {[step[0] for step in best_model.steps]}")
print(f"  Classifier: {type(best_model.named_steps['classifier']).__name__}")
print(f"\nOptimized Hyperparameters:")
for param, value in grid_search.best_params_.items():
    clean_param = param.replace('classifier__', '')
    print(f"  {clean_param}: {value}")



y_pred = best_model.predict(X_test)

print("\nComprehensive Performance Metrics:")
print(f"\n1. Accuracy: {accuracy_score(y_test, y_pred):.4f} ({accuracy_score(y_test, y_pred)*100:.2f}%)")
print(f"2. Precision: {precision_score(y_test, y_pred, average='weighted'):.4f}")
print(f"3. Recall: {recall_score(y_test, y_pred, average='weighted'):.4f}")
print(f"4. F1-Score: {f1_score(y_test, y_pred, average='weighted'):.4f}")

print("\n5. Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)
print(f"\n   True Negatives (TN): {cm[0][0]}")
print(f"   False Positives (FP): {cm[0][1]}")
print(f"   False Negatives (FN): {cm[1][0]}")
print(f"   True Positives (TP): {cm[1][1]}")

print("\n6. Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Not Potable', 'Potable']))

print("\n7. Model Comparison:")
print(f"   Training Accuracy: {train_accuracy:.4f}")
print(f"   CV Average Accuracy: {cv_scores.mean():.4f}")
print(f"   Test Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print(f"   Overfitting Check: {'Minimal' if abs(train_accuracy - accuracy_score(y_test, y_pred)) < 0.1 else 'Possible'}")



with open('water_model.pkl', 'wb') as f:
    pickle.dump(best_model, f)
print("\nBest model saved as 'water_model.pkl'")
print("  This file contains the complete pipeline (Scaler + Trained Classifier)")

# Save feature names for later use
feature_names = X.columns.tolist()
with open('feature_names.pkl', 'wb') as f:
    pickle.dump(feature_names, f)
print("Feature names saved as 'feature_names.pkl'")

print("\n" + "="*70)
print("MODEL TRAINING PHASE COMPLETED SUCCESSFULLY!")
print("="*70)



def predict_water_potability(ph, hardness, solids, chloramines, sulfate, conductivity, organic_carbon, trihalomethanes, turbidity):
    ratio = sulfate / hardness
    features = np.array([[ph, hardness, solids, chloramines, sulfate, 
                          conductivity, organic_carbon, trihalomethanes, 
                          turbidity, ratio]])
    
    with open('water_model.pkl', 'rb') as f:
        loaded_model = pickle.load(f)
    
    prediction = loaded_model.predict(features)[0]
    
    if prediction == 1:
        return "Safe to Drink (Potable)"
    else:
        return "Unsafe to Drink (Not Potable)"


interface = gr.Interface(
    fn=predict_water_potability,
    inputs=[
        gr.Slider(0, 14, step=0.1, label="pH Level", info="Recommended: 6.5 - 8.5", value=7),
        gr.Slider(0, 500, step=1, label="Hardness (mg/L)", info="Typical: 50-300", value=200),
        gr.Slider(0, 50000, step=100, label="Solids (ppm)", info="Typical: 500-30000", value=20000),
        gr.Slider(0, 15, step=0.1, label="Chloramines (ppm)", info="WHO guideline: <4", value=7),
        gr.Slider(0, 500, step=1, label="Sulfate (mg/L)", info="WHO guideline: <250", value=300),
        gr.Slider(0, 1000, step=1, label="Conductivity (μS/cm)", info="Typical: 50-800", value=400),
        gr.Slider(0, 30, step=0.1, label="Organic Carbon (ppm)", info="Typical: 2-20", value=15),
        gr.Slider(0, 150, step=1, label="Trihalomethanes (μg/L)", info="WHO guideline: <80", value=60),
        gr.Slider(0, 10, step=0.1, label="Turbidity (NTU)", info="WHO guideline: <5", value=4)
    ],
    outputs="text",
    title="Water Safety Predictor",
    theme="soft"
)

interface.launch(share=True)