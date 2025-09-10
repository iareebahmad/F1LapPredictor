# train_model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Load dataset
df = pd.read_csv('laps_dataset.csv')
df = df.dropna(subset=['lap_time_s'])
df = df[df['lap_time_s'] > 10]  # removing formation laps

# Features and target
features = [f for f in ['lap_in_stint','TrackTemperature','AirTemperature','Compound','Driver'] if f in df.columns]
X = df[features]
y = df['lap_time_s']

# Identify numeric and categorical features
numeric_feats = [f for f in ['lap_in_stint','TrackTemperature','AirTemperature'] if f in X.columns]
cat_feats = [f for f in ['Compound','Driver'] if f in X.columns]

# Preprocessors
num_transform = Pipeline([('scaler', StandardScaler())]) if numeric_feats else 'passthrough'
cat_transform = OneHotEncoder(handle_unknown='ignore', sparse_output=False) if cat_feats else 'passthrough'

preprocessor = ColumnTransformer([
    ('num', num_transform, numeric_feats),
    ('cat', cat_transform, cat_feats)
])

# Pipelines
pipe_lr = Pipeline([('preprocessor', preprocessor), ('lr', LinearRegression())])
pipe_rf = Pipeline([('preprocessor', preprocessor), ('rf', RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1))])

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train models
print("Training Linear Regression...")
pipe_lr.fit(X_train, y_train)
print("Training Random Forest...")
pipe_rf.fit(X_train, y_train)

# Evaluation function
def evaluate(model, X, y):
    preds = model.predict(X)
    mae = mean_absolute_error(y, preds)
    rmse = np.sqrt(mean_squared_error(y, preds))  # works in all versions
    r2 = r2_score(y, preds)
    return {'MAE': mae, 'RMSE': rmse, 'R2': r2}

# Evaluate both models
for name, model in [('Linear Regression', pipe_lr), ('Random Forest', pipe_rf)]:
    scores = evaluate(model, X_test, y_test)
    print(f"{name} -> MAE: {scores['MAE']:.2f}, RMSE: {scores['RMSE']:.2f}, R2: {scores['R2']:.3f}")

# Save better model
joblib.dump(pipe_rf, 'lap_model.joblib')
print("Saved model to lap_model.joblib")
