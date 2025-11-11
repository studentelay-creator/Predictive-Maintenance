import pandas as pd
from failure_label import prepare_failure_dataset
from features import engineer_features
import matplotlib.pyplot as plt
import pickle
from eda import run_eda
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


df_raw = pd.read_csv("/final_submit/MetroPT3.csv", parse_dates=["timestamp"])
df_raw.rename(columns={'Unnamed: 0': 'Timesteps'}, inplace=True)
print("Raw data shape:", df_raw.shape)
print("Raw data sample:\n", df_raw.head())


# Step 2: Define known failure windows
failure_windows = [
    ("2020-04-18 00:00", "2020-04-18 23:59"),
    ("2020-05-29 23:30", "2020-05-30 06:00"),
    ("2020-06-05 10:00", "2020-06-07 14:30"),
    ("2020-07-15 14:30", "2020-07-15 19:00")
]
failure_windows = [(pd.to_datetime(start), pd.to_datetime(end)) for start, end in failure_windows]

# Step 3: Preprocess and label
df_labeled = prepare_failure_dataset(df_raw, failure_windows)
print("Labeled data shape:", df_labeled.shape)
print("Class distribution after labeling:\n", df_labeled["failure_in_60sec"].value_counts())
# EDA after labeling 
run_eda(df_labeled)  # Now 'failure_in_60sec' exists


# Step 4: Feature engineering
df_final = engineer_features(df_labeled)
print("Final data shape after feature engineering:", df_final.shape)


# Step 5: Prepare training data
X = df_final.drop(columns=["failure_in_60sec", "timestamp"])
y = df_final["failure_in_60sec"]


def train_models(df):
    X = df.drop(columns=["failure_in_60sec", "timestamp"])
    y = df["failure_in_60sec"]

    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    # Random Forest
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)

    # XGBoost
    xgb_model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric="logloss"
    )
    xgb_model.fit(X_train, y_train)

    return rf_model, xgb_model, X_test, y_test, scaler, X

    
if __name__ == "__main__":
    rf_model, xgb_model, X_test, y_test,scaler, X = train_models(df_final)
    print("Training complete.")
    print("Random Forest model:", rf_model)
    print("XGBoost model:", xgb_model)
    print("X_test shape:", X_test.shape)
    print("y_test distribution:\n", y_test.value_counts())

    # Plot class distribution
    plt.figure(figsize=(4,3))
    y.value_counts().plot(kind="bar")
    plt.title("Class Distribution")
    plt.xlabel("Failure in 60 sec")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig("plots/class_distribution.png")
    plt.show()

# Plot feature importances for Random Forest (top 10, descending order)
    importances = rf_model.feature_importances_
    features = list(X.columns)  # Convert to list for safe indexing
    indices = importances.argsort()[::-1]
    N = 10  # Number of top features to plot
    top_indices = indices[:N]
    top_features = [features[i] for i in top_indices]
    top_importances = importances[top_indices]

    plt.figure(figsize=(8,5))
    plt.barh(top_features[::-1], top_importances[::-1])  # Most important at top
    plt.title("Random Forest Feature Importances")
    plt.tight_layout()
    plt.savefig("plots/eda_rf_feature_importances.png")
    plt.show()
# Plot feature importances for XGBoost (top 10, descending order)
    xgb_importances = xgb_model.feature_importances_
    xgb_indices = xgb_importances.argsort()[::-1]
    xgb_top_indices = xgb_indices[:N]
    xgb_top_features = [features[i] for i in xgb_top_indices]
    xgb_top_importances = xgb_importances[xgb_top_indices]

    plt.figure(figsize=(8,5))
    plt.barh(xgb_top_features[::-1], xgb_top_importances[::-1])  # Most important at top
    plt.title("XGBoost Feature Importances")
    plt.tight_layout()
    plt.savefig("plots/eda_xgb_feature_importances.png")
    plt.show()
    
    # Save artifacts
    with open("artifacts/rf_model.pkl", "wb") as f:
        pickle.dump(rf_model, f)
    with open("artifacts/xgb_model.pkl", "wb") as f:
        pickle.dump(xgb_model, f)
    with open("artifacts/scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open("artifacts/feature_columns.pkl", "wb") as f:
        pickle.dump(X.columns.tolist(), f)
    with open("artifacts/X_test.pkl", "wb") as f:
        pickle.dump(X_test, f)
    with open("artifacts/y_test.pkl", "wb") as f:
        pickle.dump(y_test, f)

  