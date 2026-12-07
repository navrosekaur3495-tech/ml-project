
import joblib

features = joblib.load("models/feature_columns.pkl")
metadata = joblib.load("models/feature_metadata.pkl")

for feature in features[:19]:
    print("\n", feature)
    print("Values:", metadata[feature]["values"])