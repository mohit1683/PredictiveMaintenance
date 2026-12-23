import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("PredictiveMaintenance/master/data/engine_data.csv")
#df = copy_engine_ds.copy()
# Data Cleaning
# Remove any row duplicates if they exist
initial_shape = df.shape
df = df.drop_duplicates()
final_shape = df.shape
print(f"Initial shape: {initial_shape}, Cleaned shape (after removing duplicates): {final_shape}")

# Ensure clean column names (strip any accidental trailing/leading whitespaces)
df.columns = df.columns.str.strip()

# Separate features (X) and target (y)
X = df.drop(columns=['Engine Condition'])
y = df['Engine Condition']

# NOTE: categorical columns are intentionally left as raw strings.
# The training pipeline one-hot-encodes them, and the Streamlit app also sends
# raw category values. Encoding them here (e.g. LabelEncoder) would make training
# and serving use different representations, silently breaking predictions.

# stratify=y keeps the (imbalanced) purchase ratio consistent across splits
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

Xtrain.to_csv("PredictiveMaintenance/master/data/Xtrain.csv", index=False)
Xtest.to_csv("PredictiveMaintenance/master/data/Xtest.csv", index=False)
ytrain.to_csv("PredictiveMaintenance/master/data/ytrain.csv", index=False)
ytest.to_csv("PredictiveMaintenance/master/data/ytest.csv", index=False)

print("Data prepared: train/test splits written.")
print("ProdTaken distribution in train:")
print(ytrain.value_counts())
