import pandas as pd

# Define the expected columns in the schema
expected_columns = [
  'Engine rpm',
  'Lub oil pressure',
  'Fuel pressure',
  'Coolant pressure',
  'lub oil temp',
  'Coolant temp',
  'Engine Condition'
]
def validate_dataset_schema(df):
    # Define the expected columns in the schema
    expected_columns = [
        'Engine rpm',
        'Lub oil pressure',
        'Fuel pressure',
        'Coolant pressure',
        'lub oil temp',
        'Coolant temp',
        'Engine Condition'
    ]

    print("=== STARTING DATASET SCHEMA VALIDATION ===\n")

    # Check columns
    current_columns = list(df.columns)
    missing_columns = [col for col in expected_columns if col not in current_columns]
    extra_columns = [col for col in current_columns if col not in expected_columns]

    # Display verification results
    if not missing_columns:
        print("[PASS] All expected columns are present in the dataset.")
    else:
        print(f"[FAIL] Missing expected columns: {missing_columns}")

    if extra_columns:
        print(f"[WARNING] Extra columns found in dataset: {extra_columns}")

    print(f"\n--- Dataset Dimensions ---")
    print(f"Total Rows: {df.shape[0]}")
    print(f"Total Columns: {df.shape[1]}")

    print("\n--- Data Info & Types ---")
    display(df.info())

    print("\n--- Null Value Summary ---")
    display(df.isnull().sum())

    print("\n=== VALIDATION COMPLETED ===")

# Validate the loaded dataset
RAW_PATH = "PredictiveMaintenance/master/data/predictive_maintenance.csv"
engine_ds = pd.read_csv(RAW_PATH)
rows_before = engine_ds.shape[0]
try:
    validate_dataset_schema(engine_ds)
except NameError:
    # Fallback if engine_ds hasn't been loaded yet
    temp_df = pd.read_csv(RAW_PATH, on_bad_lines="skip")
    rows_skipped = rows_before - temp_df.shape[0]
    if rows_skipped:
        print(f"Skipped {rows_skipped} malformed row(s) while parsing {RAW_PATH}.")
    validate_dataset_schema(temp_df)
