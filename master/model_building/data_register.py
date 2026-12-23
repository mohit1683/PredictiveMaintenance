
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

RAW_PATH = "PredictiveMaintenance/master/data/engine_data.csv"

# Load the raw dataset. A small number of rows contain an app name with an
# unescaped embedded quote (e.g. Retro Arcade "Classic" Games), which breaks
# CSV tokenization. on_bad_lines="skip" drops just those malformed rows
# instead of failing the whole pipeline; the count skipped is reported below.

rows_before = sum(1 for _ in open(RAW_PATH, encoding="utf-8", errors="replace")) - 1
df = pd.read_csv(RAW_PATH, on_bad_lines="skip")
rows_skipped = rows_before - df.shape[0]
if rows_skipped:
    print(f"Skipped {rows_skipped} malformed row(s) while parsing {RAW_PATH}.")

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
try:
    validate_dataset_schema(engine_ds)
except NameError:
    # Fallback if engine_ds hasn't been loaded yet
    temp_df = pd.read_csv(RAW_PATH, on_bad_lines="skip")
    rows_skipped = rows_before - temp_df.shape[0]
    if rows_skipped:
        print(f"Skipped {rows_skipped} malformed row(s) while parsing {RAW_PATH}.")
    validate_dataset_schema(temp_df)
