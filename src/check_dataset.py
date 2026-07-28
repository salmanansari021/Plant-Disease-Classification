import pandas as pd

# Load dataset
df = pd.read_csv("data/plant_disease_dataset.csv")

# Show first 5 rows
print("\nFirst 5 rows:")
print(df.head())

# Show column names
print("\nColumn names:")
print(df.columns.tolist())

# Show dataset shape
print("\nDataset shape:")
print(df.shape)

# Show data types
print("\nData types:")
print(df.dtypes)

# Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# Show unique values in each column
print("\nUnique values:")
for column in df.columns:
    print(column, ":", df[column].nunique())