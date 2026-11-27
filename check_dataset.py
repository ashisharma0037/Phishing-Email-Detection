
import pandas as pd

# Step 1: Read the CSV file
df = pd.read_csv("email.csv")

# Step 2: Display first five rows
print("FIRST FIVE EMAILS:")
print(df.head())

# Step 3: Display column names
print("\nCOLUMN NAMES:")
print(df.columns.tolist())

# Step 4: Display number of rows and columns
print("\nDATASET SIZE:")
print(df.shape)

# Step 5: Check missing values
print("\nMISSING VALUES:")
print(df.isnull().sum())

# Step 6: Display dataset information
print("\nDATASET INFORMATION:")
df.info()
