
import pandas as pd

# Step 1: Read the dataset
df = pd.read_csv("email.csv")

print("Original dataset size:")
print(df.shape)

# Step 2: Remove unnecessary index column
df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed:")]

# Step 3: Check required columns
print("\nAvailable columns:")
print(df.columns.tolist())

# Step 4: Remove rows with missing email or label
df = df.dropna(subset=["Email Text", "Email Type"])

# Step 5: Remove extra spaces
df["Email Text"] = df["Email Text"].astype(str).str.strip()
df["Email Type"] = df["Email Type"].astype(str).str.strip()

# Step 6: Remove empty emails
df = df[df["Email Text"] != ""]

# Step 7: Remove duplicate emails
df = df.drop_duplicates(subset=["Email Text"])

# Step 8: Display cleaned dataset
print("\nCleaned dataset:")
print(df.head())

# Step 9: Display dataset size
print("\nFinal dataset size:")
print(df.shape)

# Step 10: Count email labels
print("\nEmail categories:")
print(df["Email Type"].value_counts())

# Step 11: Save cleaned dataset
df.to_csv("cleaned_emails.csv", index=False)

print("\nDataset cleaning completed!")
print("Cleaned file saved successfully.")
