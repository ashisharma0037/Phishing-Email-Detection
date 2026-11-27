
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.model_selection import train_test_split


# STEP 1: Read cleaned dataset

df = pd.read_csv("cleaned_emails.csv")

print("Dataset loaded successfully!")


# STEP 2: Select email messages

emails = df["Email Text"].astype(str)

print("\nEmail messages:")
print(emails.head())


# STEP 3: Select email labels

labels = df["Email Type"].astype(str).str.lower().str.strip()

print("\nEmail labels:")
print(labels.value_counts())


# STEP 4: Convert labels into numbers

y = labels.map(
    lambda x: 1 if "phishing" in x
    else 0 if "safe" in x
    else None
)

# Remove rows with unknown labels

valid = y.notna()

emails = emails[valid]
y = y[valid].astype(int)


# STEP 5: Split data into training and testing

X_train_text, X_test_text, y_train, y_test = train_test_split(
    emails,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining emails:", len(X_train_text))
print("Testing emails:", len(X_test_text))


# STEP 6: Create TF-IDF vectorizer

tfidf = TfidfVectorizer(
    max_features=5000,
    stop_words="english"
)


# STEP 7: Convert emails into numbers

X_train = tfidf.fit_transform(X_train_text)

X_test = tfidf.transform(X_test_text)


# STEP 8: Display results

print("\nTF-IDF FEATURE EXTRACTION COMPLETED!")

print("Training data shape:", X_train.shape)

print("Testing data shape:", X_test.shape)

print("\nFirst 20 extracted words:")

print(tfidf.get_feature_names_out()[:20])
