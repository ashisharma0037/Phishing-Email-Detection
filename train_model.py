
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay


# STEP 1: Load cleaned dataset
df = pd.read_csv("cleaned_emails.csv")

print("Dataset loaded successfully!")


# STEP 2: Select email text and labels
X = df["Email Text"].astype(str)
labels = df["Email Type"].astype(str).str.lower().str.strip()


# STEP 3: Convert labels into numbers
y = labels.map(
    lambda x: 1 if "phishing" in x
    else 0 if "safe" in x
    else None
)

# Remove rows with unknown labels
valid = y.notna()
X = X[valid]
y = y[valid].astype(int)

print("\nEmail categories:")
print(y.value_counts())


# STEP 4: Divide data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining emails:", len(X_train))
print("Testing emails:", len(X_test))


# STEP 5: Create machine learning pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=5000,
        stop_words="english"
    )),
    ("classifier", LogisticRegression(max_iter=1000))
])


# STEP 6: Train the model
print("\nTraining started...")

model.fit(X_train, y_train)

print("Training completed successfully!")


# STEP 7: Make predictions
y_pred = model.predict(X_test)


# STEP 8: Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nMODEL ACCURACY:")
print(f"{accuracy * 100:.2f}%")


# STEP 9: Display classification report
print("\nCLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1],
    target_names=["Safe", "Phishing"],
    zero_division=0
))


# STEP 10: Create confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Safe", "Phishing"]
)

display.plot(cmap="Blues")
plt.title("Phishing Email Detection - Confusion Matrix")
plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.show()


# STEP 11: Save trained model
joblib.dump(model, "phishing_model.pkl")

print("\nModel saved successfully!")
print("File name: phishing_model.pkl")
print("Confusion matrix saved as: confusion_matrix.png")
