
import joblib

# Load the trained machine learning model
model = joblib.load("phishing_model.pkl")

print("===== PHISHING EMAIL DETECTION SYSTEM =====")

# Take email text from the user
email = input("\nEnter an email message: ").strip()

# Check whether the input is empty
if not email:
    print("Please enter an email message.")

else:
    # Predict the email category
    prediction = model.predict([email])[0]

    # Display the result
    if prediction == 1:
        print("\nResult: PHISHING EMAIL")
    else:
        print("\nResult: SAFE EMAIL")
