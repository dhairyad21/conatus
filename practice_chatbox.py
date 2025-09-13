# 1. Symptom-Disease Mapping: This is our training data.
#    We create a dictionary mapping common symptoms to diseases.
#    The keys are the diseases, and the values are lists of phrases
#    that a user might say.
training_data = {
    "influenza": [
        "fever and cough",
        "sore throat and body aches",
        "i have the flu",
        "feeling sick with cough and fever",
        "runny nose and chills"
    ],
    "malaria": [
        "flu-like symptoms and fever without a runny nose",
        "chills and sweating with headache",
        "body aches and nausea",
        "vomiting and loss of appetite",
        "how to treat malaria"
    ],
    "dengue": [
        "high fever and severe headache",
        "pain behind the eyes and joint pain",
        "nausea and swollen glands",
        "i think i have dengue fever",
        "rash and high fever"
    ],
    "typhoid": [
        "gradually rising high fever",
        "abdominal pain and headaches",
        "loss of appetite and weakness",
        "typhoid symptoms",
        "fever and diarrhea"
    ],
    "cholera": [
        "profuse watery diarrhea",
        "sudden vomiting",
        "rice-water diarrhea",
        "cholera symptoms",
        "nausea and watery stool"
    ]
}

# We need to flatten our data for the model.
# Create two lists: one for all phrases and one for their corresponding labels.
phrases = []
labels = []
for disease, symptoms in training_data.items():
    for symptom_phrase in symptoms:
        phrases.append(symptom_phrase)
        labels.append(disease)

# 2. Text Vectorization: Convert text data into numerical vectors.
#    TF-IDF (Term Frequency-Inverse Document Frequency) is a good starting point.
from sklearn.feature_extraction.text import TfidfVectorizer

vectorizer = TfidfVectorizer()
X = vectorizer.fit_transform(phrases)
y = labels

# 3. Model Training: Train a machine learning model to predict the disease.
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import joblib

# Split the data into training and testing sets (80/20 split)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# Evaluate the model's performance
accuracy = model.score(X_test, y_test)
print(f"Model trained. Accuracy on test data: {accuracy:.2f}\n")

# Save the trained model and vectorizer for later use.
joblib.dump(model, 'disease_model.pkl')
joblib.dump(vectorizer, 'tfidf_vectorizer.pkl')
print("Model and vectorizer saved successfully.")

# 4. Prediction Function: A function to take a new user query and make a prediction.
def predict_disease(user_query):
    """
    Predicts the most likely disease from a user's query using the trained model.
    """
    # Load the trained model and vectorizer
    loaded_model = joblib.load('disease_model.pkl')
    loaded_vectorizer = joblib.load('tfidf_vectorizer.pkl')

    # Transform the new query using the same vectorizer
    user_query_vectorized = loaded_vectorizer.transform([user_query])

    # Predict the disease
    predicted_disease = loaded_model.predict(user_query_vectorized)
    
    # Get the confidence score of the prediction.
    # The higher the score, the more confident the model is.
    probabilities = loaded_model.predict_proba(user_query_vectorized)
    confidence = max(probabilities[0])

    # Get information for the predicted disease from our original data.
    disease_info = ""
    if predicted_disease[0] in training_data:
        disease_info = f"I'm confident you might be asking about **{predicted_disease[0]}**. Symptoms can include: {', '.join(training_data[predicted_disease[0]])}."
    
    return disease_info, confidence

# --- Example Usage ---
if __name__ == "__main__":
    print("Welcome to your AI/ML project core. Please enter a symptom or phrase.")
    print("Type 'quit' to exit.")

    while True:
        user_input = input("\nYour symptom(s): ")
        if user_input.lower() == 'quit':
            print(" Goodbye! Stay healthy")
            break

        response, confidence = predict_disease(user_input)
        print(f"\nPredicted Disease: {response}")
        print(f"Confidence Score: {confidence:.2f}")
