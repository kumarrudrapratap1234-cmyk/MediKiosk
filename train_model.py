
import csv
from pathlib import Path

import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report


# 1. Locate the dataset
BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "symptom_training_data.csv"
MODEL_FILE = BASE_DIR / "symptom_model.joblib"


# 2. Read patient statements and their labels
texts = []
all_labels = []

with open(DATA_FILE, "r", encoding="utf-8", newline="") as file:

    reader = csv.DictReader(file)

    for row in reader:

        text = row["text"].strip()

        labels = [
            label.strip()
            for label in row["labels"].split("|")
            if label.strip()
        ]

        if text and labels:
            texts.append(text)
            all_labels.append(labels)


if len(texts) < 10:
    raise ValueError("Not enough training examples in the dataset.")


print("Dataset loaded successfully!")
print("Total patient statements:", len(texts))


# 3. Convert symptom labels into numerical format
label_encoder = MultiLabelBinarizer()

y = label_encoder.fit_transform(all_labels)


# 4. Divide data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    texts,
    y,
    test_size=0.20,
    random_state=42
)


# 5. Convert patient sentences into numerical features
vectorizer = TfidfVectorizer(
    lowercase=True,
    strip_accents="unicode",
    ngram_range=(1, 2)
)

X_train_vectorized = vectorizer.fit_transform(X_train)

X_test_vectorized = vectorizer.transform(X_test)


# 6. Create and train the ML classifier
model = OneVsRestClassifier(
    LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    )
)

print("\nTraining ML model...")

model.fit(X_train_vectorized, y_train)


# 7. Test the trained model
predictions = model.predict(X_test_vectorized)

print("\nModel evaluation:")
print(
    classification_report(
        y_test,
        predictions,
        target_names=label_encoder.classes_,
        zero_division=0
    )
)


# 8. Save the trained model and supporting tools
joblib.dump(
    {
        "model": model,
        "vectorizer": vectorizer,
        "label_encoder": label_encoder
    },
    MODEL_FILE
)

print("\nModel trained and saved successfully!")
print("Saved at:", MODEL_FILE)


# 9. Test some new patient statements
test_messages = [
    "My head has been hurting since morning",
    "I have fever and cough",
    "My stomach hurts after eating",
    "I feel dizzy when I stand"
]

print("\nTesting new patient statements:")

for message in test_messages:

    features = vectorizer.transform([message])

    result = model.predict(features)[0]

    detected_labels = [
        label
        for label, detected in zip(
            label_encoder.classes_,
            result
        )
        if detected
    ]

    print("\nPatient:", message)
    print("Predicted categories:", detected_labels)
