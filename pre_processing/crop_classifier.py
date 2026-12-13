import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from xgboost import XGBClassifier


# ---------------------------
# Load training data
# ---------------------------

train_file = "./data/training_data.csv"

df = pd.read_csv(train_file)

print(f"Records loaded: {len(df)}")

# ---------------------------
# Prepare features
# ---------------------------

X_text = df["post"].astype(str)

label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df["crop"])

# ---------------------------
# TF-IDF Vectorization
# ---------------------------

vectorizer = TfidfVectorizer(
    max_features=5000,
    stop_words="english",
    ngram_range=(1, 2)
)

X = vectorizer.fit_transform(X_text)

# ---------------------------
# Train/Test Split
# ---------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ---------------------------
# Train Model
# ---------------------------

model = XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    random_state=42,
    eval_metric="mlogloss"
)

model.fit(X_train, y_train)

# ---------------------------
# Evaluate
# ---------------------------

predictions = model.predict(X_test)

print(
    classification_report(
        y_test,
        predictions,
        target_names=label_encoder.classes_
    )
)

# ---------------------------
# Prediction Function
# ---------------------------

def predict_crop(text):

    X_new = vectorizer.transform([text])

    pred = model.predict(X_new)[0]

    return label_encoder.inverse_transform([pred])[0]


# Load posts needing classification

posts_df = pd.read_csv("./data/cleaned_posts.csv")

posts_df["crop"] = posts_df["post"].astype(str).apply(
    predict_crop
)

posts_df.to_csv(
    "./data/categorical_label.csv",
    index=False
)

print("Output saved to categorical_label.csv")