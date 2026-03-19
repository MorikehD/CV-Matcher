import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import re
from docx import Document
from nltk.corpus import stopwords
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import seaborn as sns


import streamlit as st

# ----------------------------------------
# 1. Load and Vectorize Resume Dataset
# ----------------------------------------

# Load dataset
df = pd.read_csv('C:/Users/morik/PycharmProjects/CV_Matcher/app/cleaned_resume_dataset.csv')
print(df.head())

# Initialize the vectorizer
vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2),stop_words='english',min_df=2)  # You can adjust features

# Fit and transform the cleaned resumes
X = vectorizer.fit_transform(df['Cleaned_Resume'])

y = df['Category']


# Train/test split for classifier evaluation (optional)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Logistic Regression model
clf = LogisticRegression(max_iter=1000)
clf.fit(X_train, y_train)

# Predict labels for test set
y_pred = clf.predict(X_test)

# Generate confusion matrix
cm = confusion_matrix(y_test, y_pred, labels=clf.classes_)

# Plot confusion matrix
fig, ax = plt.subplots(figsize=(10, 8))  # Optional: adjust size
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=clf.classes_)
disp.plot(ax=ax, xticks_rotation=90, cmap='Blues')



# X is now a feature matrix of shape (n_samples, n_features)
#print("Feature matrix shape:", X.shape)

# Optional: View the feature names (keywords)
feature_names = vectorizer.get_feature_names_out()
print("Sample features:", feature_names[:1000])

# Optional: Evaluation
# print(classification_report(y_test, clf.predict(X_test)


# ----------------------------------------
# 2. Upload and Clean a Resume File
# ----------------------------------------


# Function to clean resume text
def clean_resume(text):
    if pd.isna(text) or str(text).strip().lower() in ['description -', '', 'na', 'none']:
        return 'not mentioned'

    text = text.lower()
    text = re.sub(r'\S+@\S+', '', text)  # Remove emails
    text = re.sub(r'http\S+|www.\S+', '', text)  # Remove URLs
    text = re.sub(r'\d+', '', text)  # Remove digits
    text = re.sub(r'[^a-z\s]', ' ', text)  # Remove non-alphabetic characters
    text = re.sub(r'\s+', ' ', text).strip()  # Remove extra spaces

    return text


uploaded_file = st.file_uploader("Upload your CV (.docx)", type=["docx"])

if uploaded_file is not None:
    # Read .docx content
    doc = Document(uploaded_file)
    uploaded_resume = "\n".join([para.text for para in doc.paragraphs])

    # ✅ Save to txt (optional step)
    with open("uploaded_resume.txt", "w", encoding="utf-8") as f:
        f.write(uploaded_resume)

    # Clean uploaded resume
    cleaned_uploaded_resume = clean_resume(uploaded_resume)

    # Vectorize using the same TF-IDF model (must be trained on your resume dataset)
    uploaded_vector = vectorizer.transform([cleaned_uploaded_resume])

# ----------------------------------------
# 3. Predict Category + Classifier Confidence Score + Similarity Scoring
# ----------------------------------------

    predicted_probabilities = clf.predict_proba(uploaded_vector)[0]
    predicted_index = predicted_probabilities.argmax()
    predicted_category = clf.classes_[predicted_index]
    confidence_score = predicted_probabilities[predicted_index]

    # Cosine similarity with existing resumes
    # 'X' is the TF-IDF matrix for the cleaned resumes in the dataset
    # 'uploaded_vector' is the TF-IDF vector for the uploaded resume
    similarities = cosine_similarity(uploaded_vector, X).flatten()
    df['similarity'] = similarities
    # Sort by similarity
    sorted_df = df.sort_values(by='similarity', ascending=False)

    # Drop duplicates by category to get top 1 per unique category
    top_unique_matches = sorted_df.drop_duplicates(subset='Category', keep='first')

    # Select top N unique categories (e.g., top 5 diverse categories)
    top_5_unique_matches = top_unique_matches[['Category', 'similarity']].head(5)



    print("Top matching job categories:")
    print(top_5_unique_matches)



# ----------------------------------------
# 4. Streamlit App Display
# ----------------------------------------
    st.title("AI-Powered CV Classifier and Matcher")


    st.subheader("Predicted Job Category (via AI Classifier):")
    st.success(f"**{predicted_category}** with confidence score: **{confidence_score:.2%}**")

    st.subheader("Confusion Matrix (Model Evaluation)")
    st.pyplot(fig)

    st.subheader("Top 5 Diverse Matching Job Categories (via Cosine Similarity):")
    st.table(top_5_unique_matches.reset_index(drop=True))

    st.subheader("Similarity Scores by Category")
    st.bar_chart(top_5_unique_matches.set_index('Category'))



else:
    st.info("Please upload a .docx resume file to begin.")