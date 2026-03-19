import pandas as pd
import re
from textblob import TextBlob

# Load the dataset
df = pd.read_csv('C:/Users/morik/PycharmProjects/CV_Matcher/data/training/UpdatedResumeDataSet(in).csv', encoding='ISO-8859-1')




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


# Step 2: Clean text
df['Cleaned_Resume'] = df['Resume'].apply(clean_resume)

# Save to CSV
df.to_csv('cleaned_resume_dataset.csv', index=False)

# Preview result
print(df[['Resume', 'Cleaned_Resume']].head())



