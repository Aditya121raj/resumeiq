import pandas as pd
import numpy as np
import re
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.multiclass import OneVsRestClassifier
from sklearn import metrics

def clean_resume_text(text: str) -> str:
    text = re.sub('http\S+\s*', ' ', text)
    text = re.sub('RT|cc', ' ', text)
    text = re.sub('#\S+', '', text)
    text = re.sub('@\S+', '  ', text)
    text = re.sub('[%s]' % re.escape("""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), ' ', text)
    text = re.sub(r'[^\x00-\x7f]', r' ', text)
    text = re.sub('\s+', ' ', text)
    return text.strip()

def train_model():
    print("Loading data...")
    # Load dataset from the same folder
    df = pd.read_csv('UpdatedResumeDataSet.csv')
    
    print("Cleaning data...")
    df['cleaned_resume'] = df['Resume'].apply(clean_resume_text)
    
    print("Vectorizing...")
    tfidf = TfidfVectorizer(
        sublinear_tf=True,
        stop_words='english',
        max_features=1500
    )
    
    X = tfidf.fit_transform(df['cleaned_resume']).toarray()
    y = df['Category'].to_numpy(dtype=object)
    
    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print("Training Model...")
    clf = OneVsRestClassifier(KNeighborsClassifier())
    clf.fit(X_train, y_train)
    
    # Evaluate
    predictions = clf.predict(X_test)
    accuracy = metrics.accuracy_score(y_test, predictions)
    print(f"Model trained! Accuracy: {accuracy:.4f}")
    
    # Save Model and Vectorizer in the same folder
    with open('tfidf_vectorizer.pkl', 'wb') as f:
        pickle.dump(tfidf, f)
        
    with open('knn_model.pkl', 'wb') as f:
        pickle.dump(clf, f)
        
    print("Model and vectorizer saved successfully.")

if __name__ == "__main__":
    train_model()
