# SMS Spam Detection Bot

## Project Description

SMS Spam Detection Bot is a Machine Learning project that classifies SMS messages into two categories: Spam and Ham (Legitimate).

## Tech Stack

- Python
- Pandas
- NLTK
- Scikit-learn
- TF-IDF Vectorization
- Multinomial Naive Bayes

## Project Workflow

1. Load the SMS dataset.
2. Clean and preprocess the text.
3. Convert text to lowercase.
4. Remove stop words.
5. Apply stemming.
6. Convert text into numerical features using TF-IDF.
7. Split the dataset into training and testing data.
8. Train a Multinomial Naive Bayes classifier.
9. Evaluate the model using accuracy and classification metrics.
10. Predict whether a new SMS is Spam or Ham.

## Architecture Overview

SMS Message
→ Text Preprocessing
→ TF-IDF Vectorization
→ Naive Bayes Classifier
→ Spam / Ham Prediction

## Dataset

SMS Spam Collection Dataset from Kaggle.

## How to Run Locally

Install the required libraries:

pip install pandas nltk scikit-learn

Then run:

python spam_detection.py

Enter an SMS message when prompted to get the prediction.

## Features

- SMS spam detection
- Text preprocessing
- Stop word removal
- Stemming
- TF-IDF feature extraction
- Naive Bayes classification
- Accuracy and classification report
- Real-time SMS prediction

## Output

The system predicts the entered message as either:

- SPAM
- HAM
