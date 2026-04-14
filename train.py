import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
import pickle

# Load data
df = pd.read_csv("data.csv")

# Select important columns
df = df[['tenure', 'MonthlyCharges', 'TotalCharges', 'Contract', 'Churn']]

# Handle missing
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df = df.dropna()

# Encode categorical
le = LabelEncoder()
df['Contract'] = le.fit_transform(df['Contract'])
df['Churn'] = le.fit_transform(df['Churn'])

# Split
X = df.drop('Churn', axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)

# Save model
pickle.dump(model, open("model.pkl", "wb"))

print("Model saved ✅")