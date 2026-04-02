import pandas as pd

# Load dataset
df = pd.read_csv("dataset.csv")

# Show first 5 rows
print(df.head())

# Show basic info
print("\nDataset Info:")
print(df.info())

# Features (inputs)
X = df[['age', 'sex', 'cp', 'trestbps', 'chol', 'thalach']]

# Target (output)
y = df['target']

print("\nFeatures (X):")
print(X.head())

print("\nTarget (y):")
print(y.head())

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2
)

print("\nTraining data size:", len(X_train))
print("Testing data size:", len(X_test))

from sklearn.linear_model import LogisticRegression

# Create model
model = LogisticRegression()

# Train model
model.fit(X_train, y_train)

print("\nModel training completed!")

# Check accuracy
accuracy = model.score(X_test, y_test)

print("\nModel Accuracy:", accuracy)

# Predict new data
new_data = [[55, 1, 2, 140, 250, 150]]

prediction = model.predict(new_data)

print("\nPrediction (1 = Disease, 0 = No Disease):", prediction[0])