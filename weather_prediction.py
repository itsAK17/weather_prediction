import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier



df = pd.read_csv(r"C:\Users\amarj\Downloads\seattle-weather.csv")

print("Dataset Shape:")
print(df.shape)

print("\nFirst 5 Rows:")
print(df.head())



print("\nMissing Values:")
print(df.isnull().sum())

df.drop_duplicates(inplace=True)


df.drop("date", axis=1, inplace=True)



encoder = LabelEncoder()

df["weather"] = encoder.fit_transform(
    df["weather"]
)

print("\nWeather Classes:")
for i, label in enumerate(encoder.classes_):
    print(i, "=", label)



X = df.drop("weather", axis=1)

y = df["weather"]



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)



dt_model = DecisionTreeClassifier(
    max_depth=5,
    random_state=42
)

dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)

dt_accuracy = accuracy_score(
    y_test,
    dt_pred
)

print("\nDecision Tree Accuracy:")
print(round(dt_accuracy * 100, 2), "%")



rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_accuracy = accuracy_score(
    y_test,
    rf_pred
)

print("\nRandom Forest Accuracy:")
print(round(rf_accuracy * 100, 2), "%")



print("\nClassification Report")

print(
    classification_report(
        y_test,
        rf_pred,
        target_names=encoder.classes_
    )
)



cm = confusion_matrix(
    y_test,
    rf_pred
)

plt.figure(figsize=(8,6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=encoder.classes_,
    yticklabels=encoder.classes_
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()



importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": rf_model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

plt.figure(figsize=(8,5))

sns.barplot(
    data=importance,
    x="Importance",
    y="Feature"
)

plt.title(
    "Random Forest Feature Importance"
)

plt.show()



sample = pd.DataFrame({
    "precipitation":[5.0],
    "temp_max":[15],
    "temp_min":[8],
    "wind":[3]
})

prediction = rf_model.predict(sample)

weather_type = encoder.inverse_transform(
    prediction
)

print("\nPredicted Weather:")
print(weather_type[0])