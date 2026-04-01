# -*- coding: utf-8 -*-
"""
Advertisement Success Prediction
"""

# ===============================
# Importing Libraries
# ===============================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
import missingno as no

# ===============================
# Reading the Data (FIXED PATH)
# ===============================

df = pd.read_csv(r'C:\Users\kesha\OneDrive\Documents\Desktop\BPY_CSE_25B1-ADVERTISEMENT SUCCESS PREDICTION\BPY_CSE_25B1-ADVERTISEMENT SUCCESS PREDICTION\Dataset\advertising.csv')

print(df.head())

# ===============================
# Understanding the Data
# ===============================

print(df.dtypes)
print(df.shape)
print(df.size)
print(df.columns)
print(df.max())
print(df.min())
print(df.info())
print(df.describe())
print(df.corr(numeric_only=True))
print(df.nunique())
print(df.isnull().any())

# ===============================
# Exploratory Data Analysis
# ===============================

no.bar(df, color='lightgreen')
plt.show()

sns.heatmap(df.isnull(), yticklabels=False, cmap='Oranges')
plt.show()

print(df.Male.value_counts())

plt.hist(df['Age'], bins=30)
plt.xlabel('Age')
plt.ylabel('Values')
plt.show()

plt.figure(figsize=(10,5))
sns.stripplot(x=df['Clicked on Ad'], y=df['Age'], palette='magma_r')
plt.show()

sns.violinplot(x=df['Clicked on Ad'], y=df['Age'], palette='rainbow')
plt.show()

sns.scatterplot(
    x=df['Daily Time Spent on Site'],
    y=df['Daily Internet Usage'],
    hue=df['Clicked on Ad'],
    palette='RdPu'
)
plt.show()

plt.figure(figsize=(14,10))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="RdYlBu")
plt.show()

sns.boxplot(
    x=df['Clicked on Ad'],
    y=df['Daily Internet Usage'],
    palette='gnuplot_r'
)
plt.show()

sns.FacetGrid(df, hue='Clicked on Ad', palette='magma') \
    .map(sns.histplot, 'Area Income') \
    .add_legend()
plt.show()

sns.pairplot(df, hue='Clicked on Ad', palette='gist_rainbow')
plt.show()

# ===============================
# Splitting Data
# ===============================

x = df[['Daily Time Spent on Site', 'Age', 'Area Income',
        'Daily Internet Usage', 'Male']]
y = df['Clicked on Ad']

print(x.shape)
print(y.shape)

# ===============================
# Train-Test Split
# ===============================

from sklearn.model_selection import train_test_split

xtrain, xtest, ytrain, ytest = train_test_split(
    x, y, test_size=0.25, random_state=5
)

# ===============================
# Import Models
# ===============================

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score

# ===============================
# Logistic Regression
# ===============================

lm = LogisticRegression(random_state=5, max_iter=1000)
lm.fit(xtrain, ytrain)

ypred_train = lm.predict(xtrain)
ypred_test = lm.predict(xtest)

cm = confusion_matrix(ytest, ypred_test)
print("Logistic Regression Confusion Matrix:\n", cm)

sns.heatmap(pd.DataFrame(cm), annot=True, cmap="OrRd", fmt='g')
plt.show()

print("Logistic Regression Training Accuracy:",
      accuracy_score(ytrain, ypred_train) * 100)

ac1 = accuracy_score(ytest, ypred_test) * 100
print("Logistic Regression Testing Accuracy:", ac1)

# ===============================
# Support Vector Machine
# ===============================

svc = SVC(C=10)
svc.fit(xtrain, ytrain)

ypred_train = svc.predict(xtrain)
ypred_test = svc.predict(xtest)

cm = confusion_matrix(ytest, ypred_test)
print("SVM Confusion Matrix:\n", cm)

sns.heatmap(pd.DataFrame(cm), annot=True, cmap="BuGn", fmt='g')
plt.show()

print("SVM Training Accuracy:",
      accuracy_score(ytrain, ypred_train) * 100)

ac2 = accuracy_score(ytest, ypred_test) * 100
print("SVM Testing Accuracy:", ac2)

# ===============================
# KNN
# ===============================

knn = KNeighborsClassifier(n_neighbors=1)
knn.fit(xtrain, ytrain)

ypred_train = knn.predict(xtrain)
ypred_test = knn.predict(xtest)

cm = confusion_matrix(ytest, ypred_test)
print("KNN Confusion Matrix:\n", cm)

sns.heatmap(pd.DataFrame(cm), annot=True, cmap="Purples", fmt='g')
plt.show()

print("KNN Training Accuracy:",
      accuracy_score(ytrain, ypred_train) * 100)

ac3 = accuracy_score(ytest, ypred_test) * 100
print("KNN Testing Accuracy:", ac3)

# ===============================
# Decision Tree
# ===============================

dt = DecisionTreeClassifier(random_state=42)
dt.fit(xtrain, ytrain)

ypred_train = dt.predict(xtrain)
ypred_test = dt.predict(xtest)

cm = confusion_matrix(ytest, ypred_test)
print("Decision Tree Confusion Matrix:\n", cm)

sns.heatmap(pd.DataFrame(cm), annot=True, cmap="YlOrRd", fmt='g')
plt.show()

print("Decision Tree Training Accuracy:",
      accuracy_score(ytrain, ypred_train) * 100)

ac4 = accuracy_score(ytest, ypred_test) * 100
print("Decision Tree Testing Accuracy:", ac4)

# ===============================
# Random Forest
# ===============================

rf = RandomForestClassifier(random_state=42)
rf.fit(xtrain, ytrain)

ypred_train = rf.predict(xtrain)
ypred_test = rf.predict(xtest)

cm = confusion_matrix(ytest, ypred_test)
print("Random Forest Confusion Matrix:\n", cm)

sns.heatmap(pd.DataFrame(cm), annot=True, cmap="YlGn_r", fmt='g')
plt.show()

print("Random Forest Training Accuracy:",
      accuracy_score(ytrain, ypred_train) * 100)

ac5 = accuracy_score(ytest, ypred_test) * 100
print("Random Forest Testing Accuracy:", ac5)

# ===============================
# Comparing Models
# ===============================

accuracy = {
    'Logistic Regression': ac1,
    'SVM': ac2,
    'KNN': ac3,
    'Decision Tree': ac4,
    'Random Forest': ac5
}

plt.figure(figsize=(10, 6))
sns.barplot(x=list(accuracy.values()),
            y=list(accuracy.keys()),
            palette='gist_rainbow')
plt.xlabel("Accuracy (%)")
plt.title("Model Comparison")
plt.show()

