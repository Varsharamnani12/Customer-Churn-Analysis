#Importing Dataset and libraries
import numpy as np
import pandas as pd
dataset=pd.read_csv('/content/Telco-Customer-Churn.csv')
dataset.head()
print(dataset.isnull().sum())
print(dataset.describe())
import seaborn as sns
import matplotlib.pyplot as plt
print(dataset['Churn'].value_counts())
sns.countplot(x='Churn',data=dataset, palette='coolwarm')
plt.title('Churn Count')
plt.xlabel('Churn(0=No, 1=Yes)')
plt.ylabel('Count')
plt.show()
#Data Preprocessing
dataset['TotalCharges']=pd.to_numeric(dataset['TotalCharges'],errors='coerce')
dataset['TotalCharges'].fillna(dataset['TotalCharges'].median(), inplace=True)
from sklearn.preprocessing import LabelEncoder
labelencoder=LabelEncoder()
categorical_cols=['gender','Partner','Dependents','PhoneService','MultipleLines','InternetService','OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies','Contract','PaperlessBilling','PaymentMethod','Churn']
for col in categorical_cols:
  dataset[col]=labelencoder.fit_transform(dataset[col])
from sklearn.model_selection import train_test_split
X=dataset.drop(['customerID','Churn'],axis=1)
y=dataset['Churn']
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
from sklearn.preprocessing import StandardScaler
scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)
#Model Selection
from sklearn.ensemble import RandomForestClassifier
clf=RandomForestClassifier()
clf.fit(X_train,y_train)
y_pred=clf.predict(X_test)
#Model Evaluation
from sklearn.metrics import accuracy_score
print(accuracy_score(y_test,y_pred))
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
cm=confusion_matrix(y_test,y_pred)
dis=ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=["No Churn", "Churn"])
dis.plot(cmap="coolwarm")
plt.title("Confusion Matrix")
plt.show()