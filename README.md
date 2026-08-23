
# EXNO:04-Feature-Scaling-and-Selection
# AIM:
To read the given data and perform Feature Scaling and Feature Selection process and save the
data to a file.

# ALGORITHM:
STEP 1:Read the given Data.

STEP 2:Clean the Data Set using Data Cleaning Process.

STEP 3:Apply Feature Scaling for the feature in the data set.

STEP 4:Apply Feature Selection for the feature in the data set.

STEP 5:Save the data to the file.

# FEATURE SCALING:
1. Standard Scaler: It is also called Z-score normalization. It calculates the z-score of each value and replaces the value with the calculated Z-score. The features are then rescaled with x̄ =0 and σ=1

2. MinMaxScaler: It is also referred to as Normalization. The features are scaled between 0 and 1. Here, the mean value remains same as in Standardization, that is,0.

3. Maximum absolute scaling: Maximum absolute scaling scales the data to its maximum value; that is,it divides every observation by the maximum value of the variable.The result of the preceding transformation is a distribution in which the values vary approximately within the range of -1 to 1.

4. RobustScaler: RobustScaler transforms the feature vector by subtracting the median and then dividing by the interquartile range (75% value — 25% value).

# FEATURE SELECTION:
Feature selection is to find the best set of features that allows one to build useful models. Selecting the best features helps the model to perform well.

The feature selection techniques used are:

1.Filter Method

2.Wrapper Method

3.Embedded Method

# CODING AND OUTPUT
```
import pandas as pd
from scipy import stats
import numpy as np
```
```
df=pd.read_csv("bmi.csv")
df.head()
```


## OUTPUT
<img width="474" height="259" alt="image" src="https://github.com/user-attachments/assets/7de80c98-dbf8-417c-8c39-32b86f7b95f5" />

```
df_null_sum=df.isnull().sum()
df_null_sum
```
## OUTPUT
<img width="215" height="131" alt="image" src="https://github.com/user-attachments/assets/1fc6fac9-8e52-48d3-96f8-696551b1a157" />



```
df.dropna()
```
## OUTPUT
<img width="614" height="564" alt="image" src="https://github.com/user-attachments/assets/854de520-1b02-41e4-82c3-6199f13c4044" />

```
max_vals = np.max(np.abs(df[['Height', 'Weight']]), axis=0)
max_vals
# This is typically used in feature scaling,
#particularly max-abs scaling, which is useful
#when you want to scale data to the range [-1, 1]
#while maintaining sparsity (often used with sparse data).

```
## OUTPUT
<img width="220" height="89" alt="image" src="https://github.com/user-attachments/assets/677c33fe-191f-4981-9f3d-130a792f7589" />

```
from sklearn.preprocessing import StandardScaler
df1=pd.read_csv("bmi.csv")
df1.head()
```
## OUTPUT
<img width="534" height="264" alt="image" src="https://github.com/user-attachments/assets/056dd708-b39b-4663-bebd-08e169d6ab20" />

```
sc=StandardScaler()
df1[['Height','Weight']]=sc.fit_transform(df1[['Height','Weight']])
df1.head(10)
```


## OUTPUT
<img width="510" height="478" alt="image" src="https://github.com/user-attachments/assets/09f587e2-3b9d-4479-a17a-73fa825ee53d" />


```
#MIN-MAX SCALING:
from sklearn.preprocessing import MinMaxScaler
scaler=MinMaxScaler()
df[['Height','Weight']]=scaler.fit_transform(df[['Height','Weight']])
df.head(10)
```


## OUTPUT
<img width="498" height="477" alt="image" src="https://github.com/user-attachments/assets/87c51363-cad8-47b8-a65b-ca4a364ea9c6" />



```
#MAXIMUM ABSOLUTE SCALING:
from sklearn.preprocessing import MaxAbsScaler
scaler = MaxAbsScaler()
df3=pd.read_csv("/content/bmi.csv")
df3.head()
```


## OUTPUT
<img width="563" height="586" alt="image" src="https://github.com/user-attachments/assets/a4921dc8-aa6d-49ce-af59-1f1e63fd5822" />


```
df[['Height','Weight']]=scaler.fit_transform(df[['Height','Weight']])
df
```



## OUTPUT
<img width="1316" height="680" alt="image" src="https://github.com/user-attachments/assets/4c189bc0-a918-4a16-8798-b125182ba565" />


```
#ROBUST SCALING
from sklearn.preprocessing import RobustScaler
scaler = RobustScaler()
df3[['Height','Weight']]=scaler.fit_transform(df3[['Height','Weight']])
df3.head()


```


## OUTPUT
<img width="454" height="252" alt="image" src="https://github.com/user-attachments/assets/71c5d642-5cef-4c2f-bcef-7b925c1edd28" />

```
#FEATURE SELECTION:
df=pd.read_csv("income(1) (1).csv")
df.info()
```
## OUTPUT
<img width="494" height="468" alt="image" src="https://github.com/user-attachments/assets/2fd6016b-cd29-45a2-b7f5-1b563a71a72e" />


```
df_null_sum=df.isnull().sum()
df_null_sum
```


## OUTPUT

<img width="315" height="340" alt="image" src="https://github.com/user-attachments/assets/fa2f7584-9236-48de-93b9-c5e87e60a52b" />

```
# Chi_Square
categorical_columns = ['JobType', 'EdType', 'maritalstatus', 'occupation', 'relationship', 'race', 'gender', 'nativecountry']
df[categorical_columns] = df[categorical_columns].astype('category')
```

```
# Chi_Square
categorical_columns = ['JobType', 'EdType', 'maritalstatus', 'occupation', 'relationship', 'race', 'gender', 'nativecountry']
df[categorical_columns] = df[categorical_columns].astype('category')
#In feature selection, converting columns to categorical helps certain algorithms
# (like decision trees or chi-square tests) correctly understand and
# process non-numeric features. It ensures the model treats these columns as categories,
# not as continuous numerical values.
df[categorical_columns]
```
## OUTPUT
<img width="1197" height="558" alt="image" src="https://github.com/user-attachments/assets/6dd46734-1e0f-475d-ba7c-ffbf5e3da7f7" />

```
df[categorical_columns] = df[categorical_columns].astype('category')
df[categorical_columns] = df[categorical_columns].apply(lambda x: x.cat.codes)
##This code replaces each categorical column in the DataFrame with numbers that represent the categories.
df[categorical_columns]
```

## OUTPUT
<img width="905" height="520" alt="image" src="https://github.com/user-attachments/assets/bc471a69-5a7b-4d0f-95c1-a8dab310c23b" />


```
X = df.drop(columns=['SalStat'])
y = df['SalStat']
#X contains all columns except 'SalStat' — these are the input features used to predict something.
#y contains only the 'SalStat' column — this is the target variable you want to predict
```


```
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
```

## OUTPUT
<img width="495" height="129" alt="image" src="https://github.com/user-attachments/assets/823ec4df-6658-4501-83ef-40feb2e01e3e" />

```
y_pred = rf.predict(X_test)
df=pd.read_csv("income(1) (1).csv")
df.info()
```


## OUTPUT
<img width="698" height="473" alt="image" src="https://github.com/user-attachments/assets/700b0986-8100-4b60-b712-f9a20b8c3784" />



```
import pandas as pd
from sklearn.feature_selection import SelectKBest, chi2, f_classif
categorical_columns = ['JobType', 'EdType', 'maritalstatus', 'occupation', 'relationship', 'race', 'gender', 'nativecountry']
df[categorical_columns] = df[categorical_columns].astype('category')
df[categorical_columns]
```

## OUTPUT
<img width="1218" height="556" alt="image" src="https://github.com/user-attachments/assets/0cbcf6f0-569a-472f-8d49-3c8df97496cd" />



```
df[categorical_columns] = df[categorical_columns].apply(lambda x: x.cat.codes)
df[categorical_columns]
```

## OUTPUT

<img width="1048" height="571" alt="image" src="https://github.com/user-attachments/assets/8394c9d7-bdbd-4376-8b86-ec716f10ad26" />


```

X = df.drop(columns=['SalStat'])
y = df['SalStat']
k_chi2 = 6
selector_chi2 = SelectKBest(score_func=chi2, k=k_chi2)
X_chi2 = selector_chi2.fit_transform(X, y)
selected_features_chi2 = X.columns[selector_chi2.get_support()]
print("Selected features using chi-square test:")
print(selected_features_chi2)
```


## OUTPUT
<img width="866" height="102" alt="image" src="https://github.com/user-attachments/assets/3c190345-4247-4b92-939c-d0820700566d" />


```

import pandas as pd
from sklearn.feature_selection import SelectKBest, chi2, f_classif
from sklearn.model_selection import train_test_split # Importing the missing function
from sklearn.ensemble import RandomForestClassifier
selected_features = ['age', 'maritalstatus', 'relationship', 'capitalgain', 'capitalloss',
'hoursperweek']
X = df[selected_features]
y = df['SalStat']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
```


## OUTPUT

<img width="406" height="133" alt="image" src="https://github.com/user-attachments/assets/c1ba6912-badb-479e-b97f-05a387129dfc" />


```
y_pred = rf.predict(X_test)
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)
print(f"Model accuracy using selected features: {accuracy}")
```


## OUTPUT

<img width="601" height="41" alt="image" src="https://github.com/user-attachments/assets/ccff28e6-72a9-43ec-807f-9b546768f296" />



```
!pip install skfeature-chappers
```


## OUTPUT

<img width="1519" height="381" alt="image" src="https://github.com/user-attachments/assets/599bc410-5674-4a78-afc9-af36fd076686" />



```
import numpy as np
import pandas as pd
from skfeature.function.similarity_based import fisher_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
```

```
categorical_columns = [
'JobType',
'EdType',
'maritalstatus',
'occupation',
'relationship',
'race',
'gender',
'nativecountry'
]
df[categorical_columns] = df[categorical_columns].astype('category')
```
```
df[categorical_columns] = df[categorical_columns].apply(lambda x: x.cat.codes)
# @title
df[categorical_columns]
```
## OUTPUT

<img width="987" height="553" alt="image" src="https://github.com/user-attachments/assets/6b35e92f-9935-463f-b810-ea4ab9fd8994" />


```
X = df.drop(columns=['SalStat'])
y = df['SalStat']
```
```
k_anova = 5
selector_anova = SelectKBest(score_func=f_classif,k=k_anova)
X_anova = selector_anova.fit_transform(X, y)
```
```
selected_features_anova = X.columns[selector_anova.get_support()]
```
```
print("\nSelected features using ANOVA:")
print(selected_features_anova)
```
## OUTPUT

<img width="1046" height="602" alt="image" src="https://github.com/user-attachments/assets/14b4b9eb-8a11-47e9-bcad-232de94a8803" />




```
# Wrapper Method
import pandas as pd
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
df=pd.read_csv("/content/income(1) (1).csv")
# List of categorical columns
categorical_columns = [
'JobType',
'EdType',
'maritalstatus',
'occupation',
'relationship',
'race',
'gender',
'nativecountry'
]
```

```
# Convert the categorical columns to category dtype
df[categorical_columns] = df[categorical_columns].astype('category')
```
```
df[categorical_columns] = df[categorical_columns].apply(lambda x: x.cat.codes)
```
```
df[categorical_columns]
```

```
X = df.drop(columns=['SalStat'])
y = df['SalStat']
```


```
logreg = LogisticRegression()
```
```
n_features_to_select =6
```
```
rfe = RFE(estimator=logreg, n_features_to_select=n_features_to_select)
rfe.fit(X, y)
```


# RESULT:
        Given code is executed successfully...
