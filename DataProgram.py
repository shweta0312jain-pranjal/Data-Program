import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

Titanic = pd.read_csv("Titanic Dataset.csv")
Titanic.columns = Titanic.columns.str.strip()
print(Titanic.head())
print(Titanic.shape)
print(Titanic.isnull().sum())
sns.heatmap(Titanic.isnull(), cmap = "spring")
plt.show()
Titanic.drop("Cabin", axis = 1, inplace = True)
print(Titanic.head())
Titanic.dropna(inplace=True)
sns.heatmap(Titanic.isnull(), cbar =False)
plt.show()
print(Titanic.isnull().sum())
sex = pd.get_dummies(Titanic["Sex"], drop_first = True)
embarked = pd.get_dummies(Titanic["Embarked"], drop_first = True)
pclass = pd.get_dummies(Titanic["Pclass"], drop_first = True)
Titanic = pd.concat([Titanic, sex, embarked, pclass], axis = 1)
print(Titanic.head())