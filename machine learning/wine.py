import pandas as pd
from sklearn.datasets import load_wine
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, MinMaxScaler, StandardScaler


# Task 1: Dataset Exploration

wine_data = load_wine()
X = pd.DataFrame(wine_data.data, columns=wine_data.feature_names)
y = pd.Series(wine_data.target, name='Wine_Class')


print(f"Number of Rows/Columns: {X.shape}")
print(f"Feature Names: {X.columns.tolist()}")
print(f"Label Column: Wine_Class (Target)")
print("\nData Types:\n", X.dtypes)

# Task 2 & 3: Identify and Handle Data Issues

print("\nTask 2 & 3: Data Issues & Handling")
print(f"Missing Values:\n{X.isnull().sum().sum()}")
print(f"Duplicate Rows: {X.duplicated().sum()}")

#Handling Missing Values 
X = X.fillna(X.median()) 

# Outlier Detection using IQR method
Q1 = X.quantile(0.25)
Q3 = X.quantile(0.75)
IQR = Q3 - Q1
outliers = ((X < (Q1 - 1.5 * IQR)) | (X > (Q3 + 1.5 * IQR))).sum()
print("\nOutliers detected per feature:\n", outliers)



# Task 4: Encode Categorical Variables

print("\nTask 4: Encoding")

le = LabelEncoder()
y_label_encoded = le.fit_transform(y)
print("Label Encoding (first 5):", y_label_encoded[:5])


# Task 5: Feature Scaling
print("\nTask 5: Feature Scaling")

#Normalization (Min-Max)  Range [0, 1]
scaler_minmax = MinMaxScaler()
X_normalized = pd.DataFrame(scaler_minmax.fit_transform(X), columns=X.columns)
print("\n--- Normalized Data (First 5 rows) ---")
print(X_normalized.head())


# Standardization (Z-score scaling)  Mean 0, Std 1
scaler_std = StandardScaler()
X_standardized = pd.DataFrame(scaler_std.fit_transform(X), columns=X.columns)
print("\n--- Standardized Data (First 5 rows) ---")
print(X_standardized.head())



# Task 6: Identify Features and Labels

print("\nTask 6: Features (X) and Labels (y)")

print(f"Features (X) shape: {X.shape}")
print(f"Labels (y) shape: {y.shape}")
