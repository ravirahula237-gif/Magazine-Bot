import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_csv("./raw_regression_housing_1000.csv")

# print("First 10 rows:")
# print(df.head(10))

# print("\nDataset shape:")
# print(df.shape)

# print("\nDataset information:")
# df.info()

# print("\nDataset description:")
# print(df.describe(include="all"))

# print("\nMissing values:")
# print(df.isnull().sum())

# print("\nDuplicate rows:", df.duplicated().sum())


# ==========================================
# 2. HANDLE INVALID VALUES
# ==========================================

invalid_values = [
    'unknown', 'n/a', 'null', 'none', ''
]

df = df.replace(
    r'(?i)^\s*(unknown|n/a|null|none)?\s*$',
    np.nan,
    regex=True
)


# ==========================================
# 3. CLEAN CATEGORICAL COLUMNS
# ==========================================

categorical_cols = [
    'City',
    'Property_Type',
    'Amenities'
]

for col in categorical_cols:
    df[col] = (
        df[col]
        .astype('string')
        .str.strip()
        .str.lower()
    )


# ==========================================
# 4. CONVERT NUMERIC COLUMNS
# ==========================================

numeric_cols = [
    'Area_sqft',
    'Bedrooms',
    'Property_Age_Years',
    'Parking_Spaces',
    'Floor_Number',
    'Price_INR'
]

for col in numeric_cols:
    df[col] = pd.to_numeric(
        df[col].astype('string').str.replace(
            ',', '', regex=False
        ),
        errors='coerce'
    )


# ==========================================
# 5. HANDLE INVALID NEGATIVE VALUES
# ==========================================

non_negative_cols = [
    'Area_sqft',
    'Bedrooms',
    'Property_Age_Years',
    'Parking_Spaces',
    'Price_INR'
]

df[non_negative_cols] = df[non_negative_cols].mask(
    df[non_negative_cols] < 0
)


# ==========================================
# 6. REMOVE ROWS WITH MISSING ESSENTIAL VALUES
# ==========================================

# Target must be available for supervised learning.
# Area and City are also required for this dataset.

df = df.dropna(
    subset=['Area_sqft', 'City', 'Price_INR']
).copy()


# ==========================================
# 7. ENCODE AMENITIES
# ==========================================

df['Amenities'] = df['Amenities'].str.title()

df['Amenities'] = df['Amenities'].str.replace(
    r'\s*,\s*',
    ',',
    regex=True
)

amenities_encoded = df['Amenities'].str.get_dummies(
    sep=','
)

df = pd.concat(
    [
        df.drop(columns=['Amenities']),
        amenities_encoded
    ],
    axis=1
)


# ==========================================
# 8. SEPARATE FEATURES AND TARGET
# ==========================================

y = df['Price_INR']

x = df.drop(
    columns=['Price_INR']
)


# ==========================================
# 9. TRAIN-TEST SPLIT
# ==========================================

x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42
)


# ==========================================
# 10. HANDLE MISSING VALUES
# ==========================================

# Imputation values are calculated ONLY from training data.

categorical_features = [
    'City',
    'Property_Type'
]

numeric_features = [
    'Area_sqft',
    'Bedrooms',
    'Property_Age_Years',
    'Parking_Spaces',
    'Floor_Number'
]


# Categorical columns: Mode imputation

for col in categorical_features:

    mode_value = x_train[col].mode().iloc[0]

    x_train[col] = x_train[col].fillna(mode_value)

    x_test[col] = x_test[col].fillna(mode_value)


# Numeric columns: Median imputation

for col in numeric_features:

    median_value = x_train[col].median()

    x_train[col] = x_train[col].fillna(median_value)

    x_test[col] = x_test[col].fillna(median_value)


# ==========================================
# 11. ONE-HOT ENCODING
# ==========================================

encoder = OneHotEncoder(
    handle_unknown='ignore'
)

# Fit on training data and transform

encoded_train = encoder.fit_transform(
    x_train[categorical_features]
)

# Only transform test data

encoded_test = encoder.transform(
    x_test[categorical_features]
)


# Convert encoded arrays into DataFrames

encoded_train_df = pd.DataFrame(
    encoded_train.toarray(),
    columns=encoder.get_feature_names_out(
        categorical_features
    ),
    index=x_train.index
)

encoded_test_df = pd.DataFrame(
    encoded_test.toarray(),
    columns=encoder.get_feature_names_out(
        categorical_features
    ),
    index=x_test.index
)


# Replace original categorical columns

x_train = pd.concat(
    [
        x_train.drop(columns=categorical_features),
        encoded_train_df
    ],
    axis=1
)

x_test = pd.concat(
    [
        x_test.drop(columns=categorical_features),
        encoded_test_df
    ],
    axis=1
)


# ==========================================
# 12. FEATURE SCALING (X)
# ==========================================

x_scaler = MinMaxScaler(
    feature_range=(-1, 1)
)

# Learn min/max from training data

x_train_scaled = x_scaler.fit_transform(
    x_train
)

# Reuse training min/max for testing data

x_test_scaled = x_scaler.transform(
    x_test
)


# ==========================================
# 13. TARGET SCALING (Y)
# ==========================================

y_scaler = MinMaxScaler(
    feature_range=(-1, 1)
)

y_train_scaled = y_scaler.fit_transform(
    y_train.to_numpy().reshape(-1, 1)
)

y_test_scaled = y_scaler.transform(
    y_test.to_numpy().reshape(-1, 1)
)

# ==========================================
# 14. BUILD THE ANN (final model: 32 -> 16 + Dropout)
# ==========================================

# Fixes Python, NumPy and TensorFlow randomness -> same result every run
keras.utils.set_random_seed(42)

n_features = x_train_scaled.shape[1]

model = keras.Sequential([
    layers.Input(shape=(n_features,)),       # input layer
    layers.Dense(32, activation='relu'),     # hidden layer 1
    layers.Dropout(0.1),                     # reduce overfitting
    layers.Dense(16, activation='relu'),     # hidden layer 2
    layers.Dropout(0.1),                     # reduce overfitting
    layers.Dense(1)                          # output: 1 value, no activation
])

# model.summary()


# ==========================================
# 15. COMPILE
# ==========================================

model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='mse',
    metrics=['mae']
)


# ==========================================
# 16. TRAIN
# ==========================================

early_stop = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=20,
    restore_best_weights=True
)

history = model.fit(
    x_train_scaled,
    y_train_scaled,
    validation_split=0.2,
    epochs=300,
    batch_size=32,
    callbacks=[early_stop],
    verbose=0
)

print("Stopped after", len(history.history['loss']), "epochs")
print("Best val loss   :", round(min(history.history['val_loss']), 4))


# ==========================================
# 17. EVALUATE ON TEST DATA
# ==========================================

# Predict (scaled -1..1) and convert back to real rupees
y_pred = y_scaler.inverse_transform(
    model.predict(x_test_scaled)
).ravel()

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

print(f"\nMAE  : {mae:,.0f} INR")
print(f"RMSE : {rmse:,.0f} INR")
print(f"R2   : {r2:.4f}")

comparison = pd.DataFrame({
    'Actual': y_test.values,
    'Predicted': y_pred.round(0)
})
print(comparison.head(10))


# ==========================================
# 18. PLOTS
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Learning curves (train vs validation loss)
axes[0].plot(history.history['loss'], label='Train loss')
axes[0].plot(history.history['val_loss'], label='Validation loss')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('MSE (scaled)')
axes[0].set_title('Learning curves')
axes[0].legend()

# Plot 2: Actual vs Predicted
axes[1].scatter(y_test, y_pred, alpha=0.6)
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
axes[1].plot([min_val, max_val], [min_val, max_val], 'r--', label='Perfect prediction')
axes[1].set_xlabel('Actual price (INR)')
axes[1].set_ylabel('Predicted price (INR)')
axes[1].set_title('Actual vs Predicted')
axes[1].legend()

plt.tight_layout()
plt.show()
