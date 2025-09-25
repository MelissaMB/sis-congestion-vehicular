import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

# ====================================
# 1. Cargar datos
# ====================================
# Ajusta el nombre de tu archivo CSV
df = pd.read_csv("traffic_weather_sansalvador.csv")

# ====================================
# 2. Definir Features y Target
# ====================================
numeric_features = [
    "mph", "temperature", "dew_point",
    "humidity", "wind_speed", "wind_gust",
    "pressure", "precip.", "hour_sin", "hour_cos",
    "latitude", "longitude", "flow_lag_5", "flow_lag_10"
]
categorical_features = ["wind", "condition", "week_day"]
binary_features = ["holidays"]

X = df[numeric_features + categorical_features + binary_features]
y = df["flow"]

# ====================================
# 3. Preprocesamiento
# ====================================
preprocessor = ColumnTransformer(
    transformers=[
        ("num", MinMaxScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ],
    remainder="passthrough"
)

# ====================================
# 4. Pipeline con modelo
# ====================================
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ))
])

# ====================================
# 5. Split y entrenamiento
# ====================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Entrenando modelo... ⏳")
model.fit(X_train, y_train)

# ====================================
# 6. Evaluación
# ====================================
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"✅ Entrenamiento completado.")
print(f"📊 Evaluación del modelo:")
print(f"   MAE  : {mae:.2f}")
print(f"   RMSE : {rmse:.2f}")
print(f"   R²   : {r2:.4f}")

# ====================================
# 7. Guardar modelo
# ====================================
joblib.dump(model, "modelo_trafico.pkl")
print("💾 Modelo guardado como modelo_trafico.pkl")
