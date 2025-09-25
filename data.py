import pandas as pd
import numpy as np

# ====================================
# 1. Cargar dataset
# ====================================
df = pd.read_csv("traffic_weather_original.csv")

# ====================================
# 2. Definir sensores reales en San Salvador
# ====================================
sensors = [
    (13.681940, -89.236640),  # Sensor 1 - Bulevar Los Próceres
    (13.698710, -89.241030),  # Sensor 2 - Redondel Masferrer
    (13.710020, -89.155980),  # Sensor 3 - Panamericana Soyapango
    (13.698120, -89.191280),  # Sensor 4 - Alameda Juan Pablo II
    (13.717400, -89.227600),  # Sensor 5 - Bulevar Constitución
]

# ====================================
# 3. Asignar coordenadas a cada fila
#    - Método 1: Secuencial (cíclico)
# ====================================
df["latitude"], df["longitude"] = zip(*[sensors[i % len(sensors)] for i in range(len(df))])

# ====================================
# 4. (Opción alternativa) Asignación aleatoria
# ====================================
# np.random.seed(42)  # para reproducibilidad
# coords = np.array(sensors)
# idx = np.random.randint(0, len(sensors), size=len(df))
# df["latitude"] = coords[idx, 0]
# df["longitude"] = coords[idx, 1]

# ====================================
# 5. Guardar dataset modificado
# ====================================
df.to_csv("traffic_weather_sansalvador.csv", index=False)

print("✅ Dataset actualizado con coordenadas reales de San Salvador")
