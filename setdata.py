import osmnx as ox
import pandas as pd
import numpy as np

# ==============================
# 1. Descargar red de calles
# ==============================
print("📥 Descargando red vial de San Salvador...")
G = ox.graph_from_place("San Salvador, El Salvador", network_type="drive")

# Convertir a GeoDataFrame de aristas
edges = ox.graph_to_gdfs(G, nodes=False, edges=True)

# ==============================
# 2. Seleccionar tramos y generar datos fake
# ==============================
# Seleccionamos 40 tramos al azar
sample_edges = edges.sample(40, random_state=42)

datos = pd.DataFrame({
    "ruta_coords": sample_edges["geometry"].apply(lambda g: list(g.coords)),
    "flujo_real": np.random.randint(200, 600, size=len(sample_edges)),   # tráfico real simulado
    "flujo_pred_lag5": np.random.randint(200, 600, size=len(sample_edges))  # predicción base
})

# Calcular centro de cada tramo
datos["lat_media"] = [np.mean([p[1] for p in coords]) for coords in datos["ruta_coords"]]
datos["lon_media"] = [np.mean([p[0] for p in coords]) for coords in datos["ruta_coords"]]

# ==============================
# 3. Guardar dataset
# ==============================
datos.to_csv("traffic_rutas.csv", index=False)
print("✅ Dataset creado: traffic_rutas.csv")
