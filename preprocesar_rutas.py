import os
import ast
import pandas as pd
import osmnx as ox
import networkx as nx
from joblib import Parallel, delayed

# ========= CONFIG =========
ARCHIVO_DATOS = "traffic_weather_sansalvador.csv"
ARCHIVO_GRAFO = "san_salvador.graphml"
ARCHIVO_SALIDA = "traffic_rutas.csv"

# ========= 1. Cargar datos =========
print("📥 Cargando dataset...")
df = pd.read_csv(ARCHIVO_DATOS)

# ========= 2. Cargar o descargar grafo =========
if os.path.exists(ARCHIVO_GRAFO):
    print("📂 Cargando grafo desde archivo...")
    G = ox.load_graphml(ARCHIVO_GRAFO)
else:
    print("📡 Descargando red vial de San Salvador...")
    G = ox.graph_from_place("San Salvador, El Salvador", network_type="drive")
    ox.save_graphml(G, ARCHIVO_GRAFO)
    print("✅ Grafo guardado en", ARCHIVO_GRAFO)

# ========= 3. Asignar nodos más cercanos =========
print("📍 Calculando nodos más cercanos...")
df["nearest_node"] = ox.distance.nearest_nodes(G, df["longitude"], df["latitude"])

# ========= 4. Agrupar por arista =========
# Emparejar cada fila con su siguiente para formar "tramos"
df["nearest_node_next"] = df["nearest_node"].shift(-1)
df = df.dropna(subset=["nearest_node_next"])

# Definir clave de arista (ordenada para evitar duplicados)
df["edge_key"] = df.apply(lambda row: tuple(sorted([row["nearest_node"], row["nearest_node_next"]])), axis=1)

print(f"🔗 Agrupando por {df['edge_key'].nunique()} aristas únicas...")
agrupado = df.groupby("edge_key").agg(
    flujo_real=("flow", "mean"),
    flujo_pred_lag5=("flow_lag_5", "mean"),
    lat_media=("latitude", "mean"),
    lon_media=("longitude", "mean")
).reset_index()

# ========= 5. Calcular rutas por arista =========
def calcular_ruta(edge):
    try:
        orig, dest = edge
        path = nx.shortest_path(G, orig, dest, weight="length")
        coords = [(G.nodes[n]["y"], G.nodes[n]["x"]) for n in path]
        return coords
    except nx.NetworkXNoPath:
        return None

print("🛣️ Calculando rutas...")
agrupado["ruta_coords"] = Parallel(n_jobs=-1, backend="loky", verbose=5)(
    delayed(calcular_ruta)(edge) for edge in agrupado["edge_key"]
)

# ========= 6. Guardar resultado =========
agrupado.to_csv(ARCHIVO_SALIDA, index=False)
print(f"✅ Rutas precalculadas y guardadas en {ARCHIVO_SALIDA}")
