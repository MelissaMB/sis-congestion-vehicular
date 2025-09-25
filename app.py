import dash
from dash import dcc, html, Input, Output, State
import dash_leaflet as dl
import dash_bootstrap_components as dbc
import osmnx as ox
import networkx as nx
import numpy as np
import time
import matplotlib.colors as mcolors

# ==============================
# 1. Grafo de calles y ruta base
# ==============================
def obtener_grafo():
    metrocentro = (13.6980, -89.1910)
    ues = (13.7080, -89.2030)
    
    # Grafo de calles alrededor de Metrocentro
    G = ox.graph_from_point(metrocentro, dist=5000, network_type="drive")
    
    # Nodos más cercanos
    nodo_inicio = ox.distance.nearest_nodes(G, metrocentro[1], metrocentro[0])
    nodo_destino = ox.distance.nearest_nodes(G, ues[1], ues[0])
    
    # Ruta más corta
    ruta_nodos = nx.shortest_path(G, nodo_inicio, nodo_destino, weight="length")
    
    # Coordenadas de la ruta
    ruta_coords = [(G.nodes[n]["y"], G.nodes[n]["x"]) for n in ruta_nodos]
    
    return G, ruta_coords, metrocentro, ues

G, ruta_coords, metrocentro, ues = obtener_grafo()

# ==============================
# 2. Funciones de simulación
# ==============================
def flujo_color(flujo):
    """
    Genera un color suave entre verde (flujo bajo), amarillo (medio) y rojo (alto).
    """
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "trafico", ["#00FF00", "#FFFF00", "#FF0000"]
    )
    color = cmap(flujo)  # flujo ∈ [0,1]
    return mcolors.to_hex(color)

def crear_polilinea_trafico(ruta, minutos):
    polilineas = []
    n = len(ruta) - 1

    flujo_slider = {
        0: 0.1,    # Ahora -> muy ligero (verde)
        30: 0.5,   # +30 min -> tráfico medio (amarillo/naranja)
        60: 0.6,   # +1h -> pesado pero no rojo (naranja fuerte)
        90: 0.7,   # +1h30 -> más pesado (rojo/naranja)
        120: 0.4   # +2h -> vuelve a bajar (amarillo-verde)
    }
    flujo_base = flujo_slider.get(minutos, 0.1)

    # 🔍 Debug: imprime el flujo base y los colores
    debug_colores = []
    for i in range(n):
        factor_pos = i / n
        flujo_segmento = flujo_base * (0.8 + 0.4 * np.sin(factor_pos * np.pi))
        flujo_segmento = np.clip(flujo_segmento, 0, 1)
        color = flujo_color(flujo_segmento)
        debug_colores.append(color)

        polilineas.append(
            dl.Polyline(
                id=f"segmento-{i}-{minutos}",  # 🔑 clave única depende del tiempo
                positions=[ruta[i], ruta[i+1]],
                color=color,
                weight=6,
                opacity=0.9,
                className="trafico-linea"
            )
        )

    return polilineas


def crear_ruta_alterna(geojson, minutos):
    if not geojson or "features" not in geojson:
        return []
    for feature in geojson["features"]:
        if feature["geometry"]["type"] == "LineString":
            ruta = [(c[1], c[0]) for c in feature["geometry"]["coordinates"]]
            return crear_polilinea_trafico(ruta, minutos)
    return []

# ==============================
# 3. App Dash
# ==============================
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

app.layout = dbc.Container([
    html.H2("🛣️ Sistema de predicción de tráfico", 
            className="text-center my-3"),

    dbc.Row([
        dbc.Col([
            html.Label("Predicción en minutos:"),
            dcc.Slider(
                id="slider-tiempo",
                min=0, max=120, step=30, value=0,
                marks={0:"Ahora",30:"+30m",60:"+1h",90:"+1h30",120:"+2h"},
                tooltip={"placement":"bottom"}
            )
        ], width=8)
    ], className="mb-3"),

    dbc.Row([
        dbc.Col([
            dcc.Loading(
                id="loading-mapa",
                type="circle",
                children=html.Div([
                    dl.Map(
                        center=((metrocentro[0]+ues[0])/2, (metrocentro[1]+ues[1])/2),
                        zoom=14,
                        children=[
                            dl.TileLayer(),
                            dl.LayerGroup(id="rutas-trafico"),
                            dl.LayerGroup(id="ruta-alterna"),
                            dl.LayerGroup(id="marcadores-puntos"),
                            dl.FeatureGroup(id="grupo-edicion", children=[
                                dl.EditControl(
                                    id="edit-control",
                                    position="topleft",
                                    draw={"marker": True, "polyline": True},
                                    edit={"edit": True, "remove": True}
                                )
                            ])
                        ],
                        style={'width': '100%', 'height': '75vh'}
                    ),
                    html.Div(id="loading-output")
                ])
            )
        ])
    ])
], fluid=True)

dbc.Row([
    dbc.Col([
        html.Label("Punto de inicio (lat, lon):"),
        dbc.InputGroup([
            dbc.InputGroupText("Lat"),
            dbc.Input(id="lat-inicio", type="number", value=13.6980, step=0.0001),
            dbc.InputGroupText("Lon"),
            dbc.Input(id="lon-inicio", type="number", value=-89.1910, step=0.0001),
        ], className="mb-2"),

        html.Label("Punto de destino (lat, lon):"),
        dbc.InputGroup([
            dbc.InputGroupText("Lat"),
            dbc.Input(id="lat-destino", type="number", value=13.7080, step=0.0001),
            dbc.InputGroupText("Lon"),
            dbc.Input(id="lon-destino", type="number", value=-89.2030, step=0.0001),
        ])
    ], width=8)
], className="mb-3"),


# ==============================
# 4. Callback principal
# ==============================
@app.callback(
    Output("rutas-trafico", "children"),
    Output("ruta-alterna", "children"),
    Output("marcadores-puntos", "children"),
    Output("loading-output", "children"),
    Input("slider-tiempo", "value"),
    State("edit-control", "geojson")
)
def actualizar_trafico(minutos, geojson):
    time.sleep(0.9)  # Simular carga

    polilineas_principal = crear_polilinea_trafico(ruta_coords, minutos)
    polilineas_alterna = crear_ruta_alterna(geojson, minutos)

    marcadores = [
        dl.Marker(position=metrocentro, children=dl.Popup("Inicio: Metrocentro")),
        dl.Marker(position=ues, children=dl.Popup("Destino: UES"))
    ]

    return polilineas_principal, polilineas_alterna, marcadores, ""

# ==============================
# 5. Ejecutar la app
# ==============================
if __name__ == "__main__":
    app.run(debug=True)
