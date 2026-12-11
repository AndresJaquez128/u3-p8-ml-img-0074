# Jaquez Andres NC = 0074 | Fecha 2/12/2026
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os

print("Jaquez Andres NC = 0074 | Fecha 2/12/2026")

# Creamos la carpeta 'datos' si no existe
os.makedirs("datos", exist_ok=True)

# Ejercicio No 30: Segmentación de consultas médicas por urgencia
datos_triaje = {
    "Folio_ID": [f"URG-{i:03d}" for i in range(1, 13)],
    "Temperatura_C": [36.6, 36.8, 36.5, 36.7, 39.5, 40.0, 39.2, 39.8, 37.8, 38.0, 37.7, 38.1],
    "Nivel_Dolor_1_10": [2, 1, 2, 3, 9, 10, 8, 9, 5, 6, 5, 6],
    "Prioridad_Triaje": ["Verde", "Consulta General", "Verde", "Leve", "Rojo", "Emergencia", "Rojo", "Emergencia", "Amarillo", "Observación", "Amarillo", "Observación"]
}
df = pd.DataFrame(datos_triaje)

# Guardamos los datos originales en un archivo CSV
df.to_csv("datos/consultas_medicas.csv", index=False)

print("\n--- DATOS ORIGINALES DE CONSULTAS MÉDICAS --- 0074")
print(df.head(6))

# Seleccionamos las variables numéricas para entrenar el modelo
X = df[["Temperatura_C", "Nivel_Dolor_1_10"]]

# Estandarizamos los datos
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

# Definimos 3 grupos de urgencia médica
modelo_kmeans = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

# Entrenamos el modelo y asignamos cada consulta a un grupo
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

print("\n--- CONSULTAS MÉDICAS AGRUPADAS POR EL MODELO --- 0074")
print(df[[
    "Folio_ID",
    "Temperatura_C",
    "Nivel_Dolor_1_10",
    "Segmento"
]])

# --------------------------------------------------
# CLASIFICACIÓN DE LOS SEGMENTOS POR NIVEL DE URGENCIA
# --------------------------------------------------

# Calculamos el nivel de dolor promedio de cada grupo para ordenarlos
promedios = df.groupby("Segmento")["Nivel_Dolor_1_10"].mean()

# Ordenamos los segmentos desde menor urgencia a mayor urgencia
segmentos_ordenados = promedios.sort_values().index.tolist()

# Diccionario de recomendaciones médicas
catalogo_recomendaciones = {
    segmentos_ordenados[0]: (
        "Consulta general / Atención ambulatoria estándar"
    ),

    segmentos_ordenados[1]: (
        "Pasar a observación y monitorear signos vitales"
    ),

    segmentos_ordenados[2]: (
        "Atención inmediata en sala de choque / Emergencia"
    )
}

# Asignamos una categoría de urgencia a cada segmento
categorias_urgencia = {
    segmentos_ordenados[0]: "Urgencia Baja (Verde)",
    segmentos_ordenados[1]: "Urgencia Media (Amarillo)",
    segmentos_ordenados[2]: "Urgencia Alta (Rojo)"
}

# Asignamos las recomendaciones y categorías a cada consulta
df["Nivel_Urgencia"] = df["Segmento"].map(categorias_urgencia)

df["Recomendacion"] = df["Segmento"].map(
    catalogo_recomendaciones
)

print("\n--- SISTEMA DE CLASIFICACIÓN ACTIVO --- 0074")

for _, fila in df.iterrows():
    print(
        f"Folio {fila['Folio_ID']} "
        f"(Grupo {fila['Segmento']}) -> "
        f"{fila['Nivel_Urgencia']} | "
        f"Recomendación: {fila['Recomendacion']}"
    )

# Guardamos los resultados de la clasificación
df.to_csv("datos/consultas_medicas_clasificadas.csv", index=False)

# --------------------------------------------------
# GRÁFICA DE CLASIFICACIÓN
# --------------------------------------------------

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=df,
    x="Temperatura_C",
    y="Nivel_Dolor_1_10",
    hue="Nivel_Urgencia",
    style="Nivel_Urgencia",
    palette="viridis",
    s=150
)

plt.title(
    "Clasificación de Consultas Médicas por Urgencia 0074",
    fontsize=14
)

plt.xlabel("Temperatura Corporal (°C)", fontsize=11)
plt.ylabel("Nivel de Dolor (1-10)", fontsize=11)

plt.legend(title="Nivel de Urgencia")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()

plt.show()

print("Jaquez Andres NC = 0074 | Fecha 2/12/2026")