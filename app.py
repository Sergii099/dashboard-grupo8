import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
import json

from pathlib import Path

st.set_page_config(
    page_title="ShopPredict Analytics",
    page_icon="🛒",
    layout="wide"
)

RUTA = Path(__file__).parent

# Cargar archivos
@st.cache_resource
def cargar_modelo():
    return joblib.load(
        RUTA / "modelo_random_forest.joblib"
    )

@st.cache_data
def cargar_datos():
    with open(
        RUTA / "resultados.json",
        encoding="utf-8"
    ) as archivo:
        info = json.load(archivo)

    datos = pd.read_csv(RUTA / "datos_dashboard.csv")
    importancia = pd.read_csv(RUTA / "importancia_variables.csv")
    ejemplo = pd.read_csv(RUTA / "ejemplo_entrada.csv")

    return info, datos, importancia, ejemplo

try:
    modelo = cargar_modelo()
    info, datos, importancia, ejemplo = cargar_datos()

except Exception:
    st.error("No se pudieron cargar los archivos del modelo. Revisa el repositorio y sus dependencias.")
    st.stop()

# Diseño
st.markdown("""
<style>
.stApp {
    background-color: #0e1421;
    color: #ffffff;
}
[data-testid="stMetric"] {
    background-color: #1c2637;
    border: 1px solid #354154;
    padding: 18px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

st.title("🛒 ShopPredict Analytics")

st.caption(
    "Predicción de intención de compra | "
    "Universidad San Sebastián | Grupo 8"
)

st.write(
    "Herramienta de apoyo para la toma de decisiones "
    "en marketing digital y comercio electrónico."
)

st.sidebar.title("ShopPredict")
st.sidebar.write("Solemne III - Ciencia de Datos")

pagina = st.sidebar.radio(
    "Menú de navegación",
    [
        "Resumen general",
        "Exploración de datos",
        "Evaluación del modelo",
        "Realizar predicción",
        "Información del proyecto"
    ]
)

metricas = info["metricas_random_forest"]

# PÁGINA 1: RESUMEN GENERAL
if pagina == "Resumen general":

    st.header("Resumen del rendimiento")

    st.caption("Resultados obtenidos sobre 2.933 registros de prueba.")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Accuracy", f"{metricas['Accuracy']:.2%}")
    c2.metric("Precisión", f"{metricas['Precisión']:.2%}")
    c3.metric("Recall", f"{metricas['Recall']:.2%}")
    c4.metric("F1-score", f"{metricas['F1-score']:.2%}")

    c1, c2, c3 = st.columns(3)

    c1.metric("AUC-ROC", f"{info['auc_roc']:.4f}")
    c2.metric("Average Precision", f"{info['average_precision']:.4f}")
    c3.metric("Umbral", f"{info['umbral']:.2f}")

    st.warning(
        "Cumplimiento parcial: se superó la meta de recall "
        "del 70 %, pero no la precisión mínima del 30 %."
    )

    st.subheader("Variables más importantes")

    top = importancia.head(10).sort_values("Importancia")

    fig = px.bar(
        top,
        x="Importancia",
        y="Variable",
        orientation="h",
        error_x="Desviación estándar",
        template="plotly_dark",
        color_discrete_sequence=["#60a5fa"],
        labels={
            "Importancia": "Disminución promedio de AP",
            "Variable": "Variable predictora"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "El mes de la visita, la tasa de salida y el "
        "tiempo dedicado a productos presentan el "
        "mayor aporte predictivo. Esto no demuestra causalidad."
    )

# PÁGINA 2: EXPLORACIÓN INTERACTIVA
elif pagina == "Exploración de datos":

    st.header("Exploración de sesiones")

    st.write(
        "Utiliza los filtros para analizar diferentes "
        "segmentos del conjunto de prueba."
    )

    c1, c2 = st.columns(2)

    mes = c1.selectbox(
        "Mes de navegación",
        ["Todos"] + sorted(datos["Month"].unique().tolist())
    )

    visitante = c2.selectbox(
        "Tipo de visitante",
        ["Todos"] + sorted(datos["VisitorType"].unique().tolist())
    )

    filtrados = datos.copy()

    if mes != "Todos":
        filtrados = filtrados[filtrados["Month"] == mes]

    if visitante != "Todos":
        filtrados = filtrados[
            filtrados["VisitorType"] == visitante
        ]

    if filtrados.empty:
        st.warning("No existen registros para estos filtros.")

    else:
        c1, c2, c3 = st.columns(3)

        c1.metric("Sesiones", len(filtrados))
        c2.metric("Compras reales", int(filtrados["Revenue"].sum()))
        c3.metric(
            "Tasa de compra",
            f"{filtrados['Revenue'].mean():.2%}"
        )

        resumen = pd.DataFrame({
            "Resultado": ["Sin compra", "Con compra"],
            "Cantidad": [
                int((filtrados["Revenue"] == 0).sum()),
                int((filtrados["Revenue"] == 1).sum())
            ]
        })

        fig = px.bar(
            resumen,
            x="Resultado",
            y="Cantidad",
            color="Resultado",
            text="Cantidad",
            title="Distribución de sesiones seleccionadas",
            template="plotly_dark"
        )

        st.plotly_chart(fig, use_container_width=True)

        fig2 = px.histogram(
            filtrados,
            x="Puntuacion",
            nbins=20,
            title="Distribución de puntuaciones del modelo",
            template="plotly_dark",
            labels={"Puntuacion": "Puntuación de compra"}
        )

        st.plotly_chart(fig2, use_container_width=True)

        st.caption(
            "Los gráficos e indicadores se actualizan "
            "al cambiar cualquiera de los dos filtros."
        )

# PÁGINA 3: EVALUACIÓN
elif pagina == "Evaluación del modelo":

    st.header("Evaluación técnica")

    comparacion = pd.DataFrame({
        "Árbol de decisión": info["metricas_arbol"],
        "Random Forest": metricas
    }) * 100

    st.dataframe(comparacion.round(2))

    fig = px.bar(
        comparacion.reset_index().melt(
            id_vars="index",
            var_name="Modelo",
            value_name="Resultado"
        ),
        x="index",
        y="Resultado",
        color="Modelo",
        barmode="group",
        template="plotly_dark",
        labels={
            "index": "Métrica",
            "Resultado": "Resultado (%)"
        },
        title="Comparación de modelos"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Matriz de confusión")

    matriz = np.array(info["matriz_confusion"])

    fig = px.imshow(
        matriz,
        text_auto=True,
        x=["Sin compra", "Con compra"],
        y=["Sin compra", "Con compra"],
        labels={
            "x": "Predicción",
            "y": "Resultado real",
            "color": "Sesiones"
        },
        color_continuous_scale="Blues",
        template="plotly_dark"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.write(
        "El modelo identificó correctamente 344 de 458 "
        "compradores reales, pero presentó 845 falsos positivos."
    )

# PÁGINA 4: PREDICCIÓN
elif pagina == "Realizar predicción":

    st.header("Predicción de intención de compra")

    st.write(
        "Completa los datos de una sesión de navegación. "
        "El formulario contiene un ejemplo inicial editable."
    )

    etiquetas = {
        "Administrative": "Páginas administrativas",
        "Administrative_Duration": "Tiempo administrativo (segundos)",
        "Informational": "Páginas informativas",
        "Informational_Duration": "Tiempo informativo (segundos)",
        "ProductRelated": "Páginas de productos",
        "ProductRelated_Duration": "Tiempo en productos (segundos)",
        "BounceRates": "Tasa de rebote (0 a 1)",
        "ExitRates": "Tasa de salida (0 a 1)",
        "SpecialDay": "Proximidad a fecha especial (0 a 1)",
        "Month": "Mes",
        "OperatingSystems": "Código del sistema operativo",
        "Browser": "Código del navegador",
        "Region": "Código de región",
        "TrafficType": "Código del origen del tráfico",
        "VisitorType": "Tipo de visitante",
        "Weekend": "Fin de semana"
    }

    entrada = {}
    categorias = info["categorias"]

    with st.form("formulario_prediccion"):

        columnas = st.columns(2)

        for i, nombre in enumerate(info["columnas_entrada"]):

            with columnas[i % 2]:

                etiqueta = etiquetas.get(nombre, nombre)

                valor = ejemplo[nombre].iloc[0]

                if nombre in categorias:

                    opciones = categorias[nombre]

                    indice = next(
                        (
                            j for j, opcion in enumerate(opciones)
                            if str(opcion).lower() == str(valor).lower()
                        ),
                        0
                    )

                    entrada[nombre] = st.selectbox(
                        etiqueta,
                        opciones,
                        index=indice
                    )

                else:
                    entrada[nombre] = st.text_input(
                        etiqueta,
                        value=str(valor)
                    )

        enviar = st.form_submit_button(
            "Realizar predicción"
        )

    if enviar:

        errores = []

        for nombre in info["columnas_entrada"]:

            if nombre not in categorias:

                try:
                    valor = float(
                        str(entrada[nombre]).replace(",", ".")
                    )

                    if not np.isfinite(valor) or valor < 0:
                        raise ValueError()

                    if nombre in [
                        "BounceRates",
                        "ExitRates",
                        "SpecialDay"
                    ] and valor > 1:
                        raise ValueError()

                    if nombre in [
                        "Administrative",
                        "Informational",
                        "ProductRelated"
                    ] and not valor.is_integer():
                        raise ValueError()

                    entrada[nombre] = valor

                except (ValueError, TypeError):

                    errores.append(
                        f"Revisa el campo: {etiquetas[nombre]}"
                    )

        if errores:

            st.error(
                "Existen datos inválidos o incompletos. "
                "Revisa los campos indicados."
            )

            for error in errores:
                st.write(error)

        else:

            try:
                nuevo = pd.DataFrame([entrada])

                nuevo["Total_Pages"] = (
                    nuevo["Administrative"]
                    + nuevo["Informational"]
                    + nuevo["ProductRelated"]
                )

                nuevo["Total_Duration"] = (
                    nuevo["Administrative_Duration"]
                    + nuevo["Informational_Duration"]
                    + nuevo["ProductRelated_Duration"]
                )

                nuevo["Product_Page_Ratio"] = (
                    nuevo["ProductRelated"]
                    / nuevo["Total_Pages"].replace(0, np.nan)
                ).fillna(0)

                nuevo = nuevo[info["columnas_modelo"]]

                puntuacion = float(
                    modelo.predict_proba(nuevo)[0, 1]
                )

                st.subheader("Resultado de la predicción")

                st.metric(
                    "Puntuación de compra",
                    f"{puntuacion:.2%}"
                )

                st.progress(puntuacion)

                if puntuacion >= info["umbral"]:
                    st.success(
                        "Predicción: sesión con compra."
                    )
                else:
                    st.info(
                        "Predicción: sesión sin compra."
                    )

                st.caption(
                    "Umbral de clasificación: 0,42. "
                    "La puntuación no es una probabilidad "
                    "calibrada ni garantiza una compra."
                )

            except Exception:
                st.error(
                    "No se pudo realizar la predicción. "
                    "Comprueba los valores ingresados "
                    "y vuelve a intentarlo."
                )

# PÁGINA 5: INFORMACIÓN
elif pagina == "Información del proyecto":

    st.header("Información del proyecto")

    st.write("**Universidad:** Universidad San Sebastián")
    st.write("**Asignatura:** Introducción a la Ciencia de Datos")
    st.write("**Grupo:** 8")
    st.write("**Metodología:** CRISP-DM")
    st.write("**Modelo:** Random Forest")
    st.write("**Semilla aleatoria:** 8")
    st.write("**Base original:** 12.330 registros")
    st.write("**Muestra estratificada:** 9.864 registros")
    st.write("**Registros después de limpieza:** 9.775")

    st.markdown(
        "**Fuente:** [UCI Machine Learning Repository]"
        "(https://doi.org/10.24432/C5F88Q)"
    )

    st.subheader("Limitaciones")

    st.write("""
    - Desbalance entre sesiones con y sin compra.
    - Presencia de falsos positivos.
    - Antigüedad de la base de datos.
    - Falta de validación en otras tiendas online.
    - Disponibilidad temporal de las variables pendiente de validar.
    """)

    st.subheader("Aplicación propuesta")

    st.write(
        "Apoyar al encargado de marketing digital en "
        "la identificación de compradores potenciales. "
        "Se recomienda realizar una prueba piloto antes "
        "de implementar el modelo en una empresa real."
    )

st.sidebar.divider()
st.sidebar.caption("Proyecto académico - USS - Grupo 8")
