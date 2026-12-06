# ShopPredict Analytics

Dashboard interactivo de predicción de intención de compra en comercio electrónico.

## Información académica

- Universidad: Universidad San Sebastián.
- Asignatura: Introducción a la Ciencia de Datos.
- Evaluación: Solemne III.
- Grupo: 8.
- Metodología: CRISP-DM.
- Semilla aleatoria: 8.

## Objetivo

Predecir si una sesión de navegación finalizará en una compra mediante un modelo Random Forest.

## Fuente de datos

Online Shoppers Purchasing Intention Dataset.

UCI Machine Learning Repository.

https://doi.org/10.24432/C5F88Q

## Resultados del modelo

| Métrica | Resultado |
|---|---|
| Accuracy | 67,30 % |
| Precisión | 28,93 % |
| Recall | 75,11 % |
| F1-score | 41,77 % |
| AUC-ROC | 0,7832 |
| Average Precision | 0,3781 |
| Umbral | 0,42 |

El criterio de éxito se cumplió parcialmente.

## Funcionalidades

- Visualización de métricas.
- Importancia de variables.
- Filtros por mes y tipo de visitante.
- Comparación de modelos.
- Matriz de confusión.
- Predicción de nuevos registros.
- Validación de entradas incorrectas.

## Archivos del proyecto

- app.py: aplicación principal.
- requirements.txt: dependencias.
- modelo_random_forest.joblib: modelo entrenado.
- resultados.json: métricas y configuración.
- datos_dashboard.csv: datos para visualizaciones.
- importancia_variables.csv: importancia predictiva.
- ejemplo_entrada.csv: ejemplo para predicciones.

## Ejecución local

1. Instalar Python 3.13.
2. Descargar el repositorio desde Code > Download ZIP.
3. Descomprimir los archivos.
4. Abrir CMD dentro de la carpeta del proyecto.
5. Crear un entorno virtual:

```bash
python -m venv .venv
```

6. Activar el entorno virtual:

```bash
.venv\Scripts\activate.bat
```

7. Instalar las dependencias:

```bash
python -m pip install -r requirements.txt
```

8. Ejecutar el dashboard:

```bash
python -m streamlit run app.py
```

9. Abrir http://localhost:8501

## Limitaciones

- Desbalance de clases.
- Elevada cantidad de falsos positivos.
- Antigüedad de los datos.
- Falta de validación en otras tiendas online.
- Disponibilidad temporal de las variables pendiente de comprobar.

## Aplicación propuesta

Apoyar al encargado de marketing digital en la identificación de compradores potenciales y la planificación de estrategias comerciales.

Proyecto desarrollado con fines académicos.
