# Proyecto: Pipeline de Ciencia de Datos — Predicción de Recomendación en Moda

## 1. Introducción

En este proyecto se construye un pipeline completo de aprendizaje automático para predecir si una clienta recomendaría o no un producto de moda basándose en información estructurada y texto libre procedente de reseñas.

El escenario del proyecto se centra en StyleSense, un minorista en línea de ropa femenina que necesita aprovechar las reseñas existentes para estimar automáticamente si una clienta recomendaría un producto. Esto permite extraer información útil de reseñas incompletas y apoyar el análisis de satisfacción del cliente.

El conjunto de datos contiene diferentes tipos de variables:

- Variables numéricas, como la edad y el número de votos positivos recibidos por una reseña.
- Variables categóricas, como el identificador de prenda, la división, el departamento y la clase del producto.
- Variables de texto, como el título y el contenido de la reseña.

El objetivo es entrenar, ajustar y evaluar un modelo de clasificación binaria utilizando un pipeline de scikit-learn que integre todo el flujo de trabajo: limpieza de datos, transformación de variables, procesamiento de texto, entrenamiento del modelo, evaluación, guardado del modelo e inferencia.

## 2. Carga de librerías y datos

El proyecto utiliza Python en un entorno de Jupyter Notebook. Las principales librerías utilizadas son:

```python
numpy
pandas
matplotlib
scikit-learn
spacy
joblib
```

Los datos se cargan desde el archivo:

```text
data/reviews.csv
```

El dataset contiene reseñas de productos de moda y una variable objetivo llamada:

```text
Recommended IND
```

Esta variable indica si la clienta recomienda el producto:

- `1`: recomienda el producto.
- `0`: no recomienda el producto.

## 3. Exploración inicial de los datos

Durante la exploración inicial se revisan:

- Dimensiones del dataset.
- Nombres de columnas.
- Tipos de datos.
- Valores nulos.
- Distribución de la variable objetivo.
- Resumen estadístico de variables numéricas.
- Número de categorías únicas en variables categóricas.
- Longitud de los textos de reseñas.

Esta exploración permite entender la estructura del problema antes de construir el pipeline de aprendizaje automático.

## 4. Definición de variables predictoras y variable objetivo

La variable objetivo es:

```python
y = data["Recommended IND"]
```

Las variables predictoras son todas las demás columnas:

```python
X = data.drop("Recommended IND", axis=1)
```

Las características se agrupan por tipo de dato:

### Variables de texto

```python
text_features = ["Title", "Review Text"]
```

### Variables numéricas

```python
numeric_features = ["Age", "Positive Feedback Count"]
```

### Variables categóricas

```python
categorical_features = [
    "Clothing ID",
    "Division Name",
    "Department Name",
    "Class Name"
]
```

`Clothing ID` se trata como variable categórica porque representa un identificador de producto, no una magnitud continua.

## 5. División en datos de entrenamiento y prueba

El conjunto de datos se divide en entrenamiento y prueba mediante `train_test_split`.

El modelo se entrena únicamente con los datos de entrenamiento y se evalúa con los datos de prueba. Esto permite medir el rendimiento del modelo sobre ejemplos no vistos durante el entrenamiento.

## 6. Construcción del pipeline de preprocesamiento

El preprocesamiento se realiza dentro de un `ColumnTransformer`, aplicando transformaciones diferentes según el tipo de dato.

### Procesamiento de texto

Las columnas `Title` y `Review Text` se combinan en una sola entrada textual. Después se aplican pasos básicos de NLP:

- Conversión a minúsculas.
- Eliminación de URLs.
- Eliminación de signos de puntuación.
- Eliminación de números.
- Normalización de espacios.
- Vectorización mediante TF-IDF.

La vectorización TF-IDF permite transformar el texto en variables numéricas que pueden ser utilizadas por el modelo.

### Procesamiento numérico

Las variables numéricas se procesan con:

- `SimpleImputer(strategy="median")` para manejar valores nulos.
- `StandardScaler()` para escalar las variables.

### Procesamiento categórico

Las variables categóricas se procesan con:

- `SimpleImputer(strategy="most_frequent")` para manejar valores nulos.
- `OneHotEncoder(handle_unknown="ignore")` para codificar categorías y evitar errores con categorías nuevas.

## 7. Construcción del pipeline del modelo

El pipeline completo combina el preprocesamiento y el modelo de clasificación en una sola estructura de scikit-learn.

El modelo utilizado es:

```python
LogisticRegression
```

Este modelo es adecuado para clasificación binaria y suele funcionar bien con características dispersas generadas por TF-IDF.

El pipeline completo incluye:

1. Preprocesamiento de texto.
2. Preprocesamiento numérico.
3. Preprocesamiento categórico.
4. Clasificador Logistic Regression.

Esto asegura que las mismas transformaciones se apliquen durante entrenamiento e inferencia.

## 8. Ajuste de hiperparámetros

El ajuste de hiperparámetros se realiza con `GridSearchCV` y validación cruzada.

Los hiperparámetros ajustados incluyen:

- Número máximo de características generadas por TF-IDF.
- Rango de n-gramas de TF-IDF.
- Parámetro de regularización `C` de Logistic Regression.

Ejemplo de grid utilizado:

```python
param_grid = {
    "preprocessor__text__tfidf__max_features": [2000, 3000, 5000],
    "preprocessor__text__tfidf__ngram_range": [(1, 1), (1, 2)],
    "classifier__C": [0.1, 1.0, 10.0]
}
```

El objetivo del ajuste es encontrar una combinación de hiperparámetros que mejore el rendimiento del modelo.

## 9. Evaluación del modelo final

El modelo se evalúa utilizando métricas adecuadas para clasificación binaria:

- Accuracy
- Precision
- Recall
- F1-score
- Classification report
- Confusion matrix

El modelo baseline obtuvo los siguientes resultados:

```text
Accuracy:  0.8726
Precision: 0.9599
Recall:    0.8821
F1-score:  0.9193
```

Después del ajuste de hiperparámetros, el modelo ajustado se evalúa sobre el conjunto de prueba y se compara con el baseline mediante una tabla y un gráfico de barras.

## 10. Conclusiones

El proyecto demuestra un flujo completo de machine learning aplicado a un problema de clasificación binaria con datos mixtos.

El pipeline final permite procesar correctamente:

- Datos numéricos.
- Datos categóricos.
- Datos de texto.

El uso de TF-IDF permite extraer información útil de las reseñas escritas por las clientas. La combinación de `ColumnTransformer` y `Pipeline` garantiza que todo el flujo de preprocesamiento y predicción sea reproducible y reutilizable.

El modelo baseline ya obtuvo un rendimiento sólido, especialmente en precision y F1-score. Posteriormente, el ajuste de hiperparámetros con `GridSearchCV` permitió evaluar diferentes configuraciones del pipeline y seleccionar el mejor modelo.

En conjunto, el proyecto cubre las fases principales de un pipeline de ciencia de datos: exploración, preparación de datos, procesamiento NLP, entrenamiento, ajuste de hiperparámetros, evaluación, guardado del modelo e inferencia.

## 11. Guardado del modelo entrenado

El pipeline final entrenado se guarda utilizando `joblib`:

```python
joblib.dump(final_model, "fashion_recommendation_pipeline.pkl")
```

Después, el modelo se vuelve a cargar para comprobar que puede utilizarse en inferencia:

```python
loaded_model = joblib.load("fashion_recommendation_pipeline.pkl")
```

El modelo cargado se prueba con una nueva reseña de ejemplo y genera:

- La clase predicha.
- La probabilidad de no recomendación.
- La probabilidad de recomendación.

Esto confirma que el pipeline completo puede reutilizarse para nuevas predicciones sin aplicar manualmente los pasos de preprocesamiento.
