import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import joblib
import numpy as np

# 1. Cargar datos
df = pd.read_csv("data/gastos_medicos.csv")
X = df.drop("gastos", axis=1)
y = df["gastos"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. Preprocesamiento
num_features = ["edad", "imc", "hijos"]
cat_features = ["sexo", "fumador", "region"]

preprocesador = ColumnTransformer([
    ("num", StandardScaler(), num_features),
    ("cat", OneHotEncoder(drop="first", sparse_output=False), cat_features)
])

# 3. Definir los modelos
modelos = {
    "Regresión Lineal": LinearRegression(),
    "Árbol de Regresión": DecisionTreeRegressor(max_depth=5, random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42)
}

pipelines = {}
metadata = {}

# 4. Entrenar y evaluar
print("Resultados en Test:")
for nombre, modelo in modelos.items():
    pipeline = Pipeline([
        ("preprocesador", preprocesador),
        ("modelo", modelo)
    ])
    pipeline.fit(X_train, y_train)
    
    y_pred = pipeline.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print(f"{nombre} -> R²: {r2:.3f} | RMSE: ${rmse:,.0f}")
    
    pipelines[nombre] = pipeline
    metadata[nombre] = {"r2_test": r2, "rmse_test": rmse}

# 5. Exportar todo junto
joblib.dump(pipelines, "models/modelos.pkl")
joblib.dump(metadata, "models/metadata.pkl")
print("Modelos exportados correctamente.")