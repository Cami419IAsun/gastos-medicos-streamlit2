"""
App de Machine Learning: Predicción de gastos médicos.
Curso de Ciencia de Datos - Ingeniería Industrial.
"""
import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

st.set_page_config(
    page_title="Predicción de gastos médicos",
    page_icon="💰",
    layout="wide"
)

# ---------- Carga de modelos con caché ----------
@st.cache_resource
def cargar_modelos():
    """Carga el diccionario de modelos y metadata UNA sola vez."""
    pipelines = joblib.load("models/modelos.pkl")
    metadata = joblib.load("models/metadata.pkl")
    return pipelines, metadata

pipelines, metadata = cargar_modelos()

# ---------- Encabezado ----------
st.title("💰 Predicción de gastos médicos")
st.markdown("""
Esta app estima los gastos médicos anuales de un paciente utilizando distintos 
algoritmos de Machine Learning. Ingresa los datos y evalúa los resultados.
""")

# ---------- Sidebar: Selección de Modelo ----------
with st.sidebar:
    st.header("⚙️ Configuración del Modelo")
    
    # Lo que ve el usuario en la página
    seleccion_ui = st.selectbox(
        "Selecciona el algoritmo:",
        ["Regresión Lineal", "Árbol de decisión", "Random Forest"]
    )
    
    # El traductor interno para que Python no falle al buscar en el .pkl
    mapa_modelos = {
        "Regresión Lineal": "Regresión Lineal",
        "Árbol de decisión": "Árbol de Regresión", 
        "Random Forest": "Random Forest"
    }
    modelo_interno = mapa_modelos[seleccion_ui]
    
    st.divider()
    
    st.header("📐 Calidad del modelo activo")
    st.metric("R² en test", f"{metadata[modelo_interno]['r2_test']:.3f}")
    st.metric("RMSE en test", f"${metadata[modelo_interno]['rmse_test']:,.0f}")
    st.caption("Métricas calculadas sobre 20% de datos no vistos.")

# ---------- Formulario de inputs ----------
with st.form("formulario_paciente"):
    st.subheader("📋 Datos del paciente")

    col1, col2 = st.columns(2)
    with col1:
        edad = st.number_input("Edad", 18, 64, 30)
        imc = st.number_input(
            "IMC (Índice de Masa Corporal)",
            min_value=15.0, max_value=55.0, value=25.0, step=0.1
        )
        hijos = st.number_input("Número de hijos", 0, 5, 0)
    with col2:
        sexo = st.radio("Sexo", ["mujer", "hombre"], horizontal=True)
        fumador = st.radio("¿Es fumador?", ["no", "si"], horizontal=True)
        region = st.selectbox(
            "Región",
            ["suroccidente", "suroriente", "noroccidente", "nororiente"]
        )

    enviado = st.form_submit_button(
        "🔮 Predecir gastos", type="primary",
        use_container_width=True
    )

# ---------- Predicción y resultados ----------
if enviado:
    # Construir DataFrame
    X_nuevo = pd.DataFrame([{
        "edad": edad, "imc": imc, "hijos": hijos,
        "sexo": sexo, "fumador": fumador, "region": region
    }])

    # Calcular predicciones con los TRES modelos para comparar
    pred_lr = pipelines["Regresión Lineal"].predict(X_nuevo)[0]
    pred_dt = pipelines["Árbol de Regresión"].predict(X_nuevo)[0]
    pred_rf = pipelines["Random Forest"].predict(X_nuevo)[0]
    
    # Seleccionar la predicción principal usando la llave interna
    prediccion_activa = pipelines[modelo_interno].predict(X_nuevo)[0]
    rmse_activo = metadata[modelo_interno]["rmse_test"]
    
    st.divider()
    
    # Comparación visual lado a lado (Mostramos el nombre amigable)
    st.subheader("⚖️ Comparativa de Predicciones")
    c1, c2, c3 = st.columns(3)
    c1.metric("Regresión Lineal", f"${pred_lr:,.0f}")
    c2.metric("Árbol de decisión", f"${pred_dt:,.0f}")
    c3.metric("Random Forest", f"${pred_rf:,.0f}")
    
    st.divider()

    # Título con el nombre amigable
    st.subheader(f"📊 Resultado detallado ({seleccion_ui})")

    col1, col2 = st.columns([1, 2])
    with col1:
        st.metric("Gasto médico estimado", f"${prediccion_activa:,.0f}")
        st.caption(f"Intervalo (±1 RMSE): ${max(0, prediccion_activa - rmse_activo):,.0f} – ${prediccion_activa + rmse_activo:,.0f}")

        # Alertas según rango
        if prediccion_activa > 30000:
            st.error("⚠️ Gasto proyectado MUY ALTO")
        elif prediccion_activa > 15000:
            st.warning("🟡 Gasto proyectado ALTO")
        else:
            st.success("✅ Gasto normal")

    with col2:
        # Velocímetro dinámico
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prediccion_activa,
            number={"prefix": "$", "valueformat": ",.0f"},
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": "Nivel de riesgo financiero"},
            gauge={
                "axis": {"range": [0, 50000]},
                "bar": {"color": "#1e3a8a"},
                "steps": [
                    {"range": [0, 10000], "color": "#dcfce7"},
                    {"range": [10000, 25000], "color": "#fef3c7"},
                    {"range": [25000, 50000], "color": "#fee2e2"}
                ]
            }
        ))
        fig.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)

    # Interpretabilidad adaptativa usando la llave interna
    with st.expander("🔍 ¿Cómo interpreta este modelo las variables?"):
        modelo_base = pipelines[modelo_interno].named_steps["modelo"]
        nombres = pipelines[modelo_interno].named_steps["preprocesador"].get_feature_names_out()
        
        tipo_modelo = type(modelo_base).__name__
        
        if tipo_modelo == "LinearRegression":
            valores = modelo_base.coef_
            titulo_grafico = "Coeficientes (Naranja: aumenta gastos · Azul: reduce)"
            colores = ["#ea580c" if c > 0 else "#1e3a8a" for c in valores]
            explicacion = "El coeficiente indica el cambio exacto en el gasto al alterar esa variable, manteniendo las demás constantes."
        else:
            valores = modelo_base.feature_importances_
            titulo_grafico = "Importancia de Variables (Feature Importance)"
            colores = ["#10b981"] * len(valores)
            explicacion = "Muestra qué porcentaje de las decisiones del modelo dependen de cada variable. No indica si el efecto es positivo o negativo, solo su peso predictivo."

        coefs = pd.DataFrame({
            "variable": nombres,
            "valor": valores,
            "color": colores
        }).sort_values("valor", key=abs, ascending=True)

        fig = go.Figure(go.Bar(
            x=coefs["valor"],
            y=coefs["variable"],
            orientation="h",
            marker_color=coefs["color"]
        ))
        fig.update_layout(title=titulo_grafico, height=400)
        st.plotly_chart(fig, use_container_width=True)
        st.caption(explicacion)

# ---------- Documentación y Conclusiones ----------
st.divider()
with st.expander("💡 ¿Cuál modelo recomiendo usar en producción?"):
    st.markdown("""
    **Análisis de los tres algoritmos evaluados:**
    
    * **Regresión Lineal:** Es el modelo más interpretable, pero asume que el impacto de variables como la edad y el IMC es constante y aditivo. Falla en capturar interacciones complejas (ej. el IMC tiene un impacto drásticamente mayor si la persona es fumadora).
    * **Árbol de Decisión:** Captura estas no-linealidades haciendo cortes lógicos (`if fumador == si and imc > 30`), pero un solo árbol es propenso a ser inestable y rígido (overfitting o underfitting dependiendo de la profundidad máxima).
    * **Random Forest:** **(Modelo Recomendado)**. Al entrenar 100 árboles distintos y promediar sus resultados, reduce la varianza y mejora significativamente la precisión general. Generalmente muestra el **R² más alto y el RMSE más bajo en datos de prueba**.
    """)