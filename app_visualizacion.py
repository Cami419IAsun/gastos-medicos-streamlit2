"""
App de visualización: Dashboard de gastos médicos.
Curso de Ciencia de Datos - Ingeniería Industrial.
"""
import streamlit as st
import pandas as pd
import plotly.express as px

# ---------- Configuración general ----------
st.set_page_config(
    page_title="Gastos médicos",
    page_icon="🏥",
    layout="wide"
)

# ---------- Carga de datos con caché ----------
@st.cache_data
def cargar_datos(ruta: str) -> pd.DataFrame:
    """Carga el CSV una sola vez por sesión."""
    return pd.read_csv(ruta)

df = cargar_datos("data/gastos_medicos.csv")

# ---------- Encabezado ----------
st.title("🏥 Dashboard de gastos médicos")
st.caption("Análisis exploratorio sobre 1338 pacientes asegurados.")

# ---------- Sidebar: filtros ----------
with st.sidebar:
    st.header("🎛️ Filtros")

    sexo_sel = st.multiselect(
        "Sexo", df["sexo"].unique(),
        default=list(df["sexo"].unique())
    )
    fumador_sel = st.multiselect(
        "¿Es fumador?", df["fumador"].unique(),
        default=list(df["fumador"].unique())
    )
    region_sel = st.multiselect(
        "Región", df["region"].unique(),
        default=list(df["region"].unique())
    )
    edad_min, edad_max = st.slider(
        "Rango de edad",
        int(df["edad"].min()), int(df["edad"].max()),
        (int(df["edad"].min()), int(df["edad"].max()))
    )
    hijos_sel = st.slider(
        "Número de hijos (mín)",
        int(df["hijos"].min()), int(df["hijos"].max()),
        int(df["hijos"].min())
    )

# ---------- Aplicar filtros ----------
mask = (
    df["sexo"].isin(sexo_sel) &
    df["fumador"].isin(fumador_sel) &
    df["region"].isin(region_sel) &
    df["edad"].between(edad_min, edad_max) &
    (df["hijos"] >= hijos_sel)
)
dff = df[mask]

# Validación: si el filtro deja datos vacíos
if len(dff) == 0:
    st.warning("⚠️ No hay registros con esos filtros. Ajusta los criterios.")
    st.stop()

# ---------- Cálculos base ----------
pct_fumadores = (dff['fumador'] == 'si').mean() * 100
n_registros = len(dff)

# ---------- KPIs (Expandido a 5 columnas) ----------
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Pacientes filtrados", f"{n_registros:,}")
c2.metric("Gasto promedio", f"${dff['gastos'].mean():,.0f}")
c3.metric("Gasto mediano", f"${dff['gastos'].median():,.0f}")
c4.metric("% fumadores", f"{pct_fumadores:.1f}%")
c5.metric("Edad promedio", f"{dff['edad'].mean():.1f} años")

# ---------- Mensaje contextual condicional ----------
if pct_fumadores > 30.0:
    st.info("ℹ️ **Nota de análisis:** Esta población tiene una proporción alta de fumadores.")

st.divider()

# ---------- Visualizaciones en tabs ----------
tab1, tab2, tab3 = st.tabs([
    "📊 Distribuciones",
    "🔗 Relaciones",
    "📋 Datos"
])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        # Histograma personalizado 
        fig = px.histogram(
            dff, x="gastos", nbins=40,
            title=f"Distribución de gastos médicos (n={n_registros})",
            color_discrete_sequence=["#10E067"]
        )
        st.plotly_chart(fig, use_container_width=True)
        
    with col2:
        fig = px.box(
            dff, x="fumador", y="gastos", color="fumador",
            title=f"Gastos según hábito de fumar (n={n_registros})",
            color_discrete_map={"si": "#ea0c0c", "no": "#0fbfc5"}
        )
        st.plotly_chart(fig, use_container_width=True)

    # Distribución secundaria por regiones 
    df_region = dff["region"].value_counts().reset_index()
    df_region.columns = ["region", "pacientes"]
    
    col_bar1, col_bar2 = st.columns(2)
    with col_bar1:
        fig_bar_region = px.bar(
            df_region, x="region", y="pacientes", color="region",
            title=f"Número de pacientes por región (n={n_registros})",
            color_discrete_sequence=px.colors.qualitative.Safe
        )
        st.plotly_chart(fig_bar_region, use_container_width=True)
        
    with col_bar2:
        fig_region = px.box(
            dff, x="region", y="gastos", color="region",
            title=f"Dispersión de gastos por región (n={n_registros})"
        )
        st.plotly_chart(fig_region, use_container_width=True)

with tab2:
    fig = px.scatter(
        dff, x="edad", y="gastos", color="fumador",
        size="imc", hover_data=["sexo", "region", "hijos"],
        title=f"Edad vs. gastos (tamaño del punto = IMC) (n={n_registros})",
        color_discrete_map={"si": "#ea580c", "no": "#1e3a8a"}
    )
    st.plotly_chart(fig, use_container_width=True)

    # Gráfico de violín comparativo por sexo y hábito de fumar
    fig_violin = px.violin(
        dff, x="sexo", y="gastos", color="fumador",
        box=True, points="all",
        title=f"Comparativa de gastos por sexo y tabaquismo (n={n_registros})",
        color_discrete_map={"si": "#ea580c", "no": "#1e3a8a"}
    )
    st.plotly_chart(fig_violin, use_container_width=True)

    fig_imc = px.scatter(
        dff, x="imc", y="gastos", color="fumador",
        title=f"IMC vs. gastos (n={n_registros})",
        color_discrete_map={"si": "#ea580c", "no": "#1e3a8a"},
        trendline="ols"
    )
    st.plotly_chart(fig_imc, use_container_width=True)

with tab3:
    st.dataframe(dff, use_container_width=True, height=400)
    csv = dff.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Descargar datos filtrados (CSV)",
        csv, "gastos_filtrados.csv", "text/csv"
    )