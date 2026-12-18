import os
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from sklearn.metrics.pairwise import cosine_similarity

# ==============================================================================
# 1. TEXTOS PERSONALIZABLES
# ==============================================================================
TITULO_APP = "Buscador Visual de Moda y Accesorios"
SUBTITULO_APP = "Encuentra artículos similares en segundos usando Inteligencia Artificial"
DESCRIPCION_INICIO = """
👋 **¡Bienvenido!** Sube la fotografía de una prenda, calzado o accesorio en el panel de la izquierda 
(o prueba con un artículo al azar) y nuestro motor basado en **ResNet-50** encontrará las opciones más parecidas en el catálogo.
"""
AUTOR_PROYECTO = "Desarrollado por Ulises Pérez · Visión por Computadora"

# ==============================================================================
# 2. CONFIGURACIÓN DE PÁGINA Y ESTILOS VISUALES (CSS)
# ==============================================================================
st.set_page_config(
    page_title=TITULO_APP,
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .product-card {
        background-color: #ffffff;
        border: 1px solid #e6e9ef;
        border-radius: 12px;
        padding: 12px;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.04);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        height: 100%;
    }
    .product-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 6px 14px rgba(0, 0, 0, 0.08);
    }
    .product-title {
        font-size: 0.92rem;
        font-weight: 600;
        color: #1f2937;
        margin-top: 8px;
        margin-bottom: 4px;
        line-height: 1.3;
    }
    .product-meta {
        font-size: 0.78rem;
        color: #6b7280;
        margin-bottom: 8px;
    }
    .match-badge {
        display: inline-block;
        background-color: #ecfdf5;
        color: #065f46;
        font-weight: 700;
        font-size: 0.8rem;
        padding: 3px 10px;
        border-radius: 20px;
        border: 1px solid #a7f3d0;
    }
    .query-box {
        background-color: #f8fafc;
        border: 2px dashed #cbd5e1;
        border-radius: 14px;
        padding: 16px;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# 3. CARGA DEL MODELO Y CATÁLOGO EN CACHÉ
# ==============================================================================
DEVICE = torch.device(
    "cuda" if torch.cuda.is_available()
    else ("mps" if torch.backends.mps.is_available() else "cpu")
)

PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@st.cache_resource
def cargar_recursos():
    modelo = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    modelo.fc = nn.Identity()
    modelo.to(DEVICE).eval()

    embeddings = np.load("catalogo_embeddings.npy")
    df = pd.read_csv("catalogo_indexado.csv")
    return modelo, df, embeddings

if not (os.path.exists("catalogo_embeddings.npy") and os.path.exists("catalogo_indexado.csv")):
    st.error("⚠️ No se encontraron `catalogo_embeddings.npy` ni `catalogo_indexado.csv` en esta carpeta.")
    st.stop()

modelo, catalogo_df, catalogo_embeddings = cargar_recursos()

# ==============================================================================
# 4. ENCABEZADO Y PANEL LATERAL
# ==============================================================================
st.title(f"✨ {TITULO_APP}")
st.caption(f"{SUBTITULO_APP} · {AUTOR_PROYECTO}")
st.divider()

with st.sidebar:
    st.header("🔍 ¿Qué deseas buscar?")
    
    metodo = st.radio(
        "Elige cómo ingresar tu imagen:",
        ["📤 Subir una fotografía", "🎲 Probar con ejemplo al azar"],
        label_visibility="collapsed"
    )

    imagen_consulta = None
    nombre_origen = None
    ruta_origen = None

    if metodo == "📤 Subir una fotografía":
        archivo = st.file_uploader(
            "Arrastra o selecciona una imagen",
            type=["jpg", "jpeg", "png"],
            help="Formatos soportados: JPG, JPEG y PNG"
        )
        if archivo:
            imagen_consulta = Image.open(archivo).convert("RGB")
            nombre_origen = archivo.name
    else:
        if st.button("🔄 Elegir otro producto al azar", use_container_width=True) or "muestra_idx" not in st.session_state:
            st.session_state["muestra_idx"] = int(np.random.randint(0, len(catalogo_df)))
        
        fila_azar = catalogo_df.iloc[st.session_state["muestra_idx"]]
        ruta_origen = fila_azar["image_path"]
        nombre_origen = fila_azar.get("display name", "Producto de muestra")
        if os.path.exists(ruta_origen):
            imagen_consulta = Image.open(ruta_origen).convert("RGB")

    st.divider()
    st.subheader("⚙️ Ajustes de búsqueda")
    top_k = st.slider("Cantidad de resultados", min_value=3, max_value=8, value=5)

    # Filtro por columna 'category' de tu nuevo dataset
    filtro_categoria = "Todas"
    if "category" in catalogo_df.columns:
        categorias = ["Todas"] + sorted(catalogo_df["category"].dropna().unique().tolist())
        filtro_categoria = st.selectbox("Filtrar por categoría:", categorias)

    st.divider()
    st.info(f"📦 Catálogo activo: **{len(catalogo_df):,}** productos indexados.")

# ==============================================================================
# 5. ÁREA PRINCIPAL: CONSULTA Y RESULTADOS
# ==============================================================================
if imagen_consulta is None:
    st.markdown(DESCRIPCION_INICIO)
else:
    col_consulta, col_resultados = st.columns([1, 3.2], gap="large")

    # --- Columna Izquierda: Imagen buscada ---
    with col_consulta:
        st.subheader("Tu imagen")
        st.markdown('<div class="query-box">', unsafe_allow_html=True)
        st.image(imagen_consulta, use_container_width=True)
        if nombre_origen:
            st.markdown(f"**{nombre_origen}**")
        st.markdown('</div>', unsafe_allow_html=True)

    # --- Columna Derecha: Resultados similares ---
    with col_resultados:
        st.subheader(f"🎯 Top {top_k} productos más parecidos")

        tensor = PREPROCESS(imagen_consulta).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            vec = modelo(tensor).cpu().numpy().flatten()
        norma = np.linalg.norm(vec)
        vec = vec / norma if norma > 0 else vec

        sims = cosine_similarity(vec.reshape(1, -1), catalogo_embeddings).flatten()

        resultados = catalogo_df.copy()
        resultados["similitud"] = sims

        if ruta_origen:
            resultados = resultados[resultados["image_path"] != ruta_origen]
        if filtro_categoria != "Todas" and "category" in resultados.columns:
            resultados = resultados[resultados["category"] == filtro_categoria]

        top_resultados = resultados.sort_values(by="similitud", ascending=False).head(top_k)

        if top_resultados.empty:
            st.warning("No se encontraron coincidencias con esa categoría. Prueba seleccionando 'Todas'.")
        else:
            cols = st.columns(top_k)
            for idx, (_, fila) in enumerate(top_resultados.iterrows()):
                with cols[idx]:
                    st.markdown('<div class="product-card">', unsafe_allow_html=True)
                    
                    if os.path.exists(fila["image_path"]):
                        st.image(fila["image_path"], use_container_width=True)
                    else:
                        st.warning("Imagen no encontrada")
                    
                    nombre_prod = fila.get("display name", "Artículo sin nombre")
                    categoria = fila.get("category", "General")
                    descripcion = fila.get("description", "")
                    porcentaje = fila["similitud"] * 100

                    st.markdown(f'<div class="product-title">{nombre_prod}</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="product-meta">Categoría: {categoria}</div>', unsafe_allow_html=True)
                    st.markdown(f'<span class="match-badge">{porcentaje:.1f}% coincidencia</span>', unsafe_allow_html=True)
                    
                    if pd.notna(descripcion) and str(descripcion).strip():
                        with st.expander("Ver descripción"):
                            st.caption(str(descripcion))
                    
                    st.markdown('</div>', unsafe_allow_html=True)
