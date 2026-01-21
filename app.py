"""
TIES Research Dashboard
Topological Inference for Embedding Spaces
A visual exploration of character complexity in the Mahabharata

Run with: streamlit run ties_dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import json
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path
import os

# ============================================================================
# PAGE CONFIG & STYLING
# ============================================================================

st.set_page_config(
    page_title="TIES Research Dashboard",
    page_icon="🕉️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for beautiful dark theme with gold accents
st.markdown("""
<style>
    /* Import fonts */
    @import url('https://fonts.googleapis.com/css2?family=Cinzel:wght@400;600;700&family=Cormorant+Garamond:ital,wght@0,400;0,600;1,400&family=JetBrains+Mono:wght@400;500&display=swap');
    
    /* Main theme */
    .stApp {
        background: linear-gradient(135deg, #0a0a0f 0%, #1a1a2e 50%, #16213e 100%);
    }
    
    /* Headers */
    h1, h2, h3 {
        font-family: 'Cinzel', serif !important;
        color: #d4af37 !important;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.5);
    }
    
    h1 {
        background: linear-gradient(90deg, #d4af37, #f4e4bc, #d4af37);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        font-size: 2.5rem !important;
    }
    
    /* Body text */
    p, li, .stMarkdown {
        font-family: 'Cormorant Garamond', serif !important;
        font-size: 1.1rem;
        color: #e8e8e8;
    }
    
    /* Code and metrics */
    code, .stMetric {
        font-family: 'JetBrains Mono', monospace !important;
    }
    
    /* Metric styling */
    [data-testid="stMetricValue"] {
        font-size: 2rem !important;
        color: #d4af37 !important;
        font-family: 'JetBrains Mono', monospace !important;
    }
    
    [data-testid="stMetricLabel"] {
        font-family: 'Cinzel', serif !important;
        color: #a0a0a0 !important;
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0f1a 0%, #1a1a2e 100%);
        border-right: 1px solid #d4af3755;
    }
    
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
        color: #d4af37 !important;
    }
    
    /* Cards/Containers */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #0a0a0f;
        border-radius: 10px;
        padding: 5px;
    }
    
    .stTabs [data-baseweb="tab"] {
        font-family: 'Cinzel', serif !important;
        color: #a0a0a0;
        border-radius: 8px;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: #d4af3722 !important;
        color: #d4af37 !important;
    }
    
    /* Selectbox */
    .stSelectbox > div > div {
        background-color: #1a1a2e;
        border: 1px solid #d4af3755;
        color: #e8e8e8;
    }
    
    /* Dataframe */
    .stDataFrame {
        border: 1px solid #d4af3733;
        border-radius: 10px;
    }
    
    /* Custom card class */
    .custom-card {
        background: linear-gradient(145deg, #1a1a2e, #0f0f1a);
        border: 1px solid #d4af3733;
        border-radius: 15px;
        padding: 20px;
        margin: 10px 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.3);
    }
    
    /* Hero section */
    .hero-title {
        font-family: 'Cinzel', serif;
        font-size: 3rem;
        text-align: center;
        background: linear-gradient(90deg, #d4af37, #f4e4bc, #d4af37);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    
    .hero-subtitle {
        font-family: 'Cormorant Garamond', serif;
        font-size: 1.3rem;
        text-align: center;
        color: #a0a0a0;
        font-style: italic;
    }
    
    /* Character badges */
    .character-badge {
        display: inline-block;
        padding: 5px 15px;
        border-radius: 20px;
        font-family: 'Cinzel', serif;
        font-weight: 600;
        margin: 5px;
    }
    
    .karna { background: linear-gradient(135deg, #8B0000, #DC143C); color: white; }
    .krishna { background: linear-gradient(135deg, #1a237e, #3f51b5); color: white; }
    .arjuna { background: linear-gradient(135deg, #1b5e20, #4caf50); color: white; }
    .yudhishthira { background: linear-gradient(135deg, #e65100, #ff9800); color: white; }
    .abhimanyu { background: linear-gradient(135deg, #4a148c, #9c27b0); color: white; }
    
    /* Divider */
    .golden-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, #d4af37, transparent);
        margin: 30px 0;
    }
    
    /* Quote styling */
    .sanskrit-quote {
        font-family: 'Cormorant Garamond', serif;
        font-style: italic;
        font-size: 1.2rem;
        color: #d4af37;
        text-align: center;
        padding: 20px;
        border-left: 3px solid #d4af37;
        background: #d4af3711;
        margin: 20px 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# DATA LOADING
# ============================================================================

@st.cache_data
def load_character_data(results_path: str = None):
    """Load all character data from results folder"""
    # Get the directory where this script is located
    if results_path is None:
        # Use absolute path to ensure it works regardless of working directory
        script_dir = Path(os.path.dirname(os.path.abspath(__file__)))
        results_path = script_dir / "results_all"
    else:
        results_path = Path(results_path)
    
    # Debug: uncomment to see path in Streamlit
    # st.write(f"Loading from: {results_path}")
    
    characters = ["Karna", "Krishna", "Arjuna", "Yudhishthira", "Abhimanyu"]
    data = {}
    
    for char in characters:
        char_path = results_path / f"{char}_results"
        if char_path.exists():
            # Load summary
            summary_path = char_path / "summary.json"
            if summary_path.exists():
                with open(summary_path) as f:
                    data[char] = {"summary": json.load(f)}
            
            # Load report CSV
            report_path = char_path / "report.csv"
            if report_path.exists():
                data[char]["report"] = pd.read_csv(str(report_path))
            
            # Load layer-specific data
            data[char]["layers"] = {}
            for layer in range(1, 13):
                layer_path = char_path / f"layer_{layer}"
                if layer_path.exists():
                    features_path = layer_path / "features.json"
                    if features_path.exists():
                        with open(features_path) as f:
                            data[char]["layers"][layer] = json.load(f)
    
    return data

# ============================================================================
# VISUALIZATION FUNCTIONS
# ============================================================================

def create_betti_comparison_chart(data: dict, dimension: str = "dim_1"):
    """Create animated Betti number comparison across characters and layers"""
    
    characters = list(data.keys())
    layers = list(range(1, 13))
    
    # Prepare data
    plot_data = []
    for char in characters:
        if char in data and "summary" in data[char] and "metrics_by_layer" in data[char]["summary"]:
            for layer in layers:
                layer_str = str(layer)
                if layer_str in data[char]["summary"]["metrics_by_layer"]:
                    metrics = data[char]["summary"]["metrics_by_layer"][layer_str]
                    if "total_features" in metrics and dimension in metrics["total_features"]:
                        plot_data.append({
                            "Character": char,
                            "Layer": layer,
                            "Betti Number": metrics["total_features"][dimension]
                        })
    
    # Debug: show data count
    if not plot_data:
        st.warning(f"⚠️ No data for {dimension}! Characters: {characters}")
        return go.Figure()  # Return empty figure
    
    df = pd.DataFrame(plot_data)
    
    
    # Color mapping
    color_map = {
        "Karna": "#DC143C",
        "Krishna": "#3f51b5",
        "Arjuna": "#4caf50",
        "Yudhishthira": "#ff9800",
        "Abhimanyu": "#9c27b0"
    }
    
    # Use go.Figure instead of px.line for more control
    fig = go.Figure()
    
    for char in df['Character'].unique():
        char_df = df[df['Character'] == char].sort_values('Layer')
        fig.add_trace(go.Scatter(
            x=char_df['Layer'].tolist(),
            y=char_df['Betti Number'].tolist(),
            mode='lines+markers',
            name=char,
            line=dict(color=color_map.get(char, "#d4af37"), width=3),
            marker=dict(size=10)
        ))
    
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(26,26,46,0.8)",
        font=dict(family="Cormorant Garamond, serif", size=14, color="#e8e8e8"),
        title=dict(
            text=f"β{dimension[-1]} (Betti-{dimension[-1]}) Across BERT Layers",
            font=dict(family="Cinzel, serif", size=20, color="#d4af37")
        ),
        legend=dict(
            bgcolor="rgba(26,26,46,0.9)",
            bordercolor="#d4af37",
            borderwidth=1
        ),
        xaxis=dict(
            title="BERT Layer",
            gridcolor="rgba(212, 175, 55, 0.13)",
            tickvals=list(range(1, 13))
        ),
        yaxis=dict(
            title=f"β{dimension[-1]} Features",
            gridcolor="rgba(212, 175, 55, 0.13)"
        ),
        hovermode="x unified"
    )
    
    fig.update_traces(
        line=dict(width=3),
        marker=dict(size=10, line=dict(width=2, color="#0a0a0f"))
    )
    
    return fig


def create_character_radar(data: dict, character: str, layer: int = 12):
    """Create radar chart for a character's topological profile"""
    
    if character not in data or "layers" not in data[character]:
        return None
    
    if layer not in data[character]["layers"]:
        return None
    
    layer_data = data[character]["layers"][layer]
    
    categories = ["H₀ Features", "H₁ Features", "H₂ Features", 
                  "H₀ Persistence", "H₁ Persistence", "H₂ Persistence"]
    
    # Normalize values for radar
    h0_feat = layer_data.get("dim_0", {}).get("total_features", 0) / 1000
    h1_feat = layer_data.get("dim_1", {}).get("total_features", 0) / 1000
    h2_feat = layer_data.get("dim_2", {}).get("total_features", 0) / 1000
    h0_pers = layer_data.get("dim_0", {}).get("total_persistence", 0) / 2000
    h1_pers = layer_data.get("dim_1", {}).get("total_persistence", 0) / 100
    h2_pers = layer_data.get("dim_2", {}).get("total_persistence", 0) / 30
    
    values = [h0_feat, h1_feat, h2_feat, h0_pers, h1_pers, h2_pers]
    
    color_map = {
        "Karna": ("#DC143C", "rgba(220, 20, 60, 0.27)"),
        "Krishna": ("#3f51b5", "rgba(63, 81, 181, 0.27)"),
        "Arjuna": ("#4caf50", "rgba(76, 175, 80, 0.27)"),
        "Yudhishthira": ("#ff9800", "rgba(255, 152, 0, 0.27)"),
        "Abhimanyu": ("#9c27b0", "rgba(156, 39, 176, 0.27)")
    }
    
    line_color, fill_color = color_map.get(character, ("#d4af37", "rgba(212, 175, 55, 0.27)"))
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatterpolar(
        r=values + [values[0]],
        theta=categories + [categories[0]],
        fill='toself',
        fillcolor=fill_color,
        line=dict(color=line_color, width=3),
        name=character
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 1],
                gridcolor="rgba(212, 175, 55, 0.27)",
                linecolor="#d4af37"
            ),
            angularaxis=dict(
                gridcolor="rgba(212, 175, 55, 0.27)",
                linecolor="#d4af37"
            ),
            bgcolor="rgba(26,26,46,0.8)"
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Cormorant Garamond, serif", color="#e8e8e8"),
        title=dict(
            text=f"{character}'s Topological Profile (Layer {layer})",
            font=dict(family="Cinzel, serif", size=18, color="#d4af37")
        ),
        showlegend=False
    )
    
    return fig


def create_heatmap(data: dict, metric: str = "total_features", dimension: str = "dim_1"):
    """Create heatmap of metric across characters and layers"""
    
    characters = list(data.keys())
    layers = list(range(1, 13))
    
    matrix = []
    for char in characters:
        row = []
        for layer in layers:
            layer_str = str(layer)
            if (char in data and 
                "summary" in data[char] and 
                "metrics_by_layer" in data[char]["summary"] and
                layer_str in data[char]["summary"]["metrics_by_layer"]):
                val = data[char]["summary"]["metrics_by_layer"][layer_str].get(metric, {}).get(dimension, 0)
                row.append(val)
            else:
                row.append(0)
        matrix.append(row)
    
    fig = go.Figure(data=go.Heatmap(
        z=matrix,
        x=[f"L{l}" for l in layers],
        y=characters,
        colorscale=[
            [0, "#0a0a0f"],
            [0.25, "#1a1a2e"],
            [0.5, "#8B4513"],
            [0.75, "#d4af37"],
            [1, "#f4e4bc"]
        ],
        hovertemplate="Character: %{y}<br>Layer: %{x}<br>Value: %{z}<extra></extra>"
    ))
    
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(26,26,46,0.8)",
        font=dict(family="Cormorant Garamond, serif", color="#e8e8e8"),
        title=dict(
            text=f"{metric.replace('_', ' ').title()} - β{dimension[-1]}",
            font=dict(family="Cinzel, serif", size=18, color="#d4af37")
        ),
        xaxis_title="BERT Layer",
        yaxis_title="Character"
    )
    
    return fig


def create_layer_progression_chart(data: dict, character: str):
    """Create stacked area chart showing H0, H1, H2 progression"""
    
    if character not in data or "report" not in data[character]:
        return None
    
    df = data[character]["report"]
    
    # Pivot data
    layers = sorted(df['layer'].unique())
    
    h0_vals = df[df['dimension'] == 'dim_0'].set_index('layer')['total_features'].reindex(layers).values
    h1_vals = df[df['dimension'] == 'dim_1'].set_index('layer')['total_features'].reindex(layers).values
    h2_vals = df[df['dimension'] == 'dim_2'].set_index('layer')['total_features'].reindex(layers).values
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=layers, y=h0_vals,
        mode='lines',
        name='H₀ (Components)',
        fill='tozeroy',
        line=dict(color='#d4af37', width=2),
        fillcolor='rgba(212, 175, 55, 0.3)'
    ))
    
    fig.add_trace(go.Scatter(
        x=layers, y=h1_vals,
        mode='lines',
        name='H₁ (Loops)',
        fill='tozeroy',
        line=dict(color='#DC143C', width=2),
        fillcolor='rgba(220, 20, 60, 0.3)'
    ))
    
    fig.add_trace(go.Scatter(
        x=layers, y=h2_vals,
        mode='lines',
        name='H₂ (Voids)',
        fill='tozeroy',
        line=dict(color='#3f51b5', width=2),
        fillcolor='rgba(63, 81, 181, 0.3)'
    ))
    
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(26,26,46,0.8)",
        font=dict(family="Cormorant Garamond, serif", color="#e8e8e8"),
        title=dict(
            text=f"{character}'s Topological Evolution",
            font=dict(family="Cinzel, serif", size=18, color="#d4af37")
        ),
        xaxis=dict(title="BERT Layer", gridcolor="rgba(212, 175, 55, 0.13)", tickvals=list(range(1, 13))),
        yaxis=dict(title="Feature Count", gridcolor="rgba(212, 175, 55, 0.13)"),
        legend=dict(bgcolor="rgba(26,26,46,0.9)", bordercolor="#d4af37", borderwidth=1),
        hovermode="x unified"
    )
    
    return fig


def create_character_comparison_bar(data: dict, layer: int = 12):
    """Create grouped bar chart comparing characters at specific layer"""
    
    characters = list(data.keys())
    
    h1_values = []
    h2_values = []
    
    for char in characters:
        if char in data and "layers" in data[char] and layer in data[char]["layers"]:
            h1_values.append(data[char]["layers"][layer].get("dim_1", {}).get("total_features", 0))
            h2_values.append(data[char]["layers"][layer].get("dim_2", {}).get("total_features", 0))
        else:
            h1_values.append(0)
            h2_values.append(0)
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        name='H₁ (Contradictions)',
        x=characters,
        y=h1_values,
        marker_color='#DC143C',
        marker_line=dict(color='#8B0000', width=2)
    ))
    
    fig.add_trace(go.Bar(
        name='H₂ (Ambiguities)',
        x=characters,
        y=h2_values,
        marker_color='#3f51b5',
        marker_line=dict(color='#1a237e', width=2)
    ))
    
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(26,26,46,0.8)",
        font=dict(family="Cormorant Garamond, serif", color="#e8e8e8"),
        title=dict(
            text=f"Character Complexity Comparison (Layer {layer})",
            font=dict(family="Cinzel, serif", size=18, color="#d4af37")
        ),
        barmode='group',
        xaxis=dict(title="", gridcolor="rgba(212, 175, 55, 0.13)"),
        yaxis=dict(title="Topological Features", gridcolor="rgba(212, 175, 55, 0.13)"),
        legend=dict(bgcolor="rgba(26,26,46,0.9)", bordercolor="#d4af37", borderwidth=1)
    )
    
    return fig


# ============================================================================
# MAIN APP
# ============================================================================

def main():
    # Load data
    data = load_character_data()
    
    
    # ========== SIDEBAR ==========
    with st.sidebar:
        st.markdown("## 🕉️ Navigation")
        
        page = st.radio(
            "Select View",
            ["🏠 Overview", "📊 Character Analysis", "🔬 Layer Explorer", 
             "📈 Statistical Results", "📖 Methodology", "ℹ️ About"],
            label_visibility="collapsed"
        )
        
        st.markdown("---")
        
        st.markdown("### 🎭 Characters")
        st.markdown("""
        <span class="character-badge karna">Karna</span>
        <span class="character-badge krishna">Krishna</span>
        <span class="character-badge arjuna">Arjuna</span>
        <span class="character-badge yudhishthira">Yudhishthira</span>
        <span class="character-badge abhimanyu">Abhimanyu</span>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        st.markdown("### 📚 Quick Stats")
        if data:
            st.metric("Characters Analyzed", len(data))
            st.metric("BERT Layers", 12)
            st.metric("Embedding Dimensions", 768)
    
    # ========== MAIN CONTENT ==========
    
    if page == "🏠 Overview":
        render_overview(data)
    elif page == "📊 Character Analysis":
        render_character_analysis(data)
    elif page == "🔬 Layer Explorer":
        render_layer_explorer(data)
    elif page == "📈 Statistical Results":
        render_statistical_results(data)
    elif page == "📖 Methodology":
        render_methodology()
    elif page == "ℹ️ About":
        render_about()


def render_overview(data):
    """Render the overview/home page"""
    
    # Hero Section
    st.markdown("""
    <div style="text-align: center; padding: 40px 0;">
        <p class="hero-title">TIES</p>
        <p class="hero-subtitle">Topological Inference for Embedding Spaces</p>
        <p style="color: #808080; font-size: 1rem;">Unveiling Character Complexity in the Mahabharata through BERT Topology</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="golden-divider"></div>', unsafe_allow_html=True)
    
    # Key Findings
    st.markdown("## ✨ Key Findings")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric(
            "ANOVA F-statistic",
            "4.457",
            "p = 0.0034"
        )
    
    with col2:
        st.metric(
            "H₁ Correlation",
            "r = 0.813",
            "p = 0.0013"
        )
    
    with col3:
        st.metric(
            "H₂ Correlation", 
            "r = 0.820",
            "p = 0.0011"
        )
    
    with col4:
        st.metric(
            "Robustness Score",
            "90.1/100",
            "Highly Stable"
        )
    
    st.markdown('<div class="golden-divider"></div>', unsafe_allow_html=True)
    
    # Main visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### β₁: Contradictory Traits (Loops)")
        fig = create_betti_comparison_chart(data, "dim_1")
        st.plotly_chart(fig, use_container_width=True, key="overview_h1")
    
    with col2:
        st.markdown("### β₂: Ambiguity Spaces (Voids)")
        fig = create_betti_comparison_chart(data, "dim_2")
        st.plotly_chart(fig, use_container_width=True, key="overview_h2")
    
    # Character comparison
    st.markdown("### 🎭 Character Complexity at Final Layer")
    fig = create_character_comparison_bar(data, layer=12)
    st.plotly_chart(fig, use_container_width=True)
    
    # Quote
    st.markdown("""
    <div class="sanskrit-quote">
        "कर्णो वैकर्तनो वीरः श्रेयान् भीष्मात् परन्तप"<br>
        <span style="font-size: 0.9rem; color: #a0a0a0;">
        "Karna, son of the Sun, the hero, surpasses even Bhishma, O scorcher of foes"
        </span>
    </div>
    """, unsafe_allow_html=True)


def render_character_analysis(data):
    """Render character-specific analysis page"""
    
    st.markdown("## 🎭 Character Analysis")
    
    col1, col2 = st.columns([1, 3])
    
    with col1:
        selected_char = st.selectbox(
            "Select Character",
            list(data.keys()),
            index=0
        )
        
        selected_layer = st.slider(
            "Select Layer",
            min_value=1,
            max_value=12,
            value=12
        )
    
    with col2:
        if selected_char in data and "layers" in data[selected_char]:
            layer_data = data[selected_char]["layers"].get(selected_layer, {})
            
            st.markdown(f"### {selected_char} - Layer {selected_layer}")
            
            col_a, col_b, col_c = st.columns(3)
            
            with col_a:
                h0 = layer_data.get("dim_0", {}).get("total_features", 0)
                st.metric("H₀ (Components)", h0)
            
            with col_b:
                h1 = layer_data.get("dim_1", {}).get("total_features", 0)
                st.metric("H₁ (Loops)", h1)
            
            with col_c:
                h2 = layer_data.get("dim_2", {}).get("total_features", 0)
                st.metric("H₂ (Voids)", h2)
    
    st.markdown('<div class="golden-divider"></div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Topological Profile")
        fig = create_character_radar(data, selected_char, selected_layer)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        st.markdown("### Layer Evolution")
        fig = create_layer_progression_chart(data, selected_char)
        if fig:
            st.plotly_chart(fig, use_container_width=True)
    
    # Character interpretation
    interpretations = {
        "Karna": """
        **Karna: The Tragic Hero** 🔴
        
        Karna shows the highest topological complexity (H₁=819, H₂=578 at Layer 12), 
        reflecting his profound moral contradictions:
        - Unwavering loyalty to Duryodhana despite knowing his cause is unjust
        - Extraordinary generosity (gives away his divine armor)
        - Fighting against his own brothers unknowingly
        - The tension between dharma (duty) and loyalty
        """,
        "Krishna": """
        **Krishna: The Divine Strategist** 🔵
        
        Krishna exhibits high complexity (H₁=705, H₂=364), embodying divine paradox:
        - Preaches non-attachment while orchestrating war
        - Both compassionate guide and ruthless strategist
        - Transcends moral binaries while teaching dharma
        - Simultaneously human and divine
        """,
        "Arjuna": """
        **Arjuna: The Conflicted Warrior** 🟢
        
        Arjuna shows significant complexity (H₁=660, H₂=304), reflecting:
        - The famous crisis of conscience (Arjuna Vishada)
        - Torn between warrior duty and compassion for kin
        - Transformation through Gita's teachings
        - Balance of doubt and determined action
        """,
        "Yudhishthira": """
        **Yudhishthira: The Righteous King** 🟠
        
        Yudhishthira has moderate complexity (H₁=585, H₂=255):
        - Generally clearer moral compass
        - His one lie ("Ashwatthama is dead") creates notable topology
        - Struggle between personal desires and kingly duty
        - More consistent ethical framework
        """,
        "Abhimanyu": """
        **Abhimanyu: The Young Hero** 🟣
        
        Abhimanyu shows lowest complexity (H₁=529, H₂=230):
        - Youngest, least developed character arc
        - Clear heroic purpose without moral ambiguity
        - Tragic but straightforward narrative
        - Limited screen time for contradiction development
        """
    }
    
    st.markdown("### 📜 Character Interpretation")
    st.markdown(interpretations.get(selected_char, "No interpretation available."))


def render_layer_explorer(data):
    """Render the layer exploration page"""
    
    st.markdown("## 🔬 Layer Explorer")
    
    st.markdown("""
    Explore how topological complexity evolves across BERT's 12 layers.
    Lower layers capture surface features; higher layers encode semantic complexity.
    """)
    
    tab1, tab2, tab3 = st.tabs(["🗺️ Heatmaps", "📊 Comparisons", "📈 Trends"])
    
    with tab1:
        metric = st.selectbox(
            "Select Metric",
            ["total_features", "mean_lifetime", "total_persistence"],
            format_func=lambda x: x.replace("_", " ").title()
        )
        
        dim = st.radio("Dimension", ["dim_0", "dim_1", "dim_2"], 
                       format_func=lambda x: f"H{x[-1]}", horizontal=True)
        
        fig = create_heatmap(data, metric, dim)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab2:
        layer_select = st.select_slider(
            "Select Layer for Comparison",
            options=list(range(1, 13)),
            value=12
        )
        
        fig = create_character_comparison_bar(data, layer_select)
        st.plotly_chart(fig, use_container_width=True)
    
    with tab3:
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("### H₁ Progression (All Characters)")
            fig1 = create_betti_comparison_chart(data, "dim_1")
            st.plotly_chart(fig1, use_container_width=True, key="trends_h1")
        
        with col2:
            st.markdown("### H₂ Progression (All Characters)")
            fig2 = create_betti_comparison_chart(data, "dim_2")
            st.plotly_chart(fig2, use_container_width=True, key="trends_h2")


def render_statistical_results(data):
    """Render statistical analysis results"""
    
    st.markdown("## 📈 Statistical Results")
    
    st.markdown("""
    Our findings are backed by rigorous statistical analysis, demonstrating that
    the observed topological differences are statistically significant and robust.
    """)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### ANOVA Results")
        st.markdown("""
        <div class="custom-card">
            <h4 style="color: #d4af37;">One-Way ANOVA</h4>
            <p><strong>H₀:</strong> All characters have identical topological features</p>
            <p><strong>H₁:</strong> At least one character differs</p>
            <hr style="border-color: #d4af3744;">
            <p><strong>F-statistic:</strong> 4.457</p>
            <p><strong>p-value:</strong> 0.0034 ***</p>
            <p><strong>Effect size (η²):</strong> 0.24 (large)</p>
            <hr style="border-color: #d4af3744;">
            <p style="color: #4caf50;">✓ Reject H₀ - Characters have significantly different topological signatures</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown("### Correlation Analysis")
        st.markdown("""
        <div class="custom-card">
            <h4 style="color: #d4af37;">Layer-Depth Correlation (Karna)</h4>
            <p>Testing: Does complexity increase with layer depth?</p>
            <hr style="border-color: #d4af3744;">
            <p><strong>H₁ vs Layer:</strong> r = 0.813, p = 0.0013 ***</p>
            <p><strong>H₂ vs Layer:</strong> r = 0.820, p = 0.0011 ***</p>
            <p><strong>Interpretation:</strong> Strong positive correlations</p>
            <hr style="border-color: #d4af3744;">
            <p style="color: #4caf50;">✓ Complexity systematically increases with BERT layer depth</p>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown('<div class="golden-divider"></div>', unsafe_allow_html=True)
    
    st.markdown("### 🛡️ Robustness Analysis")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Robustness Score", "90.1 / 100")
    
    with col2:
        st.metric("Mean Relative Difference", "9.9%")
    
    with col3:
        st.metric("Character Rankings Preserved", "95.6%")
    
    st.markdown("""
    We verified robustness by:
    1. Balancing all character samples to 300 instances
    2. Re-running the complete TIES pipeline
    3. Comparing results between full and balanced datasets
    
    **Conclusion:** Results are stable and not artifacts of sample size differences.
    """)
    
    # Data table
    st.markdown("### 📋 Complete Results Table")
    
    if data:
        all_data = []
        for char in data:
            if "report" in data[char]:
                df = data[char]["report"].copy()
                df["character"] = char
                all_data.append(df)
        
        if all_data:
            combined_df = pd.concat(all_data, ignore_index=True)
            combined_df = combined_df[["character", "layer", "dimension", 
                                       "total_features", "mean_lifetime", "total_persistence"]]
            st.dataframe(combined_df, use_container_width=True, height=400)


def render_methodology():
    """Render methodology explanation"""
    
    st.markdown("## 📖 Methodology")
    
    st.markdown("""
    <div class="sanskrit-quote">
        TIES: A novel approach combining NLP and Topological Data Analysis
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### The TIES Pipeline")
    
    # Pipeline visualization using columns
    cols = st.columns(5)
    
    steps = [
        ("1️⃣", "Data Collection", "Extract character sentences from Mahabharata"),
        ("2️⃣", "BERT Encoding", "Generate 768-dim embeddings for all 12 layers"),
        ("3️⃣", "Dimensional Transposition", "Transpose: dimensions become points"),
        ("4️⃣", "PCA Reduction", "Reduce to 50 dimensions (95%+ variance)"),
        ("5️⃣", "Persistent Homology", "Compute H₀, H₁, H₂ via Vietoris-Rips")
    ]
    
    for col, (emoji, title, desc) in zip(cols, steps):
        with col:
            st.markdown(f"""
            <div style="text-align: center; padding: 15px; background: #1a1a2e; 
                        border-radius: 10px; border: 1px solid #d4af3733;">
                <div style="font-size: 2rem;">{emoji}</div>
                <div style="color: #d4af37; font-family: 'Cinzel', serif; 
                            font-weight: 600; margin: 10px 0;">{title}</div>
                <div style="color: #a0a0a0; font-size: 0.85rem;">{desc}</div>
            </div>
            """, unsafe_allow_html=True)
    
    st.markdown('<div class="golden-divider"></div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🔄 The Key Innovation: Dimensional Transposition")
        st.markdown("""
        **Traditional approach:** Sentences are points in 768-dimensional space
        - Asks: "How do sentences relate?"
        - Loses internal structure of representations
        
        **TIES approach:** Dimensions become points in n-dimensional space
        - Asks: "How do BERT's dimensions relate to each other?"
        - Reveals internal structure of character encoding
        
        ```
        Before: n sentences × 768 dimensions
        After:  768 dimensions × n coordinates (→ 50 via PCA)
        ```
        """)
    
    with col2:
        st.markdown("### 🔮 Topological Interpretation")
        st.markdown("""
        **H₀ (Connected Components):** Clusters of related dimensions
        - Semantic domains (e.g., "moral traits", "warrior attributes")
        
        **H₁ (Loops):** Circular dependencies among dimensions
        - Contradictory traits that can't be resolved
        - e.g., "generous" ↔ "supports evil" creates a loop
        
        **H₂ (Voids):** Empty spaces surrounded by structure
        - Ambiguity spaces in representation
        - Multiple valid interpretations, none dominant
        """)
    
    st.markdown('<div class="golden-divider"></div>', unsafe_allow_html=True)
    
    st.markdown("### 🧮 Mathematical Foundation")
    
    st.latex(r"\beta_k = \dim(H_k) = \dim(\ker(\partial_k)) - \dim(\text{im}(\partial_{k+1}))")
    
    st.markdown("""
    Where:
    - βₖ is the k-th Betti number
    - Hₖ is the k-th homology group  
    - ∂ₖ is the boundary operator
    - ker and im denote kernel and image
    """)


def render_about():
    """Render about page"""
    
    st.markdown("## ℹ️ About This Research")
    
    st.markdown("""
    <div class="custom-card">
        <h3 style="color: #d4af37;">TIES: Topological Inference for Embedding Spaces</h3>
        <p><strong>Accepted at:</strong> ICRCICN 2025 (IEEE)</p>
        <hr style="border-color: #d4af3744;">
        <h4>Authors</h4>
        <ul>
            <li><strong>Apurba Paul</strong> - Institute of Engineering & Management, SUEM</li>
            <li><strong>Anupam Rana</strong> - Institute of Engineering & Management, SUEM</li>
            <li><strong>Ishan Chattopadhaya</strong> - Institute of Engineering & Management, SUEM</li>
            <li><strong>Dipankar Das</strong> - Jadavpur University</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown('<div class="golden-divider"></div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🎯 Research Objectives")
        st.markdown("""
        1. Propose TIES as a novel interpretability method for transformer embeddings
        2. Apply TDA to analyze character complexity in literary texts
        3. Demonstrate systematic progression of complexity across BERT layers
        4. Validate findings through rigorous statistical analysis
        """)
    
    with col2:
        st.markdown("### 🔧 Technical Stack")
        st.markdown("""
        - **Language Model:** BERT-base-uncased
        - **TDA Library:** Ripser (Python)
        - **Dimensionality Reduction:** PCA (scikit-learn)
        - **Statistical Analysis:** SciPy, statsmodels
        - **Visualization:** Plotly, Streamlit
        """)
    
    st.markdown('<div class="golden-divider"></div>', unsafe_allow_html=True)
    
    st.markdown("### 📬 Contact")
    st.markdown("""
    For questions about this research, please contact the authors through their institutional emails.
    
    **Code & Data:** Available upon request for academic purposes.
    """)
    
    st.markdown("""
    <div style="text-align: center; padding: 40px; color: #808080;">
        <p>Built with ❤️ and topology</p>
        <p style="font-family: 'Cinzel', serif; color: #d4af37;">
            "यतो धर्मस्ततो जयः" - Where there is Dharma, there is Victory
        </p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
