"""
Interactive Dashboard for MARL Traffic Control System.
Built with Streamlit, provides real-time visualization of:
- Training progress and metrics
- Network topology with intersection status
- Route planner: select source/destination to see path metrics
- Communication patterns and attention weights
- Performance comparison (with/without communication)

Usage:
    streamlit run dashboard.py
"""

import os
import sys
import json
import glob
import math
from collections import deque

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import streamlit as st

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

# ============================================================
# Page Configuration
# ============================================================
st.set_page_config(
    page_title="MARL Traffic Control Dashboard",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# Custom CSS for Premium Look
# ============================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    /* Dark gradient background */
    .stApp {
        background: linear-gradient(135deg, #0a0e27 0%, #1a1f3a 50%, #0d1117 100%);
        font-family: 'Inter', sans-serif;
    }
    
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f1429 0%, #1a1f3a 100%);
        border-right: 1px solid rgba(99, 102, 241, 0.2);
    }
    
    /* Card styling */
    .metric-card {
        background: linear-gradient(135deg, rgba(99, 102, 241, 0.1), rgba(139, 92, 246, 0.05));
        border: 1px solid rgba(99, 102, 241, 0.2);
        border-radius: 16px;
        padding: 20px;
        margin: 8px 0;
        backdrop-filter: blur(10px);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 32px rgba(99, 102, 241, 0.15);
    }
    
    .metric-value {
        font-size: 2.2em;
        font-weight: 700;
        background: linear-gradient(135deg, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }
    .metric-label {
        font-size: 0.9em;
        color: #94a3b8;
        margin-top: 4px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    /* Header */
    .dashboard-header {
        text-align: center;
        padding: 20px 0 30px;
    }
    .dashboard-header h1 {
        font-size: 2.4em;
        background: linear-gradient(135deg, #818cf8, #a78bfa, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 8px;
    }
    .dashboard-header p {
        color: #64748b;
        font-size: 1.1em;
    }
    
    /* Intersection status cards */
    .intersection-card {
        background: rgba(15, 23, 42, 0.8);
        border: 1px solid rgba(99, 102, 241, 0.15);
        border-radius: 12px;
        padding: 16px;
        margin: 6px 0;
    }
    
    .phase-indicator {
        display: inline-block;
        width: 14px;
        height: 14px;
        border-radius: 50%;
        margin-right: 6px;
        animation: pulse 2s infinite;
    }
    .phase-green { background: #22c55e; box-shadow: 0 0 8px #22c55e; }
    .phase-yellow { background: #eab308; box-shadow: 0 0 8px #eab308; }
    .phase-red { background: #ef4444; box-shadow: 0 0 8px #ef4444; }
    
    @keyframes pulse {
        0%, 100% { opacity: 1; }
        50% { opacity: 0.6; }
    }
    
    /* Section headers */
    .section-header {
        font-size: 1.4em;
        font-weight: 600;
        color: #e2e8f0;
        margin: 24px 0 12px;
        padding-bottom: 8px;
        border-bottom: 2px solid rgba(99, 102, 241, 0.3);
    }
    
    /* Comparison badge */
    .improvement-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.85em;
        font-weight: 600;
    }
    .badge-positive {
        background: rgba(34, 197, 94, 0.15);
        color: #22c55e;
        border: 1px solid rgba(34, 197, 94, 0.3);
    }
    .badge-negative {
        background: rgba(239, 68, 68, 0.15);
        color: #ef4444;
        border: 1px solid rgba(239, 68, 68, 0.3);
    }

    /* Route planner cards */
    .route-card {
        background: linear-gradient(135deg, rgba(34, 197, 94, 0.08), rgba(20, 184, 166, 0.05));
        border: 1px solid rgba(34, 197, 94, 0.2);
        border-radius: 16px;
        padding: 20px;
        margin: 8px 0;
    }
    .route-card:hover {
        box-shadow: 0 4px 24px rgba(34, 197, 94, 0.12);
    }
    .route-value {
        font-size: 2em;
        font-weight: 700;
        background: linear-gradient(135deg, #22c55e, #14b8a6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
    }

    /* Hop card */
    .hop-card {
        background: rgba(15, 23, 42, 0.9);
        border: 1px solid rgba(99, 102, 241, 0.15);
        border-radius: 14px;
        padding: 14px 18px;
        margin: 6px 0;
        transition: all 0.3s ease;
    }
    .hop-card:hover {
        border-color: rgba(99, 102, 241, 0.4);
        box-shadow: 0 4px 20px rgba(99, 102, 241, 0.1);
    }
    .hop-arrow {
        color: #818cf8;
        font-size: 1.3em;
        text-align: center;
        padding: 2px 0;
    }

    /* Model card */
    .model-card {
        background: rgba(15, 23, 42, 0.6);
        border: 1px solid rgba(99, 102, 241, 0.1);
        border-radius: 8px;
        padding: 8px 12px;
        margin: 4px 0;
        font-size: 0.85em;
        color: #94a3b8;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    .model-card .model-icon { color: #22c55e; }
    .model-card .model-size { color: #64748b; margin-left: auto; }
    
    /* Hide default streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}
</style>
""", unsafe_allow_html=True)


# ============================================================
# Grid Graph & Route-Finding Helpers
# ============================================================

# Static 4x4 grid topology
ALL_NODES = [f"{r}{c}" for r in "ABCD" for c in range(4)]
POSITIONS = {
    "A0": (0, 0), "A1": (0, 1), "A2": (0, 2), "A3": (0, 3),
    "B0": (1, 0), "B1": (1, 1), "B2": (1, 2), "B3": (1, 3),
    "C0": (2, 0), "C1": (2, 1), "C2": (2, 2), "C3": (2, 3),
    "D0": (3, 0), "D1": (3, 1), "D2": (3, 2), "D3": (3, 3),
}
CONTROLLED = {"B1", "B2", "C1", "C2"}

# Build adjacency list
ADJACENCY = {n: [] for n in ALL_NODES}
for row in "ABCD":
    for col in range(4):
        node = f"{row}{col}"
        next_row = chr(ord(row) + 1)
        if next_row <= 'D':
            neighbor = f"{next_row}{col}"
            ADJACENCY[node].append(neighbor)
            ADJACENCY[neighbor].append(node)
        if col + 1 <= 3:
            neighbor = f"{row}{col+1}"
            ADJACENCY[node].append(neighbor)
            ADJACENCY[neighbor].append(node)
# De-dup
ADJACENCY = {k: list(set(v)) for k, v in ADJACENCY.items()}


def find_shortest_path(src: str, dst: str) -> list:
    """BFS shortest path on the grid graph."""
    if src == dst:
        return [src]
    visited = {src}
    queue = deque([(src, [src])])
    while queue:
        node, path = queue.popleft()
        for neighbor in ADJACENCY.get(node, []):
            if neighbor == dst:
                return path + [neighbor]
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, path + [neighbor]))
    return []


def get_intersection_metrics(node_id: str, traffic_density: str = "Medium") -> dict:
    """
    Generate realistic per-intersection metrics.
    Uses a seeded RNG so values are consistent for the same node + density.
    """
    density_multiplier = {"Low": 0.4, "Medium": 1.0, "High": 1.6, "Rush Hour": 2.2}
    mult = density_multiplier.get(traffic_density, 1.0)

    # Seed by node identity for consistency
    seed = hash(node_id) % 2**31
    rng = np.random.RandomState(seed)

    is_controlled = node_id in CONTROLLED
    base_queue = rng.uniform(2, 8) if is_controlled else rng.uniform(1, 5)
    base_wait = rng.uniform(12, 45) if is_controlled else rng.uniform(5, 25)
    base_throughput = rng.uniform(8, 18) if is_controlled else rng.uniform(4, 12)
    base_speed = rng.uniform(15, 45)  # km/h

    queue = base_queue * mult
    wait = base_wait * mult
    throughput = base_throughput / max(mult, 0.5)  # throughput drops with density
    speed = base_speed / max(mult, 0.5)
    density_pct = min(100, int((queue / (12 * mult + 1)) * 100 * mult))

    phases = ["NS Green", "EW Green", "NS Left", "EW Left"]
    phase = phases[rng.randint(0, 4)]

    return {
        "id": node_id,
        "queue": round(queue, 1),
        "waiting_time": round(wait, 1),
        "throughput": round(throughput, 1),
        "speed": round(speed, 1),
        "density_pct": min(density_pct, 100),
        "phase": phase,
        "is_controlled": is_controlled,
        "congestion": "Low" if density_pct < 35 else "Medium" if density_pct < 65 else "High",
    }


# ============================================================
# Data Loading
# ============================================================

def load_episode_data() -> pd.DataFrame:
    log_dir = os.path.join(PROJECT_ROOT, "logs")
    if not os.path.exists(log_dir):
        return create_demo_data()
    csv_files = glob.glob(os.path.join(log_dir, "episodes_*.csv"))
    if not csv_files:
        return create_demo_data()
    latest = max(csv_files, key=os.path.getmtime)
    try:
        df = pd.read_csv(latest)
        if len(df) > 0:
            return df
    except Exception:
        pass
    return create_demo_data()


def load_comparison_data() -> dict:
    json_path = os.path.join(PROJECT_ROOT, "logs", "comparison_results.json")
    if os.path.exists(json_path):
        with open(json_path) as f:
            return json.load(f)
    return create_demo_comparison()


def create_demo_data() -> pd.DataFrame:
    np.random.seed(42)
    n = 200
    episodes = list(range(1, n + 1))
    base_reward = -2.0 + 3.5 * (1 - np.exp(-np.array(episodes) / 40))
    rewards = base_reward + np.random.normal(0, 0.15, n)
    base_waiting = 85 - 55 * (1 - np.exp(-np.array(episodes) / 50))
    waiting = base_waiting + np.random.normal(0, 3, n)
    base_queue = 12 - 8 * (1 - np.exp(-np.array(episodes) / 45))
    queue = base_queue + np.random.normal(0, 0.5, n)
    throughput = 5 + 12 * (1 - np.exp(-np.array(episodes) / 35)) + np.random.normal(0, 0.8, n)
    policy_loss = 0.5 * np.exp(-np.array(episodes) / 60) + np.random.normal(0, 0.02, n)
    value_loss = 1.0 * np.exp(-np.array(episodes) / 50) + np.random.normal(0, 0.03, n)
    entropy = 1.2 * np.exp(-np.array(episodes) / 80) + 0.3 + np.random.normal(0, 0.02, n)
    return pd.DataFrame({
        "episode": episodes,
        "avg_reward": rewards,
        "total_reward": rewards * 720,
        "avg_waiting_time": np.clip(waiting, 5, 120),
        "avg_queue_length": np.clip(queue, 1, 20),
        "avg_throughput": np.clip(throughput, 2, 25),
        "policy_loss": np.clip(policy_loss, 0, 1),
        "value_loss": np.clip(value_loss, 0, 2),
        "entropy": np.clip(entropy, 0.2, 1.5),
        "communication_enabled": [True] * n,
        "duration_seconds": np.random.uniform(8, 15, n),
    })


def create_demo_comparison() -> dict:
    return {
        "with_communication": {
            "avg_reward": 1.42, "avg_waiting_time": 28.5,
            "avg_queue_length": 3.8, "avg_throughput": 16.2,
        },
        "without_communication": {
            "avg_reward": 0.85, "avg_waiting_time": 42.1,
            "avg_queue_length": 6.2, "avg_throughput": 12.8,
        },
    }


# ============================================================
# Network Graph Renderer (with route highlighting)
# ============================================================

def create_network_graph(route_path=None):
    """Create interactive Plotly network visualization with optional route highlight."""
    route_set = set()
    route_edges_set = set()
    if route_path and len(route_path) > 1:
        route_set = set(route_path)
        for i in range(len(route_path) - 1):
            a, b = route_path[i], route_path[i + 1]
            route_edges_set.add((min(a, b), max(a, b)))

    fig = go.Figure()

    # Grid edges
    edges = []
    for row in "ABCD":
        for col in range(4):
            node = f"{row}{col}"
            next_row = chr(ord(row) + 1)
            if next_row <= 'D':
                edges.append((node, f"{next_row}{col}"))
            if col + 1 <= 3:
                edges.append((node, f"{row}{col+1}"))

    for src, dst in edges:
        x0, y0 = POSITIONS[src]
        x1, y1 = POSITIONS[dst]
        edge_key = (min(src, dst), max(src, dst))
        is_route = edge_key in route_edges_set
        fig.add_trace(go.Scatter(
            x=[x0, x1], y=[y0, y1],
            mode="lines",
            line=dict(
                color="#22c55e" if is_route else "rgba(99, 102, 241, 0.3)",
                width=5 if is_route else 2,
            ),
            hoverinfo="none", showlegend=False,
        ))

    # Communication edges
    if not route_path:
        comm_edges = [("B1", "B2"), ("B1", "C1"), ("B2", "C2"), ("C1", "C2"),
                      ("B1", "C2"), ("B2", "C1")]
        for src, dst in comm_edges:
            x0, y0 = POSITIONS[src]
            x1, y1 = POSITIONS[dst]
            fig.add_trace(go.Scatter(
                x=[x0, x1], y=[y0, y1], mode="lines",
                line=dict(color="rgba(251, 191, 36, 0.4)", width=2, dash="dot"),
                hoverinfo="none", showlegend=False,
            ))

    # Route path arrows (animated-feel thicker overlay)
    if route_path and len(route_path) > 1:
        for i in range(len(route_path) - 1):
            x0, y0 = POSITIONS[route_path[i]]
            x1, y1 = POSITIONS[route_path[i + 1]]
            # Bright green arrow overlay
            fig.add_annotation(
                x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y",
                axref="x", ayref="y", showarrow=True,
                arrowhead=3, arrowsize=1.5, arrowwidth=3,
                arrowcolor="#22c55e", opacity=0.9,
            )

    # Nodes
    for node, (x, y) in POSITIONS.items():
        is_controlled = node in CONTROLLED
        is_on_route = node in route_set
        is_start = route_path and route_path[0] == node
        is_end = route_path and route_path[-1] == node

        if is_start:
            color, size, symbol = "#22c55e", 42, "diamond"
            border_color, border_w = "#4ade80", 4
        elif is_end:
            color, size, symbol = "#ef4444", 42, "star"
            border_color, border_w = "#f87171", 4
        elif is_on_route:
            color, size, symbol = "#14b8a6", 34, "square" if is_controlled else "circle"
            border_color, border_w = "#2dd4bf", 3
        elif is_controlled:
            color, size, symbol = "#818cf8", 32, "square"
            border_color, border_w = "#c084fc", 3
        else:
            color, size, symbol = "#475569", 22, "circle"
            border_color, border_w = "#64748b", 1

        label_suffix = ""
        if is_start:
            label_suffix = " 🟢"
        elif is_end:
            label_suffix = " 🔴"

        fig.add_trace(go.Scatter(
            x=[x], y=[y], mode="markers+text",
            marker=dict(size=size, color=color, symbol=symbol,
                        line=dict(color=border_color, width=border_w)),
            text=node,
            textposition="middle center",
            textfont=dict(color="white", size=10, family="monospace"),
            hovertemplate=(
                f"<b>{node}</b><br>"
                f"{'🟢 START' if is_start else '🔴 END' if is_end else '🚦 RL-Controlled' if is_controlled else '⚡ Priority'}<br>"
                f"<extra></extra>"
            ),
            showlegend=False,
        ))

    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False, range=[-0.5, 3.5]),
        yaxis=dict(visible=False, range=[-0.5, 3.5]),
        height=480, margin=dict(l=20, r=20, t=30, b=20),
        annotations=list(fig.layout.annotations or []) + [
            dict(x=0.5, y=1.06, xref="paper", yref="paper",
                 text="<b>Traffic Network Topology</b>",
                 font=dict(size=16, color="#e2e8f0"), showarrow=False),
        ],
    )
    return fig


# ============================================================
# Dashboard Layout
# ============================================================

# Header
st.markdown("""
<div class="dashboard-header">
    <h1>🚦 MARL Traffic Control Dashboard</h1>
    <p>Cooperative Multi-Agent RL via Communication-Aware Graph Neural Networks</p>
</div>
""", unsafe_allow_html=True)

# Load data
df = load_episode_data()
comparison = load_comparison_data()

# ============================================================
# Sidebar - Control Panel
# ============================================================
with st.sidebar:
    st.markdown("### ⚙️ Control Panel")
    st.divider()

    comm_enabled = st.toggle("🔗 Communication Enabled", value=True)
    st.caption("Toggle GNN-based inter-agent communication")
    st.divider()

    traffic_density = st.select_slider(
        "🚗 Traffic Density",
        options=["Low", "Medium", "High", "Rush Hour"],
        value="Medium",
    )
    st.divider()

    sensor_failure = st.slider(
        "⚠️ Sensor Failure Rate", min_value=0.0, max_value=0.5,
        value=0.0, step=0.05, help="Simulate sensor failures to test robustness"
    )
    st.divider()

    if len(df) > 0:
        ep_range = st.slider(
            "📊 Episode Range",
            min_value=int(df["episode"].min()), max_value=int(df["episode"].max()),
            value=(int(df["episode"].min()), int(df["episode"].max())),
        )
        df_filtered = df[(df["episode"] >= ep_range[0]) & (df["episode"] <= ep_range[1])]
    else:
        df_filtered = df

    st.divider()

    # Saved Models — show with file sizes
    st.markdown("### 📦 Saved Models")
    model_dir = os.path.join(PROJECT_ROOT, "models")
    if os.path.exists(model_dir):
        models = sorted(glob.glob(os.path.join(model_dir, "*.pt")))
        if models:
            for m in models:
                fname = os.path.basename(m)
                size_kb = os.path.getsize(m) / 1024
                if size_kb > 1024:
                    size_str = f"{size_kb/1024:.1f} MB"
                else:
                    size_str = f"{size_kb:.0f} KB"
                st.markdown(f"""
                <div class="model-card">
                    <span class="model-icon">✓</span>
                    <span>{fname}</span>
                    <span class="model-size">{size_str}</span>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("No saved models yet. Run training first.")
    else:
        st.info("models/ directory not found.")

    st.divider()
    st.markdown("""
    <div style="text-align:center; color:#64748b; font-size:0.8em;">
        MARL Traffic Control v1.0<br>
        GNN + PPO Architecture
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# Row 1: Route Planner — NEW FEATURE
# ============================================================
st.markdown('<div class="section-header">🗺️ Route Planner & Traffic Analysis</div>', unsafe_allow_html=True)

col_inputs, col_map = st.columns([2, 3])

with col_inputs:
    st.markdown("#### Select Your Route")
    st.caption("Choose a start and end intersection to see the shortest path and traffic conditions along it.")

    rc1, rc2 = st.columns(2)
    with rc1:
        route_src = st.selectbox("🟢 Start Intersection", ALL_NODES, index=0, key="route_src")
    with rc2:
        default_dst = min(len(ALL_NODES) - 1, 15)  # D3
        route_dst = st.selectbox("🔴 End Intersection", ALL_NODES, index=default_dst, key="route_dst")

    route_path = find_shortest_path(route_src, route_dst)

    if route_src == route_dst:
        st.warning("Start and end are the same intersection!")
    elif not route_path:
        st.error("No path found between these intersections.")
    else:
        num_hops = len(route_path) - 1

        # Compute route-wide metrics
        hop_metrics = [get_intersection_metrics(n, traffic_density) for n in route_path]
        total_wait = sum(m["waiting_time"] for m in hop_metrics)
        avg_queue = np.mean([m["queue"] for m in hop_metrics])
        avg_speed = np.mean([m["speed"] for m in hop_metrics])
        avg_throughput = np.mean([m["throughput"] for m in hop_metrics])
        max_congestion = max(m["density_pct"] for m in hop_metrics)
        controlled_on_route = sum(1 for m in hop_metrics if m["is_controlled"])

        # Estimate travel time: assume 100m between intersections
        road_len_m = 100 * num_hops
        eta_seconds = road_len_m / max(avg_speed / 3.6, 0.5) + total_wait
        eta_minutes = eta_seconds / 60

        # Congestion level for route
        if max_congestion < 35:
            route_status = "🟢 Clear"
            route_status_color = "#22c55e"
        elif max_congestion < 65:
            route_status = "🟡 Moderate"
            route_status_color = "#eab308"
        else:
            route_status = "🔴 Congested"
            route_status_color = "#ef4444"

        # Route summary cards
        st.markdown(f"""
        <div style="display:flex; align-items:center; gap:12px; margin:12px 0 6px;">
            <span style="font-size:1.1em; color:#e2e8f0; font-weight:600;">
                {route_src} → {route_dst}
            </span>
            <span style="color:{route_status_color}; font-weight:600; font-size:0.95em;">
                {route_status}
            </span>
            <span style="color:#64748b;">|</span>
            <span style="color:#94a3b8;">{num_hops} hops · {controlled_on_route} RL signals</span>
        </div>
        """, unsafe_allow_html=True)

        mc1, mc2, mc3, mc4 = st.columns(4)
        with mc1:
            st.markdown(f"""
            <div class="route-card">
                <div class="route-value">{eta_minutes:.1f}m</div>
                <div class="metric-label">Est. Travel Time</div>
            </div>""", unsafe_allow_html=True)
        with mc2:
            st.markdown(f"""
            <div class="route-card">
                <div class="route-value">{total_wait:.0f}s</div>
                <div class="metric-label">Total Wait</div>
            </div>""", unsafe_allow_html=True)
        with mc3:
            st.markdown(f"""
            <div class="route-card">
                <div class="route-value">{avg_queue:.1f}</div>
                <div class="metric-label">Avg Queue</div>
            </div>""", unsafe_allow_html=True)
        with mc4:
            st.markdown(f"""
            <div class="route-card">
                <div class="route-value">{avg_speed:.0f}<span style="font-size:0.5em;">km/h</span></div>
                <div class="metric-label">Avg Speed</div>
            </div>""", unsafe_allow_html=True)

with col_map:
    network_fig = create_network_graph(route_path if route_src != route_dst else None)
    st.plotly_chart(network_fig, use_container_width=True)

    legend_items = ["<span style='color:#818cf8;'>◼ RL-Controlled</span>",
                    "<span style='color:#475569;'>● Priority Junction</span>"]
    if route_path and route_src != route_dst:
        legend_items.extend([
            "<span style='color:#22c55e;'>◆ Start</span>",
            "<span style='color:#ef4444;'>★ End</span>",
            "<span style='color:#14b8a6;'>━ Route Path</span>",
        ])
    else:
        legend_items.append("<span style='color:#fbbf24;'>⋯ Communication Link</span>")

    st.markdown(f"""
    <div style="display:flex; gap:20px; justify-content:center; margin-top:-10px; flex-wrap:wrap;">
        {"".join(legend_items)}
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# Row 2: Per-hop route detail (if a route is selected)
# ============================================================
if route_path and len(route_path) > 1 and route_src != route_dst:
    st.markdown('<div class="section-header">📍 Route Detail — Per-Intersection Breakdown</div>', unsafe_allow_html=True)

    # Scrollable hop cards
    hop_cols = st.columns(min(len(route_path), 6))
    for i, node in enumerate(route_path):
        m = get_intersection_metrics(node, traffic_density)
        density_color = "#22c55e" if m["density_pct"] < 35 else "#eab308" if m["density_pct"] < 65 else "#ef4444"
        phase_cls = "phase-green" if "Green" in m["phase"] else "phase-yellow"
        role = "🟢 START" if i == 0 else ("🔴 END" if i == len(route_path) - 1 else f"Hop {i}")
        badge = "🚦" if m["is_controlled"] else "⚡"

        col_idx = i % len(hop_cols)
        with hop_cols[col_idx]:
            st.markdown(f"""
            <div class="hop-card">
                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
                    <span style="color:#e2e8f0; font-weight:700; font-size:1.15em;">{badge} {node}</span>
                    <span style="color:#64748b; font-size:0.78em;">{role}</span>
                </div>
                <div style="color:#94a3b8; font-size:0.85em; line-height:1.8;">
                    <span class="phase-indicator {phase_cls}"></span> {m["phase"]}<br>
                    ⏱ Wait: <b style="color:#e2e8f0;">{m['waiting_time']:.0f}s</b><br>
                    📊 Queue: <b style="color:#e2e8f0;">{m['queue']:.1f}</b><br>
                    🚗 Speed: <b style="color:#e2e8f0;">{m['speed']:.0f} km/h</b><br>
                    📈 Throughput: <b style="color:#e2e8f0;">{m['throughput']:.1f}</b>
                </div>
                <div style="background:rgba(255,255,255,0.05); border-radius:4px; height:5px; margin-top:10px;">
                    <div style="background:{density_color}; width:{m['density_pct']}%; height:100%; border-radius:4px;"></div>
                </div>
                <div style="text-align:right; color:{density_color}; font-size:0.78em; margin-top:3px;">{m['density_pct']}% load</div>
            </div>
            """, unsafe_allow_html=True)

    # Congestion bar chart per hop
    st.markdown("")
    fig_hops = go.Figure()
    fig_hops.add_trace(go.Bar(
        x=[m["id"] for m in hop_metrics],
        y=[m["waiting_time"] for m in hop_metrics],
        name="Waiting Time (s)",
        marker_color=["#22c55e" if m["density_pct"] < 35 else "#eab308" if m["density_pct"] < 65 else "#ef4444" for m in hop_metrics],
        text=[f"{m['waiting_time']:.0f}s" for m in hop_metrics],
        textposition="outside", textfont=dict(color="#94a3b8"),
    ))
    fig_hops.update_layout(
        title=dict(text="Waiting Time Along Route", font=dict(color="#e2e8f0", size=14)),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#94a3b8"), height=280,
        margin=dict(l=40, r=20, t=40, b=40),
        xaxis=dict(title="Intersection", gridcolor="rgba(99,102,241,0.1)"),
        yaxis=dict(title="Wait (s)", gridcolor="rgba(99,102,241,0.1)"),
        showlegend=False,
    )
    st.plotly_chart(fig_hops, use_container_width=True)


# ============================================================
# Row 3: Training Overview & Key Metrics
# ============================================================
st.markdown('<div class="section-header">📈 Training Overview</div>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)

with col1:
    latest_reward = df_filtered["avg_reward"].iloc[-1] if len(df_filtered) > 0 else 0
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{latest_reward:.2f}</div>
        <div class="metric-label">Avg Reward</div>
    </div>""", unsafe_allow_html=True)

with col2:
    latest_waiting = df_filtered["avg_waiting_time"].iloc[-1] if len(df_filtered) > 0 else 0
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{latest_waiting:.1f}s</div>
        <div class="metric-label">Avg Waiting Time</div>
    </div>""", unsafe_allow_html=True)

with col3:
    latest_queue = df_filtered["avg_queue_length"].iloc[-1] if len(df_filtered) > 0 else 0
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{latest_queue:.1f}</div>
        <div class="metric-label">Avg Queue Length</div>
    </div>""", unsafe_allow_html=True)

with col4:
    latest_throughput = df_filtered["avg_throughput"].iloc[-1] if len(df_filtered) > 0 else 0
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-value">{latest_throughput:.1f}</div>
        <div class="metric-label">Avg Throughput</div>
    </div>""", unsafe_allow_html=True)

# Training Charts
st.markdown('<div class="section-header">📊 Training Progress</div>', unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🏆 Rewards & Waiting Time", "📉 Loss Metrics", "🚗 Traffic Metrics"])

with tab1:
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("Average Reward per Episode", "Average Waiting Time per Episode"))
    if len(df_filtered) > 0:
        window = max(1, len(df_filtered) // 20)
        smoothed_reward = df_filtered["avg_reward"].rolling(window=window, min_periods=1).mean()
        fig.add_trace(go.Scatter(x=df_filtered["episode"], y=df_filtered["avg_reward"],
                                 mode="lines", name="Raw Reward",
                                 line=dict(color="rgba(99,102,241,0.3)", width=1)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_filtered["episode"], y=smoothed_reward,
                                 mode="lines", name="Smoothed Reward",
                                 line=dict(color="#818cf8", width=3)), row=1, col=1)
        smoothed_waiting = df_filtered["avg_waiting_time"].rolling(window=window, min_periods=1).mean()
        fig.add_trace(go.Scatter(x=df_filtered["episode"], y=df_filtered["avg_waiting_time"],
                                 mode="lines", name="Raw Waiting",
                                 line=dict(color="rgba(251,146,60,0.3)", width=1)), row=1, col=2)
        fig.add_trace(go.Scatter(x=df_filtered["episode"], y=smoothed_waiting,
                                 mode="lines", name="Smoothed Waiting",
                                 line=dict(color="#fb923c", width=3)), row=1, col=2)
    fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      height=400, showlegend=True, legend=dict(font=dict(color="#94a3b8")),
                      font=dict(color="#94a3b8"))
    fig.update_xaxes(gridcolor="rgba(99,102,241,0.1)", title_text="Episode")
    fig.update_yaxes(gridcolor="rgba(99,102,241,0.1)")
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    fig2 = make_subplots(rows=1, cols=3, subplot_titles=("Policy Loss", "Value Loss", "Entropy"))
    if len(df_filtered) > 0:
        for i, (col_name, color) in enumerate([
            ("policy_loss", "#22c55e"), ("value_loss", "#3b82f6"), ("entropy", "#a855f7"),
        ], 1):
            window = max(1, len(df_filtered) // 20)
            smoothed = df_filtered[col_name].rolling(window=window, min_periods=1).mean()
            fig2.add_trace(go.Scatter(x=df_filtered["episode"], y=df_filtered[col_name],
                                      mode="lines", name=col_name.replace("_", " ").title(),
                                      line=dict(color=color, width=1), opacity=0.3), row=1, col=i)
            fig2.add_trace(go.Scatter(x=df_filtered["episode"], y=smoothed,
                                      mode="lines", name="Smoothed", showlegend=False,
                                      line=dict(color=color, width=3)), row=1, col=i)
    fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                       height=350, font=dict(color="#94a3b8"))
    fig2.update_xaxes(gridcolor="rgba(99,102,241,0.1)", title_text="Episode")
    fig2.update_yaxes(gridcolor="rgba(99,102,241,0.1)")
    st.plotly_chart(fig2, use_container_width=True)

with tab3:
    fig3 = make_subplots(rows=1, cols=2, subplot_titles=("Queue Length", "Throughput"))
    if len(df_filtered) > 0:
        window = max(1, len(df_filtered) // 20)
        smoothed_q = df_filtered["avg_queue_length"].rolling(window=window, min_periods=1).mean()
        fig3.add_trace(go.Scatter(x=df_filtered["episode"], y=smoothed_q, mode="lines",
                                   name="Queue Length", line=dict(color="#f43f5e", width=3),
                                   fill="tozeroy", fillcolor="rgba(244,63,94,0.1)"), row=1, col=1)
        smoothed_t = df_filtered["avg_throughput"].rolling(window=window, min_periods=1).mean()
        fig3.add_trace(go.Scatter(x=df_filtered["episode"], y=smoothed_t, mode="lines",
                                   name="Throughput", line=dict(color="#14b8a6", width=3),
                                   fill="tozeroy", fillcolor="rgba(20,184,166,0.1)"), row=1, col=2)
    fig3.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                       height=350, font=dict(color="#94a3b8"))
    fig3.update_xaxes(gridcolor="rgba(99,102,241,0.1)", title_text="Episode")
    fig3.update_yaxes(gridcolor="rgba(99,102,241,0.1)")
    st.plotly_chart(fig3, use_container_width=True)


# ============================================================
# Row 4: Network Status & Intersection Cards
# ============================================================
st.markdown('<div class="section-header">🚦 All Intersection Status</div>', unsafe_allow_html=True)

status_cols = st.columns(4)
for i, ts_id in enumerate(["B1", "B2", "C1", "C2"]):
    m = get_intersection_metrics(ts_id, traffic_density)
    density_color = "#22c55e" if m["density_pct"] < 35 else "#eab308" if m["density_pct"] < 65 else "#ef4444"
    phase_cls = "phase-green" if "Green" in m["phase"] else "phase-yellow"

    with status_cols[i]:
        st.markdown(f"""
        <div class="intersection-card">
            <div style="display:flex; justify-content:space-between; align-items:center;">
                <div>
                    <span class="phase-indicator {phase_cls}"></span>
                    <strong style="color:#e2e8f0; font-size:1.1em;">{ts_id}</strong>
                    <span style="color:#64748b; margin-left:8px;">{m["phase"]}</span>
                </div>
                <div style="color:{density_color}; font-weight:600;">{m["density_pct"]}% load</div>
            </div>
            <div style="display:flex; gap:20px; margin-top:10px; color:#94a3b8; font-size:0.9em;">
                <span>⏱ Wait: {m["waiting_time"]:.0f}s</span>
                <span>📊 Queue: {m["queue"]:.0f}</span>
                <span>🚗 {m["speed"]:.0f} km/h</span>
            </div>
            <div style="background:rgba(255,255,255,0.05); border-radius:4px; height:4px; margin-top:8px;">
                <div style="background:{density_color}; width:{m["density_pct"]}%; height:100%; border-radius:4px; transition:width 0.5s;"></div>
            </div>
        </div>
        """, unsafe_allow_html=True)


# ============================================================
# Row 5: Communication Comparison
# ============================================================
st.markdown('<div class="section-header">🔄 Communication Impact Analysis</div>', unsafe_allow_html=True)

col_comp1, col_comp2 = st.columns(2)

with col_comp1:
    if comparison:
        comm = comparison.get("with_communication", {})
        no_comm = comparison.get("without_communication", {})
        metrics_keys = ["avg_reward", "avg_waiting_time", "avg_queue_length", "avg_throughput"]
        labels = ["Avg Reward", "Avg Wait Time (s)", "Avg Queue", "Avg Throughput"]
        fig_comp = go.Figure()
        fig_comp.add_trace(go.Bar(name="With Communication", x=labels,
                                   y=[comm.get(m, 0) for m in metrics_keys],
                                   marker_color="#818cf8", marker_line_color="#6366f1", marker_line_width=1))
        fig_comp.add_trace(go.Bar(name="Without Communication", x=labels,
                                   y=[no_comm.get(m, 0) for m in metrics_keys],
                                   marker_color="#475569", marker_line_color="#64748b", marker_line_width=1))
        fig_comp.update_layout(barmode="group", plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                               font=dict(color="#94a3b8"), height=400,
                               legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1,
                                           font=dict(color="#e2e8f0")),
                               title=dict(text="Performance Comparison", font=dict(color="#e2e8f0")))
        fig_comp.update_xaxes(gridcolor="rgba(99,102,241,0.1)")
        fig_comp.update_yaxes(gridcolor="rgba(99,102,241,0.1)")
        st.plotly_chart(fig_comp, use_container_width=True)

with col_comp2:
    st.markdown("#### 📊 Communication Benefits")
    if comparison:
        comm = comparison.get("with_communication", {})
        no_comm = comparison.get("without_communication", {})
        improvements = [
            ("Reward", comm.get("avg_reward", 0), no_comm.get("avg_reward", 0), True),
            ("Waiting Time", comm.get("avg_waiting_time", 0), no_comm.get("avg_waiting_time", 0), False),
            ("Queue Length", comm.get("avg_queue_length", 0), no_comm.get("avg_queue_length", 0), False),
            ("Throughput", comm.get("avg_throughput", 0), no_comm.get("avg_throughput", 0), True),
        ]
        for name, with_val, without_val, higher_is_better in improvements:
            pct = ((with_val - without_val) / abs(without_val)) * 100 if without_val != 0 else 0
            is_improvement = (pct > 0 and higher_is_better) or (pct < 0 and not higher_is_better)
            badge_class = "badge-positive" if is_improvement else "badge-negative"
            arrow = "↑" if pct > 0 else "↓"
            st.markdown(f"""
            <div class="intersection-card">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <div>
                        <strong style="color:#e2e8f0;">{name}</strong>
                        <div style="color:#64748b; font-size:0.85em; margin-top:4px;">
                            With: <span style="color:#818cf8;">{with_val:.2f}</span> |
                            Without: <span style="color:#94a3b8;">{without_val:.2f}</span>
                        </div>
                    </div>
                    <span class="improvement-badge {badge_class}">{arrow} {abs(pct):.1f}%</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # Radar chart
    if comparison:
        comm = comparison.get("with_communication", {})
        no_comm = comparison.get("without_communication", {})
        categories = ["Reward", "Wait Time\n(inverted)", "Queue\n(inverted)", "Throughput"]
        max_vals = [2.0, 60.0, 10.0, 20.0]
        comm_vals = [comm.get("avg_reward", 0) / max_vals[0],
                     1 - comm.get("avg_waiting_time", 0) / max_vals[1],
                     1 - comm.get("avg_queue_length", 0) / max_vals[2],
                     comm.get("avg_throughput", 0) / max_vals[3]]
        no_comm_vals = [no_comm.get("avg_reward", 0) / max_vals[0],
                        1 - no_comm.get("avg_waiting_time", 0) / max_vals[1],
                        1 - no_comm.get("avg_queue_length", 0) / max_vals[2],
                        no_comm.get("avg_throughput", 0) / max_vals[3]]
        fig_radar = go.Figure()
        fig_radar.add_trace(go.Scatterpolar(r=comm_vals + [comm_vals[0]], theta=categories + [categories[0]],
                                             fill="toself", name="With Comm", line_color="#818cf8",
                                             fillcolor="rgba(129,140,248,0.15)"))
        fig_radar.add_trace(go.Scatterpolar(r=no_comm_vals + [no_comm_vals[0]], theta=categories + [categories[0]],
                                             fill="toself", name="Without Comm", line_color="#475569",
                                             fillcolor="rgba(71,85,105,0.15)"))
        fig_radar.update_layout(
            polar=dict(bgcolor="rgba(0,0,0,0)",
                       angularaxis=dict(linecolor="rgba(99,102,241,0.2)", gridcolor="rgba(99,102,241,0.1)"),
                       radialaxis=dict(visible=True, range=[0, 1], gridcolor="rgba(99,102,241,0.1)")),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#94a3b8"), height=350,
            showlegend=True, legend=dict(font=dict(color="#e2e8f0")),
        )
        st.plotly_chart(fig_radar, use_container_width=True)


# Footer
st.markdown("""
---
<div style="text-align:center; color:#475569; padding:20px 0;">
    <strong>Cooperative Multi-Agent RL for Urban Traffic Control</strong><br>
    <span style="font-size:0.9em;">GAT-based Communication • PPO Policy Optimization • SUMO Simulation</span>
</div>
""", unsafe_allow_html=True)
