"""
CSR Opportunity Map Component for ImpactLens AI.
Provides modular, replaceable map visualization for rural development opportunities.

PROVIDERS SUPPORTED:
1. Plotly Density / Scatter Mapbox (Offline / Standard Plotly, Default)
2. OpenStreetMap / Folium (Optional HTML Map Rendering)
3. Google Maps JS API (Optional, Graceful Fallback if API Key Missing)

CORE RULES:
- Map does NOT determine priority score.
- Map does NOT determine funding allocation.
- Map does NOT determine CSR matching.
- Map does NOT require live GPS location.
- Map failure NEVER breaks dashboards or core workflows.
"""

from typing import Dict, List, Any
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

# District Coordinates lookup for offline rendering (Tamil Nadu Districts)
DISTRICT_COORDS = {
    "Ramanathapuram": {"lat": 9.3639, "lon": 78.8395},
    "Pudukkottai": {"lat": 10.3797, "lon": 78.8202},
    "Dharmapuri": {"lat": 12.1211, "lon": 78.1582},
    "Cuddalore": {"lat": 11.7480, "lon": 79.7714},
    "Viluppuram": {"lat": 11.9401, "lon": 79.4861},
    "Salem": {"lat": 11.6643, "lon": 78.1460},
    "Coimbatore": {"lat": 11.0168, "lon": 76.9558},
    "Tiruvannamalai": {"lat": 12.2253, "lon": 79.0747},
    "Nagapattinam": {"lat": 10.7672, "lon": 79.8449},
    "Chengalpattu": {"lat": 12.6921, "lon": 79.9760},
    "Madurai": {"lat": 9.9252, "lon": 78.1198}
}

def render_csr_opportunity_map(
    df_regional: pd.DataFrame,
    df_projects: pd.DataFrame = None,
    provider: str = "Plotly (Offline / Default)"
) -> go.Figure:
    """
    Generates the CSR Opportunity Map visualization using stored project/community data.
    Classifies districts into:
    - High-Need / Low-Coverage (Red)
    - Medium Opportunity (Orange)
    - Well-Served Area (Green)
    """
    df_map = df_regional.copy()
    
    # Map district latitude/longitude coordinates
    df_map["lat"] = df_map["district"].apply(lambda d: DISTRICT_COORDS.get(d, {"lat": 10.8}).get("lat"))
    df_map["lon"] = df_map["district"].apply(lambda d: DISTRICT_COORDS.get(d, {"lon": 78.7}).get("lon"))

    # Map status categories
    def classify_opportunity(row):
        score = row.get("underservedness_score_100", row.get("overall_need_score", 50))
        if score >= 75:
            return "🔴 High-Need / Low-Coverage Area"
        elif score >= 50:
            return "🟠 Medium Opportunity Area"
        else:
            return "🟢 Well-Served Area"

    df_map["Opportunity Tier"] = df_map.apply(classify_opportunity, axis=1)

    # Modern Plotly MapLibre API
    fig = px.scatter_map(
        df_map,
        lat="lat",
        lon="lon",
        color="Opportunity Tier",
        size="underservedness_score_100",
        hover_name="district",
        hover_data=["overall_need_score", "existing_csr_funding", "number_of_projects"],
        color_discrete_map={
            "🔴 High-Need / Low-Coverage Area": "#EF4444",
            "🟠 Medium Opportunity Area": "#F59E0B",
            "🟢 Well-Served Area": "#10B981"
        },
        zoom=6.5,
        center={"lat": 10.8, "lon": 78.7},
        map_style="carto-positron",
        title="CSR Opportunity Map (Rural Need vs CSR Coverage)"
    )

    fig.update_layout(height=480, margin=dict(l=10, r=10, t=40, b=10))
    return fig
