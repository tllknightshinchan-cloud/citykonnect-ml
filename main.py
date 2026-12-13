from datetime import datetime, timezone
import numpy as np
import requests
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sklearn.ensemble import GradientBoostingRegressor

app = FastAPI(title="CityKonnect Predictive Demand & Risk Engine")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. Multi-Source Ward Telemetry (City Expansion Map + Historical Utility Baselines + Complaint Clusters)
WARDS = [
    {
        "ward_code": "WARD-04",
        "ward_name": "Jagatpura Extension",
        "lat": 26.8190,
        "lon": 75.8620,
        "expansion_growth_pct": 18.5,    # High new residential/commercial permits
        "hist_elec_mw": 48.0,            # 3-year seasonal baseline
        "hist_water_mld": 14.2,
        "repeat_road_complaints": 15,    # Geolocated pothole/cave-in cluster count
        "contractor": "Apex Infra Ltd",
    },
    {
        "ward_code": "WARD-11",
        "ward_name": "Mansarovar Sector 8",
        "lat": 26.8510,
        "lon": 75.7640,
        "expansion_growth_pct": 11.2,
        "hist_elec_mw": 52.0,
        "hist_water_mld": 16.0,
        "repeat_road_complaints": 9,
        "contractor": "MetroBuild Corp",
    },
    {
        "ward_code": "WARD-19",
        "ward_name": "Vaishali Nagar Central",
        "lat": 26.9124,
        "lon": 75.7430,
        "expansion_growth_pct": 6.4,
        "hist_elec_mw": 44.5,
        "hist_water_mld": 13.5,
        "repeat_road_complaints": 4,
        "contractor": "UrbanRoads Pvt Ltd",
    },
    {
        "ward_code": "WARD-22",
        "ward_name": "Sitapura Industrial Zone",
        "lat": 26.7745,
        "lon": 75.8450,
        "expansion_growth_pct": 14.8,
        "hist_elec_mw": 68.0,
        "hist_water_mld": 21.0,
        "repeat_road_complaints": 12,
        "contractor": "Apex Infra Ltd",
    },
]

# 2. Train Gradient Boosting Models on Historical Patterns
# Features: [historical_baseline, expansion_growth_pct, forecast_max_temp_c, forecast_rain_mm]
X_elec = np.array([
    [40.0, 5.0, 33.0, 0.0],
    [45.0, 12.0, 41.0, 0.0],
    [48.0, 18.5, 44.0, 0.0],
    [52.0, 11.0, 39.5, 5.0],
    [68.0, 15.0, 43.0, 0.0],
    [44.5, 6.5, 31.0, 15.0],
    [35.0, 4.0, 27.0, 10.0],
])
y_elec = np.array([42.0, 53.5, 61.8, 59.2, 83.4, 46.8, 35.9])
elec_model = GradientBoostingRegressor(random_state=42).fit(X_elec, y_elec)

X_water = np.array([
    [12.0, 5.0, 33.0, 0.0],
    [14.2, 18.5, 44.0, 0.0],
    [16.0, 11.0, 39.5, 5.0],
    [21.0, 15.0, 43.0, 0.0],
    [13.5, 6.5, 31.0, 15.0],
])
y_water = np.array([12.6, 18.1, 18.4, 25.2, 14.1])
water_model = GradientBoostingRegressor(random_state=42).fit(X_water, y_water)


def get_7day_weather(lat: float, lon: float):
    """Fetch live 7-day max temperature and total precipitation from Open-Meteo."""
    try:
        url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            "&daily=temperature_2m_max,precipitation_sum&timezone=auto"
        )
        res = requests.get(url, timeout=6).json()
        max_temp = max(res["daily"]["temperature_2m_max"])
        total_rain = sum(res["daily"]["precipitation_sum"])
        return round(float(max_temp), 1), round(float(total_rain), 1)
    except Exception:
        # Fallback baseline if weather API times out during demo
        return 38.5, 4.0


@app.get("/health")
def health():
    return {"status": "ok", "timestamp": datetime.now(timezone.utc).isoformat()}


@app.get("/predict")
def predict_demand():
    alerts = []
    severity_rank = {"CRITICAL": 0, "WARNING": 1, "NORMAL": 2}

    for w in WARDS:
        max_temp, total_rain = get_7day_weather(w["lat"], w["lon"])

        # --- Department 1: Electricity ---
        elec_in = np.array([[w["hist_elec_mw"], w["expansion_growth_pct"], max_temp, total_rain]])
        pred_mw = round(float(elec_model.predict(elec_in)[0]), 1)
        elec_surge = round(((pred_mw - w["hist_elec_mw"]) / w["hist_elec_mw"]) * 100, 1)
        elec_sev = "CRITICAL" if elec_surge >= 20 else ("WARNING" if elec_surge >= 10 else "NORMAL")

        alerts.append({
            "id": f"{w['ward_code']}-ELEC",
            "department": "Electricity",
            "ward": f"{w['ward_code']} — {w['ward_name']}",
            "severity": elec_sev,
            "metric_label": f"{pred_mw} MW Predicted ({'+' if elec_surge >= 0 else ''}{elec_surge}%)",
            "driver": f"7-day peak temp {max_temp}°C + {w['expansion_growth_pct']}% urban expansion",
            "action": (
                f"Pre-allocate +{round(max(0.0, pred_mw - w['hist_elec_mw']), 1)} MW feeder capacity & inspect transformers"
                if elec_surge >= 10 else "Maintain standard substation load schedule"
            ),
        })

        # --- Department 2: Water ---
        water_in = np.array([[w["hist_water_mld"], w["expansion_growth_pct"], max_temp, total_rain]])
        pred_mld = round(float(water_model.predict(water_in)[0]), 1)
        water_surge = round(((pred_mld - w["hist_water_mld"]) / w["hist_water_mld"]) * 100, 1)
        water_sev = "CRITICAL" if water_surge >= 20 else ("WARNING" if water_surge >= 10 else "NORMAL")
        water_weather_note = f"Peak heat evaporation ({max_temp}°C)" if max_temp >= 35 else f"Seasonal baseline ({max_temp}°C)"

        alerts.append({
            "id": f"{w['ward_code']}-WATER",
            "department": "Water",
            "ward": f"{w['ward_code']} — {w['ward_name']}",
            "severity": water_sev,
            "metric_label": f"{pred_mld} MLD Predicted ({'+' if water_surge >= 0 else ''}{water_surge}%)",
            "driver": f"{water_weather_note} + {w['expansion_growth_pct']}% new housing connections",
            "action": (
                f"Increase overhead reservoir pumping duration by {max(10, round(water_surge))}%"
                if water_surge >= 10 else "Standard zonal valve distribution"
            ),
        })

        # --- Department 3: Roads & Infrastructure ---
        road_risk = min(100, int((w["repeat_road_complaints"] * 4.5) + (total_rain * 1.3)))
        road_sev = "CRITICAL" if road_risk >= 70 else ("WARNING" if road_risk >= 45 else "NORMAL")
        road_action = (
            f"Dispatch pre-rain waterproofing crew & audit {w['contractor']}"
            if total_rain >= 10 else
            f"Schedule preventive pothole resurfacing & audit {w['contractor']} material compliance"
        )

        alerts.append({
            "id": f"{w['ward_code']}-ROADS",
            "department": "Roads",
            "ward": f"{w['ward_code']} — {w['ward_name']}",
            "severity": road_sev,
            "metric_label": f"Degradation Risk: {road_risk}/100",
            "driver": f"{w['repeat_road_complaints']} repeat complaints ({w['contractor']}) + {total_rain} mm forecast rain",
            "action": road_action if road_risk >= 45 else "Routine ward road patrol",
        })

    alerts.sort(key=lambda x: severity_rank.get(x["severity"], 3))
    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "predictions": alerts,
    }
