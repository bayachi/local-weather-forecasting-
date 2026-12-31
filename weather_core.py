"""
weather_core.py
---------------
Logique de l'application (sans interface) :
  - recuperation des donnees recentes (Open-Meteo)
  - construction des features (identique a 01_prepare_data.py)
  - chargement du modele et prediction du lendemain
  - classification Cold / Mild / Warm / Hot et recommandations
  - interpretation (contribution de chaque variable)
"""
import json
import urllib.request
import urllib.parse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

BASE = Path(__file__).parent
LAT, LON = 36.80, 10.18

FEATURES = ["tmean", "tmax", "tmin", "precip", "wind_max",
            "tmean_lag1", "tmean_lag2", "tmean_lag3", "tmean_roll7", "range_t",
            "month_sin", "month_cos", "doy_sin", "doy_cos"]

FEATURE_LABELS = {
    "tmean": "Temperature moyenne du jour", "tmax": "Temperature max du jour",
    "tmin": "Temperature min du jour", "precip": "Precipitations du jour",
    "wind_max": "Vent max du jour", "tmean_lag1": "Temperature moyenne J-1",
    "tmean_lag2": "Temperature moyenne J-2", "tmean_lag3": "Temperature moyenne J-3",
    "tmean_roll7": "Moyenne glissante 7 jours", "range_t": "Amplitude thermique (max-min)",
    "month_sin": "Saison (mois, sin)", "month_cos": "Saison (mois, cos)",
    "doy_sin": "Jour de l'annee (sin)", "doy_cos": "Jour de l'annee (cos)",
}

# Seuils de classification de la temperature moyenne (en degres C)
CLASS_BINS = [(-np.inf, 13.0, "Cold"), (13.0, 20.0, "Mild"),
              (20.0, 26.0, "Warm"), (26.0, np.inf, "Hot")]

RECOMMENDATIONS = {
    "Cold": {"clothes": "Manteau chaud, pull, echarpe. Prevoyez une couche supplementaire le matin et le soir.",
             "outdoor": "Promenades courtes, sport en milieu de journee. Evitez de rester dehors tard le soir.",
             "health": "Attention aux variations de temperature entre l'interieur et l'exterieur."},
    "Mild": {"clothes": "Veste legere ou pull fin. Une tenue en couches s'adapte bien.",
             "outdoor": "Conditions agreables pour marcher, courir ou sortir toute la journee.",
             "health": "Temps confortable : aucune precaution particuliere."},
    "Warm": {"clothes": "Vetements legers et respirants, lunettes de soleil, couvre-chef.",
             "outdoor": "Preferez les activites le matin ou en fin d'apres-midi.",
             "health": "Pensez a boire regulierement et a utiliser une protection solaire."},
    "Hot": {"clothes": "Vetements tres legers, de couleur claire, chapeau et creme solaire.",
            "outdoor": "Evitez l'effort physique entre 12h et 16h ; restez a l'ombre.",
            "health": "Risque de coup de chaleur : hydratation frequente, attention aux enfants et aux personnes agees."},
}


# --------------------------------------------------------------- features
def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """df : colonnes date, tmean, tmax, tmin, precip, wind_max (jours consecutifs, tries).
    Retourne les features du jour t (sans cible). Les 6 premiers jours sont supprimes
    (moyenne glissante 7 jours + lags)."""
    f = df.sort_values("date").reset_index(drop=True).copy()
    for k in (1, 2, 3):
        f[f"tmean_lag{k}"] = f["tmean"].shift(k)
    f["tmean_roll7"] = f["tmean"].rolling(7).mean()
    f["range_t"] = f["tmax"] - f["tmin"]
    month, doy = f["date"].dt.month, f["date"].dt.dayofyear
    f["month_sin"] = np.sin(2 * np.pi * month / 12)
    f["month_cos"] = np.cos(2 * np.pi * month / 12)
    f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    return f.dropna(subset=FEATURES).reset_index(drop=True)


# --------------------------------------------------------------- donnees
def load_dataset() -> pd.DataFrame:
    """Dataset prepare du projet (avec cible et colonne split)."""
    df = pd.read_csv(BASE / "data" / "open_meteo_tunis_prepared.csv")
    if pd.api.types.is_numeric_dtype(df["date"]):
        days = np.arange(6, 6 + 3208, dtype=float)
        decoded = np.rint(df["date"] * days.std() + days.mean())
        df["date"] = pd.Timestamp("2015-01-01") + pd.to_timedelta(decoded, unit="D")
    else:
        df["date"] = pd.to_datetime(df["date"], dayfirst=True)
    return df


def parse_open_meteo(payload: dict) -> pd.DataFrame:
    """Transforme la reponse JSON de l'API forecast en table journaliere.
    La moyenne journaliere est calculee a partir des 24 temperatures horaires."""
    daily = pd.DataFrame(payload["daily"])
    daily["time"] = pd.to_datetime(daily["time"])
    hourly = pd.DataFrame(payload["hourly"])
    hourly["time"] = pd.to_datetime(hourly["time"])
    cnt = hourly.groupby(hourly["time"].dt.normalize())["temperature_2m"].agg(["mean", "count"])
    daily["tmean"] = daily["time"].map(cnt["mean"])
    daily["n_hours"] = daily["time"].map(cnt["count"])
    out = daily.rename(columns={"time": "date", "temperature_2m_max": "tmax",
                                "temperature_2m_min": "tmin", "precipitation_sum": "precip",
                                "wind_speed_10m_max": "wind_max"})
    out = out[["date", "tmean", "tmax", "tmin", "precip", "wind_max", "n_hours"]]
    out = out[out["n_hours"] == 24].drop(columns="n_hours")      # jours complets seulement
    return out.dropna().reset_index(drop=True)


def fetch_recent(past_days: int = 14, timeout: int = 15) -> pd.DataFrame:
    """Derniers jours COMPLETS (observes/analyses) pour Tunis, via Open-Meteo."""
    params = {
        "latitude": LAT, "longitude": LON, "timezone": "Africa/Tunis",
        "past_days": past_days, "forecast_days": 1,
        "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max",
        "hourly": "temperature_2m",
    }
    url = "https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=timeout) as r:
        payload = json.loads(r.read().decode("utf-8"))
    df = parse_open_meteo(payload)
    # le dernier jour de la reponse est aujourd'hui (incomplet) : on ne garde que les jours finis
    today = pd.to_datetime(payload["daily"]["time"][-1])
    return df[df["date"] < today].reset_index(drop=True)


# --------------------------------------------------------------- modele
def load_model():
    """Charge results/best_model.joblib ; si la version de scikit-learn est incompatible,
    reentraine la regression lineaire (instantane) sur le train."""
    try:
        bundle = joblib.load(BASE / "results" / "best_model.joblib")
        return bundle["model"], bundle["name"], False
    except Exception:
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LinearRegression
        d = load_dataset()
        tr = d[d.split == "train"]
        m = Pipeline([("sc", StandardScaler()), ("m", LinearRegression())])
        m.fit(tr[FEATURES], tr["target_tmean_next_day"])
        return m, "Linear Regression", True


def load_summary() -> dict:
    with open(BASE / "results" / "summary.json", encoding="utf-8") as f:
        return json.load(f)


def predict_next_day(model, feats: pd.DataFrame, row: int = -1):
    """Prediction de la temperature moyenne du lendemain du jour `row`."""
    x = feats.iloc[[row]][FEATURES]
    return float(model.predict(x)[0]), x


def calendar_features(dates):
    """Variables saisonnieres derivees des dates, pour une estimation long terme."""
    dates = pd.DatetimeIndex(pd.to_datetime(dates))
    angle = 2 * np.pi * dates.dayofyear.to_numpy() / 365.25
    return pd.DataFrame({
        "year_sin": np.sin(angle), "year_cos": np.cos(angle),
        "year_sin_2": np.sin(2 * angle), "year_cos_2": np.cos(2 * angle),
    })


def train_long_term_model():
    """Apprend le profil saisonnier moyen de Tunis a partir de toute l'histoire."""
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    history = load_dataset()
    x = calendar_features(history["date"])
    model = make_pipeline(StandardScaler(), LinearRegression())
    model.fit(x, history["tmean"])
    return model


def predict_long_term(model, date):
    """Estimation saisonniere de la temperature moyenne pour une date future."""
    x = calendar_features([date])
    return float(model.predict(x)[0])


def classify(temp: float) -> str:
    for lo, hi, name in CLASS_BINS:
        if lo <= temp < hi:
            return name
    return "Hot"


def explain(model, x: pd.DataFrame) -> pd.DataFrame:
    """Contribution de chaque variable a la prediction (modele lineaire dans un Pipeline) :
    contribution = coefficient x valeur standardisee. prediction = intercept + somme."""
    sc, lin = model.named_steps["sc"], model.named_steps["m"]
    z = sc.transform(x[FEATURES])[0]
    contrib = lin.coef_ * z
    out = pd.DataFrame({"feature": FEATURES,
                        "label": [FEATURE_LABELS[f] for f in FEATURES],
                        "value": x[FEATURES].iloc[0].values,
                        "contribution": contrib})
    out.attrs["intercept"] = float(lin.intercept_)
    return out.reindex(out["contribution"].abs().sort_values(ascending=False).index).reset_index(drop=True)
