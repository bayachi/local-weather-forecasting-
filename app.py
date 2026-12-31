"""Streamlit interface for the Tunis daily temperature forecast."""
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import weather_core as wc


st.set_page_config(page_title="Local Weather Forecasting · Tunis", page_icon="☀️", layout="wide")

TEXT = {
    "Français": {
        "forecast": "Prévisions", "project": "Le projet", "title": "Quel temps fera-t-il demain ?",
        "subtitle": "La température à Tunis, estimée à partir des dernières observations.",
        "date": "Choisir une date de départ", "forecast_for": "PRÉVISION POUR LE",
        "average": "Température moyenne estimée", "city": "Tunis, Tunisie",
        "recent": "Historique récent", "recent_sub": "Observations quotidiennes et prévision",
        "details": "Conditions observées", "max": "Maximale", "min": "Minimale",
        "rain": "Précipitations", "wind": "Vent max.", "chart": "Tendance des températures",
        "observed": "Observé", "predicted": "Prévision", "project_title": "Prévoir la température à Tunis",
        "project_sub": "Un modèle de machine learning pour estimer la température moyenne du lendemain.",
        "best": "Meilleur modèle", "mae": "Erreur moyenne absolue", "rmse": "Erreur quadratique",
        "r2": "Score R²", "method": "Méthode", "objective": "Objectif",
        "objective_text": "Estimer la température moyenne du lendemain à partir des conditions récentes et des tendances saisonnières.",
        "data": "Données et validation", "result": "Résultat sur la période de test",
        "baseline": "Référence persistante RMSE", "source": "Données météo quotidiennes · Open-Meteo",
        "location": "Tunis · 36,80° N, 10,18° E", "dark": "Sombre", "light": "Clair",
        "language": "Langue", "theme": "Thème", "tomorrow": "Demain", "forecast_tag": "PRÉVISION",
    },
    "English": {
        "forecast": "Forecast", "project": "Project", "title": "What will the weather be like tomorrow?",
        "subtitle": "Tunis temperature, estimated from recent daily observations.",
        "date": "Choose a starting date", "forecast_for": "FORECAST FOR",
        "average": "Estimated mean temperature", "city": "Tunis, Tunisia",
        "recent": "Recent history", "recent_sub": "Daily observations and forecast",
        "details": "Observed conditions", "max": "High", "min": "Low",
        "rain": "Precipitation", "wind": "Max wind", "chart": "Temperature trend",
        "observed": "Observed", "predicted": "Forecast", "project_title": "Forecasting Tunis temperatures",
        "project_sub": "A machine learning model estimating the next day’s mean temperature.",
        "best": "Best model", "mae": "Mean absolute error", "rmse": "Root mean squared error",
        "r2": "R² score", "method": "Method", "objective": "Objective",
        "objective_text": "Estimate tomorrow’s mean temperature from recent conditions and seasonal patterns.",
        "data": "Data and validation", "result": "Test period result",
        "baseline": "Persistence baseline RMSE", "source": "Daily weather data · Open-Meteo",
        "location": "Tunis · 36.80° N, 10.18° E", "dark": "Dark", "light": "Light",
        "language": "Language", "theme": "Theme", "tomorrow": "Tomorrow", "forecast_tag": "FORECAST",
    },
    "العربية": {
        "forecast": "التوقعات", "project": "المشروع", "title": "كيف سيكون الطقس غدًا؟",
        "subtitle": "توقع درجة الحرارة في تونس اعتمادًا على أحدث البيانات اليومية.",
        "date": "اختر تاريخ البداية", "forecast_for": "التوقعات ليوم",
        "average": "معدل درجة الحرارة المتوقع", "city": "تونس، تونس",
        "recent": "الأيام الأخيرة", "recent_sub": "درجات الحرارة المسجلة والتوقع",
        "details": "الظروف المسجلة", "max": "العظمى", "min": "الصغرى",
        "rain": "الأمطار", "wind": "أقصى سرعة للرياح", "chart": "تغير درجات الحرارة",
        "observed": "مسجل", "predicted": "متوقع", "project_title": "توقع درجات الحرارة في تونس",
        "project_sub": "نموذج تعلم آلي لتقدير متوسط درجة الحرارة في اليوم التالي.",
        "best": "أفضل نموذج", "mae": "متوسط الخطأ المطلق", "rmse": "جذر متوسط مربع الخطأ",
        "r2": "معامل R²", "method": "المنهجية", "objective": "الهدف",
        "objective_text": "تقدير متوسط حرارة الغد اعتمادًا على الظروف الأخيرة والأنماط الموسمية.",
        "data": "البيانات والتحقق", "result": "نتيجة فترة الاختبار",
        "baseline": "خط الأساس RMSE", "source": "بيانات الطقس اليومية · Open-Meteo",
        "location": "تونس · 36.80° شمالًا، 10.18° شرقًا", "dark": "داكن", "light": "فاتح",
        "language": "اللغة", "theme": "المظهر", "tomorrow": "غدًا", "forecast_tag": "توقع",
    },
}

with st.container():
    control_cols = st.columns([5, 1.25, 1.1])
    with control_cols[1]:
        st.caption("Langue / Language / اللغة")
        language = st.selectbox("Language / Langue / اللغة", list(TEXT), index=0, label_visibility="collapsed", key="ui_language")
    with control_cols[2]:
        themes = ["Sombre", "Clair"] if language == "Français" else ["Dark", "Light"] if language == "English" else ["داكن", "فاتح"]
        st.caption("Thème / Theme / المظهر")
        theme_value = st.selectbox("Theme / Thème / المظهر", themes, index=0, label_visibility="collapsed", key="ui_theme")

t = TEXT[language]
is_dark = theme_value in ("Sombre", "Dark", "داكن")
is_arabic = language == "العربية"
palette = {
    "bg": "#080b24" if is_dark else "#eef3fa",
    "panel": "#151a38" if is_dark else "#ffffff",
    "panel2": "#202647" if is_dark else "#f4f7fc",
    "ink": "#f3f5ff" if is_dark else "#15213b",
    "muted": "#a1a9c4" if is_dark else "#68758f",
    "line": "rgba(159,170,220,.15)" if is_dark else "rgba(70,94,140,.13)",
    "shadow": "rgba(0,0,0,.22)" if is_dark else "rgba(42,66,110,.09)",
    "chart": "#151a38" if is_dark else "#ffffff",
    "grid": "#303654" if is_dark else "#e6ebf3",
}
st.markdown(
    f"""<style>
    :root {{ --bg:{palette['bg']}; --panel:{palette['panel']}; --panel2:{palette['panel2']}; --ink:{palette['ink']}; --muted:{palette['muted']}; --line:{palette['line']}; --shadow:{palette['shadow']}; }}
    .stApp {{ background:radial-gradient(520px circle at var(--pointer-x, 50%) var(--pointer-y, 36%), {'rgba(105,112,255,.17)' if is_dark else 'rgba(73,151,255,.13)'}, transparent 72%), var(--bg); background-attachment:fixed; color:var(--ink); }}
    .stApp::before {{ display:none; }}
    [data-testid="stAppViewContainer"] {{ background:var(--bg); }}
    [data-testid="stHeader"] {{ background:transparent; }}
    .block-container {{ max-width:1160px; padding-top:1rem; padding-bottom:3rem; direction:{'rtl' if is_arabic else 'ltr'}; }}
    h1,h2,h3,p,label {{ color:var(--ink); }}
    h1 {{ font-size:clamp(1.8rem,4vw,2.65rem)!important; letter-spacing:-.04em; line-height:1.2!important; }}
    h2,h3 {{ letter-spacing:-.025em; }}
    [data-testid="stCaptionContainer"] p {{ color:var(--muted)!important; }}
    [data-testid="stSelectbox"] > div > div {{ background:var(--panel); border:1px solid var(--line); border-radius:10px; color:var(--ink); }}
    [data-testid="stRadio"] > div {{ gap:.4rem; padding:.3rem; width:fit-content; border:1px solid var(--line); border-radius:12px; background:var(--panel); }}
    [data-testid="stRadio"] label {{ padding:.4rem .8rem; }}
    [data-testid="stRadio"] label p {{ color:var(--ink); font-weight:650; }}
    [data-testid="stMetric"] {{ background:var(--panel); border:1px solid var(--line); border-radius:15px; padding:1rem 1.15rem; box-shadow:0 8px 24px var(--shadow); }}
    [data-testid="stMetricLabel"] p {{ color:var(--muted)!important; font-size:.82rem; }}
    [data-testid="stMetricValue"] {{ color:var(--ink)!important; font-weight:750; }}
    .brandbar {{ display:flex; align-items:center; justify-content:space-between; margin:.15rem 0 1.8rem; }}
    .brand {{ color:var(--ink); font-weight:800; font-size:.96rem; }}
    .brand-mark {{ display:inline-grid; place-items:center; width:31px; height:31px; margin-inline-end:.55rem; border-radius:50%; color:#ffb33f; background:rgba(255,179,63,.13); }}
    .location-pill {{ color:var(--muted); border:1px solid var(--line); background:var(--panel); border-radius:9px; padding:.45rem .7rem; font-size:.75rem; }}
    .hero {{ position:relative; overflow:hidden; min-height:245px; padding:1.8rem 2rem; color:#fff; border:1px solid rgba(255,255,255,.08); border-radius:18px; background:linear-gradient(115deg,#343dc0 0%,#4038b8 56%,#302c9b 100%); box-shadow:0 16px 40px rgba(25,24,100,.23); }}
    .hero:after {{ content:""; position:absolute; right:-65px; top:-125px; width:300px; height:300px; border-radius:50%; border:1px solid rgba(255,255,255,.13); box-shadow:0 0 0 30px rgba(255,255,255,.035),0 0 0 70px rgba(255,255,255,.025); }}
    .hero-date {{ color:rgba(255,255,255,.74); font-size:.72rem; letter-spacing:.1em; font-weight:700; }}
    .hero-temp {{ margin:.6rem 0 .15rem; color:#fff; font-size:clamp(4.2rem,9vw,6.6rem); line-height:1; letter-spacing:-.075em; font-weight:750; }}
    .hero-temp small {{ font-size:.35em; vertical-align:top; margin-inline-start:.15em; }}
    .hero-city {{ color:rgba(255,255,255,.82); font-size:.92rem; }}
    .hero-icon {{ position:absolute; right:12%; top:50%; transform:translateY(-50%); font-size:4.4rem; filter:drop-shadow(0 6px 14px rgba(0,0,0,.18)); }}
    .panel {{ padding:1.1rem 1.2rem; height:100%; border:1px solid var(--line); border-radius:16px; background:var(--panel); box-shadow:0 10px 28px var(--shadow); }}
    .panel-title {{ margin-bottom:.2rem; color:var(--ink); font-size:1rem; font-weight:750; }}
    .panel-sub {{ margin-bottom:.85rem; color:var(--muted); font-size:.75rem; }}
    .day-row {{ display:flex; align-items:center; justify-content:space-between; gap:.45rem; padding:.53rem .25rem; border-bottom:1px solid var(--line); color:var(--ink); font-size:.78rem; }}
    .day-row:last-child {{ border-bottom:0; }}
    .day-row .day-icon {{ font-size:1.02rem; }}
    .day-row .day-temp {{ color:var(--muted); font-variant-numeric:tabular-nums; }}
    .section-label {{ margin:1.5rem 0 .7rem; color:var(--muted); font-size:.7rem; font-weight:750; letter-spacing:.13em; text-transform:uppercase; }}
    [data-testid="stDataFrame"], [data-testid="stImage"] img {{ border-radius:14px; }}
    div[data-testid="stVerticalBlockBorderWrapper"] {{ border-color:var(--line); border-radius:16px; background:var(--panel); }}
    @media(max-width:700px) {{ .block-container {{ padding-inline:1rem; }} .hero {{ min-height:210px; padding:1.4rem; }} .hero-icon {{ right:8%; font-size:3rem; }} }}
    </style>""",
    unsafe_allow_html=True,
)

# Streamlit renders custom HTML in an iframe. This tiny bridge listens for the
# pointer in the parent app and updates CSS variables on the app background.
components.html(
    """<script>
    (() => {
      try {
        const host = window.parent;
        if (host.__weatherCursorMotion) return;
        host.__weatherCursorMotion = true;
        let targetX = 50, targetY = 36, x = targetX, y = targetY;
        host.document.addEventListener('pointermove', (event) => {
          targetX = event.clientX / host.innerWidth * 100;
          targetY = event.clientY / host.innerHeight * 100;
        }, { passive: true });
        const animate = () => {
          x += (targetX - x) * 0.075;
          y += (targetY - y) * 0.075;
          const app = host.document.querySelector('.stApp');
          if (app) {
            app.style.setProperty('--pointer-x', x.toFixed(2) + '%');
            app.style.setProperty('--pointer-y', y.toFixed(2) + '%');
          }
          host.requestAnimationFrame(animate);
        };
        host.requestAnimationFrame(animate);
      } catch (error) {
        // The dashboard remains usable if the browser blocks iframe access.
      }
    })();
    </script>""",
    height=0,
    scrolling=False,
)


@st.cache_resource
def get_model():
    return wc.load_model()


@st.cache_resource
def get_long_term_model(target):
    history = get_dataset()
    seasonal_x = calendar_date_features(history["date"])
    model = make_pipeline(StandardScaler(), LinearRegression())
    model.fit(seasonal_x, history[target])
    return model


def calendar_date_features(dates):
    dates = pd.DatetimeIndex(pd.to_datetime(dates))
    angle = 2 * np.pi * dates.dayofyear.to_numpy() / 365.25
    return pd.DataFrame({
        "year_sin": np.sin(angle), "year_cos": np.cos(angle),
        "year_sin_2": np.sin(2 * angle), "year_cos_2": np.cos(2 * angle),
    })


@st.cache_data
def get_dataset():
    return wc.load_dataset()


st.markdown(
    f'<div class="brandbar"><div class="brand"><span class="brand-mark">☀</span>Local Weather Forecasting</div>'
    f'<div class="location-pill">⌖ &nbsp;{t["city"]}</div></div>',
    unsafe_allow_html=True,
)
star_opacity = ".78" if is_dark else ".42"
secondary_star_opacity = ".56" if is_dark else ".30"
st.markdown(
    f"""<style>
    .stApp::before {{
        content:""; display:block!important; position:fixed; inset:0; z-index:0;
        pointer-events:none; opacity:{star_opacity};
        background-image:
            radial-gradient(2px 2px at 4% 12%,#fff 98%,transparent),
            radial-gradient(1.5px 1.5px at 12% 77%,#c9d7ff 98%,transparent),
            radial-gradient(2px 2px at 23% 42%,#fff 98%,transparent),
            radial-gradient(1px 1px at 34% 91%,#ffe6b0 98%,transparent),
            radial-gradient(2px 2px at 46% 18%,#d8e1ff 98%,transparent),
            radial-gradient(1.5px 1.5px at 57% 61%,#fff 98%,transparent),
            radial-gradient(2px 2px at 69% 35%,#d5ddff 98%,transparent),
            radial-gradient(1px 1px at 78% 84%,#ffe8bc 98%,transparent),
            radial-gradient(2px 2px at 89% 23%,#fff 98%,transparent),
            radial-gradient(1.5px 1.5px at 96% 69%,#c9d7ff 98%,transparent);
        background-size:360px 360px; animation:floating-stars-float 48s linear infinite,floating-stars-twinkle 4s ease-in-out infinite alternate;
    }}
    .stApp::after {{
        content:""; display:block; position:fixed; inset:0; z-index:0;
        pointer-events:none; opacity:{secondary_star_opacity};
        background-image:
            radial-gradient(1px 1px at 7% 52%,#fff 98%,transparent),
            radial-gradient(2px 2px at 18% 8%,#d5ddff 98%,transparent),
            radial-gradient(1.5px 1.5px at 29% 72%,#fff 98%,transparent),
            radial-gradient(1px 1px at 41% 33%,#ffe8bc 98%,transparent),
            radial-gradient(2px 2px at 53% 94%,#fff 98%,transparent),
            radial-gradient(1.5px 1.5px at 64% 13%,#c9d7ff 98%,transparent),
            radial-gradient(1px 1px at 76% 57%,#fff 98%,transparent),
            radial-gradient(2px 2px at 86% 31%,#d5ddff 98%,transparent),
            radial-gradient(1.5px 1.5px at 94% 88%,#ffe8bc 98%,transparent);
        background-size:470px 470px; animation:floating-stars-float 72s linear infinite reverse,floating-stars-twinkle 5.5s ease-in-out infinite alternate-reverse;
    }}
    .block-container {{ position:relative; z-index:1; }}
    @keyframes floating-stars-float {{ from {{ transform:translateY(18px); }} to {{ transform:translateY(-90px); }} }}
    @keyframes floating-stars-twinkle {{ from {{ filter:brightness(.72); }} to {{ filter:brightness(1.35); }} }}
    @media(prefers-reduced-motion:reduce) {{ .stApp::before,.stApp::after {{ animation:none!important; }} }}
    </style>""",
    unsafe_allow_html=True,
)

st.title(t["title"])
st.caption(t["subtitle"])
dataset = get_dataset()
selected_date = pd.Timestamp(st.date_input(
    "Choisir une date (historique ou future)",
    value=(pd.Timestamp.today().normalize() + pd.Timedelta(days=365)).date(),
    min_value=pd.Timestamp(dataset["date"].min()).date(),
    key="long_term_date",
))
variable_options = {
    "tmean": ("Temp. moyenne", "\u00b0C"),
    "tmax": ("Temp. max", "\u00b0C"),
    "tmin": ("Temp. min", "\u00b0C"),
    "precip": ("Precipitations", "mm"),
    "wind_max": ("Vent max", "km/h"),
}
selection_key = "selected_weather_target"
if selection_key not in st.session_state:
    st.session_state[selection_key] = "tmean"
condition_icons = {"Cold": "❄️", "Mild": "⛅", "Warm": "☀️", "Hot": "ðŸ”¥"}
category_names = {
    "Français": {"Cold": "Froid", "Mild": "Doux", "Warm": "Chaud", "Hot": "Très chaud"},
    "English": {"Cold": "Cold", "Mild": "Mild", "Warm": "Warm", "Hot": "Hot"},
    "العربية": {"Cold": "بارد", "Mild": "معتدل", "Warm": "دافئ", "Hot": "حار"},
}
weekday_names = {
    "Français": ["lun.", "mar.", "mer.", "jeu.", "ven.", "sam.", "dim."],
    "English": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
    "العربية": ["الإثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"],
}

def selected_icon(value):
    if st.session_state[selection_key] in ("tmean", "tmax", "tmin"):
        return condition_icons[wc.classify(float(value))]
    if st.session_state[selection_key] == "precip":
        return "\U0001F327\uFE0F" if float(value) >= 1 else "\u2600\uFE0F"
    return "\U0001F4A8"

main_col, side_col = st.columns([1.8, 1], gap="medium")
with main_col.container(border=True):
    st.caption("Choisis la variable a estimer")
    st.markdown("""
    <style>
    .stButton > button {
        border-radius: 999px !important;
        min-height: 44px !important;
        font-weight: 650 !important;
        transition: transform .16s ease, border-color .16s ease !important;
    }
    .stButton > button[kind="secondary"],
    .stButton > button[data-testid="stBaseButton-secondary"] {
        color: #e8eaff !important;
        background: #171b35 !important;
        border: 1px solid #343a62 !important;
    }
    .stButton > button[kind="primary"],
    .stButton > button[data-testid="stBaseButton-primary"] {
        color: #ffffff !important;
        background: linear-gradient(135deg, #5651e8, #3631b8) !important;
        border: 1px solid #8f91ff !important;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        border-color: #8f91ff !important;
    }
    </style>
    """, unsafe_allow_html=True)
    variable_buttons = st.columns(len(variable_options))
    for column, (key, (label, _)) in zip(variable_buttons, variable_options.items()):
        selected = key == st.session_state[selection_key]
        button_label = ("\u2713 " if selected else "") + label
        if column.button(button_label, key=f"weather_var_{key}",
                         type="primary" if selected else "secondary", use_container_width=True):
            st.session_state[selection_key] = key
    selected_variable = st.session_state[selection_key]
    variable_label, unit = variable_options[selected_variable]
    long_model = get_long_term_model(selected_variable)
    prediction = float(long_model.predict(calendar_date_features([selected_date]))[0])
    if selected_variable in ("precip", "wind_max"):
        prediction = max(0.0, prediction)
    prediction_date = source_date = selected_date
    observed = dataset.loc[dataset["date"].dt.normalize() == selected_date.normalize()]
    icon = selected_icon(prediction)
    temp_category = wc.classify(prediction) if selected_variable in ("tmean", "tmax", "tmin") else None
    city_line = f"{variable_label} estimee - {t['city']}"
    if temp_category:
        city_line += f" - {category_names[language][temp_category]}"
    st.markdown(
        f'<div class="hero"><div class="hero-date">{t["forecast_for"]} {prediction_date.strftime("%d/%m/%Y")}</div>'
        f'<div class="hero-temp">{prediction:.1f}<small>{unit}</small></div>'
        f'<div class="hero-city">{city_line}</div><div class="hero-icon">{icon}</div></div>',
        unsafe_allow_html=True,
    )
    if not observed.empty:
        st.metric("Valeur enregistree a cette date", f'{float(observed.iloc[0][selected_variable]):.1f} {unit}')
    else:
        st.caption("Pour une date future, la valeur estimee suit la tendance saisonniere historique.")

with side_col:
    recent = dataset[dataset["date"] < source_date].tail(6)
    rows = []
    for _, day in recent.iterrows():
        day_date = pd.Timestamp(day["date"])
        day_label = f'{weekday_names[language][day_date.weekday()]} {day_date.strftime("%d/%m")}'
        day_value = float(day[selected_variable])
        rows.append((day_label, selected_icon(day_value), day_value))
    rows.append(("Estimation", selected_icon(prediction), prediction))
    rows_html = "".join(
        f'<div class="day-row"><span>{day_name}</span><span class="day-icon">{day_icon}</span>'
        f'<span class="day-temp">{temperature:.1f} {unit}</span></div>' for day_name, day_icon, temperature in rows
    )
    st.markdown(
        f'<div class="panel"><div class="panel-title">{t["recent"]} - {variable_label}</div>'
        f'<div class="panel-sub">Valeurs historiques et estimation</div>{rows_html}</div>',
        unsafe_allow_html=True,
    )

monthly_variables = dataset.assign(month=dataset["date"].dt.month).groupby("month").mean(numeric_only=True)
monthly_values = monthly_variables[selected_variable]
st.markdown(f'<div class="section-label">Tendance saisonniere - {variable_label}</div>', unsafe_allow_html=True)
fig, ax = plt.subplots(figsize=(10, 3.4))
fig.patch.set_facecolor(palette["chart"])
ax.set_facecolor(palette["chart"])
ax.plot(monthly_values.index, monthly_values.values, color="#8f91ff", linewidth=2.7,
        marker="o", markersize=5, markerfacecolor=palette["chart"], markeredgewidth=2,
        label="Moyenne historique", zorder=3)
ax.scatter([prediction_date.month], [prediction], color="#ffb64d", s=85,
           label="Estimation", zorder=4)
ax.set_xticks(range(1, 13), ["Jan", "Fev", "Mar", "Avr", "Mai", "Juin", "Juil", "Aou", "Sep", "Oct", "Nov", "Dec"])
ax.set_ylabel(unit, color=palette["muted"])
ax.grid(axis="y", color=palette["grid"], linewidth=.8)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.spines["bottom"].set_color(palette["grid"])
ax.tick_params(colors=palette["muted"], length=0, pad=8)
ax.legend(frameon=False, loc="upper left", ncol=2, labelcolor=palette["muted"])
fig.tight_layout()
st.pyplot(fig, use_container_width=True)
plt.close(fig)
st.caption(f'{t["source"]} · {t["location"]}')

