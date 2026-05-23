import pandas as pd
import numpy as np
import os
import joblib
import pytz

from sqlalchemy import create_engine, text
from dotenv import load_dotenv

# ============================================================
# LOAD ENV
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

load_dotenv(os.path.join(BASE_DIR, ".env"))

DB_USER = os.getenv("DB_USER")
DB_PASS = os.getenv("DB_PASS")
DB_NAME = os.getenv("DB_NAME")
DB_HOST = os.getenv("DB_HOST")
DB_PORT = os.getenv("DB_PORT")

# ============================================================
# DATABASE CONNECTION
# ============================================================

engine = create_engine(
    f"mysql+pymysql://{DB_USER}:{DB_PASS}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
)

# ============================================================
# AQI CALCULATION
# ============================================================

def get_aqi_co(co_ppm):
    if co_ppm < 3.5:
        return "Excellent", "#00e400"
    elif co_ppm < 8.7:
        return "Good", "#92d050"
    elif co_ppm < 30:
        return "Moderate", "#ffff00"
    elif co_ppm < 87:
        return "Poor", "#ff7e00"
    else:
        return "Hazardous", "#ff0000"


def get_aqi_co2(co2_ppm):
    if co2_ppm < 600:
        return "Excellent", "#00e400"
    elif co2_ppm < 1000:
        return "Good", "#92d050"
    elif co2_ppm < 1500:
        return "Moderate", "#ffff00"
    elif co2_ppm < 2000:
        return "Poor", "#ff7e00"
    else:
        return "Very Poor", "#ff0000"


def overall_aqi(co_ppm, co2_ppm):

    ranking = [
        "Excellent",
        "Good",
        "Moderate",
        "Poor",
        "Very Poor",
        "Hazardous"
    ]

    co_cat, _ = get_aqi_co(co_ppm)
    co2_cat, _ = get_aqi_co2(co2_ppm)

    worst = max(co_cat, co2_cat, key=lambda x: ranking.index(x))

    colors = {
        "Excellent": "#00e400",
        "Good": "#92d050",
        "Moderate": "#ffff00",
        "Poor": "#ff7e00",
        "Very Poor": "#ff0000",
        "Hazardous": "#7e0023"
    }

    return worst, colors[worst]

# ============================================================
# LOAD MODEL
# ============================================================

model = joblib.load(
    os.path.join(BASE_DIR, "models", "model_lr.pkl")
)

features = joblib.load(
    os.path.join(BASE_DIR, "models", "features.pkl")
)

# ============================================================
# GET LATEST DATA
# ============================================================

query = """
SELECT waktu, temperature, humidity, gasMQ7, gasMQ135
FROM sensor_data_interval
ORDER BY waktu DESC
LIMIT 20
"""

df_last = pd.read_sql(query, engine)

df_last = df_last.sort_values("waktu").reset_index(drop=True)

# ============================================================
# TIMEZONE
# ============================================================

tz = pytz.timezone("Asia/Jakarta")

current_time = pd.Timestamp.now(tz=tz).floor("5min")

created_time = pd.Timestamp.now(tz=tz)

# ============================================================
# PREDICTION CONFIG
# ============================================================

FUTURE_STEPS = 288

lag_temp = list(df_last["temperature"].iloc[-6:])
lag_hum = list(df_last["humidity"].iloc[-3:])
lag_mq7 = list(df_last["gasMQ7"].iloc[-3:])
lag_mq135 = list(df_last["gasMQ135"].iloc[-3:])

future_rows = []

# ============================================================
# GENERATE PREDICTION
# ============================================================

for i in range(FUTURE_STEPS):

    predict_time = current_time + pd.Timedelta(minutes=5 * i)

    jam = predict_time.hour
    hari = predict_time.dayofweek

    X_pred = pd.DataFrame([{
        "sin_jam": np.sin(2 * np.pi * jam / 24),
        "cos_jam": np.cos(2 * np.pi * jam / 24),

        "sin_hari": np.sin(2 * np.pi * hari / 7),
        "cos_hari": np.cos(2 * np.pi * hari / 7),

        "temp_lag_1": lag_temp[-1],
        "temp_lag_2": lag_temp[-2],
        "temp_lag_3": lag_temp[-3],
        "temp_lag_4": lag_temp[-4],
        "temp_lag_5": lag_temp[-5],
        "temp_lag_6": lag_temp[-6],

        "hum_lag_1": lag_hum[-1],
        "hum_lag_2": lag_hum[-2],
        "hum_lag_3": lag_hum[-3],

        "mq7_lag_1": lag_mq7[-1],
        "mq7_lag_2": lag_mq7[-2],
        "mq7_lag_3": lag_mq7[-3],

        "mq135_lag_1": lag_mq135[-1],
        "mq135_lag_2": lag_mq135[-2],
        "mq135_lag_3": lag_mq135[-3],

        "rolling_mean_3": np.mean(lag_temp[-3:]),
        "rolling_mean_6": np.mean(lag_temp[-6:])
    }])

    t, h, m7, m135 = model.predict(X_pred)[0]

    # CLAMP VALUE
    t = float(np.clip(t, 20, 40))
    h = float(np.clip(h, 40, 100))
    m7 = float(np.clip(m7, 0, 50))
    m135 = float(np.clip(m135, 200, 2000))

    # AQI
    aqi_label, aqi_color = overall_aqi(m7, m135)

    # SAVE ROW
    future_rows.append({
        "waktu": predict_time,
        "temperature": round(t, 2),
        "humidity": round(h, 2),
        "gasMQ7": round(m7, 2),
        "gasMQ135": round(m135, 2),
        "aqi_label": aqi_label,
        "aqi_color": aqi_color,
        "created_at": created_time
    })

    # UPDATE LAG
    lag_temp = (lag_temp + [t])[-6:]
    lag_hum = (lag_hum + [h])[-3:]
    lag_mq7 = (lag_mq7 + [m7])[-3:]
    lag_mq135 = (lag_mq135 + [m135])[-3:]

# ============================================================
# SAVE TO DATABASE
# ============================================================

df_future = pd.DataFrame(future_rows)

# DELETE FUTURE PREDICTIONS
with engine.begin() as conn:
    conn.execute(text("""
        DELETE FROM predictions
        WHERE waktu >= NOW()
    """))

# INSERT NEW PREDICTIONS
df_future.to_sql(
    "predictions",
    engine,
    if_exists="append",
    index=False
)

print(f"✅ {len(df_future)} predictions saved")