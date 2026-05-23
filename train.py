# ============================================================
# TRAIN.PY — TRAIN MODEL & SAVE
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import joblib
import os

from sqlalchemy import create_engine
from dotenv import load_dotenv

from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_absolute_percentage_error
)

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
# GET DATA
# ============================================================

query = """
SELECT waktu, temperature, humidity, gasMQ7, gasMQ135
FROM sensor_data_interval
ORDER BY waktu DESC
LIMIT 5000
"""

df = pd.read_sql(query, engine)

print(f"✅ Data berhasil diambil: {len(df)} baris")

# ============================================================
# CHECK 0 VALUE & NaN
# ============================================================

cols = [
    "temperature",
    "humidity",
    "gasMQ7",
    "gasMQ135"
]

print("\n📊 CEK NILAI 0 PER KOLOM")
print("=" * 50)

for col in cols:

    jumlah_nol = (df[col] == 0).sum()

    persen = (jumlah_nol / len(df)) * 100

    status = (
        "🟢 Aman"
        if persen == 0 else
        "🟡 Wajar"
        if persen <= 5 else
        "🔴 Banyak!"
    )

    print(
        f"{col:15s} → "
        f"{jumlah_nol:4d} nilai 0 "
        f"({persen:.2f}%) "
        f"{status}"
    )

# ============================================================
# PREPROCESSING
# ============================================================

def preprocess(df):

    df = df.copy()

    df["waktu"] = pd.to_datetime(
        df["waktu"],
        errors="coerce"
    )

    df = df.dropna(subset=["waktu"])

    df = df.sort_values("waktu").reset_index(drop=True)

    # GANTI 0 JADI NaN
    for col in cols:
        df[col] = df[col].replace(0, np.nan)

    # HAPUS HARI BURUK
    df["tanggal"] = df["waktu"].dt.date

    persen_nan = df.groupby("tanggal")[cols].apply(
        lambda x: (x.isna().sum() / len(x)) * 100
    )

    hari_buruk = persen_nan[
        persen_nan.max(axis=1) > 5
    ].index.tolist()

    df = df[
        ~df["tanggal"].isin(hari_buruk)
    ]

    # DROP NaN KECIL
    sebelum = len(df)

    df = df.dropna()

    print(
        f"🧹 Sisa NaN kecil di-drop: "
        f"{sebelum - len(df)} baris"
    )

    # HAPUS OUTLIER
    sebelum = len(df)

    df = df[
        (df["temperature"].between(20, 40)) &
        (df["humidity"].between(40, 100)) &
        (df["gasMQ7"].between(0, 50)) &
        (df["gasMQ135"].between(200, 2000))
    ]

    print(
        f"🧹 Outlier di-drop: "
        f"{sebelum - len(df)} baris"
    )

    print(f"✅ Data bersih final: {len(df)} baris")

    return df


df = preprocess(df)

# ============================================================
# CORRELATION
# ============================================================

label_map = {
    "temperature": "Suhu (°C)",
    "humidity": "Humidity (%)",
    "gasMQ7": "CO / MQ-7",
    "gasMQ135": "CO₂ / MQ-135",
}

corr = df[cols].corr()

print("\n📌 Ringkasan Korelasi")
print("=" * 50)

for i in range(len(cols)):

    for j in range(i + 1, len(cols)):

        val = corr.iloc[i, j]

        strength = (
            "Sangat Kuat" if abs(val) >= 0.8 else
            "Kuat" if abs(val) >= 0.6 else
            "Sedang" if abs(val) >= 0.4 else
            "Lemah" if abs(val) >= 0.2 else
            "Sangat Lemah"
        )

        arah = (
            "positif ↑↑"
            if val > 0
            else "negatif ↑↓"
        )

        print(
            f"{label_map[cols[i]]:15s} ↔ "
            f"{label_map[cols[j]]:15s} : "
            f"{val:+.3f} ({strength}, {arah})"
        )

# ============================================================
# FEATURE ENGINEERING
# ============================================================

df["jam"] = df["waktu"].dt.hour
df["hari"] = df["waktu"].dt.dayofweek

df["sin_jam"] = np.sin(2 * np.pi * df["jam"] / 24)
df["cos_jam"] = np.cos(2 * np.pi * df["jam"] / 24)

df["sin_hari"] = np.sin(2 * np.pi * df["hari"] / 7)
df["cos_hari"] = np.cos(2 * np.pi * df["hari"] / 7)

# TEMP LAG
for i in range(1, 7):
    df[f"temp_lag_{i}"] = df["temperature"].shift(i)

# OTHER LAG
for i in range(1, 4):

    df[f"hum_lag_{i}"] = df["humidity"].shift(i)

    df[f"mq7_lag_{i}"] = df["gasMQ7"].shift(i)

    df[f"mq135_lag_{i}"] = df["gasMQ135"].shift(i)

# ROLLING
df["rolling_mean_3"] = (
    df["temperature"]
    .shift(1)
    .rolling(3)
    .mean()
)

df["rolling_mean_6"] = (
    df["temperature"]
    .shift(1)
    .rolling(6)
    .mean()
)

df = df.dropna().reset_index(drop=True)

# ============================================================
# TRAIN TEST SPLIT
# ============================================================

split = int(len(df) * 0.7)

train = df.iloc[:split]

test = df.iloc[split:]

features = [
    "sin_jam",
    "cos_jam",
    "sin_hari",
    "cos_hari",

    "temp_lag_1",
    "temp_lag_2",
    "temp_lag_3",
    "temp_lag_4",
    "temp_lag_5",
    "temp_lag_6",

    "hum_lag_1",
    "hum_lag_2",
    "hum_lag_3",

    "mq7_lag_1",
    "mq7_lag_2",
    "mq7_lag_3",

    "mq135_lag_1",
    "mq135_lag_2",
    "mq135_lag_3",

    "rolling_mean_3",
    "rolling_mean_6"
]

target_cols = [
    "temperature",
    "humidity",
    "gasMQ7",
    "gasMQ135"
]

target_names = [
    "Temperature (°C)",
    "Humidity (%)",
    "CO (ppm)",
    "CO₂ (ppm)"
]

X_train = train[features]
X_test = test[features]

y_train = train[target_cols]
y_test = test[target_cols]

# ============================================================
# TRAIN MODEL
# ============================================================

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\n✅ Model selesai ditraining")

# ============================================================
# EVALUATION
# ============================================================

print("\n" + "=" * 50)

for idx, (col, name) in enumerate(
    zip(target_cols, target_names)
):

    actual = y_test[col]

    pred = y_pred[:, idx]

    mae = mean_absolute_error(actual, pred)

    rmse = np.sqrt(
        mean_squared_error(actual, pred)
    )

    r2 = r2_score(actual, pred)

    mape = (
        mean_absolute_percentage_error(
            actual.replace(0, 0.0001),
            pred
        ) * 100
    )

    print(f"\n=== EVALUASI {name} ===")

    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R²   : {r2:.4f}")
    print(f"MAPE : {mape:.4f}%")

# ============================================================
# SAVE MODEL
# ============================================================

os.makedirs(
    os.path.join(BASE_DIR, "models"),
    exist_ok=True
)

joblib.dump(
    model,
    os.path.join(BASE_DIR, "models", "model_lr.pkl")
)

joblib.dump(
    features,
    os.path.join(BASE_DIR, "models", "features.pkl")
)

joblib.dump(
    df[
        [
            "waktu",
            "temperature",
            "humidity",
            "gasMQ7",
            "gasMQ135"
        ]
    ].tail(200),

    os.path.join(BASE_DIR, "models", "last_data.pkl")
)

print("\n✅ Model berhasil disimpan")
print("📁 models/model_lr.pkl")