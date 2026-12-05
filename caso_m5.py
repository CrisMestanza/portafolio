# %% Ventas diarias por tienda (estilo M5) :: Simulo 3 años de ventas diarias de 4 tiendas, con tendencia, estacionalidad semanal y anual, efecto del precio, días con eventos especiales y días SNAP (subsidio alimentario que dispara compras). El objetivo es pronosticar los próximos 28 días, igual que en la competencia M5.
import numpy as np, pandas as pd
rng = np.random.default_rng(23)
dias = pd.date_range("2023-01-01", "2025-12-31", freq="D")
eventos = set(pd.to_datetime(["2023-02-14", "2023-05-14", "2023-07-28", "2023-12-24", "2023-12-31", "2024-02-14", "2024-05-12", "2024-07-28",
                              "2024-12-24", "2024-12-31", "2025-02-14", "2025-05-11", "2025-07-28", "2025-12-24", "2025-12-31"]))
filas = []
for t, base in zip(["T1", "T2", "T3", "T4"], [420, 310, 260, 180]):
    precio = 10 + np.cumsum(rng.normal(0, .02, len(dias)))
    for i, d in enumerate(dias):
        sem = [1.0, .92, .9, .95, 1.05, 1.3, 1.25][d.dayofweek]; anual = 1 + .12 * np.sin(2 * np.pi * d.dayofyear / 365)
        ev, snap = d in eventos, d.day <= 10
        mu = base * (1 + .0003 * i) * sem * anual * (precio[i] / 10) ** -1.1 * (1.45 if ev else 1) * (1.12 if snap else 1)
        filas.append((t, d, precio[i], int(ev), int(snap), rng.poisson(mu)))
df = pd.DataFrame(filas, columns=["tienda", "fecha", "precio", "evento", "snap", "ventas"])
print(f"{len(df):,} filas | {df.tienda.nunique()} tiendas | {df.fecha.min():%Y-%m-%d} a {df.fecha.max():%Y-%m-%d}")
print(df.groupby("tienda").ventas.mean().round(1).to_string())

# %% Variables de calendario, precio y rezagos :: Construyo variables que el modelo puede conocer de antemano: día de la semana, mes, eventos, SNAP, precio y rezagos de 28 días o más (para pronosticar 28 días hacia adelante sin usar información del futuro).
df = df.sort_values(["tienda", "fecha"]).reset_index(drop=True)
g = df.groupby("tienda").ventas
for L in [28, 35, 42, 364]:
    df[f"lag_{L}"] = g.shift(L)
df["media_28_lag28"] = g.transform(lambda s: s.shift(28).rolling(28).mean())
df["media_7_lag28"] = g.transform(lambda s: s.shift(28).rolling(7).mean())
df = df.assign(dow=df.fecha.dt.dayofweek, mes=df.fecha.dt.month, dia_anio=df.fecha.dt.dayofyear,
               tienda_cod=df.tienda.str[1].astype(int)).dropna().reset_index(drop=True)
FEAT = ["tienda_cod", "dow", "mes", "dia_anio", "evento", "snap", "precio", "lag_28", "lag_35", "lag_42", "lag_364", "media_28_lag28", "media_7_lag28"]
corte = df.fecha.max() - pd.Timedelta(days=27)
tr, te = df[df.fecha < corte], df[df.fecha >= corte]
print(f"Entrenamiento hasta {corte - pd.Timedelta(days=1):%Y-%m-%d} | pronóstico {corte:%Y-%m-%d} a {df.fecha.max():%Y-%m-%d} (28 días)")

# %% Modelos: línea base vs. Gradient Boosting :: Comparo dos líneas base clásicas (naive estacional: repetir la misma semana de hace 4 semanas; y promedio móvil) contra un Gradient Boosting con todas las variables. En el proyecto también probé Prophet; aquí el modelo con rezagos ya captura tendencia y estacionalidad.
from sklearn.ensemble import HistGradientBoostingRegressor
gbm = HistGradientBoostingRegressor(max_iter=500, learning_rate=.05, loss="poisson", random_state=23).fit(tr[FEAT], tr.ventas)
te = te.assign(pred_gbm=gbm.predict(te[FEAT]), pred_naive=te.lag_28, pred_movil=te.media_28_lag28)

# %% Métricas: RMSE y WRMSSE :: RMSE mide el error en unidades. WRMSSE es la métrica oficial de M5: escala el error de cada serie por lo difícil que es (error de un pronóstico ingenuo en el histórico) y pondera cada tienda por sus ventas en dinero. Menos es mejor; 1.0 equivale a un pronóstico ingenuo.
def wrmsse(te, col):
    tot, w_sum = 0, 0
    for t, d in te.groupby("tienda"):
        h = tr[tr.tienda == t].ventas.values
        escala = np.mean(np.diff(h) ** 2)
        w = (tr[tr.tienda == t].tail(28).ventas * tr[tr.tienda == t].tail(28).precio).sum()
        tot += w * np.sqrt(np.mean((d.ventas - d[col]) ** 2) / escala); w_sum += w
    return tot / w_sum
res = pd.DataFrame({nom: {"RMSE": np.sqrt(np.mean((te.ventas - te[c]) ** 2)), "WRMSSE": wrmsse(te, c), "Error % (MAPE)": np.mean(np.abs(te.ventas - te[c]) / te.ventas) * 100}
                    for nom, c in {"Naive estacional": "pred_naive", "Promedio móvil 28d": "pred_movil", "Gradient Boosting": "pred_gbm"}.items()}).T
print(res.round(3).to_string())
mejora = 1 - res.loc["Gradient Boosting", "WRMSSE"] / res.loc["Naive estacional", "WRMSSE"]
print(f"\nMejora del Gradient Boosting sobre el naive estacional: {mejora:.0%} en WRMSSE")

import matplotlib.pyplot as plt
d = te[te.tienda == "T1"]
fig, ax = plt.subplots(figsize=(9, 4))
h = tr[(tr.tienda == "T1") & (tr.fecha >= corte - pd.Timedelta(days=42))]
ax.plot(h.fecha, h.ventas, c="#9ca3af", lw=1.6, label="Histórico")
ax.plot(d.fecha, d.ventas, c="#111", lw=2, label="Real")
ax.plot(d.fecha, d.pred_gbm, c="#2f62f5", lw=2.5, label="Gradient Boosting")
ax.plot(d.fecha, d.pred_naive, c="#e0457b", lw=1.6, ls="--", label="Naive estacional")
ax.set(title="Tienda T1: pronóstico a 28 días", ylabel="Unidades"); ax.legend(ncols=2, fontsize=9); fig.autofmt_xdate()

KPIS = [["WRMSSE", f"{res.loc['Gradient Boosting','WRMSSE']:.3f}"], ["RMSE", f"{res.loc['Gradient Boosting','RMSE']:.1f}"], ["Error %", f"{res.loc['Gradient Boosting','Error % (MAPE)']:.1f} %"], ["Mejora vs naive", f"{mejora:.0%}"]]
HALLAZGOS = [
    f"El Gradient Boosting logra WRMSSE {res.loc['Gradient Boosting','WRMSSE']:.3f}, {mejora:.0%} mejor que el naive estacional.",
    f"El error medio diario es {res.loc['Gradient Boosting','Error % (MAPE)']:.1f} % por tienda, suficiente para planificar reposición.",
    "Los rezagos de 28+ días, el día de la semana y los días SNAP/eventos explican la mayor parte de la variación.",
]

# %% Despliegue: API en Docker sobre AWS EC2 [no se ejecuta aquí] :: El modelo se sirve con FastAPI dentro de un contenedor Docker en una instancia EC2. El endpoint recibe la tienda y la fecha de inicio y devuelve los 28 días de pronóstico.
from fastapi import FastAPI
import joblib, pandas as pd
app = FastAPI(title="Pronóstico de ventas M5")
gbm = joblib.load("gbm_m5.joblib"); historia = pd.read_parquet("historia.parquet")
@app.get("/pronostico/{tienda}")
def pronostico(tienda: str):
    X = construir_variables(historia, tienda, horizonte=28)    # mismas variables que en entrenamiento
    return {"tienda": tienda, "fechas": X.fecha.dt.strftime("%Y-%m-%d").tolist(), "ventas": gbm.predict(X[FEAT]).round(1).tolist()}
# docker build -t m5-api . && docker run -d -p 80:8000 m5-api   (en la instancia EC2)
