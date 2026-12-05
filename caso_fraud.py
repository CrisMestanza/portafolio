# %% Datos de transacciones :: Simulo 80 000 transacciones con tarjeta, de las cuales solo ~0.6 % son fraude. Las fraudulentas tienden a ser de montos altos, de madrugada, lejos del domicilio, desde dispositivos nuevos y con varios intentos seguidos.
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
rng = np.random.default_rng(3)
n = 80000
df = pd.DataFrame({
    "monto": np.round(rng.lognormal(3.8, 1.0, n), 2),
    "hora": rng.integers(0, 24, n),
    "distancia_km": np.round(rng.exponential(8, n), 1),
    "intentos_1h": rng.poisson(.3, n),
    "dispositivo_nuevo": rng.binomial(1, .08, n),
    "comercio_riesgo": rng.binomial(1, .1, n),
    "internacional": rng.binomial(1, .05, n),
})
noche = df.hora.isin([0, 1, 2, 3, 4])
z = (-10.2 + .75 * np.log1p(df.monto) + 1.8 * noche + .03 * df.distancia_km + 1.2 * df.intentos_1h
     + 2.2 * df.dispositivo_nuevo + 1.4 * df.comercio_riesgo + 1.6 * df.internacional
     + 1.5 * (df.dispositivo_nuevo & df.internacional) + 1.0 * (noche & (df.monto > 300)))
df["fraude"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
print(f"{n:,} transacciones | fraudes: {df.fraude.sum():,} ({df.fraude.mean():.2%})")
X, y = df.drop(columns="fraude"), df.fraude
Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=.4, stratify=y, random_state=3)
Xval, Xte, yval, yte = train_test_split(Xtmp, ytmp, test_size=.5, stratify=ytmp, random_state=3)

# %% SMOTE implementado desde cero :: SMOTE crea fraudes sintéticos interpolando entre un fraude real y uno de sus vecinos más cercanos. Lo implemento con NearestNeighbors para que se vea qué hace (en producción uso imbalanced-learn). Solo se aplica al entrenamiento, nunca a validación ni test.
from sklearn.neighbors import NearestNeighbors
def smote(X, y, ratio=.1, k=5, seed=0):
    r = np.random.default_rng(seed)
    Xm = X[y == 1].to_numpy(float)
    n_new = int(ratio * (y == 0).sum()) - len(Xm)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Xm)
    _, idx = nn.kneighbors(Xm)
    base = r.integers(0, len(Xm), n_new)
    vec = idx[base, r.integers(1, k + 1, n_new)]
    nuevos = Xm[base] + r.random((n_new, 1)) * (Xm[vec] - Xm[base])
    Xs = pd.concat([X, pd.DataFrame(nuevos, columns=X.columns)], ignore_index=True)
    ys = pd.concat([y, pd.Series(np.ones(n_new, int))], ignore_index=True)
    return Xs, ys
Xs, ys = smote(Xtr, ytr)
print(f"Entrenamiento original: {ytr.mean():.2%} fraude -> con SMOTE: {ys.mean():.2%} fraude ({len(ys)-len(ytr):,} sintéticos)")

# %% Tres estrategias frente al desbalance :: Entreno el mismo Gradient Boosting (equivalente a XGBoost) sin balancear, con pesos por clase y con SMOTE. Con datos tan desbalanceados el AUC engaña; la métrica que manda es el PR-AUC (precisión vs. recall).
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import average_precision_score, roc_auc_score
kw = dict(max_iter=300, learning_rate=.06, random_state=3)
modelos = {"Sin balancear": HGB(**kw).fit(Xtr, ytr),
           "Pesos por clase": HGB(class_weight="balanced", **kw).fit(Xtr, ytr),
           "SMOTE": HGB(**kw).fit(Xs, ys)}
res = pd.DataFrame({k: {"ROC-AUC": roc_auc_score(yval, m.predict_proba(Xval)[:, 1]),
                        "PR-AUC": average_precision_score(yval, m.predict_proba(Xval)[:, 1])} for k, m in modelos.items()}).T
print(res.round(3).to_string())
mejor = res["PR-AUC"].idxmax(); modelo = modelos[mejor]
print(f"\nElegido por PR-AUC en validación: {mejor}")

# %% Umbral según el costo del error :: Un fraude no detectado cuesta su monto; bloquear una compra legítima cuesta ~S/ 8 (atención al cliente y fricción). Elijo el umbral que minimiza el costo total en validación y lo confirmo en test.
COSTO_FP = 8.0
def costo(y, p, m, u):
    fn = (p < u) & (y == 1); fp = (p >= u) & (y == 0)
    return m[fn].sum() + COSTO_FP * fp.sum()
pv = modelo.predict_proba(Xval)[:, 1]
us = np.linspace(.01, .95, 95)
cs = [costo(yval.values, pv, Xval.monto.values, u) for u in us]
u_opt = us[int(np.argmin(cs))]
pt = modelo.predict_proba(Xte)[:, 1]; yt = yte.values; mt = Xte.monto.values
pred = pt >= u_opt
prec, rec = yt[pred].mean(), pred[yt == 1].mean()
sin_modelo = mt[yt == 1].sum(); con_modelo = costo(yt, pt, mt, u_opt)
print(f"Umbral óptimo: {u_opt:.2f}")
print(f"Test -> precisión {prec:.1%} | recall {rec:.1%} | alertas {pred.sum():,} de {len(pt):,} transacciones")
print(f"Costo sin modelo (todo fraude pasa): S/ {sin_modelo:,.0f}")
print(f"Costo con modelo: S/ {con_modelo:,.0f}  -> ahorro {1 - con_modelo/sin_modelo:.1%}")
print(f"Monto de fraude detectado: {mt[(yt==1)&pred].sum()/sin_modelo:.1%} del total")
PR_AUC = average_precision_score(yte, pt)

import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(us, np.array(cs) / 1000, lw=2.5); ax[0].axvline(u_opt, ls="--", c="#e0457b")
ax[0].set(title="Costo total según el umbral", xlabel="Umbral", ylabel="Costo (miles S/)")
pr, rc, _ = precision_recall_curve(yte, pt)
ax[1].plot(rc, pr, lw=2.5); ax[1].scatter([rec], [prec], c="#e0457b", zorder=3, label="Umbral elegido")
ax[1].set(title=f"Precisión vs. recall (PR-AUC {PR_AUC:.2f})", xlabel="Recall", ylabel="Precisión"); ax[1].legend()

KPIS = [["PR-AUC test", f"{PR_AUC:.2f}"], ["Recall", f"{rec:.0%}"], ["Precisión", f"{prec:.0%}"], ["Ahorro", f"{1-con_modelo/sin_modelo:.0%}"]]
HALLAZGOS = [
    f"Con solo {df.fraude.mean():.2%} de fraudes, el PR-AUC es la métrica útil: la mejor estrategia fue «{mejor}» (PR-AUC {res.loc[mejor,'PR-AUC']:.3f} en validación).",
    f"Elegir el umbral por costo ({u_opt:.2f}) detecta el {rec:.0%} de los fraudes con {prec:.0%} de precisión.",
    f"El costo esperado baja un {1-con_modelo/sin_modelo:.0%} frente a no tener modelo, porque se priorizan los fraudes de mayor monto.",
    ("SMOTE no mejoró el PR-AUC en este caso: los fraudes sintéticos añadieron ruido; con Gradient Boosting basta ajustar bien el umbral." if mejor != "SMOTE" else "SMOTE fue la mejor estrategia: los fraudes sintéticos ayudaron al modelo a ver más ejemplos de la clase minoritaria."),
]

# %% Servicio de scoring con FastAPI [no se ejecuta aquí] :: Así expongo el modelo como API REST dentro de un contenedor Docker para puntuar transacciones casi en tiempo real. Este bloque no se ejecuta en la demo porque necesita un servidor.
# app.py
from fastapi import FastAPI
from pydantic import BaseModel
import joblib, pandas as pd

app = FastAPI(title="Scoring de fraude")
modelo = joblib.load("modelo_fraude.joblib")
UMBRAL = 0.35  # umbral elegido por costo

class Transaccion(BaseModel):
    monto: float; hora: int; distancia_km: float; intentos_1h: int
    dispositivo_nuevo: int; comercio_riesgo: int; internacional: int

@app.post("/score")
def score(t: Transaccion):
    p = float(modelo.predict_proba(pd.DataFrame([t.model_dump()]))[0, 1])
    return {"prob_fraude": round(p, 4), "bloquear": p >= UMBRAL}

# Dockerfile:  FROM python:3.11-slim / COPY . /app / RUN pip install -r requirements.txt
#              CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
