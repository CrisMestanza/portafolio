# %% Modelo en producción y datos que cambian :: Entreno un modelo de riesgo con datos de referencia y simulo 24 semanas de producción. A partir de la semana 9 la población empieza a cambiar (más clientes jóvenes y con ingresos más bajos) y, desde la semana 13, también cambia la relación entre variables y resultado (concept drift). Eso es lo que pasa en la vida real y degrada el modelo en silencio.
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(13)
FEAT = ["edad", "ingreso", "uso_linea", "atrasos", "antig"]
def lote(n, semana):
    d = min(1.5, max(0, semana - 8) / 8)                          # intensidad del drift de datos
    c = max(0, semana - 12) / 12                                  # intensidad del concept drift
    df = pd.DataFrame({"edad": rng.normal(42 - 10 * d, 11, n), "ingreso": rng.lognormal(7.7 - .35 * d, .5, n),
                       "uso_linea": rng.beta(2 + 2 * d, 3, n), "atrasos": rng.poisson(.4 + .4 * d, n), "antig": rng.exponential(5, n)})
    z = (-2 + 2.2 * df.uso_linea + (.8 - .7 * c) * df.atrasos - .5 * np.log(df.ingreso / 2000)
         - .02 * (df.edad - 40) + 2.2 * c * (df.edad < 30))
    df["y"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return df
ref, hold = lote(12000, 0), lote(3000, 0)
modelo_v1 = HGB(max_iter=250, learning_rate=.05, random_state=13).fit(ref[FEAT], ref.y)
print(f"Modelo v1 entrenado con {len(ref):,} registros | AUC en validación {roc_auc_score(hold.y, modelo_v1.predict_proba(hold[FEAT])[:, 1]):.3f}")

# %% Métricas de drift: PSI y KS :: Cada semana comparo los datos de producción contra los de referencia. PSI mide cuánto cambió la distribución de cada variable y del score; KS prueba si las distribuciones son distintas. Cuando llegan las etiquetas (si el cliente realmente cayó), mido el AUC real.
from scipy.stats import ks_2samp
def psi(r, a, b=10):
    q = np.unique(np.quantile(r, np.linspace(0, 1, b + 1))); q[0], q[-1] = -np.inf, np.inf
    pr = np.histogram(r, q)[0] / len(r) + 1e-6; pa = np.histogram(a, q)[0] / len(a) + 1e-6
    return float(np.sum((pa - pr) * np.log(pa / pr)))
REGLA_PSI, REGLA_AUC = .25, .05
auc_ref = roc_auc_score(hold.y, modelo_v1.predict_proba(hold[FEAT])[:, 1])     # AUC fuera de muestra, no el de entrenamiento

# %% Monitoreo semanal con reentrenamiento automático :: Regla de alerta: PSI de alguna variable o del score > 0.25, o caída de AUC mayor a 0.05 respecto a la referencia. Si se dispara, reentreno con las últimas 4 semanas, registro la nueva versión y la paso a producción. Comparo contra no hacer nada.
semanas, historial, modelo, ref_act, version = [], [], modelo_v1, ref, 1
for s in range(1, 25):
    b = lote(3000, s); historial.append(b)
    p_act, p_v1 = modelo.predict_proba(b[FEAT])[:, 1], modelo_v1.predict_proba(b[FEAT])[:, 1]
    psis = {f: psi(ref_act[f], b[f]) for f in FEAT}
    psi_score = psi(modelo.predict_proba(ref_act[FEAT])[:, 1], p_act)
    auc_act, auc_v1 = roc_auc_score(b.y, p_act), roc_auc_score(b.y, p_v1)
    alerta = max(psis.values()) > REGLA_PSI or psi_score > REGLA_PSI or auc_ref - auc_act > REGLA_AUC
    semanas.append(dict(semana=s, version=f"v{version}", psi_max=max(psis, key=psis.get), psi=max(psis.values()), psi_score=psi_score,
                        ks_p=ks_2samp(ref_act.edad, b.edad).pvalue, auc_monitoreado=auc_act, auc_sin_reentrenar=auc_v1, alerta=alerta))
    if alerta:
        nuevo = pd.concat(historial[-4:]).sample(frac=1, random_state=s); version += 1
        ent, val = nuevo.iloc[:-2000], nuevo.iloc[-2000:]
        modelo = HGB(max_iter=250, learning_rate=.05, random_state=13).fit(ent[FEAT], ent.y)
        ref_act = ent; auc_ref = roc_auc_score(val.y, modelo.predict_proba(val[FEAT])[:, 1])
mon = pd.DataFrame(semanas)
print(mon.drop(columns="ks_p").round(3).to_string(index=False))
sem_ks = mon[mon.ks_p < .01].semana.min()
print(f"\nTest KS sobre la edad: p-valor < 0.01 desde la semana {sem_ks}, confirma que la distribución cambió.")
print(f"\nReentrenamientos disparados: {version - 1} (semanas {', '.join(str(s) for s in mon[mon.alerta].semana)})")

# %% Resultado del monitoreo :: Comparo el AUC promedio de las últimas 8 semanas con y sin reentrenamiento automático.
ult = mon.tail(8)
print(f"AUC últimas 8 semanas -> sin reentrenar {ult.auc_sin_reentrenar.mean():.3f} | con monitoreo {ult.auc_monitoreado.mean():.3f}")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(mon.semana, mon.auc_sin_reentrenar, lw=2.2, label="Sin reentrenar (v1)", c="#e0457b")
ax[0].plot(mon.semana, mon.auc_monitoreado, lw=2.5, label="Con monitoreo", c="#2f62f5")
for s in mon[mon.alerta].semana: ax[0].axvline(s, ls=":", c="#9ca3af")
ax[0].set(title="AUC semanal en producción", xlabel="Semana"); ax[0].legend()
ax[1].bar(mon.semana, mon.psi, color=np.where(mon.psi > REGLA_PSI, "#e0457b", "#10a37f")); ax[1].axhline(REGLA_PSI, ls="--", c="#111")
ax[1].set(title="PSI máximo por semana (umbral 0.25)", xlabel="Semana")

nre = version - 1; primera = int(mon[mon.alerta].semana.min()) if nre else None
KPIS = [["AUC sin reentrenar", f"{ult.auc_sin_reentrenar.mean():.3f}"], ["AUC con monitoreo", f"{ult.auc_monitoreado.mean():.3f}"], ["Reentrenamientos", str(nre)], ["Primera alerta", f"semana {primera}" if nre else "—"]]
HALLAZGOS = [
    f"El drift se detectó en la semana {primera}, antes de que el AUC se desplomara: el PSI avisa aunque todavía no lleguen las etiquetas." if nre else "No se disparó ninguna alerta.",
    f"Sin reentrenar, el AUC promedio de las últimas 8 semanas cae a {ult.auc_sin_reentrenar.mean():.3f}; con monitoreo y reentrenamiento automático se mantiene en {ult.auc_monitoreado.mean():.3f}.",
    f"Se generaron {nre} versiones nuevas del modelo, cada una registrada con sus métricas (en producción, en MLflow Model Registry).",
]

# %% Registro de versiones con MLflow [no se ejecuta aquí] :: Así queda en producción: cada reentrenamiento registra parámetros, métricas y modelo en MLflow Model Registry, y la API en Docker sobre AWS EC2 siempre carga la versión marcada como "Production".
import mlflow, mlflow.sklearn
from mlflow.tracking import MlflowClient
mlflow.set_tracking_uri("http://mlflow.interno:5000")
with mlflow.start_run(run_name=f"reentreno_semana_{s}"):
    mlflow.log_params({"ventana_semanas": 4, "max_iter": 250, "lr": .05})
    mlflow.log_metrics({"auc_ref": auc_ref, "psi_max": float(mon.psi.iloc[-1])})
    info = mlflow.sklearn.log_model(modelo, "modelo", registered_model_name="riesgo_clientes")
MlflowClient().transition_model_version_stage("riesgo_clientes", info.registered_model_version, "Production")
# En la API:  modelo = mlflow.pyfunc.load_model("models:/riesgo_clientes/Production")
