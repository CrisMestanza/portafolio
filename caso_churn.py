# %% Datos de clientes bancarios :: Simulo 25 000 clientes con su comportamiento de los últimos meses: antigüedad, saldo, productos, transacciones, caída de uso, uso de la app y reclamos. La fuga (cancelar productos en los próximos 3 meses) depende sobre todo de la caída de transacciones, los reclamos y el poco uso digital.
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
rng = np.random.default_rng(11)
n = 25000
df = pd.DataFrame({
    "antiguedad_meses": rng.integers(1, 180, n),
    "saldo_promedio": np.round(rng.lognormal(7.5, 1.1, n), 0),
    "n_productos": rng.choice([1, 2, 3, 4], n, p=[.42, .33, .18, .07]),
    "trx_mes": rng.poisson(14, n),
    "var_trx_3m": np.round(rng.normal(0, .25, n), 3),
    "logins_app_mes": rng.poisson(6, n) * rng.binomial(1, .75, n),
    "reclamos_6m": rng.poisson(.3, n),
    "edad": rng.integers(18, 75, n),
    "segmento": rng.choice(["masivo", "preferente", "pyme"], n, p=[.7, .2, .1]),
})
z = (-1.9 + 2.4 * (df.var_trx_3m < -.2) - 1.5 * df.var_trx_3m + .7 * df.reclamos_6m
     + 1.3 * ((df.reclamos_6m > 0) & (df.logins_app_mes == 0))          # reclamo sin canal digital
     - .12 * df.logins_app_mes - .5 * (df.n_productos - 1) + 1.1 * (df.antiguedad_meses < 12)
     + 1.0 * (df.trx_mes < 5) - .15 * np.log1p(df.saldo_promedio / 1000)
     + df.segmento.map({"masivo": .3, "preferente": -.5, "pyme": 0}))
df["fuga"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
print(f"{n:,} clientes | tasa de fuga {df.fuga.mean():.1%}")
X = pd.get_dummies(df.drop(columns="fuga"), dtype=float); y = df.fuga
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.3, stratify=y, random_state=11)

# %% Línea base vs. Gradient Boosting :: Comparo una regresión logística (línea base) contra un Gradient Boosting con pesos por clase para compensar que solo una minoría se fuga. En el proyecto original usé XGBoost; aquí uso HistGradientBoosting de scikit-learn, que es el mismo tipo de modelo.
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
base = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")).fit(Xtr, ytr)
gbm = HistGradientBoostingClassifier(max_iter=400, learning_rate=.05, max_leaf_nodes=31, class_weight="balanced", random_state=11).fit(Xtr, ytr)
p_base, p = base.predict_proba(Xte)[:, 1], gbm.predict_proba(Xte)[:, 1]
auc_b, auc = roc_auc_score(yte, p_base), roc_auc_score(yte, p)
print(f"Regresión logística  AUC {auc_b:.3f} | PR-AUC {average_precision_score(yte, p_base):.3f}")
print(f"Gradient Boosting    AUC {auc:.3f} | PR-AUC {average_precision_score(yte, p):.3f}")

# %% Decisión de negocio: ¿a quién llamar? :: Retención puede contactar al 20 % de la cartera por mes. Ordeno por probabilidad de fuga y mido cuántos de los que realmente se iban quedan dentro de ese 20 % (recall) y cuánto mejor es que elegir al azar (lift).
orden = np.argsort(-p); k = int(.2 * len(p))
cap = yte.values[orden][:k]
recall20, prec20 = cap.sum() / yte.sum(), cap.mean()
dec = pd.DataFrame({"y": yte.values[orden], "dec": np.arange(len(p)) * 10 // len(p) + 1}).groupby("dec").y.agg(["mean", "sum"])
dec["lift"] = dec["mean"] / yte.mean()
dec["captura_acum"] = dec["sum"].cumsum() / yte.sum()
print(f"Contactando al 20 % con mayor riesgo: se captura el {recall20:.1%} de las fugas (precisión {prec20:.1%})")
print(f"Lift del primer decil: {dec.lift.iloc[0]:.2f}x frente a elegir al azar\n")
print(dec.rename(columns={"mean": "tasa_fuga", "sum": "fugas"}).round(3).to_string())

# %% ¿Qué impulsa la fuga? (interpretabilidad) :: En el proyecto usé SHAP; aquí mido la importancia por permutación, que responde lo mismo para el negocio: cuánto empeora el AUC si "desordeno" cada variable. También reviso la dirección del efecto comparando tasas de fuga.
from sklearn.inspection import permutation_importance
pi = permutation_importance(gbm, Xte, yte, scoring="roc_auc", n_repeats=5, random_state=11, n_jobs=1)
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
print("Caída de AUC al permutar cada variable:")
print(imp.head(8).round(4).to_string())
t = df.assign(cae_uso=df.var_trx_3m < -.2, sin_app=df.logins_app_mes == 0, con_reclamo=df.reclamos_6m > 0)
print(f"\nFuga si las transacciones cayeron >20 %: {t[t.cae_uso].fuga.mean():.1%} vs {t[~t.cae_uso].fuga.mean():.1%}")
print(f"Fuga sin uso de la app: {t[t.sin_app].fuga.mean():.1%} vs {t[~t.sin_app].fuga.mean():.1%}")
print(f"Fuga con algún reclamo: {t[t.con_reclamo].fuga.mean():.1%} vs {t[~t.con_reclamo].fuga.mean():.1%}")

import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
imp.head(7)[::-1].plot.barh(ax=ax[0], color="#2f62f5"); ax[0].set(title="Importancia (caída de AUC)", xlabel="")
ax[1].plot(range(1, 11), dec.captura_acum * 100, marker="o", lw=2.5, label="Modelo")
ax[1].plot(range(1, 11), np.arange(1, 11) * 10, "--", c="#9ca3af", label="Al azar")
ax[1].set(title="Fugas capturadas por decil contactado", xlabel="Deciles contactados", ylabel="% de fugas"); ax[1].legend()

KPIS = [["AUC", f"{auc:.3f}"], ["Recall top 20 %", f"{recall20:.0%}"], ["Lift decil 1", f"{dec.lift.iloc[0]:.1f}x"], ["Tasa de fuga", f"{df.fuga.mean():.1%}"]]
HALLAZGOS = [
    (f"El Gradient Boosting llega a AUC {auc:.3f} frente a {auc_b:.3f} de la línea base: capta interacciones (por ejemplo, reclamo + sin uso de la app) que la logística no ve." if auc > auc_b else f"La logística ({auc_b:.3f}) iguala al Gradient Boosting ({auc:.3f}): se prefiere el modelo más simple."),
    f"Llamando solo al 20 % de clientes con más riesgo se anticipa el {recall20:.0%} de las fugas: {recall20/.2:.1f} veces más que eligiendo al azar.",
    f"Los principales drivers son {', '.join(imp.index[:3])}.",
    f"Acción sugerida: alertar cuando las transacciones caen más de 20 % (fuga {t[t.cae_uso].fuga.mean():.0%}) y priorizar a quienes tienen reclamos abiertos.",
]
