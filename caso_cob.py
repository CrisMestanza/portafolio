# %% Cartera en cobranza :: Simulo 30 000 cuentas con atraso, repartidas en tramos (buckets) de días de mora. El objetivo es predecir si el cliente paga en los próximos 30 días. La probabilidad de pago cae a medida que crece el atraso y depende del historial de pagos y de si se le puede contactar.
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
rng = np.random.default_rng(8)
n = 30000
df = pd.DataFrame({
    "dias_atraso": rng.choice(np.arange(1, 181), n, p=np.linspace(2, .2, 180) / np.linspace(2, .2, 180).sum()),
    "saldo": np.round(rng.lognormal(7.3, .6, n), 2),
    "pagos_ult_6m": rng.integers(0, 7, n),
    "pct_pagado": rng.beta(2, 3, n),
    "contactos_efectivos": rng.poisson(1.3, n),
    "promesas_rotas": rng.poisson(.4, n),
    "telefono_valido": rng.binomial(1, .78, n),
    "antiguedad_meses": rng.integers(3, 120, n),
})
df["bucket"] = pd.cut(df.dias_atraso, [0, 30, 60, 90, 999], labels=["1-30", "31-60", "61-90", "90+"])
z = (.2 - .03 * df.dias_atraso + .55 * df.pagos_ult_6m + 2.2 * df.pct_pagado + .5 * df.contactos_efectivos
     - 1.1 * df.promesas_rotas + 1.4 * df.telefono_valido - .5 * np.log(df.saldo / 1000))
df["paga_30d"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
print(df.groupby("bucket", observed=True).agg(cuentas=("saldo", "size"), tasa_pago=("paga_30d", "mean"), saldo_medio=("saldo", "mean")).round(3).to_string())
FEAT = ["dias_atraso", "saldo", "pagos_ult_6m", "pct_pagado", "contactos_efectivos", "promesas_rotas", "telefono_valido", "antiguedad_meses"]
tr, te = train_test_split(df.index, test_size=.3, random_state=8, stratify=df.paga_30d)

# %% ¿Un modelo por tramo o uno global? :: Pruebo dos diseños con Gradient Boosting (en el proyecto, LightGBM): un modelo por bucket, porque un cliente con 15 días de atraso no se comporta como uno con 120, y un único modelo global que usa los días de atraso como variable. Me quedo con el que tenga mejor AUC en cada tramo.
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
from sklearn.metrics import roc_auc_score
glob_m = HGB(max_iter=250, learning_rate=.05, random_state=8).fit(df.loc[tr, FEAT], df.paga_30d[tr])
df["p_global"] = glob_m.predict_proba(df[FEAT])[:, 1]
df["p_pago"] = np.nan; filas = []
for b, d in df.groupby("bucket", observed=True):
    itr, ite = d.index.intersection(tr), d.index.intersection(te)
    m = HGB(max_iter=250, learning_rate=.05, random_state=8).fit(d.loc[itr, FEAT], d.paga_30d[itr])
    df.loc[d.index, "p_pago"] = m.predict_proba(d[FEAT])[:, 1]
    filas.append({"bucket": b, "AUC por bucket": roc_auc_score(df.paga_30d[ite], df.p_pago[ite]), "AUC modelo global": roc_auc_score(df.paga_30d[ite], df.p_global[ite])})
cmp_ = pd.DataFrame(filas).set_index("bucket"); print(cmp_.round(3).to_string())
gana_global = (cmp_["AUC modelo global"] >= cmp_["AUC por bucket"]).mean() >= .5
if gana_global:
    df["p_pago"] = df.p_global
print("\nDiseño elegido:", "modelo global (comparte información entre tramos)" if gana_global else "un modelo por tramo")
AUC_FIN = {b: roc_auc_score(df.paga_30d[df.index.intersection(te)][df.bucket[df.index.intersection(te)] == b], df.p_pago[df.index.intersection(te)][df.bucket[df.index.intersection(te)] == b]) for b in cmp_.index}

# %% Priorización: recupero esperado :: El equipo solo puede gestionar el 30 % de las cuentas al día. Ordeno por recupero esperado = probabilidad de pago × saldo y comparo cuánto dinero queda dentro de ese 30 % frente a gestionar al azar o por mayor saldo.
t = df.loc[te].copy(); t["recupero"] = t.paga_30d * t.saldo; k = int(.3 * len(t))
total = t.recupero.sum()
estr = {"Al azar": t.sample(frac=1, random_state=1), "Mayor saldo": t.sort_values("saldo", ascending=False),
        "Mayor atraso primero": t.sort_values("dias_atraso", ascending=False),
        "Modelo (p × saldo)": t.assign(e=t.p_pago * t.saldo).sort_values("e", ascending=False)}
cap = pd.Series({k_: v.recupero.iloc[:k].sum() / total for k_, v in estr.items()})
print("Monto recuperado gestionando el 30 % de cuentas:")
print(cap.map("{:.1%}".format).to_string())
print(f"\nMejora del modelo vs. priorizar por saldo: {cap['Modelo (p × saldo)'] - cap['Mayor saldo']:+.1%} del recupero total")

import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(8, 4))
x = np.arange(1, len(t) + 1) / len(t) * 100
for k_, v in estr.items():
    ax.plot(x, v.recupero.cumsum() / total * 100, lw=2.5 if "Modelo" in k_ else 1.8, label=k_)
ax.axvline(30, ls="--", c="#9ca3af"); ax.set(title="Recupero acumulado según el orden de gestión", xlabel="% de cuentas gestionadas", ylabel="% del monto recuperado"); ax.legend()

KPIS = [["Recupero en 30 %", f"{cap['Modelo (p × saldo)']:.0%}"], ["vs. por saldo", f"{cap['Modelo (p × saldo)']-cap['Mayor saldo']:+.0%}"], ["AUC 1-30 días", f"{AUC_FIN['1-30']:.3f}"], ["AUC 90+", f"{AUC_FIN['90+']:.3f}"]]
HALLAZGOS = [
    f"Gestionando solo el 30 % de las cuentas priorizadas por el modelo se recupera el {cap['Modelo (p × saldo)']:.0%} del dinero que efectivamente se pagará.",
    f"Eso es {cap['Modelo (p × saldo)']-cap['Mayor saldo']:+.0%} más que priorizar por saldo y {cap['Modelo (p × saldo)']-cap['Al azar']:+.0%} más que hacerlo al azar.",
    f"La tasa de pago cae de {df[df.bucket=='1-30'].paga_30d.mean():.0%} en el tramo 1-30 a {df[df.bucket=='90+'].paga_30d.mean():.0%} en 90+: los primeros días son los más valiosos.",
    "Perseguir primero a los más atrasados es la peor estrategia: rinde menos que el azar." if cap["Mayor atraso primero"] < cap["Al azar"] else "Perseguir primero a los más atrasados rinde poco: son los que menos pagan.",
    ("El modelo global superó a los modelos por tramo: con pocos datos por bucket conviene compartir información." if gana_global else "Los modelos por tramo superaron al global: cada bucket tiene su propia dinámica."),
]
