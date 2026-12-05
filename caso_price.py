# %% Ventas semanales con precios y promociones :: Simulo 2 años de ventas semanales de tres categorías. Cada una tiene una elasticidad distinta (que el modelo no conoce): bebidas muy sensibles al precio, snacks intermedios y limpieza poco sensible. También influyen promociones, precio de la competencia y estacionalidad.
import numpy as np, pandas as pd
rng = np.random.default_rng(4)
REAL = {"bebidas": -2.4, "snacks": -1.5, "limpieza": -.5}
filas = []
for cat, e in REAL.items():
    base_p = {"bebidas": 5.5, "snacks": 3.2, "limpieza": 12}[cat]
    for w in range(104):
        precio = base_p * rng.uniform(.82, 1.15); comp = base_p * rng.uniform(.9, 1.1); promo = int(rng.random() < .18)
        est = 1 + .25 * np.sin(2 * np.pi * w / 52)
        q = 1000 * est * (precio / base_p) ** e * (comp / base_p) ** .4 * (1.25 if promo else 1) * rng.lognormal(0, .06)
        filas.append(dict(categoria=cat, semana=w, precio=precio, precio_comp=comp, promo=promo, unidades=q))
df = pd.DataFrame(filas)
df["costo_unit"] = df.categoria.map({"bebidas": 3.0, "snacks": 2.0, "limpieza": 7.0})
print(df.groupby("categoria")[["precio", "unidades"]].mean().round(1).to_string())

# %% Elasticidad con regresión log-log :: En un modelo log(unidades) = a + e·log(precio) + controles, el coeficiente e es directamente la elasticidad: cuánto % cambian las unidades si el precio sube 1 %. Controlo competencia, promoción y estacionalidad para no confundir efectos.
def ols(X, y):
    X1 = np.column_stack([np.ones(len(X)), X]); b, *_ = np.linalg.lstsq(X1, y, rcond=None)
    r = y - X1 @ b; s2 = r @ r / (len(y) - X1.shape[1]); se = np.sqrt(np.diag(s2 * np.linalg.inv(X1.T @ X1)))
    return b, se
est = {}
for cat, d in df.groupby("categoria"):
    X = np.column_stack([np.log(d.precio), np.log(d.precio_comp), d.promo, np.sin(2 * np.pi * d.semana / 52), np.cos(2 * np.pi * d.semana / 52)])
    b, se = ols(X, np.log(d.unidades)); est[cat] = (b[1], se[1])
el = pd.DataFrame({c: {"elasticidad": v[0], "IC95 bajo": v[0] - 1.96 * v[1], "IC95 alto": v[0] + 1.96 * v[1], "real (simulada)": REAL[c]} for c, v in est.items()}).T
print(el.round(2).to_string())

# %% Modelo de demanda y validación temporal :: Para pronosticar unidades uso un Gradient Boosting (en el proyecto, LightGBM) con precio, competencia, promo y semana. Valido con time-series cross-validation: siempre entreno con el pasado y pruebo con el futuro, nunca al revés.
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_percentage_error as mape
df = df.sort_values(["semana", "categoria"]).reset_index(drop=True)
X = pd.get_dummies(df[["categoria", "precio", "precio_comp", "promo"]], dtype=float).assign(sen=np.sin(2 * np.pi * df.semana / 52), cos=np.cos(2 * np.pi * df.semana / 52))
errores = []
for i, (a, b) in enumerate(TimeSeriesSplit(n_splits=5).split(X)):
    m = HistGradientBoostingRegressor(max_iter=300, learning_rate=.05, random_state=4).fit(X.iloc[a], np.log(df.unidades.iloc[a]))
    errores.append(mape(df.unidades.iloc[b], np.exp(m.predict(X.iloc[b]))))
    print(f"Fold {i+1}: entrena {len(a)} semanas-cat, prueba {len(b)} -> MAPE {errores[-1]:.1%}")
print(f"MAPE promedio: {np.mean(errores):.1%}")

# %% Simulación de precios :: Con la elasticidad estimada simulo subir o bajar el precio entre −15 % y +15 % y calculo el efecto en ingreso y margen de cada categoría. Así se ve dónde conviene mover el precio.
cambios = np.linspace(-.15, .15, 31); sim = []
for cat, d in df.groupby("categoria"):
    p0, q0, cu = d.precio.mean(), d.unidades.mean(), d.costo_unit.iloc[0]; e = est[cat][0]
    for ch in cambios:
        p = p0 * (1 + ch); q = q0 * (1 + ch) ** e
        sim.append(dict(categoria=cat, cambio=ch, ingreso=p * q / (p0 * q0) - 1, margen=(p - cu) * q / ((p0 - cu) * q0) - 1))
sim = pd.DataFrame(sim)
mejor = sim.loc[sim.groupby("categoria").margen.idxmax()].set_index("categoria")
print("Cambio de precio que maximiza el margen (dentro de ±15 %):")
print(mejor[["cambio", "ingreso", "margen"]].map(lambda v: f"{v:+.1%}").to_string())

import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
for cat, d in sim.groupby("categoria"):
    ax[0].plot(d.cambio * 100, d.ingreso * 100, lw=2.5, label=cat); ax[1].plot(d.cambio * 100, d.margen * 100, lw=2.5, label=cat)
ax[0].set(title="Efecto en ingresos", xlabel="Cambio de precio (%)", ylabel="Variación (%)"); ax[1].set(title="Efecto en margen", xlabel="Cambio de precio (%)")
ax[0].axhline(0, c="#9ca3af", lw=1); ax[1].axhline(0, c="#9ca3af", lw=1); ax[0].legend()

KPIS = [["Elasticidad bebidas", f"{est['bebidas'][0]:.2f}"], ["Elasticidad limpieza", f"{est['limpieza'][0]:.2f}"], ["MAPE demanda", f"{np.mean(errores):.1%}"], ["Mejor margen", f"limpieza {mejor.loc['limpieza','margen']:+.0%}"]]
HALLAZGOS = [
    f"La regresión recupera bien las elasticidades: bebidas {est['bebidas'][0]:.2f}, snacks {est['snacks'][0]:.2f}, limpieza {est['limpieza'][0]:.2f} (valores simulados −2.4, −1.5, −0.5).",
    f"Limpieza es inelástica: subir el precio {mejor.loc['limpieza','cambio']:+.0%} aumenta el margen {mejor.loc['limpieza','margen']:+.1%}.",
    (f"Bebidas es muy sensible: el margen máximo está en {mejor.loc['bebidas','cambio']:+.0%}; ahí conviene bajar o mantener el precio y usar promociones." if mejor.loc['bebidas','cambio'] <= 0 else f"Incluso en bebidas el margen mejora subiendo {mejor.loc['bebidas','cambio']:+.0%}, pero con pérdida de volumen de {mejor.loc['bebidas','ingreso']:+.0%} en ingresos."),
    f"El modelo de demanda pronostica con un MAPE de {np.mean(errores):.1%} en validación temporal.",
]
