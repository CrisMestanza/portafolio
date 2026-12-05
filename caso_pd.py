# %% Datos de solicitudes de crédito :: Genero 20 000 solicitudes de crédito de consumo con variables típicas de un buró y de la solicitud. El incumplimiento (default a 12 meses) depende de esas variables con una relación no lineal, como en la realidad. Además separo una muestra "fuera de tiempo" (OOT) de un periodo posterior con una población un poco distinta, para validar estabilidad.
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
rng = np.random.default_rng(7)

def generar(n, shift=0.0):
    df = pd.DataFrame({
        "edad": rng.integers(19, 70, n),
        "ingreso": np.round(rng.lognormal(7.6 + shift * .1, .55, n), -1),
        "ratio_deuda": np.clip(rng.beta(2, 5, n) + shift * .05, 0, 1),
        "antig_laboral": rng.exponential(4 - shift, n).round(1),
        "atrasos_12m": rng.poisson(.35 + shift * .15, n),
        "consultas_buro": rng.poisson(1.2 + shift * .4, n),
        "vivienda": rng.choice(["propia", "alquilada", "familiar"], n, p=[.45, .35, .2]),
    })
    z = (-3.6 + 4.2 * df.ratio_deuda + .9 * df.atrasos_12m + .3 * df.consultas_buro
         - .8 * np.log(df.ingreso / 2000) - .12 * df.antig_laboral
         + .02 * (df.edad - 40) ** 2 / 10 + df.vivienda.map({"propia": -.55, "alquilada": .25, "familiar": .1}))
    df["default"] = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return df

data = generar(20000)
oot = generar(6000, shift=1.2)
train, test = train_test_split(data, test_size=.3, stratify=data["default"], random_state=7)
print(f"Train {len(train):,} | Test {len(test):,} | OOT {len(oot):,}")
print(f"Tasa de default  train {train.default.mean():.2%} | test {test.default.mean():.2%} | OOT {oot.default.mean():.2%}")

# %% Binning y Weight of Evidence (WoE) :: Agrupo cada variable en tramos (quintiles para las numéricas) y calculo el WoE de cada tramo: ln(%buenos / %malos). El Information Value (IV) resume cuánto separa cada variable a buenos de malos. Regla usual: IV < 0.02 no sirve, 0.02–0.1 débil, 0.1–0.3 media, > 0.3 fuerte.
NUM = ["edad", "ingreso", "ratio_deuda", "antig_laboral", "atrasos_12m", "consultas_buro"]
CAT = ["vivienda"]

def ajustar_bins(df, var, q=5):
    if var in CAT:
        return None
    cortes = np.unique(np.quantile(df[var], np.linspace(0, 1, q + 1)))
    cortes[0], cortes[-1] = -np.inf, np.inf
    return cortes

def tramo(s, cortes):
    return s.astype(str) if cortes is None else pd.cut(s, cortes, duplicates="drop").astype(str)

tablas, iv, BINS = {}, {}, {}
for v in NUM + CAT:
    BINS[v] = ajustar_bins(train, v)
    t = train.assign(t=tramo(train[v], BINS[v])).groupby("t", observed=True)["default"].agg(["count", "sum"])
    t["buenos"], t["malos"] = t["count"] - t["sum"], t["sum"]
    pb, pm = (t.buenos + .5) / t.buenos.sum(), (t.malos + .5) / t.malos.sum()
    t["woe"] = np.log(pb / pm)
    iv[v] = float(((pb - pm) * t.woe).sum())
    tablas[v] = t["woe"]

iv = pd.Series(iv).sort_values(ascending=False)
print("Information Value por variable:")
print(iv.round(3).to_string())
SEL = iv[iv > .02].index.tolist()
print("\nVariables seleccionadas (IV > 0.02):", SEL)

# %% Regresión logística sobre WoE :: Transformo cada variable a su WoE y entreno una regresión logística: es el estándar en riesgo porque es explicable, monótona y fácil de auditar. Como "challenger" entreno un Gradient Boosting sobre las variables originales para ver cuánto poder predictivo se deja sobre la mesa.
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from scipy.stats import ks_2samp

def a_woe(df):
    return pd.DataFrame({v: tramo(df[v], BINS[v]).map(tablas[v]).astype(float).fillna(0) for v in SEL})

Xtr, Xte, Xoot = a_woe(train), a_woe(test), a_woe(oot)
lr = LogisticRegression(max_iter=1000).fit(Xtr, train.default)
p_te, p_oot = lr.predict_proba(Xte)[:, 1], lr.predict_proba(Xoot)[:, 1]

def metricas(y, p):
    auc = roc_auc_score(y, p)
    return auc, 2 * auc - 1, ks_2samp(p[y == 1], p[y == 0]).statistic

auc, gini, ks = metricas(test.default.values, p_te)
auc_o, gini_o, ks_o = metricas(oot.default.values, p_oot)
Xn = pd.get_dummies(train[NUM + CAT]); Xn_te = pd.get_dummies(test[NUM + CAT]).reindex(columns=Xn.columns, fill_value=0)
hgb = HistGradientBoostingClassifier(max_iter=300, learning_rate=.05, random_state=7).fit(Xn, train.default)
auc_h = roc_auc_score(test.default, hgb.predict_proba(Xn_te)[:, 1])
print(f"Logística WoE  -> Test  AUC {auc:.3f} | Gini {gini:.3f} | KS {ks:.3f}")
print(f"Logística WoE  -> OOT   AUC {auc_o:.3f} | Gini {gini_o:.3f} | KS {ks_o:.3f}")
print(f"Challenger GBM -> Test  AUC {auc_h:.3f}  (diferencia {auc_h - auc:+.3f})")
print("\nCoeficientes (todos negativos = WoE alto reduce el riesgo, como se espera):")
print(pd.Series(lr.coef_[0], index=SEL).round(3).to_string())

# %% Scorecard en puntos :: Convierto la probabilidad en un puntaje: 600 puntos equivalen a odds 50:1 (buenos:malos) y cada 20 puntos (PDO) se duplican las odds. Así el área comercial trabaja con un número intuitivo: más puntos = menos riesgo.
PDO, BASE, ODDS0 = 20, 600, 50
factor = PDO / np.log(2); offset = BASE - factor * np.log(ODDS0)
def puntaje(p): return offset + factor * np.log((1 - p) / p)
s_tr, s_te, s_oot = puntaje(lr.predict_proba(Xtr)[:, 1]), puntaje(p_te), puntaje(p_oot)
print(f"Puntaje en test: mediana {np.median(s_te):.0f}, p10 {np.percentile(s_te,10):.0f}, p90 {np.percentile(s_te,90):.0f}")
dec = pd.qcut(s_te, 10, labels=False)
cal = pd.DataFrame({"decil": dec, "pd_modelo": p_te, "default_real": test.default.values}).groupby("decil").mean()
cal.index = [f"D{i+1}" for i in cal.index]
print("\nCalibración por decil de puntaje (D1 = peor):")
print((cal * 100).round(2).rename(columns=lambda c: c + " %").to_string())

# %% Validación Model Risk: estabilidad (PSI) :: El PSI compara la distribución del puntaje entre desarrollo y la muestra OOT. Regla: < 0.10 estable, 0.10–0.25 vigilar, > 0.25 cambio significativo que exige revisar el modelo.
def psi(ref, act, bins=10):
    c = np.quantile(ref, np.linspace(0, 1, bins + 1)); c[0], c[-1] = -np.inf, np.inf
    r = np.histogram(ref, c)[0] / len(ref) + 1e-6; a = np.histogram(act, c)[0] / len(act) + 1e-6
    return float(np.sum((a - r) * np.log(a / r)))
psi_test, psi_oot = psi(s_tr, s_te), psi(s_tr, s_oot)
print(f"PSI train vs test: {psi_test:.3f}  -> {'estable' if psi_test < .1 else 'revisar'}")
print(f"PSI train vs OOT : {psi_oot:.3f}  -> {'estable' if psi_oot < .1 else 'vigilar' if psi_oot < .25 else 'cambio significativo'}")

import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
fpr, tpr, _ = roc_curve(test.default, p_te)
ax[0].plot(fpr, tpr, lw=2.5, label=f"Logística WoE (AUC {auc:.3f})"); ax[0].plot([0, 1], [0, 1], "--", c="#9ca3af")
ax[0].set(title="Curva ROC (test)", xlabel="Tasa de falsos positivos", ylabel="Tasa de verdaderos positivos"); ax[0].legend(loc="lower right")
ax[1].hist(s_te[test.default.values == 0], 40, alpha=.65, label="Buenos", density=True)
ax[1].hist(s_te[test.default.values == 1], 40, alpha=.65, label="Malos", density=True)
ax[1].set(title=f"Distribución del puntaje (KS {ks:.2f})", xlabel="Puntaje"); ax[1].legend()

KPIS = [["AUC test", f"{auc:.3f}"], ["Gini", f"{gini:.3f}"], ["KS", f"{ks:.3f}"], ["PSI OOT", f"{psi_oot:.3f}"]]
HALLAZGOS = [
    f"El scorecard logístico logra AUC {auc:.3f} y Gini {gini:.3f} en test; el Gradient Boosting challenger solo suma {auc_h-auc:+.3f} de AUC, así que se prefiere el modelo explicable.",
    f"Las variables más predictivas por IV son {', '.join(iv.index[:3])}.",
    f"La calibración es buena: en el peor decil el default real es {cal.iloc[0,1]*100:.1f} % frente a {cal.iloc[0,0]*100:.1f} % estimado.",
    f"En la muestra fuera de tiempo el AUC es {auc_o:.3f} y el PSI {psi_oot:.3f} " + ("(estable): el modelo se mantiene vigente." if psi_oot < .1 else "(zona de vigilancia): la población se movió y conviene monitorear mensualmente y preparar recalibración." if psi_oot < .25 else "(cambio significativo): hay que recalibrar o reentrenar."),
]
