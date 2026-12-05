# %% Cartera de consumo :: Simulo 15 000 créditos de consumo con su saldo, línea aprobada, garantía, atraso y variables de comportamiento. Para entrenar LGD y CCF uso solo los créditos que entraron en default en el histórico, que es como se hace en la práctica.
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
rng = np.random.default_rng(9)
n = 15000
c = pd.DataFrame({
    "linea": np.round(rng.lognormal(9.2, .6, n), -2),
    "uso": rng.beta(3, 2, n),
    "garantia": rng.choice(["sin garantía", "aval", "hipotecaria"], n, p=[.6, .28, .12]),
    "dias_atraso": rng.choice([0, 0, 0, 0, 15, 45, 75], n),
    "score": rng.normal(560, 35, n),
    "plazo_rest_anios": rng.integers(1, 6, n),
})
c["saldo"] = np.round(c.linea * c.uso, 2)
zpd = -3.9 - .03 * (c.score - 560) + .025 * c.dias_atraso + .8 * c.uso
c["pd_real"] = 1 / (1 + np.exp(-zpd))
c["default"] = (rng.random(n) < c.pd_real).astype(int)
mu_lgd = c.garantia.map({"sin garantía": .68, "aval": .45, "hipotecaria": .22}) + .1 * (c.uso - .6)
c["lgd_obs"] = np.clip(rng.beta(4, 4, n) * .6 + mu_lgd - .3, 0, 1)
c["ccf_obs"] = np.clip(.55 - .5 * (c.uso - .6) + rng.normal(0, .15, n), 0, 1)
print(f"{n:,} créditos | saldo total S/ {c.saldo.sum()/1e6:.1f} M | línea no usada S/ {(c.linea-c.saldo).sum()/1e6:.1f} M | defaults históricos {c.default.sum():,}")

# %% Modelo de PD (probabilidad de incumplimiento) :: Regresión logística con score, atraso y uso de la línea. Sale una PD a 12 meses por crédito.
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
Xpd = pd.get_dummies(c[["score", "dias_atraso", "uso", "garantia"]], dtype=float)
tr, te = train_test_split(c.index, test_size=.3, random_state=9, stratify=c.default)
m_pd = LogisticRegression(max_iter=2000).fit(Xpd.loc[tr], c.default[tr])
c["PD"] = m_pd.predict_proba(Xpd)[:, 1]
print(f"AUC de PD en test: {roc_auc_score(c.default[te], c.PD[te]):.3f} | PD media {c.PD.mean():.2%}")

# %% Modelos de LGD y EAD :: LGD (cuánto se pierde si hay default) depende sobre todo de la garantía; EAD = saldo + CCF × línea no usada, donde el CCF es la parte de la línea libre que el cliente termina usando antes de caer. Entreno ambos con regresión sobre los defaults históricos.
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
d = c[c.default == 1]
Xl = pd.get_dummies(d[["garantia", "uso", "linea"]], dtype=float)
dtr, dte = train_test_split(d.index, test_size=.3, random_state=9)
m_lgd = GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=9).fit(Xl.loc[dtr], d.lgd_obs[dtr])
m_ccf = GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=9).fit(d.loc[dtr, ["uso", "dias_atraso"]], d.ccf_obs[dtr])
print(f"LGD -> MAE test {mean_absolute_error(d.lgd_obs[dte], m_lgd.predict(Xl.loc[dte])):.3f}")
print(f"CCF -> MAE test {mean_absolute_error(d.ccf_obs[dte], m_ccf.predict(d.loc[dte, ['uso', 'dias_atraso']])):.3f}")
Xall = pd.get_dummies(c[["garantia", "uso", "linea"]], dtype=float).reindex(columns=Xl.columns, fill_value=0)
c["LGD"] = np.clip(m_lgd.predict(Xall), 0, 1)
c["CCF"] = np.clip(m_ccf.predict(c[["uso", "dias_atraso"]]), 0, 1)
c["EAD"] = c.saldo + c.CCF * (c.linea - c.saldo)
print(c.groupby("garantia")[["LGD", "CCF"]].mean().round(3).to_string())

# %% Pérdida esperada con etapas IFRS 9 :: EL = PD × LGD × EAD. Con IFRS 9, los créditos sin deterioro (etapa 1) provisionan pérdida a 12 meses; los que tienen más de 30 días de atraso (etapa 2) provisionan pérdida de toda la vida del crédito, aproximada con PD acumulada = 1 − (1 − PD)^años.
c["etapa"] = np.where(c.dias_atraso > 30, 2, 1)
c["PD_aplicada"] = np.where(c.etapa == 2, 1 - (1 - c.PD) ** c.plazo_rest_anios, c.PD)
c["EL"] = c.PD_aplicada * c.LGD * c.EAD
res = c.groupby("etapa").agg(creditos=("EL", "size"), EAD=("EAD", "sum"), EL=("EL", "sum"))
res["cobertura_%"] = 100 * res.EL / res.EAD
print((res.assign(EAD=lambda r: (r.EAD / 1e6).round(2), EL=lambda r: (r.EL / 1e6).round(2))).round(2).to_string())
EL0 = c.EL.sum()
print(f"\nProvisión total (EL): S/ {EL0/1e6:.2f} M  = {EL0/c.EAD.sum():.2%} de la exposición")

# %% Escenarios de estrés :: Repito el cálculo moviendo PD y LGD como en un escenario macro adverso y uno severo, para ver cuánto tendría que subir la provisión.
ESC = {"Base": (1.00, 1.00), "Adverso": (1.35, 1.10), "Severo": (1.80, 1.25)}
def el_esc(fp, fl):
    pd_ = np.clip(c.PD * fp, 0, 1); pda = np.where(c.etapa == 2, 1 - (1 - pd_) ** c.plazo_rest_anios, pd_)
    return float((pda * np.clip(c.LGD * fl, 0, 1) * c.EAD).sum())
esc = pd.Series({k: el_esc(*v) for k, v in ESC.items()})
print((esc / 1e6).round(2).rename("EL (S/ M)").to_frame().assign(var_vs_base=(esc / esc["Base"] - 1).map("{:+.0%}".format)).to_string())

import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].bar(esc.index, esc / 1e6, color=["#2f62f5", "#e3a008", "#e0457b"]); ax[0].set(title="Pérdida esperada por escenario", ylabel="S/ millones")
g = c.groupby("garantia").apply(lambda x: 100 * x.EL.sum() / x.EAD.sum(), include_groups=False).sort_values()
ax[1].barh(g.index, g, color="#10a37f"); ax[1].set(title="Cobertura (EL / EAD) por garantía", xlabel="%")

KPIS = [["Provisión base", f"S/ {EL0/1e6:.2f} M"], ["Cobertura", f"{EL0/c.EAD.sum():.2%}"], ["Estrés severo", f"{esc['Severo']/esc['Base']-1:+.0%}"], ["AUC PD", f"{roc_auc_score(c.default[te], c.PD[te]):.3f}"]]
HALLAZGOS = [
    f"La provisión base es S/ {EL0/1e6:.2f} M ({EL0/c.EAD.sum():.2%} de la exposición).",
    f"La etapa 2 concentra el {res.loc[2,'EL']/EL0:.0%} de la provisión con solo el {res.loc[2,'creditos']/n:.0%} de los créditos: el atraso de más de 30 días es la señal más cara.",
    f"Los créditos sin garantía tienen una cobertura de {g['sin garantía']:.1f} % frente a {g['hipotecaria']:.1f} % de los hipotecarios.",
    f"En el escenario severo la provisión sube {esc['Severo']/esc['Base']-1:+.0%}: es el colchón de capital que habría que planificar.",
]
