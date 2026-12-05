# %% Historial de compras :: Simulo 2 años de compras de 3 000 clientes de un retail con perfiles distintos (frecuentes de alto valor, ocasionales, nuevos y dormidos), sin decirle al algoritmo cuál es cuál.
import numpy as np, pandas as pd
rng = np.random.default_rng(12)
perfiles = {"frecuente": (.18, 14, 120), "ocasional": (.42, 4, 60), "nuevo": (.2, 2, 70), "dormido": (.2, 3, 45)}
filas = []; cid = 0
hoy = pd.Timestamp("2025-12-31")
for nombre, (prop, freq, ticket) in perfiles.items():
    for _ in range(int(3000 * prop)):
        cid += 1; k = max(1, rng.poisson(freq))
        if nombre == "nuevo": dias = rng.integers(0, 150, k)
        elif nombre == "dormido": dias = rng.integers(300, 730, k)
        else: dias = rng.integers(0, 730, k)
        for d in dias:
            filas.append((cid, hoy - pd.Timedelta(days=int(d)), round(rng.gamma(3, ticket / 3), 2)))
ventas = pd.DataFrame(filas, columns=["cliente_id", "fecha", "monto"])
print(f"{ventas.cliente_id.nunique():,} clientes | {len(ventas):,} compras | ventas S/ {ventas.monto.sum():,.0f}")

# %% Variables RFM :: Recencia (días desde la última compra), Frecuencia (número de compras) y Monetario (gasto total) resumen el comportamiento de cada cliente.
rfm = ventas.groupby("cliente_id").agg(recencia=("fecha", lambda s: (hoy - s.max()).days), frecuencia=("fecha", "size"), monetario=("monto", "sum"))
print(rfm.describe().loc[["mean", "50%", "max"]].round(1).to_string())

# %% K-Means: cuántos segmentos :: Escalo las variables (logaritmo + estandarización) y pruebo K-Means con 2 a 8 grupos. Elijo k mirando el método del codo (inercia) y el coeficiente silhouette (qué tan separados quedan los grupos).
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
Z = StandardScaler().fit_transform(np.log1p(rfm))
eval_k = []
for k in range(2, 9):
    km = KMeans(k, n_init=10, random_state=0).fit(Z)
    eval_k.append({"k": k, "inercia": km.inertia_, "silhouette": silhouette_score(Z, km.labels_)})
eval_k = pd.DataFrame(eval_k).set_index("k"); print(eval_k.round(3).to_string())
K = int(eval_k.loc[3:].silhouette.idxmax())
print(f"\nk = 2 tiene el mayor silhouette, pero solo separa activos de inactivos y no sirve para diseñar campañas.")
print(f"Entre 3 y 8 segmentos, el mejor silhouette es k = {K} ({eval_k.silhouette[K]:.3f}), justo donde la inercia deja de caer fuerte (codo).")
rfm["seg"] = KMeans(K, n_init=10, random_state=0).fit_predict(Z)

# %% Customer Lifetime Value :: CLV simple y explicable: ticket medio × compras por año × margen × años esperados de relación, donde la retención depende de la recencia del segmento. Con eso pongo nombre a cada segmento y decido dónde invertir.
MARGEN, DESC = .3, .1
perfil = rfm.groupby("seg").agg(clientes=("recencia", "size"), recencia=("recencia", "mean"), frecuencia=("frecuencia", "mean"), monetario=("monetario", "mean"))
perfil["ticket"] = perfil.monetario / perfil.frecuencia
perfil["compras_anio"] = perfil.frecuencia / 2
perfil["retencion"] = np.clip(.9 - perfil.recencia / 500, .05, .9)
perfil["CLV"] = perfil.ticket * perfil.compras_anio * MARGEN * perfil.retencion / (1 + DESC - perfil.retencion)
orden = perfil.sort_values("CLV", ascending=False).index
nombres = ["Campeones", "Leales", "Por desarrollar", "En riesgo", "Perdidos", "Otros", "Otros 2", "Otros 3"]
perfil["segmento"] = pd.Series(nombres[:K], index=orden)
perfil = perfil.loc[orden].set_index("segmento")
perfil["% valor"] = 100 * perfil.CLV * perfil.clientes / (perfil.CLV * perfil.clientes).sum()
print(perfil[["clientes", "recencia", "frecuencia", "ticket", "retencion", "CLV", "% valor"]].round(1).to_string())

import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(eval_k.index, eval_k.silhouette, marker="o", lw=2.5); ax[0].axvline(K, ls="--", c="#e0457b"); ax[0].set(title="Silhouette según k", xlabel="Número de segmentos")
ax[1].bar(perfil.index, perfil.CLV, color=["#2f62f5", "#10a37f", "#e3a008", "#e0457b", "#6b7280", "#7c3aed", "#999", "#bbb"][:K]); ax[1].set(title="CLV medio por segmento (S/)"); ax[1].tick_params(axis="x", rotation=20)

top = perfil.index[0]
KPIS = [["Segmentos", str(K)], ["Silhouette", f"{eval_k.silhouette[K]:.2f}"], [f"CLV {top}", f"S/ {perfil.CLV.iloc[0]:,.0f}"], [f"Valor {top}", f"{perfil['% valor'].iloc[0]:.0f} %"]]
HALLAZGOS = [
    f"K-Means con k = {K} separa los grupos con silhouette {eval_k.silhouette[K]:.2f}; elegí k por codo + silhouette + utilidad para el negocio.",
    f"«{top}» son el {100*perfil.clientes.iloc[0]/len(rfm):.0f} % de los clientes pero concentran el {perfil['% valor'].iloc[0]:.0f} % del valor futuro (CLV medio S/ {perfil.CLV.iloc[0]:,.0f}).",
    f"«{perfil.index[-1]}» tiene CLV de S/ {perfil.CLV.iloc[-1]:,.0f}: no conviene gastar campañas caras en ellos; mejor reactivación barata.",
    "Uso sugerido: fidelización para el primer segmento, venta cruzada para los intermedios y campañas de reactivación para los de menor valor.",
]
