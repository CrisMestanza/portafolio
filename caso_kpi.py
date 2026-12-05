# %% Base de datos comercial :: Creo una base SQLite con tres tablas (clientes, productos y ventas de 12 meses) para trabajar con SQL de verdad. Así las consultas se ejecutan igual que en un motor relacional.
import sqlite3, numpy as np, pandas as pd
rng = np.random.default_rng(5)
con = sqlite3.connect(":memory:")
productos = pd.DataFrame({"producto_id": range(1, 81), "categoria": rng.choice(["hogar", "tecnología", "moda", "alimentos"], 80),
                          "precio": np.round(rng.uniform(15, 400, 80), 2)})
productos["costo"] = np.round(productos.precio * rng.uniform(.55, .8, 80), 2)
fechas = pd.date_range("2025-01-01", "2025-12-31")
actividad = rng.gamma(.6, 1, 6000); actividad /= actividad.sum()         # unos pocos clientes compran mucho
clientes = pd.DataFrame({"cliente_id": range(1, 6001), "canal": rng.choice(["tienda", "web", "app"], 6000, p=[.5, .3, .2])})
pedidos = pd.DataFrame({"pedido_id": range(1, 14001), "cliente_id": rng.choice(clientes.cliente_id, 14000, p=actividad),
                        "fecha": pd.to_datetime(rng.choice(fechas, 14000)).strftime("%Y-%m-%d")})
lineas = pedidos.loc[pedidos.index.repeat(rng.integers(1, 4, len(pedidos)))].reset_index(drop=True)
ventas = lineas.assign(producto_id=rng.integers(1, 81, len(lineas)), cantidad=rng.integers(1, 3, len(lineas)))
for nombre, t in {"clientes": clientes, "productos": productos, "ventas": ventas}.items():
    t.to_sql(nombre, con, index=False)
print({t: con.execute(f"select count(*) from {t}").fetchone()[0] for t in ["clientes", "productos", "ventas"]})

# %% KPIs mensuales con CTE y funciones de ventana :: Una sola consulta consolida ventas, margen y pedidos por cliente y mes; luego marca si el cliente ya había comprado antes (LAG) y calcula ticket promedio, margen % y la variación frente al mes anterior.
SQL = """
WITH ventas_cliente AS (
  SELECT v.cliente_id, substr(v.fecha, 1, 7) AS mes,
         SUM(v.cantidad * p.precio)            AS venta,
         SUM(v.cantidad * (p.precio - p.costo)) AS margen,
         COUNT(DISTINCT v.pedido_id)            AS pedidos
  FROM ventas v JOIN productos p ON p.producto_id = v.producto_id
  GROUP BY 1, 2
), marcado AS (
  SELECT *, CASE WHEN LAG(mes) OVER (PARTITION BY cliente_id ORDER BY mes) IS NOT NULL
                 THEN 1.0 ELSE 0 END AS es_recurrente
  FROM ventas_cliente
)
SELECT mes,
       ROUND(SUM(venta), 0)                              AS venta,
       ROUND(SUM(venta) / SUM(pedidos), 2)               AS ticket_promedio,
       ROUND(100.0 * SUM(margen) / SUM(venta), 1)        AS margen_pct,
       ROUND(100.0 * AVG(es_recurrente), 1)              AS recurrencia_pct,
       ROUND(100.0 * (SUM(venta) - LAG(SUM(venta)) OVER (ORDER BY mes))
             / LAG(SUM(venta)) OVER (ORDER BY mes), 1)   AS var_mensual_pct
FROM marcado GROUP BY mes ORDER BY mes;
"""
kpi = pd.read_sql(SQL, con)
print(kpi.to_string(index=False))

# %% Top categorías con RANK() :: Ranking de categorías por margen dentro de cada trimestre, otra consulta típica para el comité comercial.
top = pd.read_sql("""
SELECT trimestre, categoria, margen, puesto FROM (
  SELECT 'T' || ((CAST(substr(v.fecha, 6, 2) AS INT) + 2) / 3) AS trimestre, p.categoria,
         ROUND(SUM(v.cantidad * (p.precio - p.costo)), 0) AS margen,
         RANK() OVER (PARTITION BY 'T' || ((CAST(substr(v.fecha, 6, 2) AS INT) + 2) / 3)
                      ORDER BY SUM(v.cantidad * (p.precio - p.costo)) DESC) AS puesto
  FROM ventas v JOIN productos p USING (producto_id) GROUP BY 1, 2)
WHERE puesto <= 2 ORDER BY trimestre, puesto;""", con)
print(top.to_string(index=False))

# %% A/B test de una campaña :: Marketing envió un cupón a 8 000 clientes (B) y nada a otros 8 000 (A). Pruebo si la conversión y el ticket cambian de verdad o es azar: prueba z de dos proporciones para la conversión y t de Welch para el ticket.
from scipy import stats
nA = nB = 8000
convA = rng.random(nA) < .062; convB = rng.random(nB) < .074
tkA = rng.gamma(4, 30, convA.sum()); tkB = rng.gamma(4, 28.5, convB.sum())
pA, pB = convA.mean(), convB.mean(); pp = (convA.sum() + convB.sum()) / (nA + nB)
z = (pB - pA) / np.sqrt(pp * (1 - pp) * (1 / nA + 1 / nB)); p_conv = 2 * (1 - stats.norm.cdf(abs(z)))
t_stat, p_tk = stats.ttest_ind(tkB, tkA, equal_var=False)
lo, hi = (pB - pA) + np.array([-1, 1]) * 1.96 * np.sqrt(pA * (1 - pA) / nA + pB * (1 - pB) / nB)
print(f"Conversión A {pA:.2%} | B {pB:.2%} | uplift {pB/pA-1:+.1%} | z {z:.2f} | p-valor {p_conv:.4f}")
print(f"IC 95 % de la diferencia: {lo:+.2%} a {hi:+.2%}")
print(f"Ticket A S/ {tkA.mean():.1f} | B S/ {tkB.mean():.1f} | p-valor {p_tk:.3f}")
print("Conclusión:", "la campaña sube la conversión de forma significativa" if p_conv < .05 else "no hay evidencia suficiente", "y", "no cambia el ticket" if p_tk >= .05 else "también cambia el ticket")

import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
m = kpi.mes.str[5:]
ax[0].bar(m, kpi.ticket_promedio, color="#2f62f5"); ax[0].set(title="Ticket promedio por mes (S/)", xlabel="Mes 2025")
ax[1].plot(m, kpi.recurrencia_pct, marker="o", lw=2.5, color="#e0457b"); ax[1].set(title="Clientes recurrentes (%)", xlabel="Mes 2025")

KPIS = [["Ticket promedio", f"S/ {kpi.venta.sum()/pd.read_sql('select count(distinct pedido_id) n from ventas', con).n[0]:,.0f}"], ["Margen", f"{kpi.margen_pct.mean():.1f} %"], ["Uplift campaña", f"{pB/pA-1:+.0%}"], ["p-valor", f"{p_conv:.3f}"]]
HALLAZGOS = [
    f"La recurrencia sube de {kpi.recurrencia_pct.iloc[1]:.0f} % en febrero a {kpi.recurrencia_pct.iloc[-1]:.0f} % en diciembre: cada mes más compras vienen de clientes que ya conocían la tienda.",
    f"El margen se mantiene estable alrededor de {kpi.margen_pct.mean():.1f} % durante todo el año.",
    f"La campaña con cupón sube la conversión de {pA:.1%} a {pB:.1%} (p = {p_conv:.3f}) sin cambiar de forma significativa el ticket (p = {p_tk:.2f}): conviene escalarla." if p_conv < .05 else f"La campaña muestra un uplift de {pB/pA-1:+.0%} en conversión, pero no es significativo (p = {p_conv:.3f}; el IC 95 % incluye 0): antes de escalarla conviene extender la prueba o aumentar la muestra.",
]
