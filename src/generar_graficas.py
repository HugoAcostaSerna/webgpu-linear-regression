import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.4,
})

motores = [
    "WebGPU Nativo\n(WGSL)",
    "PyTorch\n(CPU)",
    "NumPy\n(CPU)",
    "TensorFlow.js\n(WebGPU)"
]

# Datos reales medidos en ambos datasets (tiempo de entrenamiento en ms)
bank_ms = [105.40, 117.94, 38.54, 530.30]
data_ms = [5035.20, 8271.49, 10072.85, 12918.00]
colores = ["#2563eb", "#6366f1", "#10b981", "#ef4444"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.4, 3.7), dpi=300)
x = np.arange(len(motores))
width = 0.52

# Panel A: Régimen Compacto (bank.csv - N=4,521)
bars1 = ax1.bar(x, bank_ms, width, color=colores, edgecolor="#0f172a", linewidth=0.6)
ax1.set_title("(a) Régimen Compacto: bank.csv (N = 4,521)")
ax1.set_ylabel("Tiempo de Entrenamiento (ms)")
ax1.set_xticks(x)
ax1.set_xticklabels(motores)
ax1.set_ylim(0, 610)

for bar, val in zip(bars1, bank_ms):
    ax1.text(bar.get_x() + bar.get_width() / 2, val + 12, f"{val:.1f} ms",
             ha="center", va="bottom", fontweight="bold", fontsize=8)

# Panel B: Régimen Gran Escala (data.csv - N=668,665, 42.6 MB)
bars2 = ax2.bar(x, [v / 1000.0 for v in data_ms], width, color=colores, edgecolor="#0f172a", linewidth=0.6)
ax2.set_title("(b) Régimen Gran Escala: data.csv (N = 668,665)")
ax2.set_ylabel("Tiempo de Entrenamiento (segundos)")
ax2.set_xticks(x)
ax2.set_xticklabels(motores)
ax2.set_ylim(0, 14.8)

for bar, val in zip(bars2, data_ms):
    ax2.text(bar.get_x() + bar.get_width() / 2, (val / 1000.0) + 0.3, f"{val/1000.0:.2f} s\n({val:.0f} ms)",
             ha="center", va="bottom", fontweight="bold", fontsize=7.8)

plt.tight_layout()
plt.savefig("comparativa_multiescala_real.svg", format="svg", bbox_inches="tight")
plt.close()
print("Gráfica real generada: comparativa_multiescala_real.svg")