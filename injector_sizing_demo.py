"""Interactive N2O pintle-orifice sizing demo (SPI / HEM / NHNE).

Drag the sliders to see how tank temperature, injector pressure drop, C_d,
orifice count and kappa change the orifice diameter needed for the design
oxidizer flow. Defaults are the AIAA_CARDINAL paper values.

    pip install CoolProp matplotlib numpy
    python injector_sizing_demo.py           # interactive window
    python injector_sizing_demo.py --check   # self-check against the paper's inputs
"""
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, CheckButtons
from CoolProp.CoolProp import PropsSI

FLUID = "N2O"
MDOT_DESIGN = 1.21134  # kg/s, Table 4
PC = 15e5              # Pa, chamber pressure


def fluxes(T, dP, Pc=PC):
    """Mass fluxes (kg/m^2/s) for saturated N2O liquid at T [K] dropping dP [Pa] into Pc."""
    Pv = PropsSI("P", "T", T, "Q", 0, FLUID)
    rho_l = PropsSI("D", "T", T, "Q", 0, FLUID)
    h1 = PropsSI("H", "T", T, "Q", 0, FLUID)
    s1 = PropsSI("S", "T", T, "Q", 0, FLUID)
    G_spi = np.sqrt(2 * rho_l * dP)
    if Pv <= Pc:  # no flashing possible: both models collapse to SPI
        return G_spi, G_spi, np.inf, Pv
    h2 = PropsSI("H", "P", Pc, "S", s1, FLUID)
    rho2 = PropsSI("D", "P", Pc, "S", s1, FLUID)
    G_hem = rho2 * np.sqrt(2 * max(h1 - h2, 0.0))
    kappa = np.sqrt(dP / (Pv - Pc))
    return G_spi, G_hem, kappa, Pv


def g_nhne(G_spi, G_hem, k):
    return G_spi if np.isinf(k) else k / (1 + k) * G_spi + 1 / (1 + k) * G_hem


def diameter_mm(G, Cd, n):
    """Orifice diameter giving MDOT_DESIGN through n holes."""
    return 1e3 * np.sqrt(MDOT_DESIGN / (Cd * G * n * np.pi / 4))


def check():
    Gs, Gh, k, Pv = fluxes(258.15, 5e5)
    area = MDOT_DESIGN / (0.63 * g_nhne(Gs, Gh, 1.0)) * 1e6
    assert abs(Gs - 31257) < 5 and abs(Gh - 16540) < 20, (Gs, Gh)
    assert abs(k - 0.929) < 0.002, k
    assert abs(area - 80.46) < 0.1, area
    print(f"ok: G_SPI={Gs:.0f}, G_HEM={Gh:.0f}, kappa={k:.3f}, A(kappa=1)={area:.2f} mm^2, "
          f"d(40 holes)={diameter_mm(g_nhne(Gs, Gh, 1.0), 0.63, 40):.3f} mm")


def main():
    fig = plt.figure(figsize=(11, 6.5))
    ax = fig.add_axes([0.08, 0.36, 0.6, 0.56])
    info = fig.text(0.71, 0.92, "", va="top", family="monospace", fontsize=10)
    d = np.linspace(0.1, 3.5, 300)

    sl = {}
    specs = [("T_tank (°C)", -30, 30, -15.0), ("ΔP_ox (bar)", 1, 15, 5.0),
             ("C_d", 0.5, 0.85, 0.63), ("Orifices", 10, 80, 40), ("κ (manual)", 0.1, 5, 1.0)]
    for i, (name, lo, hi, v) in enumerate(specs):
        a = fig.add_axes([0.12, 0.24 - i * 0.05, 0.5, 0.03])
        sl[name] = Slider(a, name, lo, hi, valinit=v, valstep=1 if name == "Orifices" else None)
    chk = CheckButtons(fig.add_axes([0.71, 0.05, 0.25, 0.08]), ["use calculated κ"], [False])

    def draw(_=None):
        T = sl["T_tank (°C)"].val + 273.15
        dP = sl["ΔP_ox (bar)"].val * 1e5
        Cd, n = sl["C_d"].val, int(sl["Orifices"].val)
        Gs, Gh, k_calc, Pv = fluxes(T, dP)
        k = k_calc if chk.get_status()[0] else sl["κ (manual)"].val
        Gk = g_nhne(Gs, Gh, k)
        area = lambda dm: n * np.pi / 4 * (dm * 1e-3) ** 2
        ax.clear()
        ax.fill_between(d, Cd * area(d) * Gh, Cd * area(d) * Gs, color="0.9")
        for G, c, lab in [(Gh, "tab:blue", "HEM"), (Gs, "tab:orange", "SPI"), (Gk, "tab:green", f"κ = {k:.2f}")]:
            dd = diameter_mm(G, Cd, n)
            ax.plot(d, Cd * area(d) * G, c, label=f"ṁ {lab}:  d = {dd:.2f} mm")
            ax.plot(dd, MDOT_DESIGN, "o", color=c)
        ax.axhline(MDOT_DESIGN, color="r", ls="--", label=f"ṁ design = {MDOT_DESIGN} kg/s")
        ax.set(xlim=(0, 3.5), ylim=(0, 2), xlabel="Orifice diameter (mm)", ylabel="Mass flow (kg/s)",
               title=f"N₂O flow vs orifice diameter: {n} orifices, T_tank = {T - 273.15:.1f} °C")
        ax.legend(loc="lower right")
        A_tot = MDOT_DESIGN / (Cd * Gk) * 1e6
        P1 = (PC + dP) / 1e5
        warn = "\n\n⚠ inlet below P_v:\n  flashing starts\n  upstream" if P1 < Pv / 1e5 else ""
        info.set_text(f"P_v      = {Pv/1e5:6.2f} bar\nP_inlet  = {P1:6.2f} bar\nP_c      = {PC/1e5:6.2f} bar\n\n"
                      f"G_SPI    = {Gs:8.0f}\nG_HEM    = {Gh:8.0f}\n  (kg/m²/s)\n\n"
                      f"κ calc   = {k_calc:6.3f}\nκ used   = {k:6.3f}\n\n"
                      f"Total area = {A_tot:5.1f} mm²{warn}")
        fig.canvas.draw_idle()

    for s in sl.values():
        s.on_changed(draw)
    chk.on_clicked(draw)
    draw()
    plt.show()


if __name__ == "__main__":
    check() if "--check" in sys.argv else main()
