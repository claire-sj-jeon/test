import numpy as np
import matplotlib.pyplot as plt
import streamlit as st
from CoolProp.CoolProp import PropsSI

st.set_page_config(page_title="N2O Pintle-Orifice Sizing", layout="wide")

# Tighten padding so the app fits cleanly inside a 16:9 Canva slide
st.markdown(
    """
    <style>
        .block-container { padding-top: 1.2rem; padding-bottom: 0.5rem; }
        [data-testid="stSidebar"] { min-width: 260px; max-width: 300px; }
    </style>
    """,
    unsafe_allow_html=True,
)

FLUID = "N2O"
MDOT_DESIGN = 1.21134  # kg/s, Table 4
PC = 15e5              # Pa, chamber pressure


@st.cache_data
def fluxes(T, dP, Pc=PC):
    """Mass fluxes (kg/m^2/s) for saturated N2O liquid at T [K] dropping dP [Pa] into Pc."""
    Pv = PropsSI("P", "T", T, "Q", 0, FLUID)
    rho_l = PropsSI("D", "T", T, "Q", 0, FLUID)
    h1 = PropsSI("H", "T", T, "Q", 0, FLUID)
    s1 = PropsSI("S", "T", T, "Q", 0, FLUID)
    G_spi = np.sqrt(2 * rho_l * dP)
    if Pv <= Pc:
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


# --- Sidebar Controls ---
with st.sidebar:
    st.subheader("Injector Parameters")
    T_c = st.slider("T_tank (°C)", -30.0, 30.0, -15.0, step=0.5)
    dP_bar = st.slider("ΔP_ox (bar)", 1.0, 15.0, 5.0, step=0.25)
    Cd = st.slider("C_d", 0.50, 0.85, 0.63, step=0.01)
    n = st.slider("Orifices", 10, 80, 40, step=1)
    k_manual = st.slider("κ (manual)", 0.1, 5.0, 1.0, step=0.05)
    use_calc_k = st.checkbox("Use calculated κ", value=False)

# --- Calculations ---
T = T_c + 273.15
dP = dP_bar * 1e5
Gs, Gh, k_calc, Pv = fluxes(T, dP)
k = k_calc if use_calc_k else k_manual
Gk = g_nhne(Gs, Gh, k)

A_tot = MDOT_DESIGN / (Cd * Gk) * 1e6
P1 = (PC + dP) / 1e5

# --- Main Slide Layout ---
col_plot, col_stats = st.columns([2.4, 1], gap="medium")

with col_plot:
    d = np.linspace(0.1, 3.5, 300)
    area = lambda dm: n * np.pi / 4 * (dm * 1e-3) ** 2

    fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=150)
    ax.fill_between(d, Cd * area(d) * Gh, Cd * area(d) * Gs, color="0.9", label="Two-Phase Envelope")

    for G, c, lab in [
        (Gh, "tab:blue", "HEM"),
        (Gs, "tab:orange", "SPI"),
        (Gk, "tab:green", f"NHNE (κ = {k:.2f})"),
    ]:
        dd = diameter_mm(G, Cd, n)
        ax.plot(d, Cd * area(d) * G, color=c, lw=2, label=f"ṁ {lab}: d = {dd:.2f} mm")
        ax.plot(dd, MDOT_DESIGN, "o", color=c, markersize=7)

    ax.axhline(MDOT_DESIGN, color="r", ls="--", lw=1.5, label=f"ṁ design = {MDOT_DESIGN} kg/s")
    ax.set(
        xlim=(0, 3.5),
        ylim=(0, 2.0),
        xlabel="Orifice diameter (mm)",
        ylabel="Mass flow (kg/s)",
        title=f"N₂O Flow vs. Orifice Diameter ({n} orifices, T_tank = {T_c:.1f} °C)",
    )
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)

with col_stats:
    st.subheader("Flow & Pressure State")
    st.metric("Total Orifice Area", f"{A_tot:.2f} mm²")
    st.metric("Target Diameter (NHNE)", f"{diameter_mm(Gk, Cd, n):.3f} mm")

    st.markdown(
        f"""
        **Pressures**
        * $P_v$: `{Pv/1e5:.2f} bar`
        * $P_{{inlet}}$: `{P1:.2f} bar`
        * $P_c$: `{PC/1e5:.2f} bar`

        **Mass Fluxes & $\\kappa$**
        * $G_{{SPI}}$: `{Gs:.0f} kg/m²·s`
        * $G_{{HEM}}$: `{Gh:.0f} kg/m²·s`
        * $\\kappa_{{calc}}$: `{k_calc:.3f}` | $\\kappa_{{used}}$: `{k:.3f}`
        """
    )

    if P1 < Pv / 1e5:
        st.warning("Inlet pressure is below $P_v$: flashing starts upstream.")
