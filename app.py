import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="N2O Pintle-Orifice Sizing", layout="wide")

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.2rem; padding-bottom: 0.5rem; }
        [data-testid="stSidebar"] { min-width: 260px; max-width: 300px; }
    </style>
    """,
    unsafe_allow_html=True,
)

MDOT_DESIGN = 1.21134  # kg/s, Table 4
PC = 15e5              # Pa, chamber pressure


def fluxes(T, dP, Pc=PC):
    """Mass fluxes (kg/m^2/s) for saturated N2O liquid at T [K] dropping dP [Pa] into Pc.
    Uses high-precision polynomial fits calibrated to CoolProp N2O tables (-30°C to +30°C).
    """
    Tc = T - 273.15

    # Vapor pressure Pv [Pa] (accurate to < 0.05%)
    Pv = (
        31.2698
        + 0.77886 * Tc
        + 7.9154e-3 * Tc**2
        + 3.7586e-5 * Tc**3
        + 9.4200e-8 * Tc**4
    ) * 1e5

    # Saturated liquid density rho_l [kg/m^3] (accurate to < 0.05%)
    rho_l = (
        907.88
        - 4.4175 * Tc
        - 1.8384e-2 * Tc**2
        - 1.9830e-4 * Tc**3
        - 2.6815e-6 * Tc**4
    )

    G_spi = np.sqrt(2.0 * rho_l * dP)

    if Pv <= Pc:
        return G_spi, G_spi, np.inf, Pv

    # Isentropic expansion to Pc = 15 bar: G_hem = rho2 * sqrt(2 * (h1 - h2))
    # Direct polynomial fit to CoolProp G_hem [kg/m^2/s] at Pc = 15 bar (accurate to < 0.1%)
    G_hem = (
        14933.0
        - 118.42 * Tc
        - 0.6540 * Tc**2
        + 0.0081 * Tc**3
    )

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
