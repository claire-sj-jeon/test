import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

st.set_page_config(page_title="N2O Pintle-Orifice Sizing", layout="wide", initial_sidebar_state="collapsed")

BLUE, RED, NAVY = "#242998", "#D71920", "#101626"
BLUE_LT, INK = "#8F97FF", "#EEF0FA"   # lighter tint of BLUE for lines/text on NAVY

st.markdown(
    f"""
    <style>
        header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stSidebar"] {{ display: none; }}
        .block-container {{ padding: 1rem 1.4rem 1rem; max-width: 100%; }}
        html, body, [data-testid="stAppViewContainer"] {{ background: {NAVY}; }}
        h1.ttl {{ font-size: clamp(1.1rem, 2.2vw, 1.8rem); margin: 0 0 .6rem; font-weight: 700;
                  border-left: 6px solid {RED}; padding-left: .7rem; color: {INK}; }}
        h1.ttl span {{ color: {BLUE_LT}; font-weight: 500; }}
        .panel {{ background: #171E38; border: 1px solid {BLUE}; border-radius: 12px; padding: .8rem 1rem; }}
        .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: .7rem; margin-bottom: .7rem; }}
        .kpi {{ background: {BLUE}; border-radius: 12px; padding: .7rem .9rem; }}
        .kpi.red {{ background: {RED}; }}
        .kpi .lab {{ font-size: .8rem; opacity: .85; text-transform: uppercase; letter-spacing: .05em; }}
        .kpi .val {{ font-size: clamp(1.4rem, 2.6vw, 2.2rem); font-weight: 700; line-height: 1.15; overflow-wrap: anywhere; }}
        .kpi .val small {{ font-size: .5em; font-weight: 500; opacity: .85; }}
        table.st {{ width: 100%; border-collapse: collapse; font-size: .92rem; }}
        table.st th {{ text-align: left; color: {BLUE_LT}; font-size: .75rem; text-transform: uppercase;
                      letter-spacing: .06em; padding: .45rem 0 .15rem; border: 0; }}
        table.st td {{ padding: .22rem 0; border: 0; overflow-wrap: anywhere; }}
        table.st td:last-child {{ text-align: right; font-variant-numeric: tabular-nums; font-weight: 600; }}
        .warn {{ margin-top: .7rem; border-left: 5px solid {RED}; background: rgba(215,25,32,.14);
                 padding: .55rem .8rem; border-radius: 6px; font-size: .9rem; }}
        [data-testid="stSlider"] label p {{ font-size: .9rem; font-weight: 600; color: {INK}; }}
    </style>
    """,
    unsafe_allow_html=True,
)

MDOT_DESIGN = 1.21134  # kg/s, Table 4
PC = 15e5              # Pa, chamber pressure


# --- N2O saturated-liquid property tables (CoolProp, -30..30 °C in 1 °C steps; Pc = 15 bar) ---
# Lookup + linear interpolation: exact to CoolProp, no heavy dependency at runtime.
_T_C = np.arange(-30.0, 30.5, 1.0)
_PV_BAR = np.array([13.172, 13.604, 14.046, 14.499, 14.962, 15.436, 15.921, 16.416, 16.923, 17.441, 17.971, 18.512, 19.066, 19.631, 20.208, 20.797, 21.399, 22.013, 22.641, 23.281, 23.934, 24.600, 25.280, 25.973, 26.680, 27.401, 28.136, 28.885, 29.649, 30.428, 31.221, 32.029, 32.852, 33.691, 34.546, 35.416, 36.302, 37.205, 38.124, 39.059, 40.012, 40.982, 41.969, 42.974, 43.996, 45.037, 46.097, 47.175, 48.272, 49.389, 50.525, 51.682, 52.859, 54.057, 55.277, 56.518, 57.782, 59.069, 60.380, 61.715, 63.075])
_RHO_L = np.array([1037.75, 1033.91, 1030.05, 1026.16, 1022.24, 1018.29, 1014.31, 1010.30, 1006.25, 1002.18, 998.07, 993.93, 989.75, 985.54, 981.29, 977.00, 972.67, 968.30, 963.89, 959.44, 954.93, 950.39, 945.79, 941.15, 936.45, 931.70, 926.89, 922.03, 917.11, 912.12, 907.07, 901.95, 896.75, 891.49, 886.14, 880.71, 875.20, 869.59, 863.89, 858.08, 852.17, 846.14, 839.99, 833.71, 827.28, 820.71, 813.97, 807.06, 799.96, 792.65, 785.10, 777.31, 769.23, 760.84, 752.09, 742.93, 733.31, 723.14, 712.31, 700.70, 688.11])
_G_HEM = np.array([0, 0, 0, 0, 0, 8498, 11200, 12761, 13794, 14529, 15079, 15504, 15843, 16119, 16347, 16540, 16704, 16846, 16969, 17078, 17175, 17261, 17339, 17410, 17474, 17532, 17586, 17636, 17681, 17724, 17763, 17800, 17834, 17867, 17897, 17925, 17951, 17976, 17999, 18021, 18041, 18060, 18077, 18094, 18109, 18122, 18135, 18146, 18155, 18164, 18171, 18176, 18179, 18181, 18181, 18178, 18173, 18165, 18154, 18138, 18117])  # kg/m^2/s, isentropic expansion to Pc


def fluxes(T, dP, Pc=PC):
    """Mass fluxes (kg/m^2/s) for saturated N2O liquid at T [K] dropping dP [Pa] into Pc (15 bar)."""
    Tc = T - 273.15
    Pv = np.interp(Tc, _T_C, _PV_BAR) * 1e5
    rho_l = np.interp(Tc, _T_C, _RHO_L)
    G_spi = np.sqrt(2.0 * rho_l * dP)
    if Pv <= Pc:
        return G_spi, G_spi, np.inf, Pv
    G_hem = np.interp(Tc, _T_C, _G_HEM)
    kappa = np.sqrt(dP / (Pv - Pc))
    return G_spi, G_hem, kappa, Pv


def g_nhne(G_spi, G_hem, k):
    return G_spi if np.isinf(k) else k / (1 + k) * G_spi + 1 / (1 + k) * G_hem


def diameter_mm(G, Cd, n):
    """Orifice diameter giving MDOT_DESIGN through n holes."""
    return 1e3 * np.sqrt(MDOT_DESIGN / (Cd * G * n * np.pi / 4))


# --- Header + controls (main area: no sidebar, so the plot keeps the full width) ---
st.markdown('<h1 class="ttl">N₂O oxidizer orifice sizing <span>· NHNE model</span></h1>', unsafe_allow_html=True)

with st.container(border=True):
    c1, c2, c3, c4, c5, c6 = st.columns([1, 1, 1, 1, 1, .8], gap="medium")
    T_c = c1.slider("Tank temp (°C)", -30.0, 30.0, -15.0, step=0.5)
    dP_bar = c2.slider("Oxidizer ΔP (bar)", 1.0, 15.0, 5.0, step=0.25)
    Cd = c3.slider("Discharge coeff. C_d", 0.50, 0.85, 0.63, step=0.01)
    n = c4.slider("Orifices", 10, 80, 40, step=1)
    k_manual = c5.slider("κ (manual)", 0.1, 5.0, 1.0, step=0.05)
    c6.markdown("<div style='height:1.6rem'></div>", unsafe_allow_html=True)
    use_calc_k = c6.checkbox("Use calculated κ", value=False)

# --- Calculations ---
T = T_c + 273.15
dP = dP_bar * 1e5
Gs, Gh, k_calc, Pv = fluxes(T, dP)
k = k_calc if use_calc_k else k_manual
Gk = g_nhne(Gs, Gh, k)

A_tot = MDOT_DESIGN / (Cd * Gk) * 1e6
P1 = (PC + dP) / 1e5

col_plot, col_stats = st.columns([2.3, 1], gap="medium")

with col_plot:
    d = np.linspace(0.1, 3.5, 300)
    area = lambda dm: n * np.pi / 4 * (dm * 1e-3) ** 2

    plt.rcParams.update({"font.size": 12, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK})
    fig, ax = plt.subplots(figsize=(9, 4.9), dpi=150, facecolor=NAVY)
    ax.set_facecolor(NAVY)
    ax.fill_between(d, Cd * area(d) * Gh, Cd * area(d) * Gs, color=BLUE, alpha=0.55, lw=0,
                    label="Two-phase envelope")

    for G, c, lw, lab in [
        (Gh, BLUE_LT, 2.2, "HEM (full boiling)"),
        (Gs, "#C9CCF5", 2.2, "SPI (no boiling)"),
        (Gk, RED, 3.2, f"NHNE (κ = {k:.2f})"),
    ]:
        dd = diameter_mm(G, Cd, n)
        ax.plot(d, Cd * area(d) * G, color=c, lw=lw, label=f"{lab}: d = {dd:.2f} mm")
        ax.plot(dd, MDOT_DESIGN, "o", color=c, markersize=9, markeredgecolor=NAVY, markeredgewidth=1.5, zorder=5)

    ax.axhline(MDOT_DESIGN, color="white", ls="--", lw=1.4, label=f"Design flow = {MDOT_DESIGN} kg/s")
    ax.set(xlim=(0, 3.5), ylim=(0, 2.0), xlabel="Orifice diameter (mm)", ylabel="Mass flow (kg/s)")
    ax.set_title(f"{n} orifices, T_tank = {T_c:.1f} °C", color=INK, fontsize=13, pad=10)
    ax.grid(True, color=INK, alpha=0.12)
    for sp in ax.spines.values():
        sp.set_color(BLUE_LT); sp.set_alpha(0.5)
    leg = ax.legend(loc="lower right", fontsize=10.5, facecolor="#171E38", edgecolor=BLUE, framealpha=0.95)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

with col_stats:
    st.markdown(
        f"""
        <div class="kpis">
          <div class="kpi red"><div class="lab">Total orifice area</div><div class="val">{A_tot:.1f} <small>mm²</small></div></div>
          <div class="kpi"><div class="lab">Hole diameter (NHNE)</div><div class="val">{diameter_mm(Gk, Cd, n):.2f} <small>mm</small></div></div>
        </div>
        <div class="panel">
          <table class="st">
            <tr><th colspan="2">Pressures</th></tr>
            <tr><td>Vapor pressure P<sub>v</sub></td><td>{Pv/1e5:.2f} bar</td></tr>
            <tr><td>Inlet pressure</td><td>{P1:.2f} bar</td></tr>
            <tr><td>Chamber pressure P<sub>c</sub></td><td>{PC/1e5:.2f} bar</td></tr>
            <tr><th colspan="2">Mass flux · κ</th></tr>
            <tr><td>G<sub>SPI</sub></td><td>{Gs:,.0f} kg/m²·s</td></tr>
            <tr><td>G<sub>HEM</sub></td><td>{Gh:,.0f} kg/m²·s</td></tr>
            <tr><td>κ calculated</td><td>{k_calc:.3f}</td></tr>
            <tr><td>κ used</td><td>{k:.3f}</td></tr>
          </table>
          {'<div class="warn">Inlet pressure is below P<sub>v</sub>: flashing starts upstream.</div>' if P1 < Pv / 1e5 else ''}
        </div>
        """,
        unsafe_allow_html=True,
    )
