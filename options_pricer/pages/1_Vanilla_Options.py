import streamlit as st
import numpy as np
from scipy.stats import norm
import plotly.express as px

st.set_page_config(page_title="Vanilla Options", layout="wide")
st.title("Black-Scholes Option Pricer")

# --- Inputs (sidebar) ---
st.sidebar.header("Inputs")
S = st.sidebar.number_input("Spot Price (S)", value=100.0, step=1.0)
K = st.sidebar.number_input("Strike Price (K)", value=100.0, step=1.0)
T = st.sidebar.number_input("Maturity (years)", value=1.0, step=0.1)
r = st.sidebar.number_input("Risk-Free Rate (r)", value=0.05, step=0.01)
sigma = st.sidebar.number_input("Volatility (σ)", value=0.2, step=0.01)
option_type = st.sidebar.radio("Option Type", ["call", "put"])

# --- Black-Scholes formula ---
def black_scholes_price(S, K, T, r, sigma, option_type="call"):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    if option_type == "call":
        price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    else:
        price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

    return price, d1, d2

# --- Greeks ---
def option_greeks(S, K, T, r, sigma, option_type="call"):
    price, d1, d2 = black_scholes_price(S, K, T, r, sigma, option_type)

    delta = norm.cdf(d1) if option_type == "call" else norm.cdf(d1) - 1
    gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
    vega = S * norm.pdf(d1) * np.sqrt(T) / 100

    if option_type == "call":
        theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
                 - r * K * np.exp(-r*T) * norm.cdf(d2)) / 365
        rho = K * T * np.exp(-r*T) * norm.cdf(d2) / 100
    else:
        theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
                 + r * K * np.exp(-r*T) * norm.cdf(-d2)) / 365
        rho = -K * T * np.exp(-r*T) * norm.cdf(-d2) / 100

    return price, delta, gamma, vega, theta, rho

# --- Compute ---
price, delta, gamma, vega, theta, rho = option_greeks(S, K, T, r, sigma, option_type)

# --- Top row: Sensitivities (left) | Price + Payoff (right) ---
col1, col2 = st.columns([1,2])

with col1:
    st.subheader("Sensitivities")

    # Color-coded interpretation
    delta_msg = f"<span style='color:blue'>Long Delta</span>" if delta > 0 else f"<span style='color:red'>Short Delta</span>"
    gamma_msg = f"<span style='color:blue'>Long Gamma</span>" if gamma > 0 else f"<span style='color:red'>Short Gamma</span>"
    vega_msg  = f"<span style='color:blue'>Long Vega</span>" if vega > 0 else f"<span style='color:red'>Short Vega</span>"
    theta_msg = f"<span style='color:blue'>Long Theta</span>" if theta > 0 else f"<span style='color:red'>Short Theta</span>"
    rho_msg   = f"<span style='color:blue'>Long Rho</span>" if rho > 0 else f"<span style='color:red'>Short Rho</span>"

    st.markdown(f"Delta: {delta:.4f} → {delta_msg}", unsafe_allow_html=True)
    st.markdown(f"Gamma: {gamma:.4f} → {gamma_msg}", unsafe_allow_html=True)
    st.markdown(f"Vega: {vega:.4f} → {vega_msg}", unsafe_allow_html=True)
    st.markdown(f"Theta: {theta:.4f} → {theta_msg}", unsafe_allow_html=True)
    st.markdown(f"Rho: {rho:.4f} → {rho_msg}", unsafe_allow_html=True)

with col2:
    st.subheader("Price and Payoff")
    st.write(f"**{option_type.capitalize()} Price:** {price:.4f}")

    payoff_spots = np.linspace(S*0.5, S*1.5, 200)
    if option_type == "call":
        payoff = np.maximum(payoff_spots - K, 0)
    else:
        payoff = np.maximum(K - payoff_spots, 0)

    fig_payoff = px.line(
        x=payoff_spots, y=payoff,
        labels={"x": "Underlying Price at Maturity", "y": "Payoff"},
        title=f"{option_type.capitalize()} Payoff"
    )
    fig_payoff.update_layout(width=600, height=300)
    st.plotly_chart(fig_payoff, use_container_width=False)

# --- Second row: Greeks plots (Delta, Gamma, Vega) ---
st.subheader("Greeks vs Spot Price")
spot_range = np.linspace(S*0.5, S*1.5, 100)

deltas = [option_greeks(s, K, T, r, sigma, option_type)[1] for s in spot_range]
gammas = [option_greeks(s, K, T, r, sigma, option_type)[2] for s in spot_range]
vegas  = [option_greeks(s, K, T, r, sigma, option_type)[3] for s in spot_range]

c1, c2, c3 = st.columns(3)

with c1:
    delta_color = "blue" if delta > 0 else "red"
    fig_delta = px.line(x=spot_range, y=deltas, title="Delta vs Spot")
    fig_delta.update_traces(line=dict(color=delta_color))
    st.plotly_chart(fig_delta, use_container_width=True)

with c2:
    gamma_color = "blue" if gamma > 0 else "red"
    fig_gamma = px.line(x=spot_range, y=gammas, title="Gamma vs Spot")
    fig_gamma.update_traces(line=dict(color=gamma_color))
    st.plotly_chart(fig_gamma, use_container_width=True)

with c3:
    vega_color = "blue" if vega > 0 else "red"
    fig_vega = px.line(x=spot_range, y=vegas, title="Vega vs Spot")
    fig_vega.update_traces(line=dict(color=vega_color))
    st.plotly_chart(fig_vega, use_container_width=True)

# --- Third row: Theta vs Time, Rho vs Rates ---
st.subheader("Time and Rates Sensitivities")
time_range = np.linspace(0.05, T, 50)
thetas = [option_greeks(S, K, t, r, sigma, option_type)[4] for t in time_range]
rate_range = np.linspace(0.0, r*2 if r > 0 else 0.1, 50)
rhos = [option_greeks(S, K, T, rr, sigma, option_type)[5] for rr in rate_range]

c4, c5 = st.columns(2)

with c4:
    theta_color = "blue" if theta > 0 else "red"
    fig_theta = px.line(x=time_range, y=thetas, title="Theta vs Time")
    fig_theta.update_traces(line=dict(color=theta_color))
    st.plotly_chart(fig_theta, use_container_width=True)

with c5:
    rho_color = "blue" if rho > 0 else "red"
    fig_rho = px.line(x=rate_range, y=rhos, title="Rho vs Rates")
    fig_rho.update_traces(line=dict(color=rho_color))
    st.plotly_chart(fig_rho, use_container_width=True)
