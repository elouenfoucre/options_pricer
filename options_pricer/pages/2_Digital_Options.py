import streamlit as st
import numpy as np
from scipy.stats import norm
import plotly.express as px

st.set_page_config(page_title="Digital Options", layout="wide")
st.title("Digital Option Pricer")

# --- Inputs (top sidebar style for compactness) ---
st.sidebar.header("Inputs")
S = st.sidebar.number_input("Spot Price (S)", value=100.0, step=1.0)
K = st.sidebar.number_input("Strike Price (K)", value=100.0, step=1.0)
T = st.sidebar.number_input("Maturity (years)", value=1.0, step=0.1)
r = st.sidebar.number_input("Risk-Free Rate (r)", value=0.05, step=0.01)
sigma = st.sidebar.number_input("Volatility (σ)", value=0.2, step=0.01)
option_type = st.sidebar.radio("Option Type", ["Digital Call", "Digital Put"])

# --- Digital Greeks function ---
def digital_option(S, K, T, r, sigma, option_type="Digital Call"):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    pdf_d2 = norm.pdf(d2)

    if option_type == "Digital Call":
        price = np.exp(-r*T) * norm.cdf(d2)
        delta = np.exp(-r*T) * pdf_d2 / (S * sigma * np.sqrt(T))
        gamma = -np.exp(-r*T) * pdf_d2 * d1 / (S**2 * sigma**2 * T)
        vega = -S * np.exp(-r*T) * pdf_d2 * d1 / sigma
        theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T))) * np.exp(-r*T) + r * price
        rho = -T * price
    else:
        price = np.exp(-r*T) * norm.cdf(-d2)
        delta = -np.exp(-r*T) * pdf_d2 / (S * sigma * np.sqrt(T))
        gamma = -np.exp(-r*T) * pdf_d2 * d1 / (S**2 * sigma**2 * T)
        vega = -S * np.exp(-r*T) * pdf_d2 * d1 / sigma
        theta = (-S * norm.pdf(d1) * sigma / (2 * np.sqrt(T))) * np.exp(-r*T) - r * price
        rho = -T * price

    return price, delta, gamma, vega, theta, rho

# --- Compute ---
price, delta, gamma, vega, theta, rho = digital_option(S, K, T, r, sigma, option_type)

# --- Top row: Sensitivities (left) | Price + Payoff (right) ---
col1, col2 = st.columns([1,2])

with col1:
    st.subheader("Sensitivities")

    # Color-coded interpretation
    delta_msg = f"<span style='color:blue'>📈 Long Delta</span>" if delta > 0 else f"<span style='color:red'>📉 Short Delta</span>"
    gamma_msg = f"<span style='color:blue'>📈 Long Gamma</span>" if gamma > 0 else f"<span style='color:red'>📉 Short Gamma</span>"
    vega_msg  = f"<span style='color:blue'>📈 Long Vega</span>" if vega > 0 else f"<span style='color:red'>📉 Short Vega</span>"
    theta_msg = f"<span style='color:blue'>📈 Long Theta</span>" if theta > 0 else f"<span style='color:red'>📉 Short Theta</span>"
    rho_msg   = f"<span style='color:blue'>📈 Long Rho</span>" if rho > 0 else f"<span style='color:red'>📉 Short Rho</span>"

    st.markdown(f"Delta: {delta:.4f} → {delta_msg}", unsafe_allow_html=True)
    st.markdown(f"Gamma: {gamma:.4f} → {gamma_msg}", unsafe_allow_html=True)
    st.markdown(f"Vega: {vega:.4f} → {vega_msg}", unsafe_allow_html=True)
    st.markdown(f"Theta: {theta:.4f} → {theta_msg}", unsafe_allow_html=True)
    st.markdown(f"Rho: {rho:.4f} → {rho_msg}", unsafe_allow_html=True)

with col2:
    st.subheader("Price and Payoff")
    st.write(f"**{option_type} Price:** {price:.4f}")

    payoff_spots = np.linspace(S*0.5, S*1.5, 200)
    if option_type == "Digital Call":
        payoff = np.where(payoff_spots > K, 1, 0)
    else:
        payoff = np.where(payoff_spots < K, 1, 0)

    fig_payoff = px.line(
        x=payoff_spots, y=payoff,
        labels={"x": "Underlying Price at Maturity", "y": "Payoff"},
        title=f"{option_type} Payoff"
    )
    fig_payoff.update_layout(width=600, height=300, yaxis=dict(range=[-0.1, 1.1]))
    st.plotly_chart(fig_payoff, use_container_width=False)

# --- Second row: Greeks plots ---
st.subheader("Greeks vs Spot Price")
spot_range = np.linspace(S*0.5, S*1.5, 100)

deltas = [digital_option(s, K, T, r, sigma, option_type)[1] for s in spot_range]
gammas = [digital_option(s, K, T, r, sigma, option_type)[2] for s in spot_range]
vegas  = [digital_option(s, K, T, r, sigma, option_type)[3] for s in spot_range]

c1, c2, c3 = st.columns(3)

with c1:
    fig_delta = px.line(x=spot_range, y=deltas, title="Delta vs Spot")
    st.plotly_chart(fig_delta, use_container_width=True)

with c2:
    fig_gamma = px.line(x=spot_range, y=gammas, title="Gamma vs Spot")
    st.plotly_chart(fig_gamma, use_container_width=True)

with c3:
    fig_vega = px.line(x=spot_range, y=vegas, title="Vega vs Spot")
    st.plotly_chart(fig_vega, use_container_width=True)
