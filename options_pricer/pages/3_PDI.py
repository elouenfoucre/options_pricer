import streamlit as st
import numpy as np
from scipy.stats import norm
import plotly.express as px

st.set_page_config(page_title="Barrier Options", layout="wide")
st.title("Barrier Option Pricer – Put Down-and-In")

# --- Inputs ---
st.sidebar.header("Inputs")
S = st.sidebar.number_input("Spot Price (S)", value=100.0, step=1.0)
K = st.sidebar.number_input("Strike Price (K)", value=100.0, step=1.0)
H = st.sidebar.number_input("Barrier Level (H)", value=60.0, step=1.0)
T = st.sidebar.number_input("Maturity (years)", value=1.0, step=0.1)
r = st.sidebar.number_input("Risk-Free Rate (r)", value=0.05, step=0.01)
sigma = st.sidebar.number_input("Volatility (σ)", value=0.2, step=0.01)

# --- Helper functions ---
def d1_d2(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2

def vanilla_put(S, K, T, r, sigma):
    d1, d2 = d1_d2(S, K, T, r, sigma)
    return K*np.exp(-r*T)*norm.cdf(-d2) - S*norm.cdf(-d1)

def down_and_out_put(S, K, H, T, r, sigma):
    if H >= S:  # already knocked out
        return 0.0
    lamb = (r + 0.5*sigma**2)/(sigma**2)
    y = (np.log(H**2/(S*K))/(sigma*np.sqrt(T)) + lamb*sigma*np.sqrt(T))
    d1, d2 = d1_d2(S,K,T,r,sigma)
    term1 = (K*np.exp(-r*T))*((H/S)**(2*lamb-2) * norm.cdf(-y) - norm.cdf(-d2))
    term2 = S*((H/S)**(2*lamb) * norm.cdf(-y + sigma*np.sqrt(T)) - norm.cdf(-d1))
    return term1 + term2

def down_and_in_put(S, K, H, T, r, sigma):
    return vanilla_put(S,K,T,r,sigma) - down_and_out_put(S,K,H,T,r,sigma)

# --- Greeks (finite differences) for LONG PDI ---
def barrier_greeks(S, K, H, T, r, sigma):
    h = 0.01 * S
    eps = 0.01

    base = down_and_in_put(S,K,H,T,r,sigma)
    price_up = down_and_in_put(S+h,K,H,T,r,sigma)
    price_down = down_and_in_put(S-h,K,H,T,r,sigma)
    delta = (price_up - price_down) / (2*h)
    gamma = (price_up - 2*base + price_down) / (h**2)

    price_vol_up = down_and_in_put(S,K,H,T,r,sigma+eps)
    vega = (price_vol_up - base) / eps

    price_time_up = down_and_in_put(S,K,H,T+eps,r,sigma)
    theta = (price_time_up - base) / eps * (-1)

    price_rate_up = down_and_in_put(S,K,H,T,r+eps,sigma)
    rho = (price_rate_up - base) / eps

    return base, delta, gamma, vega, theta, rho

# --- Compute LONG PDI Greeks ---
price, delta, gamma, vega, theta, rho = barrier_greeks(S,K,H,T,r,sigma)

# --- Top row: Sensitivities (left) | Price + Payoff (right) ---
col1, col2 = st.columns([1,2])

with col1:
    st.subheader("Sensitivities")

    def format_greek(name, value):
        if value > 0:
            return f"{name}: {value:.4f} → <span style='color:blue'>Long {name}</span>"
        elif value < 0:
            return f"{name}: {value:.4f} → <span style='color:red'>Short {name}</span>"
        else:
            return f"{name}: {value:.4f} → Flat {name}"

    st.markdown(format_greek("Delta", delta), unsafe_allow_html=True)
    st.markdown(format_greek("Gamma", gamma), unsafe_allow_html=True)
    st.markdown(format_greek("Vega", vega), unsafe_allow_html=True)
    st.markdown(format_greek("Theta", theta), unsafe_allow_html=True)
    st.markdown(format_greek("Rho", rho), unsafe_allow_html=True)


with col2:
    st.subheader("Price and Payoff")
    st.write(f"**Long Down-and-In Put Price:** {price:.4f}")

    payoff_spots = np.linspace(S*0.5, S*1.5, 200)
    payoff_long = np.where(payoff_spots < K, K - payoff_spots, 0)
    payoff_long = np.where(payoff_spots <= H, payoff_long, 0)  # only if barrier touched
    payoff = payoff_long  # long position

    fig_payoff = px.line(
        x=payoff_spots, y=payoff,
        labels={"x": "Underlying Price at Maturity", "y": "Payoff"},
        title="Long Down-and-In Put Payoff"
    )
    fig_payoff.update_layout(width=600, height=300)
    st.plotly_chart(fig_payoff, use_container_width=False)

# --- Second row: Greeks vs Spot ---
st.subheader("Greeks vs Spot Price")
spot_range = np.linspace(S*0.5, S*1.5, 100)
deltas = [barrier_greeks(s,K,H,T,r,sigma)[1] for s in spot_range]
gammas = [barrier_greeks(s,K,H,T,r,sigma)[2] for s in spot_range]
vegas  = [barrier_greeks(s,K,H,T,r,sigma)[3] for s in spot_range]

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

# --- Third row: Theta vs Time, Rho vs Rates ---
st.subheader("Time and Rates Sensitivities (Long)")
time_range = np.linspace(0.05, T, 50)
thetas = [barrier_greeks(S,K,H,t,r,sigma)[4] for t in time_range]
rhos = [barrier_greeks(S,K,H,T,rr,sigma)[5] for rr in np.linspace(0.0, r*2 if r > 0 else 0.1, 50)]

c4, c5 = st.columns(2)
with c4:
    fig_theta = px.line(x=time_range, y=thetas, title="Theta vs Time")
    st.plotly_chart(fig_theta, use_container_width=True)

with c5:
    fig_rho = px.line(x=np.linspace(0.0, r*2 if r > 0 else 0.1, 50), y=rhos, title="Rho vs Rates")
    st.plotly_chart(fig_rho, use_container_width=True)
