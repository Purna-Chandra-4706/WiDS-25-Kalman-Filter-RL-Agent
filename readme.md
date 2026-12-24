# Kalman-Filtered Trend Trader: Deep RL Portfolio Optimization

A quantitative finance and deep reinforcement learning project exploring risk-aware, multi-asset portfolio optimization. The project combines **state-space modeling (Kalman Filtering)** for extracting time-varying momentum signals with a **Deep Q-Network (DQN)** agent trained in a custom trading environment that accounts for transaction costs and volatility.

---

## Project Highlights

- **Multi-Asset Universe (2015–2024):** Dynamic allocation across **Bitcoin (`BTC-USD`)**, **Nifty 50 (`^NSEI`)**, **Gold Futures (`GC=F`)**, and **Cash (`^IRX`)**.
- **Kalman Filter Feature Engineering:** Estimates time-varying intercept ($\alpha_t$) and momentum ($\beta_t$) signals along with prediction errors, combined with 20-day rolling volatility and 60-day Rate of Change (`roc_60`).
- **Custom RL Portfolio Environment:** Simulates daily rebalancing decisions with explicit transaction cost modeling, trade validation checks, volatility-adjusted rewards, and defensive cash-allocation penalties.
- **Deep Q-Network (DQN) Agent:** Built in **PyTorch** with a fully connected neural network (`16 -> 64 -> 64 -> 13`), experience replay buffer, target network stabilization, and $\epsilon$-greedy exploration.
- **Benchmarking & Evaluation:** Evaluates out-of-sample test performance against a **Nifty 50 buy-and-hold** benchmark using total return, annualized return, annualized volatility, **Sharpe ratio**, and maximum drawdown.

---

## Repository Structure

```text
.
├── Final Project/
│   ├── Assets_2015_2024.csv       # Historical daily close prices (BTC, Nifty 50, Gold, IRX)
│   ├── pro.py                     # End-to-end Kalman + DQN portfolio optimization pipeline
│   └── WiDS_25_Final_Assignment.pdf
├── Week 1/                        # Statistical learning, OLS diagnostics & fairness/SHAP study
│   ├── Q1/                        # Regression diagnostics & linear regression dataset
│   ├── Q2/                        # Salary prediction fairness analysis & SHAP plots
│   └── Q3/                        # Deep neural network experiments
├── Week 2/                        # MSFT time-series modeling & Kalman-filtered signals
│   └── final.py
├── Week 3/                        # Reinforcement learning foundations (Q-Learning & DQN)
│   ├── task2.py
│   └── task3.py
├── requirements.txt               # Python dependencies
└── readme.md
```

---

## Progression & Methodology

### Phase 1: Statistical Learning & Model Diagnostics (`Week 1/`)
- Multiple Linear Regression and OLS foundations, residual diagnostics (Q–Q plots, leverage, Cook's Distance), and multicollinearity analysis.
- Fairness case study on salary prediction evaluating MAE by group, Demographic Parity, Equal Opportunity, Disparate Impact, and SHAP feature attributions.

### Phase 2: Time-Series Modeling & Kalman Signals (`Week 2/`)
- Feature engineering on **MSFT** daily prices (2015–2024): 20/60-day moving averages, rolling volatility, momentum spread, volume ratios, and 60-day ROC.
- State-space **Kalman Filter** (`pykalman`) estimating time-varying momentum ($\beta_t$) and prediction errors for next-day return prediction and Long/Short/Neutral signal generation with 0.1% transaction costs.

### Phase 3: Reinforcement Learning Foundations (`Week 3/`)
- Implemented **Tabular Q-Learning** and **Deep Q-Networks (DQN)** on Gymnasium's `MountainCar-v0` environment.
- Explored experience replay, target networks, $\epsilon$-greedy exploration decay, reward sparsity, and stability trade-offs in continuous state spaces.

### Phase 4: Multi-Asset Portfolio Optimization (`Final Project/`)
- **State Space (16 features):** Standardized per-asset Kalman $\beta$, Kalman prediction error, 20-day rolling volatility, and 60-day ROC across all 4 assets (80/20 chronological train–test split).
- **Action Space (13 discrete actions):** Hold or rebalance 10% of portfolio value between any pair of assets.
- **Reward Design:** Daily portfolio return minus an annealed volatility penalty, transaction costs deducted in cash, validation penalties for invalid trades, and a cash-hoarding ("boredom") penalty to encourage active allocation.
- **Outputs:** Prints side-by-side metric comparison against Nifty 50 buy-and-hold and generates:
  - `Comparison_vol0.9.png` — Portfolio value curve vs. Nifty 50 buy-and-hold
  - `Assets_vol0.9.png` — Stacked area chart of dynamic asset weights over the test period

---

## Setup & Usage

1. **Clone the repository**
   ```bash
   git clone https://github.com/Purna-Chandra-4706/WiDS-25-Kalman-Filter-RL-Agent.git
   cd WiDS-25-Kalman-Filter-RL-Agent
   ```

2. **Create a virtual environment and install dependencies**
   ```bash
   python3 -m venv venv
   source venv/bin/activate      # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Run the main portfolio optimization pipeline**
   ```bash
   cd "Final Project"
   python pro.py
   ```
   *(The historical dataset `Assets_2015_2024.csv` is already included; to re-download fresh data from Yahoo Finance, uncomment the `yfinance` download block at the top of `pro.py`.)*

---

## Tech Stack

- **Language:** Python
- **Deep Learning:** PyTorch
- **State-Space / Stats:** `pykalman`, SciPy, scikit-learn
- **Data & Finance:** Pandas, NumPy, `yfinance`
- **Visualization:** Matplotlib, Seaborn
- **RL Environment:** Gymnasium
