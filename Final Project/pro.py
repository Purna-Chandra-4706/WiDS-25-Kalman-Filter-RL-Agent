import torch
import torchvision
from torchvision import transforms, datasets
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import yfinance as yf
import pandas as pd
import numpy as np
from collections import deque
import random

from pykalman import KalmanFilter

from scipy import stats
# from sklearn.linear_model import LinearRegression

import matplotlib.pyplot as plt
import seaborn as sns

import sys


'''
Use for downloading at first, uncomment the following lines
'''
# assets = ["BTC-USD", "^NSEI", "GC=F", "^IRX"]
# df = yf.download(
#     assets,
#     start="2015-01-01",
#     end="2024-12-31",
#     progress=True,
#     auto_adjust = True
# )["Close"]


# df.to_csv("Assets_2015_2024.csv")

df = pd.read_csv("./Assets_2015_2024.csv", index_col= 0, parse_dates = True)


# DATA PREPROCESSING
# ffill was chosen to retain the data and avoid unneccesary noise
df = df.ffill().bfill() # No NaNs now

# Converting rf to cummulative return to make it +ve for using "log"
rf = (df["^IRX"]/100)/252 # ^IRX represents an Annualized Percentage Yield on everyday
df["^IRX"] = (1 + rf).cumprod()

log_prices = np.log(df)
log_ret = log_prices.diff().fillna(0)
log_ret_lag = log_ret.shift(1).fillna(0)

vol_20 = log_ret.rolling(20, center = False).std()
roc_60 = df.pct_change(60)

# Kalman Filter

def f1_Kalman(x, y):
    # k = x.shape[1] + 1 if isinstance(x, pd.DataFrame) else 2 # No.of features + 1 for intercept
    k = 2
    n = len(y)
    # Observation Matrix: [1, x]
    obs_mat = np.zeros((n, 1, k))
    obs_mat[:, 0, 0] = 1.0
    obs_mat[:, 0, 1] = x.values

    trans_cov = np.diag([1e-5, 1e-3]) # Q
    kf = KalmanFilter(
        n_dim_obs= 1,
        n_dim_state= k,
        initial_state_mean=np.zeros(k),
        initial_state_covariance=np.eye(k),
        transition_matrices=np.eye(k),
        observation_matrices=obs_mat,
        observation_covariance=0.5,  # R
        transition_covariance=trans_cov
    )                          
    
    # Run filter on the whole history
    state_means, _ = kf.filter(y.values)
    return state_means


def states(asset):
    states = f1_Kalman(log_ret_lag[asset] , log_ret[asset])
    return states

states_bc = states("BTC-USD")
states_nf50 = states("^NSEI")
states_gold = states("GC=F")
states_cash = states("^IRX")


kalman_alpha = pd.DataFrame({
    "BTC-USD": states_bc[:, 0],
    "^NSEI": states_nf50[:, 0],
    "GC=F": states_gold[:, 0],
    "^IRX": states_cash[:, 0]
}, index = log_ret.index)
kalman_beta = pd.DataFrame({
    "BTC-USD": states_bc[:, 1],
    "^NSEI": states_nf50[:, 1],
    "GC=F": states_gold[:, 1],
    "^IRX": states_cash[:, 1]
}, index = log_ret.index)

kalman_pred = kalman_alpha + kalman_beta * log_ret_lag
kalman_error = log_ret - kalman_pred

# [trend strength, trend deviation, risk, long-horizon drift]
features = pd.concat({
    "beta": kalman_beta,
    "error": kalman_error,
    "vol": vol_20,
    "roc": roc_60
}, axis = 1)

features.dropna(inplace=True)
features = (features - features.mean()) / features.std()
features.columns = [f"{a}_{b}" for a,b in features.columns]

# Split
split = int(0.8 * len(features))
train_idx = features.index[:split]
test_idx  = features.index[split:]

### Sad to say, but ignore "^IRX" for cash

# DQN implementation

class DNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.s = nn.Linear(16, 64)
        self.l1 = nn.Linear(64, 64)
        self.r = nn.Linear(64, 13)

    def forward(self, x):
        x = F.relu(self.s(x))
        x = F.relu(self.l1(x))
        x = self.r(x)
        return x

class ReplayBuffer:
    def __init__(self, capacity):
        self.buffer = deque(maxlen = capacity)

    def append(self, state, action, reward, next_state, done):
        self.buffer.append((
            np.asarray(state, dtype=np.float32),
            action, reward,
            np.asarray(next_state, dtype=np.float32),
            done
        ))
        
    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)

        states, actions, rewards, next_states, done = zip(*batch)

        states = torch.from_numpy(np.stack(states))
        actions = torch.tensor(actions, dtype=torch.long).unsqueeze(1)
        rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1)
        next_states = torch.from_numpy(np.stack(next_states))
        done = torch.tensor(done, dtype=torch.float32).unsqueeze(1)

        return states, actions, rewards, next_states, done

    def __len__(self):
        return len(self.buffer)
    
class DQN:
    def __init__(self, lr=0.001, gamma=0.99, buffer_size=10000, batch_size=64):
        self.gamma = gamma
        self.batch_size = batch_size

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu") # Suggested by AI to speedup the training if GPU is available
        
        self.policy_net = DNN().to(self.device)
        self.target_net = DNN().to(self.device)
        
        # Initializing Target weights to match the policy_net
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval() # Since we never train this directly
        
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr)
        self.rb = ReplayBuffer(buffer_size)
        self.criterion = nn.MSELoss() # Or nn.SmoothL1Loss()

    def select_action(self, state, epsilon):
        if np.random.random() < epsilon: # Exploration
            return random.choice(range(13))
        
        # Exploitation
        with torch.no_grad(): # Faster execution
            # Unsqueezed to convert shape from (2,) to (1,2) -> 1 sample, 2 features
            # The DNN expects a batch of inputs, so need to change the shape
            curr_state = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            q_values = self.policy_net(curr_state)
            return q_values.argmax().item()

    def train_step(self):
        states, actions, rewards, next_states, done  = self.rb.sample(self.batch_size)
        
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        done = done.to(self.device)
        
        # Computing Current Q(s,a) using policy net
        # .gather(1, actions) picks the Q-value for the specific action we took(starndardly used - AI)
        current_q_values = self.policy_net(states).gather(1, actions)
        
        # Computing target Q using target net
        with torch.no_grad():
            next_q_values = self.target_net(next_states).max(1)[0].unsqueeze(1) # since max returns (value, index)
            
            # If done, target is just reward, else as usual
            target_q_values = rewards + (self.gamma * next_q_values * (1 - done))
        

        loss = self.criterion(current_q_values, target_q_values)
        
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def update_target_net(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

class PortfolioEnv:
    def __init__(self, prices, features, cash):
        # Fixed attributes
        self.prices = prices.values
        self.prices[:, 3] = 1.0
        self.features = features.values
        self.cash = cash

        self.actions = [i for i in range(13)]
        self.trans_cost = [0.001, 0.001, 0.001, 0.0]

        # (sell, buy)
        # Bitcoin(0), Nifty-50(1), Gold(2), Cash(3)
        self.action_changes = [(-1,-1), (3,0), (0,1), (1,2), (2,1), (3,2), (0,3),
                                (1,0), (2,3), (3,1), (0,2), (1,3), (2,0)]
# These pairs are picked by doing some calucations using the index(in comments - buy, sell)
        
        # Variables
        self.t = 0
        self.start_step = 0
        self.returns = []
        self.portfolio = [0.0, 0.0, 0.0, 0.0] # In terms no.of units/stocks, implicitly calculated on env.reset() which we always do
        self.prev_total_value = self.cash

    '''
    # def buy(self, action):
    #     if not action:
    #         return
        
    #     action = (action * 2) % 13
    #     if action % 3 == 0:
    #         self.portfolio[3] += 10.0
    #         return
    #     action *= 2
    #     if (action % 14) % 6 == 0:
    #         self.portfolio[2] += 10.0
    #     elif (action % 5) != 0 and (action % 5) % 3 == 0:
    #         self.portfolio[0] += 10.0
    #     else:
    #         self.portfolio[1] += 10.0
    #     return
            

    # def sell(self, action):
    #     if not action:
    #         return
        
    #     if action % 4 == 0:
    #         self.portfolio[2] -= 10.0
    #     elif action % 4 == 1:
    #         self.portfolio[3] -= 10.0
    #     elif action % 4 == 2:
    #         self.portfolio[0] -= 10.0
    #     else:
    #         self.portfolio[1] -= 10.0
    #     return
    '''
    def step(self, action, epsilon):
        self.t += 1

        if self.t >= len(self.prices): # Just an out of bounds check to be a robust env
            return self.features[self.t - 1], 0, {
                "portfolio_value": self.prev_total_value,
                "return": 0.0
                }
        
        current_prices = self.prices[self.t]
        curr_portfolio_vals = self.portfolio * current_prices
        total_before_trade = np.sum(curr_portfolio_vals)

        s, b = self.action_changes[action]
        penalty = 0

        if s != b: # i.e, for only those days where we actually trade, not passive days
            trade_val = 0.1 * total_before_trade
            trans_cost = trade_val * (self.trans_cost[s] + self.trans_cost[b])

            # VALIDATION CHECK 1: Do we have the asset to sell?
            if curr_portfolio_vals[s] < trade_val:
                penalty = -0.5
            # VALIDATION CHECK 2: Can Cash afford the transaction cost?
            else:
                sell_units = trade_val / current_prices[s]
                buy_units  = trade_val / current_prices[b]
                cost_in_cash_units = trans_cost / current_prices[3]
                
                # Prediction of Cash left
                predicted_cash_units = self.portfolio[3]
                if s == 3: predicted_cash_units -= sell_units
                if b == 3: predicted_cash_units += buy_units

                # Cash is not enough to cover transaction cost
                if predicted_cash_units < cost_in_cash_units:
                    penalty = -0.5
                # Cash is enough to cover transaction cost
                else:
                    self.portfolio[s] -= sell_units
                    self.portfolio[b] += buy_units
                    self.portfolio[3] -= cost_in_cash_units
            
        final_total = np.sum(self.portfolio * current_prices)

        raw_return = (final_total - self.prev_total_value) / self.prev_total_value

        self.prev_total_value = final_total

        self.returns.append(raw_return)
        if self.t > 20:
            vol = np.std(self.returns[-20:])
        else: # No penalty in early stage
            vol = 0

        # Reward calculation
        reward = raw_return - (0.02 * vol) * (1 - epsilon) + penalty
        reward *= 100
        reward = np.clip(reward, -10, 10) # To avoid high noises

        current_vals = self.portfolio * current_prices
        total_val = np.sum(current_vals)
        cash_weight = current_vals[3] / total_val
        
        # If we are more than 90% in Cash, apply a small "Boredom Penalty"
        # This forces the agent to go out and find trades.
        warmup = 30
        rel_t = self.t - self.start_step

        if rel_t < warmup:
            if s==3 and b!=3:
                reward += 0.05 # Giving incentive to start trading
        if  rel_t >= warmup:
            if cash_weight > 0.90:
                reward -= 0.1  # This is -0.001 scaled by 100. Small but annoying.

        next_state = self.features[self.t]

        info = {
            'portfolio_value': self.prev_total_value,
            'return': self.returns[-1] if self.returns else 0 # again another robustness check
        }

        return next_state, reward, info
    
    def reset(self, start_step=0, train=False):
        self.t = start_step
        self.start_step = start_step
        
        # Current prices
        p_btc = self.prices[self.t, 0]
        p_nifty = self.prices[self.t, 1]
        p_gold = self.prices[self.t, 2]
        p_cash = self.prices[self.t, 3]
        
        if train:
            # TRAINING MODE: 25% in each asset to force learning
            portion = self.cash / 4.0
            self.portfolio = np.array([
                portion / p_btc,
                portion / p_nifty,
                portion / p_gold,
                portion / p_cash
            ])
        else:
            # TESTING MODE: 100% Cash (Realistic)
            cash_units = self.cash / p_cash
            self.portfolio = np.array([0.0, 0.0, 0.0, cash_units])
        
        self.prev_total_value = self.cash
        self.returns = []
        return self.features[self.t]

cash = 1e6
train_prices = df.loc[train_idx]
test_prices = df.loc[test_idx]

train_features = features.loc[train_idx]
test_features = features.loc[test_idx]

env = PortfolioEnv(train_prices, train_features, cash)


# -----------------------------
# Training loop
# -----------------------------
alpha = 0.1        # learning rate
gamma = 0.99       # discount factor

epsilon = 1            # initial exploration rate
epsilon_min = 0.01     # minimum exploration rate
epsilon_decay = 0.995   # exploration decay factor
num_episodes = 2000

model = DQN()

portfolio_value = [cash]

Max_steps = 252
print("Training Started")
for episode in range(num_episodes):
    # pick a random start
    start = np.random.randint(0, len(env.prices) - Max_steps - 1)

    state = env.reset(start, train=True)
    for step in range(Max_steps): # No.of days in train data
        action = model.select_action(state, epsilon)

        next_state, reward, info = env.step(action, epsilon)

        done = (step == Max_steps - 1)

        # Updating the DQN
        model.rb.append(state, action, reward, next_state, done)

        if len(model.rb) >= model.batch_size and step % 10 == 0:
            model.train_step()

        state = next_state

        if done: # For robustness
            break

    portfolio_value.append(info['portfolio_value'])
    epsilon = max(epsilon_min, epsilon * epsilon_decay)
    # epsilon = max(0.05, 1.0 - episode / 200)

    model.update_target_net()

    if (episode+1) % 500 == 0:
        print(f"Episode {episode}, Current Total: {info['portfolio_value']:,.4f}, 1D Returns: {info['return']*100:.2f}%, Cummulative Return: {((info['portfolio_value'] / cash) - 1)*100:.2f}%")

print("Training Ended")

# -----------------------------
# Evaluation
# -----------------------------
test_env = PortfolioEnv(test_prices, test_features, cash)

model.policy_net.eval()
model.target_net.eval()

state = test_env.reset()

portfolio_values = []
returns = []
weights_history = [] # For plotting purpose

epsilon_test = 0.0 # No exploration

for t in range(len(test_env.prices) - 1):
    action = model.select_action(state, epsilon_test)
    next_state, reward, info = test_env.step(action, epsilon_test)

    # For plotting purpose: Capture asset weights
    current_vals = test_env.portfolio * test_env.prices[test_env.t]
    total_val = np.sum(current_vals)
    weights = current_vals / total_val
    weights_history.append(weights)

    state = next_state
    portfolio_values.append(info['portfolio_value'])
    returns.append(info['return'])

weights_history = np.array(weights_history)

# RL Metrics
final_value = portfolio_values[-1]
returns = np.array(returns)

annual_ret = np.mean(returns) * 252
annual_vol    = np.std(returns) * np.sqrt(252)
sharpe        = annual_ret / (annual_vol + 1e-8)

cum_returns = np.cumprod(1 + returns)
max_dd = np.max(np.maximum.accumulate(cum_returns) - cum_returns)
pv = np.array(portfolio_values)
peak = np.maximum.accumulate(pv)
drawdown = (peak - pv) / peak
max_dd = np.max(drawdown)
# ==========================================
# 5. BENCHMARK COMPARISON (Nifty 50 Buy-and-Hold)
# ==========================================

# We simulate buying Nifty 50 with 100% of cash on Day 0 of the test set
nifty_prices = test_prices["^NSEI"].values
initial_units = cash / nifty_prices[0]
bnh_values = initial_units * nifty_prices
bnh_final_value = bnh_values[-1]

bnh_returns = np.diff(bnh_values) / bnh_values[:-1]
bnh_annual_ret = np.mean(bnh_returns) * 252
bnh_annual_vol = np.std(bnh_returns) * np.sqrt(252)
bnh_sharpe     = bnh_annual_ret / (bnh_annual_vol + 1e-8)
bnh_peak = np.maximum.accumulate(bnh_values)
bnh_drawdown = (bnh_peak - bnh_values) / bnh_peak
bnh_max_dd = np.max(bnh_drawdown)

# Print Comparison
print("="*60)
print("METRIC COMPARISON")
print("="*40)
print(f"{'METRIC':<20} | {'RL AGENT':<20} | {'NIFTY 50 (B&H)':<20}")
print("="*60)
print(f"{'Final Value':<20} | Rs.{final_value:,.4f}   | Rs.{bnh_final_value:,.4f}")
print(f"{'Total Return':<20} | {(final_value/cash - 1)*100:,.2f}%                    | {(bnh_final_value/cash - 1)*100:,.2f}%")
print(f"{'Annualized Return':<20} | {annual_ret*100:.2f}%           | {bnh_annual_ret*100:.2f}%")
print(f"{'Annualized Vol':<20} | {annual_vol*100:.2f}%            | {bnh_annual_vol*100:.2f}%")
print(f"{'Sharpe Ratio':<20} | {sharpe:.4f}          | {bnh_sharpe:.4f}")
print(f"{'Max Drawdown':<20} | {max_dd*100:.2f}%          | {bnh_max_dd*100:.2f}%")
print("="*40)

# -----------------------------
# PLOTTING
# -----------------------------

# Plot 1: Strategy vs Benchmark
plt.figure(figsize=(12, 6))
plt.plot(portfolio_values, label='RL Strategy', color='blue', linewidth=2)
plt.plot(bnh_values, label='Nifty 50 Buy & Hold', color='gray', linestyle='--', alpha=0.7)
plt.title('Strategy Performance vs Benchmark (Test Data)')
plt.xlabel('Trading Days')
plt.ylabel('Portfolio Value')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("Comparison_vol0.9.png")

# Plot 2: Asset Allocation (Stacked Area Chart)
assets = ["Bitcoin", "Nifty 50", "Gold", "Cash"]
colors = ['#ff9900', '#2ca02c', '#d62728', '#1f77b4'] 

plt.figure(figsize=(12, 6))
plt.stackplot(range(len(weights_history)), 
              weights_history[:, 0], 
              weights_history[:, 1], 
              weights_history[:, 2], 
              weights_history[:, 3], 
              labels=assets, 
              colors=colors, 
              alpha=0.8)

plt.title('Dynamic Asset Allocation (Test Period)')
plt.xlabel('Trading Days')
plt.ylabel('Portfolio Weight (0.0 to 1.0)')
plt.margins(0, 0) 
plt.legend(loc='upper left')
plt.grid(True, alpha=0.3)
plt.savefig("Assets_vol0.9.png")