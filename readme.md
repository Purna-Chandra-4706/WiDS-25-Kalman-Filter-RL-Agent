# Kalman-Filtered Trend Trader: A Deep Reinforcement Learning Agent for Portfolio Optimization

---

## Overview

This repository documents the work completed during the WiDS 2025 project. The project progresses from foundational concepts in statistical learning to time-series modeling and finally to reinforcement learning–based portfolio optimization. Each week builds incrementally toward designing a risk-aware trading and allocation strategy for financial markets.

---
## Setup

The project dependencies are listed in `requirements.txt`. To recreate the Python environment, run:

```bash
python3 -m venv mlenv
source mlenv/bin/activate
pip install -r requirements.txt
```
---

## Week 1: Statistical Learning & Bias Analysis

**Key Topics**

* Multiple Linear Regression and OLS derivation  
* Assumptions: linearity, independence, homoscedasticity, normality, multicollinearity  
* Bias–Variance decomposition  

**Implementation & Analysis**

* Residuals vs Fitted plots and Q–Q plots for diagnostics  
* Leverage and Cook’s Distance for influential points  
* Empirical study of multicollinearity and variance inflation  

**Fairness Case Study (Salary Prediction)**

* Data preprocessing with imputation and one-hot encoding  
* Gender-stratified train–test split  
* Fairness metrics: MAE by group, Demographic Parity, Equal Opportunity, Disparate Impact  
* SHAP analysis showing bias linked to gender and education  

---

## Week 2: Time-Series Modeling & Trading Strategy

**Problem Setup**

* Asset: MSFT daily prices (2015–2024)  
* Objective: predict next-day price movement and generate trading signals  

**Feature Engineering**

* Moving averages (20d, 60d), volatility, momentum spread  
* 60-day Rate of Change (roc_60) for regime stability  

**Kalman Filter**

* State-space model to estimate time-varying momentum (βₜ)  
* Kalman states and prediction errors used as ML features  

**Machine Learning & Trading Logic**

* Linear regression to predict next-day price ratio (Pₜ₊₁ / Pₜ)  
* Signals: Long / Short / Neutral using a threshold ε (0.002)  
* Transaction costs modeled (0.1%)  

---

## Week 3: Reinforcement Learning Foundations

**Core Concepts**

* Markov Decision Processes (states, actions, rewards, transitions)  
* Exploration vs exploitation using ε-greedy policies  
* Limitations of tabular methods in continuous state spaces  

**Deep Reinforcement Learning**

* Introduction to Deep Q-Networks (DQN)  
* Experience replay and target networks for training stability  
* Empirical observation of reward sparsity and learning instability  

This week focuses on understanding how sequential decision-making differs from supervised
learning and highlights the importance of reward design and environment modeling.

---

## Week 4: Final Project – Multi-Asset Portfolio Optimization

**Problem Setup**

* Assets: Bitcoin, Nifty 50, Gold (via futures), and Cash  
* Objective: learn a dynamic portfolio allocation strategy under transaction costs  

**Strategy Design**

* Kalman filtering used to extract time-varying momentum signals for each asset  
* Reinforcement learning agent trained to rebalance the portfolio based on market state  
* Cash modeled as a flat, risk-free asset for defensive allocation  

**Evaluation**

* Comparison against Nifty 50 buy-and-hold benchmark  
* Metrics: total return, annualized return, volatility, Sharpe ratio, and maximum drawdown  
* Emphasis on risk-adjusted performance rather than raw returns  

---
## Summary

* Week 1 established foundations in regression, diagnostics, and fairness analysis  
* Week 2 introduced time-series modeling and Kalman-filtered trading signals  
* Week 3 developed reinforcement learning fundamentals and exposed common failure modes  
* Week 4 integrated Kalman filtering with Deep Reinforcement Learning for portfolio optimization  

Together, these stages demonstrate a progression from statistical learning to sequential,
risk-aware decision-making in financial markets.
