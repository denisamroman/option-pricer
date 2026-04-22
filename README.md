# Monte Carlo Methods for Pricing Exotic Options

This project implements Monte Carlo methods for pricing two classes of path-dependent exotic equity options:

- **Asian options**
- **Lookback options**

The implementation focuses on **European-style exercise at maturity** and uses a **risk-neutral Monte Carlo framework** with an **Euler-Maruyama discretisation** of the underlying asset price process.


---

## Overview

Exotic options are more complex than standard vanilla options because their payoff depends not only on the terminal underlying price, but also on the path taken by the asset over time.

This repository explores:

- **Asian options**, where the payoff depends on the **average** asset price over the life of the option
- **Lookback options**, where the payoff depends on the **maximum** or **minimum** asset price observed over the life of the option

The code compares Monte Carlo pricing results against analytical solutions and approximations where available, and also evaluates the effect of **antithetic variates** for variance reduction.

---

## Features

### Asian options
Supports pricing for:

- **Fixed-strike**
  - Arithmetic average call / put
  - Geometric average call / put
- **Floating-strike**
  - Arithmetic average call / put
  - Geometric average call / put

### Lookback options
Supports pricing for:

- **Fixed-strike**
  - Call / put
- **Floating-strike**
  - Call / put

### Sampling frequencies
The project studies the effect of sampling frequency on option value:

- **Continuous proxy**: sampling every time step
- **Weekly**: every 5 time steps
- **Monthly**: every 20 time steps
- **Every two months**: every 40 time steps

### Analytical benchmarks
Where available, the code compares Monte Carlo prices to:

- Closed-form geometric Asian option pricing
- **Turnbull and Wakeman** approximation
- **Kemna and Vorst** approximation
- Closed-form lookback option pricing

### Variance reduction
- **Antithetic variates** are implemented to reduce standard error and improve Monte Carlo accuracy.

---

## Methodology

Under the risk-neutral measure, the underlying asset price is simulated using a geometric Brownian motion framework with Euler-Maruyama discretisation.

At a high level, the algorithm is:

1. Simulate risk-neutral asset price paths
2. Track the relevant path-dependent state variable:
   - running average for Asian options
   - running maximum / minimum for lookback options
3. Compute the payoff for each simulated path
4. Discount the average payoff back to present value
5. Estimate the standard error
6. Optionally apply antithetic variates to reduce variance

---

## Model Parameters

The base parameters used throughout the analysis are:

- `S0 = 100`  — initial stock price
- `E = 100`   — strike price
- `T = 1`     — maturity in years
- `sigma = 0.20` — volatility
- `r = 0.05`  — constant risk-free rate
- `252` time steps per year
- Number of simulated paths ranging from `1,000` to `100,000`

---

## Project Structure

```text
.
├── main.py
├── asianoptions.py
├── lookbackoptions.py
└── output
