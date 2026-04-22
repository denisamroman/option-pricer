"""Driver script for the path-dependent option-pricing experiments.

This module coordinates a small Monte Carlo study for equity derivatives with
path dependence. It:

1. simulates sample asset-price paths,
2. generates diagnostic charts,
3. runs Asian and Lookback option pricing,
4. stores result tables to CSV in the output directory, 
5. prints analytical or semi-analytical benchmarks, 
6. performs a basic runtime scaling check.

- The Monte Carlo path generator uses an Euler-Maruyama scheme of the risk-neutral process:
  ``S_{t+dt} = S_t * (1 + r*dt + sigma*sqrt(dt)*Z)``, with ``Z ~ N(0, 1)``.

- The monitoring grid uses 252 steps over one year, so ``freq=1`` corresponds to observation 
  at every simulated step.

- Supporting analytics are implemented in ``asianoptions.py`` and ``lookbackoptions.py`` 
  and are used as benchmark references for the Monte Carlo outputs.

"""

# Standard analysis stack
import pandas as pd
from numpy import *
import matplotlib
import matplotlib.pyplot as plt
import time

# Pricing engines
import asianoptions as ao
import lookbackoptions as lbo

# Plot settings for the diagnostic figures
plt.style.use('ggplot')
matplotlib.rcParams['figure.figsize'] = [12.0, 8.0]
matplotlib.rcParams['font.size'] = 14
matplotlib.rcParams['lines.linewidth'] = 2.0

# Keep larger result tables readable in console/DataFrame output
pd.set_option('display.max_rows', 300)

def simulate_path(s0, mu, sigma, horizon, timesteps, n_sims):
    """Simulate equity paths on a fixed time grid.

    Parameters
    ----------
    s0 : float
        today's stock price.
    mu : float
        constant risk-free interest rate under the risk-neutral measure.
    sigma : float
        volatility parameter.
    horizon : float
        time to expiry, maturity in years.
    timesteps : int
        mumber of grid points in the simulation.
    n_sims : int
        number of Monte Carlo scenarios.

    Returns
    -------
    numpy.ndarray
        Array with shape ``(timesteps, n_sims)`` where rows are monitoring
        dates and columns are simulated paths.

    """
    # Set the random seed for reproducibility
    # Same seed leads to the same set of random values
    random.seed(10000) 

    # Local aliases in standard quantitative-finance notation.
    S0 = s0         # current spot price
    r = mu          # risk-neutral drift / risk-free rate
    T = horizon     # time to maturity
    t = timesteps   # number of time steps
    n = n_sims      # number of simulations
    
    # Uniform step size on the simulation grid
    dt = T/t
    
    # Simulating 'n' asset price paths with 't' timesteps
    S = zeros((t, n))
    S[0] = S0

    for i in range(0, t-1):
        w = random.standard_normal(n)                                    # psuedo random numbers
        S[i+1] = S[i] * (1 + r * dt + sigma * sqrt(dt) * w)              # Euler step under Q
        
    return S

# ---------------------------------------------------------------------------
# Monte Carlo path diagnostics
# ---------------------------------------------------------------------------
# First confirm that the simulated shocks are behaving like a standard normal.
plt.hist(pd.DataFrame(random.standard_normal(100000)),bins=100, color='cornflowerblue')
plt.title('Historgram of a Standard Normal Random Numbers')
plt.savefig('Historgram of a Standard Normal Random Numbers.jpg')
plt.show()

# Assign simulated price path to dataframe for analysis and plotting.
price_path = pd.DataFrame(simulate_path(100, 0.05, 0.20, 1, 252, 100000))

# Plot the histogram of the simulated price path at maturity.
price_path.iloc[-1].hist(bins=100, color='orange')
plt.title('Simulated Geometric Brownian Motion at Maturity')
plt.savefig('Simulated Geometric Brownian Motion at Maturity.jpg')
plt.show()

# Plot a small panel of paths to visualize dispersion over time.
plt.plot(price_path.iloc[:,:100])
plt.xlabel('time steps')
plt.xlim(0,252)
plt.ylabel('index levels')
plt.title('Monte Carlo Simulated Asset Prices')
plt.savefig('Monte Carlo Simulated Asset Prices.jpg')
plt.show()


# ---------------------------------------------------------------------------
# Asian options
"""
Asian options are first order options (the value of the option depends only 
on the underlying asset), characterised by time dependency if the sampling 
is discrete (no time dependency otherwise), three-dimensionality (with the 
possibility of reduction) and strong dependency on the realised average of 
the underlying asset price path. There are no cashflows until maturity and 
no decisions required (expiry date is set with no right to exercise earlier).
"""
# ---------------------------------------------------------------------------
# These plots highlight how arithmetic and geometric averages evolve under
# different monitoring frequencies before running the pricing sweeps.

xaxis = range(0,252)
S,A,G = ao.generate_random_walk_and_average(252,1,1)
plt.plot(xaxis,S,label='Asset')
plt.plot(xaxis,A,linestyle='dashed',label='Arithmetic Average')
plt.plot(xaxis,G,linestyle='dotted',label='Geometric Average')
legend = plt.legend(loc='upper right')
plt.title('Asset Price RW vs. Continuous Averaging')
plt.ylabel('S')
plt.xlabel('t')
plt.savefig('Asset Price RW vs. Continuous Averaging.jpg')
plt.show()

S,A,G = ao.generate_random_walk_and_average(252,1,5)
plt.plot(xaxis,S,label='Asset')
plt.plot(xaxis,A,linestyle='dashed',label='Arithmetic Average')
plt.plot(xaxis,G,linestyle='dotted',label='Geometric Average')
legend = plt.legend(loc='upper right')
plt.title('Asset Price RW vs. Discrete Averaging (freq = 5)')
plt.ylabel('S')
plt.xlabel('t')
plt.savefig('Asset Price RW vs. Discrete Averaging (freq = 5).jpg')
plt.show()

S,A,G = ao.generate_random_walk_and_average(252,1,20)
plt.plot(xaxis,S,label='Asset')
plt.plot(xaxis,A,linestyle='dashed',label='Arithmetic Average')
plt.plot(xaxis,G,linestyle='dotted',label='Geometric Average')
legend = plt.legend(loc='upper right')
plt.title('Asset Price RW vs. Discrete Averaging (freq = 20)')
plt.ylabel('S')
plt.xlabel('t')
plt.savefig('Asset Price RW vs. Discrete Averaging (freq = 20).jpg')
plt.show()

S,A,G = ao.generate_random_walk_and_average(252,1,40)
plt.plot(xaxis,S,label='Asset')
plt.plot(xaxis,A,linestyle='dashed',label='Arithmetic Average')
plt.plot(xaxis,G,linestyle='dotted',label='Geometric Average')
legend = plt.legend(loc='upper right')
plt.title('Asset Price RW vs. Discrete Averaging (freq = 40)')
plt.ylabel('S')
plt.xlabel('t')
plt.savefig('Asset Price RW vs. Discrete Averaging (freq = 40).jpg')
plt.show()


asian_continuous_1000 = ao.get_option_pricing_all_results(252, 1000, 1)
asian_continuous_1000.to_csv('output/Continuous1000_Asian.csv')

asian_continuous_5000 = ao.get_option_pricing_all_results(252, 5000, 1)
asian_continuous_5000.to_csv('output/Continuous5000_Asian.csv')

asian_continuous_10000 = ao.get_option_pricing_all_results(252, 10000, 1)
asian_continuous_10000.to_csv('output/Continuous10000_Asian.csv')

asian_continuous_20000 = ao.get_option_pricing_all_results(252, 20000, 1)
asian_continuous_20000.to_csv('output/Continuous20000_Asian.csv')

asian_continuous_50000 = ao.get_option_pricing_all_results(252, 50000, 1)
asian_continuous_50000.to_csv('output/Continuous50000_Asian.csv')

asian_continuous_100000 = ao.get_option_pricing_all_results(252, 100000, 1)
asian_continuous_100000.to_csv('output/Continuous100000_Asian.csv')

asian_continuous_100000 = ao.get_option_pricing_all_results_antithetics(252, 100000, 1)
asian_continuous_100000.to_csv('output/Continuous100000_Antithetics_Asian.csv')

asian_weekly_100000 = ao.get_option_pricing_all_results(252, 100000, 5)
asian_weekly_100000.to_csv('output/Weekly100000_Asian.csv')

asian_weekly_100000 = ao.get_option_pricing_all_results_antithetics(252, 100000, 5)
asian_weekly_100000.to_csv('output/Weekly100000_Antithetics_Asian.csv')

asian_4weekly_100000 = ao.get_option_pricing_all_results(252, 100000, 20)
asian_4weekly_100000.to_csv('output/4Weekly100000_Asian.csv')

asian_4weekly_100000 = ao.get_option_pricing_all_results_antithetics(252, 100000, 20)
asian_4weekly_100000.to_csv('output/4Weekly100000_Antithetics_Asian.csv')

asian_8weekly_100000 = ao.get_option_pricing_all_results(252, 100000, 40)
asian_8weekly_100000.to_csv('output/8Weekly100000_Asian.csv')

asian_8weekly_100000 = ao.get_option_pricing_all_results_antithetics(252, 100000, 40)
asian_8weekly_100000.to_csv('output/8Weekly100000_Antithetics_Asian.csv')

# Compare price estimates across frequency, payoff type, and averaging rule.
ao.get_option_pricing_all_frequencies(252,100000,'Call','Floating','Arithmetic')
ao.get_option_pricing_all_frequencies(252,100000,'Call','Fixed','Arithmetic')
ao.get_option_pricing_all_frequencies(252,100000,'Call','Floating','Geometric')
ao.get_option_pricing_all_frequencies(252,100000,'Call','Fixed','Geometric')

ao.get_option_pricing_all_frequencies(252,100000,'Put','Floating','Arithmetic')
ao.get_option_pricing_all_frequencies(252,100000,'Put','Fixed','Arithmetic')
ao.get_option_pricing_all_frequencies(252,100000,'Put','Floating','Geometric')
ao.get_option_pricing_all_frequencies(252,100000,'Put','Fixed','Geometric')


# Analytical benchmarks:
# - TW and KW are approximation formulas for arithmetic-average Asians.
# - Geometric-average Asians admit exact values in this project setup.
asian_T_W_approx_call, asian_T_W_approx_put = ao.get_T_W_approx()
asian_K_W_approx_call, asian_K_W_approx_put = ao.get_K_W_approx()
print("TW Solution for Call is:", asian_T_W_approx_call)
print("TW Solution for Put is:", asian_T_W_approx_put)
print("KW Solution for Call is:", asian_K_W_approx_call)
print("KW Solution for Put is:", asian_K_W_approx_put)


exact_asian_fixed_geometric_call, exact_asian_fixed_geometric_put = ao.get_fixed_geometric_pricing()
print("Exact analytical solution for Asian Geometric Fixed Call is:", exact_asian_fixed_geometric_call)
print("Exact analytical solution for Asian Geometric Fixed Put is:", exact_asian_fixed_geometric_put)
exact_asian_floating_geometric_call, exact_asian_floating_geometric_put = ao.get_floating_geometric_pricing()
print("Exact analytical solution for Asian Geometric Floating Call is:", exact_asian_floating_geometric_call)
print("Exact analytical solution for Asian Geometric Floating Put is:", exact_asian_floating_geometric_put)


# ---------------------------------------------------------------------------
# Lookback options
"""
Lookback options are first order options (the value of the option depends only 
on the underlying asset), characterised by time dependency if the sampling is 
discrete (no time dependency otherwise), three-dimensionality (with the 
possibility of reduction) and strong dependency on the realised maximum or 
minimum of the underlying asset price path. There are no cashflows until 
maturity and no decisions required (expiry date is set with no right to exercise 
earlier).
"""
# ---------------------------------------------------------------------------
# For lookbacks, the relevant path statistics are the running maximum and
# minimum, so the diagnostic plots track those state variables explicitly.


xaxis = range(0,252)
S,I,L = lbo.generate_random_walk_and_max_min(252,1,1)
plt.plot(xaxis,S,label='Asset')
plt.plot(xaxis,I,linestyle='dashed',label='Max')
plt.plot(xaxis,L,linestyle='dotted',label='Min')
legend = plt.legend(loc='upper right')
plt.title('Asset Price RW vs. Continuous Max Min')
plt.ylabel('S')
plt.xlabel('t')
plt.savefig('Asset Price RW vs. Continuous Max Min.jpg')
plt.show()

S,I,L = lbo.generate_random_walk_and_max_min(252,1,5)
plt.plot(xaxis,S,label='Asset')
plt.plot(xaxis,I,linestyle='dashed',label='Max')
plt.plot(xaxis,L,linestyle='dotted',label='Min')
legend = plt.legend(loc='upper right')
plt.title('Asset Price RW vs. Discrete Max Min (freq = 5)')
plt.ylabel('S')
plt.xlabel('t')
plt.savefig('Asset Price RW vs. Discrete Max Min (freq = 5).jpg')
plt.show()

S,I,L = lbo.generate_random_walk_and_max_min(252,1,20)
plt.plot(xaxis,S,label='Asset')
plt.plot(xaxis,I,linestyle='dashed',label='Max')
plt.plot(xaxis,L,linestyle='dotted',label='Min')
legend = plt.legend(loc='upper right')
plt.title('Asset Price RW vs. Discrete Max Min (freq = 20)')
plt.ylabel('S')
plt.xlabel('t')
plt.savefig('Asset Price RW vs. Discrete Max Min (freq = 20).jpg')
plt.show()

S,I,L = lbo.generate_random_walk_and_max_min(252,1,40)
plt.plot(xaxis,S,label='Asset')
plt.plot(xaxis,I,linestyle='dashed',label='Max')
plt.plot(xaxis,L,linestyle='dotted',label='Min')
legend = plt.legend(loc='upper right')
plt.title('Asset Price RW vs. Discrete Max Min (freq = 40)')
plt.ylabel('S')
plt.xlabel('t')
plt.savefig('Asset Price RW vs. Discrete Max Min (freq = 40).jpg')
plt.show()

lookback_continuous_1000 = lbo.get_option_pricing_all_results(252, 1000, 1)
lookback_continuous_1000.to_csv('output/Continuous1000_Lookback.csv')

lookback_continuous_5000 = lbo.get_option_pricing_all_results(252, 5000, 1)
lookback_continuous_5000.to_csv('output/Continuous5000_Lookback.csv')

lookback_continuous_10000 = lbo.get_option_pricing_all_results(252, 10000, 1)
lookback_continuous_10000.to_csv('output/Continuous10000_Lookback.csv')

lookback_continuous_20000 = lbo.get_option_pricing_all_results(252, 20000, 1)
lookback_continuous_20000.to_csv('output/Continuous20000_Lookback.csv')

lookback_continuous_50000 = lbo.get_option_pricing_all_results(252, 50000, 1)
lookback_continuous_50000.to_csv('output/Continuous50000_Lookback.csv')

lookback_continuous_100000 = lbo.get_option_pricing_all_results(252, 100000, 1)
lookback_continuous_100000.to_csv('output/Continuous100000_Lookback.csv')

lookback_continuous_100000 = lbo.get_option_pricing_all_results_antithetics(252, 100000, 1)
lookback_continuous_100000.to_csv('output/Continuous100000_Antithetics_Lookback.csv')

lookback_weekly_100000 = lbo.get_option_pricing_all_results(252, 100000, 5)
lookback_weekly_100000.to_csv('output/Weekly100000_Lookback.csv')

lookback_weekly_100000 = lbo.get_option_pricing_all_results_antithetics(252, 100000, 5)
lookback_weekly_100000.to_csv('output/Weekly100000_Antithetics_Lookback.csv')

lookback_4weekly_100000 = lbo.get_option_pricing_all_results(252, 100000, 20)
lookback_4weekly_100000.to_csv('output/4Weekly100000_Lookback.csv')

lookback_4weekly_100000 = lbo.get_option_pricing_all_results_antithetics(252, 100000, 20)
lookback_4weekly_100000.to_csv('output/4Weekly100000_Antithetics_Lookback.csv')

lookback_8weekly_100000 = lbo.get_option_pricing_all_results(252, 100000, 40)
lookback_8weekly_100000.to_csv('output/8Weekly100000_Lookback.csv')

lookback_8weekly_100000 = lbo.get_option_pricing_all_results_antithetics(252, 100000, 40)
lookback_8weekly_100000.to_csv('output/8Weekly100000_Antithetics_Lookback.csv')

# Study the impact of discrete monitoring on fixed- and floating-strike payoffs.
lbo.get_option_pricing_all_frequencies(252,100000,'Call','Floating')
lbo.get_option_pricing_all_frequencies(252,100000,'Call','Fixed')

lbo.get_option_pricing_all_frequencies(252,100000,'Put','Floating')
lbo.get_option_pricing_all_frequencies(252,100000,'Put','Fixed')


# Closed-form benchmark values supplied by the supporting lookback module.

exact_lookback_fixed_call, exact_lookback_fixed_put = lbo.get_fixed_pricing()
print("Exact analytical solution for Lookback Fixed Call is:", exact_lookback_fixed_call)
print("Exact analytical solution for Lookback Fixed Put is:", exact_lookback_fixed_put)
exact_lookback_floating_call, exact_lookback_floating_put = lbo.get_floating_pricing()
print("Exact analytical solution for Lookback Floating Call is:", exact_lookback_floating_call)
print("Exact analytical solution for Lookback Floating Put is:", exact_lookback_floating_put)


# ---------------------------------------------------------------------------
# Runtime scaling
# ---------------------------------------------------------------------------
# A simple timing pass showing how Monte Carlo cost scales with path count.

time_start_1 = time.time()
get_results = ao.get_option_pricing(252, 1, 1000, 'Call', 'Fixed','Arithmetic')
time_1 = time.time() - time_start_1
print("Asian Options - Running 1,000 simulations is taking: ", time_1)

time_start_2 = time.time()
get_results = ao.get_option_pricing(252, 1, 10000, 'Call', 'Fixed', 'Arithmetic')
time_2 = time.time() - time_start_2
print("Asian Options - Running 10,000 simulations is taking: ", time_2)

time_start_3 = time.time()
get_results = ao.get_option_pricing(252, 1, 50000, 'Call', 'Fixed', 'Arithmetic')
time_3 = time.time() - time_start_3
print("Asian Options - Running 50,000 simulations is taking: ", time_3)

time_start_4 = time.time()
get_results = ao.get_option_pricing(252, 1, 100000, 'Call', 'Fixed', 'Arithmetic')
time_4 = time.time() - time_start_4
print("Asian Options - Running 100,000 simulations is taking: ", time_4)

time_start_5 = time.time()
get_results = lbo.get_option_pricing(252, 1, 100000, 'Call', 'Fixed')
time_5 = time.time() - time_start_5
print("Lookback Options - Running 100,000 simulations is taking: ", time_5)
