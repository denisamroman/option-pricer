"""Lookback option pricing utilities.

This module provides analytical benchmarks and Monte Carlo estimators for
fixed- and floating-strike lookback options under a simple Black-Scholes-style
equity model.

Coverage
--------
- closed-form formulas for fixed- and floating-strike lookbacks,
- plain Monte Carlo pricing under discrete monitoring,
- antithetic-variates estimators, and
- helper routines for visualizing running maxima and minima.

Model assumptions
-----------------
- Spot follows a risk-neutral diffusion with constant volatility.
- The Monte Carlo routines simulate paths with an Euler step on price.
- No dividend yield is modeled explicitly.
- Module-level parameters ``S0``, ``E``, ``r``, ``sigma``, and 
  ``T`` define the valuation setup used by all functions in this file.
"""

# Importing libraries
import pandas as pd
from numpy import *
import matplotlib
import matplotlib.pyplot as plt
from scipy.stats import norm

S0 = 100        # spot price at valuation time
E = 100         # fixed strike used by benchmark contracts
r = 0.05        # risk-free rate under the risk-neutral measure
sigma = 0.20    # constant diffusion volatility
T = 1           # maturity in years

# Analytical solutions

def get_fixed_pricing():
    """Return closed-form prices for fixed-strike lookback options.

    The analytic formulas correspond to continuously monitored extrema.
    The call payoff is ``max(M_T - E, 0)`` and the put payoff is
    ``max(E - m_T, 0)``, where ``M_T`` and ``m_T`` are the running maximum and
    minimum over the life of the option.
    """
    m = S0
    M = S0

    mu = r + (sigma**2)/2

    d1 = (log(S0/E) + mu*T)/(sigma*sqrt(T))
    d2 = d1 - (sigma*sqrt(T))
    d3 = d1 - (2*r*sqrt(T))/sigma
    
    if E > M:
        analytical_call = S0*norm.cdf(d1) - E*exp(-r*T)*norm.cdf(d2) + S0*exp(-r*T)*(sigma**2/(2*r))*(((-S0/E)**(-2*r/(sigma**2)))*norm.cdf(d3)+exp(r*T)*norm.cdf(d1)) 
    else:
        analytical_call = (M-E)*exp(-r*T) + S0*norm.cdf(d1) - M*exp(-r*T)*norm.cdf(d2) + S0*exp(-r*T)*((sigma**2)/(2*r))*(exp(r*T)*norm.cdf(d1)-((S0/M)**(-2*r/(sigma**2)))*norm.cdf(d3))
        
    mu = r - (sigma**2)/2

    d1 = (-log(S0/E) + mu*T)/(sigma*sqrt(T))
    d2 = d1 - (sigma*sqrt(T))
    d3 = d2 + (2*r*sqrt(T))/sigma

    if E < m:
        analytical_put  = E*exp(-r*T)*norm.cdf(d1) - S0*norm.cdf(d2) + S0*exp(-r*T)*(sigma**2/(2*r))*(((S0/E)**(-2*r/(sigma**2)))*norm.cdf(d3)-exp(r*T)*norm.cdf(d2)) 
    else:
        analytical_put  = (E-m)*exp(-r*T) - S0*norm.cdf(d2) + m*exp(-r*T)*norm.cdf(d1) + S0*exp(-r*T)*((sigma**2)/(2*r))*((-exp(r*T))*norm.cdf(d2)+((S0/m)**(-2*r/(sigma**2)))*norm.cdf(d3))
        
    return analytical_call,analytical_put

def get_floating_pricing():
    """Return closed-form prices for floating-strike lookback options.

    The analytic formulas correspond to continuously monitored extrema.
    The call payoff is ``max(S_T - m_T, 0)`` and the put payoff is
    ``max(M_T - S_T, 0)``.
    """
    m = S0
    M = S0

    mu = r + (sigma**2)/2

    d1 = (log(S0/M) + mu*T)/(sigma*sqrt(T))
    d2 = d1 - (sigma*sqrt(T))
    d3 = d1 - (2*r*sqrt(T))/sigma

    analytical_call = S0*norm.cdf(d1) - m*exp(-r*T)*norm.cdf(d2) + S0*exp(-r*T)*(sigma**2/(2*r))*(-exp(r*T)*norm.cdf(-d1)+((S0/m)**(-2*r/sigma**2))*norm.cdf(-d3))

    analytical_put = M*exp(-r*T)*norm.cdf(-d2) - S0*norm.cdf(-d1) + S0*exp(-r*T)*(sigma**2/(2*r))*(exp(r*T)*norm.cdf(d1)+((-S0/M)**(-2*r/sigma**2))*norm.cdf(d3))
      

    return analytical_call,analytical_put

# Monte Carlo methods

def updating_rule(I, S, type):
    """Update a running extremum state.

    Parameters
    ----------
    I : numpy.ndarray
        Current running maximum or minimum.
    S : numpy.ndarray
        Newly observed spot level(s).
    type : str
        Either ``'Max'`` or ``'Min'``.
    """
    if type == 'Max':
        I = where(S > I, S, I)
    elif type == 'Min':
        I = where(S < I, S, I)
    else:
        print('Rule does not exist')
    return I

def get_S_I_L(t, frequency, n):
    """Simulate terminal spot, running max, and running min states.

    Parameters
    ----------
    t : int
        Number of simulation steps over ``[0, T]``.
    frequency : int
        Monitoring interval in grid steps. ``1`` means every simulated step,
        ``5`` means every fifth step, and so on.
    n : int
        Number of Monte Carlo paths.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]
        Terminal spot, running maximum, and running minimum arrays.
    """
    dt = T/t        # time step

    # Set the random seed for reproducibility
    # Same seed leads to the same set of random values
    random.seed(10000) 
    
    random_path = random.standard_normal((t, n))
    S = ones(n) * S0
    I = ones(n) * S0
    L = ones(n) * S0
    K = range(0, t, frequency)
    
    for j in range(0, t):  
        S = S * (1 + sigma * sqrt(dt) * random_path[j] + r * dt)
        if j in K:
            I = updating_rule(I, S, 'Max')
            L = updating_rule(L, S, 'Min')        
    
    return S,I,L

def get_option_pricing(timesteps, frequency, n_sims, option_type, strike_type):
    """Price a single lookback option configuration by Monte Carlo.

    Contract conventions
    --------------------
    - Fixed-strike call: ``max(M_T - E, 0)``
    - Fixed-strike put: ``max(E - m_T, 0)``
    - Floating-strike call: ``max(S_T - m_T, 0)``
    - Floating-strike put: ``max(M_T - S_T, 0)``

    The Monte Carlo routine uses discrete monitoring defined by ``frequency``.
    """

    Zero = zeros(n_sims)
    
    S,I,L = get_S_I_L(timesteps, frequency, n_sims)

    if strike_type == 'Fixed':
        if option_type == 'Call':
            option_price  = average(exp(-r * T) * maximum((I - E), Zero))
        elif option_type=='Put':
            option_price  = average(exp(-r * T) * maximum((E - L), Zero)) 
        else:
            print('Wrong Option')
        
    elif strike_type == 'Floating':
        if option_type == 'Call':
            option_price  = average(exp(-r * T) * maximum((S - L), Zero))
        elif option_type=='Put':
            option_price  = average(exp(-r * T) * maximum((I - S), Zero)) 
        else:
            print('Wrong Option')
        
    else:
        print('Wrong StrikeType')

    return option_price

def get_option_pricing_all_frequencies(timesteps, n_sims, option_type, strike_type):
    """Plot price estimates against the monitoring interval."""

    simulate_paths = zeros(timesteps)
    for freq in range(1, timesteps+1):
        option_pricing = get_option_pricing(timesteps, freq, n_sims, option_type, strike_type)
        simulate_paths[freq-1] = option_pricing

    
    title = strike_type + ' ' + option_type
    plt.plot(range(0, timesteps), simulate_paths)
    plt.title(title)
    plt.ylabel('index levels')
    plt.xlabel('time steps')
    plt.savefig(title)
    plt.show()

def get_option_pricing_all_results(timesteps, n_sims, frequency):
    """Return a summary DataFrame for all lookback payoff combinations.

    The returned table contains strike convention, option type, Monte Carlo
    price, and the estimated standard error.
    """
    
    S, I, L = get_S_I_L(timesteps, frequency, n_sims)
    return get_option_results_all(n_sims, I, L, S)

def get_option_pricing_all_results_antithetics(t, n, frequency):
    """Return a lookback summary table using antithetic variates.

    Each path is paired with its antithetic counterpart generated by negating
    the Gaussian shocks, and the paired payoffs are averaged before reporting
    prices and standard errors.
    """
    
    dt = T/t

    # Set the random seed for reproducibility
    # Same seed leads to the same set of random values
    random.seed(10000) 
    
    random_path_1 = random.standard_normal((t, n))
    random_path_2 = - random_path_1
    S_1 = ones(n) * S0
    S_2 = ones(n) * S0
    I_1 = ones(n) * S0
    L_1 = ones(n) * S0
    I_2 = ones(n) * S0
    L_2 = ones(n) * S0
    
    K = range(0, t, frequency)
    
    for j in range(0, t):  
        S_1 = S_1 * (1 + sigma * sqrt(dt) * random_path_1[j] + r * dt)
        S_2 = S_2 * (1 + sigma * sqrt(dt) * random_path_2[j] + r * dt)
        if j in K:
            I_1 = updating_rule(I_1, S_1, 'Max')
            L_1 = updating_rule(L_1, S_1, 'Min')
            I_2 = updating_rule(I_2, S_2, 'Max')
            L_2 = updating_rule(L_2, S_2, 'Min')

    Zero = zeros(n)

    lookback_fixed_call_1      = exp(-r*T) * maximum((I_1-E),Zero)
    lookback_floating_call_1   = exp(-r*T) * maximum((S_1-L_1),Zero)
    
    lookback_fixed_put_1       = exp(-r*T) * maximum((E-L_1),Zero)
    lookback_floating_put_1    = exp(-r*T) * maximum((I_1-S_1),Zero)

    lookback_fixed_call_2      = exp(-r*T) * maximum((I_2-E),Zero)
    lookback_floating_call_2   = exp(-r*T) * maximum((S_2-L_2),Zero)
    
    lookback_fixed_put_2       = exp(-r*T) * maximum((E-L_2),Zero)
    lookback_floating_put_2    = exp(-r*T) * maximum((I_2-S_2),Zero)

    lookback_fixed_call       = (average(lookback_fixed_call_1) + average(lookback_fixed_call_2))/2
    lookback_floating_call    = (average(lookback_floating_call_1) + average(lookback_floating_call_2))/2

    lookback_fixed_put        = (average(lookback_fixed_put_1) + average(lookback_fixed_put_2))/2
    lookback_floating_put     = (average(lookback_floating_put_1) + average(lookback_floating_put_2))/2

    lookback_fixed_call_Error      = std((lookback_fixed_call_1 + lookback_fixed_call_2)/2)/sqrt(n)
    lookback_floating_call_Error   = std((lookback_floating_call_1 + lookback_floating_call_2)/2)/sqrt(n)

    lookback_fixed_put_Error      = std((lookback_fixed_put_1 + lookback_fixed_put_2)/2)/sqrt(n)
    lookback_floating_put_Error   = std((lookback_floating_put_1 + lookback_floating_put_2)/2)/sqrt(n)


    results_lookback = pd.DataFrame(columns=['Strike','Option','Price','Std Error'])
    
    results_lookback['Strike']=pd.Series(['Fixed','Fixed','Floating','Floating'])
    results_lookback['Option']=pd.Series(['Call','Put','Call','Put'])
    results_lookback['Price']=pd.Series([lookback_fixed_call, 
                                     lookback_fixed_put,
                                     lookback_floating_call,
                                     lookback_floating_put])

    results_lookback['Std Error']=pd.Series([lookback_fixed_call_Error, 
                                     lookback_fixed_put_Error,
                                     lookback_floating_call_Error,
                                     lookback_floating_put_Error])
    return results_lookback

def get_option_results_all(n, I, L, S):
    """Assemble price and standard-error summaries for lookback contracts.

    Parameters
    ----------
    n : int
        Number of Monte Carlo samples.
    I : numpy.ndarray
        Terminal running maxima.
    L : numpy.ndarray
        Terminal running minima.
    S : numpy.ndarray
        Terminal spot values.
    """
    
    Zero = zeros(n)

    lookback_fixed_call      = average(exp(-r * T) * maximum((I - E), Zero))
    lookback_floating_call   = average(exp(-r * T) * maximum((S - L), Zero))
    
    lookback_fixed_put       = average(exp(-r * T) * maximum((E - L), Zero))
    lookback_floating_put    = average(exp(-r * T) * maximum((I - S), Zero)) 

    lookback_fixed_call_Error      = std(exp(-r * T) * maximum((I - E), Zero))/sqrt(n)
    lookback_floating_call_Error   = std(exp(-r * T) * maximum((S - L), Zero))/sqrt(n)

    lookback_fixed_put_Error       = std(exp(-r * T) * maximum((E - L), Zero))/sqrt(n)
    lookback_floating_put_Error    = std(exp(-r * T) * maximum((I - S), Zero))/sqrt(n)

    results_lookback = pd.DataFrame(columns=['Strike','Option','Price','Std Error'])
    
    results_lookback['Strike']=pd.Series(['Fixed','Fixed','Floating','Floating'])
    results_lookback['Option']=pd.Series(['Call','Put','Call','Put'])
    results_lookback['Price']=pd.Series([lookback_fixed_call, 
                                     lookback_fixed_put,
                                     lookback_floating_call,
                                     lookback_floating_put])

    results_lookback['Std Error']=pd.Series([lookback_fixed_call_Error, 
                                     lookback_fixed_put_Error,
                                     lookback_floating_call_Error,
                                     lookback_floating_put_Error])
    return results_lookback

def generate_random_walk_and_max_min(t, n, frequency):
    """Generate full spot, running-max, and running-min paths for plotting.

    On non-monitor dates, the running extrema are carried forward unchanged and
    only update when the time index is in the monitoring set defined by
    ``frequency``.
    """

    dt=T/t          # Time step

    random_paths = random.standard_normal((t, n))
    S = zeros((t,n))
    I = zeros((t,n))
    L = zeros((t,n))
    S[0] = ones(n)*S0
    I[0] = ones(n)*S0
    L[0] = ones(n)*S0
    K = range(0,t,frequency)

    ###Simulating Geometric Brownian Motion using the Euler Scheme###

    for j in range(0, t-1):  
            S[j+1] = S[j] * (1+sigma*sqrt(dt)*random_paths[j]+r*dt)
            if j in K:
                I[j+1] = updating_rule(I[j], S[j+1], 'Max')
                L[j+1] = updating_rule(L[j], S[j+1], 'Min')
            else:
                I[j+1] = I[j]
                L[j+1] = L[j]
    
    return S,I,L
