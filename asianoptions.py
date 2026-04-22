"""Asian option pricing utilities.

This module combines analytical benchmarks and Monte Carlo estimators for
fixed- and floating-strike Asian options under a simple Black-Scholes-style
equity model.

Coverage
--------
- exact formulas for geometric-average Asian options,
- Turnbull-Wakeman and Kemna-Vorst approximations for arithmetic Asians,
- plain Monte Carlo pricing for arithmetic and geometric averaging,
- antithetic-variates estimators, and
- helper routines for visualizing pathwise averages.

Model assumptions
-----------------
- Spot follows a risk-neutral diffusion with constant volatility.
- The Monte Carlo path simulation uses the Euler-Maruyama scheme.
- No dividend yield or convenience yield is modeled explicitly.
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
def get_fixed_geometric_pricing():
    """Return exact prices for fixed-strike geometric-average Asian options.

    The payoff uses the continuously sampled geometric average over ``[0, T]``:
    ``max(G_T - E, 0)`` for the call and ``max(E - G_T, 0)`` for the put.
    """
    mu = r - (sigma**2)/2
    d1 = (-log(E)+(mu*T/2)+log(S0))/(sigma*sqrt(T/3))
    d2 = d1 + sigma*sqrt(T/3)
    
    analytical_call = exp(-r*T)*(-E*norm.cdf(d1)+S0*norm.cdf(d2)*exp((mu*T/2)+(sigma**2)*T/6))
    analytical_put  = exp(-r*T)*(E*norm.cdf(-d1)-S0*norm.cdf(-d2)*exp((mu*T/2)+(sigma**2)*T/6))

    return analytical_call,analytical_put

def get_floating_geometric_pricing():
    """Return exact prices for floating-strike geometric-average Asian options.

    The floating-strike contracts use terminal spot versus the continuous
    geometric average:
    ``max(S_T - G_T, 0)`` for the call and ``max(G_T - S_T, 0)`` for the put.
    """
    mu = r + (sigma**2)/2
    d1 = (-log(E)+(mu*T/2)+log(S0))/(sigma*sqrt(T/3))
    d2 = d1 - sigma*sqrt(T/3)
    
    analytical_call = S0*norm.cdf(d1)-E*(exp((-mu*T/2)+(sigma**2)*T/6))*norm.cdf(d2)
    analytical_put  = -S0*norm.cdf(-d1)+E*(exp((-mu*T/2)+(sigma**2)*T/6))*norm.cdf(-d2)

    return analytical_call,analytical_put

def call_formula(b, r, d1, d2):
    """Black-Scholes-with-carry helper used by the Asian approximations."""
    return S0*exp((b-r)*T)*norm.cdf(d1)-E*exp(-r*T)*norm.cdf(d2)

def put_formula(b, r, d1, d2):
    """Put counterpart to ``call_formula`` under the same carry convention."""
    return -S0*exp((b-r)*T)*norm.cdf(-d1)+E*exp(-r*T)*norm.cdf(-d2)

def get_T_W_approx():
    """Return Turnbull-Wakeman approximations for arithmetic-average Asians.

    This is an approximation for continuously sampled fixed-strike
    arithmetic-average Asian call and put prices under the module parameters.
    """

    X1 = (exp(r*T)-1)/(r*T)

    X2_1_1 = (2*r+sigma**2)*T
    X2_2_1 = (r+sigma**2)*(2*r+sigma**2)*(T**2)
    X2_3_1 = r*(T**2)
    X2_4_1 = (2*r+sigma**2)
    X2_5_1 = r*T
    X2_6_1 = r+sigma**2

    X2_1_2 = (2*exp(X2_1_1))/(X2_2_1)
    X2_2_2 = (2/X2_3_1)*((1/X2_4_1) - (exp(X2_5_1)/X2_6_1))

    X2 = X2_1_2 + X2_2_2
    b = log(X1)/T
    
    sigma_new = sqrt((log(X2)/T)-2*b)
    
    d1 = (log(S0/E)+(b+0.5*(sigma_new**2))*T)/(sigma_new*sqrt(T))
    d2 = d1-sigma_new*sqrt(T)
    
    W_T_call_price  = call_formula(b, r, d1, d2)
    W_T_put_price   = put_formula(b, r, d1, d2)

    return W_T_call_price,W_T_put_price

def get_K_W_approx():
    """Return Kemna-Vorst-style moment-matching approximations.

    The implementation uses the common effective-drift / effective-volatility
    reduction for arithmetic-average Asian options, assuming valuation at
    inception ``t = 0``.
    """
    # Assumed t = 0

    b = 0.5*(r-((sigma**2)/6))
    sigma_new = sigma/sqrt(3)

    d1 = (log(S0/E) + (b+(0.5*(sigma_new**2)*T)))/(sigma_new*sqrt(T)) 
    d2 = d1-sigma_new*sqrt(T)

    K_W_call_price  = call_formula(b, r, d1, d2)
    K_W_put_price   = put_formula(b, r, d1, d2)

    return K_W_call_price,K_W_put_price

# Monte Carlo methods

def updating_rule(A, S, i, a_type):
    """Update a running arithmetic or geometric average.

    Parameters
    ----------
    A : numpy.ndarray
        Current running average state.
    S : numpy.ndarray
        Newly observed spot level(s) at a monitoring date.
    i : int
        Observation count used in the recursive average update.
    a_type : str
        Either ``'Arithmetic'`` or ``'Geometric'``.
    """
    if a_type == 'Arithmetic':
        A = ((i-1)/i)*A + S/i
    elif a_type == 'Geometric':
        A = exp((i-1)/i*log(A)+log(S)/i)
    else:
        print('This average type is not considered here')
    return A

def get_S_A(t, frequency, n, average_type):
    """Simulate terminal spot and running average states.

    Parameters
    ----------
    t : int
        Number of simulation steps over ``[0, T]``.
    frequency : int
        Monitoring interval in grid steps. ``1`` means every simulated step,
        ``5`` means every fifth step, and so on.
    n : int
        Number of Monte Carlo paths.
    average_type : str
        Either ``'Arithmetic'`` or ``'Geometric'``.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Terminal spot values and terminal running-average values.

    """

    dt = T/t

    # Set the random seed for reproducibility
    # Same seed leads to the same set of random values
    random.seed(10000) 
    
    random_path = random.standard_normal((t, n))
    S = ones(n) * S0
    A = ones(n) * S0
    
    K = range(0, t, frequency)
    
    i = 2
    for j in range(0, t):  
        S = S * (1 + sigma * sqrt(dt) * random_path[j] + r * dt)
        if j in K:
            A = updating_rule(A, S, i, average_type)
            i=i+1

    return S, A

def get_option_pricing(timesteps, frequency, n_sims, option_type, strike_type, average_type):
    """Price a single Asian option configuration by Monte Carlo.

    Contract conventions
    --------------------
    - Fixed-strike call: ``max(A_T - E, 0)``
    - Fixed-strike put: ``max(E - A_T, 0)``
    - Floating-strike call: ``max(S_T - A_T, 0)``
    - Floating-strike put: ``max(A_T - S_T, 0)``

    Here ``A_T`` denotes either the arithmetic or geometric monitored average,
    depending on ``average_type``.
    """
    
    S, A = get_S_A(timesteps, frequency, n_sims, average_type)
    Zero = zeros(n_sims)

    if strike_type == 'Fixed':
        if option_type == 'Call':
            option_price  = average(exp(-r * T) * maximum((A - E), Zero))
        elif option_type=='Put':
            option_price  = average(exp(-r * T) * maximum((E - A), Zero)) 
        else:
            print('Wrong Option')
        
    elif strike_type == 'Floating':
        if option_type == 'Call':
            option_price  = average(exp(-r * T) * maximum((S - A), Zero))
        elif option_type=='Put':
            option_price  = average(exp(-r * T) * maximum((A - S), Zero)) 
        else:
            print('Wrong Option')
        
    else:
        print('Wrong StrikeType')

    return option_price

def get_option_pricing_all_frequencies(timesteps, n_sims, option_type, strike_type, average_type):
    """Plot the price estimate as the monitoring interval varies.

    The x-axis is the monitoring interval measured in simulation steps, not
    the number of observations.
    """

    simulate_paths = zeros(timesteps)
    for freq in range(1, timesteps+1):
        option_pricing = get_option_pricing(timesteps, freq, n_sims, option_type, strike_type, average_type)
        simulate_paths[freq-1] = option_pricing

    
    title = strike_type + ' ' + average_type + ' ' + option_type
    plt.plot(range(0, timesteps), simulate_paths)
    plt.title(title)
    plt.ylabel('index levels')
    plt.xlabel('time steps')
    plt.savefig(title)
    plt.show()

def get_option_pricing_all_results(t, n, frequency):
    """Return a result table for all Asian payoff combinations.

    The returned DataFrame contains fixed/floating strike, arithmetic/geometric
    sampling, option type, Monte Carlo price, and the standard error estimate.
    """
    
    dt = T/t

    # Set the random seed for reproducibility
    # Same seed leads to the same set of random values
    random.seed(10000) 

    random_path = random.standard_normal((t, n))
    S = ones(n) * S0
    A = ones(n) * S0
    G = ones(n) * S0
    
    K = range(0, t, frequency)
    
    i = 2
    for j in range(0, t):  
        S = S * (1 + sigma * sqrt(dt) * random_path[j] + r * dt)
        if j in K:
            A = updating_rule(A, S, i, 'Arithmetic')
            G = updating_rule(G, S, i, 'Geometric')
            i=i+1

    return get_option_results_all(n, A, G, S)

def get_option_pricing_all_results_antithetics(t, n, frequency):
    """Return a result table using antithetic-variates Monte Carlo.

    Each path is paired with its sign-flipped Gaussian shock sequence, and the
    estimator averages the paired discounted payoffs before reporting prices
    and standard errors.
    """
    
    dt = T/t

    # Set the random seed for reproducibility
    # Same seed leads to the same set of random values
    random.seed(10000) 
    
    random_path_1 = random.standard_normal((t, n))
    random_path_2 = - random_path_1
    S_1 = ones(n) * S0
    S_2 = ones(n) * S0
    A_1 = ones(n) * S0
    G_1 = ones(n) * S0
    A_2 = ones(n) * S0
    G_2 = ones(n) * S0
    
    K = range(0, t, frequency)
    
    i = 2
    for j in range(0, t):  
        S_1 = S_1 * (1 + sigma * sqrt(dt) * random_path_1[j] + r * dt)
        S_2 = S_2 * (1 + sigma * sqrt(dt) * random_path_2[j] + r * dt)
        if j in K:
            A_1 = updating_rule(A_1, S_1, i, 'Arithmetic')
            G_1 = updating_rule(G_1, S_1, i, 'Geometric')
            A_2 = updating_rule(A_2, S_2, i, 'Arithmetic')
            G_2 = updating_rule(G_2, S_2, i, 'Geometric')
            i=i+1

    Zero = zeros(n)

    asian_fixed_arithmetic_call_1      = exp(-r*T) * maximum((A_1-E),Zero)
    asian_fixed_geometric_call_1       = exp(-r*T) * maximum((G_1-E),Zero)
    asian_floating_arithmetic_call_1   = exp(-r*T) * maximum((S_1-A_1),Zero)
    asian_floating_geometric_call_1    = exp(-r*T) * maximum((S_1-G_1),Zero)
    
    asian_fixed_arithmetic_put_1       = exp(-r*T) * maximum((E-A_1),Zero)
    asian_fixed_geometric_put_1        = exp(-r*T) * maximum((E-G_1),Zero)
    asian_floating_arithmetic_put_1    = exp(-r*T) * maximum((A_1-S_1),Zero)
    asian_floating_geometric_put_1     = exp(-r*T) * maximum((G_1-S_1),Zero)

    asian_fixed_arithmetic_call_2      = exp(-r*T) * maximum((A_2-E),Zero)
    asian_fixed_geometric_call_2       = exp(-r*T) * maximum((G_2-E),Zero)
    asian_floating_arithmetic_call_2   = exp(-r*T) * maximum((S_2-A_2),Zero)
    asian_floating_geometric_call_2    = exp(-r*T) * maximum((S_2-G_2),Zero)
    
    asian_fixed_arithmetic_put_2       = exp(-r*T) * maximum((E-A_2),Zero)
    asian_fixed_geometric_put_2        = exp(-r*T) * maximum((E-G_2),Zero)
    asian_floating_arithmetic_put_2    = exp(-r*T) * maximum((A_2-S_2),Zero)
    asian_floating_geometric_put_2     = exp(-r*T) * maximum((G_2-S_2),Zero)

    asian_fixed_arithmetic_call      = (average(asian_fixed_arithmetic_call_1) + average(asian_fixed_arithmetic_call_2))/2
    asian_fixed_geometric_call       = (average(asian_fixed_geometric_call_1) + average(asian_fixed_geometric_call_2))/2
    asian_floating_arithmetic_call   = (average(asian_floating_arithmetic_call_1) + average(asian_floating_arithmetic_call_2))/2
    asian_floating_geometric_call    = (average(asian_floating_geometric_call_1) + average(asian_floating_geometric_call_2))/2

    asian_fixed_arithmetic_put       = (average(asian_fixed_arithmetic_put_1) + average(asian_fixed_arithmetic_put_2))/2
    asian_fixed_geometric_put        = (average(asian_fixed_geometric_put_1) + average(asian_fixed_geometric_put_2))/2
    asian_floating_arithmetic_put    = (average(asian_floating_arithmetic_put_1) + average(asian_floating_arithmetic_put_2))/2
    asian_floating_geometric_put     = (average(asian_floating_geometric_put_1) + average(asian_floating_geometric_put_2))/2

    asian_fixed_arithmetic_call_Error      = std((asian_fixed_arithmetic_call_1 + asian_fixed_arithmetic_call_2)/2)/sqrt(n)
    asian_fixed_geometric_call_Error       = std((asian_fixed_geometric_call_1 + asian_fixed_geometric_call_2)/2)/sqrt(n)
    asian_floating_arithmetic_call_Error   = std((asian_floating_arithmetic_call_1 + asian_floating_arithmetic_call_2)/2)/sqrt(n)
    asian_floating_geometric_call_Error    = std((asian_floating_geometric_call_1 + asian_floating_geometric_call_2)/2)/sqrt(n)

    asian_fixed_arithmetic_put_Error      = std((asian_fixed_arithmetic_put_1 + asian_fixed_arithmetic_put_2)/2)/sqrt(n)
    asian_fixed_geometric_put_Error       = std((asian_fixed_geometric_put_1 + asian_fixed_geometric_put_2)/2)/sqrt(n)
    asian_floating_arithmetic_put_Error   = std((asian_floating_arithmetic_put_1 + asian_floating_arithmetic_put_2)/2)/sqrt(n)
    asian_floating_geometric_put_Error    = std((asian_floating_geometric_put_1 + asian_floating_geometric_put_2)/2)/sqrt(n)


    results_asian = pd.DataFrame(columns=['Strike','Sampling','Option','Price','Std Error'])
    
    results_asian['Strike']=pd.Series(['Fixed','Fixed','Fixed','Fixed','Floating','Floating','Floating','Floating'])
    results_asian['Sampling']=pd.Series(['Arithmetic','Geometric','Arithmetic','Geometric','Arithmetic','Geometric','Arithmetic','Geometric'])
    results_asian['Option']=pd.Series(['Call','Call','Put','Put','Call','Call','Put','Put'])
    results_asian['Price']=pd.Series([asian_fixed_arithmetic_call, asian_fixed_geometric_call, 
                                     asian_fixed_arithmetic_put, asian_fixed_geometric_put,
                                     asian_floating_arithmetic_call, asian_floating_geometric_call,
                                     asian_floating_arithmetic_put, asian_floating_geometric_put])
    results_asian['Std Error']=pd.Series([asian_fixed_arithmetic_call_Error, asian_fixed_geometric_call_Error, 
                                     asian_fixed_arithmetic_put_Error, asian_fixed_geometric_put_Error,
                                     asian_floating_arithmetic_call_Error, asian_floating_geometric_call_Error,
                                     asian_floating_arithmetic_put_Error, asian_floating_geometric_put_Error])
    

    
    return results_asian

def get_option_results_all(n, A, G, ST):
    """Assemble price and standard-error summaries for Asian contracts.

    Parameters
    ----------
    n : int
        Number of Monte Carlo samples.
    A : numpy.ndarray
        Terminal arithmetic averages.
    G : numpy.ndarray
        Terminal geometric averages.
    ST : numpy.ndarray
        Terminal spot values.
    """
    
    Zero = zeros(n)

    asian_fixed_arithmetic_call      = average(exp(-r*T) * maximum((A-E),Zero))
    asian_fixed_geometric_call       = average(exp(-r*T) * maximum((G-E),Zero))
    asian_floating_arithmetic_call   = average(exp(-r*T) * maximum((ST-A),Zero))
    asian_floating_geometric_call    = average(exp(-r*T) * maximum((ST-G),Zero))
    
    asian_fixed_arithmetic_put       = average(exp(-r*T) * maximum((E-A),Zero))
    asian_fixed_geometric_put        = average(exp(-r*T) * maximum((E-G),Zero))
    asian_floating_arithmetic_put    = average(exp(-r*T) * maximum((A-ST),Zero))
    asian_floating_geometric_put     = average(exp(-r*T) * maximum((G-ST),Zero))

    asian_fixed_arithmetic_call_Error      = std(exp(-r*T) * maximum((A-E),Zero))/sqrt(n)
    asian_fixed_geometric_call_Error       = std(exp(-r*T) * maximum((G-E),Zero))/sqrt(n)
    asian_floating_arithmetic_call_Error   = std(exp(-r*T) * maximum((ST-A),Zero))/sqrt(n)
    asian_floating_geometric_call_Error    = std(exp(-r*T) * maximum((ST-G),Zero))/sqrt(n)

    asian_fixed_arithmetic_put_Error       = std(exp(-r*T) * maximum((E-A),Zero))/sqrt(n)
    asian_fixed_geometric_put_Error        = std(exp(-r*T) * maximum((E-G),Zero))/sqrt(n)
    asian_floating_arithmetic_put_Error    = std(exp(-r*T) * maximum((A-ST),Zero))/sqrt(n)
    asian_floating_geometric_put_Error     = std(exp(-r*T) * maximum((G-ST),Zero))/sqrt(n)

    results_asian = pd.DataFrame(columns=['Strike','Sampling','Option','Price','Std Error'])
    
    results_asian['Strike']=pd.Series(['Fixed','Fixed','Fixed','Fixed','Floating','Floating','Floating','Floating'])
    results_asian['Sampling']=pd.Series(['Arithmetic','Geometric','Arithmetic','Geometric','Arithmetic','Geometric','Arithmetic','Geometric'])
    results_asian['Option']=pd.Series(['Call','Call','Put','Put','Call','Call','Put','Put'])
    results_asian['Price']=pd.Series([asian_fixed_arithmetic_call, asian_fixed_geometric_call, 
                                     asian_fixed_arithmetic_put, asian_fixed_geometric_put,
                                     asian_floating_arithmetic_call, asian_floating_geometric_call,
                                     asian_floating_arithmetic_put, asian_floating_geometric_put])
    results_asian['Std Error']=pd.Series([asian_fixed_arithmetic_call_Error, asian_fixed_geometric_call_Error, 
                                     asian_fixed_arithmetic_put_Error, asian_fixed_geometric_put_Error,
                                     asian_floating_arithmetic_call_Error, asian_floating_geometric_call_Error,
                                     asian_floating_arithmetic_put_Error, asian_floating_geometric_put_Error])
    return results_asian

def generate_random_walk_and_average(t, n, frequency):
    """Generate full spot, arithmetic-average, and geometric-average paths.

    This helper is intended for plotting. On non-monitor dates, the running
    averages are held flat and only update when the time index is in the
    monitoring set defined by ``frequency``.
    """

    dt=T/t          # Time step

    random_paths = random.standard_normal((t, n))
    S = zeros((t,n))
    A = zeros((t,n))
    G = zeros((t,n))
    S[0] = ones(n)*S0
    A[0] = ones(n)*S0
    G[0] = ones(n)*S0
    i = 2
    K = range(0,t,frequency)

    ###Simulating Geometric Brownian Motion using the Euler Scheme###

    for j in range(0, t-1):  
            S[j+1] = S[j] * (1+sigma*sqrt(dt)*random_paths[j]+r*dt)
            if j in K:
                A[j+1] = updating_rule(A[j], S[j+1], i, 'Arithmetic')
                G[j+1] = updating_rule(G[j], S[j+1], i, 'Geometric')
                i=i+1
            else:
                A[j+1] = A[j]
                G[j+1] = G[j]
    
    return S,A,G
