import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import jarque_bera

# Set seed for reproducibility
np.random.seed(42)

def get_stock_data(symbols, period="2y"):
    """
    Fetches and cleans historical data using yfinance.
    Returns annual returns, cov matrix, and raw returns for validation.
    """
    print(f"Fetching data for sub-industries (ETFs): {symbols}")
    df = yf.download(symbols, period=period, auto_adjust=True)
    
    if df.empty:
        raise ValueError("No data downloaded from yfinance.")

    if isinstance(df.columns, pd.MultiIndex):
        data = df['Close']
    else:
        data = df[['Close']]
    
    data = data.dropna(axis=1, how='all').ffill().bfill().dropna()
    
    if data.empty:
        raise ValueError("Data became empty after cleaning.")
    
    returns = data.pct_change().dropna()
    
    # Split into Train and Test for validation (Backtesting)
    split_idx = int(len(returns) * 0.7)
    train_returns = returns.iloc[:split_idx]
    test_returns = returns.iloc[split_idx:]
    
    mean_returns = train_returns.mean() * 252
    cov_matrix = train_returns.cov() * 252
    
    valid_symbols = mean_returns.index.tolist()
    return mean_returns, cov_matrix, valid_symbols, train_returns, test_returns

def validate_model(best_weights, symbols, train_returns, test_returns):
    """
    Performs validation tests:
    1. Jarque-Bera Normality Test
    2. Out-of-sample Backtesting
    3. Benchmark Comparison (Equal Weighted)
    """
    print("\n" + "="*40)
    print("MODEL VALIDATION TESTS")
    print("="*40)
    
    # 1. Normality Test (Jarque-Bera) - Financial returns are often not normal
    print("\n1. Normality Test (Jarque-Bera):")
    for sym in symbols:
        _, p_value = jarque_bera(train_returns[sym])
        status = "Normal" if p_value > 0.05 else "Non-Normal (Fat Tails)"
        print(f"   {sym}: p-value = {p_value:.4f} -> {status}")

    # 2. Backtesting (Out-of-Sample Performance)
    # Calculate returns on test data
    portfolio_test_returns = np.dot(test_returns[symbols], best_weights)
    cumulative_test_return = (1 + portfolio_test_returns).prod() - 1
    
    # 3. Benchmark Comparison (Equal Weighted Portfolio)
    n = len(symbols)
    ew_weights = np.ones(n) / n
    ew_test_returns = np.dot(test_returns[symbols], ew_weights)
    cumulative_ew_return = (1 + ew_test_returns).prod() - 1
    
    print(f"\n2. Out-of-Sample Backtest (Last 30% of data):")
    print(f"   GA Optimized Portfolio Return: {cumulative_test_return*100:.2f}%")
    print(f"   Equal Weighted Benchmark Return: {cumulative_ew_return*100:.2f}%")
    
    if cumulative_test_return > cumulative_ew_return:
        print("   Status: OPTIMIZED PORTFOLIO OUTPERFORMED BENCHMARK")
    else:
        print("   Status: BENCHMARK OUTPERFORMED (Check Constraints/Overfitting)")

def fitness_function(weights, mean_returns, cov_matrix, c, K, lambda_p, prev_weights):
    expected_return = np.dot(weights, mean_returns)
    variance = np.dot(weights.T, np.dot(cov_matrix, weights))
    tc = c * np.sum(np.abs(weights - prev_weights))
    
    active_assets = np.sum(weights > 0.01) # Threshold
    pc = lambda_p * (active_assets - K) if active_assets > K else 0
    
    return expected_return - variance - tc - pc

class GeneticAlgorithm:
    def __init__(self, n_assets, mean_returns, cov_matrix, pop_size=100, generations=200):
        self.n_assets = n_assets
        self.mean_returns = mean_returns
        self.cov_matrix = cov_matrix
        self.pop_size = pop_size
        self.generations = generations
        self.c = 0.002
        self.K = 4            # Cardinality constraint (max 4 sub-industries)
        self.lambda_p = 0.5
        self.prev_weights = np.zeros(n_assets)
        
    def run(self):
        population = np.random.dirichlet(np.ones(self.n_assets), self.pop_size)
        best_fitness_history = []
        
        for gen in range(self.generations):
            fitness_scores = np.array([
                fitness_function(ind, self.mean_returns, self.cov_matrix, 
                                 self.c, self.K, self.lambda_p, self.prev_weights)
                for ind in population
            ])
            
            best_idx = np.argmax(fitness_scores)
            best_fitness_history.append(fitness_scores[best_idx])
            new_population = [population[best_idx]]
            
            while len(new_population) < self.pop_size:
                # Tournament Selection
                idxs = np.random.choice(len(population), size=2, replace=False)
                p1 = population[idxs[0]] if fitness_scores[idxs[0]] > fitness_scores[idxs[1]] else population[idxs[1]]
                
                idxs = np.random.choice(len(population), size=2, replace=False)
                p2 = population[idxs[0]] if fitness_scores[idxs[0]] > fitness_scores[idxs[1]] else population[idxs[1]]
                
                # Crossover
                alpha = np.random.rand()
                child = alpha * p1 + (1 - alpha) * p2
                child /= np.sum(child)
                
                # Mutation
                if np.random.rand() < 0.1:
                    child[np.random.randint(self.n_assets)] += np.random.normal(0, 0.05)
                    child = np.clip(child, 0, 1)
                    child /= np.sum(child)
                
                new_population.append(child)
            population = np.array(new_population)
            
        return population[np.argmax(fitness_scores)], best_fitness_history

def main():
    # Attempt with very few symbols to avoid rate limits
    sub_industries = {
        'SOXX': 'Semiconductors',
        'KRE': 'Regional Banking',
        'XOP': 'Oil & Gas Exploration'
    }
    symbols = list(sub_industries.keys())
    
    try:
        # Fetch data for the last 1 year
        annual_returns, annual_cov, valid_symbols, train_ret, test_ret = get_stock_data(symbols, period="1y")
    except Exception as e:
        print(f"Error: {e}")
        return

    ga = GeneticAlgorithm(len(valid_symbols), annual_returns, annual_cov)
    best_weights, history = ga.run()
    
    print("\n" + "="*40)
    print("SUB-INDUSTRY OPTIMIZATION RESULTS")
    print("="*40)
    
    allocations = pd.Series(best_weights, index=valid_symbols)
    print("\nOptimal Allocation by Sub-Industry:")
    for sym, weight in allocations[allocations > 0.01].items():
        print(f"{sub_industries[sym]} ({sym}): {weight*100:.2f}%")
        
    validate_model(best_weights, valid_symbols, train_ret, test_ret)
    
    plt.figure(figsize=(10, 6))
    plt.plot(history)
    plt.title("GA Convergence (Sub-Industry Optimization)")
    plt.xlabel("Generation")
    plt.ylabel("Fitness")
    plt.grid(True)
    plt.savefig("convergence_plot.png")
    print("\nNew Convergence plot saved.")

if __name__ == "__main__":
    main()
