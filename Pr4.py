import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.tsa.stattools import ccf
from scipy import stats

def analyze_solar_impact(data):

    rad = data['radiation']
    gen = data['generation']
    
    # 1. Лінійна регресія
    slope, intercept, r_val, p_val, _ = stats.linregress(rad, gen)
    data['regression_line'] = slope * rad + intercept
    
    # 2. Крос-кореляція (CCF)
    lags = np.arange(-20, 21)
    ccf_values = [pd.Series(gen).corr(pd.Series(rad).shift(l)) for l in lags]
    
    # 3. Візуалізація
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    sns.regplot(x='radiation', y='generation', data=data, ax=axes[0], 
                scatter_kws={'alpha':0.3, 'color':'teal'}, line_kws={'color':'red'})
    axes[0].set_title(f'Лінійна регресія\n$R^2 = {r_val**2:.3f}$, p-value = {p_val:.2e}')

    axes[1].stem(lags, ccf_values)
    axes[1].axhline(0, color='black', linewidth=1)

    conf_level = 1.96 / np.sqrt(len(rad))
    axes[1].axhline(conf_level, color='gray', linestyle='--')
    axes[1].axhline(-conf_level, color='gray', linestyle='--')
    
    best_lag = lags[np.argmax(ccf_values)]
    axes[1].set_title(f'Крос-кореляційна функція\nНайкращий зсув (lag): {best_lag}')
    axes[1].set_xlabel('Зсув (Lags)')
    axes[1].set_ylabel('Кореляція')

    plt.tight_layout()
    plt.show()

n = 500
t = np.arange(n)

rad_sim = 500 + 300 * np.sin(2 * np.pi * t / 48) + np.random.normal(0, 50, n)
gen_sim = 0.7 * np.roll(rad_sim, 4) + np.random.normal(0, 30, n)

df = pd.DataFrame({'radiation': rad_sim, 'generation': gen_sim})
analyze_solar_impact(df)