"""Build report tables and figures from measured data. No synthetic results."""
from pathlib import Path
import platform
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LAB = Path(__file__).resolve().parent
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else LAB / 'results' / 'full'
OUT = LAB / 'plots' / DATA.name
OUT.mkdir(parents=True, exist_ok=True)
df = pd.read_csv(DATA / 'measurements.csv')
sc = pd.read_csv(DATA / 'scaling.csv')
errors = pd.read_csv(DATA / 'correctness.csv')
versions = [v for v in ['Naive','OMP_1','OMP_2','OMP_4','OMP_SIMD','CUDA'] if v in df.version.unique()]
labels = {'Naive':'Naive CPU','OMP_1':'OMP (1)','OMP_2':'OMP (2)','OMP_4':'OMP (4)','OMP_SIMD':'OMP + AVX2 (4)','CUDA':'CUDA (kernel)'}
metrics = [('time_ms','Time (ms)'),('gflops','Effective GFLOPS'),('gb_s','Effective GB/s'),('speedup','Speedup vs naive')]
for i,(metric,_) in enumerate(metrics,1):
    wide = df.pivot(index=['M','N'],columns='version',values=metric).reindex(columns=versions)
    order = df[['M','N']].drop_duplicates().itertuples(index=False,name=None)
    wide = wide.reindex(list(order)).rename(columns=labels)
    wide.to_csv(DATA / f'table_{i}_{metric}.csv', float_format='%.8g')
errors.groupby('version')[['max_abs','max_rel','max_row_sum_error']].max().reindex(versions).to_csv(DATA / 'correctness_summary.csv')
for fixed,variable in [('M','N'),('N','M')]:
    subset = df[df[fixed]==1024]
    for metric,ylabel in [('gflops','Effective GFLOPS'),('gb_s','Effective GB/s'),('time_ms','Time (ms)')]:
        fig, ax = plt.subplots(figsize=(8,5), layout='constrained')
        for ver in versions:
            part = subset[subset.version==ver].sort_values(variable)
            ax.plot(part[variable],part[metric],marker='o',label=labels[ver])
        ax.set_xscale('log',base=2)
        ticks=sorted(subset[variable].unique())
        ax.set_xticks(ticks, [str(v) for v in ticks])
        if metric=='time_ms': ax.set_yscale('log')
        ax.set(xlabel=variable,ylabel=ylabel,title=f'Softmax: {fixed} = 1024, variable {variable}')
        ax.grid(True,alpha=.25); ax.legend(fontsize=8,ncol=2)
        fig.savefig(OUT / f'{metric}_fixed_{fixed}.png',dpi=180)
        plt.close(fig)
fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
for size in ['small','medium','large']:
    part=sc[sc['size']==size].sort_values('threads')
    if not part.empty:
        m,n=part.iloc[0][['M','N']].astype(int)
        ax.plot(part.threads,part.speedup,marker='o',label=f'{size}: {m} x {n}')
ax.set(xlabel='OpenMP threads',ylabel='Speedup vs OMP (1)',title='OpenMP scaling')
ax.set_xticks(sorted(sc.threads.unique())); ax.grid(True,alpha=.25); ax.legend()
fig.savefig(OUT/'omp_scaling.png',dpi=180); plt.close(fig)
(DATA/'python_versions.txt').write_text(f'Python {platform.python_version()}\nNumPy {np.__version__}\nPandas {pd.__version__}\nMatplotlib {matplotlib.__version__}\n',encoding='utf-8')
print(f'4 metric tables and 7 graphs generated: {OUT}')
