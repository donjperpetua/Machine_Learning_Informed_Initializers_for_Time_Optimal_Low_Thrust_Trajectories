from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from argparse import ArgumentParser
parser=ArgumentParser()
parser.add_argument('--input',type=Path,default=Path(__file__).resolve().parents[2]/'results/model_validation/benchmark/scipy_results.csv')
args=parser.parse_args()
out=Path(__file__).resolve().parents[2]/'results/model_validation/recomputed'
out.mkdir(parents=True,exist_ok=True)
df=pd.read_csv(args.input)
d=df.pivot(index='transfer_id',columns='model',values='accepted')
assert d.shape==(4253,2) and d.notna().all().all()
print('Paired outcomes',pd.crosstab(d.mlp,d.diffusion).to_string())
colors=['#006E70','#65539A']
fig,(left,right)=plt.subplots(1,2,figsize=(9,4.6),layout='constrained')
summary=[]
for i,name in enumerate(['mlp','diffusion']):
    m=df[df.model.eq(name)]; ok=m[m.accepted.eq(1)];rate=len(ok)/len(m)*100
    left.barh(i,rate,height=.48,color=colors[i])
    left.text(rate-1,i,f'{rate:.2f}%  ({len(ok):,})',ha='right',va='center',color='white',weight='bold')
    v=np.sort(ok.trial_iterations.to_numpy());right.step(v,np.arange(1,len(v)+1)/len(v)*100,where='post',label=['MLP','Diffusion'][i],color=colors[i])
    summary.append(dict(model=name,test_cases=len(m),converged=len(ok),convergence_percent=rate,successful_mean_iterations=ok.trial_iterations.mean(),successful_median_iterations=ok.trial_iterations.median(),all_attempt_mean_iterations=m.trial_iterations.mean()))
left.set(yticks=[0,1],yticklabels=['MLP','Diffusion'],xlim=(0,100),xlabel='Verified convergence (%)',title='One optimizer attempt per transfer')
left.invert_yaxis()
right.set(xlabel='Trial iterations',ylabel='Cumulative share of converged solves (%)',title='Iterations among successful solves',ylim=(0,101))
right.legend(frameon=False);right.grid(alpha=.2)
for ax in (left,right):ax.spines[['right','top']].set_visible(False)
fig.suptitle('Original 4,253 held-out transfers · matched SciPy shooting benchmark',weight='bold')
fig.savefig(out/'scipy_comparison.png',dpi=175)
s=pd.DataFrame(summary);s.to_csv(out/'scipy_summary.csv',index=False);print(s.to_string(index=False))
