from pathlib import Path
import sys, subprocess, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np,pandas as pd
from scipy.optimize import root
from scipy.integrate import solve_ivp
from threadpoolctl import threadpool_limits
import argparse
import tempfile
here = Path(__file__).resolve().parent
repo = here.parents[1]
sys.path.insert(0, str(repo))
from src.model_validation.inspect_transfers import dynamics, INITIAL, TARGET, COSTATES, LU_KM, TU_S
from src.machine_learning.diffusion import ensemble, FEATURES, TARGETS
import joblib

parser=argparse.ArgumentParser(description="Run the matched single-shooting benchmark on Windows")
parser.add_argument("--limit",type=int,default=4253)
args=parser.parse_args()
if not 1<=args.limit<=4253: parser.error("limit must be 1..4253")
raw=pd.read_csv(repo/"data/raw/all_transfers_combined.csv")
frame=raw.loc[raw.converged.eq(1)&np.isfinite(raw[FEATURES+TARGETS]).all(axis=1)]
split=pd.read_csv(repo/"data/processed/split_indices_16features_states.csv")
ids=split.loc[split.split.eq("test"),"dataset_row_index"].to_numpy()
test=frame.iloc[ids].reset_index(drop=True)
models=repo/"models"
dm=joblib.load(models/"diffusion_original/conditional_diffusion.joblib")
mlp=joblib.load(models/"mlp_original/mlp_costates_tof_16features_states.joblib")
with threadpool_limits(2):
    diffusion=ensemble(dm,dm["xs"].transform(test[FEATURES]).astype("float32"),73,8)
    # Use CSV round-tripping consistent with the original evaluation workflow.
    from io import StringIO
    d=pd.read_csv(StringIO(pd.DataFrame(diffusion).to_csv(index=False))).to_numpy()
    test=pd.read_csv(StringIO(test.to_csv(index=False)))
    m=mlp["y_scaler"].inverse_transform(mlp["model"].predict(mlp["X_scaler"].transform(test[FEATURES])))
parts=[]
for name,values in (("diffusion",d),("mlp",m)):
    part=test.iloc[:args.limit].copy()
    part[["predicted_"+t for t in TARGETS]]=values[:args.limit]
    part["model"]=name
    part["candidate_row_index"]=ids[:args.limit]
    part["sample_id"]=0
    parts.append(part)
df=pd.concat(parts,ignore_index=True)
temp=tempfile.TemporaryDirectory()
folder=Path(temp.name)
worker_path=here/"Integrate.exe"
if not worker_path.is_file(): parser.error("Compile Integrate.cs first using the README command.")
local=threading.local()
processes=[]
def solve(item):
    i,row=item
    k=i+1
    target_file=folder/f'row_{k:03d}.csv'
    if target_file.exists():return
    if not hasattr(local,'worker'):
        local.worker=subprocess.Popen([str(worker_path)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,creationflags=subprocess.CREATE_NO_WINDOW)
        processes.append(local.worker)
    worker=local.worker
    start=row[INITIAL].to_numpy(float);goal=row[TARGET].to_numpy(float)
    seed=np.r_[row[COSTATES].to_numpy(float),row.predicted_time_of_flight]
    c,T=row.c_n,row.T_n
    def residual(y):
        return np.r_[y[:6]-goal,np.linalg.norm(y[7:13])-1,y[13]]
    trace=[]
    def fun(z):
        trace.append(z.copy())
        v=np.r_[start,1.,z,c,T]
        worker.stdin.write(' '.join(map(str,v))+'\n');worker.stdin.flush()
        line=worker.stdout.readline().strip()
        if line=='failed':return np.full(8,100.+np.linalg.norm(z-seed))
        return residual(np.array(line.split(),float))
    msg='';pos=vel=replay=np.nan;accepted=False
    result=root(fun,seed,method='hybr',options={'xtol':1e-9,'maxfev':450})
    z=result.x;res=np.linalg.norm(result.fun)
    if result.success and res<1e-6 and 0<z[-1]<c/T:
        sol=solve_ivp(dynamics,(0,z[-1]),np.r_[start,1.,z[:7]],args=(c,T),method='DOP853',
                      t_eval=np.linspace(0,z[-1],301),rtol=2e-12,atol=2e-13)
        if sol.success:
            r=residual(sol.y[:,-1]);replay=np.linalg.norm(r)
            pos=np.linalg.norm(r[:3])*LU_KM;vel=np.linalg.norm(r[3:6])*LU_KM/TU_S
            accepted=replay<1e-6 and sol.y[6].min()>0
            
    calls=np.asarray(trace)
    assert len(calls)==result.nfev and (calls[:3]==seed).all()
    # MINPACK fdjac1 probes the coordinates in order, once per column.
    # Reconstruct the unperturbed vector from adjacent probe points.
    j=3; jacobians=0; trials=0
    while j<len(calls):
        if j+8<=len(calls):
            base=calls[j].copy()
            base[0]=calls[j+1,0]
            h=np.sqrt(np.finfo(float).eps)*np.where(base!=0,abs(base),1.)
            probes=base+np.diag(h)
            if np.array_equal(calls[j:j+8],probes):
                jacobians+=1
                j+=8
                continue
        assert jacobians>=1
        trials+=1
        j+=1
    assert trials+8*jacobians+3==result.nfev
    data=dict(model=row.model,transfer_name=row.transfer_name,trial_iterations=trials,residual_evaluations=result.nfev,input_row_1based=k,transfer_id=row.candidate_row_index,sample_id=row.sample_id,
              solver_status=result.status,shooting_norm=res,replay_norm=replay,position_miss_km=pos,
              velocity_miss_km_s=vel,accepted=int(accepted),solver_message=result.message,
              **dict(zip(COSTATES,z[:7])),tof_TU=z[-1])
    for j in range(1,8):data['refined_costate_'+str(j)]=data.pop('predicted_costate_'+str(j))
    pd.DataFrame([data]).to_csv(target_file,index=False)
with threadpool_limits(1),ThreadPoolExecutor(max_workers=12) as pool:
    try:list(pool.map(solve,df.iterrows()))
    finally:
        for worker in processes:worker.stdin.close();worker.wait()

out=pd.concat([pd.read_csv(f) for f in folder.glob('row_*.csv')]).sort_values('input_row_1based')
assert len(out)==2*args.limit and out.input_row_1based.is_unique
destination=repo/'results/model_validation/recomputed'; destination.mkdir(parents=True,exist_ok=True)
out.to_csv(destination/'scipy_results.csv',index=False)
temp.cleanup()
print(out.groupby('model').accepted.agg(['size','sum','mean']))
print(out.query('accepted==1').groupby('model')[['trial_iterations','residual_evaluations']].mean())
