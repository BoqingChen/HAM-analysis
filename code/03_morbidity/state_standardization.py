from pathlib import Path
import os,sys,ast,time,gc
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
from survey_design import ROOT, IN, Design, cellof, C, Q
import numpy as np,pandas as pd
O=ROOT/'results/state_morbidity'
(O/'annual').mkdir(parents=True,exist_ok=True)
def outcomes(d):
 good=d[C].notna().all(axis=1)
 chronic=d[[c for c in C if c not in ['depression','obesity']]].eq(1).any(axis=1)
 return pd.DataFrame({'any8':(chronic|d.obesity.eq(1)).astype(float).where(good),'any7':chronic.astype(float).where(good)})

from scipy.special import expit,logit
def fit_counts(W, Y):
    S, K = W.shape
    beta = np.r_[np.repeat(logit(np.clip(Y.sum() / W.sum(), 0.001, 0.999)), S), np.zeros(K - 1)]
    ridge = 0.0
    for it in range(80):
        eta = beta[:S, None] + np.r_[0, beta[S:]][None, :]
        p = expit(eta)
        v = W * p * (1 - p)
        res = Y - W * p
        H = np.zeros((S + K - 1, S + K - 1))
        H[:S, :S] = np.diag(v.sum(axis=1))
        H[S:, S:] = np.diag(v.sum(axis=0)[1:])
        H[:S, S:] = v[:, 1:]
        H[S:, :S] = v[:, 1:].T
        score = np.r_[res.sum(axis=1), res.sum(axis=0)[1:]] - ridge * beta
        H += np.eye(len(beta)) * ridge
        step = np.linalg.solve(H, score)
        ll = np.sum(Y * eta - W * np.logaddexp(0, eta)) - 0.5 * ridge * (beta @ beta)
        scale = 1.0
        while scale > 1 / 1024:
            trial = beta + scale * step
            ee = trial[:S, None] + np.r_[0, trial[S:]][None, :]
            if np.sum(Y * ee - W * np.logaddexp(0, ee)) - 0.5 * ridge * (trial @ trial) >= ll - 1e-12:
                break
            scale /= 2
        beta = trial
        if np.max(abs(scale * step)) < 1e-08:
            break
    else:
        raise RuntimeError('IRLS nonconvergence')
    p = expit(beta[:S, None] + np.r_[0, beta[S:]][None, :])
    v = W * p * (1 - p)
    H = np.zeros((S + K - 1, S + K - 1))
    H[:S, :S] = np.diag(v.sum(axis=1))
    H[S:, S:] = np.diag(v.sum(axis=0)[1:])
    H[:S, S:] = v[:, 1:]
    H[S:, :S] = v[:, 1:].T
    H += np.eye(len(beta)) * ridge
    return (p, np.linalg.inv(H), it + 1, float(np.linalg.cond(H)))
for year in range(2015,2026):
 path=O/f'annual/state_model_{year}.csv'
 if path.exists():print('Cached state',year,flush=True);continue
 tick=time.time();d=pd.read_pickle(IN/f'{year}.pkl.gz').reset_index(drop=True);design=Design(d);cell=cellof(d);yv=outcomes(d);w=d.survey_weight.to_numpy(float);states=d.state_fips.to_numpy(int);rows=[];diagnostics=[]
 for outcome in ['any8','any7']:
  x=yv[outcome].to_numpy(float);valid=np.isfinite(x);active=np.unique(states[valid]);S=len(active);si=np.minimum(np.searchsorted(active,states),S-1);den=w[valid].sum();W=np.bincount(si[valid]*60+cell[valid],weights=w[valid]/den,minlength=S*60).reshape(S,60);Y=np.bincount(si[valid]*60+cell[valid],weights=w[valid]*x[valid]/den,minlength=S*60).reshape(S,60);N=np.bincount(si[valid]*60+cell[valid],minlength=S*60).reshape(S,60)
  p,hi,it,cond=fit_counts(W,Y);mu=p@Q;J=p*(1-p)*Q[None,:];G=np.zeros((S,S+59));G[:,:S]=np.diag(J.sum(axis=1));G[:,S:]=J[:,1:];H=hi@G.T
  residual=np.zeros(len(d));residual[valid]=w[valid]/den*(x[valid]-p[si[valid],cell[valid]])
  hc=np.vstack([np.zeros((1,S)),H[S:,:]]);U=residual[:,None]*(H[si,:]+hc[cell,:]);rr=Y-W*p;score=np.r_[rr.sum(axis=1),rr.sum(axis=0)[1:]];U[valid]-=w[valid,None]/den*(score@H)[None,:]
  covariance=design.covariance(U,np.arange(len(d)));assert np.isfinite(mu).all() and np.isfinite(covariance).all()
  for j,st in enumerate(active):
   mask=valid&(states==st);ww=w[mask]
   rows.append(dict(year=year,scope='state_model',group=d.loc[states==st,'state'].iloc[0],state_fips=f'{st:02d}',variant='primary_fixed2019',outcome=outcome,estimate=mu[j],variance=covariance[j,j],n_valid=int(mask.sum()),effective_n=ww.sum()**2/(ww@ww),design_df=design.df,missing_target_cells=int((N[j]==0).sum()),model_extrapolation_weight=float(Q[N[j]==0].sum()),min_cell_n=int(N[j].min()),cells_under30=int((N[j]<30).sum()),method='Annual additive state+60demographic-cell logistic;fixed national2019 target;Taylor sandwich;unpenalized'))
  diagnostics.append(dict(year=year,outcome=outcome,states=S,iterations=it,Hessian_condition=cond,min_fitted=p.min(),max_fitted=p.max(),penalty=0.0,parameters=S+59,normalization='weights divided by annual valid-outcome weight total'))
  del U,H,covariance;gc.collect()
 pd.DataFrame(rows).to_csv(path,index=False);pd.DataFrame(diagnostics).to_csv(O/f'annual/state_model_diagnostics_{year}.csv',index=False)
 print('Completed state model',year,'seconds',round(time.time()-tick,1),flush=True);del d,design,yv;gc.collect()
