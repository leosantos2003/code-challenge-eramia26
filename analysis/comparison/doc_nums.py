import json, subprocess, sys
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, "scripts")
from rehearse_lr import oof_predictions
from src.blend_eval import logit_mean, patient_halves, test_draws, win_rates
from src.data import read_training_data
from src.tuning import BEST_PARAMS_PATH
f,t,s=read_training_data("data/final_treino_val.csv"); y=t.to_numpy()
b=json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8")); h=json.loads(subprocess.check_output(["git","show","HEAD:artifacts/tuning/best_params.json"]))
a=SimpleNamespace(seed=7,repeats=10); o=lambda m,p:oof_predictions(m,m,p,f,t,s,a)
lg,tp,x,x2=o("lightgbm",b["lightgbm"]["params"]),o("tabpfn_finetuned",b["tabpfn_finetuned"]["params"]),o("xgboost",b["xgboost"]["params"]),o("xgboost",h["xgboost"]["params"])
cur=logit_mean(lg,tp,x); A,B=patient_halves(y)
dB=[test_draws(y,B,r,200) for r in range(10)]; dF=[test_draws(y,np.arange(len(y)),r,200) for r in range(10)]
for k in (6,8,10,12):
    v=win_rates(y,cur,logit_mean(lg,tp,x2),dB,k); u=win_rates(y,cur,logit_mean(lg,tp),dF,k)
    print(k,"x t216 B",round(v.mean(),1),(v>50).sum(),(v<50).sum(),"| x 2 membros todas",round(u.mean(),1),(u>50).sum(),(u<50).sum())
