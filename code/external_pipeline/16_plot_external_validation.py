"""External validation figure set (ROC, calibration, decision curves,
AUC-by-panel forest, feature-transport shifts).
(Verbatim from the session that produced the external results.)"""
import pandas as pd,numpy as np,matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
from pathlib import Path
BASE='/home/user/ecg_reanalysis/outputs'
P=f'{BASE}/cpsc_extra_exact_external_primary'
C={'panel_16':'#0072B2','panel_20':'#56B4E9','panel_25':'#009E73','panel_50':'#E69F00','full_276_input':'#D55E00'}
L={'panel_16':'Panel 16 (exact)','panel_20':'Panel 20 (reconstructed)','panel_25':'Panel 25 (reconstructed)','panel_50':'Panel 50 (reconstructed)','full_276_input':'Full 276-input (exact)'}
plt.rcParams.update({'font.size':9,'figure.dpi':150,'savefig.dpi':220,'axes.spines.top':False,'axes.spines.right':False})

# ROC
pred=pd.read_csv(P+'_predictions.csv');perf=pd.read_csv(P+'_performance.csv')
y=pred.mi_label.to_numpy()
fig,ax=plt.subplots(figsize=(6.2,5.3))
for m in C:
 p=pred['probability_'+m].to_numpy();fpr,tpr,_=roc_curve(y,p)
 a=perf[(perf.cohort=='all_MI_vs_same_source_controls')&(perf.model==m)].iloc[0]
 ax.plot(fpr,tpr,color=C[m],lw=2,label=f"{L[m]}: {a.auc:.3f} ({a.auc_ci_low:.3f}–{a.auc_ci_high:.3f})")
ax.plot([0,1],[0,1],'--',color='.55',lw=1);ax.set(xlabel='1 − specificity',ylabel='Sensitivity',title='Same-source CPSC-Extra external discrimination')
ax.legend(loc='lower right',fontsize=7.5,frameon=False);fig.tight_layout();fig.savefig(P+'_roc.png');plt.close(fig)

# Calibration exact reported models
bins=pd.read_csv(P+'_calibration_bins.csv');cal=pd.read_csv(P+'_calibration.csv')
fig,ax=plt.subplots(figsize=(5.8,5.2));ax.plot([0,1],[0,1],'--',color='.55',label='Ideal')
for m in ['panel_16','full_276_input']:
 b=bins[(bins.cohort=='all_MI_vs_same_source_controls')&(bins.model==m)]
 r=cal[(cal.cohort=='all_MI_vs_same_source_controls')&(cal.model==m)].iloc[0]
 ax.plot(b.predicted,b.observed,'o-',color=C[m],lw=2,ms=4,label=f"{L[m]} (slope {r.calibration_slope:.2f})")
ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean frozen predicted probability',ylabel='Observed MI-code fraction',title='External calibration (assessment only; no recalibration)')
ax.legend(frameon=False);fig.tight_layout();fig.savefig(P+'_calibration.png');plt.close(fig)

# Decision curves exact models
d=pd.read_csv(P+'_decision_curve.csv');fig,ax=plt.subplots(figsize=(6.5,5.2))
base=d[(d.model=='panel_16')]
ax.plot(base.threshold,base.net_benefit_treat_all,'--',color='.45',label='Treat all');ax.axhline(0,color='black',lw=1,label='Treat none')
for m in ['panel_16','full_276_input']:
 q=d[d.model==m];ax.plot(q.threshold,q.net_benefit_model,color=C[m],lw=2,label=L[m])
ax.set(xlim=(.01,.5),xlabel='Decision threshold',ylabel='Net benefit',title='Decision-curve analysis: same-source CPSC-Extra')
ax.legend(frameon=False);fig.tight_layout();fig.savefig(P+'_decision_curve.png');plt.close(fig)

# Cohort AUC forest/line panel
coh=['all_MI_vs_same_source_controls','generic_or_anterior_pattern_vs_controls','old_MI_pattern_vs_controls']
cl={'all_MI_vs_same_source_controls':'All MI-code patterns','generic_or_anterior_pattern_vs_controls':'Generic/anterior pattern','old_MI_pattern_vs_controls':'Old-MI pattern'}
models=list(C);x=np.arange(len(models));fig,ax=plt.subplots(figsize=(7.2,4.8))
for j,c in enumerate(coh):
 q=perf[perf.cohort==c].set_index('model').loc[models]
 off=(j-1)*.12
 ax.errorbar(x+off,q.auc,yerr=[q.auc-q.auc_ci_low,q.auc_ci_high-q.auc],fmt='o-',capsize=3,lw=1.5,label=cl[c])
ax.set_xticks(x,[L[m].replace(' (reconstructed)','\n(reconstructed)').replace(' (exact)','\n(exact)') for m in models],rotation=0)
ax.set(ylabel='AUC (95% bootstrap CI)',ylim=(.68,.89),title='External discrimination by feature-set size and MI-code subgroup')
ax.legend(frameon=False,fontsize=8);fig.tight_layout();fig.savefig(P+'_auc_by_panel_and_subgroup.png');plt.close(fig)

# Transport shifts
s=pd.read_csv(P+'_feature_transport_audit.csv').head(20).sort_values('absolute_mean_shift_SD')
fig,ax=plt.subplots(figsize=(7.5,6.2));col=np.where(s.external_mean_frozen_z>=0,'#D55E00','#0072B2')
ax.barh(s.feature,s.external_mean_frozen_z,color=col);ax.axvline(0,color='black',lw=.8)
ax.set(xlabel='External mean in frozen PTB-XL training-SD units',title='Largest frozen-feature distribution shifts')
fig.tight_layout();fig.savefig(P+'_feature_transport_shift.png');plt.close(fig)
print('plots written')
