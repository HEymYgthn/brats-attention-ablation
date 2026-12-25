"""Şekil 1-3 (eğitim eğrileri, Dice dağılımı, ET hacmi - TC Dice). Şekil 4 için make_fig4_colab.py (Colab, GPU)."""
import pandas as pd, numpy as np, glob, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')
M=os.path.join(ROOT,'results','test_predictions_metrics')
H=os.path.join(ROOT,'results','training_history')
OUT=os.path.join(ROOT,'figures')
def load(name): return pd.read_csv(os.path.join(M,name))
EV={'att42':'attention_seed42_test.csv','att43':'attention_seed43_test.csv','att44':'attention_seed44_test.csv',
    'pl42':'standard_seed42_test.csv','pl43':'standard_seed43_test.csv','pl44':'standard_seed44_test.csv'}
HI={'att42':'attention_seed42.csv','att43':'attention_seed43.csv','att44':'attention_seed44.csv',
    'pl42':'standard_seed42.csv','pl43':'standard_seed43.csv','pl44':'standard_seed44.csv'}
ev={k:load(v).set_index('case_id') for k,v in EV.items()}
att=[k for k in ev if k.startswith('att')]; pl=[k for k in ev if k.startswith('pl')]
C_ATT,C_PL='#C8553D','#2E6F95'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
R=['WT','TC','ET']
def casemean(keys,col): return pd.concat([ev[k][col] for k in keys],axis=1).mean(axis=1)

# Fig 1
fig,ax=plt.subplots(1,3,figsize=(9,3.6),sharey=True)
rng=np.random.default_rng(0)
for i,r in enumerate(R):
    data=[casemean(att,f'Dice_{r}'),casemean(pl,f'Dice_{r}')]
    bp=ax[i].boxplot(data,widths=.5,showfliers=False,patch_artist=True,medianprops=dict(color='k'))
    for b,c in zip(bp['boxes'],[C_ATT,C_PL]): b.set_facecolor(c); b.set_alpha(.35)
    for j,(d,c) in enumerate(zip(data,[C_ATT,C_PL])):
        ax[i].scatter(rng.normal(j+1,.06,len(d)),d,s=7,color=c,alpha=.7,lw=0)
    ax[i].set_xticks([1,2]); ax[i].set_xticklabels(['Attention','Standard']); ax[i].set_title(r)
ax[0].set_ylabel('Dice (mean of seeds, per case)'); ax[0].set_ylim(-.02,1.02)
fig.suptitle('Per-case Dice on the 126 test cases',y=1.02); fig.tight_layout(); fig.savefig(os.path.join(OUT,'fig2_dice_distribution.png'),dpi=300,bbox_inches='tight')

# persistent failures
allk=list(ev); tc=pd.concat([ev[k]['Dice_TC']<.5 for k in allk],axis=1); nf=tc.sum(axis=1)
thr=int(np.ceil(len(allk)*5/6)); pers=nf[nf>=thr].index.tolist()
print('runs',len(allk),'threshold',thr,'persistent',sorted(pers))
# Fig 2
d=pd.DataFrame({'et':ev[allk[0]]['gt_ET_mL'],'tc':pd.concat([ev[k]['Dice_TC'] for k in allk],axis=1).mean(axis=1)})
fig,ax=plt.subplots(figsize=(6,4))
x=d.et.clip(lower=0.1)
ok=~d.index.isin(pers)
ax.scatter(x[ok],d.tc[ok],s=14,color='#6B7A8F',alpha=.7,lw=0,label='other cases')
ax.scatter(x[~ok],d.tc[~ok],s=34,color=C_ATT,label=f'persistent TC failures (n={len(pers)})',zorder=3)
ax.set_xscale('log'); ax.set_xlabel('Ground-truth ET volume (mL, log scale; 0 plotted at 0.1)'); ax.set_ylabel('TC Dice (mean over runs)')
ax.axvline(3,ls='--',color='k',lw=.8); ax.text(3.2,.62,'3 mL',fontsize=8)
ax.axhline(.5,ls=':',color='gray',lw=.8); ax.legend(frameon=False,loc='lower right')
ax.set_xticks([.1,1,10,100]); ax.set_xticklabels(['0','1','10','100'])
fig.tight_layout(); fig.savefig(os.path.join(OUT,'fig3_et_volume_vs_tc_dice.png'),dpi=300)
print(d.loc[pers].round(3))
print('ET volumes persistent:',d.loc[pers,'et'].round(2).tolist())

# Fig 3
fig,ax=plt.subplots(figsize=(6.5,3.8))
for k in HI:
    h=pd.read_csv(os.path.join(H,HI[k])).dropna(subset=['val_mean'])
    c=C_ATT if k.startswith('att') else C_PL
    ax.plot(h.epoch,h.val_mean,color=c,alpha=.85,lw=1.3,ls={'42':'-','43':'--','44':':'}[k[-2:]])
ax.plot([],[],color=C_ATT,label='Attention U-Net'); ax.plot([],[],color=C_PL,label='Standard U-Net')
ax.set_xlabel('Epoch'); ax.set_ylabel('Model-selection Dice (mean of WT/TC/ET)'); ax.set_ylim(.7,.88); ax.legend(frameon=False,loc='lower right')
ax.text(.02,.97,'line style = seed (solid 42, dashed 43, dotted 44)',transform=ax.transAxes,fontsize=8,va='top')
fig.tight_layout(); fig.savefig(os.path.join(OUT,'fig1_training_curves.png'),dpi=300)
