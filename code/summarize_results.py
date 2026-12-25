"""results/ altındaki vaka bazlı test CSV'lerinden makaledeki Tablo 1 ve seed düzeyi Welch testini yeniden üretir."""
import os, numpy as np, pandas as pd
from scipy import stats
M = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'test_predictions_metrics')
R = ['WT', 'TC', 'ET']
def per_seed(arch):
    rows = []
    for s in (42, 43, 44):
        d = pd.read_csv(os.path.join(M, f'{arch}_seed{s}_test.csv'))
        rows.append([d[f'Dice_{r}'].mean() for r in R] + [(d.Dice_TC < .5).sum(), (d.Dice_ET < .5).sum()])
    return np.array(rows)
a, p = per_seed('attention'), per_seed('standard')
for name, x in (('attention', a), ('standard ', p)):
    m = x[:, :3].mean(1)
    print(name, 'WT/TC/ET', np.round(x[:, :3].mean(0), 3), '| region-mean', round(m.mean(), 4), '+-', round(m.std(ddof=1), 4),
          '| TC<0.5 per run', x[:, 3].astype(int), '| ET<0.5 per run', x[:, 4].astype(int))
for i, r in enumerate(R + ['mean']):
    xa = a[:, :3].mean(1) if r == 'mean' else a[:, i]; xp = p[:, :3].mean(1) if r == 'mean' else p[:, i]
    t = stats.ttest_ind(xp, xa, equal_var=False)
    print(f'{r:5s} diff (standard - attention) {xp.mean() - xa.mean():+.4f}  Welch p = {t.pvalue:.3f}')
