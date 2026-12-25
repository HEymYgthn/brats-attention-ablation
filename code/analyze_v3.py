"""
analyze_v3.py : eval_v3.py'nin ürettiği vaka bazlı CSV'lerden istatistik üretir (GPU gerekmez).
  - Her koşu/grup için ortalama Dice (bootstrap %95 güven aralığı), medyan [IQR], Dice<0.5 sayısı, HD95
  - Tohum grupları: koşular arası ortalama ± standart sapma
  - Eşli karşılaştırma: aynı vakalarda fark, bootstrap güven aralığı, Wilcoxon

Kullanım (Colab veya yerel):
    %run analyze_v3.py \
        --run R1=".../R1_attention/eval_test_none.csv" --run R2=".../R2_plain/eval_test_none.csv" \
        --group ATT=".../R1_attention/eval_test_none.csv,.../R1_attention_s43/eval_test_none.csv,.../R1_attention_s44/eval_test_none.csv" \
        --group PLAIN=".../R2_plain/eval_test_none.csv,.../R2_plain_s43/eval_test_none.csv,.../R2_plain_s44/eval_test_none.csv" \
        --compare ATT,PLAIN --out_dir ".../analysis"

Notlar:
  - Güven aralığı yalnızca VAKA örneklemesini kapsar (aynı eğitilmiş model, farklı hastalar).
    Eğitim rastgeleliği ancak birden çok tohumlu gruplarla görülür.
  - Grup = aynı vakalarda tohumların vaka bazlı ortalaması. Gruplar arası fark, tohum gürültüsüyle
    birlikte yorumlanmalı: grup farkı, tohumlar arası standart sapmadan belirgin büyük değilse "kanıt yok" deyin.
"""
import os
import sys
import argparse

import numpy as np
import pandas as pd

REG = ['WT', 'TC', 'ET']


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--run', action='append', default=[], help='AD=csv')
    p.add_argument('--group', action='append', default=[], help='AD=csv1,csv2,... (tohum grubu)')
    p.add_argument('--compare', action='append', default=[], help='A,B  (A - B farkı)')
    p.add_argument('--n_boot', type=int, default=10000)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--out_dir', default='.')
    return p.parse_known_args(argv)[0]


def load(path):
    return pd.read_csv(path).sort_values('case_id').reset_index(drop=True)


def numeric_cols(df):
    return [c for c in df.columns if c.startswith(('Dice_', 'HD95_', 'HD95pen_'))]


def add_mean(df):
    df = df.copy()
    df['Dice_mean'] = df[[f'Dice_{r}' for r in REG]].mean(axis=1)
    return df


def boot_mean_ci(x, B, rng):
    x = np.asarray(x, float)
    idx = rng.integers(0, len(x), (B, len(x)))
    return np.percentile(x[idx].mean(axis=1), [2.5, 97.5])


def describe(name, df, B, rng):
    rows = []
    for r in REG + ['mean']:
        d = df[f'Dice_{r}'].to_numpy()
        lo, hi = boot_mean_ci(d, B, rng)
        row = {'model': name, 'metric': f'Dice_{r}', 'mean': d.mean(), 'ci_lo': lo, 'ci_hi': hi,
               'median': np.median(d), 'q25': np.percentile(d, 25), 'q75': np.percentile(d, 75),
               'n_below_0.5': int((d < 0.5).sum()), 'n': len(d)}
        rows.append(row)
    for r in REG:
        for col, label in ((f'HD95_{r}', 'HD95 (tanımsızlar hariç)'), (f'HD95pen_{r}', 'HD95 (cezalı)')):
            if col in df:
                h = df[col].dropna().to_numpy()
                lo, hi = boot_mean_ci(h, B, rng)
                rows.append({'model': name, 'metric': f'{label} {r}', 'mean': h.mean(), 'ci_lo': lo, 'ci_hi': hi,
                             'median': np.median(h), 'q25': np.percentile(h, 25), 'q75': np.percentile(h, 75),
                             'n_below_0.5': np.nan, 'n': len(h)})
    return pd.DataFrame(rows)


def paired(a, b, B, rng):
    d = np.asarray(a, float) - np.asarray(b, float)
    idx = rng.integers(0, len(d), (B, len(d)))
    m = d[idx].mean(axis=1)
    lo, hi = np.percentile(m, [2.5, 97.5])
    try:
        from scipy.stats import wilcoxon
        pval = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except Exception:
        pval = float('nan')
    return d.mean(), lo, hi, float((m > 0).mean()), pval


def main(argv=None):
    a = get_args(argv)
    rng = np.random.default_rng(a.seed)
    os.makedirs(a.out_dir, exist_ok=True)
    ents, seed_rows = {}, []

    for item in a.run:
        name, path = item.split('=', 1)
        ents[name] = add_mean(load(path))
    for item in a.group:
        name, paths = item.split('=', 1)
        dfs = [load(p) for p in paths.split(',')]
        base = dfs[0]['case_id']
        for d in dfs[1:]:
            assert d['case_id'].equals(base), f'{name}: grup içindeki CSV\'lerde vaka listesi farklı'
        cols = numeric_cols(dfs[0])
        avg = dfs[0][['case_id']].copy()
        for c in cols:
            avg[c] = np.nanmean(np.stack([d[c].to_numpy(float) for d in dfs]), axis=0)
        ents[name] = add_mean(avg)
        per_run = np.array([add_mean(d)['Dice_mean'].mean() for d in dfs])
        per_run_reg = {r: np.array([d[f'Dice_{r}'].mean() for d in dfs]) for r in REG}
        seed_rows.append({'group': name, 'n_runs': len(dfs), 'mean_dice_per_run': np.round(per_run, 4).tolist(),
                          'mean': per_run.mean(), 'std_across_runs': per_run.std(ddof=1) if len(dfs) > 1 else np.nan,
                          **{f'{r}_mean': per_run_reg[r].mean() for r in REG},
                          **{f'{r}_std': (per_run_reg[r].std(ddof=1) if len(dfs) > 1 else np.nan) for r in REG}})

    # vaka listelerinin tüm varlıklarda aynı olduğunu doğrula
    names = list(ents)
    for n in names[1:]:
        assert ents[n]['case_id'].equals(ents[names[0]]['case_id']), f'{n}: vaka listesi {names[0]} ile aynı değil'

    pd.set_option('display.width', 220, 'display.max_columns', 20)
    tabs = [describe(n, ents[n], a.n_boot, rng) for n in names]
    summary = pd.concat(tabs, ignore_index=True)
    print('\n=== Koşu / grup özeti (güven aralığı: vaka örneklemesi, bootstrap %95) ===')
    show = summary.copy()
    show['mean [95% CI]'] = show.apply(lambda r: f"{r['mean']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}]" if 'Dice' in r['metric']
                                       else f"{r['mean']:.2f} [{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]", axis=1)
    show['median (IQR)'] = show.apply(lambda r: f"{r['median']:.4f} ({r['q25']:.4f}-{r['q75']:.4f})" if 'Dice' in r['metric']
                                      else f"{r['median']:.2f} ({r['q25']:.2f}-{r['q75']:.2f})", axis=1)
    print(show[['model', 'metric', 'mean [95% CI]', 'median (IQR)', 'n_below_0.5', 'n']].to_string(index=False))
    summary.to_csv(os.path.join(a.out_dir, 'analysis_summary.csv'), index=False)

    if seed_rows:
        sr = pd.DataFrame(seed_rows)
        print('\n=== Tohum grupları: koşular arası ortalama ± standart sapma (ortalama Dice) ===')
        for _, r in sr.iterrows():
            print(f"  {r['group']}: {r['mean']:.4f} ± {r['std_across_runs']:.4f}  (n={r['n_runs']} koşu: {r['mean_dice_per_run']})"
                  f"  | WT {r['WT_mean']:.4f}±{r['WT_std']:.4f}  TC {r['TC_mean']:.4f}±{r['TC_std']:.4f}  ET {r['ET_mean']:.4f}±{r['ET_std']:.4f}")
        sr.to_csv(os.path.join(a.out_dir, 'seed_summary.csv'), index=False)

    comp_rows = []
    for pair in a.compare:
        A, Bn = [s.strip() for s in pair.split(',')]
        for r in REG + ['mean']:
            m, lo, hi, pgt, pw = paired(ents[A][f'Dice_{r}'], ents[Bn][f'Dice_{r}'], a.n_boot, rng)
            comp_rows.append({'A': A, 'B': Bn, 'metric': f'Dice_{r}', 'diff_A_minus_B': m, 'ci_lo': lo, 'ci_hi': hi,
                              'P(diff>0)': pgt, 'wilcoxon_p': pw})
    if comp_rows:
        comp = pd.DataFrame(comp_rows)
        print('\n=== Eşli karşılaştırma (A - B, aynı vakalarda; CI vaka örneklemesi) ===')
        for _, r in comp.iterrows():
            sig = 'CI sıfırı içermiyor' if (r['ci_lo'] > 0 or r['ci_hi'] < 0) else 'CI sıfırı içeriyor'
            print(f"  {r['A']} - {r['B']} | {r['metric']:9s} fark {r['diff_A_minus_B']:+.4f} [{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}] "
                  f"| P(fark>0) {r['P(diff>0)']:.3f} | Wilcoxon p {r['wilcoxon_p']:.3f} | {sig}")
        comp.to_csv(os.path.join(a.out_dir, 'paired_comparison.csv'), index=False)
        print('\nYorum notu: gruplar arası fark, tohumlar arası standart sapmayla birlikte okunmalıdır.')


if __name__ == '__main__':
    main()
