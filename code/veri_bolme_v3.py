# ============= VERİ BÖLME v3: eğitim 1000 / seçim 125 / test 126 =============
# 1) Pilot koşudaki 80/20 ayrımını aynen yeniden üretir (random_state=42) ve
#    eval_val_cases.csv'deki 251 vakayla birebir aynı olduğunu doğrular.
# 2) Bu 251 vakayı, GT WT hacmi çeyreklerine göre tabakalı olarak 125 (seçim) + 126 (test) böler.
#    Tabakalama yalnızca GT özelliğine dayanır, model çıktısına değil.
# 3) train_split.csv, select_split.csv, test_split.csv dosyalarını Drive'a yazar.
# Test kümesi yalnızca son raporlamada kullanılacak; eğitim/seçim sırasında yüklenmez.
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

TRAIN_LIST = os.environ.get('TRAIN_LIST', '/content/train_data_list.csv')
EVAL_CSV = os.environ.get('EVAL_CSV', '/content/drive/MyDrive/Colab Notebooks/checkpoints_v2/eval_val_cases_with_volumes.csv')
OUT = os.environ.get('SPLIT_OUT', '/content/drive/MyDrive/Colab Notebooks/splits_v3')
os.makedirs(OUT, exist_ok=True)


def case_name(row):
    for k in ('patient_id', 'id', 'subject', 'case'):
        if k in row.index and pd.notna(row[k]):
            return row[k]
    return os.path.basename(os.path.dirname(row['flair']))


df = pd.read_csv(TRAIN_LIST)
orig_cols = list(df.columns)
df['case_id'] = df.apply(case_name, axis=1)
assert df.case_id.is_unique, 'case_id tekil değil; vaka adı çıkarımı bu CSV için çalışmıyor'
print(f'Toplam etiketli vaka: {len(df)}')

# ---------- 1) Pilot ayrımını yeniden üret ----------
train_df, val_df = train_test_split(df, test_size=0.2, random_state=42, shuffle=True)
ev = pd.read_csv(EVAL_CSV)
same = set(val_df.case_id) == set(ev['case'])
print(f'Pilot validasyon kümesi (251) yeniden üretildi mi: {same}  (train {len(train_df)}, val {len(val_df)})')
assert same, ("Yeniden üretilen validasyon kümesi eval_val_cases.csv ile aynı değil. "
              "train_data_list.csv'nin satır sırası değişmiş olabilir; devam etmeyin, çıktıyı bana gönderin.")

# ---------- 2) 251 -> 125 seçim + 126 test (GT WT hacmine göre tabakalı) ----------
m = val_df.merge(ev[['case', 'vol_WT_mL', 'vol_TC_mL', 'vol_ET_mL']], left_on='case_id', right_on='case', how='left')
assert m.vol_WT_mL.notna().all(), 'Bazı vakaların hacmi eksik'
strat = pd.qcut(m.vol_WT_mL, 4, labels=False)
sel, tst = train_test_split(m, test_size=126, random_state=2026, shuffle=True, stratify=strat)

# ---------- Kontroller ----------
S = {'train': train_df.case_id, 'select': sel.case_id, 'test': tst.case_id}
assert not (set(S['train']) & set(S['select'])) and not (set(S['train']) & set(S['test'])) \
    and not (set(S['select']) & set(S['test'])), 'Kümeler çakışıyor!'
assert len(S['train']) + len(S['select']) + len(S['test']) == len(df)
print('\nKüme boyutları:', {k: len(v) for k, v in S.items()})
print('\nSeçim / test kümelerinin GT özellikleri (denge kontrolü):')
for name, part in [('select', sel), ('test', tst)]:
    print(f"  {name:6s} n={len(part):3d} | medyan WT {part.vol_WT_mL.median():6.1f} mL | medyan TC {part.vol_TC_mL.median():5.1f} mL"
          f" | ET yok: {(part.vol_ET_mL == 0).sum()} | ET<1 mL: {((part.vol_ET_mL > 0) & (part.vol_ET_mL < 1)).sum()}")

# ---------- 3) Kaydet (orijinal sütunlar + case_id) ----------
cols = orig_cols + ['case_id']
train_df[cols].to_csv(f'{OUT}/train_split.csv', index=False)
sel[cols].to_csv(f'{OUT}/select_split.csv', index=False)
tst[cols].to_csv(f'{OUT}/test_split.csv', index=False)
print(f'\nKaydedildi: {OUT}/train_split.csv, select_split.csv, test_split.csv')
