"""
eval_v3.py : Bir koşunun best.pth dosyasını seçim (select) veya test kümesinde vaka bazlı değerlendirir.
Çıktı: vaka bazlı CSV (Dice, HD95, hacimler). Güven aralıkları ve karşılaştırmalar için analyze_v3.py kullanılır.

Colab'da kullanım (GPU gerekir; train_v3.py ile aynı klasörde olmalı):
    # 1) Seçim kümesinde (TTA'nın faydalı olup olmadığına BURADA karar verilir):
    %run "/content/drive/MyDrive/Colab Notebooks/eval_v3.py" --run_dir "/content/drive/MyDrive/Colab Notebooks/runs_v3/R1_attention" --split select --tta none
    %run "/content/drive/MyDrive/Colab Notebooks/eval_v3.py" --run_dir "/content/drive/MyDrive/Colab Notebooks/runs_v3/R1_attention" --split select --tta flip
    # 2) Test kümesi: her koşu için YALNIZCA BİR KEZ, ayarlar kesinleştikten sonra:
    %run "/content/drive/MyDrive/Colab Notebooks/eval_v3.py" --run_dir ".../runs_v3/R1_attention" --split test --tta none

Test koruması: test değerlendirmesi bittiğinde run klasörüne TEST_EVAL_DONE.json yazılır; aynı koşu için
ikinci bir test değerlendirmesi --force verilmedikçe reddedilir (ayarları test sonucuna bakarak değiştirmemek için).

HD95 notu: monai'nin tanımıyla, 1 mm izotropik voksel. Tahmin veya GT'den yalnızca biri boşsa HD95 tanımsızdır;
HD95_* sütununda NaN, HD95pen_* sütununda --hd_penalty değeri (varsayılan 373.1287: literatürde BraTS için
kullanılan görüntü köşegeni değeri; kullanım biçimleri çalışmalar arasında değişir, makalede her ikisini de verin).
"""
import os
import sys
import json
import time
import argparse
import hashlib

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from monai.data import Dataset, DataLoader
from monai.inferers import sliding_window_inference
from monai.metrics import compute_hausdorff_distance

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_v3 as T  # noqa: E402

REGIONS = {'WT': lambda l: l > 0, 'TC': lambda l: (l == 1) | (l == 3), 'ET': lambda l: l == 3}


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--run_dir', required=True)
    p.add_argument('--split', choices=['select', 'test'], required=True)
    p.add_argument('--splits_dir', default=f'{T.DRIVE}/splits_v3')
    p.add_argument('--tta', choices=['none', 'flip'], default='none', help='flip: orijinal + 3 eksen çevirmesi, olasılık ortalaması')
    p.add_argument('--overlap', type=float, default=0.5)
    p.add_argument('--sw_batch', type=int, default=2)
    p.add_argument('--hd_penalty', type=float, default=373.1287)
    p.add_argument('--max_cases', type=int, default=None)
    p.add_argument('--out_csv', default=None)
    p.add_argument('--force', action='store_true')
    return p.parse_known_args(argv)[0]


@torch.no_grad()
def predict(model, x, patch, sw_batch, overlap, tta, device, use_amp):
    def one(inp):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = sliding_window_inference(inp, (patch,) * 3, sw_batch, model, overlap=overlap)
        return torch.softmax(out.float(), 1)
    probs = one(x)
    if tta == 'flip':
        for dim in (2, 3, 4):
            probs = probs + one(x.flip(dim)).flip(dim)
        probs = probs / 4.0
    return probs.argmax(1)[0].cpu()


def dice(p, g):
    s = int(p.sum()) + int(g.sum())
    return 1.0 if s == 0 else 2.0 * int((p & g).sum()) / s


def hd95(p, g, penalty):
    ps, gs = int(p.sum()), int(g.sum())
    if ps == 0 and gs == 0:
        return 0.0, 0.0
    if ps == 0 or gs == 0:
        return float('nan'), penalty
    v = compute_hausdorff_distance(p[None, None].float(), g[None, None].float(),
                                   include_background=True, percentile=95).item()
    return v, v


def main(argv=None):
    a = get_args(argv)
    best_path = os.path.join(a.run_dir, 'best.pth')
    assert os.path.exists(best_path), f'best.pth yok: {best_path}'
    marker = os.path.join(a.run_dir, 'TEST_EVAL_DONE.json')
    if a.split == 'test' and os.path.exists(marker) and not a.force:
        raise RuntimeError(f"Bu koşu test kümesinde zaten değerlendirilmiş:\n{open(marker).read()}\n"
                           "Ayarları test sonucuna bakarak değiştirmemek için ikinci değerlendirme reddedildi. "
                           "Gerçekten gerekiyorsa --force ekleyin ve makalede belirtin.")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = device.type == 'cuda'
    ck = torch.load(best_path, map_location='cpu', weights_only=False)
    cfg = ck['config']
    patch = cfg['patch']
    model = T.UNet3D(4, 4, cfg['features'], use_attention=(cfg['arch'] == 'attention')).to(device)
    model.load_state_dict(ck['model_state_dict'])
    model.eval()
    print(f"{os.path.basename(a.run_dir.rstrip('/'))} | {cfg['arch']} | en iyi epoch {ck['epoch']} | "
          f"split={a.split} tta={a.tta} overlap={a.overlap} | cihaz {device}")

    csv = os.path.join(a.splits_dir, f'{a.split}_split.csv')
    recs = T.load_records(csv, a.max_cases)
    loader = DataLoader(Dataset(recs, T.build_transform(patch, False)), batch_size=1, num_workers=0)

    rows, t0 = [], time.time()
    for rec, batch in zip(recs, tqdm(loader, total=len(recs), desc=f'{a.split} değerlendirme')):
        x = T.to_input(batch, device)
        gt = batch[T.LABEL_KEY][0, 0].long().cpu()
        pred = predict(model, x, patch, a.sw_batch, a.overlap, a.tta, device, use_amp)
        row = {'case_id': rec['case_id']}
        for r, fn in REGIONS.items():
            p, g = fn(pred), fn(gt)
            row[f'Dice_{r}'] = dice(p, g)
            row[f'HD95_{r}'], row[f'HD95pen_{r}'] = hd95(p, g, a.hd_penalty)
            row[f'gt_{r}_mL'] = int(g.sum()) / 1000.0
            row[f'pred_{r}_mL'] = int(p.sum()) / 1000.0
        rows.append(row)

    df = pd.DataFrame(rows)
    out_csv = a.out_csv or os.path.join(a.run_dir, f'eval_{a.split}_{a.tta}.csv')
    df.to_csv(out_csv, index=False)

    print(f'\n{len(df)} vaka, {(time.time() - t0) / 60:.1f} dk  ->  {out_csv}')
    for r in REGIONS:
        d, h, hp = df[f'Dice_{r}'], df[f'HD95_{r}'], df[f'HD95pen_{r}']
        print(f"  {r}: Dice {d.mean():.4f} ± {d.std():.4f} (medyan {d.median():.4f}, <0.5: {(d < 0.5).sum()}) | "
              f"HD95 {h.mean():.2f} mm (tanımsız {int(h.isna().sum())}) | cezalı HD95 {hp.mean():.2f} mm")
    mean3 = df[[f'Dice_{r}' for r in REGIONS]].mean(axis=1).mean()
    print(f'  Ortalama Dice (WT,TC,ET): {mean3:.4f}')

    if a.split == 'test':
        info = {'run_dir': a.run_dir, 'tta': a.tta, 'overlap': a.overlap, 'cases': len(df), 'forced': bool(a.force),
                'mean_dice': float(mean3), 'csv': out_csv, 'csv_md5': hashlib.md5(open(out_csv, 'rb').read()).hexdigest(),
                'time': time.strftime('%Y-%m-%d %H:%M:%S')}
        json.dump(info, open(marker, 'w'), indent=2)
        print('Test değerlendirmesi kaydedildi (TEST_EVAL_DONE.json). Bu koşu için tekrar yapılmayacak.')


if __name__ == '__main__':
    main()
