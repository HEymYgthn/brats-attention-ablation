"""
sekil4_hucresi.py : Makale Şekil 4 - kalıcı TC başarısızlıklarının kesit görüntüleri.
Her vaka için: T1ce | Gerçek etiket (GT) | Standart U-Net tahmini | Attention U-Net tahmini (seed 42 koşuları).

Bu betik YENİ BİR TEST DEĞERLENDİRMESİ DEĞİLDİR: model seçimi, ayar veya sonuç üretmez; yalnızca zaten
raporlanmış koşuların (R1_attention, R2_plain) aynı best.pth + aynı ayarlarla (örtüşme 0.5, TTA yok) tahminlerini
çizer. TEST_EVAL_DONE.json dosyasına dokunmaz. Kesit seçimi kural ile yapılır (GT'de en çok TC içeren aksiyel
kesit), görüntüye bakarak seçilmez.

Colab'da kullanım (GPU seçili, Drive bağlı, train_v3.py ve eval_v3.py aynı klasörde):
    %run "/content/drive/MyDrive/Colab Notebooks/sekil4_hucresi.py"
Çıktı: Drive > Colab Notebooks > fig4_failure_cases.png (300 dpi)
"""
import os
import sys

import numpy as np
import torch
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else '/content/drive/MyDrive/Colab Notebooks'
sys.path.insert(0, HERE)

# ----------------------------------------------------------------------------- ayarlar
CASES = ['BraTS2021_01505', 'BraTS2021_01535', 'BraTS2021_01531']   # 01505: ET küçük, 01535: ET yok, 01531: WT=TC (şüpheli etiket)
RUN_NAMES = {'Standard U-Net': 'R2_plain', 'Attention U-Net': 'R1_attention'}   # her ikisi de seed 42
OUT_PNG = 'fig4_failure_cases.png'
MARGIN = 25   # kırpma payı (voksel)
COLORS = ['#2E6F95', '#E0B040', '#C8553D']   # 1: nekroz/çekirdek, 2: ödem, 3: ET (renk körlüğüne uygun)


def tc(l):
    return (l == 1) | (l == 3)


def dice(p, g):
    s = int(p.sum()) + int(g.sum())
    return 1.0 if s == 0 else 2.0 * int((p & g).sum()) / s


def choose_slice(gt):
    """Kural: GT'de en çok TC vokseli içeren aksiyel kesit (RAS'ta son eksen)."""
    return int(np.argmax(tc(gt).sum(axis=(0, 1))))


def crop_box(masks2d, shape, margin):
    union = np.zeros(shape, bool)
    for m in masks2d:
        union |= (m > 0)
    xs, ys = np.where(union)
    x0, x1 = max(xs.min() - margin, 0), min(xs.max() + margin + 1, shape[0])
    y0, y1 = max(ys.min() - margin, 0), min(ys.max() + margin + 1, shape[1])
    return x0, x1, y0, y1


def plot_grid(rows, col_names, out_png):
    """rows: [{'case', 'img', 'gt', 'preds': {isim: 2B}, 'tc_dice': {isim: float}, 'z'}]; hepsi aynı kırpmada."""
    cmap = ListedColormap(['none'] + COLORS)
    n_c = 2 + len(col_names)
    fig, axes = plt.subplots(len(rows), n_c, figsize=(2.3 * n_c, 2.3 * len(rows) + 0.6))
    axes = np.atleast_2d(axes)
    for i, r in enumerate(rows):
        lo, hi = np.percentile(r['img'], [1, 99])
        panels = [('T1ce', None), ('Ground truth', r['gt'])] + [(n, r['preds'][n]) for n in col_names]
        for j, (name, lab) in enumerate(panels):
            ax = axes[i, j]
            ax.imshow(r['img'].T, cmap='gray', vmin=lo, vmax=hi, origin='lower')
            if lab is not None:
                ax.imshow(np.ma.masked_equal(lab, 0).T, cmap=cmap, vmin=0, vmax=3, alpha=0.55,
                          interpolation='nearest', origin='lower')
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0:
                ax.set_title(name, fontsize=10)
            if j >= 2:
                ax.text(0.5, -0.04, f"TC Dice {r['tc_dice'][name]:.2f}", transform=ax.transAxes,
                        ha='center', va='top', fontsize=8)
        axes[i, 0].set_ylabel(r['case'].replace('BraTS2021_', 'Case '), fontsize=10)
    handles = [Patch(color=COLORS[0], label='necrotic/non-enhancing core (1)'),
               Patch(color=COLORS[1], label='edema (2)'), Patch(color=COLORS[2], label='enhancing tumor (3)')]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out_png, dpi=300, bbox_inches='tight')
    return fig


def main():
    import train_v3 as T
    import eval_v3 as E
    from monai.data import Dataset, DataLoader

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = device.type == 'cuda'
    print('cihaz:', device)

    recs_all = T.load_records(f'{T.DRIVE}/splits_v3/test_split.csv')
    recs = [r for r in recs_all if r['case_id'] in CASES]
    recs.sort(key=lambda r: CASES.index(r['case_id']))
    assert len(recs) == len(CASES), 'Bazı vakalar test_split.csv içinde bulunamadı.'

    base, preds = {}, {n: {} for n in RUN_NAMES}
    for name, run in RUN_NAMES.items():
        run_dir = f'{T.DRIVE}/runs_v3/{run}'
        ck = torch.load(os.path.join(run_dir, 'best.pth'), map_location='cpu', weights_only=False)
        cfg = ck['config']
        model = T.UNet3D(4, 4, cfg['features'], use_attention=(cfg['arch'] == 'attention')).to(device)
        model.load_state_dict(ck['model_state_dict'])
        model.eval()
        print(f"{name}: {run} | {cfg['arch']} | en iyi epoch {ck['epoch']}")
        loader = DataLoader(Dataset(recs, T.build_transform(cfg['patch'], False)), batch_size=1, num_workers=0)
        for rec, batch in zip(recs, loader):
            x = T.to_input(batch, device)
            pred = E.predict(model, x, cfg['patch'], 2, 0.5, 'none', device, use_amp).numpy().astype(np.uint8)
            cid = rec['case_id']
            preds[name][cid] = pred
            if cid not in base:
                base[cid] = {'gt': batch[T.LABEL_KEY][0, 0].long().numpy().astype(np.uint8),
                             'img': batch['t1ce'][0, 0].float().numpy()}
        del model
        torch.cuda.empty_cache()

    rows = []
    for cid in CASES:
        gt, img = base[cid]['gt'], base[cid]['img']
        z = choose_slice(gt)
        sl = {'gt': gt[:, :, z], **{n: preds[n][cid][:, :, z] for n in RUN_NAMES}}
        x0, x1, y0, y1 = crop_box(list(sl.values()), gt.shape[:2], MARGIN)
        c = lambda a: a[x0:x1, y0:y1]
        rows.append({'case': cid, 'z': z, 'img': c(img[:, :, z]), 'gt': c(sl['gt']),
                     'preds': {n: c(sl[n]) for n in RUN_NAMES},
                     'tc_dice': {n: dice(tc(preds[n][cid]), tc(gt)) for n in RUN_NAMES}})   # tüm hacim üzerinden
        print(cid, 'kesit z =', z, '| TC Dice (hacim):', {n: round(v, 3) for n, v in rows[-1]['tc_dice'].items()})

    out = os.path.join(HERE, OUT_PNG)
    fig = plot_grid(rows, list(RUN_NAMES), out)
    print('Kaydedildi:', out)
    plt.show()
    return fig


if __name__ == '__main__' or 'get_ipython' in globals():
    if os.environ.get('SEKIL4_SKIP_MAIN') != '1':
        main()
