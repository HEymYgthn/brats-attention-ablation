"""
train_v3.py : BraTS 2021 3B (Attention) U-Net eğitimi, temiz protokol (eğitim / seçim; test ASLA yüklenmez)

Colab'da kullanım:
    from google.colab import drive; drive.mount('/content/drive')
    !pip -q install monai nibabel
    # önce 5 dakikalık deneme (küçük model, birkaç vaka):
    %run "/content/drive/MyDrive/Colab Notebooks/train_v3.py" --run deneme --arch attention --smoke
    # gerçek koşular:
    %run "/content/drive/MyDrive/Colab Notebooks/train_v3.py" --run R1_attention --arch attention
    %run "/content/drive/MyDrive/Colab Notebooks/train_v3.py" --run R2_plain --arch plain

Oturum kopunca AYNI komutu tekrar çalıştırın: last.pth'dan otomatik devam eder.
Sıfırdan başlamak için --fresh ekleyin (aynı ada ait eski çıktıları siler).

Pilot tariften farklar (makalede belirtilecek):
  - Spacingd yok (BraTS 2021 zaten 1 mm izotropik; başlangıçta başlıktan doğrulanır)
  - Deterministik ön işleme diske float16 olarak önbelleğe alınır (PersistentDataset)
  - Validasyon her --val_every epoch'ta, autocast ile, overlap 0.25 ile yapılır; seçim kümesi 125 vaka
  - Scheduler: varsayılan ReduceLROnPlateau(patience=3 validasyon); --sched cosine ile kosinüs azaltma. LR her epoch loglanır
  - Early stopping sayacı epoch değil validasyon sayısıyla (--patience)
"""
import os
import sys
import json
import time
import random
import shutil
import hashlib
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import nibabel as nib
from tqdm.auto import tqdm
import monai
from monai.data import DataLoader, Dataset, PersistentDataset
from torch.utils.data import ConcatDataset
from monai.inferers import sliding_window_inference
from monai.transforms import (Compose, LoadImaged, EnsureChannelFirstd, Orientationd, CropForegroundd,
                              NormalizeIntensityd, Lambdad, EnsureTyped, SpatialPadd, RandSpatialCropd,
                              RandFlipd, RandRotate90d, RandScaleIntensityd)

IMAGE_KEYS = ['flair', 't1', 't2', 't1ce']
LABEL_KEY = 'seg'
DRIVE = '/content/drive/MyDrive/Colab Notebooks'


# ----------------------------------------------------------------------------- argümanlar
def get_args(argv=None):
    def make(defaults=None):
        p = argparse.ArgumentParser()
        p.add_argument('--run', required=True, help='koşu adı, ör. R1_attention')
        p.add_argument('--arch', choices=['attention', 'plain'], required=True)
        p.add_argument('--splits_dir', default=f'{DRIVE}/splits_v3')
        p.add_argument('--out_root', default=f'{DRIVE}/runs_v3')
        p.add_argument('--cache_dir', default='/content/cache_v3')
        p.add_argument('--cache_gb', type=float, default=None, help='önbellek için en fazla GB (varsayılan: boş diskin %%85\'i)')
        p.add_argument('--max_epochs', type=int, default=60)
        p.add_argument('--val_every', type=int, default=2)
        p.add_argument('--patience', type=int, default=7, help='validasyon sayısı cinsinden')
        p.add_argument('--lr', type=float, default=1e-4)
        p.add_argument('--sched', choices=['plateau', 'cosine'], default='plateau',
                       help="plateau: pilot/R1 tarifi (varsayılan). cosine: epoch başına kosinüs LR azaltma (max_epochs boyunca)")
        p.add_argument('--wd', type=float, default=1e-5)
        p.add_argument('--accum', type=int, default=8)
        p.add_argument('--patch', type=int, default=128)
        p.add_argument('--features', type=int, default=32)
        p.add_argument('--sw_batch', type=int, default=2)
        p.add_argument('--sw_overlap', type=float, default=0.25)
        p.add_argument('--num_workers', type=int, default=2)
        p.add_argument('--seed', type=int, default=42)
        p.add_argument('--max_train', type=int, default=None)
        p.add_argument('--max_val', type=int, default=None)
        p.add_argument('--fresh', action='store_true')
        p.add_argument('--smoke', action='store_true')
        if defaults:
            p.set_defaults(**defaults)
        return p
    a, _ = make().parse_known_args(argv)
    if a.smoke:
        a, _ = make(dict(patch=32, features=8, max_epochs=3, val_every=1, accum=2, num_workers=0,
                         max_train=6, max_val=3, patience=2)).parse_known_args(argv)
    return a


# ----------------------------------------------------------------------------- model
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, padding=1)
        self.bn1 = nn.BatchNorm3d(out_ch)
        self.conv2 = nn.Conv3d(out_ch, out_ch, 3, padding=1)
        self.bn2 = nn.BatchNorm3d(out_ch)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn2(self.conv2(self.relu(self.bn1(self.conv1(x))))))


class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()
        self.W_g = nn.Sequential(nn.Conv3d(F_g, F_int, 1), nn.BatchNorm3d(F_int))
        self.W_x = nn.Sequential(nn.Conv3d(F_l, F_int, 1), nn.BatchNorm3d(F_int))
        self.psi = nn.Sequential(nn.Conv3d(F_int, 1, 1), nn.BatchNorm3d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        return x * self.psi(self.relu(self.W_g(g) + self.W_x(x)))


class UNet3D(nn.Module):
    """use_attention=True: Attention U-Net (pilot ile aynı). False: aynı ağ, skip bağlantılarında kapı yok."""

    def __init__(self, in_channels=4, out_channels=4, init_features=32, use_attention=True):
        super().__init__()
        f = init_features
        self.encoder1 = ConvBlock(in_channels, f)
        self.encoder2 = ConvBlock(f, f * 2)
        self.encoder3 = ConvBlock(f * 2, f * 4)
        self.encoder4 = ConvBlock(f * 4, f * 8)
        self.pool = nn.MaxPool3d(2, 2)
        self.bottleneck = ConvBlock(f * 8, f * 16)
        self.upconv4 = nn.ConvTranspose3d(f * 16, f * 8, 2, stride=2)
        self.upconv3 = nn.ConvTranspose3d(f * 8, f * 4, 2, stride=2)
        self.upconv2 = nn.ConvTranspose3d(f * 4, f * 2, 2, stride=2)
        self.upconv1 = nn.ConvTranspose3d(f * 2, f, 2, stride=2)
        self.decoder4 = ConvBlock(f * 16, f * 8)
        self.decoder3 = ConvBlock(f * 8, f * 4)
        self.decoder2 = ConvBlock(f * 4, f * 2)
        self.decoder1 = ConvBlock(f * 2, f)
        if use_attention:
            self.att4 = AttentionGate(f * 8, f * 8, f * 4)
            self.att3 = AttentionGate(f * 4, f * 4, f * 2)
            self.att2 = AttentionGate(f * 2, f * 2, f)
            self.att1 = AttentionGate(f, f, max(f // 2, 1))
        else:
            self.att4 = self.att3 = self.att2 = self.att1 = None
        self.out_conv = nn.Conv3d(f, out_channels, 1)

    @staticmethod
    def _match(dec, enc):
        if dec.shape[2:] != enc.shape[2:]:
            dd, dh, dw = (enc.shape[2] - dec.shape[2], enc.shape[3] - dec.shape[3], enc.shape[4] - dec.shape[4])
            dec = F.pad(dec, [dw // 2, dw - dw // 2, dh // 2, dh - dh // 2, dd // 2, dd - dd // 2])
        return dec

    @staticmethod
    def _skip(att, g, x):
        return x if att is None else att(g, x)

    def forward(self, x):
        e1 = self.encoder1(x)
        e2 = self.encoder2(self.pool(e1))
        e3 = self.encoder3(self.pool(e2))
        e4 = self.encoder4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self._match(self.upconv4(b), e4)
        d4 = self.decoder4(torch.cat([self._skip(self.att4, d4, e4), d4], 1))
        d3 = self._match(self.upconv3(d4), e3)
        d3 = self.decoder3(torch.cat([self._skip(self.att3, d3, e3), d3], 1))
        d2 = self._match(self.upconv2(d3), e2)
        d2 = self.decoder2(torch.cat([self._skip(self.att2, d2, e2), d2], 1))
        d1 = self._match(self.upconv1(d2), e1)
        d1 = self.decoder1(torch.cat([self._skip(self.att1, d1, e1), d1], 1))
        return self.out_conv(d1)


# ----------------------------------------------------------------------------- kayıp ve metrik
class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-5):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        pred = torch.softmax(pred, dim=1)
        oh = F.one_hot(target.long(), pred.shape[1]).permute(0, 4, 1, 2, 3).float()
        scores = []
        for i in range(1, pred.shape[1]):
            inter = (pred[:, i] * oh[:, i]).sum()
            union = pred[:, i].sum() + oh[:, i].sum()
            scores.append((2 * inter + self.smooth) / (union + self.smooth))
        return 1.0 - torch.stack(scores).mean()


class CombinedLoss(nn.Module):
    def __init__(self, dice_weight=0.5, ce_weight=0.5, class_weights=None):
        super().__init__()
        self.dw, self.cw = dice_weight, ce_weight
        self.dice = DiceLoss()
        self.ce = nn.CrossEntropyLoss(weight=class_weights)

    def forward(self, pred, target):
        d = self.dice(pred, target)
        c = self.ce(pred, target.long())
        return self.dw * d + self.cw * c, d, c


def region_dice(pred, gt):
    """pred, gt: tamsayı etiket tensörleri (0,1,2,3; 3 = ET). İki boş maske -> 1.0 (eval ile aynı kural)."""
    regions = {'WT': lambda l: l > 0, 'TC': lambda l: (l == 1) | (l == 3), 'ET': lambda l: l == 3}
    out = {}
    for name, fn in regions.items():
        p, g = fn(pred), fn(gt)
        s = p.sum().item() + g.sum().item()
        out[name] = 1.0 if s == 0 else 2.0 * (p & g).sum().item() / s
    return out


# ----------------------------------------------------------------------------- veri
def remap_labels(x):
    """BraTS etiketi 4 (ET) -> 3. Modül düzeyinde tanımlı (PersistentDataset hash'i için)."""
    return torch.where(x == 4, torch.full_like(x, 3), x)


def build_transform(patch, train):
    keys = IMAGE_KEYS + [LABEL_KEY]
    det = [LoadImaged(keys=keys), EnsureChannelFirstd(keys=keys), Orientationd(keys=keys, axcodes='RAS'),
           CropForegroundd(keys=keys, source_key='t1ce', margin=10),
           NormalizeIntensityd(keys=IMAGE_KEYS, nonzero=True, channel_wise=True),
           Lambdad(keys=[LABEL_KEY], func=remap_labels)]
    if train:
        det.append(SpatialPadd(keys=keys, spatial_size=(patch,) * 3))
    det += [EnsureTyped(keys=IMAGE_KEYS, dtype=torch.float16, track_meta=False),
            EnsureTyped(keys=[LABEL_KEY], dtype=torch.uint8, track_meta=False)]
    rnd = []
    if train:
        rnd = [RandSpatialCropd(keys=keys, roi_size=(patch,) * 3, random_size=False),
               EnsureTyped(keys=IMAGE_KEYS, dtype=torch.float32),
               RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
               RandFlipd(keys=keys, prob=0.5, spatial_axis=1),
               RandRotate90d(keys=keys, prob=0.5, max_k=3),
               RandScaleIntensityd(keys=IMAGE_KEYS, factors=0.1, prob=0.5)]
    return Compose(det + rnd)


def load_records(csv, limit=None):
    df = pd.read_csv(csv)
    if limit:
        df = df.iloc[:limit]
    cols = IMAGE_KEYS + [LABEL_KEY, 'case_id']
    recs = df[cols].to_dict('records')
    missing = [r['case_id'] for r in recs for k in IMAGE_KEYS + [LABEL_KEY] if not os.path.exists(r[k])]
    assert not missing, f'Dosya bulunamadı (ilk 5 vaka): {sorted(set(missing))[:5]}. Drive bağlı ve veri açılmış mı?'
    return recs


def check_spacing(recs, n=5):
    for r in recs[:n]:
        z = nib.load(r['t1ce']).header.get_zooms()[:3]
        assert np.allclose(z, 1.0, atol=1e-3), (f"{r['case_id']} voksel boyutu {z}: 1 mm değil. "
                                                f"Bu betikte Spacingd yok; eklemek gerekir.")


def dir_size(path):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(path) for f in fs)


def probe_case_bytes(ds, k=3):
    k = min(k, len(ds))
    for i in range(k):
        _ = ds[i]
    return dir_size(ds.cache_dir) / max(k, 1)


def precache(ds, nw, name):
    for _ in tqdm(DataLoader(ds, batch_size=1, num_workers=nw), total=len(ds), desc=f'önbellek [{name}]'):
        pass


def build_datasets(train_recs, sel_recs, patch, cache_root, cache_gb, nw):
    """Seçim kümesi tamamen, eğitim kümesi diske sığdığı kadar önbelleğe alınır; kalanı her epoch işlenir."""
    t_tf, v_tf = build_transform(patch, True), build_transform(patch, False)
    sel_ds = PersistentDataset(sel_recs, v_tf, cache_dir=f'{cache_root}/select')
    probe_train = PersistentDataset(train_recs, t_tf, cache_dir=f'{cache_root}/train')
    per_tr, per_sel = probe_case_bytes(probe_train), probe_case_bytes(sel_ds)
    free = shutil.disk_usage(cache_root).free
    allowed = 0.85 * free + dir_size(cache_root)
    if cache_gb is not None:
        allowed = min(allowed, cache_gb * 1e9)
    need_sel = per_sel * len(sel_recs)
    k_fit = int(max(0, (allowed - need_sel) // per_tr)) if per_tr > 0 else len(train_recs)
    k = min(len(train_recs), k_fit)
    print(f'Vaka başına önbellek: eğitim {per_tr / 1e6:.0f} MB, seçim {per_sel / 1e6:.0f} MB | '
          f'boş disk {free / 1e9:.1f} GB | izin verilen {allowed / 1e9:.1f} GB')
    print(f'Önbellek: seçim {len(sel_recs)}/{len(sel_recs)}, eğitim {k}/{len(train_recs)} vaka '
          f'(tahmini toplam {(need_sel + k * per_tr) / 1e9:.1f} GB)')
    if k < len(train_recs):
        print(f'UYARI: {len(train_recs) - k} eğitim vakası önbelleğe sığmıyor, her epoch diskten işlenecek; '
              f'epoch süresi uzar. Yer açmak için /content altındaki gereksiz dosyaları silin veya --cache_gb / --cache_dir ile değiştirin.')
    parts = []
    if k > 0:
        cached = PersistentDataset(train_recs[:k], t_tf, cache_dir=f'{cache_root}/train')
        precache(cached, nw, 'eğitim')
        parts.append(cached)
    if k < len(train_recs):
        parts.append(Dataset(train_recs[k:], t_tf))
    precache(sel_ds, nw, 'seçim')
    train_ds = parts[0] if len(parts) == 1 else ConcatDataset(parts)
    return train_ds, sel_ds


def set_ds_seed(ds, seed):
    for part in (ds.datasets if isinstance(ds, ConcatDataset) else [ds]):
        part.transform.set_random_state(seed)


# ----------------------------------------------------------------------------- eğitim / validasyon
def to_input(batch, device):
    return torch.cat([batch[k] for k in IMAGE_KEYS], dim=1).to(device, dtype=torch.float32)


def train_one_epoch(model, loader, crit, opt, scaler, device, accum, use_amp, epoch, total_epochs):
    model.train()
    sums = np.zeros(3)
    opt.zero_grad(set_to_none=True)
    n = len(loader)
    for i, batch in enumerate(tqdm(loader, desc=f'epoch {epoch + 1}/{total_epochs} [train]', leave=False)):
        x = to_input(batch, device)
        y = batch[LABEL_KEY].to(device).squeeze(1).long()
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = model(x)
        loss, d, c = crit(out.float(), y)
        scaler.scale(loss / accum).backward()
        if (i + 1) % accum == 0 or (i + 1) == n:
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
        sums += [loss.item(), d.item(), c.item()]
    return sums / n


@torch.no_grad()
def validate(model, loader, crit, device, patch, sw_batch, overlap, use_amp):
    model.eval()
    loss_sum, rows = 0.0, []
    for batch in tqdm(loader, desc='validasyon', leave=False):
        x = to_input(batch, device)
        y = batch[LABEL_KEY].to(device).squeeze(1).long()
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = sliding_window_inference(x, (patch,) * 3, sw_batch, model, overlap=overlap)
        out = out.float()
        loss_sum += crit(out, y)[0].item()
        rows.append(region_dice(out.argmax(1)[0], y[0]))
    m = {k: float(np.mean([r[k] for r in rows])) for k in ('WT', 'TC', 'ET')}
    m['mean'] = (m['WT'] + m['TC'] + m['ET']) / 3
    return loss_sum / len(loader), m


def atomic_save(obj, path):
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


def md5(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


# ----------------------------------------------------------------------------- ana akış
def main(argv=None):
    a = get_args(argv)
    run = f'smoke_{a.run}' if a.smoke else a.run
    out_dir = os.path.join(a.out_root, run)
    cache_root = a.cache_dir + ('_smoke' if a.smoke else '')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    use_amp = device.type == 'cuda'
    if device.type == 'cpu' and not a.smoke:
        raise RuntimeError('GPU yok: Runtime > Change runtime type > T4 GPU seçin.')
    os.makedirs(cache_root, exist_ok=True)

    if a.fresh and os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir, exist_ok=True)
    last_path, best_path = f'{out_dir}/last.pth', f'{out_dir}/best.pth'

    for s in (random, np.random):
        s.seed(a.seed)
    torch.manual_seed(a.seed)

    # --- veri
    train_csv, sel_csv = f'{a.splits_dir}/train_split.csv', f'{a.splits_dir}/select_split.csv'
    train_recs, sel_recs = load_records(train_csv, a.max_train), load_records(sel_csv, a.max_val)
    check_spacing(train_recs)
    train_ds, sel_ds = build_datasets(train_recs, sel_recs, a.patch, cache_root, a.cache_gb, a.num_workers)
    nw = a.num_workers
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True, num_workers=nw, pin_memory=device.type == 'cuda',
                              persistent_workers=nw > 0)
    sel_loader = DataLoader(sel_ds, batch_size=1, shuffle=False, num_workers=nw, pin_memory=device.type == 'cuda',
                            persistent_workers=nw > 0)

    # --- model
    model = UNet3D(4, 4, a.features, use_attention=(a.arch == 'attention')).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    crit = CombinedLoss(0.5, 0.5, torch.tensor([0.1, 1.0, 1.0, 1.0], device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    if a.sched == 'plateau':
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=0.5, patience=3, min_lr=1e-6)
    else:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.max_epochs, eta_min=1e-6)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    cfg = dict(vars(a), run_dir=out_dir, params=n_params, device=str(device), torch=torch.__version__,
               monai=monai.__version__, train_csv_md5=md5(train_csv), select_csv_md5=md5(sel_csv),
               gpu=torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu')

    # --- devam
    history, start, best, best_ep, bad = [], 0, -1.0, 0, 0
    if os.path.exists(last_path):
        ck = torch.load(last_path, map_location='cpu', weights_only=False)
        assert ck['config']['arch'] == a.arch, 'Bu klasördeki checkpoint başka bir mimariye ait; --fresh kullanın.'
        assert ck['config'].get('sched', 'plateau') == a.sched, 'Bu klasördeki checkpoint başka bir LR planına ait; --fresh kullanın.'
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optimizer'])
        sched.load_state_dict(ck['scheduler'])
        scaler.load_state_dict(ck['scaler'])
        history, start, best, best_ep, bad = ck['history'], ck['epoch'], ck['best'], ck['best_epoch'], ck['bad_evals']
        print(f'>>> {start}. epoch tamamlanmış checkpoint\'ten devam ediliyor (en iyi: epoch {best_ep}, mean Dice {best:.4f})')
        del ck
    json.dump(cfg, open(f'{out_dir}/config.json', 'w'), indent=2)

    print(f"\n{'=' * 70}\n{run} | {a.arch} | parametre: {n_params:,} | cihaz: {device}\n"
          f"eğitim {len(train_recs)} vaka, seçim {len(sel_recs)} vaka | epoch {start} -> {a.max_epochs}\n{'=' * 70}")

    t_start = time.time()
    for epoch in range(start, a.max_epochs):
        t0 = time.time()
        torch.manual_seed(a.seed + epoch)
        set_ds_seed(train_ds, a.seed + epoch)
        tl, td, tc = train_one_epoch(model, train_loader, crit, opt, scaler, device, a.accum, use_amp, epoch, a.max_epochs)
        row = {'epoch': epoch + 1, 'train_loss': tl, 'train_dice_loss': td, 'train_ce': tc,
               'lr': opt.param_groups[0]['lr'], 'val_loss': np.nan, 'val_WT': np.nan, 'val_TC': np.nan,
               'val_ET': np.nan, 'val_mean': np.nan}
        msg = f'epoch {epoch + 1:3d} | train {tl:.4f} (dice {td:.4f}, ce {tc:.4f}) | lr {row["lr"]:.2e}'
        stop = False
        if (epoch + 1) % a.val_every == 0 or (epoch + 1) == a.max_epochs:
            vl, m = validate(model, sel_loader, crit, device, a.patch, a.sw_batch, a.sw_overlap, use_amp)
            if a.sched == 'plateau':
                sched.step(vl)
            row.update(val_loss=vl, val_WT=m['WT'], val_TC=m['TC'], val_ET=m['ET'], val_mean=m['mean'])
            msg += f' | val loss {vl:.4f} | WT {m["WT"]:.4f} TC {m["TC"]:.4f} ET {m["ET"]:.4f} mean {m["mean"]:.4f}'
            if m['mean'] > best:
                best, best_ep, bad = m['mean'], epoch + 1, 0
                atomic_save({'epoch': epoch + 1, 'model_state_dict': model.state_dict(), 'val_metrics': m,
                             'config': cfg}, best_path)
                msg += '  * en iyi'
            else:
                bad += 1
                msg += f' | iyileşme yok {bad}/{a.patience}'
                stop = bad >= a.patience
        history.append(row)
        if a.sched == 'cosine':
            sched.step()
        pd.DataFrame(history).to_csv(f'{out_dir}/history.csv', index=False)
        atomic_save({'epoch': epoch + 1, 'model': model.state_dict(), 'optimizer': opt.state_dict(),
                     'scheduler': sched.state_dict(), 'scaler': scaler.state_dict(), 'history': history,
                     'best': best, 'best_epoch': best_ep, 'bad_evals': bad, 'config': cfg}, last_path)
        print(f'{msg} | {(time.time() - t0) / 60:.1f} dk')
        if stop:
            print(f'>>> Early stopping: {a.patience} validasyondur iyileşme yok.')
            break

    summary = {'run': run, 'arch': a.arch, 'epochs_done': len(history), 'best_epoch': best_ep,
               'best_select_mean_dice': best, 'elapsed_min_this_session': (time.time() - t_start) / 60}
    json.dump(summary, open(f'{out_dir}/DONE.json', 'w'), indent=2)
    print(f"\nBİTTİ: en iyi epoch {best_ep}, seçim kümesi mean Dice {best:.4f}. Çıktılar: {out_dir}")
    return summary


if __name__ == '__main__':
    main()
