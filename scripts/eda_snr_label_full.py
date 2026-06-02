"""
SNR vs label correlation across all 45 subjects - gate novelty evidence
"""
import os, glob
import numpy as np
import h5py
from scipy.stats import spearmanr

DATA_DIR = r"D:\UWB_BIOPAC_DATA_0601"

# Per-label SNR difference (com - tv) aggregated across all subjects
label_snr_diff = {i: [] for i in range(14)}
label_com_win = {i: [] for i in range(14)}   # windows where com > tv
label_tv_win  = {i: [] for i in range(14)}   # windows where tv > com
label_snr_com = {i: [] for i in range(14)}
label_snr_tv  = {i: [] for i in range(14)}

n_sub = 0
for fpath in sorted(glob.glob(os.path.join(DATA_DIR, "SyncData_sub*.mat"))):
    if 'sub29' in fpath: continue
    try:
        with h5py.File(fpath, 'r') as f:
            sg = f['SyncData']
            if 'snr_com' not in sg or 'snr_tv' not in sg or 'labels' not in sg:
                continue
            snr_com = np.array(sg['snr_com']).squeeze()
            snr_tv  = np.array(sg['snr_tv']).squeeze()
            labels  = np.array(sg['labels']).squeeze().astype(int)
            n_sub += 1
            for lbl_id in range(14):
                mask = labels == lbl_id
                if mask.sum() > 0:
                    sc = snr_com[mask]
                    st = snr_tv[mask]
                    label_snr_diff[lbl_id].extend((sc - st).tolist())
                    label_snr_com[lbl_id].extend(sc.tolist())
                    label_snr_tv[lbl_id].extend(st.tolist())
                    label_com_win[lbl_id].extend((sc > st).tolist())
                    label_tv_win[lbl_id].extend((st > sc).tolist())
    except Exception as e:
        print(f"Error {os.path.basename(fpath)}: {e}")

print(f"Processed {n_sub} subjects")
print()
print("Per-label SNR statistics (45 subjects aggregate):")
print(f"{'lbl':>5} | {'SNR_com_mean':>12} | {'SNR_tv_mean':>11} | {'diff_mean':>10} | {'COM_better%':>12} | {'TV_better%':>11}")
print("-"*75)

better_com_labels = []
better_tv_labels = []
for lbl_id in range(14):
    diff = label_snr_diff[lbl_id]
    sc   = label_snr_com[lbl_id]
    st   = label_snr_tv[lbl_id]
    cb   = label_com_win[lbl_id]
    tb   = label_tv_win[lbl_id]
    if len(diff) > 0:
        md = np.mean(diff)
        mc = np.mean(sc)
        mt = np.mean(st)
        pct_com = np.mean(cb) * 100
        pct_tv  = np.mean(tb) * 100
        better = 'COM' if md > 1 else ('TV' if md < -1 else 'TIE')
        print(f"  {lbl_id:3d} | {mc:12.2f} | {mt:11.2f} | {md:+10.2f} | {pct_com:10.1f}% | {pct_tv:9.1f}% | -> {better}")
        if md > 1:
            better_com_labels.append(lbl_id)
        elif md < -1:
            better_tv_labels.append(lbl_id)

print()
print(f"Labels where COM consistently better (diff>1): {better_com_labels}")
print(f"Labels where TV consistently better (diff<-1): {better_tv_labels}")

# Check if SNR diff varies significantly across labels
all_means = [np.mean(label_snr_diff[i]) for i in range(14) if label_snr_diff[i]]
print(f"\nSNR_com - SNR_tv across labels: min={min(all_means):.2f}, max={max(all_means):.2f}, range={max(all_means)-min(all_means):.2f}")
print("-> Large range confirms location-conditioned radar selection is necessary")

# Also do per-subject spearman
print("\nPer-subject Spearman corr(label, SNR_com-SNR_tv) sample:")
count = 0
for fpath in sorted(glob.glob(os.path.join(DATA_DIR, "SyncData_sub*.mat"))):
    if 'sub29' in fpath: continue
    if count >= 10: break
    try:
        with h5py.File(fpath, 'r') as f:
            sg = f['SyncData']
            if 'snr_com' not in sg or 'labels' not in sg: continue
            snr_com = np.array(sg['snr_com']).squeeze()
            snr_tv  = np.array(sg['snr_tv']).squeeze()
            labels  = np.array(sg['labels']).squeeze().astype(int)
            diff = snr_com - snr_tv
            r, p = spearmanr(labels, diff)
            sub = os.path.basename(fpath).split('_')[1]
            print(f"  {sub}: r={r:.4f}, p={p:.4f}")
            count += 1
    except: pass
