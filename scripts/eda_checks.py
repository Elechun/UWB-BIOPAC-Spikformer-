"""
Additional checks:
1. Labels consecutive duplicate analysis - check what values look like
2. Peak-bin vs bpf_com single corr check (raw mat vs bpf signal)
3. SNR vs label correlation (gate novelty evidence)
4. biopac_final alias actual check
"""
import os, glob
import numpy as np
import h5py

DATA_DIR = r"D:\UWB_BIOPAC_DATA_0601"

# ── Check 1: Labels structure (sub01) ───────────────────────────────────────
print("=== CHECK 1: Labels structure ===")
fpath = os.path.join(DATA_DIR, "SyncData_sub01_1_SCY.mat")
with h5py.File(fpath, 'r') as f:
    lbl = np.array(f['SyncData']['labels']).squeeze().astype(int)
    print(f"labels[:30]: {lbl[:30]}")
    print(f"labels shape: {lbl.shape}")
    diff = np.diff(lbl)
    consec = np.sum(diff == 0)
    print(f"Consecutive same: {consec}/{len(lbl)-1} = {consec/(len(lbl)-1):.3f}")
    print(f"Unique labels: {np.unique(lbl)}")
    print(f"Label transitions (first 20 diffs): {diff[:20]}")

    # Are labels sequential 0-13-0-13-... or random?
    print(f"label[0:20]: {lbl[:20]}")

print()

# ── Check 2: sub04 (W=113) labels ───────────────────────────────────────────
print("=== CHECK 2: sub04 labels (W=113) ===")
fpath4 = os.path.join(DATA_DIR, "SyncData_sub04_7_JHR.mat")
with h5py.File(fpath4, 'r') as f:
    lbl4 = np.array(f['SyncData']['labels']).squeeze().astype(int)
    print(f"labels[:30]: {lbl4[:30]}")
    diff4 = np.diff(lbl4)
    consec4 = np.sum(diff4 == 0)
    print(f"Consecutive same: {consec4}/{len(lbl4)-1} = {consec4/(len(lbl4)-1):.3f}")

print()

# ── Check 3: peak-bin raw mat vs bpf_com ────────────────────────────────────
print("=== CHECK 3: raw bin vs bpf_com for per-window corr ===")
with h5py.File(os.path.join(DATA_DIR, "SyncData_sub01_1_SCY.mat"), 'r') as f:
    snr_com = np.array(f['SyncData']['snr_com']).squeeze()
    snr_tv  = np.array(f['SyncData']['snr_tv']).squeeze()
    centers = np.array(f['SyncData']['snr_window_centers']).squeeze()
    bpf_com = np.array(f['SyncData']['bpf_com']).squeeze()
    bpf_tv  = np.array(f['SyncData']['bpf_tv']).squeeze()
    bpf_bio = np.array(f['SyncData']['bpf_bio_final']).squeeze()
    com_mat = np.array(f['SyncData']['com_final'])
    pb_com  = np.array(f['SyncData']['snr_peak_bin_com']).squeeze().astype(int)

    print(f"com_mat shape: {com_mat.shape}")
    print(f"bpf_com shape: {bpf_com.shape}")
    print(f"bpf_bio shape: {bpf_bio.shape}")
    print(f"pb_com[:10]: {pb_com[:10]}")

    # For window 0, compare raw bin extraction vs bpf_com
    w = 0
    tc = float(centers[w])
    Fs_uwb = 17; Fs_biopac = 250; half = 1.5

    t0_u = max(0, int((tc - half) * Fs_uwb))
    t1_u = min(com_mat.shape[0], int((tc + half) * Fs_uwb))
    t0_b = max(0, int((tc - half) * Fs_biopac))
    t1_b = min(len(bpf_bio), int((tc + half) * Fs_biopac))

    pb = pb_com[w]
    seg_raw_bin = com_mat[t0_u:t1_u, pb] if com_mat.shape[0] > com_mat.shape[1] else com_mat[pb, t0_u:t1_u]
    seg_bpf = bpf_com[t0_u:t1_u]
    seg_bio_full = bpf_bio[t0_b:t1_b]
    seg_bio = np.interp(np.linspace(0,1,len(seg_raw_bin)), np.linspace(0,1,len(seg_bio_full)), seg_bio_full)

    def sc(a, b):
        if np.std(a)<1e-9 or np.std(b)<1e-9: return float('nan')
        return np.corrcoef(a,b)[0,1]

    print(f"\nWindow {w}: pb={pb}, tc={tc:.1f}s")
    print(f"  raw_bin corr with bio: {sc(seg_raw_bin, seg_bio):.4f}")
    print(f"  bpf_com corr with bio: {sc(seg_bpf, seg_bio):.4f}")

    # Check neighbourhood
    k = 2
    bins_nb = list(range(max(0, pb-k), min(com_mat.shape[1], pb+k+1)))
    seg_multi = com_mat[t0_u:t1_u, bins_nb].mean(axis=1) if com_mat.shape[0] > com_mat.shape[1] else com_mat[bins_nb, t0_u:t1_u].mean(axis=0)
    print(f"  raw_multi(±2) corr: {sc(seg_multi, seg_bio):.4f}")

    # Do this for more windows
    print("\n  win | raw_single | bpf_com | raw_multi±2 | snr_com")
    for w in range(min(15, len(centers))):
        tc = float(centers[w])
        t0_u = max(0, int((tc-half)*Fs_uwb))
        t1_u = min(com_mat.shape[0], int((tc+half)*Fs_uwb))
        t0_b = max(0, int((tc-half)*Fs_biopac))
        t1_b = min(len(bpf_bio), int((tc+half)*Fs_biopac))

        pb = pb_com[w]
        if com_mat.shape[0] > com_mat.shape[1]:
            seg_rs = com_mat[t0_u:t1_u, pb]
            seg_rm = com_mat[t0_u:t1_u, max(0,pb-k):min(com_mat.shape[1],pb+k+1)].mean(axis=1)
        else:
            seg_rs = com_mat[pb, t0_u:t1_u]
            seg_rm = com_mat[max(0,pb-k):min(com_mat.shape[1],pb+k+1), t0_u:t1_u].mean(axis=0)
        seg_bpfc = bpf_com[t0_u:t1_u]
        seg_bio_f = bpf_bio[t0_b:t1_b]
        if len(seg_rs) < 4 or len(seg_bio_f) < 4: continue
        seg_bio_r = np.interp(np.linspace(0,1,len(seg_rs)), np.linspace(0,1,len(seg_bio_f)), seg_bio_f)
        seg_bio_b = np.interp(np.linspace(0,1,len(seg_bpfc)), np.linspace(0,1,len(seg_bio_f)), seg_bio_f)
        print(f"  {w:3d} | {abs(sc(seg_rs,seg_bio_r)):.3f}      | {abs(sc(seg_bpfc,seg_bio_b)):.3f}   | {abs(sc(seg_rm,seg_bio_r)):.3f}        | {snr_com[w]:.2f}")

print()

# ── Check 4: SNR vs label correlation ────────────────────────────────────────
print("=== CHECK 4: SNR vs label (gate novelty evidence) ===")
with h5py.File(os.path.join(DATA_DIR, "SyncData_sub01_1_SCY.mat"), 'r') as f:
    snr_com = np.array(f['SyncData']['snr_com']).squeeze()
    snr_tv  = np.array(f['SyncData']['snr_tv']).squeeze()
    labels  = np.array(f['SyncData']['labels']).squeeze().astype(int)
    centers = np.array(f['SyncData']['snr_window_centers']).squeeze()

    # per-label mean SNR
    print("Per-label mean SNR (sub01):")
    print(f"{'Label':>6} {'SNR_com':>10} {'SNR_tv':>10} {'better':>8}")
    for lbl_id in range(14):
        mask = labels == lbl_id
        if mask.sum() > 0:
            mc = snr_com[mask].mean()
            mt = snr_tv[mask].mean()
            better = 'COM' if mc > mt else 'TV'
            print(f"  {lbl_id:3d}  | {mc:8.2f}  | {mt:8.2f}  | {better}")

print()

# ── Check 5: alias - are sub02/sub07 actually using bpf_bio_final ─────────────
print("=== CHECK 5: sub02 / sub07 field names ===")
for sub_fname in ["SyncData_sub02_2_LKH.mat", "SyncData_sub07_10_LJW.mat"]:
    fp = os.path.join(DATA_DIR, sub_fname)
    with h5py.File(fp, 'r') as f:
        sg = f['SyncData']
        has_bpf = 'bpf_bio_final' in sg
        has_biopac = 'biopac_final' in sg
        has_bio = 'bio_final' in sg
        print(f"  {sub_fname}: bpf_bio_final={has_bpf}, biopac_final={has_biopac}, bio_final={has_bio}")

print()

# ── Check 6: time_shift anomaly (sub06 = 21s) ─────────────────────────────────
print("=== CHECK 6: time_shift distribution ===")
all_ts = []
for fpath in sorted(glob.glob(os.path.join(DATA_DIR, "SyncData_sub*.mat"))):
    if 'sub29' in fpath: continue
    with h5py.File(fpath, 'r') as f:
        sg = f['SyncData']
        if 'time_shift' in sg:
            ts = float(np.array(sg['time_shift']).flat[0])
            sub = os.path.basename(fpath).split('_')[1]
            all_ts.append((sub, ts))
all_ts.sort(key=lambda x: abs(x[1]), reverse=True)
print("Top-10 largest |time_shift|:")
for sub, ts in all_ts[:10]:
    print(f"  {sub}: {ts:.4f}s")

# ── Check 7: Better radar vs label correlation (45 subjects aggregate) ─────────
print()
print("=== CHECK 7: better radar per label (aggregate, sub01 only) ===")
with h5py.File(os.path.join(DATA_DIR, "SyncData_sub01_1_SCY.mat"), 'r') as f:
    snr_com = np.array(f['SyncData']['snr_com']).squeeze()
    snr_tv  = np.array(f['SyncData']['snr_tv']).squeeze()
    bpf_com = np.array(f['SyncData']['bpf_com']).squeeze()
    bpf_tv  = np.array(f['SyncData']['bpf_tv']).squeeze()
    bpf_bio = np.array(f['SyncData']['bpf_bio_final']).squeeze()
    centers = np.array(f['SyncData']['snr_window_centers']).squeeze()
    labels  = np.array(f['SyncData']['labels']).squeeze().astype(int)

    # Per-window better radar
    from scipy.stats import spearmanr
    better_diff = snr_com - snr_tv  # positive = com better
    corr_label, _ = spearmanr(labels, better_diff)
    print(f"Spearman corr(label, SNR_com-SNR_tv): {corr_label:.4f}")

    # by label grouping
    print("\nPer-label SNR_com - SNR_tv:")
    for lbl_id in range(14):
        mask = labels == lbl_id
        if mask.sum() > 0:
            diff = (snr_com[mask] - snr_tv[mask]).mean()
            print(f"  lbl{lbl_id:2d}: diff={diff:+.2f} -> {'COM better' if diff>0 else 'TV better'}")
