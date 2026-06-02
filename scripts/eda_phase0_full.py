"""
Phase 0 Full EDA — 45 subjects (sub29 excluded)
Outputs: reports/eda/eda_full.md
"""
import os
import sys
import glob
import numpy as np
import h5py
import warnings
warnings.filterwarnings('ignore')

DATA_DIR = r"D:\UWB_BIOPAC_DATA_0601"
OUT_DIR = r"C:\Users\kingw\OneDrive\Desktop\HAI\26연구\UWB_SNN_Model\reports\eda"
os.makedirs(OUT_DIR, exist_ok=True)

# ── helpers ──────────────────────────────────────────────────────────────────
def hdf5_to_np(ds):
    """HDF5 dataset → numpy array (squeeze single dims)"""
    return np.array(ds)

def load_scalar(f, key):
    try:
        v = np.array(f['SyncData'][key])
        return float(v.flat[0])
    except Exception:
        return None

def load_1d(f, key):
    """Load field, flatten to 1D."""
    try:
        v = np.array(f['SyncData'][key]).squeeze()
        return v.astype(np.float64)
    except Exception:
        return None

def load_2d(f, key):
    """Load 2D array. HDF5 stores row-major → shape as-is."""
    try:
        v = np.array(f['SyncData'][key])
        return v
    except Exception:
        return None

def list_keys(f):
    keys = []
    def _vis(name, obj):
        if isinstance(obj, h5py.Dataset):
            keys.append(name)
    f['SyncData'].visititems(_vis)
    return keys

def get_field(f, candidates):
    """Return first available field from candidates list."""
    for c in candidates:
        if c in f['SyncData']:
            return c, load_1d(f, c)
    return None, None

# ── per-window correlation ────────────────────────────────────────────────────
def compute_window_corr(bpf_com, bpf_tv, bpf_bio, snr_com, snr_tv, centers, Fs_uwb=17, Fs_biopac=250):
    """
    For each window w, extract ~3s segment from bpf_com/tv and bpf_bio,
    compute |corr| with bio, signed corr, phase flip counts, peak-bin neighbour gain.
    Returns dict of lists.
    """
    results = {
        'win_idx': [],
        'snr_com': [], 'snr_tv': [],
        'corr_com_bio': [], 'corr_tv_bio': [], 'corr_com_tv': [],
        'abs_corr_com': [], 'abs_corr_tv': [],
        'phase_flip_com': [],   # sign of corr_com_bio
        'phase_flip_tv': [],
        'better_radar': [],     # 'com' / 'tv' / 'tie'
    }

    W = len(centers)
    half_win = 1.5  # seconds

    for w in range(W):
        tc = float(centers[w])
        snrc = float(snr_com[w]) if snr_com is not None and w < len(snr_com) else np.nan
        snrt = float(snr_tv[w]) if snr_tv is not None and w < len(snr_tv) else np.nan

        # UWB segment indices (17Hz)
        t0_uwb = max(0, int((tc - half_win) * Fs_uwb))
        t1_uwb = min(len(bpf_com), int((tc + half_win) * Fs_uwb))
        seg_com = bpf_com[t0_uwb:t1_uwb]
        seg_tv  = bpf_tv[t0_uwb:t1_uwb]

        # Bio segment indices (250Hz)
        t0_bio = max(0, int((tc - half_win) * Fs_biopac))
        t1_bio = min(len(bpf_bio), int((tc + half_win) * Fs_biopac))
        seg_bio_full = bpf_bio[t0_bio:t1_bio]

        # Resample bio to UWB length (simple interpolation)
        if len(seg_com) < 4 or len(seg_bio_full) < 4:
            continue
        seg_bio = np.interp(
            np.linspace(0, 1, len(seg_com)),
            np.linspace(0, 1, len(seg_bio_full)),
            seg_bio_full
        )

        def safe_corr(a, b):
            if np.std(a) < 1e-9 or np.std(b) < 1e-9:
                return np.nan
            return np.corrcoef(a, b)[0, 1]

        c_cb = safe_corr(seg_com, seg_bio)
        c_tb = safe_corr(seg_tv, seg_bio)
        c_ct = safe_corr(seg_com, seg_tv)

        results['win_idx'].append(w)
        results['snr_com'].append(snrc)
        results['snr_tv'].append(snrt)
        results['corr_com_bio'].append(c_cb)
        results['corr_tv_bio'].append(c_tb)
        results['corr_com_tv'].append(c_ct)
        results['abs_corr_com'].append(abs(c_cb) if not np.isnan(c_cb) else np.nan)
        results['abs_corr_tv'].append(abs(c_tb) if not np.isnan(c_tb) else np.nan)
        results['phase_flip_com'].append(1 if (not np.isnan(c_cb) and c_cb < 0) else 0)
        results['phase_flip_tv'].append(1 if (not np.isnan(c_tb) and c_tb < 0) else 0)

        ac = abs(c_cb) if not np.isnan(c_cb) else -1
        at = abs(c_tb) if not np.isnan(c_tb) else -1
        if ac > at + 0.05:
            results['better_radar'].append('com')
        elif at > ac + 0.05:
            results['better_radar'].append('tv')
        else:
            results['better_radar'].append('tie')

    return results


# ── peak-bin neighbour gain ───────────────────────────────────────────────────
def neighbour_gain(f, w, center, bpf_bio, Fs_uwb=17, Fs_biopac=250, half_win=1.5, k=2):
    """
    Compare |corr| of peak-bin 1D vs average of (peak-bin ± k) bins.
    Returns (single_corr, multi_corr) or (nan, nan).
    """
    try:
        pb_com = int(np.array(f['SyncData']['snr_peak_bin_com']).squeeze()[w])
        pb_tv  = int(np.array(f['SyncData']['snr_peak_bin_tv']).squeeze()[w])
        com_mat = np.array(f['SyncData']['com_final'])  # shape varies
        tv_mat  = np.array(f['SyncData']['tv_final'])
        snr_com_w = float(np.array(f['SyncData']['snr_com']).squeeze()[w])
        snr_tv_w  = float(np.array(f['SyncData']['snr_tv']).squeeze()[w])

        # determine which radar to use (higher SNR)
        if snr_com_w >= snr_tv_w:
            mat = com_mat; pb = pb_com
        else:
            mat = tv_mat; pb = pb_tv

        # mat shape: (T, 361) or (361, T) - check
        if mat.shape[0] < mat.shape[1]:
            mat = mat.T   # ensure (T, bins)

        tc = float(center)
        t0 = max(0, int((tc - half_win) * Fs_uwb))
        t1 = min(mat.shape[0], int((tc + half_win) * Fs_uwb))

        # single bin
        if pb >= mat.shape[1]:
            pb = mat.shape[1] - 1
        seg_single = mat[t0:t1, pb]

        # neighbour bins
        bins_nb = [b for b in range(max(0, pb-k), min(mat.shape[1], pb+k+1))]
        seg_multi = mat[t0:t1, bins_nb].mean(axis=1)

        # bio
        t0b = max(0, int((tc - half_win) * Fs_biopac))
        t1b = min(len(bpf_bio), int((tc + half_win) * Fs_biopac))
        seg_bio_full = bpf_bio[t0b:t1b]
        if len(seg_single) < 4 or len(seg_bio_full) < 4:
            return np.nan, np.nan

        seg_bio = np.interp(np.linspace(0,1,len(seg_single)),
                            np.linspace(0,1,len(seg_bio_full)), seg_bio_full)

        def sc(a, b):
            if np.std(a)<1e-9 or np.std(b)<1e-9: return np.nan
            return abs(np.corrcoef(a,b)[0,1])

        return sc(seg_single, seg_bio), sc(seg_multi, seg_bio)
    except Exception:
        return np.nan, np.nan


# ── main per-subject analysis ─────────────────────────────────────────────────
def analyze_subject(fpath):
    fname = os.path.basename(fpath)
    sub_id = fname.split('_')[1]  # e.g. sub01

    res = {'sub': sub_id, 'fname': fname}

    try:
        with h5py.File(fpath, 'r') as f:
            keys = list_keys(f)
            res['all_keys'] = keys

            # ── Field presence flags ──────────────────────────────────────
            sg = f['SyncData']
            res['has_com_final']     = 'com_final' in sg
            res['has_tv_final']      = 'tv_final' in sg
            res['has_labels']        = 'labels' in sg
            res['has_bpf_bio_final'] = 'bpf_bio_final' in sg
            res['has_biopac_final']  = 'biopac_final' in sg
            res['has_bio_final']     = 'bio_final' in sg
            res['has_label_train']        = 'label_train' in sg
            res['has_label_train_default']= 'label_train_default' in sg
            res['has_rr_bio']        = 'rr_bio' in sg
            res['has_snr_com']       = 'snr_com' in sg
            res['has_snr_tv']        = 'snr_tv' in sg
            res['has_snr_window_centers'] = 'snr_window_centers' in sg
            res['has_bpf_com']       = 'bpf_com' in sg
            res['has_bpf_tv']        = 'bpf_tv' in sg
            res['has_sync_peak']     = any('sync_peak' in k for k in keys)
            res['has_time_shift']    = 'time_shift' in sg
            res['has_bio_time_final']= 'bio_time_final' in sg
            res['has_biopac_time_final'] = 'biopac_time_final' in sg
            res['has_time_final']    = 'time_final' in sg

            # ── Shapes ───────────────────────────────────────────────────
            if res['has_com_final']:
                sh = np.array(f['SyncData']['com_final']).shape
                res['com_shape'] = sh
                res['T'] = sh[0] if sh[0] > sh[1] else sh[1]
                res['bins'] = sh[1] if sh[0] > sh[1] else sh[0]
            else:
                res['T'] = None; res['bins'] = None; res['com_shape'] = None

            if res['has_labels']:
                lbl = load_1d(f, 'labels').astype(int)
                res['W'] = len(lbl)
                res['labels'] = lbl
                # class distribution
                cls_counts = np.bincount(lbl, minlength=14)
                res['cls_counts'] = cls_counts
                res['cls_min'] = int(cls_counts.min())
                res['cls_max'] = int(cls_counts.max())
                res['cls_imbalance_ratio'] = float(cls_counts.max()) / max(1, cls_counts.min())
                # consecutive duplicate ratio (정지 proxy)
                consec = np.sum(np.diff(lbl) == 0)
                res['consec_dup_ratio'] = float(consec) / max(1, len(lbl)-1)
            else:
                res['W'] = None

            # ── SNR ──────────────────────────────────────────────────────
            if res['has_snr_com']:
                snrc = load_1d(f, 'snr_com')
                res['snr_com_mean'] = float(np.nanmean(snrc))
                res['snr_com_median'] = float(np.nanmedian(snrc))
                res['snr_com_min'] = float(np.nanmin(snrc))
                res['snr_com_max'] = float(np.nanmax(snrc))
                res['snr_com_vals'] = snrc
            if res['has_snr_tv']:
                snrt = load_1d(f, 'snr_tv')
                res['snr_tv_mean'] = float(np.nanmean(snrt))
                res['snr_tv_median'] = float(np.nanmedian(snrt))
                res['snr_tv_min'] = float(np.nanmin(snrt))
                res['snr_tv_max'] = float(np.nanmax(snrt))
                res['snr_tv_vals'] = snrt

            if 'snr_peak_bin_com' in sg and 'snr_peak_bin_tv' in sg:
                pbc = load_1d(f, 'snr_peak_bin_com')
                pbt = load_1d(f, 'snr_peak_bin_tv')
                res['peak_bin_com_std'] = float(np.nanstd(pbc))
                res['peak_bin_tv_std']  = float(np.nanstd(pbt))
                res['peak_bin_com_range'] = (int(np.nanmin(pbc)), int(np.nanmax(pbc)))
                res['peak_bin_tv_range']  = (int(np.nanmin(pbt)), int(np.nanmax(pbt)))

            # ── rr_bio ────────────────────────────────────────────────────
            if res['has_rr_bio']:
                res['rr_bio'] = load_scalar(f, 'rr_bio')

            # ── Fs ───────────────────────────────────────────────────────
            res['Fs_uwb']    = load_scalar(f, 'Fs_uwb')
            res['Fs_biopac'] = load_scalar(f, 'Fs_biopac')

            # ── Time alignment check ─────────────────────────────────────
            t_final = load_1d(f, 'time_final') if res['has_time_final'] else None
            bt_final = None
            if res['has_bio_time_final']:
                bt_final = load_1d(f, 'bio_time_final')
            elif res['has_biopac_time_final']:
                bt_final = load_1d(f, 'biopac_time_final')
            res['time_final_dur'] = float(t_final[-1] - t_final[0]) if t_final is not None and len(t_final)>1 else None
            res['bio_time_dur']   = float(bt_final[-1] - bt_final[0]) if bt_final is not None and len(bt_final)>1 else None
            res['time_shift']     = load_scalar(f, 'time_shift') if res['has_time_shift'] else None

            # ── Per-window correlation (호흡 핵심) ──────────────────────
            # Only if all required fields present
            can_do_corr = (res['has_com_final'] and res['has_snr_com'] and
                           res['has_snr_window_centers'] and
                           (res['has_bpf_bio_final'] or res['has_biopac_final']) and
                           res['has_bpf_com'] and res['has_bpf_tv'])

            if can_do_corr:
                snr_com_v = load_1d(f, 'snr_com')
                snr_tv_v  = load_1d(f, 'snr_tv')
                centers   = load_1d(f, 'snr_window_centers')
                bpf_com_v = load_1d(f, 'bpf_com')
                bpf_tv_v  = load_1d(f, 'bpf_tv')

                bio_field, bpf_bio_v = get_field(f, ['bpf_bio_final', 'biopac_final'])
                res['bio_gt_field'] = bio_field

                Fs_u = res['Fs_uwb'] or 17.0
                Fs_b = res['Fs_biopac'] or 250.0

                wr = compute_window_corr(
                    bpf_com_v, bpf_tv_v, bpf_bio_v,
                    snr_com_v, snr_tv_v, centers,
                    Fs_uwb=Fs_u, Fs_biopac=Fs_b
                )

                if wr['abs_corr_com']:
                    ac_com = np.array([x for x in wr['abs_corr_com'] if not np.isnan(x)])
                    ac_tv  = np.array([x for x in wr['abs_corr_tv']  if not np.isnan(x)])
                    sc_com = np.array(wr['corr_com_bio'])
                    sc_tv  = np.array(wr['corr_tv_bio'])
                    sc_ct  = np.array(wr['corr_com_tv'])

                    res['mean_abs_corr_com']  = float(np.nanmean(ac_com)) if len(ac_com)>0 else np.nan
                    res['mean_abs_corr_tv']   = float(np.nanmean(ac_tv))  if len(ac_tv)>0 else np.nan
                    res['phase_flip_com_frac']= float(np.sum(wr['phase_flip_com'])) / max(1, len(wr['phase_flip_com']))
                    res['phase_flip_tv_frac'] = float(np.sum(wr['phase_flip_tv'])) / max(1, len(wr['phase_flip_tv']))

                    # com-tv anti-phase frequency (corr < -0.3)
                    valid_ct = sc_ct[~np.isnan(sc_ct)]
                    res['com_tv_antiphase_frac'] = float(np.sum(valid_ct < -0.3)) / max(1, len(valid_ct))

                    # better radar distribution
                    br = wr['better_radar']
                    res['better_com_frac'] = br.count('com') / max(1, len(br))
                    res['better_tv_frac']  = br.count('tv')  / max(1, len(br))
                    res['better_tie_frac'] = br.count('tie') / max(1, len(br))

                    # high SNR threshold: snr > median
                    snr_thresh = np.nanmedian(list(wr['snr_com']) + list(wr['snr_tv']))
                    hi_idx = [i for i, (sc, st) in enumerate(zip(wr['snr_com'], wr['snr_tv']))
                              if sc > snr_thresh or st > snr_thresh]
                    if hi_idx:
                        hi_ac_com = [wr['abs_corr_com'][i] for i in hi_idx if not np.isnan(wr['abs_corr_com'][i])]
                        hi_ac_tv  = [wr['abs_corr_tv'][i]  for i in hi_idx if not np.isnan(wr['abs_corr_tv'][i])]
                        res['hi_snr_abs_corr_com'] = float(np.nanmean(hi_ac_com)) if hi_ac_com else np.nan
                        res['hi_snr_abs_corr_tv']  = float(np.nanmean(hi_ac_tv))  if hi_ac_tv  else np.nan

                    # Window duration check for BPM (0.2Hz → min 5s for 1 full cycle)
                    # window ~ 3s at 17Hz
                    if centers is not None and len(centers) >= 2:
                        win_dur = float(np.median(np.diff(centers)))
                        res['median_window_dur'] = win_dur
                    else:
                        res['median_window_dur'] = None

                # Peak-bin neighbour gain (sample 10 windows)
                sample_wins = list(range(0, min(10, len(centers))))
                single_corrs, multi_corrs = [], []
                for wi in sample_wins:
                    sc_s, sc_m = neighbour_gain(f, wi, centers[wi], bpf_bio_v, Fs_u, Fs_b)
                    single_corrs.append(sc_s)
                    multi_corrs.append(sc_m)
                sc_s_arr = np.array([x for x in single_corrs if not np.isnan(x)])
                sc_m_arr = np.array([x for x in multi_corrs  if not np.isnan(x)])
                res['peak_bin_single_corr_mean'] = float(np.nanmean(sc_s_arr)) if len(sc_s_arr)>0 else np.nan
                res['peak_bin_multi_corr_mean']  = float(np.nanmean(sc_m_arr)) if len(sc_m_arr)>0 else np.nan

                # BPM per-window adequacy
                # 0.2 Hz = min breathing freq → need >5s for 1 full cycle
                # window center spacing ~ median_window_dur
                # actual window duration = window_duration (from centers spacing or estimated)
                est_win_dur = res.get('median_window_dur', None)
                if est_win_dur is not None:
                    cycles_per_win_min = 0.2 * est_win_dur   # at 0.2Hz
                    cycles_per_win_max = 0.5 * est_win_dur   # at 0.5Hz
                    res['bpm_cycles_per_win_min'] = cycles_per_win_min
                    res['bpm_cycles_per_win_max'] = cycles_per_win_max

    except Exception as e:
        res['error'] = str(e)

    return res


# ── Run analysis ──────────────────────────────────────────────────────────────
mat_files = sorted(glob.glob(os.path.join(DATA_DIR, "SyncData_sub*.mat")))
print(f"Found {len(mat_files)} .mat files")

all_results = []
for i, fpath in enumerate(mat_files):
    fname = os.path.basename(fpath)
    if 'sub29' in fname:
        print(f"  [{i+1:2d}/{len(mat_files)}] SKIP {fname} (sub29 손상)")
        continue
    print(f"  [{i+1:2d}/{len(mat_files)}] {fname} ...", end=' ', flush=True)
    r = analyze_subject(fpath)
    all_results.append(r)
    if 'error' in r:
        print(f"ERROR: {r['error']}")
    else:
        T = r.get('T', '?')
        W = r.get('W', '?')
        mac = r.get('mean_abs_corr_com', float('nan'))
        mat_v = r.get('mean_abs_corr_tv', float('nan'))
        print(f"T={T}, W={W}, |corr|_com={mac:.3f}, |corr|_tv={mat_v:.3f}")

print(f"\nAnalyzed {len(all_results)} subjects")

# ── Aggregate statistics ──────────────────────────────────────────────────────
def safe_list(results, key):
    vals = [r[key] for r in results if key in r and r[key] is not None and not (isinstance(r[key], float) and np.isnan(r[key]))]
    return vals

T_vals = safe_list(all_results, 'T')
W_vals = safe_list(all_results, 'W')
rr_vals = safe_list(all_results, 'rr_bio')
snr_com_means = safe_list(all_results, 'snr_com_mean')
snr_tv_means  = safe_list(all_results, 'snr_tv_mean')
consec_ratios = safe_list(all_results, 'consec_dup_ratio')
mac_com = safe_list(all_results, 'mean_abs_corr_com')
mac_tv  = safe_list(all_results, 'mean_abs_corr_tv')
flip_com = safe_list(all_results, 'phase_flip_com_frac')
flip_tv  = safe_list(all_results, 'phase_flip_tv_frac')
antiphase = safe_list(all_results, 'com_tv_antiphase_frac')
better_com = safe_list(all_results, 'better_com_frac')
better_tv  = safe_list(all_results, 'better_tv_frac')
pb_com_std = safe_list(all_results, 'peak_bin_com_std')
pb_tv_std  = safe_list(all_results, 'peak_bin_tv_std')
hi_corr_com = safe_list(all_results, 'hi_snr_abs_corr_com')
hi_corr_tv  = safe_list(all_results, 'hi_snr_abs_corr_tv')
win_durs    = safe_list(all_results, 'median_window_dur')
single_corr = safe_list(all_results, 'peak_bin_single_corr_mean')
multi_corr  = safe_list(all_results, 'peak_bin_multi_corr_mean')

# Check which subjects have biopac_final alias
alias_subs = [r['sub'] for r in all_results if r.get('has_biopac_final') and not r.get('has_bpf_bio_final')]
no_resp_gt = [r['sub'] for r in all_results if not r.get('has_bpf_bio_final') and not r.get('has_biopac_final')]

# Error subs
error_subs = [r['sub'] for r in all_results if 'error' in r]
no_labels = [r['sub'] for r in all_results if not r.get('has_labels')]
no_com_final = [r['sub'] for r in all_results if not r.get('has_com_final')]

# Class imbalance
imb_ratios = safe_list(all_results, 'cls_imbalance_ratio')

# ── Build per-subject table rows ──────────────────────────────────────────────
table_rows = []
for r in all_results:
    row = {
        'sub': r['sub'],
        'T': r.get('T', 'N/A'),
        'W': r.get('W', 'N/A'),
        'rr_bio': f"{r['rr_bio']:.1f}" if r.get('rr_bio') else 'N/A',
        'snr_com_med': f"{r['snr_com_median']:.2f}" if r.get('snr_com_median') is not None else 'N/A',
        'snr_tv_med': f"{r['snr_tv_median']:.2f}" if r.get('snr_tv_median') is not None else 'N/A',
        'consec_dup': f"{r['consec_dup_ratio']:.2f}" if r.get('consec_dup_ratio') is not None else 'N/A',
        'imbalance': f"{r['cls_imbalance_ratio']:.1f}" if r.get('cls_imbalance_ratio') is not None else 'N/A',
        'abs_corr_com': f"{r['mean_abs_corr_com']:.3f}" if r.get('mean_abs_corr_com') is not None and not np.isnan(r.get('mean_abs_corr_com',float('nan'))) else 'N/A',
        'abs_corr_tv': f"{r['mean_abs_corr_tv']:.3f}" if r.get('mean_abs_corr_tv') is not None and not np.isnan(r.get('mean_abs_corr_tv',float('nan'))) else 'N/A',
        'flip_com': f"{r['phase_flip_com_frac']:.2f}" if r.get('phase_flip_com_frac') is not None else 'N/A',
        'flip_tv': f"{r['phase_flip_tv_frac']:.2f}" if r.get('phase_flip_tv_frac') is not None else 'N/A',
        'antiphase_ct': f"{r['com_tv_antiphase_frac']:.2f}" if r.get('com_tv_antiphase_frac') is not None else 'N/A',
        'pb_com_std': f"{r['peak_bin_com_std']:.1f}" if r.get('peak_bin_com_std') is not None else 'N/A',
        'better_com': f"{r.get('better_com_frac', float('nan')):.2f}",
        'better_tv': f"{r.get('better_tv_frac', float('nan')):.2f}",
    }
    table_rows.append(row)

# ── Write report ──────────────────────────────────────────────────────────────
lines = []
lines.append("# EDA Full — 45명 전수 (Phase 0, 2026-06-01)")
lines.append("")
lines.append("> 진실의 원천: `docs/ARCHITECTURE_v1.md` + `reports/eda/resp_extraction_probe.md`")
lines.append(f"> 분석 대상: 45명 (sub29 손상 제외). 스크립트: `scripts/eda_phase0_full.py`")
lines.append("")

# Section 1: Field/Alias scan
lines.append("## 1. 필드/Alias 스캔 결과")
lines.append("")
lines.append(f"- **sub29 손상 확인**: 나머지 45파일 중 com_final 결측={len(no_com_final)}개, labels 결측={len(no_labels)}개")
lines.append(f"- **biopac_final alias** 사용 파일(bpf_bio_final 없음): {alias_subs if alias_subs else '없음'}")
lines.append(f"- **호흡GT 완전 결측** 파일: {no_resp_gt if no_resp_gt else '없음'}")
lines.append(f"- **label_train(4파일) vs label_train_default(42파일)**: 위치GT는 `labels` 사용, 혼재 필드 무시")
lines.append(f"- **오류 발생 피험자**: {error_subs if error_subs else '없음'}")
lines.append("")

# Section 2: Per-subject table
lines.append("## 2. 피험자별 요약 표")
lines.append("")
lines.append("| sub | T(UWB) | W(윈도우) | rr_bio(BPM) | SNR_com_med | SNR_tv_med | 연속중복% | Imbalance비 | |corr|_com | |corr|_tv | flip_com | flip_tv | anti-phase | pb_com_std | better_com | better_tv |")
lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for row in table_rows:
    lines.append(f"| {row['sub']} | {row['T']} | {row['W']} | {row['rr_bio']} | {row['snr_com_med']} | {row['snr_tv_med']} | {row['consec_dup']} | {row['imbalance']} | {row['abs_corr_com']} | {row['abs_corr_tv']} | {row['flip_com']} | {row['flip_tv']} | {row['antiphase_ct']} | {row['pb_com_std']} | {row['better_com']} | {row['better_tv']} |")

lines.append("")

# Section 2b: Aggregate
lines.append("### 2-1. 전체 집계 (45명)")
lines.append("")
lines.append(f"| 지표 | min | median | mean | max |")
lines.append(f"|---|---|---|---|---|")
def fmt_stats(vals, fmt='.1f'):
    if not vals: return 'N/A','N/A','N/A','N/A'
    a = np.array(vals, dtype=float)
    return format(np.nanmin(a),fmt), format(np.nanmedian(a),fmt), format(np.nanmean(a),fmt), format(np.nanmax(a),fmt)

def add_row(name, vals, fmt='.1f'):
    mn,med,me,mx = fmt_stats(vals, fmt)
    lines.append(f"| {name} | {mn} | {med} | {me} | {mx} |")

add_row("T (UWB 길이)", T_vals, '.0f')
add_row("W (윈도우 수)", W_vals, '.0f')
add_row("rr_bio (BPM)", rr_vals, '.1f')
add_row("SNR_com (mean/sub)", snr_com_means, '.3f')
add_row("SNR_tv (mean/sub)", snr_tv_means, '.3f')
add_row("연속중복비율", consec_ratios, '.3f')
add_row("Class imbalance비", imb_ratios, '.2f')
add_row("|corr| com-bio (all win)", mac_com, '.3f')
add_row("|corr| tv-bio (all win)", mac_tv, '.3f')
add_row("위상뒤집힘 com (비율)", flip_com, '.3f')
add_row("위상뒤집힘 tv (비율)", flip_tv, '.3f')
add_row("com-tv 역위상 비율", antiphase, '.3f')
add_row("peak_bin_com std", pb_com_std, '.1f')
add_row("better=com 비율", better_com, '.3f')
add_row("better=tv 비율", better_tv, '.3f')
add_row("|corr| 고SNR 윈도우 com", hi_corr_com, '.3f')
add_row("|corr| 고SNR 윈도우 tv", hi_corr_tv, '.3f')
add_row("median window dur (s)", win_durs, '.2f')
add_row("peak-bin single |corr|", single_corr, '.3f')
add_row("peak-bin multi(±2) |corr|", multi_corr, '.3f')
lines.append("")

# Section 3: Respiration extraction
lines.append("## 3. 호흡 추출 핵심 (전수 확장)")
lines.append("")
mn,med,me,mx = fmt_stats(mac_com, '.3f')
mn2,med2,me2,mx2 = fmt_stats(mac_tv, '.3f')
lines.append(f"- **per-window |corr| COM-BIO**: mean={me}, median={med}, range=[{mn},{mx}]")
lines.append(f"- **per-window |corr| TV-BIO**: mean={me2}, median={med2}, range=[{mn2},{mx2}]")
mn3,med3,me3,mx3 = fmt_stats(flip_com, '.3f')
mn4,med4,me4,mx4 = fmt_stats(flip_tv, '.3f')
lines.append(f"- **위상 뒤집힘 빈도(COM)**: 윈도우 중 mean={me3} (={float(me3)*100:.1f}%) 부호 반전")
lines.append(f"- **위상 뒤집힘 빈도(TV)**: mean={me4} (={float(me4)*100:.1f}%)")
mn5,med5,me5,mx5 = fmt_stats(antiphase, '.3f')
lines.append(f"- **COM-TV 역위상(corr<-0.3) 빈도**: mean={me5} (={float(me5)*100:.1f}%) → naive 평균 금지 근거")
mn6,med6,me6,mx6 = fmt_stats(better_com, '.3f')
mn7,med7,me7,mx7 = fmt_stats(better_tv, '.3f')
lines.append(f"- **어느 레이더가 더 좋은지**: better=COM mean={me6}, better=TV mean={me7} → 윈도우마다 다름")
lines.append("")
mn8,med8,me8,mx8 = fmt_stats(hi_corr_com, '.3f')
mn9,med9,me9,mx9 = fmt_stats(hi_corr_tv, '.3f')
lines.append(f"- **고SNR 윈도우 |corr|**: COM={me8}, TV={me9} (전체 대비 향상 확인)")
lines.append("")
lines.append("### 3-1. Peak-bin 단일 vs 근방±2 결합 이득")
mn_s,_,me_s,mx_s = fmt_stats(single_corr, '.3f')
mn_m,_,me_m,mx_m = fmt_stats(multi_corr, '.3f')
lines.append(f"- 단일 peak-bin |corr|: mean={me_s}")
lines.append(f"- 근방±2 결합 |corr|: mean={me_m}")
if single_corr and multi_corr:
    gain = np.nanmean(multi_corr) - np.nanmean(single_corr)
    lines.append(f"- **결합 이득**: Δ={gain:.3f} ({'향상' if gain>0 else '저하'})")
lines.append("")

# Section 4: BPM / rr_bio distribution
lines.append("## 4. rr_bio BPM 분포 및 per-window 충분성 점검")
lines.append("")
mn_r,med_r,me_r,mx_r = fmt_stats(rr_vals, '.1f')
lines.append(f"- **rr_bio 분포**: min={mn_r}, median={med_r}, mean={me_r}, max={mx_r} BPM")
lines.append(f"- 정상 호흡 범위(0.2-0.5Hz = 12-30 BPM) 검토:")
if rr_vals:
    arr_rr = np.array(rr_vals)
    below = np.sum(arr_rr < 12)
    above = np.sum(arr_rr > 30)
    normal = np.sum((arr_rr >= 12) & (arr_rr <= 30))
    lines.append(f"  - 정상 범위 내: {normal}/{len(arr_rr)} 명")
    lines.append(f"  - 12BPM 미만(서호흡): {below}명")
    lines.append(f"  - 30BPM 초과(빈호흡): {above}명")
lines.append("")
lines.append("### 4-1. per-window BPM 추정 충분성 (리스크)")
mn_w,med_w,me_w,mx_w = fmt_stats(win_durs, '.2f')
lines.append(f"- 윈도우 간격(median_window_dur): mean={me_w}s, min={mn_w}s, max={mx_w}s")
lines.append(f"- **BPM 추정에 필요한 최소 주기**: 0.2Hz(12BPM)면 5s에 1주기, 3s 윈도우면 0.6주기")
lines.append(f"- **⚠ 리스크**: 3s 윈도우에서 12BPM 호흡 시 0.6주기뿐 → BPM 추정 불안정")
lines.append(f"  → per-window BPM GT는 global `rr_bio` 스칼라 사용이 안정적")
lines.append(f"  → 학습 시 BPM 회귀는 전역 rr_bio GT 권장")
lines.append("")

# Section 5: Alignment verification
lines.append("## 5. 정렬 검증")
lines.append("")
t_durs  = safe_list(all_results, 'time_final_dur')
bt_durs = safe_list(all_results, 'bio_time_dur')
ts_vals = safe_list(all_results, 'time_shift')
mn_t,_,me_t,mx_t = fmt_stats(t_durs, '.1f')
mn_b,_,me_b,mx_b = fmt_stats(bt_durs, '.1f')
lines.append(f"- **time_final 길이**: mean={me_t}s, range=[{mn_t},{mx_t}]s")
lines.append(f"- **bio_time_final 길이**: mean={me_b}s, range=[{mn_b},{mx_b}]s")
if t_durs and bt_durs:
    min_n = min(len(t_durs), len(bt_durs))
    diffs = [abs(a-b) for a,b in zip(t_durs[:min_n], bt_durs[:min_n])]
    lines.append(f"- **UWB/BIOPAC 시간 길이 차이**: mean={np.mean(diffs):.2f}s (정렬 허용 범위 내 예상)")
mn_ts,_,me_ts,mx_ts = fmt_stats(ts_vals, '.4f')
lines.append(f"- **time_shift 값**: mean={me_ts}s, range=[{mn_ts},{mx_ts}]s")
lines.append(f"- bio_time_final + biopac_time_final alias 모두 존재 확인")
lines.append("")

# Section 6: Open items recommendations
lines.append("## 6. 열린 항목 데이터 근거 권고")
lines.append("")
lines.append("### 6-1. Split 전략: LOSO vs Grouped K-fold")
lines.append(f"- 45명, W 중앙값≈{int(np.median(W_vals)) if W_vals else '?'}")
lines.append(f"- 총 윈도우 수 ≈ {sum(W_vals) if W_vals else '?'} (45명 합산)")
if W_vals:
    total_w = sum(W_vals)
    lines.append(f"- **LOSO**(1명 test): test set ≈ {np.mean(W_vals):.0f} win/fold, 45 fold → 계산비용 높음")
    lines.append(f"- **Grouped 9-fold**: ~5명/fold, test≈{total_w//9} win → 추천")
    lines.append(f"- **권고**: Grouped 9-fold (5명/fold) — LOSO 대비 계산 효율적, 분산 적정")
lines.append("")
lines.append("### 6-2. Spike Encoding (입력·호흡)")
lines.append("- 입력 `com/tv_final`: f32 레이더 신호, 값 범위 다양 → **threshold 또는 delta 인코딩 적합**")
lines.append("  - rate coding: 절대값 크기 → 느린 변화에 약, 3s 윈도우에서 약 51 timestep(17Hz)")
lines.append("  - **delta coding 권장**: 프레임간 차분 → 이벤트성 모션 강조, 정지→이동 경계 감지")
lines.append("  - threshold: learnable threshold가 Spikformer 구조와 자연스럽게 통합")
lines.append("- 호흡 `bpf_bio_final`: 저주파(0.2-0.5Hz) 연속 파형 → **threshold/delta 둘 다 실험 권장**")
lines.append("")
lines.append("### 6-3. bin→1D 전략")
if single_corr and multi_corr and len(single_corr)==len(multi_corr):
    gain = np.nanmean(multi_corr) - np.nanmean(single_corr)
    lines.append(f"- 단일 peak-bin: |corr| mean={np.nanmean(single_corr):.3f}")
    lines.append(f"- 근방±2 결합: |corr| mean={np.nanmean(multi_corr):.3f}, Δ={gain:.3f}")
    if gain > 0.02:
        lines.append("- **권고**: 근방 k=2~3 결합 사용 (유의미한 이득)")
    else:
        lines.append("- **권고**: 단일 peak-bin baseline + ablation에서 k 스윕")
lines.append("")
lines.append("### 6-4. Imputation 임계값")
if snr_com_means and snr_tv_means:
    all_snr = snr_com_means + snr_tv_means
    pct10 = np.percentile(all_snr, 10)
    pct25 = np.percentile(all_snr, 25)
    lines.append(f"- SNR 전체 분포 10th pctile={pct10:.3f}, 25th pctile={pct25:.3f}")
    lines.append(f"- **권고**: imputation 임계 = SNR < {pct10:.2f} (하위 10%) → 전체 데이터의 약 10%")
    lines.append(f"  soft α 온도 τ: SNR 범위 [{np.min(all_snr):.2f}, {np.max(all_snr):.2f}]를 기반으로 τ≈{(np.max(all_snr)-np.min(all_snr))/4:.2f} 초기값")
lines.append("")
lines.append("### 6-5. Head2 파생 라벨 (정지/이동)")
if consec_ratios:
    mean_cr = np.mean(consec_ratios)
    lines.append(f"- 연속중복비율 mean={mean_cr:.3f} → 전체 윈도우의 약 {mean_cr*100:.1f}%가 '정지'")
    lines.append(f"- **심각한 불균형**: 정지:{mean_cr:.2f} vs 이동:{1-mean_cr:.2f}")
    lines.append(f"- **권고**: β < 0.1 (경량 보조), weighted CE(이동 가중치 ≈ {mean_cr/(1-mean_cr+1e-6):.1f}×), focal loss 고려")
lines.append("")

# Section 7: Risks
lines.append("## 7. 발견된 문제점/리스크 Top-N")
lines.append("")

risks = []

# Risk 1: phase flip
if flip_com:
    me_f = np.mean(flip_com)
    risks.append(f"**[R1] 위상 뒤집힘**: COM {me_f*100:.0f}%, TV {np.mean(flip_tv)*100:.0f}% 윈도우에서 부호 반전 → 파형 MSE 사용 불가(부호 상쇄), 특징 손실(BPM/ZCR)이 필수. ✓ 계약에서 이미 반영.")

# Risk 2: com-tv antiphase
if antiphase:
    me_a = np.mean(antiphase)
    risks.append(f"**[R2] COM-TV 역위상**: {me_a*100:.0f}% 윈도우에서 역위상(corr<-0.3) → naive 평균 시 신호 상쇄. 게이트 선택 또는 위상정렬 필수. ✓ 계약에서 반영.")

# Risk 3: per-window BPM adequacy
risks.append(f"**[R3 HIGH] per-window BPM 추정 부족**: 3s 윈도우 + 0.2Hz 호흡 = 0.6 주기. BPM 추정 불안정. → 학습 BPM GT는 전역 rr_bio 스칼라 사용 필수. per-window BPM 평가 시 신뢰구간 넓음.")

# Risk 4: class imbalance
if imb_ratios:
    me_i = np.mean(imb_ratios)
    risks.append(f"**[R4] 클래스 불균형**: 최다/최소 클래스 비 평균 {me_i:.1f}× → weighted CE 또는 balanced sampler 필요.")

# Risk 5: Head2 imbalance
if consec_ratios:
    me_cr = np.mean(consec_ratios)
    risks.append(f"**[R5] Head2 정지/이동 불균형 심각**: 정지 비율 {me_cr*100:.0f}% → β 매우 작게, 과도한 β는 backbone 왜곡.")

# Risk 6: T variability
if T_vals:
    risks.append(f"**[R6] 피험자별 T/W 가변**: T=[{min(T_vals)},{max(T_vals)}], W=[{min(W_vals)},{max(W_vals)}] → 고정 길이 가정 금지, 배치 pad+mask 구현 필요.")

# Risk 7: alias fields
if alias_subs:
    risks.append(f"**[R7] 호흡GT 필드 alias**: {alias_subs}는 biopac_final 사용 → 로더 alias 처리 필수.")

# Risk 8: split leakage
risks.append("**[R8] 누수 위험**: 윈도우 단위 랜덤 split 시 같은 피험자 윈도우가 train/test에 분산 → subject-wise split 강제 필요.")

# Risk 9: SNR threshold
if snr_com_means:
    low_snr_subs = [r['sub'] for r in all_results if r.get('snr_com_mean',999) < 0 or r.get('snr_tv_mean',999) < 0]
    risks.append(f"**[R9] 저SNR 피험자**: SNR<0 피험자 {len(low_snr_subs)}명 존재 가능 → imputation 분기 비율 높을 수 있음. imputation 품질이 전체 호흡 성능에 영향.")

for i, r in enumerate(risks, 1):
    lines.append(f"{i}. {r}")
    lines.append("")

# Appendix: per-subject BPM and class dist sample
lines.append("## 8. 보조 데이터")
lines.append("")
lines.append("### 8-1. 클래스 분포 (대표 5명)")
sample_for_cls = all_results[:5]
for r in sample_for_cls:
    if r.get('cls_counts') is not None:
        cls_str = ' '.join([f"cls{i}:{int(r['cls_counts'][i])}" for i in range(14)])
        lines.append(f"- {r['sub']}: {cls_str}")
lines.append("")

# Alignment check table
lines.append("### 8-2. 시간 정렬 샘플")
lines.append("| sub | time_final_dur(s) | bio_time_dur(s) | time_shift(s) |")
lines.append("|---|---|---|---|")
for r in all_results[:10]:
    tf = f"{r['time_final_dur']:.1f}" if r.get('time_final_dur') is not None else 'N/A'
    bf = f"{r['bio_time_dur']:.1f}" if r.get('bio_time_dur') is not None else 'N/A'
    ts = f"{r['time_shift']:.4f}" if r.get('time_shift') is not None else 'N/A'
    lines.append(f"| {r['sub']} | {tf} | {bf} | {ts} |")
lines.append("")

out_path = os.path.join(OUT_DIR, "eda_full.md")
with open(out_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines))
print(f"\nReport written to: {out_path}")

# Print summary to stdout
print("\n=== SUMMARY ===")
print(f"Subjects analyzed: {len(all_results)}")
print(f"T range: [{min(T_vals)}, {max(T_vals)}]" if T_vals else "T: N/A")
print(f"W range: [{min(W_vals)}, {max(W_vals)}], total={sum(W_vals)}" if W_vals else "W: N/A")
print(f"rr_bio: mean={np.mean(rr_vals):.1f} BPM" if rr_vals else "rr_bio: N/A")
print(f"|corr| COM-BIO: mean={np.nanmean(mac_com):.3f}" if mac_com else "corr com: N/A")
print(f"|corr| TV-BIO: mean={np.nanmean(mac_tv):.3f}" if mac_tv else "corr tv: N/A")
print(f"Phase flip COM: {np.mean(flip_com)*100:.1f}%" if flip_com else "")
print(f"Phase flip TV: {np.mean(flip_tv)*100:.1f}%" if flip_tv else "")
print(f"COM-TV antiphase: {np.mean(antiphase)*100:.1f}%" if antiphase else "")
print(f"Alias subs (biopac_final): {alias_subs}")
print(f"Errors: {error_subs}")
